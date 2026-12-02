//
// ─── Exercise 276: floats, on a machine with no floats ────────────────
//
// The last chapter joins the two halves of the course. Part V built a
// compiler for tensor programs; Part VII built a computer. Porting the
// compiler to that computer is exactly what 10-411's final project means
// by "port it to unusual hardware", and the first thing you meet is how
// little the hardware has. Look at what 218-221 built:
//
//   add, sub, shifts, compares    yes, one instruction each
//   mul                           yes, but only the LOW 32 bits of the product
//   floating point                no: no FPU, no float registers at all
//   divide                        no (230 wrote it in C; 277 deals with it)
//   memory                        64 KB of block RAM, code and data together
//
// Every kernel in Part V is f32. A compiler for a machine without floats
// has two ways out. SOFT-FLOAT keeps the IEEE format and does it in
// software: a float multiply becomes a call that unpacks two signs,
// exponents and mantissas, multiplies, normalizes and rounds (that is
// __aeabi_fmul, which GCC and LLVM call on ARMs without an FPU). FIXED
// POINT drops the exponent: a real number x is stored as the integer
//
//     round(x * 2^16)                     "Q16.16": 16 bits of fraction
//
//     1.5    ->  98304  = 0x00018000
//    -0.25   -> -16384  = 0xffffc000
//     1/3    ->  21845  (21845.33 rounded: the first error)
//
// Adding is then an integer add, exactly. Comparing is an integer compare.
// This is what microcontroller ML does (CMSIS-NN's q7 and q15, TFLite
// Micro's int8; 141 is the same idea for speed instead of necessity).
//
// Multiplying is the catch. (a * 2^16) * (b * 2^16) = ab * 2^32, so the
// answer is the product shifted right by 16: bits 16 to 47 of a 64-bit
// product. Our `mul` keeps bits 0 to 31. (Real ARMs got `smull`, the
// 64-bit multiply, in ARMv4. Ours doesn't have it.) So do it the way you
// multiply on paper, with "digits" of 16 bits:
//
//     a = ah * 2^16 + al      ah = a asr 16 (signed), al = a - (ah << 16), 0..65535
//     b = bh * 2^16 + bl
//
//     (a * b) >> 16 = (ah*bh << 16) + ah*bl + al*bh + (al*bl >> 16)
//
// Every partial product fits in 32 bits, and the sum, taken modulo 2^32,
// is exactly the low word of floor(ab / 2^16): bit for bit what `smull`
// and a shift would give. One trap: al*bl can be as big as 0xfffe0001,
// which is NEGATIVE as a signed number. Its shift must be `lsr` (bring
// in zeros), not `asr`.
//
// What it costs in accuracy. Rounding each input is off by at most 2^-17,
// and dropping the low bits of the product by less than 2^-16, so
//
//     |fixmul(fix(a), fix(b)) - a*b|  <=  (|a| + |b|) * 2^-17 + 2^-16
//
// That is about 5 decimal digits, near zero; f32 has 7 everywhere. And
// the range is |x| < 32768. Past it, values wrap round silently: 200 *
// 200 comes out as -25536. A compiler that uses fixed point has to know
// the ranges of its values (185 did this for ints).
//
// What it costs in time. Not guessed: COUNTED. The CPU of 220-221 takes
// two clock cycles per instruction (FETCH, then EXEC), three for a load
// (its LOAD state), two for an instruction whose condition fails, and two
// more for the final swi. `Meter` counts exactly that on the emulator, and
// the last test checks it against the Verilog CPU to the cycle. Every
// cycle count in 277-279 rests on it.
//
// YOUR TASK: toFix's rounding, and three lines of __fixmul.
//
const std = @import("std");

//@export fixed_point
/// Q16.16: a real number as an i32 with 16 bits of fraction.
const frac_bits = 16;
const fix_one = 1 << frac_bits; // 1.0, as Q16.16

/// x as Q16.16, rounded to the nearest. error.OutOfRange if it doesn't fit.
fn toFix(x: f64) error{OutOfRange}!i32 {
    const scaled = ⟪@round(x * 65536.0)|||???⟫;
    if (!(scaled >= -2147483648.0 and scaled <= 2147483647.0)) return error.OutOfRange;
    return @intFromFloat(scaled);
}

fn fromFix(v: i32) f64 {
    return @as(f64, @floatFromInt(v)) / fix_one;
}

/// What __fixmul must compute: the low 32 bits of floor(a * b / 2^16).
fn fixmulRef(a: i32, b: i32) i32 {
    return @truncate((@as(i64, a) * b) >> frac_bits);
}

/// The split: al = a - (ah << 16), the low half (0..65535), into r0,
/// with ah in r2. One instruction.
//⟪
const fixmul_split_a =
    \\        sub   r0, r0, r2, lsl #16
    \\
;
//|||
const fixmul_split_a = ???;
//⟫

/// al*bl is in r12: keep only its top 16 bits. It is unsigned.
//⟪
const fixmul_low =
    \\        mov   r12, r12, lsr #16
    \\
;
//|||
const fixmul_low = ???;
//⟫

/// The last line: r0 = r12 + (ah*bh << 16), with ah*bh in r0.
//⟪
const fixmul_high =
    \\        add   r0, r12, r0, lsl #16
    \\
;
//|||
const fixmul_high = ???;
//⟫

/// r0 = r0 * r1 in Q16.16. Changes r1 to r3 and r12 (230's calling
/// convention lets a function do that), and nothing else.
const fixmul_asm =
    \\__fixmul:
    \\        mov   r2, r0, asr #16        @ ah: the high half, signed
    \\
++ fixmul_split_a ++
    \\        mov   r3, r1, asr #16        @ bh
    \\        sub   r1, r1, r3, lsl #16    @ bl
    \\        mul   r12, r0, r1            @ al*bl
    \\
++ fixmul_low ++
    \\        mul   r0, r3, r0             @ al*bh (al is used up)
    \\        add   r12, r12, r0
    \\        mul   r0, r2, r1             @ ah*bl
    \\        add   r12, r12, r0
    \\        mul   r0, r2, r3             @ ah*bh
    \\
++ fixmul_high ++
    \\        mov   pc, lr
    \\
;

/// Cycles on 221's Verilog CPU, counted on 218's emulator.
const Meter = struct {
    cycles: u64 = 0,
    instructions: u64 = 0,
    loads: u64 = 0,

    fn step(m: *Meter, cpu: *arm.Cpu, mem: anytype) arm.Event {
        const insn = mem.read(cpu.r[arm.PC], 4) catch 0;
        const runs = if (std.enums.fromInt(arm.Cond, insn >> 28)) |c| arm.condPasses(c, cpu.flags) else false;
        const is_load = insn >> 26 & 0b11 == 0b01 and insn >> 20 & 1 == 1;
        const event = cpu.step(mem);
        switch (event) {
            .ok => {
                m.instructions += 1;
                m.cycles += 2; // FETCH and EXEC, whether it ran or not
                if (runs and is_load) {
                    m.loads += 1;
                    m.cycles += 1; // the LOAD state
                }
            },
            .swi => m.cycles += 2, // the halt: the Verilog counts its FETCH and EXEC too
            else => {},
        }
        return event;
    }

    fn run(m: *Meter, cpu: *arm.Cpu, mem: anytype, limit: usize) ?arm.Event {
        for (0..limit) |_| {
            const event = m.step(cpu, mem);
            if (event != .ok) return event;
        }
        return null;
    }
};

/// A program that ran on the emulator: its RAM, labels and cost.
const Ran = struct {
    board: arm.Board,
    syms: std.StringHashMapUnmanaged(u32),
    meter: Meter,
    cpu: arm.Cpu,

    /// The i32 words at a label.
    fn words(r: *const Ran, label: []const u8, n: usize, out: []i32) void {
        const at = r.syms.get(label).?;
        for (out[0..n], 0..) |*w, i| w.* = @bitCast(std.mem.readInt(u32, r.board.ram[at + 4 * i ..][0..4], .little));
    }
};

/// Assembles `source` at address 0 and runs it to its swi, from 64 KB of
/// RAM with the stack at the top: the same machine as the Verilog's.
fn runMetered(alloc: std.mem.Allocator, source: []const u8, limit: usize) !Ran {
    var line: usize = 0;
    const prog = arm.assemble(alloc, source, 0, &line) catch |err| {
        var lines = std.mem.splitScalar(u8, source, '\n');
        var n: usize = 1;
        while (lines.next()) |text| : (n += 1) {
            if (n == line) std.debug.print("the assembler says {s} about line {d}:\n{s}\n", .{ @errorName(err), n, text });
        }
        return err;
    };
    var ran: Ran = .{ .board = try arm.Board.init(alloc, 0x10000), .syms = prog.syms.map, .meter = .{}, .cpu = .{} };
    ran.board.load(0, prog.code);
    const event = ran.meter.run(&ran.cpu, &ran.board, limit) orelse return error.RanTooLong;
    if (event != .swi) {
        std.debug.print("stopped at pc 0x{x}: {any}\n", .{ ran.cpu.r[arm.PC], event });
        return error.ProgramCrashed;
    }
    return ran;
}
//@end

const testing = std.testing;

/// A program that runs __fixmul on each pair of a table, into `results`.
fn harness(alloc: std.mem.Allocator, pairs: []const [2]i32) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(alloc);
    try out.writer.print(
        \\_start: mov   sp, #0x10000
        \\        ldr   r4, =pairs
        \\        ldr   r5, =results
        \\        ldr   r6, ={d}
        \\next:   ldr   r0, [r4], #4
        \\        ldr   r1, [r4], #4
        \\        bl    __fixmul
        \\        str   r0, [r5], #4
        \\        subs  r6, r6, #1
        \\        bne   next
        \\        ldrne r7, [r5]          @ never runs: Z is set. A skipped load costs 2, not 3.
        \\        swi   0
        \\        .ltorg
        \\
    , .{pairs.len});
    try out.writer.writeAll(fixmul_asm);
    try out.writer.writeAll("pairs:\n");
    for (pairs) |p| try out.writer.print("        .word 0x{x}, 0x{x}\n", .{ @as(u32, @bitCast(p[0])), @as(u32, @bitCast(p[1])) });
    try out.writer.print("results: .space {d}\n", .{4 * pairs.len});
    return out.written();
}

fn runPairs(alloc: std.mem.Allocator, pairs: []const [2]i32) ![]i32 {
    var ran = try runMetered(alloc, try harness(alloc, pairs), 1_000_000);
    const got = try alloc.alloc(i32, pairs.len);
    ran.words("results", pairs.len, got);
    return got;
}

test "Q16.16: what numbers look like" {
    try testing.expectEqual(@as(i32, 98304), try toFix(1.5));
    try testing.expectEqual(@as(i32, -16384), try toFix(-0.25));
    try testing.expectEqual(@as(i32, 21845), try toFix(1.0 / 3.0)); // rounded down
    try testing.expectEqual(@as(i32, 43691), try toFix(2.0 / 3.0)); // rounded up: 43690.67
    try testing.expectEqual(@as(i32, -43691), try toFix(-2.0 / 3.0));
    try testing.expectEqual(@as(i32, 0), try toFix(0.4 / 65536.0));
    try testing.expectEqual(@as(i32, 1), try toFix(0.6 / 65536.0));
    try testing.expectEqual(@as(i32, std.math.maxInt(i32)), try toFix(32767.99998));
    try testing.expectEqual(@as(i32, std.math.minInt(i32)), try toFix(-32768));
    try testing.expectError(error.OutOfRange, toFix(32768));
    try testing.expectError(error.OutOfRange, toFix(-32768.5));
    try testing.expectError(error.OutOfRange, toFix(std.math.nan(f64)));
    // and back: within half a step, always
    var prng = std.Random.DefaultPrng.init(276);
    for (0..1000) |_| {
        const x = (prng.random().float(f64) - 0.5) * 60000;
        try testing.expect(@abs(fromFix(try toFix(x)) - x) <= 0.5 / 65536.0);
    }
}

test "__fixmul on your emulator is a 64-bit multiply, bit for bit" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var pairs: std.ArrayList([2]i32) = .empty;
    const edges = [_]i32{ 0, 1, -1, fix_one, -fix_one, 0xffff, 0x8000, 0x7fffffff, std.math.minInt(i32), 0x12345678, -0x12345678, 0x10001 };
    for (edges) |a| for (edges) |b| try pairs.append(alloc, .{ a, b });
    var prng = std.Random.DefaultPrng.init(2760);
    const rand = prng.random();
    for (0..400) |_| try pairs.append(alloc, .{ rand.int(i32), rand.int(i32) });
    // small numbers, the ones a network really has
    for (0..200) |_| try pairs.append(alloc, .{ rand.intRangeAtMost(i32, -8 * fix_one, 8 * fix_one), rand.intRangeAtMost(i32, -8 * fix_one, 8 * fix_one) });
    const got = try runPairs(alloc, pairs.items);
    for (pairs.items, got) |p, g| {
        if (g != fixmulRef(p[0], p[1])) {
            std.debug.print("__fixmul(0x{x}, 0x{x}) = 0x{x}, want 0x{x}\n", .{ p[0], p[1], g, fixmulRef(p[0], p[1]) });
            return error.WrongProduct;
        }
    }
}

test "the error is what the comment says, and no worse" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(27600);
    const rand = prng.random();
    var reals: [300][2]f64 = undefined;
    var pairs: [300][2]i32 = undefined;
    for (&reals, &pairs) |*r, *p| {
        r.* = .{ (rand.float(f64) - 0.5) * 200, (rand.float(f64) - 0.5) * 200 };
        p.* = .{ try toFix(r[0]), try toFix(r[1]) };
    }
    const got = try runPairs(alloc, &pairs);
    var worst: f64 = 0;
    for (reals, got) |r, g| {
        const err = @abs(fromFix(g) - r[0] * r[1]);
        const bound = (@abs(r[0]) + @abs(r[1])) / 131072.0 + 1.0 / 65536.0;
        try testing.expect(err <= bound);
        worst = @max(worst, err / bound);
    }
    // the bound is a real one: the worst case comes close to it
    try testing.expect(worst > 0.3);
}

test "past 32768 it wraps, silently" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const got = try runPairs(arena.allocator(), &.{ .{ 200 * fix_one, 200 * fix_one }, .{ -200 * fix_one, 200 * fix_one }, .{ 181 * fix_one, 181 * fix_one } });
    try testing.expectEqual(@as(f64, 40000 - 65536), fromFix(got[0]));
    try testing.expectEqual(@as(f64, 65536 - 40000), fromFix(got[1]));
    try testing.expectEqual(@as(f64, 32761), fromFix(got[2])); // 181^2 still fits
}

test "what a multiply costs: counted, not guessed" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // the same loop with 1 pair and with 101: the difference is 100 trips round it
    const a = try runMetered(alloc, try harness(alloc, &.{.{ fix_one, fix_one }}), 10_000);
    var many: [101][2]i32 = @splat(.{ 3 * fix_one, -fix_one });
    const b = try runMetered(alloc, try harness(alloc, &many), 100_000);
    const per_trip = (b.meter.cycles - a.meter.cycles) / 100;
    // two loads (3 each), bl (2), 13 instructions of __fixmul (2 each),
    // str, subs, bne (2 each)
    try testing.expectEqual(@as(u64, 6 + 2 + 26 + 6), per_trip);
    try testing.expectEqual(@as(u64, 200), b.meter.loads - a.meter.loads);
    std.debug.print("\nQ16.16 multiply: {d} cycles in __fixmul, plus 2 for the call; an integer mul: 2.\n", .{per_trip - 14});
    // and the rules themselves, on four instructions: 2 + 3 + 2 (skipped) + 2 (the swi)
    const c = try runMetered(alloc, "mov r1, #0x100\nldr r0, [r1]\nldreq r0, [r1]\nswi 0", 10);
    try testing.expectEqual(@as(u64, 9), c.meter.cycles);
    try testing.expectEqual(@as(u64, 3), c.meter.instructions);
    try testing.expectEqual(@as(u64, 1), c.meter.loads);
}

test "the meter agrees with your Verilog CPU, to the cycle" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const pairs = [_][2]i32{ .{ 3 * fix_one, -fix_one }, .{ 0x7fffffff, 0x7fffffff }, .{ 0xffff, 0xffff }, .{ -5, 77777 }, .{ fix_one / 2, fix_one / 2 } };
    const source = try harness(alloc, &pairs);
    const ran = try runMetered(alloc, source, 100_000);
    const sim = try arm.cosim(arm.arm_cpu, source);
    try testing.expectEqual(sim.instructions, ran.meter.instructions);
    try testing.expectEqual(sim.cycles, ran.meter.cycles);
    std.debug.print("\n{d} instructions, {d} cycles: the same on the emulator and in Icarus Verilog\n", .{ sim.instructions, sim.cycles });
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above. Part VII lives in its own
// namespace, `arm`, because the next exercises bring Part V in as well,
// and the two parts both have an `Op`.

const arm = struct {
    //@include verilog_sim
    //@include arm_enc
    //@include arm_alu
    //@include arm_asm_line
    //@include arm_asm
    //@include arm_emu
    //@include v_datapath
    //@include v_cpu
    //@include v_cpu_mem
    //@include cosim
};

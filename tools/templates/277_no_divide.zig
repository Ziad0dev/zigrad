//
// ─── Exercise 277: dividing, on a machine that can't ──────────────────
//
// Look at the C that 195 rendered for a permute followed by a reshape:
//
//     int v18 = imod(v17, 3);
//     int v20 = idiv(v17, 3);
//
// Movement ops (191) turn into index arithmetic, and index arithmetic is
// full of DIV and MOD. A GPU has a divide instruction for these. Our
// processor has none (230), so every DIV is a decision for the compiler.
// It knows two things about each one that a C programmer's `/` doesn't
// tell the C compiler: the divisor is usually a constant, and the
// dividend has BOUNDS (185's vmin/vmax: v17 = r0 * 6 + r1 is somewhere in
// 0..11). That gives three plans, from cheap to dear:
//
// 1. THE DIVISOR IS A POWER OF TWO. Then x DIV 2^k is `asr #k`, and x MOD
//    2^k keeps the low k bits. This is floor division EXACTLY, even for a
//    negative x, because two's complement is: -7 asr 1 is -4, the floor
//    of -3.5. (C's -7 / 2 is -3, which is why C compilers need two extra
//    instructions here, and why 183's DIV is floor in the first place.)
//
// 2. A CONSTANT, AND x IS KNOWN TO BE IN 0..hi. Divide by multiplying:
//
//     x DIV d  =  (x * m) >> s,      m = ceil(2^s / d)
//
//    m is a little more than 2^s / d, by e / (d * 2^s) where e = m*d - 2^s.
//    Write x = q*d + r with r <= d - 1: then x*m / 2^s is q + r/d plus an
//    error of x*e / (d * 2^s), and the floor stays q as long as that
//    error is less than 1/d: that is, as long as x * e < 2^s. So:
//
//        pick the smallest s with  hi * e < 2^s     (the answer is exact)
//                             and  hi * m < 2^32    (the product fits our mul)
//
//    Worked example, d = 3, hi = 11: s = 4 gives m = 6, e = 2, and 22 > 16;
//    s = 5 gives m = 11, e = 1, 11 < 32. So x DIV 3 = (x * 11) >> 5 for
//    all x in 0..11 (try 11: 121 >> 5 = 3). This is Granlund and
//    Montgomery's trick, which GCC and LLVM use for every constant
//    divisor; they have a 64-bit product and so need no bounds. We don't,
//    and the bounds are what make it safe.
//
// 3. ANYTHING ELSE: call the library. 230's libc has __divsi3, compiled by
//    YOUR C compiler. It rounds toward zero, like C, so __floordiv calls it
//    and then fixes the answer up to a floor: when the remainder isn't 0
//    and its sign differs from the divisor's, C rounded the wrong way.
//    Take one off the quotient and add the divisor to the remainder:
//
//        -7 / 2:  C gives q = -3, r = -1.  Signs differ: q = -4, r = 1.
//
// Every plan is counted with 276's Meter. Predict the order of magnitude
// of plan 3 before you run the last test.
//
// YOUR TASK: which plan divPlan picks, the magic number's two conditions,
// the magic sequence's shift, and __floordiv's fix-up.
//
const std = @import("std");

//@export divide
const DivPlan = union(enum) {
    /// d = 2^k: asr and a mask, for any sign
    shift: u5,
    /// x in 0..hi: q = (x * m) >> s
    magic: struct { m: u32, s: u5 },
    /// __floordiv, on top of libc's __divsi3
    call,
};

const DivOp = enum { div, mod };

/// How to divide by `d` (null: not a constant) a dividend that is known
/// to be in lo..hi (185's bounds, which can be infinite).
fn divPlan(d: ?i64, lo: f64, hi: f64) DivPlan {
    const c = d orelse return .call;
    if (c > 0 and ⟪c & (c - 1) == 0|||???⟫) return .{ .shift = @intCast(std.math.log2_int(u64, @intCast(c))) };
    if (c <= 0 or lo < 0 or !(hi < 2147483648.0)) return .call;
    const top: u64 = @intFromFloat(hi);
    const dd: u64 = @intCast(c);
    for (0..32) |s| {
        const two_s = @as(u64, 1) << @intCast(s);
        const m = (two_s + dd - 1) / dd; // ceil(2^s / d)
        const e = m * dd - two_s;
        if (⟪top * e < two_s and top * m < (1 << 32)|||???⟫) return .{ .magic = .{ .m = @intCast(m), .s = @intCast(s) } };
    }
    return .call;
}

/// Writes the instructions for rd = rx DIV d or rx MOD d, for a shift or
/// magic plan. rd and rx must be different registers; r12 is scratch.
fn emitDivMod(w: *std.Io.Writer, plan: DivPlan, op: DivOp, d: i64, rd: []const u8, rx: []const u8) !void {
    switch (plan) {
        .shift => |k| switch (op) {
            .div => if (k == 0) try w.print("        mov   {s}, {s}\n", .{ rd, rx }) else try w.print("        mov   {s}, {s}, asr #{d}\n", .{ rd, rx, k }),
            .mod => if (k == 0)
                try w.print("        mov   {s}, #0\n", .{rd})
            else if (arm.encodeImm((@as(u32, 1) << k) - 1) != null)
                try w.print("        and   {s}, {s}, #{d}\n", .{ rd, rx, (@as(u32, 1) << k) - 1 })
            else // too wide for one constant: shift the high bits out, and back
                try w.print("        mov   {s}, {s}, lsl #{d}\n        mov   {s}, {s}, lsr #{d}\n", .{ rd, rx, 32 - @as(u6, k), rd, rd, 32 - @as(u6, k) }),
        },
        .magic => |mg| {
            try w.print("        ldr   r12, ={d}\n        mul   {s}, {s}, r12\n", .{ mg.m, rd, rx });
            if (mg.s != 0) try w.print("        mov   {s}, {s}, {s} #{d}\n", .{ rd, rd, ⟪"lsr"|||???⟫, mg.s });
            if (op == .mod) {
                // x - q * d
                try w.print("        ldr   r12, ={d}\n        mul   r12, {s}, r12\n        sub   {s}, {s}, r12\n", .{ d, rd, rd, rx });
            }
        },
        .call => return error.NeedsCall,
    }
}

/// __floordiv: r0 = r0 DIV r1, r1 = r0 MOD r1, rounded down (183).
/// Changes r2, r3 and r12, like any function. Needs libc's __divsi3.
const floordiv_head =
    \\__floordiv:
    \\        str   lr, [sp, #-4]!
    \\        str   r0, [sp, #-4]!         @ x
    \\        str   r1, [sp, #-4]!         @ d
    \\        bl    __divsi3               @ r0 = q, rounded toward zero
    \\        ldr   r3, [sp], #4           @ d
    \\        ldr   r2, [sp], #4           @ x
    \\        mul   r1, r0, r3
    \\        sub   r1, r2, r1             @ r = x - q * d: C's remainder, with x's sign
    \\        cmp   r1, #0
    \\        beq   .Lfloordiv_done        @ exact: nothing to fix
    \\
;

/// The fix-up. r0 = q, r1 = r (not 0), r3 = d. `teq` sets N to the sign
/// of r XOR d: N is set when their signs differ. Then (two instructions,
/// both conditional on mi) q goes down by one and r goes up by d.
//⟪
const floordiv_fix =
    \\        teq   r1, r3
    \\        submi r0, r0, #1
    \\        addmi r1, r1, r3
    \\
;
//|||
const floordiv_fix = ???;
//⟫

const floordiv_asm = floordiv_head ++ floordiv_fix ++
    \\.Lfloordiv_done:
    \\        ldr   pc, [sp], #4
    \\
;

/// libc's division (230), compiled by your C compiler (224-228), as
/// assembly to put in a program.
fn libcDivision(alloc: std.mem.Allocator) ![]u8 {
    var line: u32 = 0;
    return arm.cCompile(alloc, arm.libc_division, &line);
}
//@end

const testing = std.testing;

/// Runs `body` once for each (x, d) of a table. The body gets x in r4 and
/// d in r5, and leaves the quotient in r7 and the remainder in r8.
fn runTable(alloc: std.mem.Allocator, body: []const u8, table: []const [2]i32) !struct { got: [][2]i32, ran: Ran } {
    var src: std.Io.Writer.Allocating = .init(alloc);
    try src.writer.print(
        \\_start: mov   sp, #0x10000
        \\        ldr   r6, =table
        \\        ldr   r9, =results
        \\        ldr   r10, ={d}
        \\next:   ldr   r4, [r6], #4
        \\        ldr   r5, [r6], #4
        \\{s}
        \\        str   r7, [r9], #4
        \\        str   r8, [r9], #4
        \\        subs  r10, r10, #1
        \\        bne   next
        \\        swi   0
        \\        .ltorg
        \\
    , .{ table.len, body });
    try src.writer.writeAll(floordiv_asm);
    try src.writer.writeAll(try libcDivision(alloc));
    try src.writer.writeAll("        .ltorg\ntable:\n");
    for (table) |p| try src.writer.print("        .word 0x{x}, 0x{x}\n", .{ @as(u32, @bitCast(p[0])), @as(u32, @bitCast(p[1])) });
    try src.writer.print("results: .space {d}\n", .{8 * table.len});
    const ran = try runMetered(alloc, src.written(), 50_000_000);
    const flat = try alloc.alloc(i32, 2 * table.len);
    ran.words("results", flat.len, flat);
    const got = try alloc.alloc([2]i32, table.len);
    for (got, 0..) |*g, i| g.* = .{ flat[2 * i], flat[2 * i + 1] };
    return .{ .got = got, .ran = ran };
}

/// The body for a constant divisor and its plan.
fn inlineBody(alloc: std.mem.Allocator, plan: DivPlan, d: i64) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(alloc);
    try emitDivMod(&out.writer, plan, .div, d, "r7", "r4");
    try emitDivMod(&out.writer, plan, .mod, d, "r8", "r4");
    return out.written();
}

const call_body =
    \\        mov   r0, r4
    \\        mov   r1, r5
    \\        bl    __floordiv
    \\        mov   r7, r0
    \\        mov   r8, r1
;

fn expectFloor(table: []const [2]i32, got: []const [2]i32) !void {
    for (table, got) |p, g| {
        const want = [2]i32{ @intCast(@divFloor(@as(i64, p[0]), p[1])), @intCast(@mod(@as(i64, p[0]), p[1])) };
        if (g[0] != want[0] or g[1] != want[1]) {
            std.debug.print("{d} DIV {d}: got q = {d}, r = {d}; want q = {d}, r = {d}\n", .{ p[0], p[1], g[0], g[1], want[0], want[1] });
            return error.WrongDivision;
        }
    }
}

test "plans: which division needs what" {
    try testing.expectEqual(DivPlan{ .shift = 0 }, divPlan(1, -100, 100));
    try testing.expectEqual(DivPlan{ .shift = 3 }, divPlan(8, -1e9, 1e9));
    try testing.expectEqual(DivPlan{ .shift = 16 }, divPlan(65536, -std.math.inf(f64), std.math.inf(f64)));
    // the worked example
    try testing.expectEqual(DivPlan{ .magic = .{ .m = 11, .s = 5 } }, divPlan(3, 0, 11));
    // s = 3, m = 3 makes hi * e = 8 exactly 2^s, and 8 * 3 >> 3 is 3, not 2: "less than" is strict
    try testing.expectEqual(DivPlan{ .magic = .{ .m = 11, .s = 5 } }, divPlan(3, 0, 8));
    // a bigger range needs a bigger s, and so a bigger m
    const wide = divPlan(3, 0, 65535).magic;
    try testing.expect(wide.s > 5);
    // no plan without bounds, a negative dividend, or a known divisor
    try testing.expectEqual(DivPlan.call, divPlan(3, 0, std.math.inf(f64)));
    try testing.expectEqual(DivPlan.call, divPlan(3, -1, 11));
    try testing.expectEqual(DivPlan.call, divPlan(null, 0, 11));
    try testing.expectEqual(DivPlan.call, divPlan(-4, 0, 11));
    try testing.expectEqual(DivPlan.call, divPlan(0, 0, 11));
    try testing.expectEqual(DivPlan.call, divPlan(7, 0, 2147483647));
    // exact with s = 31, but x * m would need 61 bits: our mul keeps 32
    try testing.expectEqual(DivPlan.call, divPlan(3, 0, 1 << 30));
}

test "magic numbers are exact over the whole range they were proven for" {
    // every d up to 300, every dividend in 0..hi, for three ranges
    for ([_]u32{ 255, 4095, 65535 }) |hi| {
        var d: u32 = 1;
        while (d <= 300) : (d += 1) {
            const plan = divPlan(d, 0, @floatFromInt(hi));
            if (plan != .magic) continue;
            const mg = plan.magic;
            try testing.expect(@as(u64, hi) * mg.m < 1 << 32); // fits our mul
            var x: u32 = 0;
            while (x <= hi) : (x += 1) {
                if ((x *% mg.m) >> mg.s != x / d) {
                    std.debug.print("d = {d}, x = {d}: m = {d}, s = {d} gives {d}\n", .{ d, x, mg.m, mg.s, (x *% mg.m) >> mg.s });
                    return error.MagicWrong;
                }
            }
        }
    }
    // a magic plan exists for every divisor an index needs in practice
    var d: i64 = 1;
    while (d <= 300) : (d += 1) try testing.expect(divPlan(d, 0, 4095) != .call);
}

test "shifts and magic numbers, run on your emulator" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(277);
    const rand = prng.random();
    // powers of two: any sign at all
    for ([_]i32{ 1, 2, 8, 256, 512, 65536, 1 << 30 }) |d| {
        var table: std.ArrayList([2]i32) = .empty;
        for ([_]i32{ 0, 1, -1, d - 1, d, -d, -d - 1, d + 1, std.math.minInt(i32), std.math.maxInt(i32) }) |x| try table.append(alloc, .{ x, d });
        for (0..60) |_| try table.append(alloc, .{ rand.int(i32), d });
        const plan = divPlan(d, -std.math.inf(f64), std.math.inf(f64));
        try testing.expect(plan == .shift);
        try expectFloor(table.items, (try runTable(alloc, try inlineBody(alloc, plan, d), table.items)).got);
    }
    // magic: dividends in 0..hi, the ends of the range included
    var tried: usize = 0;
    for ([_]i32{ 3, 5, 6, 7, 12, 100, 255, 1000 }) |d| {
        for ([_]i32{ 11, 4095, 65535 }) |hi| {
            const plan = divPlan(d, 0, @floatFromInt(hi));
            if (plan != .magic) continue; // 7, 100, 1000 into 0..65535: no s meets both conditions
            tried += 1;
            var table: std.ArrayList([2]i32) = .empty;
            for ([_]i32{ 0, 1, @min(d - 1, hi), @min(d, hi), hi - 1, hi }) |x| try table.append(alloc, .{ x, d });
            for (0..40) |_| try table.append(alloc, .{ rand.intRangeAtMost(i32, 0, hi), d });
            try expectFloor(table.items, (try runTable(alloc, try inlineBody(alloc, plan, d), table.items)).got);
        }
    }
    try testing.expectEqual(@as(usize, 21), tried);
}

test "__floordiv: libc's division, compiled by your compiler, rounded down" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var table: std.ArrayList([2]i32) = .empty;
    const xs = [_]i32{ 0, 1, -1, 7, -7, 6, -6, 100, -100, std.math.maxInt(i32), std.math.minInt(i32) + 1, std.math.minInt(i32) };
    const ds = [_]i32{ 1, -1, 2, -2, 3, -3, 7, -7, 10, std.math.maxInt(i32), std.math.minInt(i32) };
    for (xs) |x| for (ds) |d| {
        if (x == std.math.minInt(i32) and d == -1) continue; // the one that overflows (183)
        try table.append(alloc, .{ x, d });
    };
    var prng = std.Random.DefaultPrng.init(2770);
    const rand = prng.random();
    for (0..40) |_| {
        const d = rand.intRangeAtMost(i32, -1000, 1000);
        try table.append(alloc, .{ rand.int(i32) >> 8, if (d == 0) 13 else d });
    }
    try expectFloor(table.items, (try runTable(alloc, call_body, table.items)).got);
}

test "what each plan costs, in cycles of your CPU" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // the cost of the loop around the body, measured with an empty body
    const one_row = [_][2]i32{.{ 11, 3 }};
    const empty = (try runTable(alloc, "", &one_row)).ran.meter.cycles;
    const shift = (try runTable(alloc, try inlineBody(alloc, divPlan(4, 0, 11), 4), &one_row)).ran.meter.cycles - empty;
    const magic = (try runTable(alloc, try inlineBody(alloc, divPlan(3, 0, 11), 3), &one_row)).ran.meter.cycles - empty;
    const call = (try runTable(alloc, call_body, &one_row)).ran.meter.cycles - empty;
    // q and r together: one instruction each for a shift; for magic, a
    // literal load (3), mul (2) and shift (2) for q, and the same again
    // with a sub for r
    try testing.expectEqual(@as(u64, 4), shift);
    try testing.expectEqual(@as(u64, 7 + 7 + 2 + 3 + 2), magic);
    try testing.expect(call > 50 * magic);
    std.debug.print("\nDIV and MOD by a constant: shift {d} cycles, magic {d}, a call to libc {d}\n", .{ shift, magic, call });
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

//@include fixed_point

const arm = struct {
    //@include c_lex
    //@include c_expr
    //@include c_parse
    //@include c_gen
    //@include c_lower
    //@include linker
    //@include libc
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

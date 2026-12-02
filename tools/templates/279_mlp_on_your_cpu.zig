//
// ─── Exercise 279: a neural network on the computer you built ─────────
//
// Everything meets here. A two-layer network, written as tensors (Part I's
// idea, Part V's UOps), is scheduled into kernels by rangeify (192-194),
// flattened by the linearizer (199), compiled for your ARM by 278 with
// floats as Q16.16 (276) and indexes divided without a divider (277), and
// run on your emulator (218) and on your Verilog CPU (221) in Icarus
// Verilog. The two must agree on every register after every instruction,
// and on the cycle count.
//
// Then the question every performance chapter asks (044, 202): how close
// to the machine's limit is it? A roofline needs two roofs, and for a
// machine you built you can derive them from its design instead of
// measuring them:
//
//   memory   a load is 3 cycles (221's LOAD state), a store 2. A kernel
//            must at least read each input word once and write each
//            output word once:
//                memory_cycles  = 3 * words_in + 2 * words_out
//   compute  an add is one instruction: 2 cycles. A Q16.16 multiply is
//            __fixmul's body without its call and return: 12
//            instructions, 24 cycles. (276 counted the rest.)
//                compute_cycles = 24 * muls + 2 * adds
//   bound    a kernel can't beat the larger of the two:
//                bound = max(memory_cycles, compute_cycles)
//
// On a GPU (202) the ridge point, where the two roofs meet, sits at tens
// of FLOPs per byte, and most ML kernels sit below it: memory-bound. Here,
// with a multiply costing 8 loads, the ridge is near zero and EVERY kernel
// is compute-bound. On a machine without an FPU, the multiplier is the
// bottleneck, and the place to win is the instruction count around it.
// So the last part of this exercise is an optimization, measured:
// INLINING __fixmul. A call costs `bl` and `mov pc, lr`, 4 cycles of a
// multiply's 34, and pasting the body in place of the `bl` removes them.
// It changes no result: the body uses the same registers the call did.
//
// And memory. The board has 64 KB, and the program, its data and its
// stack share it. A compiler for a small machine has to check that the
// model fits before it promises anything (MCUNet, 2020, is a whole paper
// about this). fitsInMemory refuses a program that doesn't.
//
// YOUR TASK: the roofline's bound, the ridge point, the inlining, and the
// memory check.
//
const std = @import("std");

/// The machine's costs, from 221's design and 276's count, in cycles.
const load_cycles = 3;
const store_cycles = 2;
const add_cycles = 2;
const mul_cycles = 24; // __fixmul's body: 12 instructions

const Roofline = struct { memory: u64, compute: u64 };

fn roofline(words_in: u64, words_out: u64, muls: u64, adds: u64) Roofline {
    return .{
        .memory = load_cycles * words_in + store_cycles * words_out,
        .compute = mul_cycles * muls + add_cycles * adds,
    };
}

/// The fewest cycles a kernel with this roofline can take.
fn bound(r: Roofline) u64 {
    return ⟪@max(r.memory, r.compute)|||???⟫;
}

/// Where the roofs meet, in multiply-adds per word loaded: a kernel
/// doing fewer than this per word would be memory-bound. One multiply-add
/// costs mul_cycles + add_cycles; one word costs load_cycles.
fn ridgePoint() f64 {
    return ⟪@as(f64, load_cycles) / (mul_cycles + add_cycles)|||???⟫;
}

/// The program with every `bl __fixmul` replaced by __fixmul's body
/// (without its label and its `mov pc, lr`).
fn inlineFixmul(alloc: std.mem.Allocator, source: []const u8) ![]u8 {
    const label_end = std.mem.indexOf(u8, fixmul_asm, "\n").? + 1;
    const ret = std.mem.lastIndexOf(u8, fixmul_asm, "        mov   pc, lr").?;
    const body = fixmul_asm[label_end..ret];
    return std.mem.replaceOwned(u8, alloc, source, ⟪"        bl    __fixmul\n"|||???⟫, body);
}

const ram_bytes = 0x10000;
/// What the stack needs: a kernel saves 9 registers and its spills,
/// __floordiv 3 words, and libc's __divsi3 a frame. 1 KB is plenty.
const stack_bytes = 1024;

/// error.DoesNotFit if a program of `code_bytes` (code and data) and the
/// stack don't both fit in the board's RAM.
fn fitsInMemory(code_bytes: usize) error{DoesNotFit}!void {
    if (⟪code_bytes + stack_bytes > ram_bytes|||???⟫) return error.DoesNotFit;
}

const testing = std.testing;

const Mlp = struct {
    x: *const ml.UOp,
    w1: *const ml.UOp,
    b1: *const ml.UOp,
    w2: *const ml.UOp,
    b2: *const ml.UOp,
    out: *const ml.UOp,
};

/// logits = relu(x @ w1 + b1) @ w2 + b2, for a batch of `batch` inputs.
fn mlp(g: *ml.Graph, batch: usize, n_in: usize, n_hidden: usize, n_out: usize) !Mlp {
    const x = g.buffer(0, .f32, batch * n_in);
    const w1 = g.buffer(1, .f32, n_in * n_hidden);
    const b1 = g.buffer(2, .f32, n_hidden);
    const w2 = g.buffer(3, .f32, n_hidden * n_out);
    const b2 = g.buffer(4, .f32, n_out);
    const h0 = try g.add(try gemm(g, x, w1, batch, n_in, n_hidden), try g.expand(b1, &.{batch}));
    const h = try g.alu(.max, &.{ h0, try g.expand(g.float(0), &.{ batch, n_hidden }) });
    const out = try g.add(try gemm(g, h, w2, batch, n_hidden, n_out), try g.expand(b2, &.{batch}));
    return .{ .x = x, .w1 = w1, .b1 = b1, .w2 = w2, .b2 = b2, .out = out };
}

fn argmax(row: []const f64) usize {
    return std.mem.indexOfMax(f64, row);
}

const Built = struct { prog: ArmProgram, out_buf: *const ml.UOp, calls: usize };

fn build(g: *ml.Graph, out: *const ml.UOp, feeds: []const Feed) !Built {
    const s = try ml.schedule(g, &.{out});
    return .{ .prog = try compileForArm(g, s.calls, feeds, .{}), .out_buf = s.lower.filled.get(out).?.src[0], .calls = s.calls.len };
}

/// The program, ending by loading the first `n` outputs into r0, r1, ...
/// so that the Verilog CPU's registers hold the answer, not just its RAM.
fn withReadout(alloc: std.mem.Allocator, b: *const Built, n: usize) ![]u8 {
    var tail: std.Io.Writer.Allocating = .init(alloc);
    try tail.writer.print("        ldr   r7, ={s}\n", .{b.prog.label(b.out_buf)});
    for (0..n) |i| try tail.writer.print("        ldr   r{d}, [r7, #{d}]\n", .{ i, 4 * i });
    try tail.writer.writeAll("        swi   0\n");
    return std.mem.replaceOwned(u8, alloc, b.prog.source, "        swi   0\n        .ltorg\n.Largs0", try std.mem.concat(alloc, u8, &.{ tail.written(), "        .ltorg\n.Largs0" }));
}

fn mlpFeeds(g: *ml.Graph, m: Mlp, seed: u64) ![5]Feed {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    return .{
        .{ .buf = m.x, .values = try randomReals(g.alloc, rand, ml.prod(m.x.shape), 1) },
        .{ .buf = m.w1, .values = try randomReals(g.alloc, rand, ml.prod(m.w1.shape), 1) },
        .{ .buf = m.b1, .values = try randomReals(g.alloc, rand, ml.prod(m.b1.shape), 0.5) },
        .{ .buf = m.w2, .values = try randomReals(g.alloc, rand, ml.prod(m.w2.shape), 1) },
        .{ .buf = m.b2, .values = try randomReals(g.alloc, rand, ml.prod(m.b2.shape), 0.5) },
    };
}

test "an MLP on your emulator: the interpreter's answers, the same classes" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    const batch = 6;
    const m = try mlp(&g, batch, 4, 8, 3);
    const feeds = try mlpFeeds(&g, m, 279);
    const want = try reference(&g, m.out, &feeds);
    const b = try build(&g, m.out, &feeds);
    try testing.expectEqual(2, b.calls); // the hidden layer is materialized: it's read 3 times
    const ran = try runMetered(g.alloc, b.prog.source, 1_000_000);
    const got = try readBuffer(g.alloc, &ran, &b.prog, b.out_buf);
    // Error: each hidden value is 4 products (276's bound with |a|, |b| <= 1:
    // 2^-16 + 2^-16 each) plus a rounded bias; the outputs repeat that
    // over 8 hidden values, each weighted by |w2| <= 1.
    const hidden_err = 4 * 2.0 / 65536.0 + 0.5 / 65536.0;
    const tol = 8 * (hidden_err + (4 * 1.0 + 0.5 + 1) * 1.0 / 131072.0 + 1.0 / 65536.0) + 0.5 / 65536.0;
    var worst: f64 = 0;
    for (want, got) |w, v| {
        try testing.expectApproxEqAbs(w, v, tol);
        worst = @max(worst, @abs(w - v));
    }
    for (0..batch) |i| try testing.expectEqual(argmax(want[3 * i ..][0..3]), argmax(got[3 * i ..][0..3]));
    std.debug.print("\nMLP 4-8-3, batch {d}: {d} cycles, largest error {e:.2} (bound {e:.2})\n", .{ batch, ran.meter.cycles, worst, tol });
}

test "the same MLP on your Verilog CPU, to the register and the cycle" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    const m = try mlp(&g, 2, 4, 8, 3);
    const feeds = try mlpFeeds(&g, m, 2790);
    const want = try reference(&g, m.out, &feeds);
    const b = try build(&g, m.out, &feeds);
    const source = try withReadout(g.alloc, &b, 6);
    const ran = try runMetered(g.alloc, source, 1_000_000);
    // the logits are in r0..r5 now, on the emulator
    for (0..6) |i| try testing.expectApproxEqAbs(want[i], fromFix(@bitCast(ran.cpu.r[i])), 1e-3);
    // cosim checks every register after every instruction: so the Verilog's r0..r5 hold them too
    const sim = try arm.cosim(arm.arm_cpu, source);
    try testing.expectEqual(ran.meter.instructions, sim.instructions);
    try testing.expectEqual(ran.meter.cycles, sim.cycles);
    std.debug.print("\nMLP 4-8-3, batch 2, on the Verilog CPU: {d} instructions, {d} cycles, logits", .{ sim.instructions, sim.cycles });
    for (0..6) |i| std.debug.print(" {d:.4}", .{fromFix(@bitCast(ran.cpu.r[i]))});
    std.debug.print("\n", .{});
}

test "a roofline for a machine you built" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(27900);
    const rand = prng.random();

    // the roofs
    try testing.expectEqual(@as(u64, 300), bound(roofline(100, 0, 0, 50)));
    try testing.expectEqual(@as(u64, 2400 + 100), bound(roofline(100, 0, 100, 50)));
    try testing.expectEqual(@as(u64, 60), bound(roofline(10, 15, 0, 0)));
    try testing.expectApproxEqAbs(@as(f64, 3.0 / 26.0), ridgePoint(), 1e-12);

    const Case = struct { name: []const u8, out: *const ml.UOp, feeds: []const Feed, roof: Roofline, muls: u64, mads_per_word: f64 };
    var cases: std.ArrayList(Case) = .empty;
    {
        // elementwise: y = x * w + x, 256 elements
        const n = 256;
        const x = g.buffer(0, .f32, n);
        const w = g.buffer(1, .f32, n);
        const y = try g.add(try g.mul(x, w), x);
        const f = try g.alloc.dupe(Feed, &.{ .{ .buf = x, .values = try randomReals(g.alloc, rand, n, 2) }, .{ .buf = w, .values = try randomReals(g.alloc, rand, n, 2) } });
        try cases.append(g.alloc, .{ .name = "elementwise x*w+x, 256", .out = y, .feeds = f, .roof = roofline(2 * n, n, n, n), .muls = n, .mads_per_word = 0.5 });
    }
    {
        // a reduction: 16 row sums of 16
        const x = g.buffer(2, .f32, 256);
        const y = try g.reduce(try g.permute(try g.reshape(x, &.{ 16, 16 }), &.{ 1, 0 }), .add, 1);
        const f = try g.alloc.dupe(Feed, &.{.{ .buf = x, .values = try randomReals(g.alloc, rand, 256, 2) }});
        try cases.append(g.alloc, .{ .name = "row sums 16x16", .out = y, .feeds = f, .roof = roofline(256, 16, 0, 240), .muls = 0, .mads_per_word = 0 });
    }
    {
        // a matmul: 8x8 @ 8x8
        const a = g.buffer(3, .f32, 64);
        const bm = g.buffer(4, .f32, 64);
        const y = try gemm(&g, a, bm, 8, 8, 8);
        const f = try g.alloc.dupe(Feed, &.{ .{ .buf = a, .values = try randomReals(g.alloc, rand, 64, 2) }, .{ .buf = bm, .values = try randomReals(g.alloc, rand, 64, 2) } });
        try cases.append(g.alloc, .{ .name = "matmul 8x8x8", .out = y, .feeds = f, .roof = roofline(128, 64, 512, 448), .muls = 512, .mads_per_word = 4 });
    }
    std.debug.print("\n{s:<24} {s:>9} {s:>8} {s:>8} {s:>8} {s:>7} {s:>9}\n", .{ "kernel", "mads/word", "memory", "compute", "cycles", "of roof", "inlined" });
    for (cases.items) |c| {
        const want = try reference(&g, c.out, c.feeds);
        const b = try build(&g, c.out, c.feeds);
        const ran = try runMetered(g.alloc, b.prog.source, 10_000_000);
        const fast = try runMetered(g.alloc, try inlineFixmul(g.alloc, b.prog.source), 10_000_000);
        const got = try readBuffer(g.alloc, &ran, &b.prog, b.out_buf);
        const got_fast = try readBuffer(g.alloc, &fast, &b.prog, b.out_buf);
        try testing.expectEqualSlices(f64, got, got_fast); // inlining changes no bit
        for (want, got) |w, v| try testing.expectApproxEqAbs(w, v, 1e-2);
        // the roofline is a LOWER bound: nothing beats it
        try testing.expect(ran.meter.cycles >= bound(c.roof));
        try testing.expect(fast.meter.cycles >= bound(c.roof));
        // a kernel with any multiplies at all is compute-bound here
        if (c.mads_per_word > 0) {
            try testing.expect(c.mads_per_word > ridgePoint());
            try testing.expect(c.roof.compute > c.roof.memory);
        }
        // and inlining saves exactly the call and the return of each multiply
        try testing.expectEqual(ran.meter.cycles - 4 * c.muls, fast.meter.cycles);
        std.debug.print("{s:<24} {d:>9.2} {d:>8} {d:>8} {d:>8} {d:>6.0}% {d:>9}\n", .{ c.name, c.mads_per_word, c.roof.memory, c.roof.compute, ran.meter.cycles, 100 * @as(f64, @floatFromInt(bound(c.roof))) / @as(f64, @floatFromInt(ran.meter.cycles)), fast.meter.cycles });
    }
}

test "inlining a multiply saves its call and its return, 4 cycles each" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(279000);
    const n = 50;
    const x = g.buffer(0, .f32, n);
    const w = g.buffer(1, .f32, n);
    const y = try g.mul(x, w);
    const feeds = [_]Feed{ .{ .buf = x, .values = try randomReals(g.alloc, prng.random(), n, 2) }, .{ .buf = w, .values = try randomReals(g.alloc, prng.random(), n, 2) } };
    const b = try build(&g, y, &feeds);
    const inlined = try inlineFixmul(g.alloc, b.prog.source);
    // the call is gone from the kernel, and __fixmul itself is still there, unused
    try testing.expect(std.mem.indexOf(u8, inlined, "bl    __fixmul") == null);
    try testing.expect(std.mem.indexOf(u8, inlined, "__fixmul:") != null);
    const slow = try runMetered(g.alloc, b.prog.source, 1_000_000);
    const fast = try runMetered(g.alloc, inlined, 1_000_000);
    try testing.expectEqual(slow.meter.cycles - 4 * n, fast.meter.cycles);
    try testing.expectEqualSlices(f64, try readBuffer(g.alloc, &slow, &b.prog, b.out_buf), try readBuffer(g.alloc, &fast, &b.prog, b.out_buf));
}

test "64 KB: what fits, and what doesn't" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = ml.Graph.init(arena.allocator());
    try fitsInMemory(0x10000 - stack_bytes);
    try testing.expectError(error.DoesNotFit, fitsInMemory(0x10000 - stack_bytes + 1));
    try testing.expectError(error.DoesNotFit, fitsInMemory(0x10000));
    // the MLP fits with room to spare
    const m = try mlp(&g, 6, 4, 8, 3);
    const small = try build(&g, m.out, &try mlpFeeds(&g, m, 1));
    const small_bytes = (try arm.assemble(g.alloc, small.prog.source, 0, null)).code.len;
    try fitsInMemory(small_bytes);
    // a 64-256-10 network (MNIST, downsampled to 8x8) does not: its
    // 18944 weights alone are 74 KB
    const big = try mlp(&g, 1, 64, 256, 10);
    const s = try ml.schedule(&g, &.{big.out});
    const prog = try compileForArm(&g, s.calls, &.{}, .{});
    const big_bytes = (try arm.assemble(g.alloc, prog.source, 0, null)).code.len;
    try testing.expectError(error.DoesNotFit, fitsInMemory(big_bytes));
    std.debug.print("\nMLP 4-8-3: {d} bytes of 65536. MLP 64-256-10: {d} bytes, refused.\n", .{ small_bytes, big_bytes });
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

//@include fixed_point
//@include divide
//@include arm_backend
//@include arm_backend_test

const ml = struct {
    //@include dtypes
    //@include uop_core
    //@include uop_rules
    //@include alu
    //@include substitute
    //@include bounds
    //@include uir_parse
    //@include uir_print
    //@include interp
    //@include interp_movement
    //@include symbolic
    //@include movement_ranges
    //@include rangeify_walk
    //@include rangeify_lower
    //@include kernels
    //@include render_c
    //@include linearize_uops
};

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

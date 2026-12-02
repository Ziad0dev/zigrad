//
// ─── Exercise 251: a ResNet block, through your compiler ──────────────
//
// The other half of week 6 is inference: "run LLM/ResNet inference",
// with "timing starts to really matter". A ResNet (He et al., 2015) is a
// stack of basic blocks:
//
//     y = relu(bn2(conv2(relu(bn1(conv1(x))))) + x)
//
// two 3x3 convolutions, each followed by BatchNorm, and the block's
// input added back at the end (the residual, 115).
//
// The convolution is built the way 020 built it and tinygrad's conv2d
// still does (_pool in tinygrad/tensor.py): out of movement ops. PAD the
// image by 1 on each side, then cut out the 3x3 = 9 shifted copies of it,
// one SHRINK each: tap (i, j) is the padded image starting at row i,
// column j. STACK them into [9, C, H, W]. A 3x3 conv is then a matmul:
// multiply by the weights lined up as [9, C, Co, H, W] (taps and input
// channels in FRONT, so a REDUCE can pop both, 182) and sum:
//
//     out[co, y, x] = sum over tap, c of taps[tap, c, y, x] * w[co, c, tap]
//
// Nothing here is a convolution op. It's PAD, SHRINK, STACK, EXPAND,
// PERMUTE, MUL and REDUCE, and rangeify turns it into one loop nest: the
// shifted reads become index arithmetic (191), the padding a WHERE (193).
//
// BatchNorm at inference is a fixed scale and shift per channel (084):
// bn(z) = gamma * (z - mean) / sqrt(var + eps) + beta, with the running
// mean and var. A scale after a linear op can move INTO it. With
// s = gamma / sqrt(var + eps):
//
//     bn(conv(x, w)) = conv(x, w * s) + (beta - mean * s)
//
// so each BatchNorm disappears into its conv's weights and a bias, once,
// when the model is loaded. Every inference engine does this fold. (The
// sqrt is done once here, on the CPU, in Zig: it's loading, not a
// kernel.)
//
// What's left for the compiler is conv, bias, relu, conv, bias, add,
// relu. Count the kernels before you run the test. The first conv's
// output is read by nine taps at nine different offsets, so rangeify
// must realize it (192). Everything else fuses. It is also slow, under
// 1 GFLOPS where this was written: the STACK is a chain of nine WHEREs
// (193) inside the innermost loop, and nothing is blocked or vectorized.
// Making it fast is week 7's work (196-200).
//
// YOUR TASK: the taps and the weights in conv3x3(), the BatchNorm fold,
// and the residual add.
//
const std = @import("std");

/// A 3x3 convolution, stride 1, padding 1, of x [C, H, W] with weights
/// w, a flat BUFFER laid out [Co, C, 3, 3] (020's layout). Returns [Co, H, W].
fn conv3x3(g: *Graph, x: *const UOp, w: *const UOp) !*const UOp {
    const c = x.shape[0];
    const h = x.shape[1];
    const wd = x.shape[2];
    const co = prod(w.shape) / (c * 9);
    const xp = try g.pad(x, &.{ 0, 1, 1 }, &.{ c, h + 2, wd + 2 });
    var taps: [9]*const UOp = undefined;
    for (0..3) |i| for (0..3) |j| {
        taps[i * 3 + j] = try g.shrink(xp, ⟪&.{ 0, i, j }|||???⟫, &.{ c, h, wd });
    };
    const stacked = try g.stack(&taps); //                                 [9, C, H, W]
    const t6 = try g.permute(try g.expand(stacked, &.{co}), &.{ 1, 2, 0, 3, 4 }); // [9, C, Co, H, W]
    // w as [Co, C, 9], turned to [9, C, Co], then repeated over every pixel
    const w3 = try g.permute(try g.reshape(w, &.{ co, c, 9 }), ⟪&.{ 2, 1, 0 }|||???⟫);
    const w6 = try g.permute(try g.expand(w3, &.{ h, wd }), &.{ 2, 3, 4, 0, 1 }); // [9, C, Co, H, W]
    return g.reduce(try g.mul(t6, w6), .add, 2);
}

/// z + bias[co] at every pixel of z [Co, H, W].
fn addBias(g: *Graph, z: *const UOp, bias: *const UOp) !*const UOp {
    return g.add(z, try g.permute(try g.expand(bias, z.shape[1..]), &.{ 2, 0, 1 }));
}

fn relu(g: *Graph, z: *const UOp) !*const UOp {
    return g.alu(.max, &.{ z, try full(g, 0, z.shape) });
}

/// A BatchNorm's numbers at inference, per channel.
const BatchNorm = struct { gamma: []const f32, beta: []const f32, mean: []const f32, variance: []const f32 };
const bn_eps = 1e-5;

/// Fold bn into the conv before it: scale each output channel's weights
/// (w is [Co, C*9], in place) and return that conv's new bias.
fn foldBatchNorm(alloc: std.mem.Allocator, w: []f32, bn: BatchNorm) ![]f32 {
    const co = bn.gamma.len;
    const per = w.len / co;
    const bias = try alloc.alloc(f32, co);
    for (0..co) |o| {
        const s = bn.gamma[o] / @sqrt(bn.variance[o] + bn_eps);
        for (w[o * per ..][0..per]) |*v| v.* *= ⟪s|||???⟫;
        bias[o] = ⟪bn.beta[o] - bn.mean[o] * s|||???⟫;
    }
    return bias;
}

/// The basic block, with both BatchNorms already folded in.
fn basicBlock(g: *Graph, x: *const UOp, w1: *const UOp, b1: *const UOp, w2: *const UOp, b2: *const UOp) !*const UOp {
    const a = try relu(g, try addBias(g, try conv3x3(g, x, w1), b1));
    const z = try addBias(g, try conv3x3(g, a, w2), b2);
    return relu(g, ⟪try g.add(z, x)|||???⟫);
}

const testing = std.testing; // (not `t`: Conv2d below uses that name)

fn fillRandom(rand: std.Random, xs: []f32, s: f32) void {
    for (xs) |*v| v.* = (rand.float(f32) * 2 - 1) * s;
}

/// 020's convolution, in f64 (Conv2d's im2col): out [Co, H*W].
fn refConv(alloc: std.mem.Allocator, x: []const f64, w: []const f64, c: usize, co: usize, h: usize, wd: usize) ![]f64 {
    const cv: Conv2d = .{ .cin = c, .cout = co, .k = 3, .pad = 1 };
    const cols = try alloc.alloc(f64, c * 9 * h * wd);
    const out = try alloc.alloc(f64, co * h * wd);
    cv.forward(w, x, h, wd, cols, out);
    return out;
}

fn toF64(alloc: std.mem.Allocator, xs: []const f32) ![]f64 {
    const o = try alloc.alloc(f64, xs.len);
    for (o, xs) |*d, s| d.* = s;
    return o;
}

test "a 3x3 convolution out of movement ops, against 020's" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const c = 3;
    const co = 5;
    const h = 6;
    const wd = 7; // not square: rows and columns can't be swapped unnoticed
    const xb = g.buffer(0, .f32, c * h * wd);
    const wb = g.buffer(1, .f32, co * c * 9);
    const y = try conv3x3(&g, try g.reshape(xb, &.{ c, h, wd }), wb);
    try testing.expectEqualSlices(usize, &.{ co, h, wd }, y.shape);
    const s = try schedule(&g, &.{y});
    try testing.expectEqual(1, s.calls.len);
    var p = try Program.init(&g, s.calls);
    defer p.deinit();
    var prng = std.Random.DefaultPrng.init(251);
    fillRandom(prng.random(), p.array(xb), 1);
    fillRandom(prng.random(), p.array(wb), 1);
    p.run();
    const want = try refConv(g.alloc, try toF64(g.alloc, p.array(xb)), try toF64(g.alloc, p.array(wb)), c, co, h, wd);
    for (want, p.array(s.lower.filled.get(y).?)) |w, v| try testing.expectApproxEqAbs(w, v, 1e-4);
}

test "BatchNorm folds into the conv" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(2);
    const rand = prng.random();
    const c = 2;
    const co = 3;
    const h = 4;
    const wd = 5;
    const x = try alloc.alloc(f32, c * h * wd);
    const w = try alloc.alloc(f32, co * c * 9);
    fillRandom(rand, x, 1);
    fillRandom(rand, w, 1);
    const bn: BatchNorm = .{ .gamma = &.{ 1.5, -0.5, 2 }, .beta = &.{ 0.1, 0.2, -0.3 }, .mean = &.{ 0.3, -1, 0 }, .variance = &.{ 4, 0.25, 1 } };
    // conv, then BatchNorm, the long way
    const z = try refConv(alloc, try toF64(alloc, x), try toF64(alloc, w), c, co, h, wd);
    const folded_w = try alloc.dupe(f32, w);
    const bias = try foldBatchNorm(alloc, folded_w, bn);
    const zf = try refConv(alloc, try toF64(alloc, x), try toF64(alloc, folded_w), c, co, h, wd);
    for (0..co) |o| {
        for (0..h * wd) |q| {
            const want = bn.gamma[o] * (z[o * h * wd + q] - bn.mean[o]) / @sqrt(bn.variance[o] + bn_eps) + bn.beta[o];
            try testing.expectApproxEqAbs(want, zf[o * h * wd + q] + bias[o], 1e-5);
        }
    }
}

test "a ResNet basic block: two kernels, timed" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const io = testing.io;
    const c = 32;
    const h = 28;
    const wd = 28;
    const xb = g.buffer(0, .f32, c * h * wd);
    const w1 = g.buffer(1, .f32, c * c * 9);
    const b1 = g.buffer(2, .f32, c);
    const w2 = g.buffer(3, .f32, c * c * 9);
    const b2 = g.buffer(4, .f32, c);
    const x = try g.reshape(xb, &.{ c, h, wd });
    const y = try basicBlock(&g, x, w1, b1, w2, b2);
    const s = try schedule(&g, &.{y});
    // conv1's output is read at nine offsets: a buffer. All else fuses
    try testing.expectEqual(2, s.calls.len);
    var p = try Program.init(&g, s.calls);
    defer p.deinit();

    // a model as it's loaded: random weights and BatchNorm statistics, folded
    var prng = std.Random.DefaultPrng.init(3);
    const rand = prng.random();
    const raw = [2][]f32{ try g.alloc.alloc(f32, c * c * 9), try g.alloc.alloc(f32, c * c * 9) };
    for (raw) |r| fillRandom(rand, r, 0.1);
    var stats: [2][4][]f32 = undefined;
    for (&stats) |*st| for (st, 0..) |*v, k| {
        v.* = try g.alloc.alloc(f32, c);
        for (v.*) |*e| e.* = switch (k) {
            0 => 0.5 + rand.float(f32), //    gamma
            1 => rand.float(f32) - 0.5, //    beta
            2 => rand.float(f32) - 0.5, //    mean
            else => 0.5 + rand.float(f32), // variance
        };
    };
    for ([2]*const UOp{ w1, w2 }, [2]*const UOp{ b1, b2 }, raw, stats) |wu, bu, r, st| {
        const fw = p.array(wu);
        @memcpy(fw, r);
        const bias = try foldBatchNorm(g.alloc, fw, .{ .gamma = st[0], .beta = st[1], .mean = st[2], .variance = st[3] });
        @memcpy(p.array(bu), bias);
    }
    fillRandom(rand, p.array(xb), 1);

    var best: f64 = std.math.inf(f64);
    for (0..5) |_| {
        const t0 = std.Io.Timestamp.now(io, .awake);
        p.run();
        const dt = t0.durationTo(std.Io.Timestamp.now(io, .awake));
        best = @min(best, @as(f64, @floatFromInt(dt.nanoseconds)) * 1e-9);
    }
    const got = p.array(s.lower.filled.get(y).?);

    // the reference: unfolded weights, conv, BatchNorm, relu, conv,
    // BatchNorm, add, relu, all in f64
    const xs = try toF64(g.alloc, p.array(xb));
    const n = h * wd;
    const z1 = try refConv(g.alloc, xs, try toF64(g.alloc, raw[0]), c, c, h, wd);
    for (0..c) |o| for (z1[o * n ..][0..n]) |*v| {
        v.* = @max(0, stats[0][0][o] * (v.* - stats[0][2][o]) / @sqrt(stats[0][3][o] + bn_eps) + stats[0][1][o]);
    };
    const z2 = try refConv(g.alloc, z1, try toF64(g.alloc, raw[1]), c, c, h, wd);
    for (0..c) |o| for (z2[o * n ..][0..n], xs[o * n ..][0..n], got[o * n ..][0..n]) |v, xv, gv| {
        const want = @max(0, stats[1][0][o] * (v - stats[1][2][o]) / @sqrt(stats[1][3][o] + bn_eps) + stats[1][1][o] + xv);
        try testing.expectApproxEqAbs(want, gv, 1e-3 * @max(1, @abs(want)));
    };
    const flops = 2 * (2.0 * 9 * c * c * h * wd);
    std.debug.print(
        \\
        \\a ResNet basic block, {d} channels at {d}x{d}, BatchNorm folded in:
        \\  {d} kernels, {d:.3} ms, {d:.2} GFLOPS (best of 5)
        \\
    , .{ c, h, wd, s.calls.len, best * 1e3, flops / best * 1e-9 });
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

//@include conv2d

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

//@include autodiff

//@include autodiff_movement

//@include c_program

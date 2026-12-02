//
// ─── Exercise 264: tensor parallelism, through the compiler ───────────
//
// 263 split the batch. When one layer's weights don't fit on a device,
// split the weights instead (138). Megatron-LM's MLP, y = relu(x A) B,
// does it with one all-reduce, by choosing the axes well:
//
//     A (K, H) by COLUMNS, axis 1     each device: K x H/N of A
//     B (H, M) by ROWS,    axis 0     each device: H/N x M of B
//
// 138 worked out by hand why that works. Now the rules of 261 work it out
// for any layout you try, and you can compare layouts by what they make
// the compiler do. Follow the axes, for x held whole by every device:
//
//   x A      A's column axis H isn't contracted: h = x A comes out
//            sharded on axis 1, no communication (a column-parallel
//            matmul: each device computes its own columns of h).
//   relu     elementwise: still axis 1, still no communication. This is
//            why the columns come first: a nonlinearity can't be applied
//            to partial sums, but it can to whole columns.
//   h B      h's axis 1 is the contracted axis, and so is B's axis 0: the
//            reduce pops the sharded axis, so each device holds a partial
//            y, and one all-reduce of B x M numbers finishes it.
//
// Try the other layouts (the tests do): A by rows makes x A the partial
// one, so the all-reduce comes BEFORE the relu, and is of h, H numbers
// per row instead of M (H is usually 4M); then B by columns leaves y
// split, to be gathered. Both by columns can't run at all: h B would
// multiply h split on H by B split on M, two different axes, and 261
// refuses to reshard. tinygrad's LLM server uses Megatron's layout for
// tensor parallelism: the shard rules in tinygrad/llm/model.py put
// attn_q, attn_k, attn_v, ffn_gate and ffn_up on axis 0, and attn_output
// and ffn_down on axis 1. (A weight there is stored (out, in) and applied
// as x W^T, so its axis 0 is A's columns here, and its axis 1 B's rows.)
//
// The test checks everything against the 1-device run: bit for bit on
// integers, and within rounding for floats, where the all-reduce adds the
// partial ys in another order than one long sum over H.
//
// YOUR TASK: the Megatron layout, and the relu's zero.
//
const std = @import("std");

//@export tensor_parallel
const Layout = struct { a_axis: ?usize, b_axis: ?usize };

/// Megatron-LM's: A by columns, B by rows.
const megatron: Layout = .{ .a_axis = ⟪1|||???⟫, .b_axis = ⟪0|||???⟫ };

/// The MLP's weights on the devices, in a layout. Slots 1 and 2.
fn mlpWeights(sh: *Sharder, layout: Layout, k: usize, h: usize, m: usize) Error![2]Multi {
    const a = if (layout.a_axis) |ax| try sh.shard(1, .f32, &.{ k, h }, ax) else try sh.replicate(1, .f32, &.{ k, h });
    const b = if (layout.b_axis) |ax| try sh.shard(2, .f32, &.{ h, m }, ax) else try sh.replicate(2, .f32, &.{ h, m });
    return .{ a, b };
}

/// relu(x a) b, and h = relu(x a) on the way.
fn mlp(sh: *Sharder, x: Multi, a: Multi, b: Multi) Error![2]Multi {
    const g = sh.g;
    const xa = try matmulMulti(sh, x, a);
    // relu: max with a zero the whole size of xa, which every device holds
    const zero = sh.everywhere(try g.expand(g.float(0), ⟪xa.shape(g)|||???⟫));
    const h = try aluMulti(sh, .max, &.{ xa, zero });
    return .{ try matmulMulti(sh, h, b), h };
}
//@end

const t = std.testing;

const BT = 4;
const K = 6;
const H = 8;
const M = 2;

fn sample(g: *Graph, rand: std.Random, n: usize, ints: bool) []f64 {
    const out = g.alloc.alloc(f64, n) catch unreachable;
    for (out) |*v| v.* = if (ints) @floatFromInt(rand.intRangeAtMost(i32, -3, 3)) else @as(f32, rand.float(f32) * 2 - 1);
    return out;
}

const Result = struct { y: []f64, h: []f64, collectives: usize, reduced: usize, y_axis: ?usize, h_axis: ?usize };

/// Run the MLP on ndev devices in a layout. `reduced`: how many numbers
/// the all-reduces combine, summed over them.
fn runMlp(g: *Graph, ndev: usize, layout: Layout, xd: []const f64, ad: []const f64, bd: []const f64) !Result {
    var sh = Sharder.init(g, ndev);
    var cl = Cluster.init(g, ndev);
    const x = try sh.replicate(0, .f32, &.{ BT, K });
    const w = try mlpWeights(&sh, layout, K, H, M);
    cl.put(x, xd);
    cl.put(w[0], ad);
    cl.put(w[1], bd);
    const out = try mlp(&sh, x, w[0], w[1]);
    var reduced: usize = 0;
    for (sh.collectives.items) |c| reduced += prod(c.out.shape);
    return .{
        .y = try realize(&sh, &cl, out[0], .ring),
        .h = try realize(&sh, &cl, out[1], .ring),
        .collectives = sh.collectives.items.len,
        .reduced = reduced,
        .y_axis = out[0].axis,
        .h_axis = out[1].axis,
    };
}

/// The MLP in f64, by hand.
fn handMlp(xd: []const f64, ad: []const f64, bd: []const f64) [BT * M]f64 {
    var y: [BT * M]f64 = @splat(0);
    for (0..BT) |i| for (0..H) |j| {
        var s: f64 = 0;
        for (0..K) |k| s += xd[i * K + k] * ad[k * H + j];
        for (0..M) |c| y[i * M + c] += @max(s, 0) * bd[j * M + c];
    };
    return y;
}

test "Megatron's layout: h stays split, one all-reduce of y" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(264);
    const xd = sample(&g, prng.random(), BT * K, true);
    const ad = sample(&g, prng.random(), K * H, true);
    const bd = sample(&g, prng.random(), H * M, true);
    const want = try runMlp(&g, 1, .{ .a_axis = null, .b_axis = null }, xd, ad, bd);
    try t.expectEqual(0, want.collectives);
    for (handMlp(xd, ad, bd), want.y) |w, v| try t.expectEqual(w, v);
    for ([_]usize{ 2, 4 }) |n| {
        const r = try runMlp(&g, n, megatron, xd, ad, bd);
        try t.expectEqual(1, r.h_axis); // the columns of h, one block per device
        try t.expectEqual(null, r.y_axis);
        try t.expectEqual(1, r.collectives);
        try t.expectEqual(BT * M, r.reduced); //  y, not h
        try t.expectEqualSlices(f64, want.y, r.y);
        try t.expectEqualSlices(f64, want.h, r.h);
    }
}

test "the other layouts, and what they cost" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(5);
    const xd = sample(&g, prng.random(), BT * K, true);
    const ad = sample(&g, prng.random(), K * H, true);
    const bd = sample(&g, prng.random(), H * M, true);
    const want = try runMlp(&g, 1, .{ .a_axis = null, .b_axis = null }, xd, ad, bd);
    // A by rows, B by columns: the all-reduce is of h, before the relu, and y comes out split
    const rc = try runMlp(&g, 2, .{ .a_axis = 0, .b_axis = 1 }, xd, ad, bd);
    try t.expectEqual(1, rc.collectives);
    try t.expectEqual(BT * H, rc.reduced);
    try t.expectEqual(null, rc.h_axis);
    try t.expectEqual(1, rc.y_axis);
    try t.expectEqualSlices(f64, want.y, rc.y);
    // A by rows, B whole: the same all-reduce, and every device does all of h B
    const rw = try runMlp(&g, 2, .{ .a_axis = 0, .b_axis = null }, xd, ad, bd);
    try t.expectEqual(BT * H, rw.reduced);
    try t.expectEqual(null, rw.y_axis);
    try t.expectEqualSlices(f64, want.y, rw.y);
    // only B split: x A is computed whole on every device, then like Megatron's second half
    const wb = try runMlp(&g, 2, .{ .a_axis = null, .b_axis = 0 }, xd, ad, bd);
    try t.expectEqual(1, wb.collectives);
    try t.expectEqualSlices(f64, want.y, wb.y);
    // both by columns: h is split on H, B on M; 261 won't reshard
    try t.expectError(error.Spec, runMlp(&g, 2, .{ .a_axis = 1, .b_axis = 1 }, xd, ad, bd));
}

test "random floats: within rounding of one device" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(64);
    const xd = sample(&g, prng.random(), BT * K, false);
    const ad = sample(&g, prng.random(), K * H, false);
    const bd = sample(&g, prng.random(), H * M, false);
    const want = try runMlp(&g, 1, .{ .a_axis = null, .b_axis = null }, xd, ad, bd);
    for (handMlp(xd, ad, bd), want.y) |w, v| try t.expectApproxEqAbs(w, v, 1e-5);
    for ([_]usize{ 2, 4 }) |n| {
        const r = try runMlp(&g, n, megatron, xd, ad, bd);
        // h never went through an all-reduce: the same sums, the same bits
        try t.expectEqualSlices(f64, want.h, r.h);
        for (want.y, r.y) |w, v| try t.expectApproxEqAbs(w, v, 1e-5);
    }
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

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

//@include multi_core

//@include multi_rules

//@include allreduce_plans

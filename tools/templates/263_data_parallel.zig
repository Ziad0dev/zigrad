//
// ─── Exercise 263: data-parallel training, through the compiler ───────
//
// 053 did data parallelism by hand: split the batch, compute each
// device's gradient, average them, apply the same update everywhere. Now
// write the training step ONCE, as an ordinary tensor program, shard the
// batch, and let 261's rules and 262's all-reduce do the rest. That is
// what tinygrad's data-parallel training is: its MNIST and ResNet
// examples (examples/beautiful_mnist_multigpu.py, and the GPUS= setting
// of examples/mlperf/model_train.py) shard each batch with
// Xt.shard_(GPUS, axis=0), put a whole copy of every weight on every GPU
// with x.to_(GPUS), and run the same train step as on one GPU.
//
// The model is linear regression, y = x w, with a mean squared error:
//
//     x (B, K), t (B, M) sharded on the batch axis; w (K, M) whole
//     err   = x w - t                      (B, M), sharded on axis 0
//     grad  = x^T err * 2 / (B M)           (K, M)
//     w'    = w - lr * grad
//
// Follow the batch axis through the gradient. x^T is (K, B), sharded on
// axis 1; x^T err contracts B, the sharded axis, so 261's reduceMulti
// says: partial sums on each device, then an all-reduce. Nobody wrote
// "all-reduce the gradients": it falls out of where the batch went. And
// it is an all-reduce of K * M numbers, the gradient, never of the B * M
// activations. Everything after it (the update) is on values every
// device holds whole, so every device computes the same new w, and 262's
// plans leave every device with the same bits: the copies never drift.
//
// One detail is easy to get wrong. The all-reduce SUMS the devices'
// partial gradients. So the 1 / B of the mean must be the WHOLE batch's
// B, not the B / N rows one device holds; with the local B, the gradient
// comes out N times too big. (053 weighed slices by their share for the
// same reason.)
//
// How close is it to training on one device? Each device sums its own
// rows, and the all-reduce adds those sums: another order of the same
// additions (146). With integer data and a power-of-two B M, every
// number is exact and the step matches bit for bit. With random floats
// the runs agree to within rounding, step after step (the tests check
// 1e-5 after 25 steps), and the devices agree with each other exactly.
//
// YOUR TASK: the transpose in the gradient, the whole batch size, and
// writing the new weights into every device's own copy.
//
const std = @import("std");

//@export data_parallel
/// One SGD step of linear regression, as a program over sharded values:
/// new_w = w - lr * grad, with grad = x^T (x w - t) * 2 / (B M) built with
/// 261's matmulMulti, and loss = the mean of (x w - t)^2 over all B M
/// numbers, a scalar (flatten err^2, reduce it, scale it).
const TrainStep = struct { new_w: Multi, loss: Multi, grad: Multi };

fn sgdStep(sh: *Sharder, x: Multi, tgt: Multi, w: Multi, lr: f64) Error!TrainStep {
    const g = sh.g;
    const y = try matmulMulti(sh, x, w);
    const ys = y.shape(g);
    const err = try aluMulti(sh, .add, &.{ y, try aluMulti(sh, .mul, &.{ tgt, sh.everywhere(try g.expand(g.float(-1), ys)) }) });
    // the mean is over the WHOLE batch: the all-reduce adds the devices' sums
    const batch = ⟪x.shape(g)[0]|||???⟫;
    const scale: f64 = 2.0 / @as(f64, @floatFromInt(batch * ys[1]));
    const dy = try aluMulti(sh, .mul, &.{ err, sh.everywhere(try g.expand(g.float(scale), ys)) });
    const grad = try matmulMulti(sh, try permuteMulti(sh, x, ⟪&.{ 1, 0 }|||???⟫), dy);
    const ws = w.shape(g);
    const new_w = try aluMulti(sh, .add, &.{ w, try aluMulti(sh, .mul, &.{ grad, sh.everywhere(try g.expand(g.float(-lr), ws)) }) });
    // the loss, for watching: mean of err^2, over everything
    const sq = try aluMulti(sh, .mul, &.{ err, err });
    const flat = try reshapeMulti(sh, sq, &.{ys[0] * ys[1]});
    const mean = try aluMulti(sh, .mul, &.{ try reduceMulti(sh, flat, .add, 1), sh.everywhere(g.float(scale / 2)) });
    return .{ .new_w = new_w, .loss = mean, .grad = grad };
}

/// Run the step: its all-reduces, then every device's own new weights,
/// written into its own copy of w. The loss before the step.
fn train(sh: *Sharder, cl: *Cluster, st: TrainStep, w: Multi, algo: Algo) (RunError || error{OutOfMemory})!f64 {
    const loss = (try realize(sh, cl, st.loss, algo))[0];
    _ = try sync(sh, cl, st.new_w.local, algo);
    var wbuf = w.local;
    while (wbuf.op == .reshape) wbuf = wbuf.src[0];
    // every device computes its new w first, then each overwrites its own
    const fresh = try cl.g.alloc.alloc([]f64, sh.devices());
    for (fresh, 0..) |*f, d| f.* = try cl.realizeOn(sh, st.new_w, d);
    for (fresh, 0..) |f, d| @memcpy(cl.storage(⟪d|||???⟫, wbuf), f);
    return loss;
}
//@end

const t = std.testing;

const B = 8;
const K = 4;
const M = 2;

const Run = struct { sh: Sharder, cl: Cluster, w: Multi, step: TrainStep };

/// The same training program on ndev devices, with its data in place.
fn setup(g: *Graph, ndev: usize, xd: []const f64, td: []const f64, wd: []const f64, lr: f64) !Run {
    var sh = Sharder.init(g, ndev);
    var cl = Cluster.init(g, ndev);
    const x = try sh.shard(0, .f32, &.{ B, K }, 0);
    const tg = try sh.shard(1, .f32, &.{ B, M }, 0);
    const w = try sh.replicate(2, .f32, &.{ K, M });
    cl.put(x, xd);
    cl.put(tg, td);
    cl.put(w, wd);
    const step = try sgdStep(&sh, x, tg, w, lr);
    return .{ .sh = sh, .cl = cl, .w = w, .step = step };
}

fn sample(g: *Graph, rand: std.Random, n: usize, ints: bool) []f64 {
    const out = g.alloc.alloc(f64, n) catch unreachable;
    for (out) |*v| v.* = if (ints) @floatFromInt(rand.intRangeAtMost(i32, -4, 4)) else @as(f32, rand.float(f32) * 2 - 1);
    return out;
}

/// t = x w_true, so the loss can go to zero.
fn targets(g: *Graph, xd: []const f64, w_true: []const f64) []f64 {
    const out = g.alloc.alloc(f64, B * M) catch unreachable;
    for (0..B) |i| for (0..M) |j| {
        var s: f32 = 0;
        for (0..K) |k| s += @floatCast(xd[i * K + k] * w_true[k * M + j]);
        out[i * M + j] = s;
    };
    return out;
}

/// The gradient worked out by hand, in f64: 2/(B M) x^T (x w - t).
fn handGrad(xd: []const f64, td: []const f64, wd: []const f64) [K * M]f64 {
    var grad: [K * M]f64 = @splat(0);
    for (0..B) |i| for (0..M) |j| {
        var y: f64 = 0;
        for (0..K) |k| y += xd[i * K + k] * wd[k * M + j];
        for (0..K) |k| grad[k * M + j] += xd[i * K + k] * (y - td[i * M + j]) * 2 / (B * M);
    };
    return grad;
}

test "the compiler finds the all-reduce: one for the gradient, one for the loss" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(263);
    const xd = sample(&g, prng.random(), B * K, true);
    const td = sample(&g, prng.random(), B * M, true);
    const wd = sample(&g, prng.random(), K * M, true);
    var r = try setup(&g, 4, xd, td, wd, 1.0 / 64.0);
    try t.expectEqual(2, r.sh.collectives.items.len);
    // the gradient's all-reduce is K * M numbers, not B * M activations
    var sizes = [2]usize{ prod(r.sh.collectives.items[0].out.shape), prod(r.sh.collectives.items[1].out.shape) };
    std.mem.sort(usize, &sizes, {}, std.sort.asc(usize));
    try t.expectEqualSlices(usize, &.{ 1, K * M }, &sizes);
    try t.expectEqual(null, r.step.grad.axis);
    try t.expectEqual(null, r.step.new_w.axis);
    // the gradient itself, against the hand-derived one
    const grad = try realize(&r.sh, &r.cl, r.step.grad, .ring);
    for (handGrad(xd, td, wd), grad) |want, got| try t.expectApproxEqAbs(want, got, 1e-5);
    // and a batch that doesn't split over the devices is refused
    var sh3 = Sharder.init(&g, 3);
    try t.expectError(error.Spec, sh3.shard(0, .f32, &.{ B, K }, 0));
}

test "integer data: one step on 1, 2 and 4 devices, bit for bit" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(9);
    const xd = sample(&g, prng.random(), B * K, true);
    const td = sample(&g, prng.random(), B * M, true);
    const wd = sample(&g, prng.random(), K * M, true);
    var one = try setup(&g, 1, xd, td, wd, 1.0 / 64.0);
    const loss1 = try train(&one.sh, &one.cl, one.step, one.w, .naive);
    const w1 = one.cl.storage(0, one.w.local.src[0]);
    for ([_]usize{ 2, 4 }) |n| {
        for ([_]Algo{ .naive, .ring }) |algo| {
            var r = try setup(&g, n, xd, td, wd, 1.0 / 64.0);
            try t.expectEqual(loss1, try train(&r.sh, &r.cl, r.step, r.w, algo));
            for (0..n) |d| try t.expectEqualSlices(f64, w1, r.cl.storage(d, r.w.local.src[0]));
        }
    }
    // the step really moved: w changed
    try t.expect(!std.mem.eql(f64, wd, w1));
}

test "training on 4 devices tracks training on 1, and the replicas never drift" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(33);
    const xd = sample(&g, prng.random(), B * K, false);
    const td = targets(&g, xd, sample(&g, prng.random(), K * M, false));
    const wd = g.alloc.alloc(f64, K * M) catch unreachable;
    @memset(wd, 0);
    var one = try setup(&g, 1, xd, td, wd, 0.2);
    var four = try setup(&g, 4, xd, td, wd, 0.2);
    var first: f64 = 0;
    var last: f64 = 0;
    for (0..25) |i| {
        const l1 = try train(&one.sh, &one.cl, one.step, one.w, .naive);
        const l4 = try train(&four.sh, &four.cl, four.step, four.w, .ring);
        try t.expectApproxEqAbs(l1, l4, 1e-5);
        if (i == 0) first = l4;
        last = l4;
        const w1 = one.cl.storage(0, one.w.local.src[0]);
        for (0..4) |d| {
            const wd_ = four.cl.storage(d, four.w.local.src[0]);
            try t.expectEqualSlices(f64, four.cl.storage(0, four.w.local.src[0]), wd_);
            for (w1, wd_) |a, b| try t.expectApproxEqAbs(a, b, 1e-5);
        }
    }
    // and it learns
    try t.expect(last < first / 4);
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

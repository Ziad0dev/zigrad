//
// ─── Exercise 250: MNIST, through your compiler ───────────────────────
//
// 10-411's week 6 ends with "train on MNIST". Everything it needs is
// built: the forward pass is UOps (195), the backward pass is UOps
// (246-247), the update is UOps with ASSIGN (249), rangeify fuses all of
// it into a handful of kernels, and Program (248) compiles them once.
// Training is then a loop that does nothing but put the next batch into
// the input buffers and run the same kernels again. That is exactly
// tinygrad's training loop with TinyJit (051, and TINYGRAD.md's
// "Training something"): the first call captures the kernels, every later
// call just replays them with new data.
//
// The data is 103's digits, drawn at MNIST's size: 28x28 pixels, the
// 5x7 glyphs scaled up 3 times, at a random place on the canvas, with
// noise. 784 inputs, 10 classes, no downloads. (10-411 adds `url=` and
// `sha256=` to BUFFER this week for the real MNIST; reading a file into
// p.array(...) is all that would change here.)
//
// The loss is the mean squared error against a one-hot target, not
// softmax cross-entropy (036): cross-entropy needs EXP2 and LOG2, and
// like SQRT (249) our ops don't have them until you build them from
// Taylor series (week 5, 148-149). Squared error trains this network
// fine; LeCun's 1998 digit networks used it too.
//
// Evaluation is a second Program, forward only, that READS THE SAME
// MEMORY as the training one: the weights are the same BUFFER UOps, so
// share their arrays and there's nothing to copy.
//
// YOUR TASK: the loss, the batch copy, sharing the weights, and argmax.
//
const std = @import("std");

const width = 28; // MNIST's images are 28 x 28
const area = width * width; // pixels in an image (103 calls its 64 `pixels`)
const scale = 3;

/// One digit: glyph `class` (103's), scaled 3x, at a random place, plus noise.
fn drawDigit(rand: std.Random, class: usize, out: []f32) void {
    const dx = rand.uintLessThan(usize, width - 5 * scale + 1);
    const dy = rand.uintLessThan(usize, width - 7 * scale + 1);
    for (0..width) |y| {
        for (0..width) |x| {
            var on = false;
            if (y >= dy and y < dy + 7 * scale and x >= dx and x < dx + 5 * scale)
                on = glyph_rows[class][(y - dy) / scale][(x - dx) / scale] == '#';
            out[y * width + x] = (if (on) @as(f32, 1) else 0) + 0.3 * rand.floatNorm(f32);
        }
    }
}

const Data = struct { xs: []f32, ys: []usize };

fn makeData(alloc: std.mem.Allocator, rand: std.Random, n: usize) !Data {
    const d: Data = .{ .xs = try alloc.alloc(f32, n * area), .ys = try alloc.alloc(usize, n) };
    for (d.ys, 0..) |*y, i| {
        y.* = rand.uintLessThan(usize, classes);
        drawDigit(rand, y.*, d.xs[i * area ..][0..area]);
    }
    return d;
}

/// The network: relu(x w1 + b1) w2 + b2, for a batch of rows of x.
const Net = struct {
    w1: *const UOp,
    b1: *const UOp,
    w2: *const UOp,
    b2: *const UOp,
    hidden: usize,

    fn params(n: Net) [4]*const UOp {
        return .{ n.w1, n.b1, n.w2, n.b2 };
    }

    fn forward(n: Net, g: *Graph, x: *const UOp) !*const UOp {
        const batch = x.shape[0];
        const h = try g.add(try matmul(g, x, try g.reshape(n.w1, &.{ area, n.hidden })), try g.expand(n.b1, &.{batch}));
        const r = try g.alu(.max, &.{ h, try full(g, 0, h.shape) });
        return g.add(try matmul(g, r, try g.reshape(n.w2, &.{ n.hidden, classes })), try g.expand(n.b2, &.{batch}));
    }
};

/// mean over the batch of sum((logits - onehot)²): a scalar.
fn mseLoss(g: *Graph, logits: *const UOp, onehot: *const UOp) !*const UOp {
    const d = try g.add(logits, try neg(g, onehot));
    const total = try g.reduce(try g.reduce(try g.mul(d, d), .add, 1), .add, 1);
    return g.mul(total, ⟪g.float(1.0 / @as(f64, @floatFromInt(logits.shape[0])))|||???⟫);
}

/// Put examples [start, start + batch) into the input buffers: area
/// into x, and a one-hot row into y.
fn loadBatch(x: []f32, y: []f32, data: Data, start: usize) void {
    const batch = y.len / classes;
    @memcpy(x, data.xs[⟪start * area .. (start + batch) * area|||???⟫]);
    @memset(y, 0);
    for (0..batch) |i| y[i * classes + data.ys[start + i]] = ⟪1|||???⟫;
}

fn argmax(row: []const f32) usize {
    var best: usize = 0;
    for (row, 0..) |v, i| {
        if (⟪v > row[best]|||???⟫) best = i;
    }
    return best;
}

const t = std.testing;

/// Uniform in ±gain * sqrt(6 / fan_in): He's initialization for relu
/// (037), scaled by gain.
fn initWeights(rand: std.Random, w: []f32, fan_in: usize, gain: f64) void {
    const limit: f32 = @floatCast(gain * @sqrt(6.0 / @as(f64, @floatFromInt(fan_in))));
    for (w) |*v| v.* = (rand.float(f32) * 2 - 1) * limit;
}

test "loadBatch and argmax" {
    var xs: [3 * area]f32 = undefined;
    for (&xs, 0..) |*v, i| v.* = @floatFromInt(i);
    const data: Data = .{ .xs = &xs, .ys = @constCast(&[_]usize{ 4, 9, 0 }) };
    var x: [2 * area]f32 = undefined;
    var y: [2 * classes]f32 = undefined;
    @memset(&y, 7);
    loadBatch(&x, &y, data, 1);
    try t.expectEqual(area, x[0]); // example 1 starts where example 0 ends
    try t.expectEqual(3 * area - 1, x[2 * area - 1]);
    try t.expectEqualSlices(f32, &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, &y);
    try t.expectEqual(2, argmax(&.{ 0.5, -1, 3, 3, 2 })); // the first of a tie
    try t.expectEqual(0, argmax(&.{ 9, -1, 3 }));
    try t.expectEqual(3, argmax(&.{ -5, -4, -3, -2 }));
}

test "the loss is a mean over the batch" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const a = g.buffer(0, .f32, 2 * classes);
    const b = g.buffer(1, .f32, 2 * classes);
    const loss = try mseLoss(&g, try g.reshape(a, &.{ 2, classes }), try g.reshape(b, &.{ 2, classes }));
    var it = Interp.init(&g);
    for (it.storage(a), 0..) |*v, i| v.* = @floatFromInt(i % 3);
    // rows (0 1 2 0 1 2 0 1 2 0) and (1 2 0 1 2 0 1 2 0 1) against zeros:
    // squares adding up to 15 and 16, so a mean of 15.5
    try t.expectEqual(15.5, (try it.eval(loss)).scalar());
}

test "MNIST-sized digits: train an MLP through your compiler" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const io = t.io;
    var prng = std.Random.DefaultPrng.init(250);
    const rand = prng.random();
    const train = try makeData(g.alloc, rand, 6400);
    const test_set = try makeData(g.alloc, rand, 1000);

    const batch = 64;
    const hidden = 128;
    const net: Net = .{
        .w1 = g.buffer(2, .f32, area * hidden),
        .b1 = g.buffer(3, .f32, hidden),
        .w2 = g.buffer(4, .f32, hidden * classes),
        .b2 = g.buffer(5, .f32, classes),
        .hidden = hidden,
    };
    const xb = g.buffer(0, .f32, batch * area);
    const yb = g.buffer(1, .f32, batch * classes);
    const loss = try mseLoss(&g, try net.forward(&g, try g.reshape(xb, &.{ batch, area })), try g.reshape(yb, &.{ batch, classes }));
    const params = net.params();
    const grads = try gradient(&g, loss, g.float(1), &params);
    var assigns: std.ArrayList(Assign) = .empty;
    for (params, grads, 0..) |w, gr, i| {
        const mom = g.buffer(@intCast(10 + i), .f32, prod(w.shape));
        try sgdMomentum(&g, w, mom, gr, 0.05, 0.9, &assigns);
    }

    const c0 = std.Io.Timestamp.now(io, .awake);
    const step = try scheduleStep(&g, &.{loss}, assigns.items);
    var train_prog = try Program.init(&g, step.calls);
    defer train_prog.deinit();
    const compile_s = @as(f64, @floatFromInt(c0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) * 1e-9;

    initWeights(rand, train_prog.array(net.w1), area, 1);
    // a small last layer: the outputs start near 0, where most of a
    // one-hot target is. (At gain 1 the first loss is 7 instead of 1, and
    // 3 epochs reach 79% instead of 98%.)
    initWeights(rand, train_prog.array(net.w2), hidden, 0.1);

    // evaluation: forward only, on a bigger batch, reading the same weights
    const eval_batch = 200;
    const xe = g.buffer(20, .f32, eval_batch * area);
    const logits = try net.forward(&g, try g.reshape(xe, &.{ eval_batch, area }));
    const ev = try schedule(&g, &.{logits});
    var eval_prog = try Program.init(&g, ev.calls);
    defer eval_prog.deinit();
    for (params) |w| try eval_prog.arrays.put(w, ⟪train_prog.array(w)|||???⟫);

    const epochs = 3;
    const steps = train.ys.len / batch;
    const loss_out = train_prog.array(step.lower.filled.get(loss).?);
    var first_loss: f32 = 0;
    var last_loss: f32 = 0;
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..epochs) |_| {
        for (0..steps) |s| {
            loadBatch(train_prog.array(xb), train_prog.array(yb), train, s * batch);
            train_prog.run();
            if (first_loss == 0) first_loss = loss_out[0];
            last_loss = loss_out[0];
        }
    }
    const train_s = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) * 1e-9;

    var correct: usize = 0;
    var b: usize = 0;
    while (b < test_set.ys.len) : (b += eval_batch) {
        @memcpy(eval_prog.array(xe), test_set.xs[b * area .. (b + eval_batch) * area]);
        eval_prog.run();
        const out = eval_prog.array(ev.lower.filled.get(logits).?);
        for (0..eval_batch) |i| {
            if (argmax(out[i * classes ..][0..classes]) == test_set.ys[b + i]) correct += 1;
        }
    }
    const accuracy = @as(f64, @floatFromInt(correct)) / @as(f64, @floatFromInt(test_set.ys.len));
    const n_steps = epochs * steps;
    // forward 2 matmuls, backward about twice as much (035)
    const flops = 6.0 * batch * (area * hidden + hidden * classes) * @as(f64, @floatFromInt(n_steps));
    std.debug.print(
        \\
        \\a {d}-{d}-{d} MLP on 28x28 digits, trained through your compiler:
        \\  one training step = {d} kernels ({d} different), evaluation = {d} kernels; compiled in {d:.2} s
        \\  {d} steps of batch {d} in {d:.2} s: {d:.2} ms per step, {d:.2} GFLOPS
        \\  loss {d:.3} -> {d:.3}; test accuracy {d:.1}% on {d} digits it never saw
        \\
    , .{ area, hidden, classes, step.calls.len, train_prog.bodies, ev.calls.len, compile_s, n_steps, batch, train_s, train_s / @as(f64, @floatFromInt(n_steps)) * 1e3, flops / train_s * 1e-9, first_loss, last_loss, accuracy * 100, test_set.ys.len });
    try t.expect(last_loss < first_loss / 4);
    try t.expect(accuracy > 0.95);
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

//@include glyphs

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

//@include matmul

//@include assign_step

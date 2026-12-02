//
// ─── Exercise 249: the optimizer step is graph too ────────────────────
//
// A training step is: forward, backward, then update every weight. In
// Part II the update was a loop over numbers (032, 038). In tinygrad it
// is more graph, and it ends in ASSIGN:
//
//     # tinygrad/nn/optim.py, SGD with momentum (LARS with tcoef = 0)
//     self.b[i].assign(self.momentum * self.b[i] + g)
//     t.assign(t.detach() - self.lr * self.b[i])
//
// `w.assign(v)` says: v's numbers go into w's OWN buffer. Then the next
// step's graph reads the same BUFFER, and finds the new weights there.
// tinygrad builds it as STORE + AFTER: STORE(w's buffer, v), and
// AFTER(buffer, that STORE) for anyone reading the new w (tensor.py,
// Tensor.assign). Here it's a step of the scheduler: rangeify the
// values as usual (194), then make each assigned value's kernel store
// into the target BUFFER instead of a fresh ALLOC.
//
// In place is only safe when nothing reads a number after it was
// overwritten (159). Two checks:
//
//   1. Inside the kernel: every read of the target must be at exactly
//      the index being written. w[i] = w[i] - lr * g[i] is fine; x[i] =
//      x[j] (a transpose, say) would read numbers it already replaced.
//      Hash-consing makes the check a pointer compare: the read's INDEX
//      src is the same UOp as the store's, or it isn't.
//   2. Between kernels: every kernel that reads the OLD w must run before
//      the kernel that writes the new one. So the assigning kernels go
//      last, in their order, and no assigning kernel may read the old
//      value of a target an earlier one already wrote.
//
// A step that fails either check needs a copy (tinygrad realizes into a
// temporary buffer first). We just refuse.
//
// And look at the kernel count: the weight gradient was a kernel of its
// own in 248, a REDUCE stored to a buffer. Now its only reader is the
// momentum update, so rangeify computes the reduce INSIDE the update's
// kernel: b[i, j] = mu * b[i, j] + sum over the batch of (...). The
// optimizer costs no extra pass over the gradient.
//
// Adam isn't here: it needs a square root, and SQRT isn't one of our
// ops (10-411 makes it from a Taylor series in week 5; 148 shows how).
// Its graph is momentum's plus a second state buffer and that one op.
//
// YOUR TASK: the two hazard checks and the substitution in
// scheduleStep(), and the momentum update in sgdMomentum().
//
const std = @import("std");

//@export assign_step
/// target (a BUFFER) gets value's numbers, in place.
const Assign = struct { target: *const UOp, value: *const UOp };

/// A kernel's STORE (a kernel is END(STORE, ranges...), or a bare STORE).
fn kernelStore(kernel: *const UOp) *const UOp {
    return if (kernel.op == .end) kernel.src[0] else kernel;
}

/// The UOps one kernel reads and computes (194's kernelNodes).
fn nodesOf(g: *Graph, kernel: *const UOp) []const *const UOp {
    var seen = std.AutoHashMap(*const UOp, void).init(g.alloc);
    var nodes: std.ArrayList(*const UOp) = .empty;
    kernelNodes(g, kernel, &seen, &nodes);
    return nodes.items;
}

fn reads(g: *Graph, kernel: *const UOp, buf: *const UOp) bool {
    return std.mem.indexOfScalar(*const UOp, nodesOf(g, kernel), buf) != null;
}

/// Schedule `outputs` and the assigns as one graph (194), with each
/// assign's kernel writing into its target. Returns the CALLs in the
/// order they must run: everything else first, then the assigns.
fn scheduleStep(g: *Graph, outputs: []const *const UOp, assigns: []const Assign) Error!struct { calls: []const *const UOp, lower: Lower } {
    var values: std.ArrayList(*const UOp) = .empty;
    values.appendSlice(g.alloc, outputs) catch @panic("out of memory");
    for (assigns) |a| {
        if (a.target.op != .buffer or !sameShape(a.target.shape, a.value.shape)) return g.fail("assign a value of the same shape to a BUFFER");
        values.append(g.alloc, a.value) catch @panic("out of memory");
    }
    const s = try schedule(g, values.items);
    const kernels = s.lower.kernels.items;

    var map = Subst.init(g.alloc); //                                 each assigned value's ALLOC -> its target
    var target_of = std.AutoHashMap(*const UOp, *const UOp).init(g.alloc); // each assigning kernel -> its target
    for (assigns) |a| {
        const filled = s.lower.filled.get(a.value).?; // AFTER(alloc, kernel)
        const kernel = filled.src[1];
        const store = kernelStore(kernel);
        const at: ?*const UOp = if (store.src[0].op == .index) store.src[0].src[1] else null;
        // 1. inside the kernel: the target only at the index it writes
        for (nodesOf(g, kernel)) |u| {
            if (u.op == .index and u.src[0] == a.target and ⟪(at == null or u.src[1] != at.?)|||???⟫)
                return g.fail("in-place hazard: the kernel reads its target where it doesn't write");
        }
        target_of.put(kernel, a.target) catch @panic("out of memory");
        map.put(filled.src[0], ⟪a.target|||???⟫) catch @panic("out of memory");
    }
    // 2. between kernels: the others first, then the assigns, in schedule order
    var order: std.ArrayList(*const UOp) = .empty;
    var last: std.ArrayList(*const UOp) = .empty;
    var written: std.ArrayList(*const UOp) = .empty; // targets already overwritten
    for (kernels) |k| {
        if (target_of.get(k)) |target| {
            for (written.items) |old| {
                if (⟪reads(g, k, old)|||???⟫) return g.fail("in-place hazard: a later assign reads an overwritten target");
            }
            written.append(g.alloc, target) catch @panic("out of memory");
            last.append(g.alloc, k) catch @panic("out of memory");
        } else {
            // it runs before every assign, so it can't read a new value
            var it = map.keyIterator();
            while (it.next()) |alloc| if (reads(g, k, alloc.*)) return g.fail("only assigns may read an assigned value");
            order.append(g.alloc, k) catch @panic("out of memory");
        }
    }
    order.appendSlice(g.alloc, last.items) catch @panic("out of memory");
    const calls = g.alloc.alloc(*const UOp, order.items.len) catch @panic("out of memory");
    for (order.items, calls) |k, *c| c.* = try toCall(g, try substitute(g, k, &map));
    return .{ .calls = calls, .lower = s.lower };
}

/// SGD with momentum, the way tinygrad's SGD does it (LARS, classic =
/// false): b <- mu * b + grad, then w <- w - lr * b. w and b are BUFFERs,
/// grad has w's shape. Appends both assigns, b's first: w reads the NEW b.
fn sgdMomentum(g: *Graph, w: *const UOp, b: *const UOp, grad: *const UOp, lr: f64, mu: f64, out: *std.ArrayList(Assign)) Error!void {
    const b_new = ⟪try g.add(try g.mul(b, try full(g, mu, b.shape)), grad)|||???⟫;
    const w_new = ⟪try g.add(w, try g.mul(b_new, try full(g, -lr, w.shape)))|||???⟫;
    out.append(g.alloc, .{ .target = b, .value = b_new }) catch @panic("out of memory");
    out.append(g.alloc, .{ .target = w, .value = w_new }) catch @panic("out of memory");
}
//@end

const t = std.testing;

/// Does any CALL take this buffer as an argument?
fn passes(calls: []const *const UOp, buf: *const UOp) bool {
    for (calls) |c| {
        for (c.src[1..]) |a| {
            var x = a;
            while (x.op == .after) x = x.src[0];
            if (x == buf) return true;
        }
    }
    return false;
}

test "a counter: n = n + 1, three times" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const n = g.buffer(0, .f32, null);
    const s = try scheduleStep(&g, &.{}, &.{.{ .target = n, .value = try g.add(n, g.float(1)) }});
    try t.expectEqual(1, s.calls.len);
    var p = try Program.init(&g, s.calls);
    defer p.deinit();
    for (0..3) |_| p.run();
    try t.expectEqual(3, p.array(n)[0]);
    // the kernel wrote into n itself: its own buffer never got any memory
    try t.expectEqual(1, p.arrays.count());
}

test "gradient descent on a quadratic, in place" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const len = 6;
    const w = g.buffer(0, .f32, len);
    const c = g.buffer(1, .f32, len);
    // loss = sum((w - c)²), so grad = 2(w - c), and w moves toward c
    const d = try g.add(w, try neg(&g, c));
    const loss = try g.reduce(try g.mul(d, d), .add, 1);
    const grad = (try gradient(&g, loss, g.float(1), &.{w}))[0];
    const w_new = try g.add(w, try g.mul(grad, try full(&g, -0.25, w.shape)));
    const s = try scheduleStep(&g, &.{loss}, &.{.{ .target = w, .value = w_new }});
    try t.expect(passes(s.calls, w));
    var p = try Program.init(&g, s.calls);
    defer p.deinit();
    const target = [len]f32{ 1, -2, 3, 0.5, -0.25, 7 };
    @memcpy(p.array(c), &target);
    // with lr 0.25, w - c halves every step
    p.run();
    for (p.array(w), target) |v, want| try t.expectApproxEqAbs(want / 2, v, 1e-6);
    // the loss was computed from w BEFORE the update: from w = 0, sum(c²)
    var sum_sq: f32 = 0;
    for (target) |v| sum_sq += v * v;
    try t.expectApproxEqAbs(sum_sq, p.array(s.lower.filled.get(loss).?)[0], 1e-4);
    for (0..30) |_| p.run();
    for (p.array(w), target) |v, want| try t.expectApproxEqAbs(want, v, 1e-6);
}

test "what can't be done in place is refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const buf = g.buffer(0, .f32, 9);
    const x = try g.reshape(buf, &.{ 3, 3 });
    // a transpose reads x[j, i] while writing x[i, j]
    const tr = try g.reshape(try g.permute(x, &.{ 1, 0 }), &.{9});
    try t.expectError(error.Spec, scheduleStep(&g, &.{}, &.{.{ .target = buf, .value = tr }}));
    try t.expectEqualStrings("in-place hazard: the kernel reads its target where it doesn't write", g.why);
    // buf[i] + buf[i]: the same index, fine
    _ = try scheduleStep(&g, &.{}, &.{.{ .target = buf, .value = try g.add(buf, buf) }});
    // the transpose's transpose reads x[i, j] again, but the index is
    // written another way, and the check only compares UOps: refused too.
    // A false alarm costs a copy, never a wrong answer
    const back = try g.reshape(try g.permute(try g.permute(x, &.{ 1, 0 }), &.{ 1, 0 }), &.{9});
    try t.expectError(error.Spec, scheduleStep(&g, &.{}, &.{.{ .target = buf, .value = try g.add(back, back) }}));
    // a swap: the second assign would read a value the first overwrote
    const a = g.buffer(1, .f32, 4);
    const b = g.buffer(2, .f32, 4);
    const one = try full(&g, 1, &.{4});
    try t.expectError(error.Spec, scheduleStep(&g, &.{}, &.{ .{ .target = a, .value = try g.mul(b, one) }, .{ .target = b, .value = try g.mul(a, one) } }));
    try t.expectEqualStrings("in-place hazard: a later assign reads an overwritten target", g.why);
    // one way round is fine: a gets b + 1, then b gets the NEW a, read from a's memory
    const a_new = try g.add(b, one);
    const s = try scheduleStep(&g, &.{}, &.{ .{ .target = a, .value = a_new }, .{ .target = b, .value = try g.mul(a_new, try full(&g, 2, &.{4})) } });
    var p = try Program.init(&g, s.calls);
    defer p.deinit();
    @memcpy(p.array(a), &[4]f32{ 9, 9, 9, 9 });
    @memcpy(p.array(b), &[4]f32{ 1, 2, 3, 4 });
    p.run();
    try t.expectEqualSlices(f32, &.{ 2, 3, 4, 5 }, p.array(a));
    try t.expectEqualSlices(f32, &.{ 4, 6, 8, 10 }, p.array(b));
}

test "momentum SGD on linear regression, against tinygrad's formula in plain Zig" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const n = 32; // examples
    const d = 4; //  features
    const xb = g.buffer(0, .f32, n * d);
    const yb = g.buffer(1, .f32, n);
    const w = g.buffer(2, .f32, d);
    const mom = g.buffer(3, .f32, d);
    // pred[i] = sum over k of x[i, k] * w[k]; loss = sum((pred - y)²) / n
    const x = try g.permute(try g.reshape(xb, &.{ n, d }), &.{ 1, 0 }); // [d, n]
    const pred = try g.reduce(try g.mul(x, try g.permute(try g.expand(w, &.{n}), &.{ 1, 0 })), .add, 1);
    const err = try g.add(pred, try neg(&g, yb));
    const loss = try g.mul(try g.reduce(try g.mul(err, err), .add, 1), g.float(1.0 / @as(f64, n)));
    const grad = (try gradient(&g, loss, g.float(1), &.{w}))[0];
    var assigns: std.ArrayList(Assign) = .empty;
    const lr = 0.05;
    const mu = 0.9;
    try sgdMomentum(&g, w, mom, grad, lr, mu, &assigns);
    const s = try scheduleStep(&g, &.{loss}, assigns.items);
    var p = try Program.init(&g, s.calls);
    defer p.deinit();

    var prng = std.Random.DefaultPrng.init(249);
    const rand = prng.random();
    const true_w = [d]f32{ 1.5, -2, 0.5, 3 };
    for (0..n) |i| {
        var y: f32 = 0;
        for (0..d) |k| {
            const v = rand.float(f32) * 2 - 1;
            p.array(xb)[i * d + k] = v;
            y += v * true_w[k];
        }
        p.array(yb)[i] = y + 0.01 * (rand.float(f32) - 0.5);
    }
    // the same steps in plain Zig, in f64
    var rw = [_]f64{0} ** d;
    var rb = [_]f64{0} ** d;
    for (0..60) |_| {
        p.run();
        var gr = [_]f64{0} ** d;
        for (0..n) |i| {
            var e: f64 = -@as(f64, p.array(yb)[i]);
            for (0..d) |k| e += p.array(xb)[i * d + k] * rw[k];
            for (0..d) |k| gr[k] += 2 * e * p.array(xb)[i * d + k] / n;
        }
        for (&rw, &rb, gr) |*wk, *bk, gk| {
            bk.* = mu * bk.* + gk;
            wk.* -= lr * bk.*;
        }
    }
    for (rw, p.array(w)) |want, got| try t.expectApproxEqAbs(want, got, 1e-4);
    for (rb, p.array(mom)) |want, got| try t.expectApproxEqAbs(want, got, 1e-4);
    // and it has learned something
    for (true_w, p.array(w)) |want, got| try t.expectApproxEqAbs(want, got, 0.3);
}

test "a whole MLP training step: forward, backward and update, in a few kernels" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const batch = 64;
    const in = 784;
    const hidden = 128;
    const out = 10;
    const xb = g.buffer(0, .f32, batch * in);
    const yb = g.buffer(1, .f32, batch * out);
    const params = [_]*const UOp{ g.buffer(2, .f32, in * hidden), g.buffer(3, .f32, hidden), g.buffer(4, .f32, hidden * out) };
    const moms = [_]*const UOp{ g.buffer(5, .f32, in * hidden), g.buffer(6, .f32, hidden), g.buffer(7, .f32, hidden * out) };
    const x = try g.reshape(xb, &.{ batch, in });
    const h = try g.add(try matmul(&g, x, try g.reshape(params[0], &.{ in, hidden })), try g.expand(params[1], &.{batch}));
    const y = try matmul(&g, try g.alu(.max, &.{ h, try full(&g, 0, h.shape) }), try g.reshape(params[2], &.{ hidden, out }));
    const d = try g.add(y, try neg(&g, try g.reshape(yb, &.{ batch, out })));
    const loss = try g.reduce(try g.reduce(try g.mul(d, d), .add, 1), .add, 1);
    const grads = try gradient(&g, loss, g.float(1), &params);
    var assigns: std.ArrayList(Assign) = .empty;
    for (params, moms, grads) |w, m, gr| try sgdMomentum(&g, w, m, gr, 1e-3, 0.9, &assigns);

    const plain = try schedule(&g, try std.mem.concat(g.alloc, *const UOp, &.{ &.{loss}, grads }));
    const s = try scheduleStep(&g, &.{loss}, assigns.items);
    // one kernel per assigned buffer, but the gradients' own kernels are
    // gone: each one's reduce now runs inside its momentum update
    try t.expect(s.calls.len < plain.calls.len + assigns.items.len);
    var p = try Program.init(&g, s.calls);
    defer p.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    for (p.array(xb)) |*v| v.* = prng.random().float(f32);
    for (p.array(yb)) |*v| v.* = prng.random().float(f32);
    for (params) |w| for (p.array(w)) |*v| {
        v.* = (prng.random().float(f32) * 2 - 1) * 0.05;
    };
    p.run();
    const first = p.array(s.lower.filled.get(loss).?)[0];
    for (0..20) |_| p.run();
    const later = p.array(s.lower.filled.get(loss).?)[0];
    try t.expect(later < first);
    std.debug.print(
        \\
        \\an MLP training step with momentum: {d} kernels ({d} for loss and gradients alone, plus {d} assigns)
        \\  loss {d:.3} -> {d:.3} after 20 steps
        \\
    , .{ s.calls.len, plain.calls.len, assigns.items.len, first, later });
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

//@include render_c

//@include autodiff

//@include autodiff_movement

//@include c_program

//@include matmul

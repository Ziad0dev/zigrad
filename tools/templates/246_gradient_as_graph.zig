//
// ─── Exercise 246: gradients as more graph ────────────────────────────
//
// Part VIII: the rest of 10-411. Part V built the compiler of 10-411's
// weeks 1 to 5: UOps, UIR, rangeify and a C renderer. Part VI ran its
// kernels on a GPU. This part carries on with the weeks after that, and
// this first chapter is week 6, "Autodiff & speed": "Differentiate f32
// values, ..., train on MNIST, and run LLM/ResNet inference"
// (10-411.com, read December 2026). The week adds two ops to the spec,
// GRADIENT and DETACH, and its example is
//
//     %x = load %buf                          # [[1 2] [3 4]]
//     %loss = reduce (mul %x %x) op=add pop=2
//     %dx = gradient %loss %x                 # 2*x at each element
//     %test = assert (index %dx 1 0) 6.0
//
// In Part II you wrote autograd as a RUNTIME (030, 068): run the forward
// pass, keep the numbers, then walk backwards multiplying numbers. tinygrad
// does it the other way, and so does 069: the gradient is MORE GRAPH. A
// GRADIENT node is rewritten into ordinary UOps (adds, muls, WHEREs,
// movement ops, reduces) that compute the derivative. Then that graph goes
// through rangeify, the renderer and the compiler like any other. No
// tape, no saved tensors, no backward kernels written by hand: the
// scheduler decides what to keep from the forward pass and what to
// recompute, and fuses the backward pass the same way it fuses forward.
//
// The algorithm is tinygrad's compute_gradient (tinygrad/mixin/gradient.py):
//
//   1. Toposort everything under the root (023). Keep only the UOps on a
//      path to a target ("_deepwalk"): nothing else needs a gradient, and
//      nothing else needs a gradient RULE (an int DIV computing an index
//      has none, and doesn't need one).
//   2. grads[root] = root_grad (1 for a scalar loss).
//   3. Walk the order BACKWARDS, so every user of a UOp is done before the
//      UOp itself. For each one, its rule turns the gradient of its output
//      ("ctx") into one gradient per src, and each is ADDED to what that
//      src already has: a value used twice gets both contributions (029).
//
// The rules are a PatternMatcher, pm_gradient, one line per op:
//
//   ADD      (ctx, ctx)
//   MUL      (ctx * b, ctx * a)                       a = src[0], b = src[1]
//   RECIP    (-ctx * ret * ret)                       ret = 1/x, the output
//   MAX      (x > y: ctx, x == y: ctx/2, else 0, and the mirror for y)
//   WHERE    (none, WHERE(c, ctx, 0), WHERE(c, 0, ctx))
//   CMPLT, CMPNE: none. A comparison is flat almost everywhere.
//
// MAX splits a tie in half: d/dx max(x, 0) at exactly 0 is 0.5 in
// tinygrad. (Part II's relu said 0; either is a valid subgradient.) RECIP
// reuses its own output: -1/x² is -ret*ret, no new division.
//
// Two things are stricter here than in tinygrad. Our ALU ops need equal
// shapes (182), so a constant in a gradient rule must be EXPANDed to the
// shape first: full() below. And there is no SUB or NEG: -a is a * -1.
//
// YOUR TASK: the walk and the sum in gradient(), and the MUL, RECIP,
// MAX and WHERE rules.
//
const std = @import("std");

//@export autodiff
/// v at every position of `shape`: a literal, EXPANDed (182: no implicit
/// broadcasting).
fn full(g: *Graph, v: f64, shape: []const usize) Error!*const UOp {
    if (shape.len == 0) return g.float(v);
    return g.expand(g.float(v), shape);
}

fn neg(g: *Graph, x: *const UOp) Error!*const UOp {
    return g.mul(x, try full(g, -1, x.shape));
}

/// The gradient rules for ALU ops: one gradient per src of u, or null
/// where none flows. ctx is the gradient of u's output. Returns null if u
/// isn't an ALU op. (tinygrad: the ALU lines of pm_gradient)
fn aluGrads(g: *Graph, u: *const UOp, ctx: *const UOp) Error!?[]const ?*const UOp {
    if (!u.op.isAlu()) return null;
    const out = g.alloc.alloc(?*const UOp, u.src.len) catch @panic("out of memory");
    @memset(out, null);
    const zero = try full(g, 0, u.shape);
    switch (u.op) {
        .add => {
            out[0] = ctx;
            out[1] = ctx;
        },
        .mul => {
            out[0] = ⟪try g.mul(ctx, u.src[1])|||???⟫;
            out[1] = ⟪try g.mul(ctx, u.src[0])|||???⟫;
        },
        .recip => out[0] = ⟪try neg(g, try g.mul(try g.mul(ctx, u), u))|||???⟫,
        .max => {
            const x = u.src[0];
            const y = u.src[1];
            const half = try g.mul(ctx, try full(g, 0.5, u.shape));
            const tie = try g.where(try g.alu(.cmpne, &.{ x, y }), zero, half); // x == y: half each
            out[0] = try g.where(try g.cmplt(y, x), ctx, tie);
            out[1] = ⟪try g.where(try g.cmplt(x, y), ctx, tie)|||???⟫;
        },
        .where => {
            out[1] = ⟪try g.where(u.src[0], ctx, zero)|||???⟫;
            out[2] = ⟪try g.where(u.src[0], zero, ctx)|||???⟫;
        },
        // float to float: the gradient goes back in the src's dtype
        .cast => if (u.src[0].dtype.isFloat()) {
            out[0] = try g.cast(ctx, u.src[0].dtype);
        },
        else => {}, // comparisons, and int-only ops: nothing flows
    }
    return out;
}

/// Reverse-mode autodiff as a graph transformation: the gradient of root
/// with respect to each target, as new UOps. root_grad has root's shape
/// (1 for a scalar loss). A target root doesn't depend on gets zeros.
/// The rules come from localGrads(). (tinygrad: compute_gradient)
fn gradient(g: *Graph, root: *const UOp, root_grad: *const UOp, targets: []const *const UOp) Error![]const *const UOp {
    if (!sameShape(root.shape, root_grad.shape)) return g.fail("root_grad must have root's shape");
    const order = toposort(g, root, false);
    // on a path to a target: a target, or anything with a src on one
    var on_path = std.AutoHashMap(*const UOp, void).init(g.alloc);
    for (order) |u| {
        var on = std.mem.indexOfScalar(*const UOp, targets, u) != null;
        for (u.src) |s| on = on or on_path.contains(s);
        if (on) on_path.put(u, {}) catch @panic("out of memory");
    }
    var grads = Subst.init(g.alloc);
    grads.put(root, root_grad) catch @panic("out of memory");
    for (0..order.len) |k| {
        const u = order[⟪order.len - 1 - k|||???⟫]; // users before what they use
        const ctx = grads.get(u) orelse continue;
        var needed = false;
        for (u.src) |s| needed = needed or on_path.contains(s);
        if (!needed) continue; // a target that is a leaf: nothing below it
        const local = try localGrads(g, u, ctx);
        for (u.src, local) |s, maybe| {
            const d = maybe orelse continue;
            if (!on_path.contains(s)) continue;
            if (!sameShape(d.shape, s.shape)) return g.fail("a gradient rule gave the wrong shape");
            const prev = grads.get(s);
            grads.put(s, if (prev) |p| ⟪try g.add(p, d)|||???⟫ else d) catch @panic("out of memory");
        }
    }
    const out = g.alloc.alloc(*const UOp, targets.len) catch @panic("out of memory");
    for (targets, out) |x, *o| o.* = grads.get(x) orelse try full(g, 0, x.shape);
    return out;
}
//@end

/// This exercise's rules: ALU ops only. Movement ops and REDUCE are 247.
fn localGrads(g: *Graph, u: *const UOp, ctx: *const UOp) Error![]const ?*const UOp {
    return (try aluGrads(g, u, ctx)) orelse g.fail("no gradient rule for this op (movement ops and REDUCE are 247)");
}

const t = std.testing;

/// Evaluate u in a fresh interpreter (188), with these buffer contents.
fn evalWith(g: *Graph, bufs: []const *const UOp, data: []const []const f64, u: *const UOp) ![]f64 {
    var it = Interp.init(g);
    for (bufs, data) |b, d| @memcpy(it.storage(b), d);
    return (try it.eval(u)).data;
}

/// Central differences (026) of sum(root) in every element of bufs[which].
fn numeric(g: *Graph, bufs: []const *const UOp, data: []const []const f64, root: *const UOp, which: usize) ![]f64 {
    const h = 1e-3;
    const copy = try g.alloc.alloc([]f64, data.len);
    for (copy, data) |*c, d| c.* = try g.alloc.dupe(f64, d);
    const out = try g.alloc.alloc(f64, data[which].len);
    for (out, 0..) |*o, i| {
        const orig = copy[which][i];
        copy[which][i] = orig + h;
        var up: f64 = 0;
        for (try evalWith(g, bufs, copy, root)) |v| up += v;
        copy[which][i] = orig - h;
        var down: f64 = 0;
        for (try evalWith(g, bufs, copy, root)) |v| down += v;
        copy[which][i] = orig;
        o.* = (up - down) / (2 * h);
    }
    return out;
}

/// The gradient graph of sum(root), evaluated, against central differences.
fn expectMatchesNumeric(g: *Graph, bufs: []const *const UOp, data: []const []const f64, root: *const UOp) !void {
    const grads = try gradient(g, root, try full(g, 1, root.shape), bufs);
    for (bufs, grads, 0..) |_, gr, which| {
        const want = try numeric(g, bufs, data, root, which);
        const got = try evalWith(g, bufs, data, gr);
        for (want, got) |w, v| try t.expectApproxEqAbs(w, v, 2e-3 * @max(1, @abs(w)));
    }
}

test "x * x: the product rule adds both sides" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const x = g.buffer(0, .f32, 4);
    const y = try g.mul(x, x);
    const dx = (try gradient(&g, y, try full(&g, 1, y.shape), &.{x}))[0];
    // the gradient is UOps, not numbers: ctx * x, from each side, added
    // (hash-consing makes the two sides the same UOp)
    try t.expectEqual(Op.add, dx.op);
    try t.expect(dx.src[0] == dx.src[1]);
    try t.expectEqualSlices(f64, &.{ 2, -4, 6, 0 }, try evalWith(&g, &.{x}, &.{&.{ 1, -2, 3, 0 }}, dx));
}

test "x * y + x: each src gets its own gradient" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const x = g.buffer(0, .f32, null);
    const y = g.buffer(1, .f32, null);
    const f = try g.add(try g.mul(x, y), x);
    const d = try gradient(&g, f, g.float(1), &.{ x, y });
    const data: []const []const f64 = &.{ &.{3}, &.{-5} };
    try t.expectEqualSlices(f64, &.{-4}, try evalWith(&g, &.{ x, y }, data, d[0])); // y + 1
    try t.expectEqualSlices(f64, &.{3}, try evalWith(&g, &.{ x, y }, data, d[1])); //  x
    // root_grad scales everything: the chain rule's first link
    const d3 = try gradient(&g, f, g.float(3), &.{ x, y });
    try t.expectEqualSlices(f64, &.{-12}, try evalWith(&g, &.{ x, y }, data, d3[0]));
    try t.expectEqualSlices(f64, &.{9}, try evalWith(&g, &.{ x, y }, data, d3[1]));
}

test "a chain of three: every user is done before what it uses" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const x = g.buffer(0, .f32, null);
    // f = ((x * x) * x) * x = x^4, and f' = 4x^3: each level needs the
    // finished gradient of the one above it
    var f = x;
    for (0..3) |_| f = try g.mul(f, x);
    const dx = (try gradient(&g, f, g.float(1), &.{x}))[0];
    try t.expectEqualSlices(f64, &.{-32}, try evalWith(&g, &.{x}, &.{&.{-2}}, dx));
    try t.expectEqualSlices(f64, &.{108}, try evalWith(&g, &.{x}, &.{&.{3}}, dx));
}

test "recip: -1/x² from its own output" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const x = g.buffer(0, .f32, 3);
    const f = try g.alu(.recip, &.{x});
    const dx = (try gradient(&g, f, try full(&g, 1, f.shape), &.{x}))[0];
    try t.expectEqualSlices(f64, &.{ -0.25, -1, -0.0625 }, try evalWith(&g, &.{x}, &.{&.{ 2, -1, 4 }}, dx));
}

test "relu is max(x, 0): ties split in half, like tinygrad" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const x = g.buffer(0, .f32, 4);
    const f = try g.alu(.max, &.{ x, try full(&g, 0, x.shape) });
    const ones = try full(&g, 1, f.shape);
    const dx = (try gradient(&g, f, ones, &.{x}))[0];
    try t.expectEqualSlices(f64, &.{ 1, 0, 0.5, 1 }, try evalWith(&g, &.{x}, &.{&.{ 2, -3, 0, 0.5 }}, dx));
    // and both sides of a max of two values
    const y = g.buffer(1, .f32, 4);
    const m = try g.alu(.max, &.{ x, y });
    const d = try gradient(&g, m, ones, &.{ x, y });
    const data: []const []const f64 = &.{ &.{ 1, 5, 2, -1 }, &.{ 3, 4, 2, -2 } };
    try t.expectEqualSlices(f64, &.{ 0, 1, 0.5, 1 }, try evalWith(&g, &.{ x, y }, data, d[0]));
    try t.expectEqualSlices(f64, &.{ 1, 0, 0.5, 0 }, try evalWith(&g, &.{ x, y }, data, d[1]));
}

test "where: the gradient goes down the branch that was taken" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const x = g.buffer(0, .f32, 4);
    const y = g.buffer(1, .f32, 4);
    const c = try g.cmplt(x, y);
    const f = try g.where(c, try g.mul(x, x), try g.mul(y, try full(&g, 3, y.shape)));
    const d = try gradient(&g, f, try full(&g, 1, f.shape), &.{ x, y });
    const data: []const []const f64 = &.{ &.{ 1, 5, -2, 4 }, &.{ 2, 4, 0, 4 } };
    try t.expectEqualSlices(f64, &.{ 2, 0, -4, 0 }, try evalWith(&g, &.{ x, y }, data, d[0]));
    try t.expectEqualSlices(f64, &.{ 0, 3, 0, 3 }, try evalWith(&g, &.{ x, y }, data, d[1]));
}

test "a random mix of everything, against finite differences" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const n = 16;
    const x = g.buffer(0, .f32, n);
    const y = g.buffer(1, .f32, n);
    const one = try full(&g, 1, &.{n});
    // f = max(x, y) * recip(x*x + 1) + where(x < y, x*y, y*y*y) * x
    const a = try g.mul(try g.alu(.max, &.{ x, y }), try g.alu(.recip, &.{try g.add(try g.mul(x, x), one)}));
    const b = try g.mul(try g.where(try g.cmplt(x, y), try g.mul(x, y), try g.mul(try g.mul(y, y), y)), x);
    const f = try g.add(a, b);
    var prng = std.Random.DefaultPrng.init(246);
    const r = prng.random();
    var xs: [n]f64 = undefined;
    var ys: [n]f64 = undefined;
    for (&xs, &ys) |*p, *q| {
        // f32 inputs, kept a little apart so no tie sits within h of a kink
        p.* = @as(f32, @floatCast(r.float(f64) * 4 - 2));
        const gap = 0.25 + r.float(f64);
        q.* = @as(f32, @floatCast(if (r.boolean()) p.* + gap else p.* - gap));
    }
    try expectMatchesNumeric(&g, &.{ x, y }, &.{ &xs, &ys }, f);
}

test "only the path to the targets is walked" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const x = g.buffer(0, .f32, 3);
    const k = g.buffer(1, .i32, 3);
    // a REDUCE has no rule yet (247), and needs none here: it's not on
    // x's path, only on k's
    const total = try g.cast(try g.reduce(k, .add, 1), .f32);
    const f = try g.mul(x, try g.expand(total, &.{3}));
    const d = try gradient(&g, f, try full(&g, 1, f.shape), &.{x});
    try t.expectEqualSlices(f64, &.{ 4, 4, 4 }, try evalWith(&g, &.{ x, k }, &.{ &.{ 0, 0, 0 }, &.{ 5, -2, 1 } }, d[0]));
    // a target f doesn't use gets zeros
    const z = g.buffer(2, .f32, 3);
    try t.expectEqualSlices(f64, &.{ 0, 0, 0 }, try evalWith(&g, &.{x}, &.{&.{ 1, 2, 3 }}, (try gradient(&g, f, try full(&g, 1, f.shape), &.{z}))[0]));
    // asking about k walks into the REDUCE, which has no rule
    try t.expectError(error.Spec, gradient(&g, f, try full(&g, 1, f.shape), &.{k}));
    // and root_grad must match the root
    try t.expectError(error.Spec, gradient(&g, f, g.float(1), &.{x}));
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

//@include uir_parse

//@include interp

//@include interp_movement

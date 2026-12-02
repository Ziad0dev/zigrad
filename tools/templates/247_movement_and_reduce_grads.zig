//
// ─── Exercise 247: gradients of movement ops and REDUCE ───────────────
//
// 246's rules covered the ALU ops. A network is mostly something else:
// a matmul is EXPAND, PERMUTE, MUL and REDUCE (195), a convolution adds
// PAD and SHRINK. Their gradients are the half of pm_gradient
// (tinygrad/mixin/gradient.py) that makes autodiff work on real models,
// and every one of them is another movement op or a REDUCE: the gradient
// of moving data is moving it back (034).
//
//   RESHAPE(x, s)       RESHAPE(ctx, x.shape)
//   PERMUTE(x, p)       PERMUTE(ctx, argsort(p)): the inverse, which
//                       puts axis i back where it came from: inv[p[i]] = i
//   PAD(x, off, size)   SHRINK(ctx, off, x.shape): the padding gets nothing
//   SHRINK(x, off, n)   PAD(ctx, off, x.shape): what was cut off gets 0
//   STACK(a, b, ...)    INDEX(ctx, 0), INDEX(ctx, 1), ...
//
// EXPAND and REDUCE are each other's gradient, and the spec's
// leading-axis rule (182) makes that exact. EXPAND(x, front) copies x
// into new LEADING axes; each copy's gradient flows back to the same x,
// so they add up: REDUCE(ctx, add, pop = len(front)). REDUCE add over
// the leading `pop` axes gives every element of those axes the same
// gradient: EXPAND(ctx, x.shape[0..pop]). (tinygrad's EXPAND rule is
// "ctx", followed by a sum back to x's shape in compute_gradient,
// because its EXPAND stretches axes in place. Ours adds them in front,
// so the sum is a plain REDUCE.)
//
// REDUCE max is a mask: only the elements equal to the max get the
// gradient, and ties share it, as in tinygrad's reduce_gradient:
//
//     mask = (x == max), as 0 or 1     count = sum of mask
//     grad = mask / count * ctx         (all broadcast back to x's shape)
//
// So the gradient of max([3, 1, 3]) is [0.5, 0, 0.5]. (REDUCE mul has a
// rule in tinygrad too, with a careful case for zeros. We leave it out.)
//
// With these, 10-411's week 6 example works: reduce(x * x, add, pop=2)
// has gradient 2x, and index 1 0 of it is 6.
//
// YOUR TASK: the PERMUTE, EXPAND, PAD and SHRINK rules, and the add and
// max cases of REDUCE.
//
const std = @import("std");

//@export autodiff_movement
/// The gradient rules for movement ops, STACK and REDUCE, as aluGrads()
/// (246) does them for ALU ops. Returns null for any other op.
fn movementGrads(g: *Graph, u: *const UOp, ctx: *const UOp) Error!?[]const ?*const UOp {
    const out = g.alloc.alloc(?*const UOp, u.src.len) catch @panic("out of memory");
    @memset(out, null); // shape arguments get no gradient
    const x = u.src[0];
    switch (u.op) {
        .reshape => out[0] = try g.reshape(ctx, x.shape),
        .permute => {
            const p = try g.asInts(u.src[1]);
            const inv = g.alloc.alloc(usize, p.len) catch @panic("out of memory");
            for (p, 0..) |axis, i| ⟪inv[axis] = i|||inv[???] = ???⟫;
            out[0] = try g.permute(ctx, inv);
        },
        .expand => out[0] = ⟪try g.reduce(ctx, .add, @intCast((try g.asInts(u.src[1])).len))|||???⟫,
        .pad => out[0] = ⟪try g.shrink(ctx, try g.asInts(u.src[1]), x.shape)|||???⟫,
        .shrink => out[0] = ⟪try g.pad(ctx, try g.asInts(u.src[1]), x.shape)|||???⟫,
        .stack => for (out, 0..) |*o, i| {
            o.* = try g.index(ctx, &.{g.int(@intCast(i))});
        },
        .reduce => {
            const front = x.shape[0..u.arg.reduce.pop];
            const spread = try g.expand(ctx, front); // ctx at every element of x
            switch (u.arg.reduce.op) {
                .add => out[0] = ⟪spread|||???⟫,
                .max => {
                    const zero = try full(g, 0, x.shape);
                    const one = try full(g, 1, x.shape);
                    const mask = try g.where(try g.alu(.cmpne, &.{ x, try g.expand(u, front) }), zero, one);
                    const count = try g.expand(try g.reduce(mask, .add, u.arg.reduce.pop), front);
                    out[0] = ⟪try g.mul(try g.mul(mask, try g.alu(.recip, &.{count})), spread)|||???⟫;
                },
                else => return g.fail("no gradient rule for REDUCE mul"),
            }
        },
        else => return null,
    }
    return out;
}

/// Every rule: ALU ops (246), then movement ops and REDUCE.
fn localGrads(g: *Graph, u: *const UOp, ctx: *const UOp) Error![]const ?*const UOp {
    if (try aluGrads(g, u, ctx)) |r| return r;
    if (try movementGrads(g, u, ctx)) |r| return r;
    return g.fail("no gradient rule for this op");
}
//@end

const t = std.testing;

fn evalWith(g: *Graph, bufs: []const *const UOp, data: []const []const f64, u: *const UOp) ![]f64 {
    var it = Interp.init(g);
    for (bufs, data) |b, d| @memcpy(it.storage(b), d);
    return (try it.eval(u)).data;
}

/// sum(root * w), for a fixed w: a scalar loss whose gradient is the
/// vector-Jacobian product with w (066). Checked for every buffer in
/// bufs[0..n_targets] against central differences.
fn expectVjp(g: *Graph, bufs: []const *const UOp, data: []const []const f64, n_targets: usize, root: *const UOp, seed: u64) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const w = try g.alloc.alloc(f64, prod(root.shape));
    for (w) |*v| v.* = @as(f32, @floatCast(prng.random().float(f64) * 2 - 1));
    const wbuf = g.buffer(99, .f32, if (root.shape.len == 0) null else w.len);
    const wv = if (root.shape.len == 0) wbuf else try g.reshape(wbuf, root.shape);
    const all_bufs = try std.mem.concat(g.alloc, *const UOp, &.{ bufs, &.{wbuf} });
    const all_data = try std.mem.concat(g.alloc, []const f64, &.{ data, &.{w} });
    const grads = try gradient(g, root, wv, bufs[0..n_targets]);
    const loss = blk: {
        var l = try g.mul(root, wv);
        while (l.shape.len > 0) l = try g.reduce(l, .add, 1);
        break :blk l;
    };
    for (grads, 0..) |gr, which| {
        const got = try evalWith(g, all_bufs, all_data, gr);
        const copy = try g.alloc.alloc([]f64, all_data.len);
        for (copy, all_data) |*c, d| c.* = try g.alloc.dupe(f64, d);
        const h = 1e-3;
        for (got, 0..) |v, i| {
            const orig = copy[which][i];
            copy[which][i] = orig + h;
            const up = (try evalWith(g, all_bufs, copy, loss))[0];
            copy[which][i] = orig - h;
            const down = (try evalWith(g, all_bufs, copy, loss))[0];
            copy[which][i] = orig;
            const want = (up - down) / (2 * h);
            try t.expectApproxEqAbs(want, v, 2e-3 * @max(1, @abs(want)));
        }
    }
}

fn randomData(g: *Graph, n: usize, seed: u64) ![]f64 {
    var prng = std.Random.DefaultPrng.init(seed);
    const d = try g.alloc.alloc(f64, n);
    for (d) |*v| v.* = @as(f32, @floatCast(prng.random().float(f64) * 4 - 2));
    return d;
}

test "10-411's week 6 example: the gradient of sum(x * x) is 2x" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const buf = g.buffer(0, .f32, 4);
    const x = try g.reshape(buf, &.{ 2, 2 });
    const loss = try g.reduce(try g.mul(x, x), .add, 2);
    const dx = (try gradient(&g, loss, g.float(1), &.{x}))[0];
    try t.expectEqualSlices(usize, &.{ 2, 2 }, dx.shape);
    const at10 = try g.index(dx, &.{ g.int(1), g.int(0) });
    try t.expectEqualSlices(f64, &.{6}, try evalWith(&g, &.{buf}, &.{&.{ 1, 2, 3, 4 }}, at10));
    // and through the RESHAPE, back to the flat buffer
    const dbuf = (try gradient(&g, loss, g.float(1), &.{buf}))[0];
    try t.expectEqualSlices(f64, &.{ 2, 4, 6, 8 }, try evalWith(&g, &.{buf}, &.{&.{ 1, 2, 3, 4 }}, dbuf));
}

test "each movement op, as a vector-Jacobian product" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const buf = g.buffer(0, .f32, 24);
    const data: []const []const f64 = &.{try randomData(&g, 24, 1)};
    const x = try g.reshape(buf, &.{ 2, 3, 4 });
    try expectVjp(&g, &.{buf}, data, 1, try g.permute(x, &.{ 2, 0, 1 }), 2);
    try expectVjp(&g, &.{buf}, data, 1, try g.permute(x, &.{ 1, 2, 0 }), 3);
    try expectVjp(&g, &.{buf}, data, 1, try g.expand(x, &.{ 2, 3 }), 4);
    try expectVjp(&g, &.{buf}, data, 1, try g.pad(x, &.{ 1, 0, 2 }, &.{ 4, 3, 7 }), 5);
    try expectVjp(&g, &.{buf}, data, 1, try g.shrink(x, &.{ 1, 1, 1 }, &.{ 1, 2, 2 }), 6);
    try expectVjp(&g, &.{buf}, data, 1, try g.reshape(x, &.{ 6, 4 }), 7);
    try expectVjp(&g, &.{buf}, data, 1, try g.stack(&.{ x, try g.mul(x, x), x }), 8);
}

test "REDUCE add and max, popping one and two axes" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const buf = g.buffer(0, .f32, 24);
    const data: []const []const f64 = &.{try randomData(&g, 24, 10)};
    const x = try g.reshape(buf, &.{ 2, 3, 4 });
    try expectVjp(&g, &.{buf}, data, 1, try g.reduce(x, .add, 1), 11);
    try expectVjp(&g, &.{buf}, data, 1, try g.reduce(x, .add, 2), 12);
    try expectVjp(&g, &.{buf}, data, 1, try g.reduce(x, .max, 1), 13);
    try expectVjp(&g, &.{buf}, data, 1, try g.reduce(x, .max, 2), 14);
    // the sum of an axis that isn't the first: PERMUTE it to the front (182)
    try expectVjp(&g, &.{buf}, data, 1, try g.reduce(try g.permute(x, &.{ 2, 0, 1 }), .add, 1), 15);
}

test "max with ties: they share the gradient" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const buf = g.buffer(0, .f32, 6);
    const x = try g.reshape(buf, &.{ 3, 2 });
    const m = try g.reduce(x, .max, 1); // column maxes, shape (2,)
    const ctx = try g.reshape(g.buffer(1, .f32, 2), &.{2});
    const dx = (try gradient(&g, m, ctx, &.{buf}))[0];
    // column 0 is [3, 1, 3]: a tie. Column 1 is [0, 5, 2]
    const got = try evalWith(&g, &.{ buf, g.buffer(1, .f32, 2) }, &.{ &.{ 3, 0, 1, 5, 3, 2 }, &.{ 10, 7 } }, dx);
    try t.expectEqualSlices(f64, &.{ 5, 0, 0, 7, 5, 0 }, got);
}

test "a matmul's gradient is two matmuls (035)" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const m = 3;
    const k = 4;
    const n = 5;
    const a_buf = g.buffer(0, .f32, m * k);
    const b_buf = g.buffer(1, .f32, k * n);
    const dc_buf = g.buffer(2, .f32, m * n);
    // C[i, j] = sum over kk of A[i, kk] * B[kk, j], the leading-axis way (195)
    const a = try g.reshape(a_buf, &.{ m, k });
    const b = try g.reshape(b_buf, &.{ k, n });
    const a3 = try g.permute(try g.expand(try g.permute(a, &.{ 1, 0 }), &.{n}), &.{ 1, 2, 0 }); // [k, m, n]
    const b3 = try g.permute(try g.expand(b, &.{m}), &.{ 1, 0, 2 }); //                          [k, m, n]
    const c = try g.reduce(try g.mul(a3, b3), .add, 1);
    const d = try gradient(&g, c, try g.reshape(dc_buf, &.{ m, n }), &.{ a_buf, b_buf });
    const av = try randomData(&g, m * k, 20);
    const bv = try randomData(&g, k * n, 21);
    const dcv = try randomData(&g, m * n, 22);
    const bufs = &.{ a_buf, b_buf, dc_buf };
    const data: []const []const f64 = &.{ av, bv, dcv };
    const da = try evalWith(&g, bufs, data, d[0]);
    const db = try evalWith(&g, bufs, data, d[1]);
    // 035: dA = dC · Bᵀ and dB = Aᵀ · dC
    for (0..m) |i| for (0..k) |kk| {
        var want: f64 = 0;
        for (0..n) |j| want += dcv[i * n + j] * bv[kk * n + j];
        try t.expectApproxEqAbs(want, da[i * k + kk], 1e-5);
    };
    for (0..k) |kk| for (0..n) |j| {
        var want: f64 = 0;
        for (0..m) |i| want += av[i * k + kk] * dcv[i * n + j];
        try t.expectApproxEqAbs(want, db[kk * n + j], 1e-5);
    };
}

test "softmax's structure, end to end, against finite differences" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const rows = 3;
    const n = 5;
    const buf = g.buffer(0, .f32, rows * n);
    // per row: (x - max) * x / sum((x - max)^2 + 1), with the row axis
    // permuted to the back so the reduces pop the leading axis
    const x = try g.permute(try g.reshape(buf, &.{ rows, n }), &.{ 1, 0 }); // [n, rows]
    const mx = try g.expand(try g.reduce(x, .max, 1), &.{n});
    const d = try g.add(x, try neg(&g, mx));
    const denom = try g.reduce(try g.add(try g.mul(d, d), try full(&g, 1, d.shape)), .add, 1);
    const y = try g.mul(try g.mul(d, x), try g.expand(try g.alu(.recip, &.{denom}), &.{n}));
    try expectVjp(&g, &.{buf}, &.{try randomData(&g, rows * n, 30)}, 1, y, 31);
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

//@include autodiff

//
// ─── Exercise 261: how shards move through ops ────────────────────────
//
// 260 put a tensor on several devices. Now compute with it. The compiler
// never asks you to write per-device code: each op on a sharded value
// becomes the same op on every device's block, and the only question is
// what happens to the AXIS. tinygrad answers it op by op, in multi_pm
// (tinygrad/schedule/multi.py), and so do we:
//
//   ALU      alu_multi. Every src sharded on the same axis: run the op on
//            each block. A value every device holds WHOLE meeting a
//            sharded one: it takes its block (260's subview). Two srcs
//            sharded on DIFFERENT axes would need data moved between
//            devices first; tinygrad copies (shard_srcs), we refuse.
//   PERMUTE  the axis goes where the permutation puts it:
//            new axis = the position of the old one in perm.
//            (passthrough_multi, and UOp._axis_after: marg.index(axis))
//   EXPAND   new leading axes (182) push it back: axis + len(front).
//   RESHAPE  reshape_multi. A device's block must stay one block. With
//            the old shape s, sharded on axis a, the new axis is the
//            LAST k with prod(new[0..k]) == prod(s[0..a]) (the axes
//            before it hold the same number of elements), and new[k]
//            must split evenly over the devices. Then every device does
//            the reshape on its own block, with new[k] / ndev on axis k.
//            No such k: "reshape moved items between shards".
//               (4, 6) on axis 0  ->  (24): k = 0, each device 12
//               (4, 6) on axis 1  ->  (4, 2, 3): k = 1, (4, 1, 3) each
//               (4, 6) on axis 1  ->  (24): no k; the columns interleave
//   SHRINK   only the whole sharded axis (pad_multi asserts it; shrink_multi
//   PAD      can select one whole block, with a copy). Other axes: as usual.
//   REDUCE   reduce_multi, and the one that matters. A REDUCE pops `pop`
//            leading axes. If the sharded axis survives (a >= pop), each
//            device reduces its own block, no communication: the axis is
//            now a - pop. If it is popped (a < pop), each device holds a
//            PARTIAL result, and the real one is `op` over all devices:
//            an ALL-REDUCE. tinygrad: local.allreduce(op, device).
//
// You can watch tinygrad make that choice (411dd8d, DEV=CPU, DEBUG=2):
//
//     xs = Tensor.rand(4, 6).realize().shard(("CPU:0", "CPU:1"), axis=0)
//     (xs * 2).sum(axis=0)   prints  NAIVE ALLREDUCE 2x6 | dtypes.f32
//     (xs * 2).sum(axis=1)   prints  no all-reduce; the result stays sharded
//
// Here, allreduce() records a Collective (260) and gives back a value
// every device holds whole, read from a new buffer, `out`: the place the
// all-reduce will leave its answer. 262 lowers it to copies and kernels.
// Until then, the tests do it the simplest way: every device reads all
// the partials and combines them in device order.
//
// One consequence worth predicting before you run the tests. A sum over
// the sharded axis is (sum of block 0) + (sum of block 1) + ..., not one
// long sum: float addition isn't associative (146), so it can differ from
// the 1-device answer in the last bits. Exact for integers; for floats,
// exactly the sum of the blocks' sums.
//
// YOUR TASK: the axis rules of aluMulti, permuteMulti, expandMulti,
// reshapeMulti and reduceMulti.
//
const std = @import("std");

//@export multi_rules
/// An ALU op on sharded values. (tinygrad: alu_multi)
fn aluMulti(sh: *Sharder, op: Op, srcs: []const Multi) Error!Multi {
    const g = sh.g;
    var axis: ?usize = null;
    for (srcs) |m| {
        const a = m.axis orelse continue;
        if (axis != null and axis.? != a) return g.fail("srcs sharded on different axes: reshard one first");
        axis = a;
    }
    const locals = g.alloc.alloc(*const UOp, srcs.len) catch @panic("out of memory");
    for (srcs, locals) |m, *l| {
        // a whole value next to a sharded one: take this device's block of it
        l.* = if (⟪m.axis == null and axis != null|||???⟫) try sh.subview(m.local, axis.?) else m.local;
    }
    return .{ .local = try g.alu(op, locals), .axis = axis, .dev = sh.dev };
}

fn permuteMulti(sh: *Sharder, m: Multi, perm: []const usize) Error!Multi {
    const local = try sh.g.permute(m.local, perm);
    const a = m.axis orelse return .{ .local = local, .axis = null, .dev = sh.dev };
    return .{ .local = local, .axis = ⟪std.mem.indexOfScalar(usize, perm, a).?|||???⟫, .dev = sh.dev };
}

fn expandMulti(sh: *Sharder, m: Multi, front: []const usize) Error!Multi {
    const local = try sh.g.expand(m.local, front);
    const a = m.axis orelse return .{ .local = local, .axis = null, .dev = sh.dev };
    return .{ .local = local, .axis = ⟪a + front.len|||???⟫, .dev = sh.dev };
}

/// (tinygrad: reshape_multi, and UOp._axis_after)
fn reshapeMulti(sh: *Sharder, m: Multi, new: []const usize) Error!Multi {
    const g = sh.g;
    const a = m.axis orelse return .{ .local = try g.reshape(m.local, new), .axis = null, .dev = sh.dev };
    const old = m.shape(g);
    if (prod(old) != prod(new)) return g.fail("RESHAPE can't change the number of elements");
    const before = ⟪prod(old[0..a])|||???⟫; // elements in the axes before the sharded one
    var k = new.len;
    const found = while (k > 0) {
        k -= 1;
        if (prod(new[0..k]) == before) break true;
    } else false;
    if (!found or new[k] % sh.devices() != 0) return g.fail("this reshape moves items between shards");
    const local = g.alloc.dupe(usize, new) catch @panic("out of memory");
    local[k] = ⟪new[k] / sh.devices()|||???⟫;
    return .{ .local = try g.reshape(m.local, local), .axis = k, .dev = sh.dev };
}

/// SHRINK or PAD: only the whole of the sharded axis. (tinygrad: pad_multi, shrink_multi)
fn shrinkPadMulti(sh: *Sharder, op: Op, m: Multi, offsets: []const usize, sizes: []const usize) Error!Multi {
    const g = sh.g;
    const a = m.axis orelse {
        const local = if (op == .pad) try g.pad(m.local, offsets, sizes) else try g.shrink(m.local, offsets, sizes);
        return .{ .local = local, .axis = null, .dev = sh.dev };
    };
    if (offsets[a] != 0 or sizes[a] != m.shape(g)[a]) return g.fail("SHRINK and PAD can't cut the sharded axis");
    const local_sizes = g.alloc.dupe(usize, sizes) catch @panic("out of memory");
    local_sizes[a] = m.local.shape[a];
    const local = if (op == .pad) try g.pad(m.local, offsets, local_sizes) else try g.shrink(m.local, offsets, local_sizes);
    return .{ .local = local, .axis = a, .dev = sh.dev };
}

/// (tinygrad: reduce_multi)
fn reduceMulti(sh: *Sharder, m: Multi, op: Op, pop: u32) Error!Multi {
    const local = try sh.g.reduce(m.local, op, pop);
    const a = m.axis orelse return .{ .local = local, .axis = null, .dev = sh.dev };
    // the sharded axis was reduced away: every device holds a partial result
    if (⟪a < pop|||???⟫) return allreduce(sh, local, op);
    return .{ .local = local, .axis = ⟪a - pop|||???⟫, .dev = sh.dev };
}

/// `op` of every device's `partial`, on every device. Records a Collective,
/// and gives back the value read from its `out` buffer. The same partial
/// asked twice is one collective: rebuilding a program mustn't double the
/// communication. (tinygrad: UOp.allreduce, Ops.ALLREDUCE)
fn allreduce(sh: *Sharder, partial: *const UOp, op: Op) Error!Multi {
    const g = sh.g;
    for (sh.collectives.items) |c| {
        if (c.partial == partial and c.op == op) return .{ .local = try sh.reshapeTo(c.out, partial.shape), .axis = null, .dev = sh.dev };
    }
    const n = prod(partial.shape); // flat, even for a scalar: 262 indexes into it
    const dtype = commit(partial.dtype);
    const c: Collective = .{
        .partial = partial,
        .op = op,
        .out = g.buffer(sh.slot, dtype, n),
        .mine = g.buffer(sh.slot + 1, dtype, n),
        .recv = g.buffer(sh.slot + 2, dtype, n),
    };
    sh.slot += 3;
    sh.collectives.append(g.alloc, c) catch @panic("out of memory");
    return .{ .local = try sh.reshapeTo(c.out, partial.shape), .axis = null, .dev = sh.dev };
}

/// Matmul, the leading-axis way (195's gemm), on sharded values:
/// a (m, k) times b (k, n). Whatever is sharded stays sharded, and a
/// sharded k means an all-reduce.
fn matmulMulti(sh: *Sharder, a: Multi, b: Multi) Error!Multi {
    const g = sh.g;
    const as = a.shape(g);
    const bs = b.shape(g);
    if (as.len != 2 or bs.len != 2 or as[1] != bs[0]) return g.fail("matmul needs (m, k) and (k, n)");
    // a3[k, i, j] = a[i, k], b3[k, i, j] = b[k, j]; multiply, reduce k
    const a3 = try permuteMulti(sh, try expandMulti(sh, try permuteMulti(sh, a, &.{ 1, 0 }), &.{bs[1]}), &.{ 1, 2, 0 });
    const b3 = try permuteMulti(sh, try expandMulti(sh, b, &.{as[0]}), &.{ 1, 0, 2 });
    return reduceMulti(sh, try aluMulti(sh, .mul, &.{ a3, b3 }), .add, 1);
}
//@end

const t = std.testing;

/// Every collective, the simplest way: each device's partial, combined in
/// device order, written into every device's `out`. (262 does it properly.)
fn syncNaive(sh: *Sharder, cl: *Cluster) !void {
    for (sh.collectives.items) |c| {
        const pm: Multi = .{ .local = c.partial, .axis = null, .dev = sh.dev };
        const total = try cl.realizeOn(sh, pm, 0);
        for (1..sh.devices()) |d| {
            for (total, try cl.realizeOn(sh, pm, d)) |*acc, v| acc.* = execAlu(c.op, c.out.arg.param.dtype, &.{ acc.*, v });
        }
        for (0..sh.devices()) |d| @memcpy(cl.storage(d, c.out), total);
    }
}

fn realize(sh: *Sharder, cl: *Cluster, m: Multi) ![]f64 {
    try syncNaive(sh, cl);
    return cl.gather(sh, m);
}

/// Random f32 values (or small integers), as f64.
fn randomData(g: *Graph, rand: std.Random, n: usize, ints: bool) []f64 {
    const out = g.alloc.alloc(f64, n) catch unreachable;
    for (out) |*v| v.* = if (ints) @floatFromInt(rand.intRangeAtMost(i32, -9, 9)) else @as(f32, rand.float(f32) * 2 - 1);
    return out;
}

/// relu(x * w + 1), then a sum over axis `red` (moved to the front): a
/// small program with ALU ops, a broadcast, a whole operand, a permute and
/// a reduce. x is sharded on `axis`, w is held whole by every device.
fn program(sh: *Sharder, x: Multi, w: Multi, red: usize) !Multi {
    const g = sh.g;
    const s = x.shape(g);
    const one = sh.everywhere(try g.expand(g.float(1), s));
    const zero = sh.everywhere(try g.expand(g.float(0), s));
    const y = try aluMulti(sh, .max, &.{ try aluMulti(sh, .add, &.{ try aluMulti(sh, .mul, &.{ x, w }), one }), zero });
    const perm: []const usize = if (red == 0) &.{ 0, 1 } else &.{ 1, 0 };
    return reduceMulti(sh, try permuteMulti(sh, y, perm), .add, 1);
}

test "the axis, op by op" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var sh = Sharder.init(&g, 2);
    const x = try sh.shard(0, .f32, &.{ 4, 6 }, 1);
    try t.expectEqual(0, (try permuteMulti(&sh, x, &.{ 1, 0 })).axis);
    try t.expectEqual(1, (try permuteMulti(&sh, x, &.{ 0, 1 })).axis);
    const x3 = try reshapeMulti(&sh, try sh.shard(1, .f32, &.{ 2, 3, 4 }, 2), &.{ 6, 4 });
    try t.expectEqual(1, x3.axis);
    try t.expectEqual(2, (try permuteMulti(&sh, try reshapeMulti(&sh, x3, &.{ 2, 3, 4 }), &.{ 1, 0, 2 })).axis);
    try t.expectEqual(3, (try expandMulti(&sh, x, &.{ 5, 7 })).axis);
    try t.expectEqualSlices(usize, &.{ 5, 7, 4, 6 }, (try expandMulti(&sh, x, &.{ 5, 7 })).shape(&g));
    // (4, 6) on axis 1 -> (4, 2, 3): axis 1, each device (4, 1, 3)
    const r = try reshapeMulti(&sh, x, &.{ 4, 2, 3 });
    try t.expectEqual(1, r.axis);
    try t.expectEqualSlices(usize, &.{ 4, 1, 3 }, r.local.shape);
    // (4, 6) on axis 0 -> (24): one block of 12 each; and -> (2, 12): (1, 12) each
    const x0 = try sh.shard(2, .f32, &.{ 4, 6 }, 0);
    try t.expectEqualSlices(usize, &.{12}, (try reshapeMulti(&sh, x0, &.{24})).local.shape);
    try t.expectEqualSlices(usize, &.{ 1, 12 }, (try reshapeMulti(&sh, x0, &.{ 2, 12 })).local.shape);
    // size-1 axes: the LAST axis with the right prefix, (4, 6) -> (4, 1, 6) is on axis 2
    const r1 = try reshapeMulti(&sh, x, &.{ 4, 1, 6 });
    try t.expectEqual(2, r1.axis);
    try t.expectEqualSlices(usize, &.{ 4, 1, 3 }, r1.local.shape);
    // ...and the axes before a sharded axis 0: (4, 6) -> (1, 4, 6) is on axis 1
    try t.expectEqual(1, (try reshapeMulti(&sh, x0, &.{ 1, 4, 6 })).axis);
    // what can't work
    try t.expectError(error.Spec, reshapeMulti(&sh, x, &.{24})); //            columns interleave
    try t.expectError(error.Spec, reshapeMulti(&sh, x0, &.{ 3, 8 })); //       rows split unevenly
    var sh3 = Sharder.init(&g, 3);
    try t.expectError(error.Spec, reshapeMulti(&sh3, try sh3.shard(3, .f32, &.{ 3, 6 }, 1), &.{ 3, 2, 3 })); // 2 doesn't split in 3
    try t.expectError(error.Spec, aluMulti(&sh, .add, &.{ try sh.shard(4, .f32, &.{ 4, 4 }, 0), try sh.shard(5, .f32, &.{ 4, 4 }, 1) }));
    try t.expectError(error.Spec, shrinkPadMulti(&sh, .shrink, x0, &.{ 1, 0 }, &.{ 2, 6 }));
    // shrinking and padding the OTHER axis is fine
    const sp = try shrinkPadMulti(&sh, .pad, try shrinkPadMulti(&sh, .shrink, x0, &.{ 0, 1 }, &.{ 4, 4 }), &.{ 0, 2 }, &.{ 4, 9 });
    try t.expectEqual(0, sp.axis);
    try t.expectEqualSlices(usize, &.{ 2, 9 }, sp.local.shape);
}

test "reduces: over the sharded axis means an all-reduce, otherwise none" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var sh = Sharder.init(&g, 2);
    // (2, 3, 4) on axis 2: each device holds (2, 3, 2)
    const m: Multi = .{ .local = try sh.reshapeTo(g.buffer(0, .f32, 12), &.{ 2, 3, 2 }), .axis = 2, .dev = sh.dev };
    const kept = try reduceMulti(&sh, m, .add, 2);
    try t.expectEqual(0, kept.axis);
    try t.expectEqual(0, sh.collectives.items.len);
    const m1: Multi = .{ .local = m.local, .axis = 1, .dev = sh.dev };
    try t.expectEqual(0, (try reduceMulti(&sh, m1, .max, 1)).axis);
    try t.expectEqual(0, sh.collectives.items.len);
    const gone = try reduceMulti(&sh, m1, .add, 2);
    try t.expectEqual(null, gone.axis);
    try t.expectEqual(1, sh.collectives.items.len);
    try t.expectEqualSlices(usize, &.{2}, gone.local.shape);
    // asking again is the same collective
    _ = try reduceMulti(&sh, m1, .add, 2);
    try t.expectEqual(1, sh.collectives.items.len);
    try t.expectEqual(.add, sh.collectives.items[0].op);
}

test "a sharded program equals the 1-device one, bit for bit" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(260);
    const s = [_]usize{ 6, 4 };
    for ([_]bool{ true, false }) |ints| {
        const xd = randomData(&g, prng.random(), 24, ints);
        const wd = randomData(&g, prng.random(), 24, ints);
        for ([_]usize{ 0, 1 }) |red| {
            // the reference: one device
            var sh1 = Sharder.init(&g, 1);
            var cl1 = Cluster.init(&g, 1);
            const x1 = try sh1.shard(0, .f32, &s, 0);
            const w1 = try sh1.replicate(1, .f32, &s);
            cl1.put(x1, xd);
            cl1.put(w1, wd);
            const want = try realize(&sh1, &cl1, try program(&sh1, x1, w1, red));
            for ([_]usize{ 2, 3 }) |n| {
                for ([_]usize{ 0, 1 }) |axis| {
                    if (s[axis] % n != 0) continue;
                    var sh = Sharder.init(&g, n);
                    var cl = Cluster.init(&g, n);
                    const x = try sh.shard(0, .f32, &s, axis);
                    const w = try sh.replicate(1, .f32, &s);
                    cl.put(x, xd);
                    cl.put(w, wd);
                    const y = try program(&sh, x, w, red);
                    const got = try realize(&sh, &cl, y);
                    // reducing over the sharded axis needs exactly one all-reduce
                    try t.expectEqual(@intFromBool(red == axis), sh.collectives.items.len);
                    if (red != axis or ints) {
                        try t.expectEqualSlices(f64, want, got);
                    } else {
                        // floats over the sharded axis: the blocks' sums, summed
                        for (got, want) |v, w_| try t.expectApproxEqAbs(w_, v, 1e-5);
                    }
                }
            }
        }
    }
}

test "the sum over the sharded axis is the sum of the blocks' sums, exactly" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(7);
    const n = 3;
    const xd = randomData(&g, prng.random(), 12 * 5, false);
    var sh = Sharder.init(&g, n);
    var cl = Cluster.init(&g, n);
    const x = try sh.shard(0, .f32, &.{ 12, 5 }, 0);
    cl.put(x, xd);
    const got = try realize(&sh, &cl, try reduceMulti(&sh, x, .add, 1));
    for (0..5) |j| {
        var total: f32 = 0;
        for (0..n) |d| {
            var block: f32 = 0;
            for (0..4) |i| block += @floatCast(xd[(d * 4 + i) * 5 + j]);
            total += block;
        }
        try t.expectEqual(@as(f64, total), got[j]);
    }
}

test "matmul: row-sharded a needs no communication, a sharded k does" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(11);
    const ad = randomData(&g, prng.random(), 4 * 6, true);
    const bd = randomData(&g, prng.random(), 6 * 2, true);
    var want: [8]f64 = @splat(0);
    for (0..4) |i| for (0..2) |j| for (0..6) |k| {
        want[i * 2 + j] += ad[i * 6 + k] * bd[k * 2 + j];
    };
    // a split by rows: c is split by rows too
    {
        var sh = Sharder.init(&g, 2);
        var cl = Cluster.init(&g, 2);
        const a = try sh.shard(0, .f32, &.{ 4, 6 }, 0);
        const b = try sh.replicate(1, .f32, &.{ 6, 2 });
        cl.put(a, ad);
        cl.put(b, bd);
        const c = try matmulMulti(&sh, a, b);
        try t.expectEqual(0, c.axis);
        try t.expectEqual(0, sh.collectives.items.len);
        try t.expectEqualSlices(f64, &want, try realize(&sh, &cl, c));
    }
    // a by columns, b by rows: each device has a partial c, summed
    {
        var sh = Sharder.init(&g, 3);
        var cl = Cluster.init(&g, 3);
        const a = try sh.shard(0, .f32, &.{ 4, 6 }, 1);
        const b = try sh.shard(1, .f32, &.{ 6, 2 }, 0);
        cl.put(a, ad);
        cl.put(b, bd);
        const c = try matmulMulti(&sh, a, b);
        try t.expectEqual(null, c.axis);
        try t.expectEqual(1, sh.collectives.items.len);
        try t.expectEqualSlices(f64, &want, try realize(&sh, &cl, c));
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

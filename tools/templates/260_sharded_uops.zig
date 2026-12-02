//
// ─── Exercise 260: a sharded tensor, as UOps ──────────────────────────
//
// Chapter 48: multiple devices, the way the compiler sees them. 10-411's
// week 9 (10-411.com, read December 2, 2026): "Multiple GPUs and
// sharding. Scale up training jobs by using DEVICE to partition tensors
// and their computation across GPUs." 053, 109 and 138-140 had the ideas
// as hand-written loops. Here the compiler does it: you write ONE tensor
// program, say which inputs are split over which devices, and the
// compiler works out what each device computes, and when they must talk.
//
// tinygrad's version is in tinygrad/schedule/multi.py. Tensor.shard(
// devices, axis) builds (uop/ops.py, UOp.shard):
//
//     rng   = RANGE(len(devices), AxisType.DEVICE)        the device axis
//     local = SHRINK(COPY(x, devices), axis: [rng*sz, rng*sz + sz))
//     x'    = UNSHARD(local, rng)  arg=(axis,)
//
// `local` is what ONE device holds, written once for all of them, in
// terms of a RANGE over the devices. UNSHARD says "glue the devices'
// locals together along `axis`": its shape is local's shape with that
// axis times the device count. So a 4x6 tensor sharded on axis 0 over 2
// devices is a (2, 6) program, run twice. multi.py's own comment: "this
// is the same pattern as unrolled ranges". And to get device i's program,
// tinygrad substitutes the constant i for the device RANGE (_apply_shrink,
// _shard_idx): 184's substitute, nothing more.
//
// Two things differ here, both because Part V's IR is a little smaller:
//
//   * Our Op enum (182) has no UNSHARD. Multi, below, is a struct holding
//     the same three things: the local UOp, the axis, the device RANGE.
//   * Our SHRINK takes constant offsets only, so `rng * sz` can't be one.
//     We say the same thing another way: split the axis into (ndev, sz),
//     PERMUTE the ndev axis to the front, and INDEX it with the device
//     range (182: an INDEX pops a leading axis):
//
//        (6, 4), axis 0, 2 devices:  RESHAPE [2 3 4]  PERMUTE [0 1 2]
//                                    INDEX by dev  ->  (3, 4)
//        (6, 4), axis 1, 2 devices:  RESHAPE [6 2 2]  PERMUTE [1 0 2]
//                                    INDEX by dev  ->  (6, 2)
//
//     Device i's program: substitute i for dev. That leaves an INDEX by a
//     constant, which rangeify (193) can't lower, so we rewrite it into
//     what it means: SHRINK one row at offset i, then RESHAPE the axis
//     away. (tinygrad's shard_subview, multi.py, is this function.)
//
// Memory. A sharded input is ONE BUFFER UOp, and every device holds its
// own numbers for it, the way tinygrad's BUFFER with a tuple of devices
// is one UOp and len(devices) real allocations (MSELECT(i) picks one).
// The Cluster below simulates N devices on your CPU: each has its own
// memory, a map from BUFFER to numbers, and runs its own kernels: device
// i's program goes through Part V's scheduler (194), and its CALLs run in
// 188's interpreter, on device i's memory only. Nothing is shared.
//
// Two things to notice in the tests. A sharded input gives every device
// the SAME kernel: one body, hash-consed (194), launched N times. A
// REPLICATED input (every device holds all of it) that meets a sharded
// one must be sliced, and then each device's kernel has its own offset.
//
// YOUR TASK: Multi.shape(), the three steps of subview(), the device
// constant in select(), and the SHRINK that an INDEX by a constant
// becomes.
//
const std = @import("std");

//@export multi_core
/// The device axis is a RANGE whose slot no kernel ever uses, so it can't
/// be mistaken for a loop. (tinygrad: a RANGE with AxisType.DEVICE)
const device_slot: i64 = 1_000_000;

/// A tensor spread over devices. tinygrad: UNSHARD(local, dev), arg=(axis,).
const Multi = struct {
    local: *const UOp, // what ONE device holds; may mention dev
    axis: ?usize, //      the axis that is split; null: every device holds all of it
    dev: *const UOp, //   RANGE(ndev) at device_slot

    fn ndev(m: Multi) usize {
        return @intCast(m.dev.src[0].intValue().?);
    }

    /// The whole tensor's shape: the local one, ndev times longer on the axis.
    fn shape(m: Multi, g: *Graph) []const usize {
        const s = g.alloc.dupe(usize, m.local.shape) catch @panic("out of memory");
        if (m.axis) |a| s[a] = ⟪s[a] * m.ndev()|||???⟫;
        return s;
    }
};

/// One all-reduce the program needs (261 makes them, 262 lowers them):
/// every device has computed `partial`; afterwards every device's `out`
/// holds `op` of all the devices' partials. `mine` and `recv` are scratch
/// buffers for the lowering: each device's own partial, and what it has
/// just been sent.
const Collective = struct { partial: *const UOp, op: Op, out: *const UOp, mine: *const UOp, recv: *const UOp };

/// Builds sharded programs for ndev devices.
const Sharder = struct {
    g: *Graph,
    dev: *const UOp,
    slot: u32 = 1000, // slots for the buffers the sharder makes itself
    collectives: std.ArrayList(Collective) = .empty,

    fn init(g: *Graph, ndev: usize) Sharder {
        return .{ .g = g, .dev = g.range(ndev, device_slot) };
    }

    fn devices(sh: *const Sharder) usize {
        return @intCast(sh.dev.src[0].intValue().?);
    }

    fn reshapeTo(sh: *Sharder, x: *const UOp, s: []const usize) Error!*const UOp {
        return if (sameShape(x.shape, s)) x else sh.g.reshape(x, s);
    }

    /// An input split along `axis`: each device's BUFFER holds its block.
    fn shard(sh: *Sharder, slot: u32, dtype: DType, whole: []const usize, axis: usize) Error!Multi {
        const g = sh.g;
        if (axis >= whole.len or whole[axis] % sh.devices() != 0) return g.fail("a sharded axis must split evenly over the devices");
        const s = g.alloc.dupe(usize, whole) catch @panic("out of memory");
        s[axis] /= sh.devices();
        const buf = g.buffer(slot, dtype, prod(s));
        return .{ .local = try sh.reshapeTo(buf, s), .axis = axis, .dev = sh.dev };
    }

    /// An input every device holds all of.
    fn replicate(sh: *Sharder, slot: u32, dtype: DType, whole: []const usize) Error!Multi {
        const buf = sh.g.buffer(slot, dtype, prod(whole));
        return .{ .local = try sh.reshapeTo(buf, whole), .axis = null, .dev = sh.dev };
    }

    /// A value every device computes in full, like a constant.
    fn everywhere(sh: *Sharder, u: *const UOp) Multi {
        return .{ .local = u, .axis = null, .dev = sh.dev };
    }

    /// The block of `full` (a value every device holds whole) that this
    /// device owns along `axis`, written with the device range.
    /// (tinygrad: shard_subview, and _shard)
    fn subview(sh: *Sharder, full: *const UOp, axis: usize) Error!*const UOp {
        const g = sh.g;
        const n = sh.devices();
        const s = full.shape;
        // a scalar broadcast is the same on every device: just broadcast it smaller
        if (full.op == .expand and full.src[0].shape.len == 0) {
            const local = g.alloc.dupe(usize, s) catch @panic("out of memory");
            local[axis] /= n;
            return g.expand(full.src[0], local);
        }
        if (s[axis] % n != 0) return g.fail("a sharded axis must split evenly over the devices");
        // 1. split the axis into (n, its size / n)
        const split = std.mem.concat(g.alloc, usize, &.{ s[0..axis], &.{ ⟪n, s[axis] / n|||???, ???⟫ }, s[axis + 1 ..] }) catch @panic("out of memory");
        // 2. move the n axis to the front, keeping the others in order
        const perm = g.alloc.alloc(usize, split.len) catch @panic("out of memory");
        perm[0] = ⟪axis|||???⟫;
        for (perm[1..], 0..) |*p, i| p.* = if (i < axis) i else i + 1;
        // 3. pop it with the device range
        return g.index(try g.permute(try g.reshape(full, split), perm), &.{⟪sh.dev|||???⟫});
    }

    /// Device i's own program: i for the device range, and every INDEX by a
    /// constant (of a value, not memory) turned into a SHRINK. (tinygrad:
    /// MSELECT, and _apply_shrink substituting the DEVICE range)
    fn select(sh: *Sharder, u: *const UOp, i: usize) Error!*const UOp {
        var map = Subst.init(sh.g.alloc);
        map.put(sh.dev, ⟪sh.g.int(@intCast(i))|||???⟫) catch @panic("out of memory");
        var done = Subst.init(sh.g.alloc);
        return foldConstIndex(sh.g, try substitute(sh.g, u, &map), &done);
    }
};

fn isMemory(u: *const UOp) bool {
    return switch (u.op) {
        .buffer, .alloc, .after, .param => true,
        else => false,
    };
}

/// INDEX(x, c0, c1, ...) of a value x with constant c's is x's block at
/// [c0, c1, ...]: a SHRINK of size 1 on those axes, then a RESHAPE that
/// drops them.
fn foldConstIndex(g: *Graph, u: *const UOp, done: *Subst) Error!*const UOp {
    if (done.get(u)) |d| return d;
    const src = g.alloc.alloc(*const UOp, u.src.len) catch @panic("out of memory");
    for (u.src, src) |s, *n| n.* = try foldConstIndex(g, s, done);
    var out = try g.new(u.op, src, u.arg);
    const const_index = out.op == .index and !isMemory(src[0]) and for (src[1..]) |s| {
        if (s.intValue() == null) break false;
    } else true;
    if (const_index) {
        const x = src[0];
        const k = src.len - 1;
        const offsets = g.alloc.alloc(usize, x.shape.len) catch @panic("out of memory");
        const sizes = g.alloc.dupe(usize, x.shape) catch @panic("out of memory");
        @memset(offsets, 0);
        for (src[1..], 0..) |c, j| {
            offsets[j] = @intCast(c.intValue().?);
            sizes[j] = ⟪1|||???⟫;
        }
        out = try g.reshape(try g.shrink(x, offsets, sizes), x.shape[k..]);
    }
    done.put(u, out) catch @panic("out of memory");
    return out;
}

/// N simulated devices: each with its own memory and its own kernel launches.
const Cluster = struct {
    g: *Graph,
    mem: []std.AutoHashMap(*const UOp, []f64), // device d's numbers for each BUFFER
    launches: usize = 0, //                      kernels run, over all devices

    fn init(g: *Graph, ndev: usize) Cluster {
        const mem = g.alloc.alloc(std.AutoHashMap(*const UOp, []f64), ndev) catch @panic("out of memory");
        for (mem) |*m| m.* = .init(g.alloc);
        return .{ .g = g, .mem = mem };
    }

    /// Device d's numbers for a BUFFER (zeros, the first time).
    fn storage(cl: *Cluster, d: usize, buf: *const UOp) []f64 {
        const gop = cl.mem[d].getOrPut(buf) catch @panic("out of memory");
        if (!gop.found_existing) {
            gop.value_ptr.* = cl.g.alloc.alloc(f64, prod(buf.shape)) catch @panic("out of memory");
            @memset(gop.value_ptr.*, 0);
        }
        return gop.value_ptr.*;
    }

    /// Run kernels on device d: an interpreter that sees d's memory only.
    fn launch(cl: *Cluster, d: usize, calls: []const *const UOp) RunError!void {
        var it = Interp.init(cl.g);
        it.memory = cl.mem[d];
        defer cl.mem[d] = it.memory;
        for (calls) |c| _ = try it.eval(c);
        cl.launches += calls.len;
    }

    fn evalOn(cl: *Cluster, d: usize, u: *const UOp) RunError!Value {
        var it = Interp.init(cl.g);
        it.memory = cl.mem[d];
        defer cl.mem[d] = it.memory;
        return it.eval(u);
    }

    /// Copy a whole tensor from the host onto the devices that hold m: a
    /// sharded m gets each device its block, a replicated one all of it.
    /// (tinygrad: the COPY to a tuple of devices, with the SHRINK moved
    /// before it, so only the block is sent)
    fn put(cl: *Cluster, m: Multi, data: []const f64) void {
        var buf = m.local;
        while (buf.op == .reshape) buf = buf.src[0];
        std.debug.assert(buf.op == .buffer);
        const idx = cl.g.alloc.alloc(usize, m.local.shape.len) catch @panic("out of memory");
        const whole = m.shape(cl.g);
        for (0..m.ndev()) |d| {
            for (cl.storage(d, buf), 0..) |*v, pos| v.* = data[blockPos(pos, m.local.shape, whole, m.axis, d, idx)];
        }
    }

    /// Run device d's program for m: select it (Sharder.select), schedule it
    /// into kernels (194), launch them on d. The numbers d ends up with.
    fn realizeOn(cl: *Cluster, sh: *Sharder, m: Multi, d: usize) (RunError || error{OutOfMemory})![]f64 {
        const y = try sh.select(m.local, d);
        if (y.op == .buffer or y.op == .constant) return cl.g.alloc.dupe(f64, (try cl.evalOn(d, y)).data);
        const s = try schedule(cl.g, &.{y});
        try cl.launch(d, s.calls);
        const out = s.lower.filled.get(y).?.src[0];
        return cl.g.alloc.dupe(f64, cl.storage(d, out));
    }

    /// m, brought back to one place: the devices' blocks put together
    /// along the axis, or device 0's copy if every device holds all of it.
    /// (tinygrad: copy_multi)
    fn gather(cl: *Cluster, sh: *Sharder, m: Multi) (RunError || error{OutOfMemory})![]f64 {
        if (m.axis == null) return cl.realizeOn(sh, m, 0);
        const whole = m.shape(cl.g);
        const out = try cl.g.alloc.alloc(f64, prod(whole));
        const idx = try cl.g.alloc.alloc(usize, whole.len);
        for (0..m.ndev()) |d| {
            const part = try cl.realizeOn(sh, m, d);
            for (part, 0..) |v, pos| out[blockPos(pos, m.local.shape, whole, m.axis, d, idx)] = v;
        }
        return out;
    }
};

/// Where element `pos` of device d's block (shape `local`) lives in the
/// whole tensor (shape `whole`): the same index, moved d blocks along the axis.
fn blockPos(pos: usize, local: []const usize, whole: []const usize, axis: ?usize, d: usize, idx: []usize) usize {
    unravel(pos, local, idx);
    if (axis) |a| idx[a] += d * local[a];
    return ravel(idx, whole);
}
//@end

const t = std.testing;

fn iota(g: *Graph, n: usize) []f64 {
    const out = g.alloc.alloc(f64, n) catch unreachable;
    for (out, 0..) |*v, i| v.* = @floatFromInt(i * 3 % 17);
    return out;
}

/// The block of a row-major whole tensor that device d owns along axis.
fn hostBlock(g: *Graph, data: []const f64, whole: []const usize, axis: usize, ndev: usize, d: usize) []f64 {
    const local = g.alloc.dupe(usize, whole) catch unreachable;
    local[axis] /= ndev;
    const out = g.alloc.alloc(f64, prod(local)) catch unreachable;
    const idx = g.alloc.alloc(usize, whole.len) catch unreachable;
    for (out, 0..) |*v, pos| {
        unravel(pos, local, idx);
        idx[axis] += d * local[axis];
        v.* = data[ravel(idx, whole)];
    }
    return out;
}

test "a shard is a block, and gathering puts the blocks back" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const whole = [_]usize{ 4, 6 };
    const data = iota(&g, 24);
    for ([_]usize{ 2, 3 }) |n| {
        for ([_]usize{ 0, 1 }) |axis| {
            if (whole[axis] % n != 0) continue;
            var sh = Sharder.init(&g, n);
            var cl = Cluster.init(&g, n);
            const m = try sh.shard(@intCast(n * 2 + axis), .f32, &whole, axis);
            try t.expectEqualSlices(usize, &whole, m.shape(&g));
            cl.put(m, data);
            for (0..n) |d| try t.expectEqualSlices(f64, hostBlock(&g, data, &whole, axis, n, d), try cl.realizeOn(&sh, m, d));
            try t.expectEqualSlices(f64, data, try cl.gather(&sh, m));
        }
    }
}

test "every device has its own memory" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var sh = Sharder.init(&g, 2);
    var cl = Cluster.init(&g, 2);
    const m = try sh.shard(0, .f32, &.{ 4, 2 }, 0);
    cl.put(m, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
    const buf = m.local.src[0];
    // one BUFFER UOp, two allocations
    try t.expect(cl.storage(0, buf).ptr != cl.storage(1, buf).ptr);
    try t.expectEqualSlices(f64, &.{ 1, 2, 3, 4 }, cl.storage(0, buf));
    try t.expectEqualSlices(f64, &.{ 5, 6, 7, 8 }, cl.storage(1, buf));
    try t.expectEqual(4, cl.storage(0, buf).len);
}

test "subview: each device takes its own block of a replicated value" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const whole = [_]usize{ 6, 4, 2 };
    const data = iota(&g, 48);
    for ([_]usize{ 2, 3 }) |n| {
        for ([_]usize{ 0, 1, 2 }) |axis| {
            if (whole[axis] % n != 0) continue;
            var sh = Sharder.init(&g, n);
            var cl = Cluster.init(&g, n);
            const r = try sh.replicate(5, .f32, &whole);
            cl.put(r, data);
            // something computed, not just the buffer: x * 2
            const x2 = try g.mul(r.local, try g.expand(g.float(2), &whole));
            const m: Multi = .{ .local = try sh.subview(x2, axis), .axis = axis, .dev = sh.dev };
            try t.expectEqualSlices(usize, &whole, m.shape(&g));
            const doubled = g.alloc.alloc(f64, data.len) catch unreachable;
            for (doubled, data) |*v, x| v.* = 2 * x;
            for (0..n) |d| {
                try t.expectEqualSlices(f64, hostBlock(&g, doubled, &whole, axis, n, d), try cl.realizeOn(&sh, m, d));
                // device d's program has no device range and no INDEX of a value left
                for (toposort(&g, try sh.select(m.local, d), false)) |u| {
                    try t.expect(u != sh.dev);
                    try t.expect(u.op != .index);
                }
            }
            try t.expectEqualSlices(f64, doubled, try cl.gather(&sh, m));
        }
    }
}

test "the subview, UOp by UOp" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var sh = Sharder.init(&g, 2);
    const full = try g.reshape(g.buffer(0, .f32, 24), &.{ 6, 4 });
    // axis 1: split into (6, 2, 2), the 2 devices to the front, pop them
    const v = try sh.subview(full, 1);
    try t.expect(v == try g.index(try g.permute(try g.reshape(full, &.{ 6, 2, 2 }), &.{ 1, 0, 2 }), &.{sh.dev}));
    try t.expectEqualSlices(usize, &.{ 6, 2 }, v.shape);
    // device 1: the size-1 SHRINK at offset 1 of the device axis, reshaped away
    const split = try g.permute(try g.reshape(full, &.{ 6, 2, 2 }), &.{ 1, 0, 2 });
    try t.expect(try sh.select(v, 1) == try g.reshape(try g.shrink(split, &.{ 1, 0, 0 }, &.{ 1, 6, 2 }), &.{ 6, 2 }));
    // axis 0 on 3 devices: (2, 4) blocks
    var sh3 = Sharder.init(&g, 3);
    const v0 = try sh3.subview(full, 0);
    try t.expect(v0 == try g.index(try g.permute(try g.reshape(full, &.{ 3, 2, 4 }), &.{ 0, 1, 2 }), &.{sh3.dev}));
    // a scalar broadcast isn't sliced at all: it's broadcast smaller
    try t.expect(try sh.subview(try g.expand(g.float(2), &.{ 6, 4 }), 0) == try g.expand(g.float(2), &.{ 3, 4 }));
    // INDEX into memory is a load, not a block: select leaves it alone
    const buf = g.buffer(1, .f32, 8);
    const ld = try g.index(buf, &.{g.int(3)});
    try t.expect(try sh.select(ld, 0) == ld);
}

test "one kernel for every device, or one each" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var sh = Sharder.init(&g, 4);
    // sharded: every device runs the SAME program on its own memory
    const m = try sh.shard(0, .f32, &.{ 8, 3 }, 0);
    const y = try g.mul(m.local, try g.expand(g.float(3), m.local.shape));
    const s0 = try schedule(&g, &.{try sh.select(y, 0)});
    const s3 = try schedule(&g, &.{try sh.select(y, 3)});
    try t.expect(s0.calls[0].src[0] == s3.calls[0].src[0]);
    // replicated and sliced: each device reads its own rows, at its own offset
    const r = try sh.replicate(1, .f32, &.{ 8, 3 });
    const v = try sh.subview(try g.mul(r.local, try g.expand(g.float(3), &.{ 8, 3 })), 0);
    const r0 = try schedule(&g, &.{try sh.select(v, 0)});
    const r3 = try schedule(&g, &.{try sh.select(v, 3)});
    try t.expect(r0.calls[0].src[0] != r3.calls[0].src[0]);
    // and the launches really happen on the cluster: one kernel per device
    var cl = Cluster.init(&g, 4);
    cl.put(m, iota(&g, 24));
    for (0..4) |d| _ = try cl.realizeOn(&sh, .{ .local = y, .axis = 0, .dev = sh.dev }, d);
    try t.expectEqual(4, cl.launches);
}

test "uneven splits are refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var sh = Sharder.init(&g, 2);
    try t.expectError(error.Spec, sh.shard(0, .f32, &.{ 5, 4 }, 0));
    try t.expectError(error.Spec, sh.shard(0, .f32, &.{ 4, 4 }, 2));
    const full = try g.reshape(g.buffer(0, .f32, 15), &.{ 3, 5 });
    try t.expectError(error.Spec, sh.subview(full, 1));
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

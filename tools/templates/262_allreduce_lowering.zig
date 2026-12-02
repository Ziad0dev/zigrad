//
// ─── Exercise 262: lowering the all-reduce ────────────────────────────
//
// 261 left a promise in the program: "here, every device needs `op` of
// everyone's partial". Devices can't read each other's memory, so the
// compiler must turn that into things devices CAN do: copy a range of one
// buffer into another device's buffer, and run kernels on their own
// memory. tinygrad does it in handle_allreduce (tinygrad/schedule/
// allreduce.py), building COPYs (copy_to_device), MSELECTs (pick one
// device's buffer) and ALU ops that the scheduler then turns into
// kernels. It has two main shapes:
//
//   naive   every device copies every other device's whole partial and
//           combines them, in device order:
//             functools.reduce(lambda x,y: x.alu(op, y),
//                              [buf.mselect(i).copy_to_device(device) ...])
//           Each device receives (N - 1) * n numbers.
//
//   ring    109's ring, cut into N chunks: a reduce-scatter (N - 1 steps;
//           in step s, device d sends chunk (d - s) mod N to device d + 1,
//           which COMBINES it into its own), then an all-gather (N - 1
//           steps; device d sends its finished chunk (d + 1 - s) mod N to
//           d + 1, which just COPIES it). Each device receives about
//           2 (N - 1) n / N numbers, however many devices there are.
//
// Which one? tinygrad uses the ring only with more than 2 devices and
// more than 256,000 elements (RING_ALLREDUCE_THRESHOLD): "ring allreduce
// doesn't provide a benefit with only 2 nodes or where number of elements
// is less than 256k (empirically)". With 2 devices the two move exactly
// the same amount (2 (N - 1) n = N (N - 1) n when N = 2: test it below),
// and small ones pay for the extra steps and kernel launches.
//
// Here a plan is a list of Steps, in order:
//
//   copy      len numbers from device `from`'s buffer to device `to`'s
//   kernel    a CALL (194), launched on one device: dst[off + r] =
//             op(dst[off + r], recv[r]) for r in 0..len. It is a lowered
//             kernel like 193's, so it runs in the interpreter and renders
//             to C (195) like any other. And because every device's
//             `out` and `recv` are the same BUFFER UOps (260), the kernel
//             for chunk c is the SAME UOp on every device: N bodies to
//             compile for the whole ring, not N per device.
//
// A property to notice: after either plan every device holds the SAME
// bits. Naive: each device combines the same numbers in the same order.
// Ring: each chunk is combined once, on one device, and then copied. That
// is what keeps data-parallel replicas identical (263). But the ring sums
// in a different order from naive, so for floats the two can differ in
// the last bits.
//
// YOUR TASK: the kernel's index, the chunk each device sends in each
// phase of the ring, where the naive plan starts, and counting only the
// copies that cross between devices.
//
const std = @import("std");

//@export allreduce_plans
const Copy = struct { from: usize, to: usize, src: *const UOp, dst: *const UOp, src_off: usize, dst_off: usize, len: usize };
const Step = union(enum) {
    copy: Copy,
    kernel: struct { dev: usize, call: *const UOp },
};
const Algo = enum { naive, ring };

/// Chunk c of n numbers cut into k: slices of ceil(n / k), as in 053.
fn chunkOf(n: usize, k: usize, c: usize) [2]usize {
    const size = (n + k - 1) / k;
    const lo = @min(c * size, n);
    return .{ lo, @min(lo + size, n) };
}

/// The kernel dst[off + r] = op(dst[off + r], recv[r]), r in 0..len, as a CALL.
fn combineKernel(g: *Graph, op: Op, dst: *const UOp, recv: *const UOp, off: usize, len: usize) Error!*const UOp {
    const r = g.range(len, 0);
    const at = try symbolic(g, ⟪try g.add(r, g.int(@intCast(off)))|||???⟫);
    const v = try g.alu(op, &.{ try g.index(dst, &.{at}), try g.index(recv, &.{⟪r|||???⟫}) });
    const st = try g.store(try g.index(dst, &.{at}), v);
    return toCall(g, try g.end(st, &.{r}));
}

fn push(g: *Graph, steps: *std.ArrayList(Step), s: Step) void {
    steps.append(g.alloc, s) catch @panic("out of memory");
}

/// Everyone fetches everyone's partial and combines them in device order.
fn naivePlan(g: *Graph, c: Collective, ndev: usize) Error![]const Step {
    const n = prod(c.out.shape);
    var steps: std.ArrayList(Step) = .empty;
    const kernel = try combineKernel(g, c.op, c.out, c.recv, 0, n);
    for (0..ndev) |d| {
        // out starts as device 0's partial, then 1, 2, ... are combined in
        push(g, &steps, .{ .copy = .{ .from = ⟪0|||???⟫, .to = d, .src = c.mine, .dst = c.out, .src_off = 0, .dst_off = 0, .len = n } });
        for (⟪1|||???⟫..ndev) |j| {
            push(g, &steps, .{ .copy = .{ .from = j, .to = d, .src = c.mine, .dst = c.recv, .src_off = 0, .dst_off = 0, .len = n } });
            push(g, &steps, .{ .kernel = .{ .dev = d, .call = kernel } });
        }
    }
    return steps.items;
}

/// 109's ring: a reduce-scatter, then an all-gather.
fn ringPlan(g: *Graph, c: Collective, ndev: usize) Error![]const Step {
    const n = prod(c.out.shape);
    var steps: std.ArrayList(Step) = .empty;
    for (0..ndev) |d| push(g, &steps, .{ .copy = .{ .from = d, .to = d, .src = c.mine, .dst = c.out, .src_off = 0, .dst_off = 0, .len = n } });
    // reduce-scatter: chunk (d - s) mod N travels to d + 1 and is combined there
    for (0..ndev - 1) |s| {
        for (0..ndev) |d| {
            const to = (d + 1) % ndev;
            const ch = chunkOf(n, ndev, ⟪(d + ndev - s) % ndev|||???⟫);
            const len = ch[1] - ch[0];
            if (len == 0) continue;
            push(g, &steps, .{ .copy = .{ .from = d, .to = to, .src = c.out, .dst = c.recv, .src_off = ch[0], .dst_off = 0, .len = len } });
            push(g, &steps, .{ .kernel = .{ .dev = to, .call = try combineKernel(g, c.op, c.out, c.recv, ch[0], len) } });
        }
    }
    // device d now has chunk (d + 1) mod N finished. all-gather: pass them on
    for (0..ndev - 1) |s| {
        for (0..ndev) |d| {
            const ch = chunkOf(n, ndev, ⟪(d + 1 + ndev - s) % ndev|||???⟫);
            const len = ch[1] - ch[0];
            if (len == 0) continue;
            push(g, &steps, .{ .copy = .{ .from = d, .to = (d + 1) % ndev, .src = c.out, .dst = ⟪c.out|||???⟫, .src_off = ch[0], .dst_off = ch[0], .len = len } });
        }
    }
    return steps.items;
}

/// What a plan moved: numbers each device sent to another device.
const Traffic = struct {
    sent: []usize,

    fn total(tr: Traffic) usize {
        var s: usize = 0;
        for (tr.sent) |v| s += v;
        return s;
    }
};

/// Run a plan on the cluster, step by step.
fn runPlan(cl: *Cluster, steps: []const Step) RunError!Traffic {
    const sent = cl.g.alloc.alloc(usize, cl.mem.len) catch @panic("out of memory");
    @memset(sent, 0);
    for (steps) |s| switch (s) {
        .copy => |c| {
            const src = cl.storage(c.from, c.src)[c.src_off..][0..c.len];
            @memcpy(cl.storage(c.to, c.dst)[c.dst_off..][0..c.len], src);
            if (⟪c.from != c.to|||???⟫) sent[c.from] += c.len; // a copy within a device crosses no link
        },
        .kernel => |k| try cl.launch(k.dev, &.{k.call}),
    };
    return .{ .sent = sent };
}

/// Which collectives `root` needs: the ones whose `out` it reads, and the
/// ones those need, and so on.
fn neededCollectives(sh: *Sharder, root: *const UOp) []bool {
    const g = sh.g;
    var reach = std.AutoHashMap(*const UOp, void).init(g.alloc);
    for (toposort(g, root, false)) |u| reach.put(u, {}) catch @panic("out of memory");
    const need = g.alloc.alloc(bool, sh.collectives.items.len) catch @panic("out of memory");
    var i = need.len;
    while (i > 0) {
        i -= 1;
        const c = sh.collectives.items[i];
        need[i] = reach.contains(c.out);
        if (need[i]) {
            for (toposort(g, c.partial, false)) |u| reach.put(u, {}) catch @panic("out of memory");
        }
    }
    return need;
}

/// Run every all-reduce `root` needs, in order: each device computes its
/// partial into `mine`, then the plan runs. The numbers that crossed links.
fn sync(sh: *Sharder, cl: *Cluster, root: *const UOp, algo: Algo) (RunError || error{OutOfMemory})!usize {
    var moved: usize = 0;
    for (sh.collectives.items, neededCollectives(sh, root)) |c, need| {
        if (!need) continue;
        for (0..sh.devices()) |d| {
            @memcpy(cl.storage(d, c.mine), try cl.realizeOn(sh, .{ .local = c.partial, .axis = null, .dev = sh.dev }, d));
        }
        const steps = switch (algo) {
            .naive => try naivePlan(sh.g, c, sh.devices()),
            .ring => try ringPlan(sh.g, c, sh.devices()),
        };
        moved += (try runPlan(cl, steps)).total();
    }
    return moved;
}

/// The all-reduces m needs, then m gathered in one place.
fn realize(sh: *Sharder, cl: *Cluster, m: Multi, algo: Algo) (RunError || error{OutOfMemory})![]f64 {
    _ = try sync(sh, cl, m.local, algo);
    return cl.gather(sh, m);
}
//@end

const t = std.testing;

/// A collective of n numbers over ndev devices, with each device's own
/// partial put into `mine` directly.
fn setup(g: *Graph, sh: *Sharder, cl: *Cluster, n: usize, op: Op, partials: []const []const f64) !Collective {
    _ = try allreduce(sh, g.buffer(0, .f32, n), op);
    const c = sh.collectives.items[sh.collectives.items.len - 1];
    for (partials, 0..) |p, d| @memcpy(cl.storage(d, c.mine), p);
    return c;
}

fn randomPartials(g: *Graph, rand: std.Random, ndev: usize, n: usize, ints: bool) []const []const f64 {
    const out = g.alloc.alloc([]const f64, ndev) catch unreachable;
    for (out) |*p| {
        const v = g.alloc.alloc(f64, n) catch unreachable;
        for (v) |*x| x.* = if (ints) @floatFromInt(rand.intRangeAtMost(i32, -50, 50)) else @as(f32, (rand.float(f32) - 0.5) * 1000);
        p.* = v;
    }
    return out;
}

/// op of the partials, folded in device order, in f32.
fn fold(g: *Graph, op: Op, partials: []const []const f64) []f64 {
    const out = g.alloc.dupe(f64, partials[0]) catch unreachable;
    for (partials[1..]) |p| {
        for (out, p) |*a, b| a.* = execAlu(op, .f32, &.{ a.*, b });
    }
    return out;
}

test "both plans: every device ends with the same bits, and the right answer" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(262);
    for ([_]usize{ 1, 2, 3, 4, 5 }) |ndev| {
        for ([_]usize{ 1, 3, 4, 7, 12 }) |n| {
            for ([_]Op{ .add, .max }) |op| {
                for ([_]bool{ true, false }) |ints| {
                    const partials = randomPartials(&g, prng.random(), ndev, n, ints);
                    const want = fold(&g, op, partials);
                    for ([_]Algo{ .naive, .ring }) |algo| {
                        var sh = Sharder.init(&g, ndev);
                        var cl = Cluster.init(&g, ndev);
                        const c = try setup(&g, &sh, &cl, n, op, partials);
                        const steps = if (algo == .naive) try naivePlan(&g, c, ndev) else try ringPlan(&g, c, ndev);
                        _ = try runPlan(&cl, steps);
                        for (0..ndev) |d| {
                            const got = cl.storage(d, c.out);
                            try t.expectEqualSlices(f64, cl.storage(0, c.out), got);
                            // naive folds in device order: exactly the reference
                            if (algo == .naive or ints or op == .max) {
                                try t.expectEqualSlices(f64, want, got);
                            } else {
                                // another order. Sums stay under 5 * 500, where an f32 ulp is
                                // 2^-12; each order's N - 1 adds round by half an ulp each
                                for (want, got) |w, v| try t.expectApproxEqAbs(w, v, 4 * 0x1p-12);
                            }
                        }
                        // and nobody's partial was touched
                        for (partials, 0..) |p, d| try t.expectEqualSlices(f64, p, cl.storage(d, c.mine));
                    }
                }
            }
        }
    }
}

test "what each plan moves" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(1);
    for ([_]usize{ 2, 3, 4, 5 }) |ndev| {
        for ([_]usize{ 7, 20, 60 }) |n| {
            var sh = Sharder.init(&g, ndev);
            var cl = Cluster.init(&g, ndev);
            const c = try setup(&g, &sh, &cl, n, .add, randomPartials(&g, prng.random(), ndev, n, true));
            const naive = try runPlan(&cl, try naivePlan(&g, c, ndev));
            const ring = try runPlan(&cl, try ringPlan(&g, c, ndev));
            // naive: each device sends its whole partial to N - 1 others
            try t.expectEqual(ndev * (ndev - 1) * n, naive.total());
            for (naive.sent) |s| try t.expectEqual((ndev - 1) * n, s);
            // ring: every chunk travels N - 1 links in each phase
            try t.expectEqual(2 * (ndev - 1) * n, ring.total());
            // ...spread over the devices: none sends more than 2 (N - 1) ceil(n / N)
            for (ring.sent) |s| try t.expect(s <= 2 * (ndev - 1) * ((n + ndev - 1) / ndev));
            if (ndev == 2) try t.expectEqual(naive.total(), ring.total()); // tinygrad's "no benefit with only 2 nodes"
        }
    }
}

test "the ring's kernels: one per chunk, shared by every device" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var sh = Sharder.init(&g, 4);
    var cl = Cluster.init(&g, 4);
    var prng = std.Random.DefaultPrng.init(3);
    const c = try setup(&g, &sh, &cl, 16, .add, randomPartials(&g, prng.random(), 4, 16, true));
    var bodies = std.AutoHashMap(*const UOp, void).init(g.alloc);
    var launches: usize = 0;
    for (try ringPlan(&g, c, 4)) |s| if (s == .kernel) {
        bodies.put(s.kernel.call.src[0], {}) catch unreachable;
        launches += 1;
    };
    try t.expectEqual(4 * 3, launches); // N - 1 steps, N devices
    try t.expectEqual(4, bodies.count()); // one per chunk
    var naive_bodies = std.AutoHashMap(*const UOp, void).init(g.alloc);
    for (try naivePlan(&g, c, 4)) |s| if (s == .kernel) naive_bodies.put(s.kernel.call.src[0], {}) catch unreachable;
    try t.expectEqual(1, naive_bodies.count());
    // chunk 1 of 16 over 4: numbers 4..7, as C (195)
    var out: std.Io.Writer.Allocating = .init(g.alloc);
    try renderC(&g, (try combineKernel(&g, .add, c.out, c.recv, 4, 4)).src[0], &out.writer);
    try t.expect(std.mem.indexOf(u8, out.written(), "p0[(r0 + 4)] = (p0[(r0 + 4)] + p1[r0]);") != null);
}

test "through the compiler: a sharded sum, either way" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var prng = std.Random.DefaultPrng.init(5);
    const xd = randomPartials(&g, prng.random(), 1, 8 * 6, true)[0];
    var want: [6]f64 = @splat(0);
    for (0..8) |i| for (0..6) |j| {
        want[j] += xd[i * 6 + j];
    };
    for ([_]Algo{ .naive, .ring }) |algo| {
        var sh = Sharder.init(&g, 4);
        var cl = Cluster.init(&g, 4);
        const x = try sh.shard(0, .f32, &.{ 8, 6 }, 0);
        cl.put(x, xd);
        // sum over the rows, then use it: (x + colsum) summed over rows again
        const s = try reduceMulti(&sh, x, .add, 1);
        const y = try reduceMulti(&sh, try aluMulti(&sh, .add, &.{ x, try expandMulti(&sh, s, &.{8}) }), .add, 1);
        try t.expectEqual(2, sh.collectives.items.len);
        try t.expectEqualSlices(f64, &want, try realize(&sh, &cl, s, algo));
        const got = try realize(&sh, &cl, y, algo);
        for (got, want) |v, w| try t.expectEqual(w * 9, v);
        // only what's needed runs: s alone needs one collective, y both
        const need = neededCollectives(&sh, s.local);
        try t.expect(need[0] and !need[1]);
        const need_y = neededCollectives(&sh, y.local);
        try t.expect(need_y[0] and need_y[1]);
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

//@include render_c

//@include multi_core

//@include multi_rules

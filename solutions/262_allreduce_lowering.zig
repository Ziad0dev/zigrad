// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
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
    const at = try symbolic(g, try g.add(r, g.int(@intCast(off))));
    const v = try g.alu(op, &.{ try g.index(dst, &.{at}), try g.index(recv, &.{r}) });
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
        push(g, &steps, .{ .copy = .{ .from = 0, .to = d, .src = c.mine, .dst = c.out, .src_off = 0, .dst_off = 0, .len = n } });
        for (1..ndev) |j| {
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
            const ch = chunkOf(n, ndev, (d + ndev - s) % ndev);
            const len = ch[1] - ch[0];
            if (len == 0) continue;
            push(g, &steps, .{ .copy = .{ .from = d, .to = to, .src = c.out, .dst = c.recv, .src_off = ch[0], .dst_off = 0, .len = len } });
            push(g, &steps, .{ .kernel = .{ .dev = to, .call = try combineKernel(g, c.op, c.out, c.recv, ch[0], len) } });
        }
    }
    // device d now has chunk (d + 1) mod N finished. all-gather: pass them on
    for (0..ndev - 1) |s| {
        for (0..ndev) |d| {
            const ch = chunkOf(n, ndev, (d + 1 + ndev - s) % ndev);
            const len = ch[1] - ch[0];
            if (len == 0) continue;
            push(g, &steps, .{ .copy = .{ .from = d, .to = (d + 1) % ndev, .src = c.out, .dst = c.out, .src_off = ch[0], .dst_off = ch[0], .len = len } });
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
            if (c.from != c.to) sent[c.from] += c.len; // a copy within a device crosses no link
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

const DType = enum {
    void,
    bool,
    weakint,
    i32,
    weakfloat,
    f32,

    fn isInt(d: DType) bool {
        return d == .weakint or d == .i32;
    }
    fn isFloat(d: DType) bool {
        return d == .weakfloat or d == .f32;
    }
};

/// A literal as written in a program: a bool, an integer or a float.
const Literal = union(enum) { boolean: bool, int: i64, float: f64 };

/// The dtype of a bare literal. tinygrad: the CONST case of dtype_from_uop.
fn literalDType(lit: Literal) DType {
    return switch (lit) {
        .boolean => .bool,
        .int => .weakint,
        .float => .weakfloat,
    };
}

/// Where a type sits on the chain bool -> weakint -> i32 -> weakfloat -> f32.
fn rank(d: DType) u8 {
    return switch (d) {
        .void => unreachable, // void has no value, so it never meets anything
        .bool => 0,
        .weakint => 1,
        .i32 => 2,
        .weakfloat => 3,
        .f32 => 4,
    };
}

/// The least upper bound: the dtype of a + b. tinygrad: least_upper_dtype.
fn lub(a: DType, b: DType) DType {
    return if (rank(a) >= rank(b)) a else b;
}

/// The dtype a value gets when it has to be stored. tinygrad: strong_dtype.
fn commit(d: DType) DType {
    return switch (d) {
        .weakint => .i32,
        .weakfloat => .f32,
        else => d,
    };
}

/// Float-only ops (RECIP, EXP2, ...) need a float. tinygrad: least_upper_float.
fn leastUpperFloat(d: DType) DType {
    if (d == .weakint) return .weakfloat;
    if (d.isFloat()) return d;
    return lub(d, .f32);
}

const Op = enum {
    constant, // a literal; its value is the arg
    param, //    an input of a CALL. arg: slot and dtype. src[0]: its shape
    call, //     src[0] is the body, src[1..] are the arguments
    buffer, //   memory that outlives everything. arg: slot and dtype. src[0]: its shape
    @"extern", // memory handed in from outside, like a C pointer argument. arg as BUFFER's
    alloc, //    memory that lives inside one call, like C's `float a[10]`
    range, //    a loop counter 0, 1, ..., src[0] - 1. arg: its slot (its name)
    end, //      closes the ranges src[1..] around src[0]
    after, //    src[0], once src[1..] have happened
    stack, //    a new leading axis, made of the srcs
    index, //    pops leading axes off src[0], one per index src
    load,
    store, //    writes src[1] into src[0]
    cast,
    bitcast, //  the same 32 bits, read as another dtype: f32 <-> i32
    recip,
    add,
    mul,
    max,
    xor,
    shl,
    div, //      floor division, like Python's //
    mod, //      floor modulo, like Python's %
    cmplt,
    cmpne,
    where,
    reshape,
    expand,
    permute,
    pad,
    shrink,
    reduce, //   arg: the op (add, mul or max) and how many leading axes to pop
    stage, //    materializes src[0] over the ranges src[1..]
    sink, //     groups its srcs: the root of a graph, or of a kernel
    assert, //   tests only: src[0] must equal src[1]

    fn isAlu(op: Op) bool {
        return switch (op) {
            .cast, .bitcast, .recip, .add, .mul, .max, .xor, .shl, .div, .mod, .cmplt, .cmpne, .where => true,
            else => false,
        };
    }
    /// Memory that a program reads and writes, but doesn't make itself.
    fn isStorage(op: Op) bool {
        return op == .buffer or op == .@"extern";
    }
    fn isMovement(op: Op) bool {
        return switch (op) {
            .reshape, .expand, .permute, .pad, .shrink => true,
            else => false,
        };
    }
};

/// Where a PARAM or a buffer lives: GLOBAL memory, or the ALU, as a plain
/// value (a scalar argument). 10-411 names these in week 2; tinygrad's
/// AddrSpace also has LOCAL and REG. tinygrad's default is GLOBAL.
const AddrSpace = enum { GLOBAL, ALU };
const Param = struct { slot: u32, dtype: DType, space: AddrSpace = .GLOBAL };
const Reduce = struct { op: Op, pop: u32 };

const Arg = union(enum) {
    none,
    int: i64, //       a weakint CONST, or a RANGE's slot
    float: f64, //     a weakfloat CONST
    boolean: bool, //  a bool CONST
    dtype: DType, //   a CAST's target
    param: Param, //   PARAM, BUFFER, ALLOC
    reduce: Reduce, // REDUCE
};

const UOp = struct {
    op: Op,
    src: []const *const UOp,
    arg: Arg,
    dtype: DType,
    shape: []const usize,

    /// A CONST's value as an int (a RANGE's end, a shape argument, ...).
    fn intValue(u: *const UOp) ?i64 {
        if (u.op != .constant) return null;
        return switch (u.arg) {
            .int => |v| v,
            else => null,
        };
    }
};

const Error = error{Spec};

/// What makes two UOps "the same": op, srcs (as pointers) and arg.
const Key = struct { op: Op, src: []const *const UOp, arg: Arg };

fn argBits(a: Arg) u64 {
    return switch (a) {
        .none => 0,
        .int => |v| @bitCast(v),
        .float => |v| @bitCast(v), // by bits: -0.0 and 0.0 are different literals
        .boolean => |v| @intFromBool(v),
        .dtype => |d| @intFromEnum(d),
        .param => |p| @as(u64, p.slot) << 9 | @as(u64, @intFromEnum(p.space)) << 8 | @intFromEnum(p.dtype),
        .reduce => |r| @as(u64, r.pop) << 8 | @intFromEnum(r.op),
    };
}

const KeyContext = struct {
    pub fn hash(_: KeyContext, k: Key) u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.asBytes(&k.op));
        h.update(std.mem.sliceAsBytes(k.src));
        h.update(std.mem.asBytes(&@intFromEnum(std.meta.activeTag(k.arg))));
        h.update(std.mem.asBytes(&argBits(k.arg)));
        return h.final();
    }
    pub fn eql(_: KeyContext, a: Key, b: Key) bool {
        return a.op == b.op and std.mem.eql(*const UOp, a.src, b.src) and
            std.meta.activeTag(a.arg) == std.meta.activeTag(b.arg) and argBits(a.arg) == argBits(b.arg);
    }
};

const Graph = struct {
    alloc: std.mem.Allocator, // an arena: UOps live as long as their graph
    cache: std.HashMap(Key, *const UOp, KeyContext, 80),
    why: []const u8 = "", //    why the last UOp couldn't be made

    fn init(alloc: std.mem.Allocator) Graph {
        return .{ .alloc = alloc, .cache = .init(alloc) };
    }

    /// The one way to make a UOp: hash-consed, with dtype and shape worked out.
    fn new(g: *Graph, op: Op, src: []const *const UOp, arg: Arg) Error!*const UOp {
        if (g.cache.get(.{ .op = op, .src = src, .arg = arg })) |u| return u;
        try g.checkSrcs(op, src);
        const dtype = try dtypeOf(g, op, src, arg);
        const shape = try shapeOf(g, op, src, arg);
        const u = g.alloc.create(UOp) catch @panic("out of memory");
        u.* = .{ .op = op, .src = g.alloc.dupe(*const UOp, src) catch @panic("out of memory"), .arg = arg, .dtype = dtype, .shape = shape };
        g.cache.put(.{ .op = op, .src = u.src, .arg = arg }, u) catch @panic("out of memory");
        return u;
    }

    /// The right number of srcs, and no void where a value is needed.
    fn checkSrcs(g: *Graph, op: Op, src: []const *const UOp) Error!void {
        const ok = switch (op) {
            .constant => src.len == 0,
            .param, .buffer, .@"extern", .alloc, .range, .cast, .bitcast, .recip, .load => src.len == 1,
            .add, .mul, .max, .xor, .shl, .div, .mod, .cmplt, .cmpne, .store, .assert, .reshape, .expand, .permute => src.len == 2,
            .where, .pad, .shrink => src.len == 3,
            .index, .after, .end, .stage, .call, .reduce => src.len >= 1,
            .stack, .sink => true,
        };
        if (!ok) return g.fail("wrong number of srcs for this op");
        if (op == .range and (src[0].intValue() orelse -1) < 0) return g.fail("a RANGE's end must be an int literal");
        if (op.isAlu() or (op == .stack and src.len > 0)) {
            for (src) |s| if (s.dtype == .void) return g.fail("a void value can't be used here");
        }
    }

    fn fail(g: *Graph, why: []const u8) Error {
        g.why = why;
        return error.Spec;
    }

    fn cat(g: *Graph, a: []const usize, b: []const usize) []const usize {
        return std.mem.concat(g.alloc, usize, &.{ a, b }) catch @panic("out of memory");
    }

    // ── literals ──
    fn int(g: *Graph, v: i64) *const UOp {
        return g.new(.constant, &.{}, .{ .int = v }) catch unreachable;
    }
    fn float(g: *Graph, v: f64) *const UOp {
        return g.new(.constant, &.{}, .{ .float = v }) catch unreachable;
    }
    fn boolean(g: *Graph, v: bool) *const UOp {
        return g.new(.constant, &.{}, .{ .boolean = v }) catch unreachable;
    }
    /// A list of ints the way tinygrad writes a shape: one int is a CONST,
    /// anything else a STACK of them. (tinygrad: shape_to_shape_arg)
    fn ints(g: *Graph, vs: []const usize) *const UOp {
        if (vs.len == 1) return g.int(@intCast(vs[0]));
        const c = g.alloc.alloc(*const UOp, vs.len) catch @panic("out of memory");
        for (vs, c) |v, *u| u.* = g.int(@intCast(v));
        return g.new(.stack, c, .none) catch unreachable;
    }
    /// Read a shape argument back.
    fn asInts(g: *Graph, u: *const UOp) Error![]const usize {
        if (u.intValue()) |v| {
            const out = g.alloc.alloc(usize, 1) catch @panic("out of memory");
            out[0] = std.math.cast(usize, v) orelse return g.fail("shape arguments can't be negative");
            return out;
        }
        if (u.op != .stack) return g.fail("a shape argument must be a CONST or a STACK of CONSTs");
        const out = g.alloc.alloc(usize, u.src.len) catch @panic("out of memory");
        for (u.src, out) |s, *o| {
            const v = s.intValue() orelse return g.fail("a shape argument must be a CONST or a STACK of CONSTs");
            o.* = std.math.cast(usize, v) orelse return g.fail("shape arguments can't be negative");
        }
        return out;
    }

    // ── memory and loops ──
    fn buffer(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
        const shape: []const usize = if (size) |n| &.{n} else &.{};
        return g.new(.buffer, &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
    }
    fn externBuf(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
        const shape: []const usize = if (size) |n| &.{n} else &.{};
        return g.new(.@"extern", &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
    }
    fn param(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
        const shape: []const usize = if (size) |n| &.{n} else &.{};
        return g.new(.param, &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
    }
    fn local(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
        const shape: []const usize = if (size) |n| &.{n} else &.{};
        return g.new(.alloc, &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
    }
    fn range(g: *Graph, n: usize, slot: i64) *const UOp {
        return g.new(.range, &.{g.int(@intCast(n))}, .{ .int = slot }) catch unreachable;
    }
    fn index(g: *Graph, x: *const UOp, idx: []const *const UOp) Error!*const UOp {
        return g.new(.index, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, idx }) catch @panic("out of memory"), .none);
    }
    fn load(g: *Graph, x: *const UOp) Error!*const UOp {
        return g.new(.load, &.{x}, .none);
    }
    fn store(g: *Graph, target: *const UOp, value: *const UOp) Error!*const UOp {
        return g.new(.store, &.{ target, value }, .none);
    }
    fn after(g: *Graph, x: *const UOp, deps: []const *const UOp) Error!*const UOp {
        return g.new(.after, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, deps }) catch @panic("out of memory"), .none);
    }
    fn end(g: *Graph, x: *const UOp, ranges: []const *const UOp) Error!*const UOp {
        return g.new(.end, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, ranges }) catch @panic("out of memory"), .none);
    }
    fn stage(g: *Graph, x: *const UOp, ranges: []const *const UOp) Error!*const UOp {
        return g.new(.stage, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, ranges }) catch @panic("out of memory"), .none);
    }
    fn call(g: *Graph, body: *const UOp, args: []const *const UOp) Error!*const UOp {
        return g.new(.call, std.mem.concat(g.alloc, *const UOp, &.{ &.{body}, args }) catch @panic("out of memory"), .none);
    }
    fn sink(g: *Graph, srcs: []const *const UOp) Error!*const UOp {
        return g.new(.sink, srcs, .none);
    }
    fn assertEq(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
        return g.new(.assert, &.{ a, b }, .none);
    }

    // ── ALU ──
    fn stack(g: *Graph, srcs: []const *const UOp) Error!*const UOp {
        return g.new(.stack, srcs, .none);
    }
    fn alu(g: *Graph, op: Op, srcs: []const *const UOp) Error!*const UOp {
        return g.new(op, srcs, .none);
    }
    fn add(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
        return g.new(.add, &.{ a, b }, .none);
    }
    fn mul(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
        return g.new(.mul, &.{ a, b }, .none);
    }
    fn cmplt(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
        return g.new(.cmplt, &.{ a, b }, .none);
    }
    fn where(g: *Graph, c: *const UOp, a: *const UOp, b: *const UOp) Error!*const UOp {
        return g.new(.where, &.{ c, a, b }, .none);
    }
    fn cast(g: *Graph, x: *const UOp, dtype: DType) Error!*const UOp {
        return g.new(.cast, &.{x}, .{ .dtype = dtype });
    }
    fn bitcast(g: *Graph, x: *const UOp, dtype: DType) Error!*const UOp {
        return g.new(.bitcast, &.{x}, .{ .dtype = dtype });
    }

    // ── movement and reduce ──
    fn reshape(g: *Graph, x: *const UOp, shape: []const usize) Error!*const UOp {
        return g.new(.reshape, &.{ x, g.ints(shape) }, .none);
    }
    fn expand(g: *Graph, x: *const UOp, front: []const usize) Error!*const UOp {
        return g.new(.expand, &.{ x, g.ints(front) }, .none);
    }
    fn permute(g: *Graph, x: *const UOp, perm: []const usize) Error!*const UOp {
        return g.new(.permute, &.{ x, g.ints(perm) }, .none);
    }
    fn pad(g: *Graph, x: *const UOp, offsets: []const usize, sizes: []const usize) Error!*const UOp {
        return g.new(.pad, &.{ x, g.ints(offsets), g.ints(sizes) }, .none);
    }
    fn shrink(g: *Graph, x: *const UOp, offsets: []const usize, sizes: []const usize) Error!*const UOp {
        return g.new(.shrink, &.{ x, g.ints(offsets), g.ints(sizes) }, .none);
    }
    fn reduce(g: *Graph, x: *const UOp, op: Op, pop: u32) Error!*const UOp {
        return g.new(.reduce, &.{x}, .{ .reduce = .{ .op = op, .pop = pop } });
    }
};

fn prod(s: []const usize) usize {
    var p: usize = 1;
    for (s) |v| p *= v;
    return p;
}

fn sameShape(a: []const usize, b: []const usize) bool {
    return std.mem.eql(usize, a, b);
}

/// Every UOp that root depends on, and root, with srcs before their users
/// (023). Unless enter_calls, a CALL's body (its src[0]) isn't walked into:
/// the PARAMs in there belong to that call, not to us. (tinygrad: toposort)
fn toposort(g: *Graph, root: *const UOp, enter_calls: bool) []const *const UOp {
    var seen = std.AutoHashMap(*const UOp, void).init(g.alloc);
    var out: std.ArrayList(*const UOp) = .empty;
    visit(g, root, enter_calls, &seen, &out);
    return out.items;
}

fn visit(g: *Graph, u: *const UOp, enter_calls: bool, seen: *std.AutoHashMap(*const UOp, void), out: *std.ArrayList(*const UOp)) void {
    if (seen.contains(u)) return;
    seen.put(u, {}) catch @panic("out of memory");
    for (u.src, 0..) |s, i| {
        if (u.op == .call and i == 0 and !enter_calls) continue;
        visit(g, s, enter_calls, seen, out);
    }
    out.append(g.alloc, u) catch @panic("out of memory");
}

fn shapeOf(g: *Graph, op: Op, src: []const *const UOp, arg: Arg) Error![]const usize {
    switch (op) {
        .constant, .range, .sink, .assert => return &.{},
        .param, .buffer, .@"extern", .alloc => {
            const s = try g.asInts(src[0]);
            if (s.len > 1) return g.fail("buffers are flat: their shape is () or (n,)");
            return s;
        },
        .stack => {
            if (src.len == 0) return &.{};
            for (src[1..]) |s| {
                if (!sameShape(s.shape, src[0].shape)) return g.fail("a STACK's srcs must have the same shape");
            }
            return g.cat(&.{src.len}, src[0].shape);
        },
        .index => {
            const idx = src[1..];
            if (idx.len > src[0].shape.len) return g.fail("INDEX pops more axes than there are");
            var front: []const usize = &.{};
            for (idx) |i| {
                if (!i.dtype.isInt()) return g.fail("indexes must be ints");
                front = g.cat(front, i.shape);
            }
            return g.cat(front, src[0].shape[idx.len..]);
        },
        .add, .mul, .max, .xor, .shl, .div, .mod, .cmplt, .cmpne, .where => {
            for (src[1..]) |s| {
                if (!sameShape(s.shape, src[0].shape)) return g.fail("ALU srcs must have the same shape (EXPAND first)");
            }
            return src[0].shape;
        },
        .cast, .bitcast, .recip, .load, .store, .after, .end, .call => return src[0].shape,
        .reshape => {
            const s = try g.asInts(src[1]);
            if (prod(s) != prod(src[0].shape)) return g.fail("RESHAPE can't change the number of elements");
            return s;
        },
        .expand => return g.cat(try g.asInts(src[1]), src[0].shape),
        .permute => {
            const p = try g.asInts(src[1]);
            const old = src[0].shape;
            if (p.len != old.len) return g.fail("PERMUTE needs one entry per axis");
            const out = g.alloc.alloc(usize, p.len) catch @panic("out of memory");
            for (p, out, 0..) |axis, *o, i| {
                if (axis >= old.len or std.mem.indexOfScalar(usize, p[0..i], axis) != null)
                    return g.fail("PERMUTE needs each axis exactly once");
                o.* = old[axis];
            }
            return out;
        },
        .pad, .shrink => {
            const offsets = try g.asInts(src[1]);
            const sizes = try g.asInts(src[2]);
            const old = src[0].shape;
            if (offsets.len != old.len or sizes.len != old.len) return g.fail("PAD and SHRINK need one offset and size per axis");
            for (old, offsets, sizes) |s, off, size| {
                // PAD puts s elements at off inside size; SHRINK takes size elements from off out of s
                const ok = if (op == .pad) off + s <= size else off + size <= s;
                if (!ok) return g.fail("PAD or SHRINK out of range");
            }
            return sizes;
        },
        .reduce => {
            if (arg.reduce.op != .add and arg.reduce.op != .mul and arg.reduce.op != .max) return g.fail("REDUCE's op must be add, mul or max");
            const pop = arg.reduce.pop;
            if (pop > src[0].shape.len) return g.fail("REDUCE pops more axes than there are");
            return src[0].shape[pop..];
        },
        .stage => {
            for (src[1..]) |r| if (r.op != .range) return g.fail("STAGE's axes are RANGEs");
            var front: []const usize = &.{};
            for (src[1..]) |r| front = g.cat(front, &.{@intCast(r.src[0].intValue().?)});
            return g.cat(front, src[0].shape);
        },
    }
}

fn dtypeOf(g: *Graph, op: Op, src: []const *const UOp, arg: Arg) Error!DType {
    switch (op) {
        .constant => return switch (arg) {
            .int => .weakint,
            .float => .weakfloat,
            .boolean => .bool,
            else => unreachable,
        },
        .param, .buffer, .@"extern", .alloc => return arg.param.dtype,
        .range => return .weakint,
        .cast => return arg.dtype,
        .bitcast => {
            // 32 bits in, 32 bits out. A weak literal is committed first (181),
            // so bitcast 1.0 dtype=i32 reads the bits of the f32 1.0.
            const from = commit(src[0].dtype);
            if ((from != .i32 and from != .f32) or (arg.dtype != .i32 and arg.dtype != .f32))
                return g.fail("BITCAST is between f32 and i32");
            return arg.dtype;
        },
        .cmplt, .cmpne => return .bool,
        .where => {
            if (src[0].dtype != .bool) return g.fail("WHERE's condition must be a bool");
            return lub(src[1].dtype, src[2].dtype);
        },
        .shl, .div, .mod => {
            if (!src[0].dtype.isInt() or !src[1].dtype.isInt()) return g.fail("SHL, DIV and MOD are for ints");
            return lub(src[0].dtype, src[1].dtype);
        },
        .xor => {
            if (src[0].dtype.isFloat() or src[1].dtype.isFloat()) return g.fail("XOR is for ints and bools");
            return lub(src[0].dtype, src[1].dtype);
        },
        .add, .mul, .max => return lub(src[0].dtype, src[1].dtype),
        .recip => return leastUpperFloat(src[0].dtype),
        .stack => {
            if (src.len == 0) return .void;
            var d = src[0].dtype;
            for (src[1..]) |x| d = lub(d, x.dtype);
            return d;
        },
        .store, .sink, .assert => return .void,
        .index, .load, .after, .end, .call, .reshape, .expand, .permute, .pad, .shrink, .reduce, .stage => return src[0].dtype,
    }
}

/// Python's //, and -1 for a zero divisor, as 10-411 specifies it.
/// (tinygrad.helpers.floordiv says 0.)
fn floorDiv(x: i64, y: i64) i64 {
    if (y == 0) return -1;
    return @divFloor(x, y);
}

/// Python's %, defined from floorDiv. (tinygrad.helpers.floormod)
fn floorMod(x: i64, y: i64) i64 {
    return x - floorDiv(x, y) * y;
}

/// Keep the low 32 bits, read as a signed number, like ctypes.c_int32.
fn wrapI32(x: i64) i64 {
    return @as(i32, @truncate(x));
}

/// Towards zero, like C. Where C gives up (NaN, or a number too big for
/// any int: undefined behaviour), we pick an answer instead of
/// crashing: NaN is 0, and the rest stop at the largest i64.
fn toInt(x: f64) i64 {
    if (std.math.isNan(x)) return 0;
    const limit: f64 = @floatFromInt(std.math.maxInt(i64));
    if (x >= limit) return std.math.maxInt(i64);
    if (x <= -limit) return std.math.minInt(i64);
    return @intFromFloat(@trunc(x));
}

fn fromInt(x: i64) f64 {
    return @floatFromInt(x);
}

fn fromBool(b: bool) f64 {
    return if (b) 1 else 0;
}

/// Make a freshly computed value fit its dtype.
fn fit(dtype: DType, x: f64) f64 {
    return switch (dtype) {
        .i32 => fromInt(wrapI32(toInt(x))),
        .f32 => @as(f32, @floatCast(x)),
        .bool => fromBool(x != 0),
        else => x, // weak types and void: as is
    };
}

/// An exact integer result as an f64. An i32 keeps its low 32 bits first:
/// an f64 holds every integer only up to 2^53, and the product of two
/// big i32s is up to 2^62, so converting first would lose the low bits
/// that wrapping keeps. (267's bit-blasted multiplier caught this.)
fn intResult(dtype: DType, v: i64) f64 {
    return fromInt(if (dtype == .i32) wrapI32(v) else v);
}

/// One ALU op on scalars. `dtype` is the dtype of the result (182).
fn execAlu(op: Op, dtype: DType, s: []const f64) f64 {
    // ints (and bools) are computed exactly in i64, floats in f64
    const int_math = dtype.isInt() or dtype == .bool;
    const r: f64 = switch (op) {
        .add => if (int_math) intResult(dtype, toInt(s[0]) +% toInt(s[1])) else s[0] + s[1],
        .mul => if (int_math) intResult(dtype, toInt(s[0]) *% toInt(s[1])) else s[0] * s[1],
        .max => @max(s[0], s[1]),
        .xor => fromInt(toInt(s[0]) ^ toInt(s[1])),
        .shl => fromInt(std.math.shl(i64, toInt(s[0]), if (dtype == .i32) floorMod(toInt(s[1]), 32) else toInt(s[1]))),
        .div => fromInt(floorDiv(toInt(s[0]), toInt(s[1]))),
        .mod => fromInt(floorMod(toInt(s[0]), toInt(s[1]))),
        .cmplt => fromBool(s[0] < s[1]),
        .cmpne => fromBool(s[0] != s[1]),
        .where => if (s[0] != 0) s[1] else s[2],
        .recip => 1 / s[0], // IEEE: 1/0 is inf, 1/-0.0 is -inf
        else => unreachable,
    };
    return fit(dtype, r);
}

/// CAST x (of any dtype) to `to`.
fn castValue(x: f64, to: DType) f64 {
    return switch (to) {
        .i32, .weakint => fit(to, @trunc(x)),
        else => fit(to, x),
    };
}

/// BITCAST x, an f32 or an i32 (a weak one is committed first, 181), to
/// `to`: the same 32 bits, read as the other type. (182 has checked the
/// dtypes.)
fn bitcastValue(x: f64, from: DType, to: DType) f64 {
    const bits: u32 = if (commit(from) == .f32)
        @bitCast(@as(f32, @floatCast(x)))
    else
        @bitCast(@as(i32, @intCast(wrapI32(toInt(x)))));
    return if (to == .f32) @as(f32, @bitCast(bits)) else fromInt(@as(i32, @bitCast(bits)));
}

const Subst = std.AutoHashMap(*const UOp, *const UOp);

/// `root`, with every key of `map` replaced by its value. `map` also
/// remembers every node done so far, so shared nodes are rebuilt once.
fn substitute(g: *Graph, root: *const UOp, map: *Subst) Error!*const UOp {
    if (map.get(root)) |done| return done;
    const src = g.alloc.alloc(*const UOp, root.src.len) catch @panic("out of memory");
    var changed = false;
    for (root.src, src, 0..) |s, *n, i| {
        if (root.op == .call and i == 0) {
            n.* = s; // a CALL's body has its own PARAMs: leave it alone
            continue;
        }
        n.* = try substitute(g, s, map);
        if (n.* != s) changed = true;
    }
    const out = if (changed) try g.new(root.op, src, root.arg) else root;
    map.put(root, out) catch @panic("out of memory");
    return out;
}

/// Beta reduction: the CALL's body with each PARAM replaced by its argument.
fn inlineCall(g: *Graph, c: *const UOp) Error!*const UOp {
    std.debug.assert(c.op == .call);
    const body = c.src[0];
    const args = c.src[1..];
    var map = Subst.init(g.alloc);
    for (toposort(g, body, false)) |u| {
        if (u.op != .param) continue;
        const slot = u.arg.param.slot;
        if (slot >= args.len) return g.fail("a PARAM's slot has no argument");
        map.put(u, args[slot]) catch @panic("out of memory");
    }
    return substitute(g, body, &map);
}

fn constValue(u: *const UOp) f64 {
    return switch (u.arg) {
        .int => |v| @floatFromInt(v),
        .float => |v| v,
        .boolean => |v| if (v) 1 else 0,
        else => unreachable,
    };
}

/// The smallest and largest value u can ever have. (tinygrad: vmin, vmax)
fn bounds(u: *const UOp) [2]f64 {
    const anything = [2]f64{ -std.math.inf(f64), std.math.inf(f64) };
    switch (u.op) {
        .constant => {
            const v = constValue(u);
            return .{ v, v };
        },
        .range => return .{ 0, @floatFromInt(u.src[0].intValue().? - 1) },
        .add => {
            const a = bounds(u.src[0]);
            const b = bounds(u.src[1]);
            return .{ a[0] + b[0], a[1] + b[1] };
        },
        .mul => {
            const a = bounds(u.src[0]);
            const b = bounds(u.src[1]);
            const p = [_]f64{ times(a[0], b[0]), times(a[0], b[1]), times(a[1], b[0]), times(a[1], b[1]) };
            return .{ @min(@min(p[0], p[1]), @min(p[2], p[3])), @max(@max(p[0], p[1]), @max(p[2], p[3])) };
        },
        .div, .mod => {
            const a = bounds(u.src[0]);
            const c = u.src[1].intValue() orelse return anything;
            if (c <= 0) return anything;
            const cf: f64 = @floatFromInt(c);
            if (u.op == .div) return .{ @floor(a[0] / cf), @floor(a[1] / cf) };
            if (a[0] >= 0 and a[1] < cf) return a;
            return .{ 0, cf - 1 };
        },
        .max => {
            const a = bounds(u.src[0]);
            const b = bounds(u.src[1]);
            return .{ @max(a[0], b[0]), @max(a[1], b[1]) };
        },
        .where => {
            const a = bounds(u.src[1]);
            const b = bounds(u.src[2]);
            return .{ @min(a[0], b[0]), @max(a[1], b[1]) };
        },
        .cmplt => {
            const a = bounds(u.src[0]);
            const b = bounds(u.src[1]);
            if (a[1] < b[0]) return .{ 1, 1 }; // always true
            if (a[0] >= b[1]) return .{ 0, 0 }; // never true
            return .{ 0, 1 };
        },
        .cast => {
            if (u.dtype == .bool) return .{ 0, 1 };
            const b = bounds(u.src[0]);
            if (!u.dtype.isInt()) return b;
            // to an int: toward zero (183), and an i32 that could wrap can be anything
            const lo = @trunc(b[0]);
            const hi = @trunc(b[1]);
            if (u.dtype == .i32 and (lo < -2147483648 or hi > 2147483647)) return .{ -2147483648, 2147483647 };
            return .{ lo, hi };
        },
        else => return if (u.dtype == .bool) .{ 0, 1 } else anything,
    }
}

/// The buffer an INDEX reads or writes, if it's one: BUFFER, EXTERN,
/// PARAM or ALLOC, possibly behind AFTERs.
fn memoryOf(u: *const UOp) ?*const UOp {
    var m = u;
    while (m.op == .after) m = m.src[0];
    return switch (m.op) {
        .buffer, .@"extern", .param, .alloc => m,
        else => null,
    };
}

/// 10-411's week 2 rule, checked at compile time: every INDEX into a
/// buffer stays inside it, for every value its RANGEs can take.
/// x * y for the corners of a range. 0 times anything is 0, even times
/// an unknown (infinite) bound: IEEE says 0 * inf is NaN, and a NaN
/// bound would make every comparison with it false, so an index known
/// to be out of bounds would pass the check below.
fn times(x: f64, y: f64) f64 {
    if (x == 0 or y == 0) return 0;
    return x * y;
}

fn checkIndexes(g: *Graph, root: *const UOp) Error!void {
    for (toposort(g, root, true)) |u| {
        if (u.op != .index) continue;
        const mem = memoryOf(u.src[0]) orelse continue;
        if (mem.shape.len != 1 or u.src.len != 2) return g.fail("a buffer is flat: index it with one int");
        const b = bounds(u.src[1]);
        const n: f64 = @floatFromInt(mem.shape[0]);
        if (b[0] < 0 or b[1] > n - 1) return g.fail("an INDEX can go out of bounds");
    }
}

/// Fold what bounds() can prove: a CMPLT that's always true or always
/// false becomes a CONST, and a WHERE on a CONST picks its side.
fn foldKnown(g: *Graph, root: *const UOp) Error!*const UOp {
    var done = Subst.init(g.alloc);
    for (toposort(g, root, false)) |u| {
        const src = g.alloc.alloc(*const UOp, u.src.len) catch @panic("out of memory");
        for (u.src, src) |s, *n| n.* = done.get(s) orelse s;
        var out = try g.new(u.op, src, u.arg);
        if (out.op == .cmplt) {
            const b = bounds(out);
            if (b[0] == b[1]) out = g.boolean(b[0] == 1);
        }
        if (out.op == .where and out.src[0].op == .constant) out = if (constValue(out.src[0]) == 1) out.src[1] else out.src[2];
        done.put(u, out) catch @panic("out of memory");
    }
    return done.get(root).?;
}

const TokenKind = enum { assign, key, ref, lparen, rparen, lbracket, rbracket, lbrace, rbrace, word };
const Token = struct { kind: TokenKind, text: []const u8 };

fn isWordChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

/// Split UIR text into tokens. Comments are dropped.
fn tokenize(alloc: std.mem.Allocator, text: []const u8) []const Token {
    var out: std.ArrayList(Token) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const c = text[i];
        if (std.ascii.isWhitespace(c)) {
            i += 1;
            continue;
        }
        if (c == '#') {
            while (i < text.len and text[i] != '\n') i += 1;
            continue;
        }
        if (std.mem.indexOfScalar(u8, "()[]{}", c)) |k| {
            const kinds = [_]TokenKind{ .lparen, .rparen, .lbracket, .rbracket, .lbrace, .rbrace };
            out.append(alloc, .{ .kind = kinds[k], .text = text[i .. i + 1] }) catch @panic("out of memory");
            i += 1;
            continue;
        }
        var j = i + 1;
        if (c == '%') {
            while (j < text.len and isWordChar(text[j])) j += 1;
            // "%x =" defines x (spaces before the = are fine); "%x" uses it
            var k = j;
            while (k < text.len and (text[k] == ' ' or text[k] == '\t')) k += 1;
            if (k < text.len and text[k] == '=') {
                out.append(alloc, .{ .kind = .assign, .text = text[i..j] }) catch @panic("out of memory");
                i = k + 1;
            } else {
                out.append(alloc, .{ .kind = .ref, .text = text[i..j] }) catch @panic("out of memory");
                i = j;
            }
            continue;
        }
        if (isWordChar(c)) {
            while (j < text.len and isWordChar(text[j])) j += 1;
            // "slot=0" is the key "slot", then the word "0"
            if (j < text.len and text[j] == '=') {
                out.append(alloc, .{ .kind = .key, .text = text[i..j] }) catch @panic("out of memory");
                i = j + 1;
                continue;
            }
        }
        // any other word: up to a space, a bracket or a comment (-inf, 1.5e+3, ...)
        while (j < text.len and !std.ascii.isWhitespace(text[j]) and std.mem.indexOfScalar(u8, "()[]{}#", text[j]) == null) j += 1;
        out.append(alloc, .{ .kind = .word, .text = text[i..j] }) catch @panic("out of memory");
        i = j;
    }
    return out.items;
}

/// A literal, or null if `text` isn't one. (tinygrad: _lit)
fn literal(g: *Graph, text: []const u8) ?*const UOp {
    if (std.mem.eql(u8, text, "true")) return g.boolean(true);
    if (std.mem.eql(u8, text, "false")) return g.boolean(false);
    if (std.mem.eql(u8, text, "inf")) return g.float(std.math.inf(f64));
    if (std.mem.eql(u8, text, "-inf")) return g.float(-std.math.inf(f64));
    if (std.mem.eql(u8, text, "nan")) return g.float(std.math.nan(f64));
    if (std.mem.startsWith(u8, text, "0x")) {
        return g.int(std.fmt.parseInt(i64, text[2..], 16) catch return null);
    }
    if (std.fmt.parseInt(i64, text, 10)) |v| return g.int(v) else |_| {}
    const digits_first = text.len > 0 and (std.ascii.isDigit(text[0]) or (text[0] == '-' and text.len > 1 and std.ascii.isDigit(text[1])));
    if (!digits_first) return null;
    return g.float(std.fmt.parseFloat(f64, text) catch return null);
}

/// key=value args. tinygrad has more (name, device, axis, ...).
const Args = struct { slot: ?i64 = null, dtype: ?DType = null, op: ?Op = null, pop: ?i64 = null, space: ?AddrSpace = null };

const Names = std.StringHashMap(?*const UOp);

const Parser = struct {
    g: *Graph,
    toks: []const Token,
    pos: usize = 0,
    lines: std.ArrayList(*const UOp) = .empty, // the top-level values, in order

    fn peek(p: *Parser) ?Token {
        return if (p.pos < p.toks.len) p.toks[p.pos] else null;
    }
    fn next(p: *Parser, what: []const u8) Error!Token {
        const tok = p.peek() orelse return p.g.fail(what);
        p.pos += 1;
        return tok;
    }
    /// The end of one value's srcs and args.
    fn atEnd(p: *Parser) bool {
        const tok = p.peek() orelse return true;
        return switch (tok.kind) {
            .rparen, .rbracket, .rbrace, .assign => true,
            else => false,
        };
    }

    /// `%name = value` lines, up to `close` or the end of the input. Its
    /// value is the last line's.
    fn scope(p: *Parser, names: *Names, close: ?TokenKind) Error!*const UOp {
        var last: ?*const UOp = null;
        while (p.peek()) |tok| {
            if (close != null and tok.kind == close.?) break;
            if (tok.kind != .assign) return p.g.fail("expected '%name ='");
            p.pos += 1;
            if (names.contains(tok.text)) return p.g.fail("a name can only be defined once");
            names.put(tok.text, null) catch @panic("out of memory"); // can't be used in its own value
            const v = try p.value(names, true);
            names.put(tok.text, v) catch @panic("out of memory");
            last = v;
            if (close == null) p.lines.append(p.g.alloc, v) catch @panic("out of memory");
        }
        if (close) |c| {
            const tok = try p.next("expected '}'");
            if (tok.kind != c) return p.g.fail("expected '}'");
        } else if (p.peek() != null) return p.g.fail("unexpected closing bracket");
        return last orelse p.g.fail("expected an assignment");
    }

    /// One value. Right after a `=` (bare), it can be an op without parentheses.
    fn value(p: *Parser, names: *Names, bare: bool) Error!*const UOp {
        const tok = try p.next("expected a value");
        switch (tok.kind) {
            .lbrace => {
                var inner = names.clone() catch @panic("out of memory");
                return p.scope(&inner, .rbrace);
            },
            .lparen => {
                const op = try p.next("expected an op");
                if (op.kind != .word) return p.g.fail("expected an op");
                return p.expr(names, op.text, .rparen);
            },
            .lbracket => {
                var srcs: std.ArrayList(*const UOp) = .empty;
                while (p.peek()) |next_tok| {
                    if (next_tok.kind == .rbracket) break;
                    srcs.append(p.g.alloc, try p.value(names, false)) catch @panic("out of memory");
                }
                const close = try p.next("expected ']'");
                if (close.kind != .rbracket) return p.g.fail("expected ']'");
                return p.g.stack(srcs.items);
            },
            .ref => {
                const v = names.get(tok.text) orelse return p.g.fail("that %name is not defined");
                return v orelse p.g.fail("that %name is not defined yet");
            },
            .word => {
                if (literal(p.g, tok.text)) |lit| return lit;
                if (bare) return p.expr(names, tok.text, null);
                if (std.meta.stringToEnum(Op, tok.text) != null) return p.g.fail("an op inside a line needs parentheses: (op ...)");
                return p.g.fail("not a %name or a literal");
            },
            else => return p.g.fail("expected a value"),
        }
    }

    /// `op srcs key=value`, ended by `close` (or by the end of the line).
    fn expr(p: *Parser, names: *Names, name: []const u8, close: ?TokenKind) Error!*const UOp {
        const op = std.meta.stringToEnum(Op, name) orelse return p.g.fail("unknown op");
        if (op == .constant) return p.g.fail("write a literal instead");
        var srcs: std.ArrayList(*const UOp) = .empty;
        while (!p.atEnd() and p.peek().?.kind != .key) {
            srcs.append(p.g.alloc, try p.value(names, false)) catch @panic("out of memory");
        }
        var args: Args = .{};
        while (!p.atEnd()) {
            const key = try p.next("expected key=");
            if (key.kind != .key) return p.g.fail("srcs must come before key=value args");
            const v = try p.next("expected a value after key=");
            try p.setArg(&args, key.text, v.text);
        }
        if (close) |c| {
            const tok = try p.next("expected ')'");
            if (tok.kind != c) return p.g.fail("expected ')'");
        }
        return p.build(op, srcs.items, args);
    }

    fn setArg(p: *Parser, args: *Args, key: []const u8, v: []const u8) Error!void {
        if (std.mem.eql(u8, key, "slot") or std.mem.eql(u8, key, "pop")) {
            const n = std.fmt.parseInt(i64, v, 10) catch return p.g.fail("expected an int");
            const field = if (key[0] == 's') &args.slot else &args.pop;
            if (field.* != null) return p.g.fail("an arg was given twice");
            field.* = n;
        } else if (std.mem.eql(u8, key, "dtype")) {
            if (args.dtype != null) return p.g.fail("an arg was given twice");
            args.dtype = std.meta.stringToEnum(DType, v) orelse return p.g.fail("unknown dtype");
        } else if (std.mem.eql(u8, key, "addrspace")) {
            if (args.space != null) return p.g.fail("an arg was given twice");
            args.space = std.meta.stringToEnum(AddrSpace, v) orelse return p.g.fail("unknown addrspace");
        } else if (std.mem.eql(u8, key, "op")) {
            if (args.op != null) return p.g.fail("an arg was given twice");
            args.op = std.meta.stringToEnum(Op, v) orelse return p.g.fail("unknown op");
        } else return p.g.fail("unknown arg");
    }

    fn build(p: *Parser, op: Op, srcs: []const *const UOp, args: Args) Error!*const UOp {
        const g = p.g;
        const arg: Arg = switch (op) {
            .buffer, .@"extern", .param, .alloc => blk: {
                if (srcs.len != 1) return g.fail("a buffer has one src: its shape");
                const slot = args.slot orelse return g.fail("a buffer needs slot=");
                const dtype = args.dtype orelse return g.fail("a buffer needs dtype=");
                if (args.op != null or args.pop != null) return g.fail("unknown arg");
                break :blk .{ .param = .{
                    .slot = std.math.cast(u32, slot) orelse return g.fail("slot= out of range"),
                    .dtype = dtype,
                    .space = args.space orelse .GLOBAL,
                } };
            },
            .range => blk: {
                const slot = args.slot orelse return g.fail("a range needs slot=");
                if (args.dtype != null or args.op != null or args.pop != null or args.space != null) return g.fail("unknown arg");
                break :blk .{ .int = slot };
            },
            .reduce => blk: {
                const rop = args.op orelse return g.fail("a reduce needs op=");
                if (args.slot != null or args.dtype != null or args.space != null) return g.fail("unknown arg");
                break :blk .{ .reduce = .{ .op = rop, .pop = std.math.cast(u32, args.pop orelse 0) orelse return g.fail("pop= out of range") } };
            },
            .cast, .bitcast => blk: {
                const dtype = args.dtype orelse return g.fail("a cast needs dtype=");
                if (args.slot != null or args.op != null or args.pop != null or args.space != null) return g.fail("unknown arg");
                break :blk .{ .dtype = dtype };
            },
            else => blk: {
                if (args.slot != null or args.dtype != null or args.op != null or args.pop != null or args.space != null) return g.fail("unknown arg");
                break :blk .none;
            },
        };
        return g.new(op, srcs, arg);
    }
};

/// A whole program: its value is the last line's.
fn parseUir(g: *Graph, text: []const u8) Error!*const UOp {
    var p: Parser = .{ .g = g, .toks = tokenize(g.alloc, text) };
    var names = Names.init(g.alloc);
    return p.scope(&names, null);
}

/// Every top-level line's value, in order (to run all of a file's asserts).
fn parseLines(g: *Graph, text: []const u8) Error![]const *const UOp {
    var p: Parser = .{ .g = g, .toks = tokenize(g.alloc, text) };
    var names = Names.init(g.alloc);
    _ = try p.scope(&names, null);
    return p.lines.items;
}

/// Literals are written in place: a CONST, or a STACK of CONSTs.
fn isInline(u: *const UOp) bool {
    if (u.op == .constant) return true;
    if (u.op != .stack) return false;
    for (u.src) |s| {
        if (s.op != .constant) return false;
    }
    return true;
}

fn writeLiteral(u: *const UOp, w: *std.Io.Writer) std.Io.Writer.Error!void {
    switch (u.arg) {
        .int => |v| try w.print("{d}", .{v}),
        .boolean => |v| try w.writeAll(if (v) "true" else "false"),
        .float => |v| {
            if (std.math.isNan(v)) return w.writeAll("nan");
            if (std.math.isInf(v)) return w.writeAll(if (v > 0) "inf" else "-inf");
            // every f64 written out in full fits in 512 characters (1e308
            // has 309 digits; the smallest ones about 330)
            var buf: [512]u8 = undefined;
            const digits = std.fmt.bufPrint(&buf, "{d}", .{v}) catch unreachable;
            try w.writeAll(digits);
            // 100.0 must not come back as the int 100
            if (std.mem.indexOfAny(u8, digits, ".e") == null) try w.writeAll(".0");
        },
        else => unreachable,
    }
}

const Ids = std.AutoHashMap(*const UOp, usize);

fn writeSrc(u: *const UOp, ids: *const Ids, w: *std.Io.Writer) std.Io.Writer.Error!void {
    if (ids.get(u)) |id| return w.print("%{d}", .{id});
    if (u.op == .constant) return writeLiteral(u, w);
    // an inline STACK: [a b c]
    try w.writeAll("[");
    for (u.src, 0..) |s, i| {
        if (i > 0) try w.writeAll(" ");
        try writeSrc(s, ids, w);
    }
    try w.writeAll("]");
}

fn writeArgs(u: *const UOp, w: *std.Io.Writer) std.Io.Writer.Error!void {
    switch (u.op) {
        .buffer, .@"extern", .param, .alloc => {
            try w.print(" slot={d} dtype={s}", .{ u.arg.param.slot, @tagName(u.arg.param.dtype) });
            // GLOBAL is the default, so only ALU is written
            if (u.arg.param.space != .GLOBAL) try w.print(" addrspace={s}", .{@tagName(u.arg.param.space)});
        },
        .range => try w.print(" slot={d}", .{u.arg.int}),
        .cast, .bitcast => try w.print(" dtype={s}", .{@tagName(u.arg.dtype)}),
        .reduce => {
            try w.print(" op={s}", .{@tagName(u.arg.reduce.op)});
            if (u.arg.reduce.pop != 0) try w.print(" pop={d}", .{u.arg.reduce.pop});
        },
        else => {},
    }
}

/// One line per UOp: %id = op srcs key=value. (tinygrad: render_uir)
fn printUir(g: *Graph, root: *const UOp, w: *std.Io.Writer) std.Io.Writer.Error!void {
    var ids = Ids.init(g.alloc);
    for (toposort(g, root, true)) |u| {
        if (isInline(u)) continue;
        const id = ids.count();
        try w.print("%{d} = {s}", .{ id, @tagName(u.op) });
        for (u.src) |s| {
            try w.writeAll(" ");
            try writeSrc(s, &ids, w);
        }
        try writeArgs(u, w);
        try w.writeAll("\n");
        ids.put(u, id) catch @panic("out of memory");
    }
    // a root that is a literal has no line of its own: give it one
    if (isInline(root)) {
        try w.print("%{d} = ", .{ids.count()});
        try writeSrc(root, &ids, w);
        try w.writeAll("\n");
    }
}

const Value = struct {
    dtype: DType,
    shape: []const usize,
    data: []f64,

    fn scalar(v: Value) f64 {
        std.debug.assert(v.data.len == 1);
        return v.data[0];
    }
};

const RunError = Error || error{ AssertFailed, OutOfBounds, Unbound };

/// Where a read or a write goes: a whole buffer, or one element of it.
const Place = struct { buf: *const UOp, mem: []f64, offset: usize, whole: bool };

const Interp = struct {
    g: *Graph,
    memory: std.AutoHashMap(*const UOp, []f64), //   each BUFFER's and ALLOC's numbers
    loops: std.AutoHashMap(*const UOp, i64), //      the current value of each running RANGE
    fixed: std.AutoHashMap(*const UOp, Value), //    values no running RANGE can change
    varying: std.AutoHashMap(*const UOp, Value), //  values in the current loop step
    open: std.AutoHashMap(*const UOp, []const *const UOp),
    why: []const u8 = "",

    fn init(g: *Graph) Interp {
        return .{
            .g = g,
            .memory = .init(g.alloc),
            .loops = .init(g.alloc),
            .fixed = .init(g.alloc),
            .varying = .init(g.alloc),
            .open = .init(g.alloc),
        };
    }

    fn fail(it: *Interp, err: RunError, why: []const u8) RunError {
        it.why = why;
        return err;
    }

    /// The numbers of a BUFFER, EXTERN or ALLOC: zeros, the first time.
    fn storage(it: *Interp, buf: *const UOp) []f64 {
        const gop = it.memory.getOrPut(buf) catch @panic("out of memory");
        if (!gop.found_existing) {
            gop.value_ptr.* = it.g.alloc.alloc(f64, prod(buf.shape)) catch @panic("out of memory");
            @memset(gop.value_ptr.*, 0);
        }
        return gop.value_ptr.*;
    }

    /// The RANGEs u depends on that nothing has closed. (tinygrad: UOp.ranges)
    fn openRanges(it: *Interp, u: *const UOp) []const *const UOp {
        if (it.open.get(u)) |r| return r;
        var out: std.ArrayList(*const UOp) = .empty;
        if (u.op == .range) out.append(it.g.alloc, u) catch @panic("out of memory");
        for (u.src, 0..) |s, i| {
            if (u.op == .call and i == 0) continue; // a CALL's body is its own world
            for (it.openRanges(s)) |r| {
                if (std.mem.indexOfScalar(*const UOp, out.items, r) == null) out.append(it.g.alloc, r) catch @panic("out of memory");
            }
        }
        // END, STAGE and a REDUCE over ranges close the ranges in src[1..]
        const closes = u.op == .end or u.op == .stage or (u.op == .reduce and u.src.len > 1);
        if (closes) {
            var i: usize = 0;
            while (i < out.items.len) {
                if (std.mem.indexOfScalar(*const UOp, u.src[1..], out.items[i]) != null) {
                    _ = out.orderedRemove(i);
                } else i += 1;
            }
        }
        it.open.put(u, out.items) catch @panic("out of memory");
        return out.items;
    }

    fn eval(it: *Interp, u: *const UOp) RunError!Value {
        if (it.fixed.get(u)) |v| return v;
        if (it.varying.get(u)) |v| return v;
        const v = try it.compute(u);
        const memo = if (it.openRanges(u).len == 0) &it.fixed else &it.varying;
        memo.put(u, v) catch @panic("out of memory");
        return v;
    }

    fn alloc(it: *Interp, dtype: DType, shape: []const usize) Value {
        const data = it.g.alloc.alloc(f64, prod(shape)) catch @panic("out of memory");
        return .{ .dtype = dtype, .shape = shape, .data = data };
    }

    fn void_(it: *Interp) Value {
        return it.alloc(.void, &.{});
    }

    /// Run the ranges' loops: set each to its next value, the innermost
    /// first. False when they've all been through every value.
    fn step(it: *Interp, ranges: []const *const UOp, counters: []i64) bool {
        it.varying.clearRetainingCapacity();
        var k = ranges.len;
        while (k > 0) {
            k -= 1;
            counters[k] += 1;
            if (counters[k] < ranges[k].src[0].intValue().?) {
                it.setLoops(ranges, counters);
                return true;
            }
            counters[k] = 0;
        }
        for (ranges) |r| _ = it.loops.remove(r);
        return false;
    }

    /// Start the loops over `ranges`. False if some range is empty.
    fn startLoops(it: *Interp, ranges: []const *const UOp, counters: []i64) RunError!bool {
        @memset(counters, 0);
        for (ranges) |r| {
            // (a constant here would mean "no loop at all": an easy slip
            // when an axis of size 1 was given the index 0, and one that
            // would otherwise silently run nothing)
            if (r.op != .range) return it.fail(error.Spec, "END and REDUCE loop over RANGEs, and only RANGEs");
            if (r.src[0].intValue().? <= 0) return false;
        }
        it.varying.clearRetainingCapacity();
        it.setLoops(ranges, counters);
        return true;
    }

    fn setLoops(it: *Interp, ranges: []const *const UOp, counters: []const i64) void {
        for (ranges, counters) |r, c| it.loops.put(r, c) catch @panic("out of memory");
    }

    /// Where a read or write of u goes, or null if u isn't memory at all.
    fn place(it: *Interp, u: *const UOp) RunError!?Place {
        switch (u.op) {
            .buffer, .@"extern", .alloc => return .{ .buf = u, .mem = it.storage(u), .offset = 0, .whole = true },
            .after => {
                for (u.src[1..]) |dep| _ = try it.eval(dep); // the stores happen first
                return it.place(u.src[0]);
            },
            .index => {
                const base = (try it.place(u.src[0])) orelse return null; // indexing a value, not memory
                if (u.src.len != 2 or !base.whole) return it.fail(error.Spec, "index a buffer with exactly one int");
                const at = try it.eval(u.src[1]);
                if (at.data.len != 1) return it.fail(error.Spec, "memory is indexed with one int, not a tensor of them");
                const i = at.scalar();
                if (i < 0 or i >= @as(f64, @floatFromInt(base.mem.len))) return it.fail(error.OutOfBounds, "an INDEX outside its buffer");
                return .{ .buf = base.buf, .mem = base.mem, .offset = @intFromFloat(i), .whole = false };
            },
            .param => return it.fail(error.Unbound, "a PARAM outside its CALL"),
            else => return null,
        }
    }

    fn read(it: *Interp, p: Place) Value {
        const dtype = p.buf.arg.param.dtype;
        if (p.whole) {
            const v = it.alloc(dtype, p.buf.shape);
            @memcpy(v.data, p.mem);
            return v;
        }
        const v = it.alloc(dtype, &.{});
        v.data[0] = p.mem[p.offset];
        return v;
    }

    /// STORE value into target, committed to the buffer's dtype.
    fn write(it: *Interp, target: *const UOp, value: Value) RunError!void {
        const p = (try it.place(target)) orelse return it.fail(error.Spec, "a STORE needs a buffer, or an INDEX into one");
        const n = if (p.whole) p.mem.len else 1;
        if (value.data.len != n) return it.fail(error.Spec, "a STORE's value doesn't fit its target");
        for (value.data, 0..) |x, i| p.mem[p.offset + i] = fit(p.buf.arg.param.dtype, x);
    }

    fn compute(it: *Interp, u: *const UOp) RunError!Value {
        switch (u.op) {
            .constant => {
                const v = it.alloc(u.dtype, &.{});
                v.data[0] = switch (u.arg) {
                    .int => |x| @floatFromInt(x),
                    .float => |x| x,
                    .boolean => |x| if (x) 1 else 0,
                    else => unreachable,
                };
                return v;
            },
            .range => {
                const i = it.loops.get(u) orelse return it.fail(error.Unbound, "a RANGE outside its loop");
                const v = it.alloc(.weakint, &.{});
                v.data[0] = @floatFromInt(i);
                return v;
            },
            .param => return it.fail(error.Unbound, "a PARAM outside its CALL"),
            .call => return it.eval(try inlineCall(it.g, u)),
            .buffer, .@"extern", .alloc, .after, .load => {
                const target = if (u.op == .load) u.src[0] else u;
                if (try it.place(target)) |p| return it.read(p);
                // not memory (place() has run an AFTER's deps): the value underneath
                return it.eval(u.src[0]);
            },
            .index => {
                if (try it.place(u)) |p| return it.read(p);
                return it.indexValue(u);
            },
            .store => {
                try it.write(u.src[0], try it.eval(u.src[1]));
                return it.void_();
            },
            .end => {
                const ranges = u.src[1..];
                const counters = it.g.alloc.alloc(i64, ranges.len) catch @panic("out of memory");
                if (try it.startLoops(ranges, counters)) {
                    while (true) {
                        _ = try it.eval(u.src[0]);
                        if (!it.step(ranges, counters)) break;
                    }
                }
                return it.void_();
            },
            .sink => {
                for (u.src) |s| _ = try it.eval(s);
                return it.void_();
            },
            .assert => {
                const got = try it.eval(u.src[0]);
                const want = try it.eval(u.src[1]);
                if (!sameShape(got.shape, want.shape)) return it.fail(error.AssertFailed, "assert: the shapes differ");
                for (got.data, want.data) |a, b| {
                    // compare as the actual dtype: the literal 0.1 is an f32's 0.1 here
                    const same = a == fit(got.dtype, b) or (std.math.isNan(a) and std.math.isNan(b));
                    if (!same) return it.fail(error.AssertFailed, "assert: the values differ");
                }
                return it.void_();
            },
            .stack => {
                const v = it.alloc(u.dtype, u.shape);
                var at: usize = 0;
                for (u.src) |s| {
                    const x = try it.eval(s);
                    for (x.data) |d| {
                        v.data[at] = fit(u.dtype, d);
                        at += 1;
                    }
                }
                return v;
            },
            .where => {
                // a scalar condition is a GATE: only the side it picks runs, like
                // C's ?:. A padded read, WHERE(valid, x[i - 1], 0), must not read
                // x[-1] where it isn't valid. (tinygrad gates the load itself.)
                const c = try it.eval(u.src[0]);
                if (u.shape.len == 0) {
                    const picked = try it.eval(if (c.scalar() != 0) u.src[1] else u.src[2]);
                    const v = it.alloc(u.dtype, u.shape);
                    v.data[0] = fit(u.dtype, picked.scalar());
                    return v;
                }
                return it.elementwise(u);
            },
            .cast, .bitcast, .recip, .add, .mul, .max, .xor, .shl, .div, .mod, .cmplt, .cmpne => return it.elementwise(u),

            .reshape, .expand, .permute, .pad, .shrink => return evalMovement(it, u, try it.eval(u.src[0])),
            .reduce => return evalReduce(it, u),
            .stage => {
                // the value of src[0] at every value of the ranges, stacked in front
                const ranges = u.src[1..];
                const v = it.alloc(u.dtype, u.shape);
                const counters = it.g.alloc.alloc(i64, ranges.len) catch @panic("out of memory");
                var at: usize = 0;
                if (try it.startLoops(ranges, counters)) {
                    while (true) {
                        const x = try it.eval(u.src[0]);
                        @memcpy(v.data[at .. at + x.data.len], x.data);
                        at += x.data.len;
                        if (!it.step(ranges, counters)) break;
                    }
                }
                return v;
            },
        }
    }

    /// An ALU op, element by element (183).
    fn elementwise(it: *Interp, u: *const UOp) RunError!Value {
        var srcs: [3]Value = undefined;
        for (u.src, 0..) |s, i| srcs[i] = try it.eval(s);
        const v = it.alloc(u.dtype, u.shape);
        for (v.data, 0..) |*d, j| {
            var args: [3]f64 = undefined;
            for (srcs[0..u.src.len], 0..) |s, i| args[i] = s.data[j];
            d.* = switch (u.op) {
                .cast => castValue(args[0], u.dtype),
                .bitcast => bitcastValue(args[0], u.src[0].dtype, u.dtype),
                else => execAlu(u.op, u.dtype, args[0..u.src.len]),
            };
        }
        return v;
    }

    /// INDEX into a value (not memory): pops leading axes. An index that is
    /// itself a tensor gathers, its shape coming first (182).
    fn indexValue(it: *Interp, u: *const UOp) RunError!Value {
        const x = try it.eval(u.src[0]);
        const idx = u.src[1..];
        const v = it.alloc(u.dtype, u.shape);
        const inner = prod(x.shape[idx.len..]);
        var vals = it.g.alloc.alloc(Value, idx.len) catch @panic("out of memory");
        var front: usize = 1;
        for (idx, 0..) |s, j| {
            vals[j] = try it.eval(s);
            front *= vals[j].data.len;
        }
        for (0..front) |f| {
            var rem = f;
            var offset: usize = 0;
            var stride = inner;
            var j = idx.len;
            while (j > 0) {
                j -= 1;
                const n = vals[j].data.len;
                const i = vals[j].data[rem % n];
                rem /= n;
                if (i < 0 or i >= @as(f64, @floatFromInt(x.shape[j]))) return it.fail(error.OutOfBounds, "an INDEX outside its tensor");
                offset += @as(usize, @intFromFloat(i)) * stride;
                stride *= x.shape[j];
            }
            @memcpy(v.data[f * inner .. (f + 1) * inner], x.data[offset .. offset + inner]);
        }
        return v;
    }
};

/// Run a program: each ASSERT, in order, and then the last line. The other
/// lines are just definitions: they run when something uses them. (A bare
/// RANGE has no value outside its loop, nor a PARAM outside its CALL.)
/// A failure's reason is in it.why, or it.g.why if the spec rejected it.
fn runUir(it: *Interp, text: []const u8) RunError!void {
    const lines = try parseLines(it.g, text);
    for (lines, 0..) |line, i| {
        if (line.op == .assert or i == lines.len - 1) _ = try it.eval(line);
    }
}

/// A flat position as an index, for a row-major shape (008).
fn unravel(pos: usize, shape: []const usize, idx: []usize) void {
    var rem = pos;
    var k = shape.len;
    while (k > 0) {
        k -= 1;
        idx[k] = rem % shape[k];
        rem /= shape[k];
    }
}

/// An index as a flat position, for a row-major shape (007).
fn ravel(idx: []const usize, shape: []const usize) usize {
    var pos: usize = 0;
    for (idx, shape) |i, s| pos = pos * s + i;
    return pos;
}

fn evalMovement(it: *Interp, u: *const UOp, x: Value) RunError!Value {
    const g = it.g;
    const v = it.alloc(u.dtype, u.shape);
    const idx = g.alloc.alloc(usize, @max(u.shape.len, x.shape.len)) catch @panic("out of memory");
    switch (u.op) {
        .reshape => @memcpy(v.data, x.data), // row-major order doesn't move
        .expand => {
            // new axes in front: all of x, once per position of the new axes
            const n = x.data.len;
            if (n == 0) return v;
            for (0..v.data.len / n) |rep| {
                @memcpy(v.data[rep * n .. (rep + 1) * n], x.data);
            }
        },
        .permute => {
            const perm = try g.asInts(u.src[1]);
            const in_idx = g.alloc.alloc(usize, perm.len) catch @panic("out of memory");
            for (v.data, 0..) |*d, pos| {
                unravel(pos, u.shape, idx[0..u.shape.len]);
                // output axis i is input axis perm[i]
                for (perm, 0..) |axis, i| in_idx[axis] = idx[i];
                d.* = x.data[ravel(in_idx, x.shape)];
            }
        },
        .pad => {
            const offsets = try g.asInts(u.src[1]);
            @memset(v.data, 0);
            for (x.data, 0..) |d, pos| {
                unravel(pos, x.shape, idx[0..x.shape.len]);
                for (idx[0..x.shape.len], offsets) |*i, off| i.* += off;
                v.data[ravel(idx[0..u.shape.len], u.shape)] = d;
            }
        },
        .shrink => {
            const offsets = try g.asInts(u.src[1]);
            for (v.data, 0..) |*d, pos| {
                unravel(pos, u.shape, idx[0..u.shape.len]);
                for (idx[0..u.shape.len], offsets) |*i, off| i.* += off;
                d.* = x.data[ravel(idx[0..x.shape.len], x.shape)];
            }
        },
        else => unreachable,
    }
    return v;
}

/// Where a REDUCE starts. (tinygrad: identity_element)
fn identity(op: Op, dtype: DType) f64 {
    return switch (op) {
        .add => 0,
        .mul => 1,
        .max => switch (dtype) {
            .i32 => -2147483648,
            .bool => 0,
            else => -std.math.inf(f64),
        },
        else => unreachable,
    };
}

/// The same, as a literal of the dtype a buffer of `dtype` would have (181).
fn identityConst(g: *Graph, op: Op, dtype: DType) *const UOp {
    const d = commit(dtype);
    const v = identity(op, d);
    return if (d.isFloat()) g.float(v) else g.int(@intFromFloat(v));
}

/// REDUCE: pop leading axes off a tensor, or combine src[0] over the
/// values of the ranges src[1..] (after rangeify).
fn evalReduce(it: *Interp, u: *const UOp) RunError!Value {
    const op = u.arg.reduce.op;
    const v = it.alloc(u.dtype, u.shape);
    @memset(v.data, identity(op, u.dtype));
    if (u.src.len == 1) {
        const x = try it.eval(u.src[0]);
        // the leading axes go; what's left is the last v.data.len of each block
        const kept = v.data.len;
        for (x.data, 0..) |d, pos| {
            const j = pos % kept;
            v.data[j] = execAlu(op, u.dtype, &.{ v.data[j], d });
        }
        return v;
    }
    const ranges = u.src[1..];
    const counters = it.g.alloc.alloc(i64, ranges.len) catch @panic("out of memory");
    if (try it.startLoops(ranges, counters)) {
        while (true) {
            const x = try it.eval(u.src[0]);
            for (v.data, x.data) |*acc, d| acc.* = execAlu(op, u.dtype, &.{ acc.*, d });
            if (!it.step(ranges, counters)) break;
        }
    }
    return v;
}

fn isConst(u: *const UOp, v: i64) bool {
    return u.intValue() == v;
}

fn isTrue(u: *const UOp) bool {
    return u.op == .constant and u.arg == .boolean and u.arg.boolean;
}

/// If u is a * c (or c * a) for the constant c, a.
fn timesConst(u: *const UOp, c: i64) ?*const UOp {
    if (u.op != .mul) return null;
    if (isConst(u.src[1], c)) return u.src[0];
    if (isConst(u.src[0], c)) return u.src[1];
    return null;
}

/// One simplification of u, or null if none applies. (072's rules, on UOps.)
fn simplifyOnce(g: *Graph, u: *const UOp) Error!?*const UOp {
    // constant folding: an ALU op of literals is a literal
    if (u.op.isAlu() and u.op != .cast and u.op != .bitcast and u.src.len > 0) {
        var all_const = true;
        var args: [3]f64 = undefined;
        for (u.src, 0..) |s, i| {
            if (s.op != .constant) {
                all_const = false;
                break;
            }
            args[i] = constValue(s);
        }
        if (all_const) {
            const v = execAlu(u.op, u.dtype, args[0..u.src.len]);
            return switch (u.dtype) {
                .bool => g.boolean(v != 0),
                .weakint => g.int(@intFromFloat(v)),
                .weakfloat => g.float(v),
                else => null, // a strong dtype: tinygrad keeps the CAST; so do we
            };
        }
    }
    // a comparison bounds can decide, and a WHERE on a constant (185)
    if (u.op == .cmplt) {
        const b = bounds(u);
        if (b[0] == b[1]) return g.boolean(b[0] == 1);
    }
    if (u.op == .where and u.src[0].op == .constant) return if (constValue(u.src[0]) == 1) u.src[1] else u.src[2];
    switch (u.op) {
        .add => {
            if (isConst(u.src[1], 0)) return u.src[0];
            if (isConst(u.src[0], 0)) return u.src[1];
            // (x + c1) + c2 -> x + (c1 + c2)
            if (u.src[1].intValue()) |c2| if (u.src[0].op == .add) if (u.src[0].src[1].intValue()) |c1|
                return try g.add(u.src[0].src[0], g.int(c1 + c2));
        },
        .mul => {
            if (u.dtype == .bool) {
                if (isTrue(u.src[0])) return u.src[1]; // true AND x
                if (isTrue(u.src[1])) return u.src[0];
            }
            if (isConst(u.src[1], 1)) return u.src[0];
            if (isConst(u.src[0], 1)) return u.src[1];
            if (isConst(u.src[1], 0) or isConst(u.src[0], 0)) return g.int(0);
        },
        .div, .mod => {
            const c = u.src[1].intValue() orelse return null;
            if (c <= 0) return null;
            const x = u.src[0];
            if (c == 1) return if (u.op == .div) x else g.int(0);
            const b = bounds(x);
            const cf: f64 = @floatFromInt(c);
            if (b[0] >= 0 and b[1] < cf) return if (u.op == .div) g.int(0) else x;
            if (timesConst(x, c)) |a| return if (u.op == .div) a else g.int(0);
            if (x.op == .add) {
                for (0..2) |side| {
                    // (a*c + y) DIV c -> a + y DIV c, and (a*c + y) MOD c -> y MOD c
                    const a = timesConst(x.src[side], c) orelse continue;
                    const y = x.src[1 - side];
                    if (u.op == .mod) return try g.alu(.mod, &.{ y, u.src[1] });
                    return try g.add(a, try g.alu(.div, &.{ y, u.src[1] }));
                }
            }
        },
        else => {},
    }
    return null;
}

/// Simplify a whole graph: bottom-up, each node until no rule fires (025).
fn symbolic(g: *Graph, root: *const UOp) Error!*const UOp {
    var done = Subst.init(g.alloc);
    return simplifyNode(g, root, &done);
}

fn simplifyNode(g: *Graph, u: *const UOp, done: *Subst) Error!*const UOp {
    if (done.get(u)) |d| return d;
    const src = g.alloc.alloc(*const UOp, u.src.len) catch @panic("out of memory");
    for (u.src, src) |s, *n| n.* = try simplifyNode(g, s, done);
    var cur = try g.new(u.op, src, u.arg);
    while (try simplifyOnce(g, cur)) |next| cur = try simplifyNode(g, next, done);
    done.put(u, cur) catch @panic("out of memory");
    return cur;
}

/// One step up through a movement op: the index into its input, and when
/// that index is valid at all.
const Mapped = struct { idx: []const *const UOp, valid: *const UOp };

/// a AND b, for bools: that's MUL (183).
fn and_(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
    return g.mul(a, b);
}

fn applyMovement(g: *Graph, u: *const UOp, out: []const *const UOp, valid: *const UOp) Error!Mapped {
    const in_shape = u.src[0].shape;
    var in = g.alloc.alloc(*const UOp, in_shape.len) catch @panic("out of memory");
    var ok = valid;
    switch (u.op) {
        .shrink => {
            const offsets = try g.asInts(u.src[1]);
            for (in, out, offsets) |*i, o, off| i.* = try g.add(o, g.int(@intCast(off)));
        },
        .permute => {
            const perm = try g.asInts(u.src[1]);
            for (perm, 0..) |axis, i| in[axis] = out[i];
        },
        .expand => {
            const front = try g.asInts(u.src[1]);
            // (a copy: `in` is simplified in place below, and `out` is the caller's)
            in = g.alloc.dupe(*const UOp, out[front.len..]) catch @panic("out of memory");
        },
        .pad => {
            const offsets = try g.asInts(u.src[1]);
            for (in, out, offsets, in_shape) |*i, o, off, n| {
                const lo: i64 = @intCast(off);
                const hi: i64 = @intCast(off + n);
                i.* = try g.add(o, g.int(-lo));
                // valid where off <= o < off + n, written with CMPLT only: off - 1 < o
                const inside = try and_(g, try g.cmplt(g.int(lo - 1), o), try g.cmplt(o, g.int(hi)));
                ok = try and_(g, ok, inside);
            }
        },
        .reshape => {
            // flatten over the output shape...
            var flat = g.int(0);
            for (out, 0..) |o, k| flat = try g.add(flat, try g.mul(o, g.int(@intCast(prod(u.shape[k + 1 ..])))));
            // ...and unflatten over the input's
            for (in, 0..) |*i, k| {
                const q = try g.alu(.div, &.{ flat, g.int(@intCast(prod(in_shape[k + 1 ..]))) });
                i.* = try g.alu(.mod, &.{ q, g.int(@intCast(in_shape[k])) });
            }
        },
        else => unreachable,
    }
    for (in) |*i| i.* = try symbolic(g, i.*);
    return .{ .idx = in, .valid = try symbolic(g, ok) };
}

const Ranges = struct { in: []const *const UOp, out: []const *const UOp };

const Rangeify = struct {
    g: *Graph,
    realize: std.AutoArrayHashMapUnmanaged(*const UOp, void) = .empty, // the values that get a buffer: one kernel each
    ranges: std.AutoHashMap(*const UOp, Ranges),
    slot: i64 = 0,

    fn init(g: *Graph) Rangeify {
        return .{ .g = g, .ranges = .init(g.alloc) };
    }

    /// One new RANGE per axis, or 0 for an axis of size 1. (tinygrad: new_range)
    fn fresh(rf: *Rangeify, shape: []const usize) []const *const UOp {
        const out = rf.g.alloc.alloc(*const UOp, shape.len) catch @panic("out of memory");
        for (out, shape) |*r, n| {
            if (n == 1) {
                r.* = rf.g.int(0);
            } else {
                r.* = rf.g.range(n, rf.slot);
                rf.slot += 1;
            }
        }
        return out;
    }

    fn sameRanges(a: []const *const UOp, b: []const *const UOp) bool {
        return std.mem.eql(*const UOp, a, b);
    }

    /// Run rangeify over the graph under `sink`, whose srcs are the outputs.
    fn walk(rf: *Rangeify, sink: *const UOp) Error!void {
        const g = rf.g;
        const order = toposort(g, sink, false);
        // who reads each UOp as data (not a movement op's shape arguments)
        var consumers = std.AutoHashMap(*const UOp, std.ArrayList(*const UOp)).init(g.alloc);
        for (order) |c| {
            const data = if (c.op.isMovement() or c.op == .reduce) c.src[0..1] else c.src;
            for (data) |s| {
                const gop = consumers.getOrPut(s) catch @panic("out of memory");
                if (!gop.found_existing) gop.value_ptr.* = .empty;
                gop.value_ptr.append(g.alloc, c) catch @panic("out of memory");
            }
        }
        for (sink.src) |out| rf.realize.put(g.alloc, out, {}) catch @panic("out of memory");

        var ending = std.AutoHashMap(*const UOp, bool).init(g.alloc);
        var i = order.len;
        while (i > 0) {
            i -= 1;
            const x = order[i];
            switch (x.op) {
                .sink, .constant, .buffer, .@"extern", .param => continue, // no loops of their own
                else => {},
            }
            const users = if (consumers.get(x)) |c| c.items else &.{};
            var end = false;
            for (users) |c| end = end or (ending.get(c) orelse false);
            var seen: std.ArrayList([]const *const UOp) = .empty;
            for (users) |c| {
                if (rf.ranges.get(c)) |r| seen.append(g.alloc, r.in) catch @panic("out of memory");
            }

            var out: []const *const UOp = undefined;
            if (rf.realize.contains(x)) {
                out = rf.fresh(x.shape);
                end = false;
            } else if (seen.items.len == 0) {
                continue; // nothing reads it with ranges: e.g. a shape argument
            } else if (seen.items.len == 1) {
                out = seen.items[0];
            } else {
                var agree = true;
                for (seen.items[1..]) |s| agree = agree and sameRanges(s, seen.items[0]);
                if (agree) {
                    out = seen.items[0];
                } else {
                    rf.realize.put(g.alloc, x, {}) catch @panic("out of memory");
                    out = rf.fresh(x.shape);
                }
            }

            // reused across a broadcast's loops: compute it once instead
            const computes = x.op.isAlu() or x.op == .reduce;
            if (end and computes) {
                end = false;
                rf.realize.put(g.alloc, x, {}) catch @panic("out of memory");
                out = rf.fresh(x.shape);
            }

            var in = out;
            if (x.op.isMovement()) in = (try applyMovement(g, x, out, g.boolean(true))).idx;
            if (x.op == .stack) in = out[1..]; // the leading range picks the src; srcs get the rest
            if (x.op == .reduce) {
                const popped = x.src[0].shape[0..x.arg.reduce.pop];
                in = std.mem.concat(g.alloc, *const UOp, &.{ rf.fresh(popped), out }) catch @panic("out of memory");
            }
            // an EXPAND whose new axes are real loops ends here
            if (x.op == .expand) {
                const front = (try g.asInts(x.src[1])).len;
                for (out[0..front]) |r| {
                    if (r.op == .range) end = true;
                }
            }
            ending.put(x, end) catch @panic("out of memory");
            rf.ranges.put(x, .{ .in = in, .out = out }) catch @panic("out of memory");
        }
    }
};

/// The flat position of an index into a row-major shape, simplified.
fn flatIndex(g: *Graph, idx: []const *const UOp, shape: []const usize) Error!*const UOp {
    var flat = g.int(0);
    for (idx, 0..) |i, k| flat = try g.add(flat, try g.mul(i, g.int(@intCast(prod(shape[k + 1 ..])))));
    return symbolic(g, flat);
}

/// Where element idx of x lives in buf: buf itself for a scalar, else an INDEX.
fn element(g: *Graph, buf: *const UOp, idx: []const *const UOp, shape: []const usize) Error!*const UOp {
    if (shape.len == 0) return buf;
    return g.index(buf, &.{try flatIndex(g, idx, shape)});
}

fn zeroOf(g: *Graph, dtype: DType) *const UOp {
    return if (dtype.isFloat()) g.float(0) else if (dtype == .bool) g.boolean(false) else g.int(0);
}

const Lower = struct {
    g: *Graph,
    rf: *Rangeify,
    filled: std.AutoHashMap(*const UOp, *const UOp), // realized value -> AFTER(its buffer, its kernel)
    kernels: std.ArrayList(*const UOp) = .empty, //       each kernel, in order: its END, or its bare STORE if it has no loops
    slot: u32 = 100, //                                  slots for new buffers (inputs use small ones)

    fn init(g: *Graph, rf: *Rangeify) Lower {
        return .{ .g = g, .rf = rf, .filled = .init(g.alloc) };
    }

    /// The scalar value of x at index idx (one index per axis of x).
    fn at(lw: *Lower, x: *const UOp, idx: []const *const UOp) Error!*const UOp {
        const g = lw.g;
        if (lw.filled.get(x)) |buf| return element(g, buf, idx, x.shape);
        return lw.compute(x, idx);
    }

    /// Like at(), but x's own value, never its buffer: for x's own kernel.
    fn compute(lw: *Lower, x: *const UOp, idx: []const *const UOp) Error!*const UOp {
        const g = lw.g;
        switch (x.op) {
            .constant => return x,
            .buffer, .@"extern" => return element(g, x, idx, x.shape),
            .stack => {
                // pick a src by the leading index: a chain of WHEREs (tinygrad builds a tree)
                var v = try lw.at(x.src[x.src.len - 1], idx[1..]);
                var k = x.src.len - 1;
                while (k > 0) {
                    k -= 1;
                    v = try g.where(try g.cmplt(idx[0], g.int(@intCast(k + 1))), try lw.at(x.src[k], idx[1..]), v);
                }
                return v;
            },
            .reshape, .permute, .expand, .shrink, .pad => {
                const m = try applyMovement(g, x, idx, g.boolean(true));
                const inner = try lw.at(x.src[0], m.idx);
                if (m.valid == g.boolean(true)) return inner;
                return g.where(m.valid, inner, zeroOf(g, x.dtype));
            },
            .reduce => {
                // the loops 192 made for the axes it pops (fresh ones if it never got any)
                const pop = x.arg.reduce.pop;
                const loops = if (lw.rf.ranges.get(x)) |r| r.in[0..pop] else lw.rf.fresh(x.src[0].shape[0..pop]);
                const inner = try lw.at(x.src[0], std.mem.concat(g.alloc, *const UOp, &.{ loops, idx }) catch @panic("out of memory"));
                var srcs: std.ArrayList(*const UOp) = .empty;
                srcs.append(g.alloc, inner) catch @panic("out of memory");
                for (loops) |r| if (r.op == .range) srcs.append(g.alloc, r) catch @panic("out of memory");
                return g.new(.reduce, srcs.items, .{ .reduce = .{ .op = x.arg.reduce.op, .pop = 0 } });
            },
            else => {
                if (!x.op.isAlu()) return g.fail("can't lower this op");
                const src = g.alloc.alloc(*const UOp, x.src.len) catch @panic("out of memory");
                for (x.src, src) |s, *n| n.* = try lw.at(s, idx);
                return g.new(x.op, src, x.arg);
            },
        }
    }

    /// One kernel: loops over x's ranges, storing every element of x into
    /// a new buffer (slots count up from `slot`). END closes the real
    /// loops only: a size-1 axis has the constant 0 for its index, which
    /// is no loop, and a kernel with no loops at all is just its STORE.
    /// The kernel goes on `kernels`, and `filled` maps x to AFTER(buffer,
    /// kernel), which later kernels read x through.
    fn kernel(lw: *Lower, x: *const UOp) Error!void {
        const g = lw.g;
        const ranges = (lw.rf.ranges.get(x) orelse return g.fail("an output must be computed: a bare buffer or literal has no kernel")).out;
        const size: ?usize = if (x.shape.len == 0) null else prod(x.shape);
        const buf = g.local(lw.slot, commit(x.dtype), size);
        lw.slot += 1;
        const st = try g.store(try element(g, buf, ranges, x.shape), try lw.compute(x, ranges));
        var loops: std.ArrayList(*const UOp) = .empty;
        for (ranges) |r| if (r.op == .range) loops.append(g.alloc, r) catch @panic("out of memory");
        const done = if (loops.items.len == 0) st else try g.end(st, loops.items);
        lw.kernels.append(g.alloc, done) catch @panic("out of memory");
        lw.filled.put(x, try g.after(buf, &.{done})) catch @panic("out of memory");
    }

    /// Every realized value under sink gets its kernel, producers first.
    /// The result: each output, read from its buffer after its kernel.
    fn run(lw: *Lower, sink: *const UOp) Error!*const UOp {
        for (toposort(lw.g, sink, false)) |x| {
            if (lw.rf.realize.contains(x)) try lw.kernel(x);
        }
        const outs = lw.g.alloc.alloc(*const UOp, sink.src.len) catch @panic("out of memory");
        for (sink.src, outs) |s, *o| o.* = lw.filled.get(s).?;
        return lw.g.sink(outs);
    }
};

/// Rangeify a tensor graph: decide the buffers (192), then write the kernels.
fn rangeify(g: *Graph, outputs: []const *const UOp) Error!Lower {
    const rf = g.alloc.create(Rangeify) catch @panic("out of memory");
    rf.* = Rangeify.init(g);
    const sink = try g.sink(outputs);
    try rf.walk(sink);
    var lw = Lower.init(g, rf);
    _ = try lw.run(sink);
    return lw;
}

/// Does x (a realized value) deserve its buffer? (tinygrad: remove_bufferize)
fn keepBuffer(rf: *Rangeify, x: *const UOp) bool {
    const g = rf.g;
    var buffers = std.AutoHashMap(*const UOp, void).init(g.alloc);
    var reduces: std.ArrayList(*const UOp) = .empty;
    // what x is computed from, down to buffers and other realized values
    var stack: std.ArrayList(*const UOp) = .empty;
    var seen = std.AutoHashMap(*const UOp, void).init(g.alloc);
    stack.append(g.alloc, x) catch @panic("out of memory");
    while (stack.pop()) |u| {
        if (seen.contains(u)) continue;
        seen.put(u, {}) catch @panic("out of memory");
        if (u != x and (u.op.isStorage() or rf.realize.contains(u))) {
            buffers.put(u, {}) catch @panic("out of memory");
            continue;
        }
        if (u.op == .reduce) reduces.append(g.alloc, u) catch @panic("out of memory");
        const data = if (u.op.isMovement() or u.op == .reduce) u.src[0..1] else u.src;
        for (data) |s| stack.append(g.alloc, s) catch @panic("out of memory");
    }
    if (buffers.count() > 3) return true;
    // a reduce that reads a buffer is a whole loop: don't redo it per element
    for (reduces.items) |r| {
        for (toposort(g, r, false)) |u| {
            if (u != x and (u.op.isStorage() or rf.realize.contains(u))) return true;
        }
    }
    return false;
}

/// Un-realize every buffer keepBuffer() doesn't want, producers first, so
/// each value is judged on the buffers that are really left below it.
fn removeCheapBuffers(rf: *Rangeify, outputs: []const *const UOp) void {
    const sink = rf.g.sink(outputs) catch unreachable;
    for (toposort(rf.g, sink, false)) |x| {
        if (!rf.realize.contains(x)) continue;
        const is_output = std.mem.indexOfScalar(*const UOp, outputs, x) != null;
        if (!is_output and !keepBuffer(rf, x)) _ = rf.realize.orderedRemove(x);
    }
}

/// The UOps of ONE kernel, srcs first. An AFTER is where another kernel's
/// work begins: we take its buffer and stop, without walking into the
/// kernel that wrote it.
fn kernelNodes(g: *Graph, u: *const UOp, seen: *std.AutoHashMap(*const UOp, void), out: *std.ArrayList(*const UOp)) void {
    if (seen.contains(u)) return;
    seen.put(u, {}) catch @panic("out of memory");
    const srcs = if (u.op == .after) u.src[0..1] else u.src;
    for (srcs) |s| kernelNodes(g, s, seen, out);
    out.append(g.alloc, u) catch @panic("out of memory");
}

/// A kernel (an END, or a STORE with no loop) as a CALL of a reusable body.
fn toCall(g: *Graph, kernel: *const UOp) Error!*const UOp {
    var map = Subst.init(g.alloc);
    var args: std.ArrayList(*const UOp) = .empty;
    var slot_of = std.AutoHashMap(*const UOp, u32).init(g.alloc); // buffer -> PARAM slot
    var ranges: u32 = 0;
    var seen = std.AutoHashMap(*const UOp, void).init(g.alloc);
    var nodes: std.ArrayList(*const UOp) = .empty;
    kernelNodes(g, kernel, &seen, &nodes);
    for (nodes.items) |u| {
        switch (u.op) {
            .buffer, .@"extern", .alloc => {
                if (slot_of.contains(u)) continue;
                const slot: u32 = @intCast(args.items.len);
                slot_of.put(u, slot) catch @panic("out of memory");
                args.append(g.alloc, u) catch @panic("out of memory");
                const size: ?usize = if (u.shape.len == 0) null else u.shape[0];
                map.put(u, g.param(slot, u.arg.param.dtype, size)) catch @panic("out of memory");
            },
            .after => {
                // a buffer some kernel writes first: the CALL waits on the AFTER
                const buf = u.src[0];
                const slot = slot_of.get(buf).?; // its BUFFER came first, in toposort order
                args.items[slot] = u;
                map.put(u, map.get(buf).?) catch @panic("out of memory");
            },
            .range => {
                map.put(u, g.range(@intCast(u.src[0].intValue().?), ranges)) catch @panic("out of memory");
                ranges += 1;
            },
            else => {},
        }
    }
    const body = try g.sink(&.{try substitute(g, kernel, &map)});
    return g.call(body, args.items);
}

/// The whole scheduler: rangeify (192), drop cheap buffers, write the
/// kernels (193), and make them CALLs, in the order they must run.
fn schedule(g: *Graph, outputs: []const *const UOp) Error!struct { calls: []const *const UOp, lower: Lower } {
    const rf = g.alloc.create(Rangeify) catch @panic("out of memory");
    rf.* = Rangeify.init(g);
    const sink = try g.sink(outputs);
    try rf.walk(sink);
    removeCheapBuffers(rf, outputs);
    var lw = Lower.init(g, rf);
    _ = try lw.run(sink);
    const calls = g.alloc.alloc(*const UOp, lw.kernels.items.len) catch @panic("out of memory");
    for (lw.kernels.items, calls) |k, *c| c.* = try toCall(g, k);
    return .{ .calls = calls, .lower = lw };
}

const CRender = struct {
    g: *Graph,
    w: *std.Io.Writer,
    accs: std.AutoHashMap(*const UOp, usize),
    depth: usize = 1,

    fn ctype(d: DType) []const u8 {
        return switch (commit(d)) {
            .f32 => "float",
            .i32, .bool => "int",
            else => "void",
        };
    }

    fn indent(r: *CRender) std.Io.Writer.Error!void {
        for (0..r.depth) |_| try r.w.writeAll("  ");
    }

    fn expr(r: *CRender, u: *const UOp) std.Io.Writer.Error!void {
        const w = r.w;
        switch (u.op) {
            .constant => switch (u.arg) {
                .int => |v| try w.print("{d}", .{v}),
                .boolean => |v| try w.writeAll(if (v) "1" else "0"),
                .float => |v| {
                    if (std.math.isNan(v)) return w.writeAll("__builtin_nanf(\"\")");
                    if (std.math.isInf(v)) return w.writeAll(if (v > 0) "__builtin_inff()" else "-__builtin_inff()");
                    // huge or tiny numbers in scientific notation: 1e30
                    // written out is 31 digits, too many for C's floats
                    var buf: [64]u8 = undefined;
                    const big_or_tiny = v != 0 and (@abs(v) >= 1e15 or @abs(v) < 1e-6);
                    const digits = (if (big_or_tiny) std.fmt.bufPrint(&buf, "{e}", .{v}) else std.fmt.bufPrint(&buf, "{d}", .{v})) catch unreachable;
                    try w.print("{s}{s}f", .{ digits, if (std.mem.indexOfAny(u8, digits, ".e") == null) ".0" else "" });
                },
                else => unreachable,
            },
            .range => try w.print("r{d}", .{u.arg.int}),
            .param => try w.print("p{d}[0]", .{u.arg.param.slot}), // a scalar buffer
            .index => {
                if (reduceLane(u)) |rl| return w.print("acc{d}[{d}]", .{ r.accs.get(rl.red).?, rl.lane });
                try w.print("p{d}[", .{u.src[0].arg.param.slot});
                try r.expr(u.src[1]);
                try w.writeAll("]");
            },
            .reduce => try w.print("acc{d}", .{r.accs.get(u).?}),
            .where => {
                try w.writeAll("(");
                try r.expr(u.src[0]);
                try w.writeAll(" ? ");
                try r.expr(u.src[1]);
                try w.writeAll(" : ");
                try r.expr(u.src[2]);
                try w.writeAll(")");
            },
            .cast => {
                // to bool is x != 0 (183), not C's (int)x
                if (u.dtype == .bool) try w.writeAll("(") else try w.print("(({s})", .{ctype(u.dtype)});
                try r.expr(u.src[0]);
                try w.writeAll(if (u.dtype == .bool) " != 0)" else ")");
            },
            .bitcast => {
                // the same 32 bits: a memcpy, which C compilers turn into a
                // plain register move. (*(int *)&x would break C's aliasing rules.)
                if (commit(u.src[0].dtype) == u.dtype) return r.expr(u.src[0]);
                try w.writeAll(if (u.dtype == .f32) "i2f(" else "f2i(");
                try r.expr(u.src[0]);
                try w.writeAll(")");
            },
            .recip => {
                try w.writeAll("(1.0f / ");
                try r.expr(u.src[0]);
                try w.writeAll(")");
            },
            .max, .div, .mod => {
                const name = switch (u.op) {
                    .max => if (u.dtype.isFloat()) "fmax2" else "imax2",
                    .div => "idiv",
                    else => "imod",
                };
                try w.print("{s}(", .{name});
                try r.expr(u.src[0]);
                try w.writeAll(", ");
                try r.expr(u.src[1]);
                try w.writeAll(")");
            },
            .add, .mul, .xor, .shl, .cmplt, .cmpne => {
                const sym = switch (u.op) {
                    .add => if (u.dtype == .bool) " | " else " + ", // bool ADD is OR (183)
                    .mul => " * ",
                    .xor => " ^ ",
                    .shl => " << ",
                    .cmplt => " < ",
                    else => " != ",
                };
                try w.writeAll("(");
                try r.expr(u.src[0]);
                try w.writeAll(sym);
                try r.expr(u.src[1]);
                try w.writeAll(")");
            },
            else => unreachable,
        }
    }

    fn openLoop(r: *CRender, rng: *const UOp) std.Io.Writer.Error!void {
        try r.indent();
        try r.w.print("for (int r{d} = 0; r{d} < {d}; r{d}++) {{\n", .{ rng.arg.int, rng.arg.int, rng.src[0].intValue().?, rng.arg.int });
        r.depth += 1;
    }

    fn closeLoop(r: *CRender) std.Io.Writer.Error!void {
        r.depth -= 1;
        try r.indent();
        try r.w.writeAll("}\n");
    }

    /// Emit, as statements, every REDUCE that `u` uses (but not those
    /// inside them: each reduce emits its own).
    fn hoistReduces(r: *CRender, u: *const UOp) std.Io.Writer.Error!void {
        if (u.op == .reduce) {
            if (!r.accs.contains(u)) try r.reduceStmt(u);
            return;
        }
        for (u.src) |s| try r.hoistReduces(s);
    }

    fn reduceStmt(r: *CRender, red: *const UOp) std.Io.Writer.Error!void {
        const n = r.accs.count();
        // claim the name now: a reduce inside this one, emitted below,
        // must not get the same accumulator
        r.accs.put(red, n) catch @panic("out of memory");
        const op = red.arg.reduce.op;
        // a vector reduce (197) has one accumulator per lane: an array
        const lanes = vectorLanes(r.g, red.src[0]);
        const vector = red.src[0].op == .stack;
        try r.indent();
        if (vector) {
            try r.w.print("{s} acc{d}[{d}] = {{", .{ ctype(red.dtype), n, lanes.len });
            for (lanes, 0..) |_, l| {
                if (l > 0) try r.w.writeAll(", ");
                try r.expr(identityConst(r.g, op, red.dtype));
            }
            try r.w.writeAll("};\n");
        } else {
            try r.w.print("{s} acc{d} = ", .{ ctype(red.dtype), n });
            try r.expr(identityConst(r.g, op, red.dtype));
            try r.w.writeAll(";\n");
        }
        for (red.src[1..]) |rng| try r.openLoop(rng);
        try r.hoistReduces(red.src[0]); // a reduce inside goes inside our loops
        for (lanes, 0..) |lane, l| {
            var name_buf: [32]u8 = undefined;
            const name = if (vector)
                std.fmt.bufPrint(&name_buf, "acc{d}[{d}]", .{ n, l }) catch unreachable
            else
                std.fmt.bufPrint(&name_buf, "acc{d}", .{n}) catch unreachable;
            try r.indent();
            switch (op) {
                .max => try r.w.print("{s} = {s}({s}, ", .{ name, if (red.dtype.isFloat()) "fmax2" else "imax2", name }),
                else => try r.w.print("{s} = {s} {s} ", .{ name, name, if (op == .add) "+" else "*" }),
            }
            try r.expr(lane);
            try r.w.writeAll(if (op == .max) ");\n" else ";\n");
        }
        for (red.src[1..]) |_| try r.closeLoop();
    }

    fn stmt(r: *CRender, u: *const UOp) std.Io.Writer.Error!void {
        switch (u.op) {
            .end => {
                for (u.src[1..]) |rng| try r.openLoop(rng);
                try r.stmt(u.src[0]);
                for (u.src[1..]) |_| try r.closeLoop();
            },
            .store => {
                try r.hoistReduces(u.src[1]);
                try r.indent();
                try r.expr(u.src[0]);
                try r.w.writeAll(" = ");
                try r.expr(u.src[1]);
                try r.w.writeAll(";\n");
            },
            .sink => for (u.src) |s| try r.stmt(s),
            else => unreachable,
        }
    }
};

/// The lanes of a vector: a STACK (of STACKs...) flattened, row-major.
fn vectorLanes(g: *Graph, u: *const UOp) []const *const UOp {
    if (u.op != .stack) return g.alloc.dupe(*const UOp, &.{u}) catch @panic("out of memory");
    var out: std.ArrayList(*const UOp) = .empty;
    for (u.src) |s| out.appendSlice(g.alloc, vectorLanes(g, s)) catch @panic("out of memory");
    return out.items;
}

/// INDEX(INDEX(REDUCE, a), b) with constant a, b: which reduce, which lane.
fn reduceLane(u: *const UOp) ?struct { red: *const UOp, lane: usize } {
    var x = u;
    var idx: [8]usize = undefined;
    var k: usize = 0;
    while (x.op == .index) {
        if (x.src.len != 2) return null;
        const c = x.src[1].intValue() orelse return null;
        idx[k] = @intCast(c);
        k += 1;
        x = x.src[0];
    }
    if (x.op != .reduce or k == 0) return null;
    // the outermost INDEX was found first: reverse into axis order
    std.mem.reverse(usize, idx[0..k]);
    var lane: usize = 0;
    for (idx[0..k], x.shape[0..k]) |i, n| lane = lane * n + i;
    return .{ .red = x, .lane = lane };
}

const c_helpers =
    \\static inline int idiv(int a, int b) { int q = a / b; return (q * b != a && ((a < 0) != (b < 0))) ? q - 1 : q; }
    \\static inline int imod(int a, int b) { return a - idiv(a, b) * b; }
    \\static inline float fmax2(float a, float b) { return a > b ? a : b; }
    \\static inline int imax2(int a, int b) { return a > b ? a : b; }
    \\static inline int f2i(float x) { int i; __builtin_memcpy(&i, &x, 4); return i; }
    \\static inline float i2f(int i) { float x; __builtin_memcpy(&x, &i, 4); return x; }
    \\
;

/// A kernel's body (a CALL's src[0]) as one C function: void kernel(void **b).
fn renderC(g: *Graph, body: *const UOp, w: *std.Io.Writer) std.Io.Writer.Error!void {
    var params: [16]?*const UOp = @splat(null);
    var n: usize = 0;
    for (toposort(g, body, false)) |u| {
        if (u.op != .param) continue;
        params[u.arg.param.slot] = u;
        n = @max(n, u.arg.param.slot + 1);
    }
    try w.writeAll(c_helpers);
    try w.writeAll("void kernel(void **b) {\n");
    for (params[0..n], 0..) |p, i| {
        const ty = CRender.ctype(p.?.arg.param.dtype);
        try w.print("  {s} *p{d} = ({s} *)b[{d}];\n", .{ ty, i, ty, i });
    }
    var r: CRender = .{ .g = g, .w = w, .accs = .init(g.alloc) };
    try r.stmt(body);
    try w.writeAll("}\n");
}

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
        if (m.axis) |a| s[a] = s[a] * m.ndev();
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
        const split = std.mem.concat(g.alloc, usize, &.{ s[0..axis], &.{ n, s[axis] / n }, s[axis + 1 ..] }) catch @panic("out of memory");
        // 2. move the n axis to the front, keeping the others in order
        const perm = g.alloc.alloc(usize, split.len) catch @panic("out of memory");
        perm[0] = axis;
        for (perm[1..], 0..) |*p, i| p.* = if (i < axis) i else i + 1;
        // 3. pop it with the device range
        return g.index(try g.permute(try g.reshape(full, split), perm), &.{sh.dev});
    }

    /// Device i's own program: i for the device range, and every INDEX by a
    /// constant (of a value, not memory) turned into a SHRINK. (tinygrad:
    /// MSELECT, and _apply_shrink substituting the DEVICE range)
    fn select(sh: *Sharder, u: *const UOp, i: usize) Error!*const UOp {
        var map = Subst.init(sh.g.alloc);
        map.put(sh.dev, sh.g.int(@intCast(i))) catch @panic("out of memory");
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
            sizes[j] = 1;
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
        l.* = if (m.axis == null and axis != null) try sh.subview(m.local, axis.?) else m.local;
    }
    return .{ .local = try g.alu(op, locals), .axis = axis, .dev = sh.dev };
}

fn permuteMulti(sh: *Sharder, m: Multi, perm: []const usize) Error!Multi {
    const local = try sh.g.permute(m.local, perm);
    const a = m.axis orelse return .{ .local = local, .axis = null, .dev = sh.dev };
    return .{ .local = local, .axis = std.mem.indexOfScalar(usize, perm, a).?, .dev = sh.dev };
}

fn expandMulti(sh: *Sharder, m: Multi, front: []const usize) Error!Multi {
    const local = try sh.g.expand(m.local, front);
    const a = m.axis orelse return .{ .local = local, .axis = null, .dev = sh.dev };
    return .{ .local = local, .axis = a + front.len, .dev = sh.dev };
}

/// (tinygrad: reshape_multi, and UOp._axis_after)
fn reshapeMulti(sh: *Sharder, m: Multi, new: []const usize) Error!Multi {
    const g = sh.g;
    const a = m.axis orelse return .{ .local = try g.reshape(m.local, new), .axis = null, .dev = sh.dev };
    const old = m.shape(g);
    if (prod(old) != prod(new)) return g.fail("RESHAPE can't change the number of elements");
    const before = prod(old[0..a]); // elements in the axes before the sharded one
    var k = new.len;
    const found = while (k > 0) {
        k -= 1;
        if (prod(new[0..k]) == before) break true;
    } else false;
    if (!found or new[k] % sh.devices() != 0) return g.fail("this reshape moves items between shards");
    const local = g.alloc.dupe(usize, new) catch @panic("out of memory");
    local[k] = new[k] / sh.devices();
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
    if (a < pop) return allreduce(sh, local, op);
    return .{ .local = local, .axis = a - pop, .dev = sh.dev };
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

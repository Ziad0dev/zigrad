//
// zig test flags: -lc
//
// ─── Exercise 256: LOCAL on the CPU: threads ──────────────────────────
//
// 10-411's week 7 runs on the CPU, and its example kernel is a range with
// `axis=LOCAL`. On a CPU, LOCAL means what it means on a GPU: work done
// side by side, by threads, instead of one after another in a loop. Your
// cores are one block of threads.
//
// So the kernel is 253's, with one change. There is no block index (one
// block), and the thread index is a parameter, because a CPU thread is
// just a function call on another core (162):
//
//     void kernel(void **b, int lid) {
//       float *p0 = (float *)b[0]; ...
//       int r3 = (lid / 1) % 8;            each LOCAL range from lid (253)
//       ... the rest of the kernel: loops ...
//     }
//
// and the runtime spawns one thread per lid and joins them all: the join
// is the barrier at the end of the kernel. (tinygrad's CPU backend, at
// 411dd8d, runs every kernel on one thread; 10-411's spec asks for this.)
//
// Which range? The first output range the thread count divides, split with
// top = TRUE: lid becomes the SLOW piece, so each thread gets one solid
// block of rows. On a GPU, 254 measured that this is the wrong way round
// (neighbouring threads should read neighbouring addresses). On a CPU it's
// the right way: each core streams through its own part of memory, and no
// two threads write the same cache line (false sharing, 163).
//
// Reductions need care. A LOCAL split of a REDUCE range would have every
// thread adding into the same accumulator: a race (162). 254's answer was
// shared memory and a barrier inside the kernel. tinygrad has another one
// that works on any device, split_reduceop (tinygrad/schedule/prepare.py):
// when a reduce has few outputs and at least 32768 inputs per output,
// rewrite the GRAPH
//
//     sum over n of x        ->    sum over d of (sum over n/d of x)
//
// with x reshaped to (d, n/d), so the inner sums become a kernel of their
// own with d outputs, and d outputs can be spread over threads. d is the
// largest divisor of n from min(256, 2^22 / outputs) down to 8. The second
// kernel sums d numbers, which is nothing.
//
// YOUR TASK: the thread index, the choice of range, the split of the
// reduce, and running the threads.
//
const std = @import("std");

/// A kernel body (UPCASTs expanded) as C for the CPU, its LOCAL ranges from
/// a thread index: void kernel(void **b, int lid). Returns the thread count.
fn renderCpu(s: *Sched, w: *std.Io.Writer) RenderError!usize {
    const g = s.g;
    var params: [16]?*const UOp = @splat(null);
    var n: usize = 0;
    for (toposort(g, s.ast, false)) |u| {
        if (u.op != .param) continue;
        params[u.arg.param.slot] = u;
        n = @max(n, u.arg.param.slot + 1);
    }
    try w.writeAll(c_helpers);
    try w.writeAll("void kernel(void **b, int lid) {\n");
    for (params[0..n], 0..) |p, i| {
        const ty = CRender.ctype(p.?.arg.param.dtype);
        try w.print("  {s} *p{d} = ({s} *)b[{d}];\n", .{ ty, i, ty, i });
    }
    const rs = s.ranges();
    var threads: usize = 1;
    for (rs, 0..) |r, i| {
        if (s.typeOf(r) != .local) continue;
        threads *= @intCast(r.src[0].intValue().?);
        var after: usize = 1;
        for (rs[i + 1 ..]) |later| {
            if (s.typeOf(later) == .local) after *= @intCast(later.src[0].intValue().?);
        }
        try w.print("  int r{d} = (lid / {d}) % {d};\n", .{ r.arg.int, ⟪after, r.src[0].intValue().?|||???⟫ });
    }
    var k: GpuKernel = .{ .s = s, .r = .{ .g = g, .w = w, .accs = .init(g.alloc) }, .hooks = .{} };
    try k.stmt(s.ast);
    try w.writeAll("}\n");
    return threads;
}

/// Spread a kernel over `threads` threads: the first output range they
/// divide, split LOCAL with top = true. False if no output range will do.
fn threadOpt(s: *Sched, threads: usize) OptError!bool {
    for (s.ranges()) |r| {
        if (⟪s.isReduce(r)|||???⟫) continue; // threads adding into one accumulator: a race
        const n: usize = @intCast(r.src[0].intValue().?);
        if (n % threads != 0) continue;
        _ = try s.shiftTo(r, threads, .local, ⟪true|||???⟫);
        return true;
    }
    return false;
}

/// tinygrad's split_reduceop: how many partial sums d, or null to leave it.
fn splitDivisor(n: usize, outputs: usize) ?usize {
    if (n < 32768) return null;
    var d: usize = @min(256, (1 << 22) / outputs);
    while (d >= 8) : (d -= 1) {
        if (⟪n % d == 0|||???⟫) return d;
    }
    return null;
}

const Split = struct { partial: ?*const UOp, out: *const UOp };

/// reduce(x, op, pop = 1), split in two: x is (n, rest...), reshaped to
/// (d, n/d, rest...); the n/d axis is reduced first, then d. The partial
/// results must get a buffer of their own (tinygrad: .contiguous()), so
/// schedule them as an output too (192's rule 1 realizes every output).
fn splitReduce(g: *Graph, x: *const UOp, op: Op) Error!Split {
    const n = x.shape[0];
    var outputs: usize = 1;
    for (x.shape[1..]) |v| outputs *= v;
    const d = splitDivisor(n, outputs) orelse return .{ .partial = null, .out = try g.reduce(x, op, 1) };
    const shape = std.mem.concat(g.alloc, usize, &.{ &.{ d, n / d }, x.shape[1..] }) catch @panic("out of memory");
    const perm = g.alloc.alloc(usize, shape.len) catch @panic("out of memory");
    for (perm, 0..) |*p, i| p.* = i;
    perm[0] = 1;
    perm[1] = 0;
    // (n/d, d, rest...): the first reduce pops n/d, leaving d partial results
    const partial = try g.reduce(try g.permute(try g.reshape(x, shape), perm), op, 1);
    return .{ .partial = partial, .out = ⟪try g.reduce(partial, op, 1)|||???⟫ };
}

const CpuKernelFn = *const fn ([*]const ?*anyopaque, c_int) callconv(.c) void;

fn callKernel(f: CpuKernelFn, b: [*]const ?*anyopaque, lid: c_int) void {
    f(b, lid);
}

/// Run kernel(b, lid) for every lid, each on its own thread (162), and wait.
fn runThreads(f: CpuKernelFn, b: [*]const ?*anyopaque, threads: usize) !void {
    if (threads == 1) return f(b, 0); // no thread to spawn: just call it
    var pool: [256]std.Thread = undefined;
    if (threads > pool.len) return error.TooManyThreads;
    var started: usize = 0;
    errdefer for (pool[0..started]) |th| th.join();
    for (0..threads) |lid| {
        pool[lid] = ⟪try std.Thread.spawn(.{}, callKernel, .{ f, b, @as(c_int, @intCast(lid)) })|||???⟫;
        started += 1;
    }
    for (pool[0..threads]) |th| ⟪th.join()|||???⟫; // the barrier at the end of the kernel
}

/// zig cc a kernel to a shared library, and find it.
fn compileCpu(g: *Graph, src: []const u8, tmp: *std.testing.TmpDir, name: []const u8) !struct { lib: std.DynLib, f: CpuKernelFn } {
    const io = std.testing.io;
    const c_name = try std.fmt.allocPrint(g.alloc, "{s}.c", .{name});
    try tmp.dir.writeFile(io, .{ .sub_path = c_name, .data = src });
    var dir_buf: [4096]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    const c_path = try std.fs.path.join(g.alloc, &.{ dir, c_name });
    const so_path = try std.fs.path.join(g.alloc, &.{ dir, try std.fmt.allocPrint(g.alloc, "{s}.so", .{name}) });
    const result = try std.process.run(g.alloc, io, .{ .argv = &.{ "zig", "cc", "-O3", "-march=native", "-shared", "-fPIC", "-nostdlib", c_path, "-o", so_path } });
    if (result.term != .exited or result.term.exited != 0) {
        std.debug.print("zig cc failed:\n{s}\n{s}\n", .{ result.stderr, src });
        return error.CompileFailed;
    }
    var lib = try std.DynLib.open(so_path);
    errdefer lib.close();
    return .{ .lib = lib, .f = lib.lookup(CpuKernelFn, "kernel") orelse return error.KernelNotFound };
}

const t = std.testing;

fn gemm(g: *Graph, a_buf: *const UOp, b_buf: *const UOp, n: usize) !*const UOp {
    const a = try g.reshape(a_buf, &.{ n, n });
    const b = try g.reshape(b_buf, &.{ n, n });
    const a3 = try g.permute(try g.expand(try g.permute(a, &.{ 1, 0 }), &.{n}), &.{ 1, 2, 0 });
    const b3 = try g.permute(try g.expand(b, &.{n}), &.{ 1, 0, 2 });
    return g.reduce(try g.mul(a3, b3), .add, 1);
}

test "the threads take the rows, a solid block each" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const sch = try schedule(&g, &.{try gemm(&g, g.buffer(0, .f32, 32 * 32), g.buffer(1, .f32, 32 * 32), 32)});
    var s = Sched.init(&g, sch.calls[0].src[0]);
    try t.expect(try threadOpt(&s, 8));
    const rs = s.ranges(); // i (now 4), j, k, and the thread range
    try t.expectEqual(.local, s.typeOf(rs[3]));
    try t.expectEqual(8, rs[3].src[0].intValue().?);
    try t.expectEqual(4, rs[0].src[0].intValue().?);
    var out: std.Io.Writer.Allocating = .init(g.alloc);
    try t.expectEqual(8, try renderCpu(&s, &out.writer));
    const c = out.written();
    try t.expect(std.mem.indexOf(u8, c, "void kernel(void **b, int lid) {\n") != null);
    try t.expect(std.mem.indexOf(u8, c, "  int r3 = (lid / 1) % 8;\n") != null);
    // thread lid owns rows lid * 4 .. lid * 4 + 3: the thread range is the slow piece
    try t.expect(std.mem.indexOf(u8, c, "p0[((((r3 * 4) + r0) * 32) + r1)]") != null);
    try t.expectEqual(3, std.mem.count(u8, c, "for (")); // i, j and k are still loops
    // 12 threads don't divide 32 rows, but do divide... nothing here: refused
    var s2 = Sched.init(&g, sch.calls[0].src[0]);
    try t.expect(!try threadOpt(&s2, 12));
    // a whole-array sum has no output range at all
    const sum = try schedule(&g, &.{try g.reduce(g.buffer(2, .f32, 1024), .add, 1)});
    var s3 = Sched.init(&g, sum.calls[0].src[0]);
    try t.expect(!try threadOpt(&s3, 2));
    // two thread ranges: lid splits row-major, the later one fastest
    var s4 = Sched.init(&g, sch.calls[0].src[0]);
    _ = try s4.shiftTo(s4.ranges()[0], 2, .local, true);
    _ = try s4.shiftTo(s4.ranges()[1], 4, .local, true);
    var out4: std.Io.Writer.Allocating = .init(g.alloc);
    try t.expectEqual(8, try renderCpu(&s4, &out4.writer));
    try t.expect(std.mem.indexOf(u8, out4.written(), "  int r3 = (lid / 4) % 2;\n  int r4 = (lid / 1) % 4;\n") != null);
}

test "split_reduceop's divisor" {
    try t.expectEqual(256, splitDivisor(1 << 20, 1).?);
    try t.expectEqual(null, splitDivisor(32767, 1)); // too small to bother
    try t.expectEqual(256, splitDivisor(32768, 1).?); // just big enough
    try t.expectEqual(255, splitDivisor(255 * 1000, 1).?);
    try t.expectEqual(64, splitDivisor(1 << 15, 1 << 16).?); // 2^22 / 2^16 outputs caps it at 64
    try t.expectEqual(null, splitDivisor(32771, 1)); // a prime: no divisor from 256 down to 8
    try t.expectEqual(8, splitDivisor(8 * 4099, 1).?); // 4099 is prime: 8 is the only choice
}

test "the split reduce: two kernels, the same sums" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const n = 1 << 15;
    // three column sums of an (n, 3) array, the leading-axis way
    const x = try g.reshape(g.buffer(0, .f32, n * 3), &.{ n, 3 });
    const sp = try splitReduce(&g, x, .add);
    const y = sp.out;
    try t.expectEqualSlices(usize, &.{3}, y.shape);
    try t.expectEqualSlices(usize, &.{ 256, 3 }, sp.partial.?.shape);
    const sch = try schedule(&g, &.{ sp.partial.?, y });
    try t.expectEqual(2, sch.calls.len);
    var it = Interp.init(&g);
    for (it.storage(x.src[0]), 0..) |*v, i| v.* = @floatFromInt(@as(i64, @intCast(i % 13)) - 6);
    const got = try it.eval(y);
    var want = [3]f64{ 0, 0, 0 };
    for (0..n) |i| for (0..3) |c| {
        want[c] += @floatFromInt(@as(i64, @intCast((i * 3 + c) % 13)) - 6);
    };
    try t.expectEqualSlices(f64, &want, got.data);
    // the first kernel has 256 x 3 outputs, each summing 128 numbers: threadable
    var s = Sched.init(&g, sch.calls[0].src[0]);
    var outputs: usize = 1;
    for (s.ranges()) |r| {
        if (!s.isReduce(r)) outputs *= @intCast(r.src[0].intValue().?);
    }
    try t.expectEqual(256 * 3, outputs);
    try t.expect(try threadOpt(&s, 16));
    // max splits the same way
    const m = try splitReduce(&g, x, .max);
    it = Interp.init(&g);
    for (it.storage(x.src[0]), 0..) |*v, i| v.* = @floatFromInt((i * 7919) % 10007);
    var mx = [3]f64{ 0, 0, 0 };
    for (0..n) |i| for (0..3) |c| {
        mx[c] = @max(mx[c], @as(f64, @floatFromInt(((i * 3 + c) * 7919) % 10007)));
    };
    try t.expectEqualSlices(f64, &mx, (try it.eval(m.out)).data);
    // small reduces aren't split
    const small = try splitReduce(&g, try g.reshape(g.buffer(1, .f32, 300), &.{ 100, 3 }), .add);
    try t.expectEqual(null, small.partial);
    try t.expectEqual(.reduce, small.out.op);
    try t.expectEqual(1, (try schedule(&g, &.{small.out})).calls.len);
}

/// Run one CALL on the CPU with `threads` threads (1: no LOCAL at all), the best of 5.
fn timed(g: *Graph, call: *const UOp, arrays: *std.AutoHashMap(*const UOp, []f32), threads: usize, up: [2]usize) !f64 {
    var s = Sched.init(g, call.src[0]);
    if (threads > 1) try t.expect(try threadOpt(&s, threads));
    if (up[0] > 1) _ = try s.shiftTo(s.ranges()[0], up[0], .upcast, false);
    if (up[1] > 1) _ = try s.shiftTo(s.ranges()[1], up[1], .upcast, false);
    s.ast = try expandAll(&s);
    var src: std.Io.Writer.Allocating = .init(g.alloc);
    try t.expectEqual(threads, try renderCpu(&s, &src.writer));
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var k = try compileCpu(g, src.written(), &tmp, "k");
    defer k.lib.close();
    var ptrs: [16]?*anyopaque = undefined;
    for (call.src[1..], 0..) |arg, j| {
        var buf = arg;
        while (buf.op == .after) buf = buf.src[0];
        const gop = try arrays.getOrPut(buf);
        if (!gop.found_existing) {
            gop.value_ptr.* = try g.alloc.alloc(f32, prod(buf.shape));
            @memset(gop.value_ptr.*, 0);
        }
        ptrs[j] = gop.value_ptr.*.ptr;
    }
    var best: f64 = std.math.inf(f64);
    for (0..5) |_| {
        const t0 = std.Io.Timestamp.now(t.io, .awake);
        try runThreads(k.f, &ptrs, threads);
        best = @min(best, @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(t.io, .awake)).nanoseconds)) * 1e-9);
    }
    return best;
}

test "on your CPU: one thread, then all of them" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    // as many threads as cores, rounded down to a power of two (to divide the sizes)
    var threads: usize = 1;
    while (threads * 2 <= @min(try std.Thread.getCpuCount(), 64)) threads *= 2;
    var arrays = std.AutoHashMap(*const UOp, []f32).init(g.alloc);
    var prng = std.Random.DefaultPrng.init(5);

    // a 512x512 matmul with 197's register blocks (i 4, j 8)
    const n = 512;
    const a = g.buffer(0, .f32, n * n);
    const b = g.buffer(1, .f32, n * n);
    const c = try gemm(&g, a, b, n);
    const mm = try schedule(&g, &.{c});
    try arrays.put(a, try g.alloc.alloc(f32, n * n));
    try arrays.put(b, try g.alloc.alloc(f32, n * n));
    for (arrays.get(a).?, arrays.get(b).?) |*x, *y| {
        x.* = @floatFromInt(prng.random().intRangeAtMost(i32, -2, 2));
        y.* = @floatFromInt(prng.random().intRangeAtMost(i32, -2, 2));
    }
    const flops = 2.0 * @as(f64, n) * n * n;
    std.debug.print("\non your CPU, with {d} threads:\n", .{threads});
    var mm_secs: [2]f64 = undefined;
    for ([_]usize{ 1, threads }, &mm_secs) |th, *secs| {
        secs.* = try timed(&g, mm.calls[0], &arrays, th, .{ 4, 8 });
        const out = arrays.get(mm.lower.filled.get(c).?.src[0]).?;
        var r = std.Random.DefaultPrng.init(9);
        for (0..64) |_| {
            const i = r.random().uintLessThan(usize, n);
            const j = r.random().uintLessThan(usize, n);
            var want: f32 = 0;
            for (0..n) |k| want += arrays.get(a).?[i * n + k] * arrays.get(b).?[k * n + j];
            try t.expectEqual(want, out[i * n + j]); // small integers: exact
        }
        std.debug.print("  {d}x{d} matmul, {d:>2} thread(s): {d:>8.3} ms  {d:>7.2} GFLOPS\n", .{ n, n, th, secs.* * 1e3, flops / secs.* * 1e-9 });
    }

    // a sum of 2^24 numbers: one kernel on one thread, or split and threaded
    const len = 1 << 24;
    const x = g.buffer(2, .f32, len);
    const data = try g.alloc.alloc(f32, len);
    for (data) |*v| v.* = @floatFromInt(prng.random().intRangeAtMost(i32, -3, 3));
    try arrays.put(x, data);
    var want: f64 = 0;
    for (data) |v| want += v;
    const whole = try g.reduce(x, .add, 1);
    const one = try schedule(&g, &.{whole});
    const t1 = try timed(&g, one.calls[0], &arrays, 1, .{ 1, 1 });
    try t.expectEqual(@as(f32, @floatCast(want)), arrays.get(one.lower.filled.get(whole).?.src[0]).?[0]);
    const sp = try splitReduce(&g, x, .add);
    const split = sp.out;
    const two = try schedule(&g, &.{ sp.partial.?, split });
    try t.expectEqual(2, two.calls.len);
    const t2 = try timed(&g, two.calls[0], &arrays, threads, .{ 1, 1 }) + try timed(&g, two.calls[1], &arrays, 1, .{ 1, 1 });
    try t.expectEqual(@as(f32, @floatCast(want)), arrays.get(two.lower.filled.get(split).?.src[0]).?[0]);
    const gb: f64 = @floatFromInt(len * 4);
    std.debug.print("  sum of 2^24, 1 kernel, 1 thread:      {d:>8.3} ms  {d:>7.2} GB/s\n", .{ t1 * 1e3, gb / t1 * 1e-9 });
    std.debug.print("  split, {d:>2} threads + 1 tiny kernel: {d:>8.3} ms  {d:>7.2} GB/s\n", .{ threads, t2 * 1e3, gb / t2 * 1e-9 });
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

//@include shift_to

//@include expander

//@include cuda

//@include gpu_kernel

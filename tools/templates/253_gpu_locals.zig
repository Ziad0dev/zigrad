//
// zig test flags: -lc
//
// ─── Exercise 253: LOCAL: the compiler picks the block ────────────────
//
// Part VIII, the rest of 10-411: memory hierarchies (week 7) and GPUs
// (week 8). Part VI wrote fast GPU kernels by hand. This chapter makes
// your compiler write them: the same tiles, barriers, threads and tensor
// cores, decided by the compiler from the tensor graph.
//
// 208 put your compiler's kernels on the GPU with one thread per output
// and blocks of 256 threads, chosen by the runtime. The compiler had no
// say in WHICH threads share a block. That choice is the first rung of the
// memory hierarchy (151, 202):
//
//     registers      per thread
//     shared / L1    per block: one SM, a few hundred KB, ~20x DRAM's speed
//     L2             the whole GPU
//     DRAM           what 202 measured: your GPU's bandwidth
//
// Threads of one block run on the same SM and share its L1. So if
// neighbouring threads read the SAME address, only the first read goes to
// DRAM. A matmul C[i, j] = sum over k of A[i, k] B[k, j]:
//
//     A doesn't depend on j      threads along j all read A[i, k]
//     B doesn't depend on i      threads along i all read B[k, j]
//
// Make a block of 16 j's by 8 i's, and per k it needs 8 values of A and
// 16 of B from DRAM, not 128 of each. tinygrad calls such an axis, one
// some buffer doesn't depend on, an "expand axis", and its hand-coded
// heuristic makes expand axes LOCAL first (local_axis_ranking, in
// tinygrad/codegen/opt/heuristic.py):
//
//   * every output range is GLOBAL to begin with (convert_loop_to_global,
//     tinygrad/codegen/opt/postrange.py); reduce ranges stay loops;
//   * rank the global axes: expand axes first; among equals, the LATER
//     axis first (sorted by (-is_expand, -axis));
//   * for each, in that order, the local size is the first of
//     [32 (axis 0 only), 16, 8, 4, 3, 2] that divides the axis and keeps
//     the block at most 128 threads;
//   * at most 3 local axes; split them, in axis order, with
//     Opt(OptOps.SPLIT, axis, (size, AxisType.LOCAL)) (196's shiftTo).
//
// The kernel then knows two numbers about itself: its block (bid) and its
// thread in the block (lid). Each GLOBAL range comes from bid and each
// LOCAL range from lid, with 208's row-major DIV and MOD, once for each:
//
//     r = (bid / product of the LATER global sizes) % size     GLOBAL
//     r = (lid / product of the LATER local sizes) % size      LOCAL
//
// The last local range changes fastest, so neighbouring threads get
// neighbouring j's: coalesced (202). And there's no `if (gid >= n)` guard
// any more: blocks = product of the global sizes, threads = product of the
// local sizes, exactly, so every thread has a real element. (A block holds
// at most 1024 threads: more is a launch error, so the compiler checks.)
//
// UPCAST (197) still works on top: register blocking inside each thread.
// Split i into LOCAL 16 first, then the rest into UPCAST 4, and the thread
// owns rows i0*64 + u*16 + l: 204's "blocked" layout, from two shiftTo's.
//
// YOUR TASK: the expand-axis test, the ranking and the size rule in
// localOpts(), where each hardware range comes from, and leaving them out
// of the loops.
//
const std = @import("std");

//@export gpu_kernel
const RenderError = std.Io.Writer.Error || OptError;

/// tinygrad's convert_loop_to_global: on a GPU every output range is GLOBAL.
fn toGlobal(s: *Sched) void {
    for (s.ast.src) |end| {
        if (end.op != .end) continue;
        for (end.src[1..]) |r| s.types.put(r.arg.int, .global) catch @panic("out of memory");
    }
}

/// The kernel's loads: INDEXes of a PARAM that aren't a STORE's target.
fn loadsOf(s: *Sched) []const *const UOp {
    var targets = std.AutoHashMap(*const UOp, void).init(s.g.alloc);
    for (toposort(s.g, s.ast, false)) |u| {
        if (u.op == .store) targets.put(u.src[0], {}) catch @panic("out of memory");
    }
    var out: std.ArrayList(*const UOp) = .empty;
    for (toposort(s.g, s.ast, false)) |u| {
        if (u.op == .index and u.src[0].op == .param and !targets.contains(u)) out.append(s.g.alloc, u) catch @panic("out of memory");
    }
    return out.items;
}

/// An expand axis: some load doesn't depend on r, so threads along r share it.
fn isExpandAxis(s: *Sched, r: *const UOp) bool {
    for (loadsOf(s)) |ld| {
        if (⟪!dependsOn(s.g, ld.src[1], r)|||???⟫) return true;
    }
    return false;
}

const LocalOpt = struct { range: *const UOp, size: usize };

/// tinygrad's choice of LOCAL axes (heuristic.py, local_axis_ranking).
fn localOpts(s: *Sched) []const LocalOpt {
    const g = s.g;
    const Ranked = struct { expand: bool, axis: usize, r: *const UOp };
    var ranked: std.ArrayList(Ranked) = .empty;
    for (s.ranges(), 0..) |r, axis| {
        if (s.typeOf(r) != .global) continue;
        ranked.append(g.alloc, .{ .expand = isExpandAxis(s, r), .axis = axis, .r = r }) catch @panic("out of memory");
    }
    std.mem.sort(Ranked, ranked.items, {}, struct {
        fn first(_: void, a: Ranked, b: Ranked) bool {
            if (a.expand != b.expand) return ⟪a.expand|||???⟫;
            return ⟪a.axis > b.axis|||???⟫;
        }
    }.first);
    var out: std.ArrayList(LocalOpt) = .empty;
    var block: usize = 1;
    for (ranked.items) |x| {
        const n: usize = @intCast(x.r.src[0].intValue().?);
        const choices: []const usize = if (x.axis == 0) &.{ 32, 16, 8, 4, 3, 2 } else &.{ 16, 8, 4, 3, 2 };
        for (choices) |sz| {
            if (⟪n % sz == 0 and block * sz <= 128|||???⟫) {
                out.append(g.alloc, .{ .range = x.r, .size = sz }) catch @panic("out of memory");
                block *= sz;
                break;
            }
        }
    }
    const kept = out.items[0..@min(3, out.items.len)];
    std.mem.sort(LocalOpt, kept, {}, struct {
        fn lt(_: void, a: LocalOpt, b: LocalOpt) bool {
            return a.range.arg.int < b.range.arg.int;
        }
    }.lt);
    return kept;
}

fn isHw(s: *const Sched, r: *const UOp) bool {
    const ty = s.types.get(r.arg.int) orelse .weak;
    return ty == .global or ty == .local;
}

/// Where later exercises plug in: a reduce rendered their way (true if
/// they did it), and a condition written before a store (true if they did).
const Hooks = struct {
    reduce: ?*const fn (k: *GpuKernel, red: *const UOp) RenderError!bool = null,
    guard: ?*const fn (k: *GpuKernel, store: *const UOp) RenderError!bool = null,
};

/// A kernel being rendered for the GPU: 195's CRender for the expressions,
/// plus the hooks.
const GpuKernel = struct {
    s: *Sched,
    r: CRender,
    hooks: Hooks,
    smem: usize = 0, // bytes of shared memory declared so far
    tmp: usize = 0, //  names for shared buffers: s0, s1, ...

    /// Render each REDUCE that `u` uses, before the statement that uses it:
    /// the hook's way if it wants it, else 195's.
    fn hoist(k: *GpuKernel, u: *const UOp) RenderError!void {
        if (u.op == .reduce) {
            if (k.r.accs.contains(u)) return;
            if (k.hooks.reduce) |h| if (try h(k, u)) return;
            return k.r.reduceStmt(u);
        }
        for (u.src) |x| try k.hoist(x);
    }

    fn stmt(k: *GpuKernel, u: *const UOp) RenderError!void {
        switch (u.op) {
            .end => {
                var loops: usize = 0;
                for (u.src[1..]) |rng| {
                    if (⟪isHw(k.s, rng)|||???⟫) continue; // the hardware runs these: no loop
                    try k.r.openLoop(rng);
                    loops += 1;
                }
                try k.stmt(u.src[0]);
                for (0..loops) |_| try k.r.closeLoop();
            },
            .store => {
                try k.hoist(u.src[1]);
                try k.r.indent();
                if (k.hooks.guard) |h| _ = try h(k, u);
                try k.r.expr(u.src[0]);
                try k.r.w.writeAll(" = ");
                try k.r.expr(u.src[1]);
                try k.r.w.writeAll(";\n");
            },
            .sink => for (u.src) |x| try k.stmt(x),
            else => unreachable,
        }
    }
};

/// The launch a kernel needs: blocks of threads, both 1-D.
const GpuDims = struct { blocks: usize, threads: usize };

/// A kernel body (UPCASTs already expanded, 197) as CUDA C, with its GLOBAL
/// ranges from the block index and its LOCAL ranges from the thread index.
fn renderGpu(s: *Sched, w: *std.Io.Writer, hooks: Hooks) RenderError!GpuDims {
    const g = s.g;
    var params: [16]?*const UOp = @splat(null);
    var n: usize = 0;
    for (toposort(g, s.ast, false)) |u| {
        if (u.op != .param) continue;
        params[u.arg.param.slot] = u;
        n = @max(n, u.arg.param.slot + 1);
    }
    var dims: GpuDims = .{ .blocks = 1, .threads = 1 };
    const rs = s.ranges();
    for (rs) |r| {
        const size: usize = @intCast(r.src[0].intValue().?);
        switch (s.typeOf(r)) {
            .global => dims.blocks *= size,
            .local => dims.threads *= size,
            else => {},
        }
    }
    try s.check(⟪dims.threads <= 1024|||???⟫, "too many threads in a block");
    try w.writeAll(c_helpers);
    try w.writeAll("KERNEL void kernel(");
    for (params[0..n], 0..) |p, i| {
        try w.print("{s}{s} *p{d}", .{ if (i > 0) ", " else "", CRender.ctype(p.?.arg.param.dtype), i });
    }
    try w.writeAll(") {\n  int bid = blockIdx_x, lid = threadIdx_x;\n");
    for (rs, 0..) |r, i| {
        const ty = s.typeOf(r);
        if (ty != .global and ty != .local) continue;
        var after: usize = 1; // the sizes of the later ranges of the same kind
        for (rs[i + 1 ..]) |later| {
            if (s.typeOf(later) == ty) after *= @intCast(later.src[0].intValue().?);
        }
        const hw = ⟪if (ty == .global) "bid" else "lid"|||???⟫;
        try w.print("  int r{d} = ({s} / {d}) % {d};\n", .{ r.arg.int, hw, after, r.src[0].intValue().? });
    }
    var k: GpuKernel = .{ .s = s, .r = .{ .g = g, .w = w, .accs = .init(g.alloc) }, .hooks = hooks };
    try k.stmt(s.ast);
    try w.writeAll("}\n");
    return dims;
}

/// Buffers in GPU memory, and kernels compiled for it, for a schedule's CALLs.
const GpuRun = struct {
    g: *Graph,
    gpu: *Gpu,
    mem: std.AutoHashMap(*const UOp, u64),

    fn init(g: *Graph, gpu: *Gpu) GpuRun {
        return .{ .g = g, .gpu = gpu, .mem = .init(g.alloc) };
    }

    fn deinit(rn: *GpuRun) void {
        var it = rn.mem.valueIterator();
        while (it.next()) |p| rn.gpu.free(p.*);
    }

    /// The device address of a BUFFER (or of what an AFTER waits on): zeros, the first time.
    fn address(rn: *GpuRun, u: *const UOp) !u64 {
        var buf = u;
        while (buf.op == .after) buf = buf.src[0];
        if (rn.mem.get(buf)) |p| return p;
        const bytes = prod(buf.shape) * 4;
        const p = try rn.gpu.alloc(bytes);
        try rn.gpu.cu.check(rn.gpu.cu.cuMemsetD8_v2(p, 0, bytes));
        try rn.mem.put(buf, p);
        return p;
    }

    const Kernel = struct {
        f: ?*anyopaque,
        dims: GpuDims,
        ptrs: [16]u64,
        n: usize,
        source: []const u8,

        fn args(kn: *Kernel, out: *[16]?*anyopaque) []const ?*anyopaque {
            for (0..kn.n) |j| out[j] = @ptrCast(&kn.ptrs[j]);
            return out[0..kn.n];
        }
    };

    /// Compile a CALL whose body the scheduler `s` has optimized (and expanded).
    fn prepare(rn: *GpuRun, call: *const UOp, s: *Sched, hooks: Hooks) !Kernel {
        var src: std.Io.Writer.Allocating = .init(rn.g.alloc);
        const dims = try renderGpu(s, &src.writer, hooks);
        const ptx = try compilePtx(rn.g.alloc, src.written(), "sm_80");
        var kn: Kernel = .{ .f = try rn.gpu.function(ptx, "kernel"), .dims = dims, .ptrs = undefined, .n = call.src.len - 1, .source = src.written() };
        for (call.src[1..], 0..) |arg, j| kn.ptrs[j] = try rn.address(arg);
        return kn;
    }

    fn launch(rn: *GpuRun, kn: *Kernel) !void {
        var buf: [16]?*anyopaque = undefined;
        try rn.gpu.launch(kn.f, .{ @intCast(kn.dims.blocks), 1, 1 }, .{ @intCast(kn.dims.threads), 1, 1 }, 0, kn.args(&buf));
    }

    /// The best of `runs`, in seconds, timed by the GPU (201).
    fn time(rn: *GpuRun, kn: *Kernel, runs: usize) !f64 {
        var buf: [16]?*anyopaque = undefined;
        return rn.gpu.time(runs, kn.f, .{ @intCast(kn.dims.blocks), 1, 1 }, .{ @intCast(kn.dims.threads), 1, 1 }, 0, kn.args(&buf));
    }
};
//@end

const t = std.testing;

fn gemm(g: *Graph, a_buf: *const UOp, b_buf: *const UOp, n: usize) !*const UOp {
    const a = try g.reshape(a_buf, &.{ n, n });
    const b = try g.reshape(b_buf, &.{ n, n });
    const a3 = try g.permute(try g.expand(try g.permute(a, &.{ 1, 0 }), &.{n}), &.{ 1, 2, 0 });
    const b3 = try g.permute(try g.expand(b, &.{n}), &.{ 1, 0, 2 });
    return g.reduce(try g.mul(a3, b3), .add, 1);
}

/// The sizes tinygrad's heuristic picks, by range slot.
fn chosen(s: *Sched) ![]const [2]i64 {
    var out: std.ArrayList([2]i64) = .empty;
    for (localOpts(s)) |o| try out.append(s.g.alloc, .{ o.range.arg.int, @intCast(o.size) });
    return out.items;
}

test "output ranges are GLOBAL, the reduce stays a loop" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const sch = try schedule(&g, &.{try gemm(&g, g.buffer(0, .f32, 64), g.buffer(1, .f32, 64), 8)});
    var s = Sched.init(&g, sch.calls[0].src[0]);
    toGlobal(&s);
    const rs = s.ranges();
    try t.expectEqual(.global, s.typeOf(rs[0]));
    try t.expectEqual(.global, s.typeOf(rs[1]));
    try t.expectEqual(.weak, s.typeOf(rs[2]));
    // in a matmul, i and j are both expand axes: A doesn't read j, B doesn't read i
    try t.expect(isExpandAxis(&s, rs[0]) and isExpandAxis(&s, rs[1]));
    // and nothing is loaded the same for every k
    try t.expect(!isExpandAxis(&s, rs[2]));
}

test "tinygrad's choice of block" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    // a matmul: both axes expand, so the LATER one first: j gets 16, then i gets 8 (16 * 16 > 128)
    {
        const sch = try schedule(&g, &.{try gemm(&g, g.buffer(0, .f32, 64 * 64), g.buffer(1, .f32, 64 * 64), 64)});
        var s = Sched.init(&g, sch.calls[0].src[0]);
        toGlobal(&s);
        try t.expectEqualSlices([2]i64, &.{ .{ 0, 8 }, .{ 1, 16 } }, try chosen(&s));
    }
    // x + y with y broadcast down the rows: only axis 0 is an expand axis, so it
    // goes first, and as axis 0 it may take 32. That leaves 128 / 32 = 4 for j.
    {
        const x = try g.reshape(g.buffer(2, .f32, 64 * 64), &.{ 64, 64 });
        const y = try g.expand(g.buffer(3, .f32, 64), &.{64});
        const sch = try schedule(&g, &.{try g.add(x, y)});
        var s = Sched.init(&g, sch.calls[0].src[0]);
        toGlobal(&s);
        try t.expect(isExpandAxis(&s, s.ranges()[0]) and !isExpandAxis(&s, s.ranges()[1]));
        try t.expectEqualSlices([2]i64, &.{ .{ 0, 32 }, .{ 1, 4 } }, try chosen(&s));
    }
    // no expand axes at all: the later axis still goes first; sizes must divide
    {
        const x = g.buffer(4, .f32, 6 * 40);
        const sch = try schedule(&g, &.{try g.add(try g.reshape(x, &.{ 6, 40 }), try g.expand(g.float(1), &.{ 6, 40 }))});
        var s = Sched.init(&g, sch.calls[0].src[0]);
        toGlobal(&s);
        try t.expect(!isExpandAxis(&s, s.ranges()[0]) and !isExpandAxis(&s, s.ranges()[1]));
        // j (40): 16 doesn't divide, 8 does. i (6): 32, 16 and 8 don't divide, 4 doesn't, 3 does
        try t.expectEqualSlices([2]i64, &.{ .{ 0, 3 }, .{ 1, 8 } }, try chosen(&s));
    }
    // four output axes: only the first 3 in the ranking may be local
    {
        const x = g.buffer(5, .f32, 16);
        const sch = try schedule(&g, &.{try g.add(try g.reshape(x, &.{ 2, 2, 2, 2 }), try g.expand(g.float(1), &.{ 2, 2, 2, 2 }))});
        var s = Sched.init(&g, sch.calls[0].src[0]);
        toGlobal(&s);
        try t.expectEqualSlices([2]i64, &.{ .{ 1, 2 }, .{ 2, 2 }, .{ 3, 2 } }, try chosen(&s));
    }
    // a prime size gets no local at all: j (7) has none; i (8) takes 8, as 32 and 16 don't divide it
    {
        const x = g.buffer(6, .f32, 7 * 8);
        const sch = try schedule(&g, &.{try g.add(try g.reshape(x, &.{ 8, 7 }), try g.expand(g.float(1), &.{ 8, 7 }))});
        var s = Sched.init(&g, sch.calls[0].src[0]);
        toGlobal(&s);
        try t.expectEqualSlices([2]i64, &.{.{ 0, 8 }}, try chosen(&s));
    }
}

/// gemm with tinygrad's locals, then (optionally) 204's 4x4 register blocks.
const Mode = enum { none, locals, blocked };

fn optimizedGemm(g: *Graph, call: *const UOp, mode: Mode) !Sched {
    var s = Sched.init(g, call.src[0]);
    toGlobal(&s);
    switch (mode) {
        .none => {},
        .locals => for (localOpts(&s)) |o| {
            _ = try s.shiftTo(o.range, o.size, .local, false);
        },
        .blocked => {
            // i = (i' * 4 + u) * 16 + l: a thread owns rows l, l + 16, l + 32, l + 48 of
            // its block's 64, like 204. The same for j.
            const rs = s.ranges();
            const i = try s.shiftTo(rs[0], 16, .local, false);
            const j = try s.shiftTo(rs[1], 16, .local, false);
            _ = try s.shiftTo(i.old, 4, .upcast, false);
            _ = try s.shiftTo(j.old, 4, .upcast, false);
        },
    }
    s.ast = try expandAll(&s);
    return s;
}

test "the rendered kernel: where each range comes from" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const sch = try schedule(&g, &.{try gemm(&g, g.buffer(0, .f32, 64 * 64), g.buffer(1, .f32, 64 * 64), 64)});
    var s = try optimizedGemm(&g, sch.calls[0], .locals);
    var out: std.Io.Writer.Allocating = .init(g.alloc);
    const dims = try renderGpu(&s, &out.writer, .{});
    try t.expectEqual(GpuDims{ .blocks = 8 * 4, .threads = 8 * 16 }, dims);
    const c = out.written();
    // i = r0 * 8 + r3 and j = r1 * 16 + r4: r0, r1 from the block, r3, r4 from the thread
    try t.expect(std.mem.indexOf(u8, c, "  int r0 = (bid / 4) % 8;\n") != null);
    try t.expect(std.mem.indexOf(u8, c, "  int r1 = (bid / 1) % 4;\n") != null);
    try t.expect(std.mem.indexOf(u8, c, "  int r3 = (lid / 16) % 8;\n") != null);
    try t.expect(std.mem.indexOf(u8, c, "  int r4 = (lid / 1) % 16;\n") != null);
    // the reduce is the only loop
    try t.expectEqual(1, std.mem.count(u8, c, "for ("));
    try t.expect(std.mem.indexOf(u8, c, "for (int r2 = 0; r2 < 64; r2++)") != null);
    // a block of more than 1024 threads can't launch
    var big = Sched.init(&g, sch.calls[0].src[0]);
    toGlobal(&big);
    _ = try big.shiftTo(big.ranges()[0], 32, .local, false);
    _ = try big.shiftTo(big.ranges()[1], 64, .local, false);
    var sink: std.Io.Writer.Allocating = .init(g.alloc);
    try t.expectError(error.KernelOpt, renderGpu(&big, &sink.writer, .{}));
    try t.expectEqualStrings("too many threads in a block", big.why);
    // exactly 1024 is fine
    var full = Sched.init(&g, sch.calls[0].src[0]);
    toGlobal(&full);
    _ = try full.shiftTo(full.ranges()[0], 16, .local, false);
    _ = try full.shiftTo(full.ranges()[1], 64, .local, false);
    try t.expectEqual(1024, (try renderGpu(&full, &sink.writer, .{})).threads);
    // and one more is not: a block of 1025 (25 * 41)
    const x = g.buffer(2, .f32, 1025);
    const sch2 = try schedule(&g, &.{try g.add(x, try g.expand(g.float(1), &.{1025}))});
    var odd = Sched.init(&g, sch2.calls[0].src[0]);
    toGlobal(&odd);
    _ = try odd.shiftTo(odd.ranges()[0], 1025, .local, false);
    try t.expectError(error.KernelOpt, renderGpu(&odd, &sink.writer, .{}));
}

// The GPU, emulated on the CPU: every block, every thread, one at a time.
// Kernels without barriers (this exercise's) run correctly this way, so
// the tests can check the rendered C even where there's no GPU.
const cpu_gpu =
    \\#define KERNEL static
    \\static int blockIdx_x, threadIdx_x;
    \\
;

fn emulate(g: *Graph, s: *Sched, call: *const UOp, data: []const []f32) !void {
    const io = t.io;
    var src: std.Io.Writer.Allocating = .init(g.alloc);
    try src.writer.writeAll(cpu_gpu);
    const dims = try renderGpu(s, &src.writer, .{});
    try src.writer.print("void run(void **b) {{\n  for (blockIdx_x = 0; blockIdx_x < {d}; blockIdx_x++)\n    for (threadIdx_x = 0; threadIdx_x < {d}; threadIdx_x++)\n      kernel(", .{ dims.blocks, dims.threads });
    for (0..call.src.len - 1) |j| try src.writer.print("{s}b[{d}]", .{ if (j > 0) ", " else "", j });
    try src.writer.writeAll(");\n}\n");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "k.c", .data = src.written() });
    var dir_buf: [4096]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    const c_path = try std.fs.path.join(g.alloc, &.{ dir, "k.c" });
    const so_path = try std.fs.path.join(g.alloc, &.{ dir, "k.so" });
    const result = try std.process.run(g.alloc, io, .{ .argv = &.{ "zig", "cc", "-O1", "-shared", "-fPIC", "-nostdlib", c_path, "-o", so_path } });
    if (result.term != .exited or result.term.exited != 0) {
        std.debug.print("zig cc failed:\n{s}\n{s}\n", .{ result.stderr, src.written() });
        return error.CompileFailed;
    }
    var lib = try std.DynLib.open(so_path);
    defer lib.close();
    const run = lib.lookup(*const fn ([*]const ?*anyopaque) callconv(.c) void, "run") orelse return error.KernelNotFound;
    var ptrs: [16]?*anyopaque = undefined;
    for (data, 0..) |d, j| ptrs[j] = d.ptr;
    run(&ptrs);
}

test "every layout computes the same matmul (emulated, no GPU needed)" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const n = 128;
    const a = g.buffer(0, .f32, n * n);
    const b = g.buffer(1, .f32, n * n);
    const sch = try schedule(&g, &.{try gemm(&g, a, b, n)});
    const call = sch.calls[0];
    var prng = std.Random.DefaultPrng.init(4);
    const bufs = [3][]f32{ try g.alloc.alloc(f32, n * n), try g.alloc.alloc(f32, n * n), try g.alloc.alloc(f32, n * n) };
    for (bufs[0], bufs[1]) |*x, *y| {
        x.* = @floatFromInt(prng.random().intRangeAtMost(i32, -3, 3));
        y.* = @floatFromInt(prng.random().intRangeAtMost(i32, -3, 3));
    }
    // the CALL's buffers in PARAM order: the output first
    var data: [3][]f32 = undefined;
    for (call.src[1..], 0..) |arg, j| {
        var buf = arg;
        while (buf.op == .after) buf = buf.src[0];
        data[j] = if (buf == a) bufs[0] else if (buf == b) bufs[1] else bufs[2];
    }
    for ([_]Mode{ .none, .locals, .blocked }) |mode| {
        @memset(bufs[2], -1);
        var s = try optimizedGemm(&g, call, mode);
        try emulate(&g, &s, call, &data);
        // small integers: every product and sum is exact, so the check is too
        for (0..n) |i| for (0..n) |j| {
            var want: f32 = 0;
            for (0..n) |k| want += bufs[0][i * n + k] * bufs[1][k * n + j];
            try t.expectEqual(want, bufs[2][i * n + j]);
        };
    }
}

test "on your GPU: no block, tinygrad's block, and register blocking" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const n = 2048;
    const a = g.buffer(0, .f32, n * n);
    const b = g.buffer(1, .f32, n * n);
    const c = try gemm(&g, a, b, n);
    const sch = try schedule(&g, &.{c});
    var gpu = Gpu.open() catch return error.SkipZigTest;
    var rn = GpuRun.init(&g, &gpu);
    defer rn.deinit();
    const av = try g.alloc.alloc(f32, n * n);
    const bv = try g.alloc.alloc(f32, n * n);
    const cv = try g.alloc.alloc(f32, n * n);
    var prng = std.Random.DefaultPrng.init(8);
    for (av, bv) |*p, *q| {
        p.* = prng.random().float(f32) - 0.5;
        q.* = prng.random().float(f32) - 0.5;
    }
    try gpu.upload(try rn.address(a), av);
    try gpu.upload(try rn.address(b), bv);
    const flops = 2.0 * @as(f64, n) * n * n;
    std.debug.print("\n{d}x{d} matmul, your compiler on your GPU:\n", .{ n, n });
    var tflops: [3]f64 = undefined;
    for ([_]Mode{ .none, .locals, .blocked }, [_][]const u8{ "1 thread per block", "tinygrad's locals", "locals + 4x4 upcast" }, &tflops) |mode, name, *tf| {
        var s = try optimizedGemm(&g, sch.calls[0], mode);
        var kn = try rn.prepare(sch.calls[0], &s, .{});
        try gpu.cu.check(gpu.cu.cuMemsetD8_v2(try rn.address(c), 0, n * n * 4));
        const secs = try rn.time(&kn, 3);
        try gpu.download(cv, try rn.address(sch.lower.filled.get(c).?.src[0]));
        var r = std.Random.DefaultPrng.init(9);
        for (0..32) |_| {
            const i = r.random().uintLessThan(usize, n);
            const j = r.random().uintLessThan(usize, n);
            var want: f64 = 0;
            for (0..n) |k| want += @as(f64, av[i * n + k]) * bv[k * n + j];
            try t.expectApproxEqAbs(want, cv[i * n + j], 1e-3);
        }
        tf.* = flops / secs * 1e-12;
        std.debug.print("  {s:<20} {d:>5} blocks of {d:>3}: {d:>8.3} ms  {d:>6.2} TFLOPS\n", .{ name, kn.dims.blocks, kn.dims.threads, secs * 1e3, tf.* });
    }
    try t.expect(tflops[1] > tflops[0] and tflops[2] > tflops[1]);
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

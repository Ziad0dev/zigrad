// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
//
// zig test flags: -lc
//
// ─── Exercise 258: flash attention, found by the compiler ─────────────
//
// 206 wrote flash attention by hand. Where does it come from? Write
// attention for one query row as the reductions a compiler sees, over the
// keys j, with s_j = (q . k_j) * scale and v_j the key's row of V:
//
//     acc0 = max over j of s_j
//     acc1 = sum over j of exp(s_j - acc0)
//     acc2 = sum over j of exp(s_j - acc0) * v_j           (one per dim c)
//     out  = acc2 / acc1
//
// acc1 and acc2 USE acc0, so a compiler that follows the graph runs the
// keys twice: once for the max, again for the sums (192 would also put
// them in different kernels, and realize the N x N scores between them:
// 206's naive version). The sums can't start before the max is known...
//
// ...unless the compiler knows one fact about exp: exp(a - b) = exp(a - b')
// * exp(b' - b). A sum of exp(s_j - m) * y_j computed with a running max m
// can be fixed up when the max grows to m': multiply what you have by
// exp(m - m'). So every reduce of the form
//
//     sum over j of exp(s_j - acc_m) * y_j,     acc_m = max over j of s_j,
//                                               y_j not using acc_m
//
// can run in the SAME loop as the max, carrying a running value:
//
//     m_new = max(m, s)
//     c     = exp(m - m_new)              how much the old sums shrink
//     acc   = acc * c + exp(s - m_new) * y
//     m     = m_new
//
// That's the online softmax (Milakov and Gimelshein, 2018), and with it
// attention is one pass over the keys, with no N x N anything: flash
// attention's core. The pass below finds the pattern and checks the
// conditions; anything else (a reduce that uses a max some other way, a
// max of something that isn't the score) keeps its own pass over the keys.
// (tinygrad, at 411dd8d, doesn't derive this: its flash attention kernels
// are written by hand, as UOps, in tinygrad/llm/kernels/.)
//
// The rendered kernel is simple on purpose: one thread per query row, the
// row's 64 outputs in registers, every key read from global memory (the
// threads of a block read the same key at the same time, so the L1 cache
// serves them). Fusing is what the test measures: one pass against three.
// But 4096 rows are only 4096 threads, far too few to keep a GPU busy, and
// 206's hand-written kernel, with a WARP per row (32 times the threads),
// shared-memory tiles and shuffles, is several times faster than either.
// Closing that gap is 253-255's work applied here, plus one more idea: the
// same rescale merges two partial (m, sum) states, so the keys can be split
// across threads too (FlashDecoding does exactly that).
//
// YOUR TASK: the pattern in shiftedBy(), and the online update in the
// fused loop.
//
const std = @import("std");

/// A reduce's body, for one key j (and one head dimension c, for `value`).
const Expr = union(enum) {
    score, //  s_j
    value, //  v_j[c]
    acc: usize, // the result of reduce number n
    sub: [2]*const Expr,
    mul: [2]*const Expr,
    div: [2]*const Expr,
    exp: *const Expr,

    fn uses(e: *const Expr, what: std.meta.Tag(Expr), n: usize) bool {
        return switch (e.*) {
            .score, .value => e.* == what,
            .acc => |m| what == .acc and m == n,
            .sub, .mul, .div => |ab| ab[0].uses(what, n) or ab[1].uses(what, n),
            .exp => |x| x.uses(what, n),
        };
    }

    fn usesAnyAcc(e: *const Expr) bool {
        return switch (e.*) {
            .score, .value => false,
            .acc => true,
            .sub, .mul, .div => |ab| ab[0].usesAnyAcc() or ab[1].usesAnyAcc(),
            .exp => |x| x.usesAnyAcc(),
        };
    }
};

const RedOp = enum { add, max };
const Red = struct { op: RedOp, body: *const Expr };

/// Attention, as the reduces a compiler sees (above), and its output.
const score: Expr = .score;
const value: Expr = .value;
const m0: Expr = .{ .acc = 0 };
const shifted: Expr = .{ .exp = &.{ .sub = .{ &score, &m0 } } };
const attention = [_]Red{
    .{ .op = .max, .body = &score },
    .{ .op = .add, .body = &shifted },
    .{ .op = .add, .body = &.{ .mul = .{ &shifted, &value } } },
};
const attention_out: Expr = .{ .div = .{ &.{ .acc = 2 }, &.{ .acc = 1 } } };

/// If body is exp(score - acc_m), or that times something without acc_m,
/// with reduce m the max of the score: m. Otherwise null.
fn shiftedBy(reds: []const Red, body: *const Expr) ?usize {
    var e = body;
    var rest: ?*const Expr = null;
    if (body.* == .mul) {
        e = body.mul[0];
        rest = body.mul[1];
    }
    if (e.* != .exp) return null;
    const inner = e.exp;
    if (inner.* != .sub or inner.sub[0].* != .score or inner.sub[1].* != .acc) return null;
    const m = inner.sub[1].acc;
    if (reds[m].op != .max or reds[m].body.* != .score) return null;
    if (rest) |y| {
        if (y.usesAnyAcc()) return null; // y must not move when the max does
    }
    return m;
}

/// How each reduce runs in the fused loop: on its own (no accs used), or
/// rescaled by a max. null: some reduce needs a pass of its own.
fn fusePlan(alloc: std.mem.Allocator, reds: []const Red) ?[]const ?usize {
    for (reds) |r| {
        if (r.body.usesAnyAcc() and (r.op != .add or shiftedBy(reds, r.body) == null)) return null;
    }
    const plan = alloc.alloc(?usize, reds.len) catch @panic("out of memory");
    for (reds, plan) |r, *p| p.* = if (r.body.usesAnyAcc()) shiftedBy(reds, r.body) else null;
    return plan;
}

const D = 64; // the head dimension

/// C for an expression; `m_name(n)` is how reduce n is spelled right here.
fn writeExpr(w: *std.Io.Writer, e: *const Expr, accs: []const []const u8) std.Io.Writer.Error!void {
    switch (e.*) {
        .score => try w.writeAll("s"),
        .value => try w.writeAll("V[j * 64 + c]"),
        .acc => |n| try w.writeAll(accs[n]),
        .exp => |x| {
            try w.writeAll("EXP(");
            try writeExpr(w, x, accs);
            try w.writeAll(")");
        },
        .sub, .mul, .div => |ab| {
            try w.writeAll("(");
            try writeExpr(w, ab[0], accs);
            try w.writeAll(switch (e.*) {
                .sub => " - ",
                .mul => " * ",
                else => " / ",
            });
            try writeExpr(w, ab[1], accs);
            try w.writeAll(")");
        },
    }
}

fn isVector(r: Red) bool {
    return r.body.uses(.value, 0);
}

/// The attention kernel for these reduces: one thread per query row.
/// fused: one loop over the keys (online). Otherwise one loop per reduce.
fn renderAttention(alloc: std.mem.Allocator, reds: []const Red, out: *const Expr, fused: bool, w: *std.Io.Writer) !void {
    const plan = if (fused) fusePlan(alloc, reds) orelse return error.CantFuse else null;
    try w.writeAll(
        \\#define EXP(x) EXP2((x) * 1.4426950408889634f)
        \\static inline float fmax2(float a, float b) { return a > b ? a : b; }
        \\KERNEL void kernel(float *O, const float *Q, const float *K, const float *V, int N, float scale) {
        \\  int i = blockIdx_x * blockDim_x + threadIdx_x;
        \\  float q[64];
        \\  for (int c = 0; c < 64; c++) q[c] = Q[i * 64 + c] * scale;
        \\
    );
    // every reduce's accumulator, at its identity; names for the C code
    const names = try alloc.alloc([]const u8, reds.len);
    for (reds, names, 0..) |r, *nm, n| {
        nm.* = try std.fmt.allocPrint(alloc, "acc{d}", .{n});
        const init = if (r.op == .max) "-__builtin_inff()" else "0.0f";
        if (isVector(r)) try w.print("  float acc{d}[64];\n  for (int c = 0; c < 64; c++) acc{d}[c] = {s};\n", .{ n, n, init }) else try w.print("  float acc{d} = {s};\n", .{ n, init });
    }
    const passes: usize = if (fused) 1 else reds.len;
    for (0..passes) |pass| {
        try w.writeAll("  for (int j = 0; j < N; j++) {\n    float s = 0.0f;\n    for (int c = 0; c < 64; c++) s += q[c] * K[j * 64 + c];\n");
        for (reds, 0..) |r, n| {
            if (!fused and n != pass) continue;
            const here = try alloc.alloc([]const u8, reds.len);
            for (here, 0..) |*h, x| h.* = try std.fmt.allocPrint(alloc, "acc{d}", .{x});
            const lane: []const u8 = if (isVector(r)) "[c]" else "";
            const loop: []const u8 = if (isVector(r)) "for (int c = 0; c < 64; c++) " else "";
            if (r.op == .max) {
                if (fused) {
                    // the running max moves last: the others rescale against it first
                    try w.print("    float m{d} = fmax2(acc{d}, ", .{ n, n });
                    try writeExpr(w, r.body, here);
                    try w.print(");\n    float c{d} = {s};\n", .{ n, try std.fmt.allocPrint(alloc, "EXP(acc{d} - m{d})", .{ n, n }) });
                } else {
                    try w.print("    {s}acc{d}{s} = fmax2(acc{d}{s}, ", .{ loop, n, lane, n, lane });
                    try writeExpr(w, r.body, here);
                    try w.writeAll(");\n");
                }
                continue;
            }
            const rescale: ?usize = if (plan) |p| p[n] else null;
            if (rescale) |m| {
                // with the NEW max in place of acc_m, and the old sum shrunk by c_m
                here[m] = try std.fmt.allocPrint(alloc, "m{d}", .{m});
                try w.print("    {s}acc{d}{s} = acc{d}{s} * {s} + ", .{ loop, n, lane, n, lane, try std.fmt.allocPrint(alloc, "c{d}", .{m}) });
                try writeExpr(w, r.body, here);
                try w.writeAll(";\n");
                continue;
            }
            try w.print("    {s}acc{d}{s} = acc{d}{s} + ", .{ loop, n, lane, n, lane });
            try writeExpr(w, r.body, here);
            try w.writeAll(";\n");
        }
        if (fused) {
            for (reds, 0..) |r, n| {
                if (r.op == .max) try w.print("    acc{d} = {s};\n", .{ n, try std.fmt.allocPrint(alloc, "m{d}", .{n}) });
            }
        }
        try w.writeAll("  }\n");
    }
    try w.writeAll("  for (int c = 0; c < 64; c++) O[i * 64 + c] = ");
    const final = try alloc.alloc([]const u8, reds.len);
    for (reds, final, 0..) |r, *f, n| f.* = try std.fmt.allocPrint(alloc, "acc{d}{s}", .{ n, if (isVector(r)) "[c]" else "" });
    try writeExpr(w, out, final);
    try w.writeAll(";\n}\n");
}

const t = std.testing;

test "the pattern: attention's sums ride on its max" {
    const plan = fusePlan(t.allocator, &attention).?;
    defer t.allocator.free(plan);
    try t.expectEqualSlices(?usize, &.{ null, 0, 0 }, plan);
    try t.expectEqual(0, shiftedBy(&attention, &shifted).?);
    // a sum of (s - max): exp's rule doesn't apply, so no single pass
    const lin = [_]Red{ attention[0], .{ .op = .add, .body = &.{ .sub = .{ &score, &m0 } } } };
    try t.expectEqual(null, fusePlan(t.allocator, &lin));
    // exp shifted by a SUM, not a max: no
    const by_sum = [_]Red{ .{ .op = .add, .body = &score }, .{ .op = .add, .body = &shifted } };
    try t.expectEqual(null, fusePlan(t.allocator, &by_sum));
    // exp shifted by the max of the VALUES, not the scores: no
    const by_v = [_]Red{ .{ .op = .max, .body = &value }, .{ .op = .add, .body = &shifted } };
    try t.expectEqual(null, fusePlan(t.allocator, &by_v));
    // y that uses another reduce would move when that one does: no
    const leaky = [_]Red{ attention[0], attention[1], .{ .op = .add, .body = &.{ .mul = .{ &shifted, &.{ .acc = 1 } } } } };
    try t.expectEqual(null, fusePlan(t.allocator, &leaky));
    // a max of something that uses a reduce: no
    const max2 = [_]Red{ attention[0], .{ .op = .max, .body = &.{ .sub = .{ &score, &m0 } } } };
    try t.expectEqual(null, fusePlan(t.allocator, &max2));
    // reduces that use no accumulator at all fuse trivially
    const plain = [_]Red{ .{ .op = .max, .body = &score }, .{ .op = .add, .body = &value } };
    const p2 = fusePlan(t.allocator, &plain).?;
    defer t.allocator.free(p2);
    try t.expectEqualSlices(?usize, &.{ null, null }, p2);
}

test "the fused loop, as C" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var out: std.Io.Writer.Allocating = .init(arena.allocator());
    try renderAttention(arena.allocator(), &attention, &attention_out, true, &out.writer);
    const c = out.written();
    try t.expectEqual(1, std.mem.count(u8, c, "for (int j = 0; j < N; j++)"));
    try t.expect(std.mem.indexOf(u8, c,
        \\    float m0 = fmax2(acc0, s);
        \\    float c0 = EXP(acc0 - m0);
        \\    acc1 = acc1 * c0 + EXP((s - m0));
        \\    for (int c = 0; c < 64; c++) acc2[c] = acc2[c] * c0 + (EXP((s - m0)) * V[j * 64 + c]);
        \\    acc0 = m0;
        \\  }
        \\  for (int c = 0; c < 64; c++) O[i * 64 + c] = (acc2[c] / acc1);
    ) != null);
    var out2: std.Io.Writer.Allocating = .init(arena.allocator());
    try renderAttention(arena.allocator(), &attention, &attention_out, false, &out2.writer);
    try t.expectEqual(3, std.mem.count(u8, out2.written(), "for (int j = 0; j < N; j++)"));
    const lin = [_]Red{ attention[0], .{ .op = .add, .body = &.{ .sub = .{ &score, &m0 } } } };
    try t.expectError(error.CantFuse, renderAttention(arena.allocator(), &lin, &attention_out, true, &out2.writer));
}

/// The CPU as a GPU (253): each thread in turn. No barriers here, so it's exact.
fn runOnCpu(alloc: std.mem.Allocator, kernel_src: []const u8, o: []f32, q: []const f32, k: []const f32, v: []const f32, n: c_int, scale: f32) !void {
    const io = t.io;
    const src = try std.mem.concat(alloc, u8, &.{
        "#define KERNEL static\n#define EXP2 __builtin_exp2f\nstatic int blockIdx_x, threadIdx_x; static const int blockDim_x = 1;\n",
        kernel_src,
        "void run(float *O, const float *Q, const float *K, const float *V, int N, float scale) {\n  for (blockIdx_x = 0; blockIdx_x < N; blockIdx_x++) kernel(O, Q, K, V, N, scale);\n}\n",
    });
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "k.c", .data = src });
    var dir_buf: [4096]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    const c_path = try std.fs.path.join(alloc, &.{ dir, "k.c" });
    const so_path = try std.fs.path.join(alloc, &.{ dir, "k.so" });
    const result = try std.process.run(alloc, io, .{ .argv = &.{ "zig", "cc", "-O2", "-shared", "-fPIC", c_path, "-lm", "-o", so_path } });
    if (result.term != .exited or result.term.exited != 0) {
        std.debug.print("zig cc failed:\n{s}\n", .{result.stderr});
        return error.CompileFailed;
    }
    var lib = try std.DynLib.open(so_path);
    defer lib.close();
    const run = lib.lookup(*const fn ([*]f32, [*]const f32, [*]const f32, [*]const f32, c_int, f32) callconv(.c) void, "run") orelse return error.KernelNotFound;
    run(o.ptr, q.ptr, k.ptr, v.ptr, n, scale);
}

/// softmax(q k^T * scale) v for row i, in f64: the reference.
fn reference(q: []const f32, k: []const f32, v: []const f32, n: usize, scale: f64, i: usize, out: *[D]f64) void {
    var mx: f64 = -std.math.inf(f64);
    for (0..n) |j| {
        var s: f64 = 0;
        for (0..D) |c| s += @as(f64, q[i * D + c]) * k[j * D + c];
        mx = @max(mx, s * scale);
    }
    var z: f64 = 0;
    out.* = @splat(0);
    for (0..n) |j| {
        var s: f64 = 0;
        for (0..D) |c| s += @as(f64, q[i * D + c]) * k[j * D + c];
        const p = @exp(s * scale - mx);
        z += p;
        for (out, 0..) |*o, c| o.* += p * v[j * D + c];
    }
    for (out) |*o| o.* /= z;
}

fn randomQkv(alloc: std.mem.Allocator, n: usize, seed: u64) ![3][]f32 {
    var prng = std.Random.DefaultPrng.init(seed);
    var out: [3][]f32 = undefined;
    for (&out) |*x| {
        x.* = try alloc.alloc(f32, n * D);
        for (x.*) |*e| e.* = prng.random().floatNorm(f32);
    }
    return out;
}

test "fused and unfused agree with softmax, on the CPU" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const n = 200;
    const qkv = try randomQkv(alloc, n, 1);
    // big scores: a running max that keeps growing, exactly what the rescale is for
    for (qkv[0]) |*x| x.* *= 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    for ([_]bool{ true, false }) |fused| {
        var src: std.Io.Writer.Allocating = .init(alloc);
        try renderAttention(alloc, &attention, &attention_out, fused, &src.writer);
        const o = try alloc.alloc(f32, n * D);
        try runOnCpu(alloc, src.written(), o, qkv[0], qkv[1], qkv[2], n, scale);
        for (0..n) |i| {
            var want: [D]f64 = undefined;
            reference(qkv[0], qkv[1], qkv[2], n, scale, i, &want);
            for (want, o[i * D ..][0..D]) |w, g| try t.expectApproxEqAbs(w, g, 1e-4);
        }
    }
}

test "on your GPU: one pass over the keys, or three" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const n = 4096;
    const qkv = try randomQkv(alloc, n, 2);
    var srcs: [2][]const u8 = undefined;
    for ([_]bool{ true, false }, &srcs) |fused, *s| {
        var w: std.Io.Writer.Allocating = .init(alloc);
        try renderAttention(alloc, &attention, &attention_out, fused, &w.writer);
        s.* = w.written();
    }
    var gpu = Gpu.open() catch return error.SkipZigTest;
    var bufs: [4]u64 = undefined;
    for (&bufs) |*b| b.* = try gpu.alloc(n * D * 4);
    defer for (bufs) |b| gpu.free(b);
    for (qkv, bufs[1..]) |x, b| try gpu.upload(b, x);
    var size: i32 = n;
    var scale: f32 = 1.0 / @sqrt(@as(f32, D));
    const args = [_]?*anyopaque{ @ptrCast(&bufs[0]), @ptrCast(&bufs[1]), @ptrCast(&bufs[2]), @ptrCast(&bufs[3]), @ptrCast(&size), @ptrCast(&scale) };
    const o = try alloc.alloc(f32, n * D);
    var secs: [2]f64 = undefined;
    std.debug.print("\nattention, N = {d}, d = {d}, one thread per query row, your compiler on your GPU:\n", .{ n, D });
    for (srcs, &secs, [_][]const u8{ "fused (online softmax)", "unfused (3 passes)" }) |src, *sec, name| {
        // exp2 is one instruction on the GPU (206): ex2.approx
        const f = try gpu.function(try compilePtx(alloc, try std.mem.concat(alloc, u8, &.{ "#define EXP2 __nvvm_ex2_approx_f\n", src }), "sm_70"), "kernel");
        sec.* = try gpu.time(3, f, .{ n / 64, 1, 1 }, .{ 64, 1, 1 }, 0, &args);
        try gpu.download(o, bufs[0]);
        var r = std.Random.DefaultPrng.init(3);
        for (0..8) |_| {
            const i = r.random().uintLessThan(usize, n);
            var want: [D]f64 = undefined;
            reference(qkv[0], qkv[1], qkv[2], n, scale, i, &want);
            for (want, o[i * D ..][0..D]) |w, g| try t.expectApproxEqAbs(w, g, 1e-3);
        }
        std.debug.print("  {s:<24} {d:>8.3} ms\n", .{ name, sec.* * 1e3 });
    }
    try t.expect(secs[0] < secs[1]);
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

const CUresult = c_int;

/// The handful of driver functions we use, looked up by name in libcuda.so.
const Cuda = struct {
    lib: std.DynLib,
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*c_int, c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, c_int) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?*anyopaque, c_int) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?*anyopaque) callconv(.c) CUresult,
    cuModuleLoadData: *const fn (*?*anyopaque, [*]const u8) callconv(.c) CUresult,
    cuModuleUnload: *const fn (?*anyopaque) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?*anyopaque, ?*anyopaque, [*:0]const u8) callconv(.c) CUresult,
    cuMemAlloc_v2: *const fn (*u64, usize) callconv(.c) CUresult,
    cuMemFree_v2: *const fn (u64) callconv(.c) CUresult,
    cuMemcpyHtoD_v2: *const fn (u64, *const anyopaque, usize) callconv(.c) CUresult,
    cuMemcpyDtoH_v2: *const fn (*anyopaque, u64, usize) callconv(.c) CUresult,
    cuMemsetD8_v2: *const fn (u64, u8, usize) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (?*anyopaque, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, ?*anyopaque, ?[*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuCtxSynchronize: *const fn () callconv(.c) CUresult,
    cuEventCreate: *const fn (*?*anyopaque, c_uint) callconv(.c) CUresult,
    cuEventRecord: *const fn (?*anyopaque, ?*anyopaque) callconv(.c) CUresult,
    cuEventDestroy_v2: *const fn (?*anyopaque) callconv(.c) CUresult,
    cuEventSynchronize: *const fn (?*anyopaque) callconv(.c) CUresult,
    cuEventElapsedTime: *const fn (*f32, ?*anyopaque, ?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,

    fn load() !Cuda {
        // where libcuda lives: the loader's search path, NixOS, Debian/Ubuntu, WSL
        const paths = [_][]const u8{ "libcuda.so.1", "/run/opengl-driver/lib/libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1" };
        var lib = for (paths) |p| {
            if (std.DynLib.open(p)) |l| break l else |_| {}
        } else return error.NoCuda;
        var c: Cuda = undefined;
        c.lib = lib;
        inline for (@typeInfo(Cuda).@"struct".fields) |f| {
            if (comptime std.mem.eql(u8, f.name, "lib")) continue;
            @field(c, f.name) = lib.lookup(f.type, f.name) orelse return error.NoCuda;
        }
        return c;
    }

    fn check(c: *const Cuda, r: CUresult) !void {
        if (r == 0) return;
        var s: [*:0]const u8 = undefined;
        _ = c.cuGetErrorString(r, &s);
        std.debug.print("CUDA error {d}: {s}\n", .{ r, s });
        return error.Cuda;
    }
};

/// One GPU, ready to run kernels.
const Gpu = struct {
    cu: Cuda,
    dev: c_int,
    name_buf: [128]u8 = undefined,

    /// The first GPU, or error.NoCuda if there's no NVIDIA driver here.
    fn open() !Gpu {
        var gpu: Gpu = .{ .cu = try Cuda.load(), .dev = 0 };
        const cu = &gpu.cu;
        cu.check(cu.cuInit(0)) catch return error.NoCuda;
        cu.check(cu.cuDeviceGet(&gpu.dev, 0)) catch return error.NoCuda;
        var ctx: ?*anyopaque = null;
        try cu.check(cu.cuDevicePrimaryCtxRetain(&ctx, gpu.dev));
        try cu.check(cu.cuCtxSetCurrent(ctx));
        return gpu;
    }

    fn name(gpu: *Gpu) []const u8 {
        _ = gpu.cu.cuDeviceGetName(&gpu.name_buf, gpu.name_buf.len, gpu.dev);
        return std.mem.sliceTo(&gpu.name_buf, 0);
    }

    fn attribute(gpu: *Gpu, attr: c_int) c_int {
        var v: c_int = 0;
        _ = gpu.cu.cuDeviceGetAttribute(&v, attr, gpu.dev);
        return v;
    }

    /// PTX text (null-terminated) -> a kernel, compiled by the driver for this GPU.
    fn function(gpu: *Gpu, ptx: [:0]const u8, kernel_name: [:0]const u8) !?*anyopaque {
        var module: ?*anyopaque = null;
        try gpu.cu.check(gpu.cu.cuModuleLoadData(&module, ptx.ptr));
        var f: ?*anyopaque = null;
        try gpu.cu.check(gpu.cu.cuModuleGetFunction(&f, module, kernel_name.ptr));
        return f;
    }

    fn alloc(gpu: *Gpu, bytes: usize) !u64 {
        var p: u64 = 0;
        try gpu.cu.check(gpu.cu.cuMemAlloc_v2(&p, bytes));
        return p;
    }

    fn free(gpu: *Gpu, p: u64) void {
        _ = gpu.cu.cuMemFree_v2(p);
    }

    fn upload(gpu: *Gpu, dst: u64, src: anytype) !void {
        const bytes = std.mem.sliceAsBytes(src);
        try gpu.cu.check(gpu.cu.cuMemcpyHtoD_v2(dst, bytes.ptr, bytes.len));
    }

    fn download(gpu: *Gpu, dst: anytype, src: u64) !void {
        const bytes = std.mem.sliceAsBytes(dst);
        try gpu.cu.check(gpu.cu.cuMemcpyDtoH_v2(bytes.ptr, src, bytes.len));
    }

    /// Launch f on a grid of blocks. `args` are POINTERS to the argument values.
    fn launch(gpu: *Gpu, f: ?*anyopaque, grid: [3]u32, block: [3]u32, shared_bytes: u32, args: []const ?*anyopaque) !void {
        try gpu.cu.check(gpu.cu.cuLaunchKernel(f, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared_bytes, null, @constCast(args.ptr), null));
    }

    fn sync(gpu: *Gpu) !void {
        try gpu.cu.check(gpu.cu.cuCtxSynchronize());
    }

    /// The best time of `runs` launches, in seconds, measured by the GPU itself.
    fn time(gpu: *Gpu, runs: usize, f: ?*anyopaque, grid: [3]u32, block: [3]u32, shared_bytes: u32, args: []const ?*anyopaque) !f64 {
        var start: ?*anyopaque = null;
        var stop: ?*anyopaque = null;
        try gpu.cu.check(gpu.cu.cuEventCreate(&start, 0));
        defer _ = gpu.cu.cuEventDestroy_v2(start);
        try gpu.cu.check(gpu.cu.cuEventCreate(&stop, 0));
        defer _ = gpu.cu.cuEventDestroy_v2(stop);
        var best: f64 = std.math.inf(f64);
        try gpu.launch(f, grid, block, shared_bytes, args); // warm up (176)
        for (0..runs) |_| {
            try gpu.cu.check(gpu.cu.cuEventRecord(start, null));
            try gpu.launch(f, grid, block, shared_bytes, args);
            try gpu.cu.check(gpu.cu.cuEventRecord(stop, null));
            try gpu.cu.check(gpu.cu.cuEventSynchronize(stop));
            var ms: f32 = 0;
            try gpu.cu.check(gpu.cu.cuEventElapsedTime(&ms, start, stop));
            best = @min(best, @as(f64, ms) * 1e-3);
        }
        return best;
    }
};

/// Shorthand for C kernels: no CUDA headers needed, clang's builtins do it.
const cuda_prelude =
    \\#define KERNEL __attribute__((nvptx_kernel))
    \\#define SHARED __attribute__((address_space(3)))
    \\#define threadIdx_x __nvvm_read_ptx_sreg_tid_x()
    \\#define threadIdx_y __nvvm_read_ptx_sreg_tid_y()
    \\#define blockIdx_x __nvvm_read_ptx_sreg_ctaid_x()
    \\#define blockIdx_y __nvvm_read_ptx_sreg_ctaid_y()
    \\#define blockDim_x __nvvm_read_ptx_sreg_ntid_x()
    \\#define __syncthreads() __nvvm_bar_sync(0)
    \\#define shfl_xor(v, m) __nvvm_shfl_sync_bfly_f32(0xffffffffu, (v), (m), 0x1f)
    \\#define atomic_add(p, v) __nvvm_atom_add_gen_f((p), (v))
    \\
;

/// Compile CUDA-style C to PTX with zig cc. The PTX is null-terminated,
/// ready for cuModuleLoadData.
fn compilePtx(gpa: std.mem.Allocator, c_source: []const u8, sm: []const u8) ![:0]const u8 {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa); // for everything but the result
    defer arena.deinit();
    const alloc = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const full = try std.mem.concat(alloc, u8, &.{ cuda_prelude, c_source });
    try tmp.dir.writeFile(io, .{ .sub_path = "k.c", .data = full });
    var dir_buf: [4096]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    const c_path = try std.fs.path.join(alloc, &.{ dir, "k.c" });
    const ptx_path = try std.fs.path.join(alloc, &.{ dir, "k.ptx" });
    const mcpu = try std.fmt.allocPrint(alloc, "-mcpu={s}", .{sm});
    const result = try std.process.run(alloc, io, .{
        .argv = &.{ "zig", "cc", "-target", "nvptx64-cuda-none", mcpu, "-O3", "-S", "-w", c_path, "-o", ptx_path },
    });
    if (result.term != .exited or result.term.exited != 0) {
        std.debug.print("zig cc failed:\n{s}\n", .{result.stderr});
        return error.CompileFailed;
    }
    const ptx = try tmp.dir.readFileAlloc(io, "k.ptx", alloc, .limited(1 << 24));
    return gpa.dupeZ(u8, ptx);
}

//
// zig test flags: -lc
//
// ─── Exercise 257: the TC opt: tensor cores from a matmul ─────────────
//
// 205 called mma.sync by hand, with each thread's fragment worked out on
// paper: register r of A holds row g + 8 (r & 1), columns 2q + 8 (r >> 1)
// and the one after. A compiler can't work things out on paper. tinygrad
// writes each tensor core down as DATA, and derives every index from it
// (tinygrad/renderer/tc.py). Here is its entry for 205's instruction,
// mma(16, half, float), spelled out:
//
//     frag_a = (lane bits: k1 k2 m0 m1 m2,   element bits: k0 m3 k3)
//     frag_b = (lane bits: k1 k2 n0 n1 n2,   element bits: k0 k3)
//     frag_c = (lane bits: n1 n2 m0 m1 m2,   element bits: n0 m3)
//
// Read it like this. A's fragment, in one thread, is 8 halves (3 element
// bits: 4 registers of 2); a warp is 32 lanes (5 lane bits). Bit j of the
// lane number, and bit j of the element number, each name one bit of the
// tile coordinate: "m2" is bit 2 of the row, "k3" bit 3 of the column.
// So for lane l and element e, A's coordinate is
//
//     m = sum over bits j of lane named m<p>:    ((l >> j) & 1) << p
//       + sum over bits j of element named m<p>: ((e >> j) & 1) << p
//
// and the same for k. (tinygrad: TensorCore.frag_coords.) Check it
// against 205: lane bits 0-1 are q = lane % 4 and name k1, k2: column 2q.
// Lane bits 2-4 are g = lane / 4 and name m0-m2: row g. Element bit 0 is
// the half within a register (k0: the next column), bit 1 is r & 1 (m3:
// row + 8), bit 2 is r >> 1 (k3: column + 8). It's 205's table, as data.
//
// The TC opt itself (Scheduler._apply_tc_opt, in
// tinygrad/codegen/opt/postrange.py) looks for a REDUCE(ADD) of a MUL of
// two inputs, and sorts the kernel's ranges by who uses them:
//
//     in A only: M        in B only: N        the reduce's: K
//
// They must divide the tile (M by 16, N by 8, K by 16): tinygrad pads them
// with PADTO only if asked (TC_OPT=2); here the opt just refuses. Then
// every fragment element is an ordinary load: A's index expression with
// M replaced by the tile's row plus the fragment's m, and K by k0 plus the
// fragment's k. The compiler writes those index expressions into the
// kernel; the C compiler folds the bit maths into a few shifts.
//
// Our UIR has no f16 (10-411's dtypes stop at f32), so the kernel loads
// f32 and rounds each pair to two f16s as it packs a register
// (cvt.rn.f16x2.f32). tinygrad, with real half buffers, loads half the
// bytes. And like tinygrad's hand-coded heuristic after a TC opt, each
// warp can take several tiles (UPCAST): an A fragment then feeds a whole
// row of mma's, register blocking (197) one level up.
//
// YOUR TASK: the coordinate of a fragment element, and finding M, N and K.
//
const std = @import("std");

/// One operand's fragment: which tile bit each lane bit and element bit is.
const Frag = struct { lane: []const []const u8, elem: []const []const u8 };

/// A tensor core: D (m x n, f32) = A (m x k) . B (k x n) + C, by one warp.
const TensorCore = struct {
    dims: [3]usize, // m, n, k
    a: Frag,
    b: Frag,
    c: Frag,
    instr: []const u8,
};

/// tinygrad's mma(16, dtypes.half, dtypes.float), from renderer/tc.py.
const mma_m16n8k16: TensorCore = .{
    .dims = .{ 16, 8, 16 },
    .a = .{ .lane = &.{ "k1", "k2", "m0", "m1", "m2" }, .elem = &.{ "k0", "m3", "k3" } },
    .b = .{ .lane = &.{ "k1", "k2", "n0", "n1", "n2" }, .elem = &.{ "k0", "k3" } },
    .c = .{ .lane = &.{ "n1", "n2", "m0", "m1", "m2" }, .elem = &.{ "n0", "m3" } },
    .instr = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
};

/// The tile coordinate along dim (a letter: 'm', 'n' or 'k') of element
/// `elem` held by lane `lane`. (TensorCore.frag_coords)
fn fragCoord(f: Frag, dim: u8, lane: usize, elem: usize) usize {
    var v: usize = 0;
    for ([_][]const []const u8{ f.lane, f.elem }, [_]usize{ lane, elem }) |bits, x| {
        for (bits, 0..) |name, j| {
            if (name[0] != dim) continue;
            const p = name[1] - '0';
            v |= ⟪((x >> @intCast(j)) & 1) << @intCast(p)|||???⟫;
        }
    }
    return v;
}

/// The same sum, as C, for the kernel: lane and element are C variables.
fn writeCoord(w: *std.Io.Writer, f: Frag, dim: u8, lane: []const u8, elem: []const u8) std.Io.Writer.Error!void {
    var first = true;
    for ([_][]const []const u8{ f.lane, f.elem }, [_][]const u8{ lane, elem }) |bits, x| {
        for (bits, 0..) |name, j| {
            if (name[0] != dim) continue;
            try w.print("{s}((({s} >> {d}) & 1) << {d})", .{ if (first) "" else " | ", x, j, name[1] - '0' });
            first = false;
        }
    }
    if (first) try w.writeAll("0");
}

const TcMatch = struct { red: *const UOp, a: *const UOp, b: *const UOp, m: *const UOp, n: *const UOp, k: *const UOp };

/// _apply_tc_opt's matching: REDUCE(ADD, MUL(a, b)), and its M, N, K ranges.
fn tcMatch(s: *Sched, tc: TensorCore) OptError!TcMatch {
    const g = s.g;
    var found: ?*const UOp = null;
    for (toposort(g, s.ast, false)) |u| {
        if (u.op == .reduce) found = u;
    }
    try s.check(found != null, "no reduce ops for TensorCore");
    const red = found.?;
    try s.check(red.arg.reduce.op == .add and red.src[0].op == .mul and red.src.len == 2, "not a sum of products");
    const a = red.src[0].src[0];
    const b = red.src[0].src[1];
    var m: ?*const UOp = null;
    var n: ?*const UOp = null;
    for (s.ranges()) |r| {
        if (s.isReduce(r)) continue;
        const in_a = dependsOn(g, a, r);
        const in_b = dependsOn(g, b, r);
        try s.check(in_a != in_b, "tc needs every output range in exactly one input");
        if (⟪in_a|||???⟫) m = r else n = r;
    }
    try s.check(m != null and n != null, "tc needs an M and an N range");
    const k = red.src[1];
    const sizes = [3]*const UOp{ m.?, n.?, k };
    for (sizes, tc.dims) |r, d| try s.check(⟪@as(usize, @intCast(r.src[0].intValue().?)) % d == 0|||???⟫, "tc padding requires opt_level >= 2");
    var outs: usize = 0;
    for (s.ranges()) |r| outs += @intFromBool(!s.isReduce(r));
    try s.check(outs == 2, "tc needs exactly M and N outside the reduce");
    return .{ .red = red, .a = a, .b = b, .m = m.?, .n = n.?, .k = k };
}

/// The kernel: each warp computes um x un tiles of 16x8, four warps a block.
/// Returns the blocks and threads to launch.
fn renderTc(s: *Sched, tc: TensorCore, um: usize, un: usize, w: *std.Io.Writer) RenderError!GpuDims {
    const g = s.g;
    const mt = try tcMatch(s, tc);
    const size = struct {
        fn of(r: *const UOp) usize {
            return @intCast(r.src[0].intValue().?);
        }
    }.of;
    const tiles_n = size(mt.n) / (tc.dims[1] * un);
    try s.check(size(mt.m) % (tc.dims[0] * um) == 0 and size(mt.n) % (tc.dims[1] * un) == 0, "upcast doesn't divide");
    const warps = size(mt.m) / (tc.dims[0] * um) * tiles_n;
    try s.check(warps % 4 == 0, "need a multiple of 4 warps");
    try w.writeAll(c_helpers);
    try w.print(
        \\static inline unsigned pack(float lo, float hi) {{ unsigned d; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }}
        \\KERNEL void kernel(float *p0, float *p1, float *p2) {{
        \\  int lane = threadIdx_x & 31, warp = blockIdx_x * 4 + (threadIdx_x >> 5);
        \\  int m0 = (warp / {d}) * {d}, n0 = (warp % {d}) * {d};
        \\  float acc[{d}][{d}][4] = {{{{{{0}}}}}};
        \\  for (int k0 = 0; k0 < {d}; k0 += {d}) {{
        \\    unsigned a[{d}][4], b[{d}][2];
        \\
    , .{ tiles_n, tc.dims[0] * um, tiles_n, tc.dims[1] * un, um, un, size(mt.k), tc.dims[2], um, un });
    // each fragment element: the operand's own index expression, at (tile + fragment coordinate)
    const r_m = g.range(1, 900);
    const r_n = g.range(1, 901);
    const r_k = g.range(1, 902);
    var r: CRender = .{ .g = g, .w = w, .accs = .init(g.alloc), .depth = 3 };
    for ([_]Frag{ tc.a, tc.b }, [_]*const UOp{ mt.a, mt.b }, [_][]const u8{ "a", "b" }, [_]usize{ um, un }, [_]u8{ 'm', 'n' }) |f, x, name, ups, d| {
        var map = Subst.init(g.alloc);
        map.put(if (d == 'm') mt.m else mt.n, if (d == 'm') r_m else r_n) catch @panic("out of memory");
        map.put(mt.k, r_k) catch @panic("out of memory");
        const at = try substitute(g, x, &map);
        try w.print("    for (int u = 0; u < {d}; u++) for (int e = 0; e < {d}; e += 2) {{\n", .{ ups, @as(usize, 1) << @intCast(f.elem.len) });
        for ([_][]const u8{ "e", "e + 1" }, [_][]const u8{ "lo", "hi" }) |e, half| {
            try w.print("      int {s}{s}_{c} = {c}0 + u * {d} + (", .{ name, half, d, d, if (d == 'm') tc.dims[0] else tc.dims[1] });
            try writeCoord(w, f, d, "lane", e);
            try w.print("), {s}{s}_k = k0 + (", .{ name, half });
            try writeCoord(w, f, 'k', "lane", e);
            try w.writeAll(");\n");
        }
        try w.print("      {s}[u][e >> 1] = pack(", .{name});
        for ([_][]const u8{ "lo", "hi" }, 0..) |half, i| {
            // the expression, with this element's coordinates in place of the ranges
            try w.print("{s}({{ int r{d} = {s}{s}_{c}, r902 = {s}{s}_k; ", .{ if (i > 0) ", " else "", @as(usize, if (d == 'm') 900 else 901), name, half, d, name, half });
            try r.expr(at);
            try w.writeAll("; })");
        }
        try w.writeAll(");\n    }\n");
    }
    try w.print(
        \\    for (int i = 0; i < {d}; i++) for (int j = 0; j < {d}; j++)
        \\      asm volatile("{s} {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%10,%11,%12,%13}};"
        \\        : "=f"(acc[i][j][0]), "=f"(acc[i][j][1]), "=f"(acc[i][j][2]), "=f"(acc[i][j][3])
        \\        : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[j][0]), "r"(b[j][1]),
        \\          "f"(acc[i][j][0]), "f"(acc[i][j][1]), "f"(acc[i][j][2]), "f"(acc[i][j][3]));
        \\  }}
        \\  for (int i = 0; i < {d}; i++) for (int j = 0; j < {d}; j++) for (int e = 0; e < 4; e++) {{
        \\
    , .{ um, un, tc.instr, um, un });
    // the store: the STORE's own index, at C's fragment coordinates
    try w.print("    int r900 = m0 + i * {d} + (", .{tc.dims[0]});
    try writeCoord(w, tc.c, 'm', "lane", "e");
    try w.print("), r901 = n0 + j * {d} + (", .{tc.dims[1]});
    try writeCoord(w, tc.c, 'n', "lane", "e");
    try w.writeAll(");\n    ");
    var store: ?*const UOp = null;
    for (toposort(g, s.ast, false)) |u| {
        if (u.op == .store) store = u;
    }
    var smap = Subst.init(g.alloc);
    smap.put(mt.m, r_m) catch @panic("out of memory");
    smap.put(mt.n, r_n) catch @panic("out of memory");
    try r.expr(try substitute(g, store.?.src[0], &smap));
    try w.writeAll(" = acc[i][j][e];\n  }\n}\n");
    return .{ .blocks = warps / 4, .threads = 128 };
}

const t = std.testing;

test "the fragment layouts are 205's, derived from tinygrad's bits" {
    const tc = mma_m16n8k16;
    for (0..32) |lane| {
        const g = lane / 4;
        const q = lane % 4;
        // A: register r, half h (element 2r + h): row g + 8 (r & 1), column 2q + 8 (r >> 1) + h
        for (0..4) |reg| for (0..2) |h| {
            const e = reg * 2 + h;
            try t.expectEqual(g + 8 * (reg & 1), fragCoord(tc.a, 'm', lane, e));
            try t.expectEqual(q * 2 + 8 * (reg >> 1) + h, fragCoord(tc.a, 'k', lane, e));
        };
        // B: register r, half h: column g, row 2q + 8r + h
        for (0..2) |reg| for (0..2) |h| {
            const e = reg * 2 + h;
            try t.expectEqual(g, fragCoord(tc.b, 'n', lane, e));
            try t.expectEqual(q * 2 + 8 * reg + h, fragCoord(tc.b, 'k', lane, e));
        };
        // C: c0, c1 at row g, columns 2q, 2q + 1; c2, c3 at row g + 8
        for (0..4) |e| {
            try t.expectEqual(g + 8 * (e >> 1), fragCoord(tc.c, 'm', lane, e));
            try t.expectEqual(q * 2 + (e & 1), fragCoord(tc.c, 'n', lane, e));
        }
    }
    // every element of the 16x16 A tile is held by exactly one (lane, element)
    var seen = [_]u8{0} ** 256;
    for (0..32) |lane| for (0..8) |e| {
        seen[fragCoord(tc.a, 'm', lane, e) * 16 + fragCoord(tc.a, 'k', lane, e)] += 1;
    };
    for (seen) |c| try t.expectEqual(1, c);
}

test "the same bits, written as C" {
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    try writeCoord(&out.writer, mma_m16n8k16.a, 'm', "lane", "e");
    try t.expectEqualStrings("(((lane >> 2) & 1) << 0) | (((lane >> 3) & 1) << 1) | (((lane >> 4) & 1) << 2) | (((e >> 1) & 1) << 3)", out.written());
}

fn gemm(g: *Graph, a_buf: *const UOp, b_buf: *const UOp, n: usize) !*const UOp {
    const a = try g.reshape(a_buf, &.{ n, n });
    const b = try g.reshape(b_buf, &.{ n, n });
    const a3 = try g.permute(try g.expand(try g.permute(a, &.{ 1, 0 }), &.{n}), &.{ 1, 2, 0 });
    const b3 = try g.permute(try g.expand(b, &.{n}), &.{ 1, 0, 2 });
    return g.reduce(try g.mul(a3, b3), .add, 1);
}

test "matching: M, N and K, and when the opt says no" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const sch = try schedule(&g, &.{try gemm(&g, g.buffer(0, .f32, 64 * 64), g.buffer(1, .f32, 64 * 64), 64)});
    var s = Sched.init(&g, sch.calls[0].src[0]);
    const mt = try tcMatch(&s, mma_m16n8k16);
    const rs = s.ranges(); // i, j, k
    try t.expect(mt.m == rs[0] and mt.n == rs[1] and mt.k == rs[2]);
    // A is the input that reads i: M comes from A
    try t.expect(dependsOn(&g, mt.a, mt.m) and !dependsOn(&g, mt.a, mt.n));
    // the transposed product, B^T A^T: the roles swap with the inputs
    const at = try g.permute(try g.reshape(g.buffer(2, .f32, 64 * 64), &.{ 64, 64 }), &.{ 1, 0 });
    const bt = try g.permute(try g.reshape(g.buffer(3, .f32, 64 * 64), &.{ 64, 64 }), &.{ 1, 0 });
    const a3 = try g.permute(try g.expand(try g.permute(bt, &.{ 1, 0 }), &.{64}), &.{ 1, 2, 0 });
    const b3 = try g.permute(try g.expand(at, &.{64}), &.{ 1, 0, 2 });
    const sch2 = try schedule(&g, &.{try g.reduce(try g.mul(b3, a3), .add, 1)});
    var s2 = Sched.init(&g, sch2.calls[0].src[0]);
    const mt2 = try tcMatch(&s2, mma_m16n8k16);
    try t.expect(dependsOn(&g, mt2.a, mt2.m) and dependsOn(&g, mt2.b, mt2.n));
    try t.expect(mt2.m == s2.ranges()[1] and mt2.n == s2.ranges()[0]);
    // 24 isn't a multiple of 16: no padding without TC_OPT=2
    const sch3 = try schedule(&g, &.{try gemm(&g, g.buffer(4, .f32, 24 * 24), g.buffer(5, .f32, 24 * 24), 24)});
    var s3 = Sched.init(&g, sch3.calls[0].src[0]);
    try t.expectError(error.KernelOpt, tcMatch(&s3, mma_m16n8k16));
    try t.expectEqualStrings("tc padding requires opt_level >= 2", s3.why);
    // M = N = 16, K = 8: only K fails to divide
    const a4 = try g.reshape(g.buffer(6, .f32, 16 * 8), &.{ 16, 8 });
    const b4 = try g.reshape(g.buffer(7, .f32, 8 * 16), &.{ 8, 16 });
    const p4 = try g.mul(try g.permute(try g.expand(try g.permute(a4, &.{ 1, 0 }), &.{16}), &.{ 1, 2, 0 }), try g.permute(try g.expand(b4, &.{16}), &.{ 1, 0, 2 }));
    var s4 = Sched.init(&g, (try schedule(&g, &.{try g.reduce(p4, .add, 1)})).calls[0].src[0]);
    try t.expectError(error.KernelOpt, tcMatch(&s4, mma_m16n8k16));
    // an elementwise product has no reduce at all
    const x = g.buffer(8, .f32, 256);
    var s5 = Sched.init(&g, (try schedule(&g, &.{try g.mul(x, x)})).calls[0].src[0]);
    try t.expectError(error.KernelOpt, tcMatch(&s5, mma_m16n8k16));
    try t.expectEqualStrings("no reduce ops for TensorCore", s5.why);
    // x[i] * x[i] summed: no M or N to put on the tensor core
    var s6 = Sched.init(&g, (try schedule(&g, &.{try g.reduce(try g.mul(x, x), .add, 1)})).calls[0].src[0]);
    try t.expectError(error.KernelOpt, tcMatch(&s6, mma_m16n8k16));
}

fn toHalf(x: f32) f32 {
    return @floatCast(@as(f16, @floatCast(x)));
}

test "on your GPU's tensor cores" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const n = 2048;
    const a = g.buffer(0, .f32, n * n);
    const b = g.buffer(1, .f32, n * n);
    const c = try gemm(&g, a, b, n);
    const sch = try schedule(&g, &.{c});
    // rendering needs no GPU
    var s = Sched.init(&g, sch.calls[0].src[0]);
    var src: std.Io.Writer.Allocating = .init(g.alloc);
    const dims = try renderTc(&s, mma_m16n8k16, 1, 1, &src.writer);
    try t.expectEqual(GpuDims{ .blocks = n / 16 * n / 8 / 4, .threads = 128 }, dims);
    try t.expect(std.mem.indexOf(u8, src.written(), mma_m16n8k16.instr) != null);
    const ptx = try compilePtx(g.alloc, src.written(), "sm_80");
    try t.expect(std.mem.indexOf(u8, ptx, "mma.sync") != null);

    var gpu = Gpu.open() catch return error.SkipZigTest;
    if (gpu.attribute(75) < 8) return error.SkipZigTest; // compute capability 8.0+ for this mma
    var rn = GpuRun.init(&g, &gpu);
    defer rn.deinit();
    const av = try g.alloc.alloc(f32, n * n);
    const bv = try g.alloc.alloc(f32, n * n);
    const cv = try g.alloc.alloc(f32, n * n);
    var prng = std.Random.DefaultPrng.init(5);
    for (av, bv) |*p, *q| {
        p.* = prng.random().float(f32) - 0.5;
        q.* = prng.random().float(f32) - 0.5;
    }
    try gpu.upload(try rn.address(a), av);
    try gpu.upload(try rn.address(b), bv);
    const flops = 2.0 * @as(f64, n) * n * n;
    std.debug.print("\n{d}x{d} matmul on your GPU's tensor cores, from your compiler (f32 in, f16 multiplies, f32 sums):\n", .{ n, n });
    for ([_][2]usize{ .{ 1, 1 }, .{ 2, 2 }, .{ 2, 4 }, .{ 4, 4 } }) |up| {
        var s2 = Sched.init(&g, sch.calls[0].src[0]);
        var text: std.Io.Writer.Allocating = .init(g.alloc);
        const d2 = try renderTc(&s2, mma_m16n8k16, up[0], up[1], &text.writer);
        var kn: GpuRun.Kernel = .{ .f = try gpu.function(try compilePtx(g.alloc, text.written(), "sm_80"), "kernel"), .dims = d2, .ptrs = undefined, .n = 3, .source = text.written() };
        for (sch.calls[0].src[1..], 0..) |arg, j| kn.ptrs[j] = try rn.address(arg);
        try gpu.cu.check(gpu.cu.cuMemsetD8_v2(try rn.address(c), 0, n * n * 4));
        const secs = try rn.time(&kn, 3);
        try gpu.download(cv, try rn.address(sch.lower.filled.get(c).?.src[0]));
        // against the CPU, with the inputs rounded to f16 the way the kernel rounds them
        var r = std.Random.DefaultPrng.init(11);
        for (0..32) |_| {
            const i = r.random().uintLessThan(usize, n);
            const j = r.random().uintLessThan(usize, n);
            var want: f64 = 0;
            for (0..n) |k| want += @as(f64, toHalf(av[i * n + k])) * toHalf(bv[k * n + j]);
            try t.expectApproxEqAbs(want, cv[i * n + j], 1e-2);
        }
        std.debug.print("  {d}x{d} tiles per warp: {d:>8.3} ms  {d:>6.2} TFLOPS\n", .{ up[0], up[1], secs * 1e3, flops / secs * 1e-12 });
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

//@include shift_to

//@include expander

//@include cuda

//@include gpu_kernel

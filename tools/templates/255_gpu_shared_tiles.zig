//
// zig test flags: -lc
//
// ─── Exercise 255: staging tiles in shared memory ─────────────────────
//
// 204's "tiled" and "blocked" matmuls copied a tile of A and of B into
// shared memory, waited, and multiplied out of it. 253's compiler-made
// blocked matmul doesn't: every thread loads its own A and B values, and
// the L1 cache catches the reuse between the threads of a block. This
// exercise makes the compiler stage the tiles itself, and then measures
// whether that was worth it.
//
// Which loads to stage? The same test as 253's expand axes: a load whose
// index doesn't depend on some LOCAL range is read by every thread along
// that range. A[i, k] is the same for all 16 threads along j. Staged, it's
// loaded from global memory once per block, not once per thread.
//
// The reduce range k is split first, k = ko * TK + ki, with ki a plain
// LOOP (tinygrad's split targets have no LOOP piece; we add one here).
// Then, for each staged load INDEX(p, e):
//
//   the tile      every value e takes as its LOCAL ranges and ki run
//                 through their sizes, for this block and this ko. Its
//                 ranges, in slot order, give a flat position:
//                 f = sum of range * (the sizes of the later tile ranges);
//   the copy      the block's threads share it: thread lid copies
//                 elements f = lid, lid + T, lid + 2T, ... (T threads).
//                 Each f is turned back into range values with 208's DIV
//                 and MOD, and those go into e: tile[f] = p[e(those)];
//   the use       INDEX(p, e) becomes tile[f(the ranges)], a read from
//                 shared memory.
//
// and the loop becomes
//
//     for ko:
//         copy every tile                       (global -> shared)
//         __syncthreads();                      read after write  (254)
//         for ki: acc += ... from the tiles     (shared -> registers)
//         __syncthreads();                      write after read (254)
//
// This is a STAGE into AddrSpace.LOCAL, which tinygrad lowers the same way
// (add_local_buffer in tinygrad/codegen/__init__.py, with the barriers
// added by add_raw_barrier and add_war_barrier). At tinygrad 411dd8d no
// opt asks for it for a matmul's inputs; tinygrad's matmuls rely on the
// cache and, where they exist, tensor cores (257). 10-411's week 7 asks
// for LOCAL memory in the spec itself.
//
// The tiles must fit: a block gets at most 48 KB of static shared memory
// in CUDA (tinygrad's shared_max is the same 49152 bytes), or the compiler
// refuses, as tinygrad does ("exceeds maximum shared memory size").
//
// Predict before you run it: will the staged kernel beat 253's? Global
// loads fall by a factor of 16, but 253's were mostly L1 hits already.
//
// YOUR TASK: which loads to stage, the copy, the use, and the barriers.
//
const std = @import("std");

const smem_max = 49152; // bytes, per block

/// Split the reduce range r into r * amt + (a new LOOP range of amt).
fn splitLoop(s: *Sched, r: *const UOp, amt: usize) OptError!*const UOp {
    const g = s.g;
    const n: usize = @intCast(r.src[0].intValue().?);
    try s.check(amt > 1 and n % amt == 0, "amt can't divide the range");
    const new = g.range(amt, s.nextSlot());
    const old = g.range(n / amt, r.arg.int);
    s.types.put(new.arg.int, .loop) catch @panic("out of memory");
    var map = Subst.init(g.alloc);
    map.put(r, try g.add(try g.mul(old, g.int(@intCast(amt))), new)) catch @panic("out of memory");
    s.ast = try flattenRanges(g, try substitute(g, s.ast, &map));
    return new;
}

/// A load worth staging: it walks ki, and some LOCAL range doesn't change it.
fn worthStaging(s: *Sched, ld: *const UOp, ki: *const UOp) bool {
    if (!dependsOn(s.g, ld.src[1], ki)) return false;
    for (s.ranges()) |r| {
        if (s.typeOf(r) == .local and ⟪!dependsOn(s.g, ld.src[1], r)|||???⟫) return true;
    }
    return false;
}

/// How far the address moves when r goes up by one (the others held at 0).
fn strideOf(g: *Graph, e: *const UOp, r: *const UOp) i64 {
    var at: [2]i64 = undefined;
    for (&at, 0..) |*v, rv| {
        var map = Subst.init(g.alloc); // a fresh one: substitute() remembers what it did in it
        for (toposort(g, e, false)) |u| {
            if (u.op == .range) map.put(u, g.int(if (u == r) @intCast(rv) else 0)) catch @panic("out of memory");
        }
        v.* = (symbolic(g, substitute(g, e, &map) catch unreachable) catch unreachable).intValue().?;
    }
    return at[1] - at[0];
}

/// The ranges a staged load's tile spans, its LOCAL ranges and ki, ordered
/// like memory: the largest stride first, so the last one walks along it.
fn tileRanges(s: *Sched, ld: *const UOp, ki: *const UOp) []const *const UOp {
    var out: std.ArrayList(*const UOp) = .empty;
    for (s.ranges()) |r| {
        if ((s.typeOf(r) == .local or r == ki) and dependsOn(s.g, ld.src[1], r)) out.append(s.g.alloc, r) catch @panic("out of memory");
    }
    const Ctx = struct { g: *Graph, e: *const UOp };
    std.mem.sort(*const UOp, out.items, Ctx{ .g = s.g, .e = ld.src[1] }, struct {
        fn first(c: Ctx, a: *const UOp, b: *const UOp) bool {
            return ⟪strideOf(c.g, c.e, a) > strideOf(c.g, c.e, b)|||???⟫;
        }
    }.first);
    return out.items;
}

fn sizeOf(r: *const UOp) usize {
    return @intCast(r.src[0].intValue().?);
}

/// A REDUCE over (ko, ki) with its loads staged through shared memory.
fn stagedReduce(k: *GpuKernel, red: *const UOp) RenderError!bool {
    const s = k.s;
    const g = s.g;
    const w = k.r.w;
    var ki: ?*const UOp = null;
    var outer: std.ArrayList(*const UOp) = .empty;
    for (red.src[1..]) |r| {
        if (s.typeOf(r) == .loop) ki = r else outer.append(g.alloc, r) catch @panic("out of memory");
    }
    const inner_range = ki orelse return false; // not split: 195's way
    // the threads of the block, and the outer accumulator, one per lane
    var threads: usize = 1;
    for (s.ranges()) |r| {
        if (s.typeOf(r) == .local) threads *= sizeOf(r);
    }
    const lanes = vectorLanes(g, red.src[0]);
    const op = red.arg.reduce.op;
    const acc = k.r.accs.count();
    k.r.accs.put(red, acc) catch @panic("out of memory"); // reserve its name
    try k.r.indent();
    try w.print("{s} acc{d}[{d}] = {{", .{ CRender.ctype(red.dtype), acc, lanes.len });
    for (lanes, 0..) |_, l| {
        if (l > 0) try w.writeAll(", ");
        try k.r.expr(identityConst(g, op, red.dtype));
    }
    try w.writeAll("};\n");
    for (outer.items) |r| try k.r.openLoop(r);
    // copy each staged load's tile, and remember where its reads go
    var map = Subst.init(g.alloc);
    var fresh: i64 = 1000 + @as(i64, @intCast(k.tmp)) * 100;
    for (toposort(g, red.src[0], false)) |ld| {
        if (ld.op != .index or ld.src[0].op != .param or !worthStaging(s, ld, inner_range)) continue;
        const rs = tileRanges(s, ld, inner_range);
        var size: usize = 1;
        for (rs) |r| size *= sizeOf(r);
        try s.check(k.smem + size * 4 <= smem_max, "exceeds maximum shared memory size");
        const tile = g.local(@intCast(300 + k.tmp), ld.dtype, size);
        k.tmp += 1;
        k.smem += size * 4;
        try k.r.indent();
        try w.print("static SHARED {s} p{d}[{d}];\n", .{ CRender.ctype(ld.dtype), tile.arg.param.slot, size });
        // the copy: thread lid takes f = lid, lid + threads, ...
        try k.r.indent();
        try w.print("for (int f = lid; f < {d}; f += {d}) {{\n", .{ size, ⟪threads|||???⟫ });
        k.r.depth += 1;
        var at = Subst.init(g.alloc); // each tile range -> its value at f
        var after: usize = size;
        for (rs) |r| {
            after /= sizeOf(r);
            const v = g.range(sizeOf(r), fresh);
            fresh += 1;
            try k.r.indent();
            try w.print("int r{d} = (f / {d}) % {d};\n", .{ v.arg.int, ⟪after, sizeOf(r)|||???⟫ });
            at.put(r, v) catch @panic("out of memory");
        }
        try k.r.indent();
        try w.print("p{d}[f] = ", .{tile.arg.param.slot});
        try k.r.expr(try substitute(g, ld, &at));
        try w.writeAll(";\n");
        try k.r.closeLoop();
        // the use: tile[f(ranges)]
        var flat = g.int(0);
        for (rs) |r| flat = ⟪try g.add(try g.mul(flat, g.int(@intCast(sizeOf(r)))), r)|||???⟫;
        map.put(ld, try g.index(tile, &.{try symbolic(g, flat)})) catch @panic("out of memory");
    }
    try k.r.indent();
    ⟪try w.writeAll("__syncthreads();\n");|||???;⟫
    // the inner loop, out of shared memory, then into the outer accumulators
    const inner = try g.new(.reduce, &.{ try substitute(g, red.src[0], &map), inner_range }, red.arg);
    try k.r.reduceStmt(inner);
    const in_acc = k.r.accs.get(inner).?;
    const vector = red.src[0].op == .stack;
    for (0..lanes.len) |l| {
        var a_buf: [32]u8 = undefined;
        var b_buf: [32]u8 = undefined;
        const a = (if (vector) std.fmt.bufPrint(&a_buf, "acc{d}[{d}]", .{ acc, l }) else std.fmt.bufPrint(&a_buf, "acc{d}[0]", .{acc})) catch unreachable;
        const b = (if (vector) std.fmt.bufPrint(&b_buf, "acc{d}[{d}]", .{ in_acc, l }) else std.fmt.bufPrint(&b_buf, "acc{d}", .{in_acc})) catch unreachable;
        try k.r.indent();
        switch (op) {
            .max => try w.print("{s} = {s}({s}, {s});\n", .{ a, if (red.dtype.isFloat()) "fmax2" else "imax2", a, b }),
            else => try w.print("{s} = {s} {s} {s};\n", .{ a, a, if (op == .add) "+" else "*", b }),
        }
    }
    // nobody refills a tile while another thread still reads it
    try k.r.indent();
    ⟪try w.writeAll("__syncthreads();\n");|||???;⟫
    for (outer.items) |_| try k.r.closeLoop();
    if (!vector) {
        // a scalar reduce is read as accN, not accN[0]: give it that name
        const scalar = k.r.accs.count();
        try k.r.indent();
        try w.print("{s} acc{d} = acc{d}[0];\n", .{ CRender.ctype(red.dtype), scalar, acc });
        k.r.accs.put(red, scalar) catch @panic("out of memory");
    }
    return true;
}

const stage_hooks: Hooks = .{ .reduce = stagedReduce };

const t = std.testing;

fn gemm(g: *Graph, a_buf: *const UOp, b_buf: *const UOp, n: usize) !*const UOp {
    const a = try g.reshape(a_buf, &.{ n, n });
    const b = try g.reshape(b_buf, &.{ n, n });
    const a3 = try g.permute(try g.expand(try g.permute(a, &.{ 1, 0 }), &.{n}), &.{ 1, 2, 0 });
    const b3 = try g.permute(try g.expand(b, &.{n}), &.{ 1, 0, 2 });
    return g.reduce(try g.mul(a3, b3), .add, 1);
}

const Plan = struct { local: usize = 16, up: usize = 1, tk: usize = 0 };

/// 253's matmul layout (locals, then upcasts), with k split by tk to stage.
fn planned(g: *Graph, call: *const UOp, p: Plan) !Sched {
    var s = Sched.init(g, call.src[0]);
    toGlobal(&s);
    const rs = s.ranges();
    const i = try s.shiftTo(rs[0], p.local, .local, false);
    const j = try s.shiftTo(rs[1], p.local, .local, false);
    if (p.up > 1) {
        _ = try s.shiftTo(i.old, p.up, .upcast, false);
        _ = try s.shiftTo(j.old, p.up, .upcast, false);
    }
    if (p.tk > 1) _ = try splitLoop(&s, rs[2], p.tk);
    s.ast = try expandAll(&s);
    return s;
}

fn rendered(g: *Graph, s: *Sched) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(g.alloc);
    _ = try renderGpu(s, &out.writer, stage_hooks);
    return out.written();
}

test "which loads get staged" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const sch = try schedule(&g, &.{try gemm(&g, g.buffer(0, .f32, 64 * 64), g.buffer(1, .f32, 64 * 64), 64)});
    var s = try planned(&g, sch.calls[0], .{ .tk = 16 });
    var ki: *const UOp = undefined;
    for (s.ranges()) |r| {
        if (s.typeOf(r) == .loop) ki = r;
    }
    const loads = loadsOf(&s);
    try t.expectEqual(2, loads.len);
    // both A and B: each misses one of the two local ranges
    for (loads) |ld| {
        try t.expect(worthStaging(&s, ld, ki));
        try t.expectEqual(2, tileRanges(&s, ld, ki).len); // one local and ki: 16 x 16
    }
    // with only j local, B depends on it and A doesn't: only A is staged
    var s2 = Sched.init(&g, sch.calls[0].src[0]);
    toGlobal(&s2);
    _ = try s2.shiftTo(s2.ranges()[1], 16, .local, false);
    const ki2 = try splitLoop(&s2, s2.ranges()[2], 8);
    var staged: usize = 0;
    for (loadsOf(&s2)) |ld| {
        if (!worthStaging(&s2, ld, ki2)) continue;
        staged += 1;
        try t.expect(!dependsOn(&g, ld.src[1], s2.ranges()[3])); // the j local
    }
    try t.expectEqual(1, staged);
    // a load that doesn't walk ki (a bias, say) never is
    const bias = try g.index(g.param(7, .f32, 64), &.{s2.ranges()[0]});
    try t.expect(!worthStaging(&s2, bias, ki2));
}

test "the staged kernel, as CUDA" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const sch = try schedule(&g, &.{try gemm(&g, g.buffer(0, .f32, 32 * 32), g.buffer(1, .f32, 32 * 32), 32)});
    var s = try planned(&g, sch.calls[0], .{ .local = 4, .tk = 8 });
    const c = try rendered(&g, &s);
    try t.expectEqualStrings(c_helpers ++
        \\KERNEL void kernel(float *p0, float *p1, float *p2) {
        \\  int bid = blockIdx_x, lid = threadIdx_x;
        \\  int r0 = (bid / 8) % 8;
        \\  int r1 = (bid / 1) % 8;
        \\  int r3 = (lid / 4) % 4;
        \\  int r4 = (lid / 1) % 4;
        \\  float acc0[1] = {0.0f};
        \\  for (int r2 = 0; r2 < 4; r2++) {
        \\    static SHARED float p300[32];
        \\    for (int f = lid; f < 32; f += 16) {
        \\      int r1000 = (f / 8) % 4;
        \\      int r1001 = (f / 1) % 8;
        \\      p300[f] = p1[((((r0 * 4) + r1000) * 32) + ((r2 * 8) + r1001))];
        \\    }
        \\    static SHARED float p301[32];
        \\    for (int f = lid; f < 32; f += 16) {
        \\      int r1002 = (f / 4) % 8;
        \\      int r1003 = (f / 1) % 4;
        \\      p301[f] = p2[((((r2 * 8) + r1002) * 32) + ((r1 * 4) + r1003))];
        \\    }
        \\    __syncthreads();
        \\    float acc1 = 0.0f;
        \\    for (int r5 = 0; r5 < 8; r5++) {
        \\      acc1 = acc1 + (p300[((r3 * 8) + r5)] * p301[((r5 * 4) + r4)]);
        \\    }
        \\    acc0[0] = acc0[0] + acc1;
        \\    __syncthreads();
        \\  }
        \\  float acc2 = acc0[0];
        \\  p0[((((r0 * 4) + r3) * 32) + ((r1 * 4) + r4))] = acc2;
        \\}
        \\
    , c);
}

test "the tiles must fit in shared memory" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const sch = try schedule(&g, &.{try gemm(&g, g.buffer(0, .f32, 512 * 512), g.buffer(1, .f32, 512 * 512), 512)});
    // 4 + 4 lanes, each a 16 x tk tile: tk = 64 is 8 * 16 * 64 * 4 = 32 KB, fine...
    var ok = try planned(&g, sch.calls[0], .{ .up = 4, .tk = 64 });
    _ = try rendered(&g, &ok);
    // ...tk = 128 is 64 KB, too much
    var big = try planned(&g, sch.calls[0], .{ .up = 4, .tk = 128 });
    try t.expectError(error.KernelOpt, rendered(&g, &big));
    try t.expectEqualStrings("exceeds maximum shared memory size", big.why);
    // 48 KB exactly is allowed: 12 tiles of 16 x 64
    var s = Sched.init(&g, sch.calls[0].src[0]);
    toGlobal(&s);
    const rs = s.ranges();
    const i = try s.shiftTo(rs[0], 16, .local, false);
    _ = try s.shiftTo(rs[1], 16, .local, false);
    _ = try s.shiftTo(i.old, 8, .upcast, false);
    const j = s.ranges()[1];
    _ = try s.shiftTo(j, 4, .upcast, false);
    _ = try splitLoop(&s, rs[2], 64);
    s.ast = try expandAll(&s);
    try t.expectEqual(12, std.mem.count(u8, try rendered(&g, &s), "static SHARED float"));
}

test "on your GPU: 253's blocked matmul, staged and not" {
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
    const plans = [_]Plan{ .{}, .{ .tk = 16 }, .{ .up = 4 }, .{ .up = 4, .tk = 16 }, .{ .up = 4, .tk = 32 } };
    var tflops: [plans.len]f64 = undefined;
    for (plans, &tflops) |p, *tf| {
        var s = try planned(&g, sch.calls[0], p);
        var kn = try rn.prepare(sch.calls[0], &s, stage_hooks);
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
        std.debug.print("  locals 16x16, upcast {d}x{d}, {s:<17} {d:>8.3} ms  {d:>6.2} TFLOPS\n", .{ p.up, p.up, if (p.tk > 0) try std.fmt.allocPrint(g.alloc, "staged, TK = {d}", .{p.tk}) else "not staged", secs * 1e3, tf.* });
    }
    // without register blocking, staging is 204's "tiled" vs 253's locals
    try t.expect(tflops[1] > tflops[0]);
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

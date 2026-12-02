//
// zig test flags: -lc
//
// ─── Exercise 254: GROUP: a reduce shared by a block ──────────────────
//
// 253 handed out OUTPUTS to threads. A reduce with few outputs and a long
// loop gets few threads that way: 64 row sums of 1M columns are 64 threads
// on a GPU that wants tens of thousands. The fix is to hand out pieces of
// the REDUCE as well, and that's where shared memory comes in.
//
// In tinygrad it's the same SPLIT as always, with type LOCAL, on a reduce
// range (the old OptOps.GROUP). The hand-coded heuristic does it when the
// outputs are few (at most 2048) and stops there (heuristic.py, "are we
// grouping?"): Opt(OptOps.SPLIT, first reduce axis, (16, LOCAL, top=True)).
// Then the compiler has to make it correct (fix_group_for_reduce in
// tinygrad/codegen/__init__.py, then gpudims.py):
//
//   1. each thread reduces ITS share: the reduce over every range but the
//      local one, into its own accumulator (a register);
//   2. each thread writes that partial into a LOCAL buffer (tinygrad:
//      AddrSpace.LOCAL; CUDA: __shared__), one slot per thread, at lid;
//   3. a BARRIER: nobody may read a slot before its thread has written it.
//      tinygrad inserts it by rule (add_raw_barrier): a load from LOCAL
//      memory that comes AFTER a store to LOCAL memory needs one;
//   4. every thread reduces the 16 slots of its group (the threads that
//      differ only in the group range: lid with the group's part taken
//      out, plus g * its stride, for g = 0..15);
//   5. the result's STORE doesn't use the group range, so 16 threads would
//      write it: only the one with group range 0 does (gpudims.py gates a
//      store on every local range missing from its index).
//
// Why does EVERY thread do step 4, and not just the one that stores? A
// barrier must be reached by all threads of the block. A barrier inside
// `if (r == 0)` is reached by 1 in 16, and the block hangs. So the work is
// done everywhere and only the store is gated: wasted adds are cheap,
// a deadlock isn't.
//
// And a second barrier rule (add_war_barrier): if the whole thing sits
// inside a loop, the next iteration's step 2 overwrites slots that a slow
// thread may still be reading in step 4. Write after read: one more
// barrier, at the end of the loop body. Outside any loop it isn't needed.
//
// Predict, before the GPU test runs: which split is faster, top = true
// (thread l sums one solid chunk of the row, l * n/16 onwards) or top =
// false (thread l takes columns l, l + 16, l + 32, ...)? One of them
// reads memory the way 202 says a GPU wants it read.
//
// It's 203's shared-memory reduction, decided and written by your compiler.
// (203's tree halves the threads each step; tinygrad's every-thread loop
// is simpler, and with 16 slots per group just as quick.)
//
// YOUR TASK: the grouping rule in groupOpt(), the steps of groupReduce(),
// and the store's gate.
//
const std = @import("std");

//@export group_reduce
/// tinygrad's "are we grouping?": with at most 2048 outputs, split the first
/// reduce range that allows it 16 ways, LOCAL. Returns whether it did.
/// (tinygrad uses top = true; the tests measure both.)
fn groupOpt(s: *Sched, top: bool) OptError!bool {
    var outputs: usize = 1;
    for (s.ranges()) |r| {
        if (!s.isReduce(r)) outputs *= @intCast(r.src[0].intValue().?);
    }
    if (⟪outputs > 2048|||???⟫) return false;
    for (s.ranges()) |r| {
        if (!s.isReduce(r) or s.typeOf(r) != .weak) continue;
        _ = s.shiftTo(r, 16, ⟪.local, top|||???⟫) catch continue;
        return true;
    }
    return false;
}

/// How far apart, in lid, two threads are that differ by one in local range r.
fn localStride(s: *Sched, r: *const UOp) usize {
    var stride: usize = 1;
    for (s.ranges()) |x| {
        if (s.typeOf(x) == .local and x.arg.int > r.arg.int) stride *= @intCast(x.src[0].intValue().?);
    }
    return stride;
}

fn blockThreads(s: *Sched) usize {
    var n: usize = 1;
    for (s.ranges()) |x| {
        if (s.typeOf(x) == .local) n *= @intCast(x.src[0].intValue().?);
    }
    return n;
}

/// `name = name op (rhs)`, the way 195 writes a reduce's step; rhs comes next.
fn combineStart(k: *GpuKernel, name: usize, op: Op, dtype: DType) RenderError!void {
    try k.r.indent();
    switch (op) {
        .max => try k.r.w.print("acc{d} = {s}(acc{d}, ", .{ name, if (dtype.isFloat()) "fmax2" else "imax2", name }),
        else => try k.r.w.print("acc{d} = acc{d} {s} ", .{ name, name, if (op == .add) "+" else "*" }),
    }
}

/// A REDUCE over a LOCAL range, through shared memory. (fix_group_for_reduce)
fn groupReduce(k: *GpuKernel, red: *const UOp) RenderError!bool {
    const s = k.s;
    const g = s.g;
    const w = k.r.w;
    var groups: std.ArrayList(*const UOp) = .empty;
    var loops: std.ArrayList(*const UOp) = .empty;
    for (red.src[1..]) |r| {
        if (s.typeOf(r) == .local) groups.append(g.alloc, r) catch @panic("out of memory") else loops.append(g.alloc, r) catch @panic("out of memory");
    }
    if (groups.items.len == 0) return false; // an ordinary reduce: 195 renders it
    try s.check(red.src[0].op != .stack, "can't group a vector reduce");
    const op = red.arg.reduce.op;
    // 1. this thread's share: every range but the group's
    const partial = try g.new(.reduce, std.mem.concat(g.alloc, *const UOp, &.{ red.src[0..1], ⟪loops.items|||???⟫ }) catch @panic("out of memory"), red.arg);
    try k.r.reduceStmt(partial);
    const mine = k.r.accs.get(partial).?;
    // 2. into this thread's slot of a shared buffer, and 3. wait for everyone
    const buf = k.tmp;
    k.tmp += 1;
    k.smem += blockThreads(s) * 4;
    try k.r.indent();
    try w.print("static SHARED {s} s{d}[{d}];\n", .{ CRender.ctype(red.dtype), buf, blockThreads(s) });
    try k.r.indent();
    try w.print("s{d}[{s}] = acc{d};\n", .{ buf, ⟪"lid"|||???⟫, mine });
    try k.r.indent();
    ⟪try w.writeAll("__syncthreads();\n");|||???;⟫
    // 4. every thread combines its group's slots
    const out = k.r.accs.count();
    try k.r.indent();
    try w.print("{s} acc{d} = ", .{ CRender.ctype(red.dtype), out });
    try k.r.expr(identityConst(g, op, red.dtype));
    try w.writeAll(";\n");
    for (groups.items, 0..) |r, i| {
        try k.r.indent();
        try w.print("for (int g{d}_{d} = 0; g{d}_{d} < {d}; g{d}_{d}++) {{\n", .{ buf, i, buf, i, r.src[0].intValue().?, buf, i });
        k.r.depth += 1;
    }
    try combineStart(k, out, op, red.dtype);
    try w.print("s{d}[lid", .{buf});
    for (groups.items, 0..) |r, i| {
        const st = localStride(s, r);
        try w.print(" - r{d} * {d} + g{d}_{d} * {d}", .{ r.arg.int, ⟪st, buf, i, st|||???⟫ });
    }
    try w.writeAll(if (op == .max) "]);\n" else "];\n");
    for (groups.items) |_| try k.r.closeLoop();
    // inside a loop, the next iteration would overwrite slots still being read
    if (⟪k.r.depth > 1|||???⟫) {
        try k.r.indent();
        try w.writeAll("__syncthreads();\n");
    }
    k.r.accs.put(red, out) catch @panic("out of memory");
    return true;
}

/// 5. a store that doesn't use every LOCAL range is written by one thread only.
fn storeGuard(k: *GpuKernel, store: *const UOp) RenderError!bool {
    const s = k.s;
    var first = true;
    for (s.ranges()) |r| {
        if (s.typeOf(r) != .local or ⟪dependsOn(s.g, store.src[0], r)|||???⟫) continue;
        try k.r.w.print("{s}r{d} == 0", .{ if (first) "if (" else " && ", r.arg.int });
        first = false;
    }
    if (!first) try k.r.w.writeAll(") ");
    return !first;
}

const group_hooks: Hooks = .{ .reduce = groupReduce, .guard = storeGuard };
//@end

const t = std.testing;

/// The sum of each row of a rows x cols matrix.
fn rowSums(g: *Graph, x: *const UOp, rows: usize, cols: usize) !*const UOp {
    return g.reduce(try g.permute(try g.reshape(x, &.{ rows, cols }), &.{ 1, 0 }), .add, 1);
}

fn gemm(g: *Graph, a_buf: *const UOp, b_buf: *const UOp, n: usize) !*const UOp {
    const a = try g.reshape(a_buf, &.{ n, n });
    const b = try g.reshape(b_buf, &.{ n, n });
    const a3 = try g.permute(try g.expand(try g.permute(a, &.{ 1, 0 }), &.{n}), &.{ 1, 2, 0 });
    const b3 = try g.permute(try g.expand(b, &.{n}), &.{ 1, 0, 2 });
    return g.reduce(try g.mul(a3, b3), .add, 1);
}

fn scheduled(g: *Graph, y: *const UOp) !Sched {
    const sch = try schedule(g, &.{y});
    try t.expectEqual(1, sch.calls.len);
    var s = Sched.init(g, sch.calls[0].src[0]);
    toGlobal(&s);
    return s;
}

test "tinygrad groups when the outputs are few" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    // 2048 row sums: few enough. The reduce range splits 16 ways, LOCAL
    var s = try scheduled(&g, try rowSums(&g, g.buffer(0, .f32, 2048 * 64), 2048, 64));
    try t.expect(try groupOpt(&s, true));
    const rs = s.ranges(); // rows, the reduce's loop (64 / 16), the new group range
    try t.expectEqual(3, rs.len);
    try t.expectEqual(.global, s.typeOf(rs[0]));
    try t.expectEqual(4, rs[1].src[0].intValue().?);
    try t.expectEqual(.local, s.typeOf(rs[2]));
    try t.expectEqual(16, rs[2].src[0].intValue().?);
    try t.expect(s.isReduce(rs[1]) and s.isReduce(rs[2]));
    // 2049 aren't
    var many = try scheduled(&g, try rowSums(&g, g.buffer(1, .f32, 2049 * 64), 2049, 64));
    try t.expect(!try groupOpt(&many, true));
    // nor is a 64x64 matmul's 4096
    var mm = try scheduled(&g, try gemm(&g, g.buffer(2, .f32, 4096), g.buffer(3, .f32, 4096), 64));
    try t.expect(!try groupOpt(&mm, true));
    // a reduce of 24 can't split 16 ways: no group
    var odd = try scheduled(&g, try rowSums(&g, g.buffer(4, .f32, 8 * 24), 8, 24));
    try t.expect(!try groupOpt(&odd, true));
    // top decides who reads what: thread l reads column l * 4 + c (top), or c * 16 + l
    for ([_]bool{ true, false }) |top| {
        var s2 = try scheduled(&g, try rowSums(&g, g.buffer(5, .f32, 2 * 64), 2, 64));
        _ = try groupOpt(&s2, top);
        const r = s2.ranges();
        const col = if (top) try g.add(try g.mul(r[2], g.int(4)), r[1]) else try g.add(try g.mul(r[1], g.int(16)), r[2]);
        var found = false;
        for (loadsOf(&s2)) |ld| found = found or dependsOn(&g, ld.src[1], col);
        try t.expect(found);
    }
}

fn rendered(g: *Graph, s: *Sched) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(g.alloc);
    _ = try renderGpu(s, &out.writer, group_hooks);
    return out.written();
}

test "the grouped reduce, as CUDA" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    var s = try scheduled(&g, try rowSums(&g, g.buffer(0, .f32, 8 * 64), 8, 64));
    _ = try groupOpt(&s, false);
    const c = try rendered(&g, &s);
    try t.expectEqualStrings(c_helpers ++
        \\KERNEL void kernel(float *p0, float *p1) {
        \\  int bid = blockIdx_x, lid = threadIdx_x;
        \\  int r0 = (bid / 1) % 8;
        \\  int r2 = (lid / 1) % 16;
        \\  float acc0 = 0.0f;
        \\  for (int r1 = 0; r1 < 4; r1++) {
        \\    acc0 = acc0 + p1[((r0 * 64) + ((r1 * 16) + r2))];
        \\  }
        \\  static SHARED float s0[16];
        \\  s0[lid] = acc0;
        \\  __syncthreads();
        \\  float acc1 = 0.0f;
        \\  for (int g0_0 = 0; g0_0 < 16; g0_0++) {
        \\    acc1 = acc1 + s0[lid - r2 * 1 + g0_0 * 1];
        \\  }
        \\  if (r2 == 0) p0[r0] = acc1;
        \\}
        \\
    , c);
}

test "a group beside other locals: strides, and the gate names only the missing range" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    // max over 32 of each of 8 x 4 outputs, with the 4 as a LOCAL too
    const x = try g.reshape(g.buffer(0, .f32, 8 * 4 * 32), &.{ 8, 4, 32 });
    var s = try scheduled(&g, try g.reduce(try g.permute(x, &.{ 2, 0, 1 }), .max, 1));
    const rs = s.ranges();
    _ = try s.shiftTo(rs[1], 4, .local, false); // the 4 outputs: all in one block
    try t.expect(try groupOpt(&s, false));
    const c = try rendered(&g, &s);
    // lid = output local * 16 + group: the group's stride is 1, the output's 16
    try t.expect(std.mem.indexOf(u8, c, "static SHARED float s0[64];") != null);
    try t.expect(std.mem.indexOf(u8, c, "acc1 = fmax2(acc1, s0[lid - r4 * 1 + g0_0 * 1]);") != null);
    try t.expect(std.mem.indexOf(u8, c, "float acc1 = -__builtin_inff();") != null);
    // the store uses the output local (r3), so only the group range gates it
    try t.expect(std.mem.indexOf(u8, c, "if (r4 == 0) p0[") != null);
    try t.expect(std.mem.indexOf(u8, c, "r3 == 0") == null);
    // with the group the SLOW piece of lid instead, its stride is 4
    var s2 = try scheduled(&g, try g.reduce(try g.permute(x, &.{ 2, 0, 1 }), .max, 1));
    _ = try groupOpt(&s2, false); // the group range is r3 now...
    _ = try s2.shiftTo(s2.ranges()[1], 4, .local, false); // ...and the output local r4
    const c2 = try rendered(&g, &s2);
    try t.expect(std.mem.indexOf(u8, c2, "s0[lid - r3 * 4 + g0_0 * 4]") != null);
    try t.expect(std.mem.indexOf(u8, c2, "if (r3 == 0) p0[") != null);
}

test "inside a loop, a second barrier" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    // the rows NOT global: they stay a loop around the grouped reduce
    const sch = try schedule(&g, &.{try rowSums(&g, g.buffer(0, .f32, 8 * 64), 8, 64)});
    var s = Sched.init(&g, sch.calls[0].src[0]);
    try t.expect(try groupOpt(&s, false));
    const c = try rendered(&g, &s);
    try t.expectEqual(2, std.mem.count(u8, c, "__syncthreads();"));
    try t.expect(std.mem.indexOf(u8, c, "    }\n    __syncthreads();\n    if (r2 == 0) p0[r0] = acc1;\n  }\n}\n") != null);
    // global rows: no loop around it, one barrier is enough
    var s2 = try scheduled(&g, try rowSums(&g, g.buffer(1, .f32, 8 * 64), 8, 64));
    _ = try groupOpt(&s2, false);
    try t.expectEqual(1, std.mem.count(u8, try rendered(&g, &s2), "__syncthreads();"));
}

fn timeRowSums(g: *Graph, rn: *GpuRun, call: *const UOp, s: *Sched, data: []const f32, out: *const UOp, rows: usize, cols: usize) !f64 {
    const gpu = rn.gpu;
    var kn = try rn.prepare(call, s, group_hooks);
    try gpu.cu.check(gpu.cu.cuMemsetD8_v2(try rn.address(out), 0, rows * 4));
    const secs = try rn.time(&kn, 5);
    const got = try g.alloc.alloc(f32, rows);
    try gpu.download(got, try rn.address(out));
    for (got, 0..) |v, i| {
        var want: f64 = 0;
        for (data[i * cols ..][0..cols]) |d| want += d;
        try t.expectApproxEqAbs(want, v, 1e-2);
    }
    return secs;
}

test "on your GPU: one thread per row, or a group of 16" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const rows = 2048;
    const cols = 8192;
    const x = g.buffer(0, .f32, rows * cols);
    const y = try rowSums(&g, x, rows, cols);
    const sch = try schedule(&g, &.{y});
    const out = sch.lower.filled.get(y).?.src[0];
    var gpu = Gpu.open() catch return error.SkipZigTest;
    var rn = GpuRun.init(&g, &gpu);
    defer rn.deinit();
    const data = try g.alloc.alloc(f32, rows * cols);
    var prng = std.Random.DefaultPrng.init(3);
    for (data) |*v| v.* = prng.random().float(f32) - 0.5;
    try gpu.upload(try rn.address(x), data);
    const bytes: f64 = @floatFromInt(rows * cols * 4);
    std.debug.print("\n{d} row sums of {d}, your compiler on your GPU:\n", .{ rows, cols });
    var secs: [3]f64 = undefined;
    for ([_][]const u8{ "253's locals, no group", "group, top = true", "group, top = false" }, 0..) |name, v| {
        var s = Sched.init(&g, sch.calls[0].src[0]);
        toGlobal(&s);
        if (v == 0) {
            for (localOpts(&s)) |o| _ = try s.shiftTo(o.range, o.size, .local, false);
        } else try t.expect(try groupOpt(&s, v == 1));
        secs[v] = try timeRowSums(&g, &rn, sch.calls[0], &s, data, out, rows, cols);
        std.debug.print("  {s:<24} {d:>7.3} ms  {d:>6.1} GB/s\n", .{ name, secs[v] * 1e3, bytes / secs[v] * 1e-9 });
    }
    // the coalesced group wins clearly (top = true is close to no group at all)
    try t.expect(secs[2] < secs[0] and secs[2] < secs[1]);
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

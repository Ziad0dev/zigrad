//
// ─── Exercise 248: the backward pass is just more kernels ─────────────
//
// 246 and 247 turned a gradient into UOps. Nothing about those UOps is
// special: they're adds, muls, WHEREs, EXPANDs and REDUCEs, the same ops
// as the forward pass. So the backward pass goes through YOUR scheduler
// (192-194), your renderer (195) and zig cc, exactly like forward. That's
// how tinygrad trains: `loss.backward()` builds graph, and the realize
// that follows schedules forward and backward together.
//
// Scheduling them TOGETHER matters. Give schedule() the loss and every
// gradient in one sink: the forward values the backward pass needs
// (relu's input, for its mask; the activations, for the weight
// gradients) are the SAME UOps the loss uses, hash-consed, so rangeify
// sees one graph and computes each once. Schedule them separately and
// the forward pass runs twice. And nobody decides by hand what the
// backward pass "saves": rangeify realizes a forward value when it has
// to (two readers indexing it differently, 192) and recomputes it inline
// when that's cheap (194). In PyTorch, autograd saves tensors; in
// tinygrad, the scheduler decides.
//
// To run a schedule fast, compile it ONCE and run it many times: that is
// what training is, the same kernels every step with new numbers in the
// buffers (tinygrad's TinyJit, 051). Program below does it:
//
//   * every kernel body (a CALL's src[0], 194) becomes one C function,
//     all of them in ONE file, compiled by one zig cc run (195 ran zig cc
//     once per kernel, and paid its start-up cost every time);
//   * two CALLs with the same body (the same UOp: 194 renumbered the
//     PARAMs and ranges so that they would be) share one function;
//   * each CALL's arguments are its buffers, read through any AFTERs
//     (the order is already right: the calls are in schedule order).
//
// YOUR TASK: the sharing of bodies and the arguments in Program, and the
// one schedule for the loss and its gradients in lossAndGrads().
//
const std = @import("std");

//@export c_program
const KernelFn = *const fn ([*]const ?*anyopaque) callconv(.c) void;

/// One kernel body as a C function named kernel<idx> (195's renderC, with a name).
fn renderKernel(g: *Graph, body: *const UOp, idx: usize, w: *std.Io.Writer) std.Io.Writer.Error!void {
    var params: [16]?*const UOp = @splat(null);
    var n: usize = 0;
    for (toposort(g, body, false)) |u| {
        if (u.op != .param) continue;
        params[u.arg.param.slot] = u;
        n = @max(n, u.arg.param.slot + 1);
    }
    try w.print("void kernel{d}(void **b) {{\n", .{idx});
    for (params[0..n], 0..) |p, i| {
        const ty = CRender.ctype(p.?.arg.param.dtype);
        try w.print("  {s} *p{d} = ({s} *)b[{d}];\n", .{ ty, i, ty, i });
    }
    var r: CRender = .{ .g = g, .w = w, .accs = .init(g.alloc) };
    try r.stmt(body);
    try w.writeAll("}\n");
}

/// A schedule (194), compiled once into one shared library, ready to run
/// any number of times. Every BUFFER and ALLOC gets f32 memory, zeros at
/// first, kept for as long as the Program: run it again and the kernels
/// see what the last run left there.
const Program = struct {
    g: *Graph,
    calls: []const *const UOp,
    fns: []KernelFn, //  calls[i] runs fns[i]
    bodies: usize, //    how many different bodies were compiled
    arrays: std.AutoHashMap(*const UOp, []f32),
    lib: std.DynLib,
    tmp: std.testing.TmpDir,

    fn init(g: *Graph, calls: []const *const UOp) !Program {
        const io = std.testing.io;
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var src: std.Io.Writer.Allocating = .init(g.alloc);
        try src.writer.writeAll(c_helpers);
        // one function per distinct body
        var index_of = std.AutoHashMap(*const UOp, usize).init(g.alloc);
        const which = try g.alloc.alloc(usize, calls.len);
        for (calls, which) |c, *k| {
            const gop = try index_of.getOrPut(⟪c.src[0]|||???⟫);
            if (!gop.found_existing) {
                gop.value_ptr.* = index_of.count() - 1;
                try renderKernel(g, c.src[0], gop.value_ptr.*, &src.writer);
            }
            k.* = gop.value_ptr.*;
        }
        try tmp.dir.writeFile(io, .{ .sub_path = "program.c", .data = src.written() });
        var dir_buf: [4096]u8 = undefined;
        const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
        const c_path = try std.fs.path.join(g.alloc, &.{ dir, "program.c" });
        const so_path = try std.fs.path.join(g.alloc, &.{ dir, "program.so" });
        const result = try std.process.run(g.alloc, io, .{
            .argv = &.{ "zig", "cc", "-O3", "-march=native", "-shared", "-fPIC", "-nostdlib", c_path, "-o", so_path },
        });
        if (result.term != .exited or result.term.exited != 0) {
            std.debug.print("zig cc failed:\n{s}\n", .{result.stderr});
            return error.CompileFailed;
        }
        var lib = try std.DynLib.open(so_path);
        errdefer lib.close();
        const fns = try g.alloc.alloc(KernelFn, calls.len);
        for (fns, which) |*f, k| {
            const name = try std.fmt.allocPrintSentinel(g.alloc, "kernel{d}", .{k}, 0);
            f.* = lib.lookup(KernelFn, name) orelse return error.KernelNotFound;
        }
        return .{ .g = g, .calls = calls, .fns = fns, .bodies = index_of.count(), .arrays = .init(g.alloc), .lib = lib, .tmp = tmp };
    }

    fn deinit(p: *Program) void {
        p.lib.close();
        p.tmp.cleanup();
    }

    /// The memory of a BUFFER or ALLOC, or of whatever buffer an AFTER is.
    fn array(p: *Program, u: *const UOp) []f32 {
        var buf = u;
        while (buf.op == .after) buf = ⟪buf.src[0]|||???⟫;
        const gop = p.arrays.getOrPut(buf) catch @panic("out of memory");
        if (!gop.found_existing) {
            gop.value_ptr.* = p.g.alloc.alloc(f32, prod(buf.shape)) catch @panic("out of memory");
            @memset(gop.value_ptr.*, 0);
        }
        return gop.value_ptr.*;
    }

    /// Run every kernel once, in schedule order.
    fn run(p: *Program) void {
        for (p.calls, p.fns) |c, f| {
            var ptrs: [16]?*anyopaque = undefined;
            for (c.src[1..], 0..) |arg, j| ptrs[j] = ⟪p.array(arg).ptr|||???⟫;
            f(&ptrs);
        }
    }
};
//@end

/// The loss and its gradient for each param, scheduled as ONE graph.
/// Returns the schedule; outputs[0] is the loss, outputs[1..] the
/// gradients, in the order of params.
fn lossAndGrads(g: *Graph, loss: *const UOp, params: []const *const UOp) !struct { calls: []const *const UOp, lower: Lower, outputs: []const *const UOp } {
    const grads = try gradient(g, loss, g.float(1), params);
    const outputs = try std.mem.concat(g.alloc, *const UOp, &.{ &.{loss}, grads });
    const s = try schedule(g, ⟪outputs|||???⟫);
    return .{ .calls = s.calls, .lower = s.lower, .outputs = outputs };
}

const t = std.testing;

/// What an output's numbers end up in, after the program has run.
fn resultOf(p: *Program, lower: Lower, out: *const UOp) []f32 {
    return p.array(lower.filled.get(out).?);
}

/// A two-layer MLP, the leading-axis way (195's gemm): x [batch, in],
/// w1 [in, hidden], b1 [hidden], w2 [hidden, out]. Returns relu(x w1 + b1) w2.
fn mlp(g: *Graph, x: *const UOp, w1: *const UOp, b1: *const UOp, w2: *const UOp) !*const UOp {
    const h = try g.add(try matmul(g, x, w1), try g.expand(b1, &.{x.shape[0]}));
    return matmul(g, try g.alu(.max, &.{ h, try full(g, 0, h.shape) }), w2);
}

//@export matmul
/// a [m, k] times b [k, n]: line both up as [k, m, n], multiply, reduce k.
fn matmul(g: *Graph, a: *const UOp, b: *const UOp) !*const UOp {
    const m = a.shape[0];
    const n = b.shape[1];
    const a3 = try g.permute(try g.expand(try g.permute(a, &.{ 1, 0 }), &.{n}), &.{ 1, 2, 0 });
    const b3 = try g.permute(try g.expand(b, &.{m}), &.{ 1, 0, 2 });
    return g.reduce(try g.mul(a3, b3), .add, 1);
}
//@end

fn sumAll(g: *Graph, x: *const UOp) !*const UOp {
    var l = x;
    while (l.shape.len > 0) l = try g.reduce(l, .add, 1);
    return l;
}

fn fill(rand: std.Random, xs: []f32, scale: f32) void {
    for (xs) |*v| v.* = (rand.float(f32) * 2 - 1) * scale;
}

test "two kernels with the same body are compiled once" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    // relu of two different buffers: the same kernel, with different arguments
    const a = g.buffer(0, .f32, 8);
    const b = g.buffer(1, .f32, 8);
    const ra = try g.alu(.max, &.{ a, try full(&g, 0, a.shape) });
    const rb = try g.alu(.max, &.{ b, try full(&g, 0, b.shape) });
    const s = try schedule(&g, &.{ ra, rb });
    try t.expectEqual(2, s.calls.len);
    var p = try Program.init(&g, s.calls);
    defer p.deinit();
    try t.expectEqual(1, p.bodies);
    for (p.array(a), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) - 4;
    for (p.array(b), 0..) |*v, i| v.* = 4 - @as(f32, @floatFromInt(i));
    p.run();
    try t.expectEqualSlices(f32, &.{ 0, 0, 0, 0, 0, 1, 2, 3 }, resultOf(&p, s.lower, ra));
    try t.expectEqualSlices(f32, &.{ 4, 3, 2, 1, 0, 0, 0, 0 }, resultOf(&p, s.lower, rb));
}

test "a chain of kernels reads what the one before wrote" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    // softmax's structure (195): three kernels, each reading its
    // predecessor's buffer through an AFTER
    const n = 7;
    const x = g.buffer(0, .f32, n);
    const m = try g.reduce(x, .max, 1);
    const d = try g.add(x, try neg(&g, try g.expand(m, &.{n})));
    const y = try g.mul(d, try g.expand(try g.alu(.recip, &.{try g.reduce(d, .add, 1)}), &.{n}));
    const s = try schedule(&g, &.{y});
    try t.expectEqual(3, s.calls.len);
    var p = try Program.init(&g, s.calls);
    defer p.deinit();
    const data = [n]f32{ 0.5, 2, -1, 3, 0, 1.5, -2 };
    @memcpy(p.array(x), &data);
    p.run();
    var it = Interp.init(&g);
    for (it.storage(x), data) |*v, f| v.* = f;
    for ((try it.eval(y)).data, resultOf(&p, s.lower, y)) |want, got| try t.expectApproxEqAbs(want, got, 1e-5);
}

test "an MLP's gradients, compiled, against Part II's way of computing them" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const batch = 8;
    const in = 12;
    const hidden = 16;
    const out = 4;
    const xb = g.buffer(0, .f32, batch * in);
    const w1 = g.buffer(1, .f32, in * hidden);
    const b1 = g.buffer(2, .f32, hidden);
    const w2 = g.buffer(3, .f32, hidden * out);
    const y = try mlp(&g, try g.reshape(xb, &.{ batch, in }), try g.reshape(w1, &.{ in, hidden }), b1, try g.reshape(w2, &.{ hidden, out }));
    const loss = try sumAll(&g, try g.mul(y, y)); // sum(y²)
    const s = try lossAndGrads(&g, loss, &.{ w1, b1, w2 });
    var p = try Program.init(&g, s.calls);
    defer p.deinit();
    var prng = std.Random.DefaultPrng.init(248);
    const rand = prng.random();
    fill(rand, p.array(xb), 1);
    fill(rand, p.array(w1), 0.5);
    fill(rand, p.array(b1), 0.5);
    fill(rand, p.array(w2), 0.5);
    p.run();

    // the same network the Part II way (068): numbers forward, then
    // numbers back, with 035's matmul gradient and 033's bias sum
    const x = p.array(xb);
    const W1 = p.array(w1);
    const B1 = p.array(b1);
    const W2 = p.array(w2);
    var h: [batch][hidden]f64 = undefined;
    var o: [batch][out]f64 = undefined;
    var want_loss: f64 = 0;
    for (0..batch) |r| {
        for (0..hidden) |c| {
            var acc: f64 = B1[c];
            for (0..in) |k| acc += @as(f64, x[r * in + k]) * W1[k * hidden + c];
            h[r][c] = acc;
        }
        for (0..out) |c| {
            var acc: f64 = 0;
            for (0..hidden) |k| acc += @max(h[r][k], 0) * W2[k * out + c];
            o[r][c] = acc;
            want_loss += acc * acc;
        }
    }
    var dw1 = [_]f64{0} ** (in * hidden);
    var db1 = [_]f64{0} ** hidden;
    var dw2 = [_]f64{0} ** (hidden * out);
    for (0..batch) |r| {
        for (0..hidden) |k| {
            var dh: f64 = 0; // d loss / d relu(h), then through relu's mask
            for (0..out) |c| {
                dw2[k * out + c] += @max(h[r][k], 0) * 2 * o[r][c];
                dh += 2 * o[r][c] * W2[k * out + c];
            }
            if (h[r][k] <= 0) dh = 0;
            db1[k] += dh;
            for (0..in) |i| dw1[i * hidden + k] += @as(f64, x[r * in + i]) * dh;
        }
    }
    try t.expectApproxEqRel(want_loss, resultOf(&p, s.lower, s.outputs[0])[0], 1e-4);
    for ([_][]const f64{ &dw1, &db1, &dw2 }, s.outputs[1..]) |want, got_u| {
        const got = resultOf(&p, s.lower, got_u);
        try t.expectEqual(want.len, got.len);
        for (want, got) |w, v| try t.expectApproxEqAbs(w, v, 1e-3 * @max(1, @abs(w)));
    }
}

test "forward and backward share their kernels when scheduled together" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph.init(arena.allocator());
    const batch = 64;
    const in = 784;
    const hidden = 128;
    const out = 10;
    const xb = g.buffer(0, .f32, batch * in);
    const w1 = g.buffer(1, .f32, in * hidden);
    const b1 = g.buffer(2, .f32, hidden);
    const w2 = g.buffer(3, .f32, hidden * out);
    const y = try mlp(&g, try g.reshape(xb, &.{ batch, in }), try g.reshape(w1, &.{ in, hidden }), b1, try g.reshape(w2, &.{ hidden, out }));
    const loss = try sumAll(&g, try g.mul(y, y));

    const fwd = try schedule(&g, &.{loss});
    const together = try lossAndGrads(&g, loss, &.{ w1, b1, w2 });
    const grads_alone = try schedule(&g, together.outputs[1..]);
    // the gradients need the forward values, so scheduled without the loss
    // they recompute nearly all of them; with it, they're shared
    try t.expect(together.calls.len < fwd.calls.len + grads_alone.calls.len);

    var p = try Program.init(&g, together.calls);
    defer p.deinit();
    var prng = std.Random.DefaultPrng.init(1);
    fill(prng.random(), p.array(xb), 1);
    fill(prng.random(), p.array(w1), 0.05);
    fill(prng.random(), p.array(b1), 0.05);
    fill(prng.random(), p.array(w2), 0.1);
    const io = t.io;
    var best: f64 = std.math.inf(f64);
    for (0..5) |_| {
        const t0 = std.Io.Timestamp.now(io, .awake);
        p.run();
        const dt = t0.durationTo(std.Io.Timestamp.now(io, .awake));
        best = @min(best, @as(f64, @floatFromInt(dt.nanoseconds)) * 1e-9);
    }
    // forward is two matmuls, backward is about twice that (035):
    // 3 * 2 * batch * (in * hidden + hidden * out) FLOPs
    const flops = 6.0 * batch * (in * hidden + hidden * out);
    std.debug.print(
        \\
        \\a {d}-{d}-{d} MLP, batch {d}, forward + backward through your compiler:
        \\  forward alone {d} kernels, gradients alone {d}, together {d} ({d} different bodies)
        \\  {d:.2} ms per run, {d:.2} GFLOPS (best of 5)
        \\
    , .{ in, hidden, out, batch, fwd.calls.len, grads_alone.calls.len, together.calls.len, p.bodies, best * 1e3, flops / best * 1e-9 });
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

//@include autodiff

//@include autodiff_movement

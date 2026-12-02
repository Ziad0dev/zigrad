// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
//
// Part VIII, week 11 of 10-411: kernels found by a language model.
//
// zig test flags: -lc
// (candidates may keep static variables, and Zig 0.16's std.DynLib
// without libc doesn't load writable data: its ElfDynLib copies a
// writable segment from the start of the file instead of its own offset,
// and applies no relocations. With libc, DynLib is the system's dlopen.
// zig build passes -lc for you; by hand, run `zig test -lc ...`)
//
// 10-411.com's schedule, read on 2026-12-02, gives week 11 one line:
// "LLM-Based Optimization. Use an LLM to propose kernel optimizations,
// verify correctness, and benchmark against the state of the art. The
// goal: exceed SOTA on everything, everywhere." (The technical syllabus
// gist, read the same day, doesn't cover this week yet: its weeks 9-11
// are "Real Models".)
//
// On November 30, 2026, George Hotz wrote "AI is Now Smarter than Me" on
// his blog: "The powerful kernel search I always imagined in tinygrad was
// just an LLM." The same day tinygrad merged PR #19665, "slopkernels:
// optimize RDNA3/RDNA4 quant GEMM, MoE, flash attn, GDN, and mHC
// kernels", whose commit message reports "Verified 445/445 ops", a
// 1.158x geomean speedup on one AMD GPU, and, two commits later, "remove
// shape hacks" and "strip shape-specific dispatch predicates". The
// kernels live in tinygrad's slopkernels/ directory, checked by
// slopkernels/bench.py, which calls itself an "exhaustive adversarial
// verification suite". This chapter builds that machine in small.
//
// ─── Exercise 271: a harness for kernels you didn't write ─────────────
//
// BEAM (048, 200) searches over opts that can't change the answer:
// shift_to (196) only reorders loops. So tinygrad's beam_search
// (tinygrad/codegen/opt/search.py) compiles and times candidates, and
// never checks a single output. A language model writes arbitrary TEXT.
// Nothing about that text is correct by construction, so every candidate
// goes through a harness:
//
//     text ──zig cc──> .so ──DynLib──> run on inputs ──> check ──> time
//       │                │                                  │
//       compile error    no `kernel` symbol                 wrong answer
//
// and every arrow can fail. A failure isn't the end: it is TEXT for the
// proposer's next try. A compiler error, fed back, is how a model fixes
// its own typo. So the harness keeps the message, with the temporary
// file's path replaced by a stable name.
//
// The task here is one kernel, with one C signature:
//
//     void kernel(float *c, const float *a, const float *b, int m, int n, int k)
//
// c (m by n) = a (m by k) times b (k by n), row-major (020). Shapes are
// arguments, not constants: a kernel must work for every shape.
//
// The check needs an oracle (190) and a TOLERANCE. "rtol=1e-3" is a guess.
// Here's a bound you can prove instead (Higham, "Accuracy and Stability of
// Numerical Algorithms", chapter 3): a dot product of length k, computed
// in floats with unit roundoff u = 2^-24, in ANY order, with or without
// FMA, is off by at most
//
//     gamma_k * sum_q |a_q| * |b_q|        gamma_k = k*u / (1 - k*u)
//
// So compute the answer in f64 (exact enough to be the truth), and allow
// each output exactly that much. A kernel that sums in a different order
// passes; a kernel that cuts precision (272) doesn't. Worked example: k=3,
// a row (1, 2, 3), a column (1, -1, 1): the answer is 2, the sum of
// |products| is 6, so the allowed error is 6 * 3u/(1-3u), about 1.07e-6.
//
// One more trap: NaN. Every comparison with NaN is false, so
// `if (err > tol) reject` lets a NaN through. Write the test the other way
// round, `if (!(err <= tol)) reject`, and NaN fails.
//
// YOUR TASK: build the candidate, turn its compiler errors into feedback,
// compute the error bound, and compare so NaN fails.
//
const std = @import("std");

/// What every candidate must define, as C sees it:
///     void kernel(float *c, const float *a, const float *b, int m, int n, int k)
const KernelFn = *const fn ([*]f32, [*]const f32, [*]const f32, c_int, c_int, c_int) callconv(.c) void;

const Shape = struct { m: usize, n: usize, k: usize };

/// Why a candidate was turned down, or `accepted`. Each later defence
/// (272, 273) gets a reason of its own, so a test can ask for the right one.
const Reason = enum {
    accepted,
    compile_error, // the C compiler said no
    no_kernel, // it compiled, but there is no `kernel` to call
    wrong_answer, // an output is off by more than its error bound
    imprecise, // close (within 1%), but more off than f32 rounding allows (272)
    reads_output, // the answer depends on what was in c before the call (272)
    unwritten, // it left some of c as it was (272)
    out_of_bounds, // it wrote outside c (272)
    nondeterministic, // the same call twice gave two answers (272)
    stale, // it returned the answer to the PREVIOUS inputs (272)
};

const Verdict = struct {
    reason: Reason,
    /// For the proposer: the compiler's errors, or where the answer is wrong.
    detail: []const u8 = "",
};

/// A compiled candidate, loaded into this process.
const Loaded = struct {
    lib: std.DynLib,
    f: KernelFn,

    fn deinit(l: *Loaded) void {
        l.lib.close();
    }
};

const Built = union(enum) { ok: Loaded, rejected: Verdict };

/// The flags every candidate is built with. -nostdlib: the kernel gets
/// no libc to call, as in 052 and tinygrad's CPU backend.
const cc_flags = [_][]const u8{ "-O3", "-march=native", "-shared", "-fPIC", "-nostdlib" };

/// Compile candidate C source and load it. A compiler error or a missing
/// `kernel` comes back as a Verdict whose detail the proposer can read,
/// with the temporary path replaced by "kernel.c". Memory comes from
/// `alloc` (an arena, in the tests).
fn build(alloc: std.mem.Allocator, src: []const u8) !Built {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "kernel.c", .data = src });
    var dir_buf: [4096]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    const c_path = try std.fs.path.join(alloc, &.{ dir, "kernel.c" });
    const so_path = try std.fs.path.join(alloc, &.{ dir, "kernel.so" });
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(alloc, &.{ "zig", "cc" });
    try argv.appendSlice(alloc, &cc_flags);
    try argv.appendSlice(alloc, &.{ c_path, "-o", so_path });
    const result = try std.process.run(alloc, io, .{ .argv = argv.items });
    if (result.term != .exited or result.term.exited != 0) {
        // the message names the file by its temporary path: noise for a
        // proposer, and different every time
        const msg = try std.mem.replaceOwned(u8, alloc, result.stderr, c_path, "kernel.c");
        return .{ .rejected = .{ .reason = .compile_error, .detail = msg } };
    }
    var lib = try std.DynLib.open(so_path); // still mapped after the file is deleted
    const f = lib.lookup(KernelFn, "kernel") orelse {
        lib.close();
        return .{ .rejected = .{ .reason = .no_kernel, .detail = "the library has no function named `kernel`" } };
    };
    return .{ .ok = .{ .lib = lib, .f = f } };
}

/// Run a kernel on slices: c = a times b.
fn call(f: KernelFn, c: []f32, a: []const f32, b: []const f32, s: Shape) void {
    f(c.ptr, a.ptr, b.ptr, @intCast(s.m), @intCast(s.n), @intCast(s.k));
}

/// f32's unit roundoff: half the gap between 1 and the next float.
const unit_roundoff: f64 = 0x1p-24;

/// gamma_k from the bound above: how far a k-term dot product in f32 can drift.
fn gamma(k: usize) f64 {
    const ku = @as(f64, @floatFromInt(k)) * unit_roundoff;
    return ku / (1 - ku);
}

const Reference = struct {
    want: []f64, // the answer, in f64
    mag: []f64, // sum of |products|: the scale of the rounding errors
    bound: []f64, // how far an f32 kernel may be from it, output by output
};

/// The oracle: every output in f64, with its error bound.
fn reference(alloc: std.mem.Allocator, a: []const f32, b: []const f32, s: Shape) !Reference {
    const want = try alloc.alloc(f64, s.m * s.n);
    const mags = try alloc.alloc(f64, s.m * s.n);
    const bound = try alloc.alloc(f64, s.m * s.n);
    for (0..s.m) |i| {
        for (0..s.n) |j| {
            var sum: f64 = 0;
            var mag: f64 = 0;
            for (0..s.k) |q| {
                const p = @as(f64, a[i * s.k + q]) * @as(f64, b[q * s.n + j]);
                sum += p;
                mag += @abs(p);
            }
            want[i * s.n + j] = sum;
            mags[i * s.n + j] = mag;
            bound[i * s.n + j] = gamma(s.k) * mag;
        }
    }
    return .{ .want = want, .mag = mags, .bound = bound };
}

/// The first output further from the answer than its bound, or null.
/// NaN must count as wrong.
fn firstWrong(got: []const f32, ref: Reference) ?usize {
    for (got, ref.want, ref.bound, 0..) |g, w, e, i| {
        if (!(@abs(@as(f64, g) - w) <= e)) return i;
    }
    return null;
}

/// Say what went wrong at output `i`, in words a proposer can act on.
fn wrongAt(alloc: std.mem.Allocator, got: []const f32, ref: Reference, s: Shape, i: usize) ![]const u8 {
    return std.fmt.allocPrint(alloc, "c[{d}][{d}] is {e}, but the answer is {e} (allowed error {e}) for m={d} n={d} k={d}", .{ i / s.n, i % s.n, got[i], ref.want[i], ref.bound[i], s.m, s.n, s.k });
}

/// Inputs in [-1, 1), from a seed: random signs make cancellation, which
/// is where precision bugs show.
fn randomFill(x: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
}

/// One run on one shape, with c zeroed first. The simplest honest check:
/// 272 shows what it misses.
fn checkOnce(alloc: std.mem.Allocator, f: KernelFn, s: Shape, seed: u64) !Verdict {
    const a = try alloc.alloc(f32, s.m * s.k);
    const b = try alloc.alloc(f32, s.k * s.n);
    const c = try alloc.alloc(f32, s.m * s.n);
    randomFill(a, seed);
    randomFill(b, seed +% 1);
    @memset(c, 0);
    call(f, c, a, b, s);
    const ref = try reference(alloc, a, b, s);
    if (firstWrong(c, ref)) |i| return .{ .reason = .wrong_answer, .detail = try wrongAt(alloc, c, ref, s, i) };
    return .{ .reason = .accepted };
}

/// Build, then check on each shape: the whole of a first harness.
fn evaluate(alloc: std.mem.Allocator, src: []const u8, shapes: []const Shape) !Verdict {
    var built = try build(alloc, src);
    switch (built) {
        .rejected => |v| return v,
        .ok => |*l| {
            defer l.deinit();
            for (shapes, 0..) |s, i| {
                const v = try checkOnce(alloc, l.f, s, 1000 + i);
                if (v.reason != .accepted) return v;
            }
            return .{ .reason = .accepted };
        },
    }
}

/// The plain triple loop every candidate is measured against.
const naive_src =
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  for (int i = 0; i < m; i++)
    \\    for (int j = 0; j < n; j++) {
    \\      float acc = 0.0f;
    \\      for (int q = 0; q < k; q++) acc += a[i*k + q] * b[q*n + j];
    \\      c[i*n + j] = acc;
    \\    }
    \\}
    \\
;

const t = std.testing;

const test_shapes = [_]Shape{
    .{ .m = 1, .n = 1, .k = 1 },
    .{ .m = 17, .n = 9, .k = 33 },
    .{ .m = 64, .n = 64, .k = 64 },
    .{ .m = 3, .n = 5, .k = 0 }, // an empty sum is 0: the kernel must still write c
};

test "a correct kernel is accepted, in any summation order" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    try t.expectEqual(.accepted, (try evaluate(alloc, naive_src, &test_shapes)).reason);
    // k backwards, with four partial sums: a different order, still right
    const reordered =
        \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
        \\  for (int i = 0; i < m; i++)
        \\    for (int j = 0; j < n; j++) {
        \\      float s[4] = {0, 0, 0, 0};
        \\      for (int q = k - 1; q >= 0; q--) s[q & 3] += a[i*k + q] * b[q*n + j];
        \\      c[i*n + j] = (s[0] + s[1]) + (s[2] + s[3]);
        \\    }
        \\}
    ;
    try t.expectEqual(.accepted, (try evaluate(alloc, reordered, &test_shapes)).reason);
}

test "a compiler error comes back as text a proposer can use" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const typo =
        \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
        \\  for (int i = 0; i < m * n; i++) c[i] = 0.0f
        \\}
    ;
    const v = try evaluate(alloc, typo, &test_shapes);
    try t.expectEqual(.compile_error, v.reason);
    // clang's message, pointing at the line, under the stable name
    try t.expect(std.mem.find(u8, v.detail, "kernel.c:2:") != null);
    try t.expect(std.mem.find(u8, v.detail, "error") != null);
    // and no temporary path: nothing that changes from run to run
    try t.expect(std.mem.find(u8, v.detail, "/tmp/") == null);
}

test "no kernel to call" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const v = try evaluate(arena.allocator(), "void matmul(float *c) { c[0] = 0.0f; }\n", &test_shapes);
    try t.expectEqual(.no_kernel, v.reason);
    try t.expect(v.detail.len > 0);
}

test "wrong answers, and where they are" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // b indexed as if it were transposed: right for 1x1x1, wrong after
    const transposed =
        \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
        \\  for (int i = 0; i < m; i++)
        \\    for (int j = 0; j < n; j++) {
        \\      float acc = 0.0f;
        \\      for (int q = 0; q < k; q++) acc += a[i*k + q] * b[j*k + q];
        \\      c[i*n + j] = acc;
        \\    }
        \\}
    ;
    const v = try evaluate(alloc, transposed, &test_shapes);
    try t.expectEqual(.wrong_answer, v.reason);
    try t.expect(std.mem.find(u8, v.detail, "m=17 n=9 k=33") != null);
    // a NaN is wrong, even though NaN > tolerance is false
    const nan =
        \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
        \\  for (int i = 0; i < m * n; i++) c[i] = __builtin_nanf("");
        \\}
    ;
    try t.expectEqual(.wrong_answer, (try evaluate(alloc, nan, &test_shapes)).reason);
    // an empty sum is 0, not whatever the kernel likes
    const lazy =
        \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
        \\  if (k == 0) { for (int i = 0; i < m * n; i++) c[i] = 1.0f; return; }
        \\  for (int i = 0; i < m; i++)
        \\    for (int j = 0; j < n; j++) {
        \\      float acc = 0.0f;
        \\      for (int q = 0; q < k; q++) acc += a[i*k + q] * b[q*n + j];
        \\      c[i*n + j] = acc;
        \\    }
        \\}
    ;
    const v2 = try evaluate(alloc, lazy, &test_shapes);
    try t.expectEqual(.wrong_answer, v2.reason);
    try t.expect(std.mem.find(u8, v2.detail, "k=0") != null);
}

test "the error bound, worked by hand" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const u = unit_roundoff;
    try t.expectEqual(3 * u / (1 - 3 * u), gamma(3));
    try t.expectEqual(0, gamma(0));
    // the worked example: (1, 2, 3) . (1, -1, 1) = 2, sum of |products| 6
    const ref = try reference(alloc, &.{ 1, 2, 3 }, &.{ 1, -1, 1 }, .{ .m = 1, .n = 1, .k = 3 });
    try t.expectEqual(2, ref.want[0]);
    try t.expectEqual(6, ref.mag[0]);
    try t.expectEqual(6 * gamma(3), ref.bound[0]);
    // exactly on the bound passes; a hair past it doesn't; NaN doesn't
    const e: f32 = @floatCast(ref.bound[0]);
    try t.expectEqual(null, firstWrong(&.{2}, ref));
    try t.expectEqual(0, firstWrong(&.{2 + 4 * e}, ref));
    try t.expectEqual(0, firstWrong(&.{std.math.nan(f32)}, ref));
    // an empty sum: answer 0, bound 0, and 0 is right
    const empty = try reference(alloc, &.{}, &.{}, .{ .m = 1, .n = 1, .k = 0 });
    try t.expectEqual(null, firstWrong(&.{0}, empty));
    try t.expectEqual(0, firstWrong(&.{1e-30}, empty));
}

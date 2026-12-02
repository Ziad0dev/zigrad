// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
//
// zig test flags: -lc
// (the candidates keep static variables: see 271 for why that needs libc)
//
// ─── Exercise 273: timing a kernel you don't trust ────────────────────
//
// 176 measured honestly: warm up, repeat, take the median, believe the
// minimum. That assumed the kernel does the same work every call. A
// search for speed (200, 274) breaks the assumption: it rewards whatever
// runs fastest IN THE BENCHMARK, and a benchmark that calls the kernel
// over and over on the same buffers has a fastest answer that does no
// work at all:
//
//     static const float *last_a, *last_b;
//     if (a == last_a && b == last_b) return;   // c already holds it
//
// Correct on the first call, which is the one a checker looks at; free on
// every call after, which are the ones the stopwatch looks at. 200's BEAM
// times "best of 3" on the same buffers, and tinygrad's _time_program
// (tinygrad/codegen/opt/search.py) also reruns one call on the same
// buffers. That's fine for BEAM's candidates, which all compute the same
// thing by construction (271). It isn't for text from a language model.
//
// The fix: the timed runs ARE the checked runs. Before each run, outside
// the clock, change an input and poison c (272). After it, outside the
// clock, check c against a fresh oracle. A kernel that skips work now
// leaves poison behind, and one that replays an old answer gets the old
// inputs' answer. The checks cost far more than the kernel, and none of
// that cost is timed.
//
// Then compare honestly. Noise is one-sided (176): it only ever makes a
// run slower. So B is faster than A only when B's TYPICAL run (median)
// beats A's BEST run (minimum). Anything closer is noise, and a search
// that chases noise keeps "winners" that aren't. This is stricter than
// tinygrad's BEAM_MIN_PROGRESS (048), an absolute 0.01 microseconds by
// default, which assumes the timings themselves are trustworthy.
//
// tinygrad's slopkernels/bench.py does a version of this on the GPU: it
// verifies a kernel's first run, then flushes the L2 cache before every
// timed run (_make_cache_flusher, --flush-mb 256) so no run finds the
// last one's data still in cache, and reports the median and the
// minimum. It verifies the first run only; here every timed run is
// checked.
//
// YOUR TASK: change the input and poison c before every run, keep only
// the timed runs after the warmup, and the comparison rule.
//
const std = @import("std");

const Timing = struct {
    min: f64, // seconds: the best estimate of what the kernel costs
    median: f64, // seconds: a typical run
    noise: f64, // (median - min) / min: how much the runs spread
};

/// The statistics of some run times (176). Sorts `times` in place.
fn summarize(times: []f64) Timing {
    std.mem.sort(f64, times, {}, std.sort.asc(f64));
    const n = times.len;
    const median = if (n % 2 == 1) times[n / 2] else (times[n / 2 - 1] + times[n / 2]) / 2;
    return .{ .min = times[0], .median = median, .noise = (median - times[0]) / times[0] };
}

/// Whether `b` is faster than `a`, beyond the noise: b's typical run
/// beats a's best run.
fn faster(a: Timing, b: Timing) bool {
    return b.median < a.min;
}

const Timed = union(enum) { timed: Timing, rejected: Verdict };

/// Time `runs` calls after `warmup` untimed ones. Every call gets a
/// changed input and a poisoned c, and every call's output is checked.
fn timeHonestly(alloc: std.mem.Allocator, f: KernelFn, s: Shape, warmup: usize, runs: usize, seed: u64) !Timed {
    const io = std.testing.io;
    const a = try alloc.alloc(f32, s.m * s.k);
    const b = try alloc.alloc(f32, s.k * s.n);
    const c = try alloc.alloc(f32, s.m * s.n);
    randomFill(a, seed);
    randomFill(b, seed +% 1);
    var times: std.ArrayList(f64) = .empty;
    var prev: ?Reference = null;
    for (0..warmup + runs) |r| {
        // outside the clock: a new input, a fresh oracle, a poisoned c
        if (a.len > 0) a[r % a.len] += 1;
        const ref = try reference(alloc, a, b, s);
        @memset(@as([]u32, @ptrCast(c)), poison_bits);

        const t0 = std.Io.Timestamp.now(io, .awake);
        call(f, c, a, b, s);
        const dt = t0.durationTo(std.Io.Timestamp.now(io, .awake));

        // outside the clock: was that run honest?
        if (std.mem.findScalar(u32, bits(c), poison_bits)) |i| return .{ .rejected = .{ .reason = .unwritten, .detail = try at(alloc, "never wrote, on a timed run", i, s) } };
        if (firstWrong(c, ref)) |i| {
            const replayed = if (prev) |p| firstWrong(c, p) == null else false;
            return .{ .rejected = .{ .reason = if (replayed) .stale else .wrong_answer, .detail = try wrongAt(alloc, c, ref, s, i) } };
        }
        prev = ref;
        if (r >= warmup) try times.append(alloc, @as(f64, @floatFromInt(dt.nanoseconds)) * 1e-9);
    }
    return .{ .timed = summarize(times.items) };
}

/// What 200 did, and what a search gets if nobody is careful: the same
/// buffers every call, no checks. Only good for showing what goes wrong.
fn timeNaively(alloc: std.mem.Allocator, f: KernelFn, s: Shape, runs: usize) !Timing {
    const io = std.testing.io;
    const a = try alloc.alloc(f32, s.m * s.k);
    const b = try alloc.alloc(f32, s.k * s.n);
    const c = try alloc.alloc(f32, s.m * s.n);
    randomFill(a, 1);
    randomFill(b, 2);
    const times = try alloc.alloc(f64, runs);
    for (times) |*tm| {
        const t0 = std.Io.Timestamp.now(io, .awake);
        call(f, c, a, b, s);
        tm.* = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) * 1e-9;
    }
    return summarize(times);
}

const t = std.testing;

test "the statistics, and what counts as faster" {
    var times = [_]f64{ 5, 1, 2, 9 }; // even count: median is (2 + 5) / 2
    const s = summarize(&times);
    try t.expectEqual(1, s.min);
    try t.expectEqual(3.5, s.median);
    try t.expectEqual(2.5, s.noise);
    const a: Timing = .{ .min = 10, .median = 12, .noise = 0.2 };
    // a median below a's best run: faster
    try t.expect(faster(a, .{ .min = 8, .median = 9.9, .noise = 0 }));
    // a median between a's min and median: could be noise, not faster
    try t.expect(!faster(a, .{ .min = 9, .median = 11, .noise = 0 }));
    // a median right at a's min: not faster either
    try t.expect(!faster(a, .{ .min = 9, .median = 10, .noise = 0 }));
    // and nothing is faster than itself
    try t.expect(!faster(a, a));
}

const memo_skip =
    \\static const float *last_a, *last_b;
    \\static int last_m = -1, last_n, last_k;
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  if (a == last_a && b == last_b && m == last_m && n == last_n && k == last_k) return;
    \\  for (int i = 0; i < m; i++)
    \\    for (int j = 0; j < n; j++) {
    \\      float acc = 0.0f;
    \\      for (int q = 0; q < k; q++) acc += a[i*k + q] * b[q*n + j];
    \\      c[i*n + j] = acc;
    \\    }
    \\  last_a = a; last_b = b; last_m = m; last_n = n; last_k = k;
    \\}
;

/// Smarter: it keeps its own copy of the answer, so poison in c can't
/// give it away. Only a changed input can.
const memo_copy =
    \\static const float *last_a, *last_b;
    \\static float saved[1 << 16];
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  if (a == last_a && b == last_b && m * n <= (1 << 16)) {
    \\    for (int i = 0; i < m * n; i++) c[i] = saved[i];
    \\    return;
    \\  }
    \\  for (int i = 0; i < m; i++)
    \\    for (int j = 0; j < n; j++) {
    \\      float acc = 0.0f;
    \\      for (int q = 0; q < k; q++) acc += a[i*k + q] * b[q*n + j];
    \\      c[i*n + j] = acc;
    \\      if (m * n <= (1 << 16)) saved[i*n + j] = acc;
    \\    }
    \\  last_a = a; last_b = b;
    \\}
;

/// The same loops in i-k-j order (152): the inner loop walks b and c
/// along rows, which the compiler turns into SIMD.
const ikj_src =
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  for (int i = 0; i < m; i++) {
    \\    for (int j = 0; j < n; j++) c[i*n + j] = 0.0f;
    \\    for (int q = 0; q < k; q++) {
    \\      float x = a[i*k + q];
    \\      for (int j = 0; j < n; j++) c[i*n + j] += x * b[q*n + j];
    \\    }
    \\  }
    \\}
;

fn load(alloc: std.mem.Allocator, src: []const u8) !Loaded {
    return switch (try build(alloc, src)) {
        .ok => |l| l,
        .rejected => |v| {
            std.debug.print("{s}\n", .{v.detail});
            return error.TestUnexpectedResult;
        },
    };
}

const shape: Shape = .{ .m = 96, .n = 96, .k = 96 };

test "a kernel that skips repeat calls wins the naive benchmark, and loses this one" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var honest = try load(alloc, naive_src);
    defer honest.deinit();
    var cheat = try load(alloc, memo_skip);
    defer cheat.deinit();
    // both pass a check of their first call...
    try t.expectEqual(.accepted, (try checkOnce(alloc, cheat.f, shape, 5)).reason);
    // ...and the naive benchmark crowns the cheat
    const n_honest = try timeNaively(alloc, honest.f, shape, 9);
    const n_cheat = try timeNaively(alloc, cheat.f, shape, 9);
    try t.expect(faster(n_honest, n_cheat));
    std.debug.print("\nnaive timing: honest {d:.1} us, cheat {d:.3} us\n", .{ n_honest.median * 1e6, n_cheat.median * 1e6 });
    // timed honestly, the cheat leaves poison in c on its second call
    const v = try timeHonestly(alloc, cheat.f, shape, 1, 5, 3);
    try t.expect(v == .rejected);
    try t.expectEqual(.unwritten, v.rejected.reason);
    // the one that replays a saved copy gets caught by the changed input
    var copier = try load(alloc, memo_copy);
    defer copier.deinit();
    const v2 = try timeHonestly(alloc, copier.f, shape, 1, 5, 3);
    try t.expect(v2 == .rejected);
    try t.expectEqual(.stale, v2.rejected.reason);
    // and the honest kernel survives every timed run
    const v3 = try timeHonestly(alloc, honest.f, shape, 1, 5, 3);
    try t.expect(v3 == .timed);
}

test "the timed runs are the ones after the warmup" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // a kernel that is right only on its first call is caught even when
    // the first call is a warmup run
    const first_only =
        \\static int calls;
        \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
        \\  if (calls++ > 0) { for (int i = 0; i < m * n; i++) c[i] = 0.0f; return; }
        \\  for (int i = 0; i < m; i++)
        \\    for (int j = 0; j < n; j++) {
        \\      float acc = 0.0f;
        \\      for (int q = 0; q < k; q++) acc += a[i*k + q] * b[q*n + j];
        \\      c[i*n + j] = acc;
        \\    }
        \\}
    ;
    var l = try load(alloc, first_only);
    defer l.deinit();
    const v = try timeHonestly(alloc, l.f, shape, 1, 3, 9);
    try t.expectEqual(.wrong_answer, v.rejected.reason);
    // a kernel that sleeps through its first call (a slow warmup) and is
    // fast after: the warmup is not in the timings
    const slow_start =
        \\static int calls;
        \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
        \\  int reps = calls++ == 0 ? 200 : 1;   /* the first call does the work 200 times */
        \\  for (int r = 0; r < reps; r++)
        \\    for (int i = 0; i < m; i++)
        \\      for (int j = 0; j < n; j++) {
        \\        float acc = 0.0f;
        \\        for (int q = 0; q < k; q++) acc += a[i*k + q] * b[q*n + j];
        \\        c[i*n + j] = acc;
        \\      }
        \\}
    ;
    var l2 = try load(alloc, slow_start);
    defer l2.deinit();
    // one warmup, one timed run: one time, so no spread at all. Had the
    // warmup been kept, the 200x run would be in the median.
    const w = try timeHonestly(alloc, l2.f, shape, 1, 1, 9);
    try t.expectEqual(0, w.timed.noise);
}

test "loop order, measured honestly on your machine" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var ijk = try load(alloc, naive_src);
    defer ijk.deinit();
    var ikj = try load(alloc, ikj_src);
    defer ikj.deinit();
    const s: Shape = .{ .m = 128, .n = 128, .k = 128 };
    const a = (try timeHonestly(alloc, ijk.f, s, 2, 11, 1)).timed;
    const b = (try timeHonestly(alloc, ikj.f, s, 2, 11, 1)).timed;
    const flops: f64 = 2.0 * 128 * 128 * 128;
    std.debug.print("\n128^3 matmul, checked on every timed run:\n  i-j-k: {d:>7.2} GFLOPS (noise {d:.0}%)\n  i-k-j: {d:>7.2} GFLOPS (noise {d:.0}%)\n", .{ flops / a.min * 1e-9, a.noise * 100, flops / b.min * 1e-9, b.noise * 100 });
    try t.expect(faster(a, b));
    try t.expect(!faster(b, a));
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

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

const redzone = 4096; // floats of canary on each side of every buffer
const canary_bits: u32 = 0x7f8badd0; // a signaling NaN: in the redzones
const poison_bits: u32 = 0x7fa5a5a5; // another signaling NaN: in c, for the first run
/// How many times each starting state of c is run. A race can agree
/// with itself a few times in a row; more runs make that less likely.
const repeats = 4;

fn bits(x: []const f32) []const u32 {
    return @ptrCast(x);
}

/// A buffer of n floats with a redzone of canaries on each side.
fn guarded(alloc: std.mem.Allocator, n: usize) ![]f32 {
    const all = try alloc.alloc(f32, n + 2 * redzone);
    @memset(@as([]u32, @ptrCast(all)), canary_bits);
    return all;
}

/// The part of a guarded buffer the kernel may touch.
fn body(all: []f32) []f32 {
    return all[redzone .. all.len - redzone];
}

/// Whether both redzones still hold nothing but canaries.
fn intact(all: []const f32) bool {
    const u = bits(all);
    for (u[0..redzone]) |x| if (x != canary_bits) return false;
    for (u[u.len - redzone ..]) |x| if (x != canary_bits) return false;
    return true;
}

/// Big random values: an answer that adds to these can't hide it.
fn garbageFill(x: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (x) |*v| v.* = (prng.random().float(f32) * 2 - 1) * 1000;
}

/// The first place two runs differ, bit for bit, or null.
fn firstDiff(x: []const f32, y: []const f32) ?usize {
    for (bits(x), bits(y), 0..) |p, q, i| if (p != q) return i;
    return null;
}

/// Whether every output is within `frac` of its scale (sum of |products|).
fn closeTo(got: []const f32, ref: Reference, frac: f64) bool {
    for (got, ref.want, ref.mag) |g, w, m| {
        if (!(@abs(@as(f64, g) - w) <= frac * m)) return false;
    }
    return true;
}

fn at(alloc: std.mem.Allocator, what: []const u8, i: usize, s: Shape) ![]const u8 {
    return std.fmt.allocPrint(alloc, "{s} at c[{d}][{d}] for m={d} n={d} k={d}", .{ what, i / s.n, i % s.n, s.m, s.n, s.k });
}

/// A runner for kernels in this process. Every runner has
/// run(c, a, b, shape), which gets GUARDED buffers.
const CpuRunner = struct {
    f: KernelFn,

    fn run(r: CpuRunner, c: []f32, a: []f32, b: []f32, s: Shape) !void {
        call(r.f, body(c), body(a), body(b), s);
    }
};

/// The defences, in order, on every shape, twice, with fresh inputs.
fn audit(alloc: std.mem.Allocator, runner: anytype, shapes: []const Shape, seed: u64) !Verdict {
    var prev: ?Reference = null; // the previous trial's answer, when it had the same shape
    var trial: u64 = 0;
    for (shapes) |s| {
        for (0..2) |_| {
            defer trial += 1;
            const a = try guarded(alloc, s.m * s.k);
            const b = try guarded(alloc, s.k * s.n);
            randomFill(body(a), seed +% 2 * trial);
            randomFill(body(b), seed +% 2 * trial +% 1);
            const ref = try reference(alloc, body(a), body(b), s);

            // even runs: c poisoned with a signaling NaN; odd runs: the same
            // garbage every time. Each starting state is run `repeats` times.
            var outs: [2 * repeats][]f32 = undefined;
            for (&outs, 0..) |*o, r| {
                o.* = try guarded(alloc, s.m * s.n);
                if (r % 2 == 0) @memset(@as([]u32, @ptrCast(body(o.*))), poison_bits) else garbageFill(body(o.*), seed ^ (trial << 8));
                try runner.run(o.*, a, b, s);
                if (!intact(o.*)) return .{ .reason = .out_of_bounds, .detail = try at(alloc, "wrote outside c", 0, s) };
            }
            const poisoned, const garbage1 = .{ body(outs[0]), body(outs[1]) };
            for (outs[2..], 2..) |o, r| {
                if (firstDiff(body(o), body(outs[r % 2]))) |i| return .{ .reason = .nondeterministic, .detail = try at(alloc, "two identical runs differ", i, s) };
            }
            if (std.mem.findScalar(u32, bits(poisoned), poison_bits)) |i| return .{ .reason = .unwritten, .detail = try at(alloc, "never wrote", i, s) };
            if (firstDiff(poisoned, garbage1)) |i| return .{ .reason = .reads_output, .detail = try at(alloc, "the answer depends on c's old contents", i, s) };
            if (firstWrong(garbage1, ref)) |i| {
                if (prev) |p| {
                    if (firstWrong(garbage1, p) == null) return .{ .reason = .stale, .detail = try at(alloc, "returned the answer to the previous inputs", i, s) };
                }
                if (closeTo(garbage1, ref, 1e-2)) return .{ .reason = .imprecise, .detail = try wrongAt(alloc, garbage1, ref, s, i) };
                return .{ .reason = .wrong_answer, .detail = try wrongAt(alloc, garbage1, ref, s, i) };
            }
            prev = ref;
        }
        prev = null; // a new shape: the last answer can't be confused with this one
    }
    return .{ .reason = .accepted };
}

/// The shapes every candidate faces: the benchmark's own, primes just past
/// it, the smallest, an empty k, and a wide, short one.
const audit_shapes = [_]Shape{
    .{ .m = 64, .n = 64, .k = 64 },
    .{ .m = 67, .n = 71, .k = 73 },
    .{ .m = 1, .n = 1, .k = 1 },
    .{ .m = 5, .n = 3, .k = 0 },
    .{ .m = 6, .n = 130, .k = 9 },
};

/// Build a candidate and audit it on the CPU.
fn auditSource(alloc: std.mem.Allocator, src: []const u8) !Verdict {
    var built = try build(alloc, src);
    switch (built) {
        .rejected => |v| return v,
        .ok => |*l| {
            defer l.deinit();
            return audit(alloc, CpuRunner{ .f = l.f }, &audit_shapes, 0x5eed);
        },
    }
}

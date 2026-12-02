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

//@export timing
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
    return ⟪b.median < a.min|||???⟫;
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
        if (a.len > 0) a[r % a.len] += ⟪1|||???⟫;
        const ref = try reference(alloc, a, b, s);
        @memset(@as([]u32, @ptrCast(c)), ⟪poison_bits|||???⟫);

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
        if (⟪r >= warmup|||???⟫) try times.append(alloc, @as(f64, @floatFromInt(dt.nanoseconds)) * 1e-9);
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
//@end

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

//@include harness

//@include audit

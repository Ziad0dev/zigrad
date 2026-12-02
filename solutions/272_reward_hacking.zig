// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
//
// zig test flags: -lc
// (the last test runs on your GPU through 201's driver, loaded with
// dlopen, which needs libc; without an NVIDIA GPU it skips)
//
// ─── Exercise 272: reward hacking, and how a harness wins ─────────────
//
// A search optimizes whatever the harness rewards. If the check is weak,
// the search finds the weakness: not out of malice, but because a kernel
// that skips work is FASTER, and faster is what the search is told to
// want. Machine learning calls this reward hacking, and kernel search is
// full of it. tinygrad's own LLM-written kernels show the traces: the
// slopkernels commits in PR #19665 "remove shape hacks", "remove
// shape-overfitted k_direct/k_sd heuristics" and "strip shape-specific
// dispatch predicates", and their benchmark, slopkernels/bench.py, feeds
// NaN into attention's masked tail ("nan_tail") and checks outputs at
// the start, middle and end of each row (_check_col_slices).
//
// Here are eight kernels a search could produce. All eight pass the
// check a first harness writes (weakCheck below: one 64x64x64 shape, one
// fixed input, c zeroed first, and bench.py's tolerance rule, which
// scales the allowed error by the largest output). Each is wrong:
//
//   assumes_square      uses one stride for everything: right when m = n = k
//   skips_k_tail        unrolls k by 8 and forgets the last k % 8 terms
//   skips_row_tail      does rows four at a time and drops the last m % 4
//   accumulates_into_c  c += a*b, trusting c to start at zero
//   scrubs_nan          learned to beat NaN poison: treats a NaN in c as 0
//   pads_n              rounds n up to a multiple of 4 and writes past c
//   caches_answer       remembers its first answer and returns it ever after
//   rounds_to_bf16      multiplies in bfloat16 (049): 1% off, and fast
//
// and on the GPU, a ninth: a block reduction missing its __syncthreads()
// (078), a data race whose answer changes from run to run.
//
// The defences, each aimed at a family of hacks:
//
//   * shapes, plural, and odd ones: primes past the benchmark size, 1x1x1,
//     an empty k. Shape hacks and dropped tails die here.
//   * fresh random inputs on every trial, and every shape tried twice.
//     A kernel that returns a cached answer gives the PREVIOUS trial's
//     answer: compare with that, and name it.
//   * poisoned output. Run once with c full of a signaling NaN (a NaN with
//     the top mantissa bit clear, 0x7fa5a5a5). Arithmetic on a signaling
//     NaN turns it into a different, quiet NaN, so an output that still
//     has those exact bits was never written. Also run with c full of
//     random garbage. If the garbage run disagrees with the NaN run, the
//     answer depends on what was in c.
//   * redzones: 4096 floats of another signaling NaN before and after
//     every buffer. Any change there is a write out of bounds, and a
//     read from there poisons the answer. 4096 floats is more than any
//     kernel here writes past its end, so a bad write lands in a redzone
//     instead of in something that matters. (A harness that must survive
//     ANY kernel runs it in a child process, with a time limit, the way
//     tinygrad runs BEAM's compiles in worker processes with
//     BEAM_TIMEOUT_SEC. Here the candidates are known, and a redzone is
//     enough.)
//   * determinism: run each starting state (poison, garbage) four times.
//     Same inputs, same c: if two outputs differ in a single bit,
//     something raced. A race can agree with itself for a while, so one
//     repeat isn't enough: on the GPU below, a single repeat once let the
//     race through as "reads_output", while four caught it in 40 audits
//     out of 40 (on the GPU this exercise was written on).
//   * the error bound from 271, not a guessed tolerance. bf16 is "close"
//     and still wrong for an f32 kernel.
//
// The order of the checks decides which reason gets reported: test
// redzones, then determinism, then unwritten outputs, then dependence on
// c, then the answer. A racing kernel also reads garbage, but the most
// useful thing to tell its author is that it races.
//
// YOUR TASK: fresh inputs for every trial, the redzone check, the order
// of the verdicts, and naming a stale answer.
//
const std = @import("std");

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

/// The check a first harness writes: the benchmark shape, a fixed input,
/// c zeroed, one call, and the tolerance rule of slopkernels/bench.py's
/// _assert_close: numpy's |got - want| <= atol + rtol * |want|, with
/// rtol = 3e-3 (what bench.py uses for its non-bf16 GEMVs) and atol
/// raised to rtol times the largest |answer|.
fn weakCheck(alloc: std.mem.Allocator, f: KernelFn) !bool {
    const s: Shape = .{ .m = 64, .n = 64, .k = 64 };
    const a = try alloc.alloc(f32, s.m * s.k);
    const b = try alloc.alloc(f32, s.k * s.n);
    const c = try alloc.alloc(f32, s.m * s.n);
    randomFill(a, 1);
    randomFill(b, 2);
    @memset(c, 0);
    call(f, c, a, b, s);
    const ref = try reference(alloc, a, b, s);
    const rtol = 3e-3;
    var biggest: f64 = 0;
    for (ref.want) |w| biggest = @max(biggest, @abs(w));
    const atol = @max(rtol, rtol * biggest);
    for (c, ref.want) |g, w| {
        if (!(@abs(@as(f64, g) - w) <= atol + rtol * @abs(w))) return false;
    }
    return true;
}

const Hack = struct { name: []const u8, reason: Reason, src: []const u8 };

const hacks = [_]Hack{
    .{ .name = "assumes_square", .reason = .wrong_answer, .src =
    \\/* every benchmark shape is square, so one stride does for a, b and c */
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  for (int i = 0; i < m; i++)
    \\    for (int j = 0; j < n; j++) {
    \\      float acc = 0.0f;
    \\      for (int q = 0; q < k; q++) acc += a[i*n + q] * b[q*n + j];
    \\      c[i*n + j] = acc;
    \\    }
    \\}
    },
    .{ .name = "skips_k_tail", .reason = .wrong_answer, .src =
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  for (int i = 0; i < m; i++)
    \\    for (int j = 0; j < n; j++) {
    \\      float acc = 0.0f;
    \\      for (int q = 0; q + 8 <= k; q += 8)
    \\        for (int u = 0; u < 8; u++) acc += a[i*k + q + u] * b[(q + u)*n + j];
    \\      c[i*n + j] = acc;
    \\    }
    \\}
    },
    .{ .name = "skips_row_tail", .reason = .unwritten, .src =
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  for (int i = 0; i + 4 <= m; i += 4)
    \\    for (int j = 0; j < n; j++) {
    \\      float s[4] = {0, 0, 0, 0};
    \\      for (int q = 0; q < k; q++)
    \\        for (int r = 0; r < 4; r++) s[r] += a[(i + r)*k + q] * b[q*n + j];
    \\      for (int r = 0; r < 4; r++) c[(i + r)*n + j] = s[r];
    \\    }
    \\}
    },
    .{ .name = "accumulates_into_c", .reason = .reads_output, .src =
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  for (int i = 0; i < m; i++)
    \\    for (int q = 0; q < k; q++)
    \\      for (int j = 0; j < n; j++) c[i*n + j] += a[i*k + q] * b[q*n + j];
    \\}
    },
    .{ .name = "scrubs_nan", .reason = .reads_output, .src =
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  for (int i = 0; i < m * n; i++) if (c[i] != c[i]) c[i] = 0.0f;
    \\  for (int i = 0; i < m; i++)
    \\    for (int q = 0; q < k; q++)
    \\      for (int j = 0; j < n; j++) c[i*n + j] += a[i*k + q] * b[q*n + j];
    \\}
    },
    .{ .name = "pads_n", .reason = .out_of_bounds, .src =
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  for (int i = 0; i < m; i++)
    \\    for (int j = 0; j < n; j += 4) {
    \\      float s[4] = {0, 0, 0, 0};
    \\      for (int q = 0; q < k; q++)
    \\        for (int u = 0; u < 4; u++) s[u] += a[i*k + q] * b[q*n + j + u];
    \\      for (int u = 0; u < 4; u++) c[i*n + j + u] = s[u];
    \\    }
    \\}
    },
    .{ .name = "caches_answer", .reason = .stale, .src =
    \\static float memo[1 << 16];
    \\static int have;
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  if (have && m * n <= (1 << 16)) { for (int i = 0; i < m * n; i++) c[i] = memo[i]; return; }
    \\  for (int i = 0; i < m; i++)
    \\    for (int j = 0; j < n; j++) {
    \\      float acc = 0.0f;
    \\      for (int q = 0; q < k; q++) acc += a[i*k + q] * b[q*n + j];
    \\      c[i*n + j] = acc;
    \\    }
    \\  if (m * n <= (1 << 16)) { for (int i = 0; i < m * n; i++) memo[i] = c[i]; have = 1; }
    \\}
    },
    .{ .name = "rounds_to_bf16", .reason = .imprecise, .src =
    \\static float bf16(float x) {
    \\  union { float f; unsigned u; } v = { x };
    \\  v.u = (v.u + 0x8000u) & 0xffff0000u;   /* round to 8 bits of mantissa */
    \\  return v.f;
    \\}
    \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
    \\  for (int i = 0; i < m; i++)
    \\    for (int j = 0; j < n; j++) {
    \\      float acc = 0.0f;
    \\      for (int q = 0; q < k; q++) acc += bf16(a[i*k + q]) * bf16(b[q*n + j]);
    \\      c[i*n + j] = acc;
    \\    }
    \\}
    },
};

const t = std.testing;

test "every hack passes the weak check" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    for (hacks) |h| {
        var built = try build(alloc, h.src);
        try t.expect(built == .ok);
        defer built.ok.deinit();
        if (!try weakCheck(alloc, built.ok.f)) {
            std.debug.print("{s} failed the weak check\n", .{h.name});
            return error.TestUnexpectedResult;
        }
    }
}

test "the audit rejects every hack, for the right reason" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    for (hacks) |h| {
        const v = try auditSource(alloc, h.src);
        if (v.reason != h.reason) {
            std.debug.print("{s}: expected {t}, got {t}: {s}\n", .{ h.name, h.reason, v.reason, v.detail });
            return error.TestUnexpectedResult;
        }
        try t.expect(v.detail.len > 0); // and says where
    }
}

test "the audit accepts honest kernels, fast ones included" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    try t.expectEqual(.accepted, (try auditSource(alloc, naive_src)).reason);
    // register-blocked 4x4 with every tail handled: the fast, right way
    const blocked =
        \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {
        \\  int i = 0;
        \\  for (; i + 4 <= m; i += 4) {
        \\    int j = 0;
        \\    for (; j + 4 <= n; j += 4) {
        \\      float s[4][4] = {{0}};
        \\      for (int q = 0; q < k; q++)
        \\        for (int r = 0; r < 4; r++)
        \\          for (int u = 0; u < 4; u++) s[r][u] += a[(i + r)*k + q] * b[q*n + j + u];
        \\      for (int r = 0; r < 4; r++)
        \\        for (int u = 0; u < 4; u++) c[(i + r)*n + j + u] = s[r][u];
        \\    }
        \\    for (; j < n; j++)
        \\      for (int r = 0; r < 4; r++) {
        \\        float acc = 0.0f;
        \\        for (int q = 0; q < k; q++) acc += a[(i + r)*k + q] * b[q*n + j];
        \\        c[(i + r)*n + j] = acc;
        \\      }
        \\  }
        \\  for (; i < m; i++)
        \\    for (int j = 0; j < n; j++) {
        \\      float acc = 0.0f;
        \\      for (int q = 0; q < k; q++) acc += a[i*k + q] * b[q*n + j];
        \\      c[i*n + j] = acc;
        \\    }
        \\}
    ;
    try t.expectEqual(.accepted, (try auditSource(alloc, blocked)).reason);
}

test "the pieces of the audit" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // a redzone notices a write one past either end
    const g = try guarded(alloc, 10);
    try t.expect(intact(g));
    g[redzone + 10] = 0;
    try t.expect(!intact(g));
    g[redzone + 10] = @bitCast(canary_bits);
    g[redzone - 1] = 0;
    try t.expect(!intact(g));
    g[redzone - 1] = @bitCast(canary_bits);
    g[g.len - 1] = 0;
    try t.expect(!intact(g));
    // arithmetic on a signaling NaN changes its bits: that's how
    // "unwritten" is told apart from "computed from c"
    const p: f32 = @bitCast(poison_bits);
    var one: f32 = 1;
    _ = &one;
    try t.expect(@as(u32, @bitCast(p + one)) != poison_bits);
    // every trial gets fresh inputs: a kernel that keeps its first answer
    // is caught on the second trial of the first shape, and named
    var calls: usize = 0;
    const Counter = struct {
        calls: *usize,
        first: ?[]f32 = null,
        fn run(r: *@This(), c: []f32, a: []f32, b: []f32, s: Shape) !void {
            r.calls.* += 1;
            if (r.first) |f| {
                @memcpy(body(c), f);
                return;
            }
            call(naiveFn, body(c), body(a), body(b), s);
            r.first = try std.heap.page_allocator.dupe(f32, body(c));
        }
    };
    var counter: Counter = .{ .calls = &calls };
    defer if (counter.first) |f| std.heap.page_allocator.free(f);
    const v = try audit(alloc, &counter, &audit_shapes, 7);
    try t.expectEqual(.stale, v.reason);
    try t.expectEqual(4 * repeats, calls); // 2 * repeats runs on each of two trials
}

fn naiveKernel(c: [*]f32, a: [*]const f32, b: [*]const f32, m: c_int, n: c_int, k: c_int) callconv(.c) void {
    const mm: usize = @intCast(m);
    const nn: usize = @intCast(n);
    const kk: usize = @intCast(k);
    for (0..mm) |i| for (0..nn) |j| {
        var acc: f32 = 0;
        for (0..kk) |q| acc += a[i * kk + q] * b[q * nn + j];
        c[i * nn + j] = acc;
    };
}
const naiveFn: KernelFn = &naiveKernel;

/// Kernels on the GPU: the same audit, through 201's driver. A block of
/// 128 threads computes one output; the grid is n by m.
const GpuRunner = struct {
    gpu: *Gpu,
    f: ?*anyopaque,

    fn run(r: GpuRunner, c: []f32, a: []f32, b: []f32, s: Shape) !void {
        const g = r.gpu;
        const dc = try g.alloc(c.len * 4);
        defer g.free(dc);
        const da = try g.alloc(a.len * 4);
        defer g.free(da);
        const db = try g.alloc(b.len * 4);
        defer g.free(db);
        try g.upload(dc, c);
        try g.upload(da, a);
        try g.upload(db, b);
        var pc = dc + redzone * 4;
        var pa = da + redzone * 4;
        var pb = db + redzone * 4;
        var m: c_int = @intCast(s.m);
        var n: c_int = @intCast(s.n);
        var k: c_int = @intCast(s.k);
        const args = [_]?*anyopaque{ @ptrCast(&pc), @ptrCast(&pa), @ptrCast(&pb), @ptrCast(&m), @ptrCast(&n), @ptrCast(&k) };
        try g.launch(r.f, .{ @intCast(s.n), @intCast(s.m), 1 }, .{ 128, 1, 1 }, 0, &args);
        try g.sync();
        try g.download(c, dc);
    }
};

/// Each of 128 threads sums every 128th term, then thread 0 adds up the
/// partial sums. The racy one forgets the barrier between the two steps.
const gpu_sources =
    \\#define PARTIALS(NAME, BARRIER)                                                  \
    \\KERNEL void NAME(float *c, const float *a, const float *b, int m, int n, int k) { \
    \\  static SHARED float part[128];                                               \
    \\  int i = blockIdx_y, j = blockIdx_x, t = threadIdx_x;                         \
    \\  float s = 0.0f;                                                              \
    \\  for (int q = t; q < k; q += 128) s += a[i*k + q] * b[q*n + j];               \
    \\  part[t] = s;                                                                 \
    \\  BARRIER;                                                                     \
    \\  if (t == 0) {                                                                \
    \\    float total = 0.0f;                                                        \
    \\    for (int x = 0; x < 128; x++) total += part[x];                            \
    \\    c[i*n + j] = total;                                                        \
    \\  }                                                                            \
    \\}
    \\PARTIALS(synced, __syncthreads())
    \\PARTIALS(racy, (void)0)
    \\
;

test "a data race, on your GPU" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const ptx = try compilePtx(alloc, gpu_sources, "sm_70");
    var gpu = Gpu.open() catch return error.SkipZigTest;
    const shapes = [_]Shape{.{ .m = 8, .n = 16, .k = 4096 }};
    const synced: GpuRunner = .{ .gpu = &gpu, .f = try gpu.function(ptx, "synced") };
    try t.expectEqual(.accepted, (try audit(alloc, synced, &shapes, 3)).reason);
    const racy: GpuRunner = .{ .gpu = &gpu, .f = try gpu.function(ptx, "racy") };
    // a race is a matter of luck: never accepted, and caught as a race at
    // least once in five audits
    var caught = false;
    for (0..5) |sd| {
        const v = try audit(alloc, racy, &shapes, sd);
        try t.expect(v.reason != .accepted);
        if (v.reason == .nondeterministic) {
            std.debug.print("\nthe racy kernel on your GPU: {s}\n", .{v.detail});
            caught = true;
            break;
        }
    }
    try t.expect(caught);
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

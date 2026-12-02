// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
//
// zig test flags: -lc
// (candidates may keep static variables: see 271)
//
// ─── Exercise 275: a real model as the proposer ───────────────────────
//
// 274's proposer was a script. Here is the real one: the prompt goes to a
// language model over HTTPS, and the code blocks in its reply become the
// candidates. Everything else (the audit, the honest timing, the
// feedback) stays exactly as it was. That is the whole trick of week 11,
// and of tinygrad's slopkernels: the model is only the proposer, and the
// harness decides what counts.
//
// It talks to Anthropic's Messages API (POST /v1/messages), from Zig's
// own std.http.Client, no SDK:
//
//     headers  x-api-key: <key>   anthropic-version: 2026-10-21
//     body     {"model": "claude-opus-5-5", "max_tokens": 16000,
//               "messages": [{"role": "user", "content": <the prompt>}]}
//     reply    {"content": [{"type": "thinking", ...},
//                           {"type": "text", "text": "...```c ...```..."}],
//               "stop_reason": "end_turn"}
//
// Only "text" blocks hold the answer; a model that thinks first sends
// "thinking" blocks too. A stop_reason of "refusal" means no answer.
//
// It is OPTIONAL, and off unless you turn it on: a run costs money, and
// `zig build` runs tests again and again. It runs only when BOTH
//     ZIGRAD_LLM=1  and  ANTHROPIC_API_KEY=<your key>
// are set. ZIGRAD_LLM_MODEL picks another model, and ZIGRAD_LLM_URL
// another endpoint (a local stand-in server, say). Every other
// test here is offline: a canned reply stands in for the network.
//
// The key is a secret. It is read from the environment when the request
// is made, and goes in a header and nowhere else: never printed, never
// in an error message, never in a file. std.http.Client takes it as a
// "privileged" header, which it drops if the server redirects the request
// to another host.
//
// And the model's code runs inside this process, so screen it before
// compiling: no #include (there's no libc anyway), no inline assembly.
// A screened-out candidate becomes a one-line `#error` saying why, so the
// reason reaches the model through the compile-error feedback of 274.
// Screening is a first line, not a sandbox: a serious harness runs
// candidates in a separate process with no network and a time limit.
//
// YOUR TASK: pull the code blocks out of a reply, keep only the text
// blocks of the response, screen the candidates, and the opt-in check.
//
const std = @import("std");

const default_model = "claude-opus-5-5";
const default_url = "https://api.anthropic.com/v1/messages";

/// The JSON body of a request, built by std.json so the prompt's quotes,
/// backslashes and newlines are escaped correctly.
fn requestBody(alloc: std.mem.Allocator, model: []const u8, prompt: []const u8) ![]const u8 {
    const Message = struct { role: []const u8, content: []const u8 };
    const req: struct { model: []const u8, max_tokens: u32, messages: []const Message } = .{
        .model = model,
        .max_tokens = 16000,
        .messages = &.{.{ .role = "user", .content = prompt }},
    };
    return std.json.Stringify.valueAlloc(alloc, req, .{});
}

/// The answer in a reply: its "text" blocks, joined. A refusal, or an
/// error object, is an error (with the API's message printed: it never
/// contains the key).
fn responseText(alloc: std.mem.Allocator, reply: []const u8) ![]const u8 {
    const v = try std.json.parseFromSliceLeaky(std.json.Value, alloc, reply, .{});
    if (v != .object) return error.BadReply;
    if (v.object.get("error")) |e| {
        if (e == .object) if (e.object.get("message")) |m| if (m == .string) std.debug.print("the API says: {s}\n", .{m.string});
        return error.ApiError;
    }
    if (v.object.get("stop_reason")) |r| if (r == .string and std.mem.eql(u8, r.string, "refusal")) return error.Refused;
    const content = v.object.get("content") orelse return error.BadReply;
    if (content != .array) return error.BadReply;
    var out: std.ArrayList(u8) = .empty;
    for (content.array.items) |block| {
        if (block != .object) continue;
        const kind = block.object.get("type") orelse continue;
        if (kind != .string or !std.mem.eql(u8, kind.string, "text")) continue;
        const text = block.object.get("text") orelse continue;
        if (text == .string) try out.appendSlice(alloc, text.string);
    }
    return out.items;
}

/// Every fenced code block in `text`: from a line starting with ``` (and
/// a language name, or none) to the next ```. An unclosed block is
/// dropped: a reply cut off mid-kernel isn't a kernel.
fn codeBlocks(alloc: std.mem.Allocator, text: []const u8) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var pos: usize = 0;
    while (std.mem.findPos(u8, text, pos, "```")) |open| {
        // the code starts on the line after the fence and its language name
        const line_end = std.mem.findScalarPos(u8, text, open, '\n') orelse break;
        const start = line_end + 1;
        const close = std.mem.findPos(u8, text, start, "```") orelse break;
        try out.append(alloc, text[start..close]);
        pos = close + 3;
    }
    return out.items;
}

/// Things a kernel has no business containing, and why.
const forbidden = [_]struct { []const u8, []const u8 }{
    .{ "#include", "no #include: kernels are built without libc" },
    .{ "asm", "no inline assembly: candidates run inside the harness" },
};

/// A candidate, or, if it contains something forbidden, a one-line C
/// file that fails to compile with the reason.
fn screen(alloc: std.mem.Allocator, src: []const u8) ![]const u8 {
    for (forbidden) |f| {
        if (std.mem.find(u8, src, f[0]) != null) return std.fmt.allocPrint(alloc, "#error \"rejected before compiling: {s}\"\n", .{f[1]});
    }
    return src;
}

/// Sends a request body, returns the reply body: HTTPS, or a canned reply.
const Transport = struct {
    ctx: *anyopaque,
    sendFn: *const fn (ctx: *anyopaque, alloc: std.mem.Allocator, request: []const u8) anyerror![]const u8,
};

const Https = struct {
    url: []const u8,
    key: []const u8,

    fn send(ctx: *anyopaque, alloc: std.mem.Allocator, request: []const u8) anyerror![]const u8 {
        const self: *Https = @ptrCast(@alignCast(ctx));
        var client: std.http.Client = .{ .allocator = alloc, .io = std.testing.io };
        defer client.deinit();
        var reply: std.Io.Writer.Allocating = .init(alloc);
        const res = try client.fetch(.{
            .location = .{ .url = self.url },
            .method = .POST,
            .payload = request,
            .response_writer = &reply.writer,
            .headers = .{ .content_type = .{ .override = "application/json" } },
            .extra_headers = &.{.{ .name = "anthropic-version", .value = "2026-10-21" }},
            .privileged_headers = &.{.{ .name = "x-api-key", .value = self.key }},
        });
        if (res.status != .ok) {
            std.debug.print("the API answered HTTP {d}\n", .{@intFromEnum(res.status)});
            _ = responseText(alloc, reply.written()) catch {}; // prints the API's message, if any
            return error.ApiError;
        }
        return reply.written();
    }
};

/// The proposer: prompt in, screened candidates out.
const LlmProposer = struct {
    model: []const u8,
    transport: Transport,
    calls: usize = 0,

    fn propose(ctx: *anyopaque, alloc: std.mem.Allocator, prompt: []const u8) anyerror![]const []const u8 {
        const self: *LlmProposer = @ptrCast(@alignCast(ctx));
        self.calls += 1;
        const reply = try self.transport.sendFn(self.transport.ctx, alloc, try requestBody(alloc, self.model, prompt));
        const blocks = try codeBlocks(alloc, try responseText(alloc, reply));
        const out = try alloc.alloc([]const u8, blocks.len);
        for (blocks, out) |b, *o| o.* = try screen(alloc, b);
        return out;
    }

    fn proposer(self: *LlmProposer) Proposer {
        return .{ .ctx = self, .proposeFn = propose };
    }
};

/// The key, if the real model is switched on: ZIGRAD_LLM is "1" and a
/// key is set. `on` and `key` are the two variables' values, or null.
fn optedIn(on: ?[]const u8, key: ?[]const u8) ?[]const u8 {
    const o = on orelse return null;
    const k = key orelse return null;
    if (!std.mem.eql(u8, o, "1") or k.len == 0) return null;
    return k;
}

/// An environment variable's value, or null.
fn env(alloc: std.mem.Allocator, name: []const u8) ?[]const u8 {
    return std.testing.environ.getAlloc(alloc, name) catch null;
}

const t = std.testing;

test "the request body survives any prompt" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const prompt = "a \"quoted\" line\nand a backslash \\ and a tab\t";
    const request = try requestBody(alloc, "some-model", prompt);
    const v = try std.json.parseFromSliceLeaky(std.json.Value, alloc, request, .{});
    try t.expectEqualStrings("some-model", v.object.get("model").?.string);
    try t.expectEqual(16000, v.object.get("max_tokens").?.integer);
    const msg = v.object.get("messages").?.array.items[0].object;
    try t.expectEqualStrings("user", msg.get("role").?.string);
    try t.expectEqualStrings(prompt, msg.get("content").?.string);
}

test "reading a reply: text blocks only, refusals and errors are errors" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const reply =
        \\{"content": [{"type": "thinking", "thinking": "```c\nnot this\n```"},
        \\             {"type": "text", "text": "Here:\n"},
        \\             {"type": "text", "text": "```c\nint x;\n```\n"}],
        \\ "stop_reason": "end_turn"}
    ;
    try t.expectEqualStrings("Here:\n```c\nint x;\n```\n", try responseText(alloc, reply));
    try t.expectError(error.Refused, responseText(alloc,
        \\{"content": [], "stop_reason": "refusal"}
    ));
    try t.expectError(error.ApiError, responseText(alloc,
        \\{"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
    ));
    try t.expectError(error.BadReply, responseText(alloc, "[1, 2]"));
}

test "code blocks, however the model fences them" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const text = "Two ideas.\n```c\nvoid a(void) {}\n```\nand\n```\nvoid b(void) {}\n```\n```C\nvoid c(void) {}\n```\nthen a cut-off one:\n```c\nvoid d(";
    const blocks = try codeBlocks(alloc, text);
    try t.expectEqual(3, blocks.len);
    try t.expectEqualStrings("void a(void) {}\n", blocks[0]);
    try t.expectEqualStrings("void b(void) {}\n", blocks[1]);
    try t.expectEqualStrings("void c(void) {}\n", blocks[2]);
    try t.expectEqual(0, (try codeBlocks(alloc, "no code here")).len);
    try t.expectEqual(0, (try codeBlocks(alloc, "```c")).len);
    // back to back, no text between
    try t.expectEqual(2, (try codeBlocks(alloc, "```\nx\n``````\ny\n```")).len);
}

test "screening: what's refused, and the reason reaches the model" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    try t.expectEqualStrings(naive_src, try screen(alloc, naive_src));
    const with_asm = "void kernel(float *c, const float *a, const float *b, int m, int n, int k) { __asm__(\"nop\"); }\n";
    const screened = try screen(alloc, with_asm);
    try t.expect(std.mem.startsWith(u8, screened, "#error"));
    // compiled, the #error line becomes the compile error a proposer reads
    const v = try evaluate(alloc, screened, &.{.{ .m = 1, .n = 1, .k = 1 }});
    try t.expectEqual(.compile_error, v.reason);
    try t.expect(std.mem.find(u8, v.detail, "no inline assembly") != null);
    try t.expect(std.mem.find(u8, try screen(alloc, "#include <stdio.h>\n"), "without libc") != null);
}

/// A canned reply instead of the network: what a model might send back.
const Canned = struct {
    reply: []const u8,
    bodies: std.ArrayList([]const u8) = .empty,

    fn send(ctx: *anyopaque, alloc: std.mem.Allocator, request: []const u8) anyerror![]const u8 {
        const self: *Canned = @ptrCast(@alignCast(ctx));
        try self.bodies.append(alloc, request);
        return self.reply;
    }
};

test "a whole round, offline: the reply's kernels go through the real harness" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const good = try renderBlocked(alloc, .{ .ui = 2, .uj = 4, .uk = 1 });
    const reply_text = try std.mem.concat(alloc, u8, &.{ "First a blocked kernel:\n```c\n", good, "```\nAnd one with a little assembly:\n```c\nvoid kernel(float *c, const float *a, const float *b, int m, int n, int k) { asm(\"\"); }\n```\n" });
    const reply = try std.json.Stringify.valueAlloc(alloc, .{ .content = &.{.{ .type = "text", .text = reply_text }}, .stop_reason = "end_turn" }, .{});
    var canned: Canned = .{ .reply = reply };
    var llm: LlmProposer = .{ .model = default_model, .transport = .{ .ctx = &canned, .sendFn = Canned.send } };
    var real: RealEvaluator = .{ .shape = .{ .m = 64, .n = 64, .k = 64 } };
    const r = try llmSearch(alloc, llm.proposer(), real.evaluator(), 2, 4, 2);
    try t.expectEqual(2, llm.calls);
    try t.expectEqual(2, r.evaluated); // round two repeated round one: nothing new to judge
    try t.expectEqual(1, r.rejected);
    try t.expectEqualStrings(good, r.best.?.src);
    // the second request carried the first round's verdicts to the model
    const second = try std.json.parseFromSliceLeaky(std.json.Value, alloc, canned.bodies.items[1], .{});
    const prompt = second.object.get("messages").?.array.items[0].object.get("content").?.string;
    try t.expect(std.mem.find(u8, prompt, "rejected (compile_error)") != null);
    try t.expect(std.mem.find(u8, prompt, "no inline assembly") != null);
}

test "opting in takes both variables" {
    try t.expectEqual(null, optedIn(null, null));
    try t.expectEqual(null, optedIn(null, "k")); // a key alone isn't a yes
    try t.expectEqual(null, optedIn("1", null));
    try t.expectEqual(null, optedIn("0", "k"));
    try t.expectEqual(null, optedIn("yes", "k"));
    try t.expectEqual(null, optedIn("1", ""));
    try t.expectEqualStrings("k", optedIn("1", "k").?);
}

test "a real model, if you opt in (ZIGRAD_LLM=1 and ANTHROPIC_API_KEY)" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const key = optedIn(env(alloc, "ZIGRAD_LLM"), env(alloc, "ANTHROPIC_API_KEY")) orelse return error.SkipZigTest;
    const model = env(alloc, "ZIGRAD_LLM_MODEL") orelse default_model;
    const url = env(alloc, "ZIGRAD_LLM_URL") orelse default_url;
    var https: Https = .{ .url = url, .key = key };
    var llm: LlmProposer = .{ .model = model, .transport = .{ .ctx = &https, .sendFn = Https.send } };
    const s: Shape = .{ .m = 128, .n = 128, .k = 128 };
    var real: RealEvaluator = .{ .shape = s };
    const base = try real.evaluator().eval(alloc, naive_src);
    const r = try llmSearch(alloc, llm.proposer(), real.evaluator(), 3, 4, 3);
    const flops: f64 = 2.0 * 128 * 128 * 128;
    std.debug.print("\n{s}, 3 rounds: {d} kernels judged, {d} rejected\n  naive: {d:.2} GFLOPS\n", .{ model, r.evaluated, r.rejected, flops / base.secs * 1e-9 });
    if (r.best) |b| {
        std.debug.print("  best:  {d:.2} GFLOPS\n{s}\n", .{ flops / b.secs * 1e-9, b.src });
        try t.expectEqual(.accepted, b.verdict.reason);
    }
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

/// One candidate and its fate.
const Scored = struct {
    src: []const u8,
    verdict: Verdict,
    secs: f64 = std.math.inf(f64), // median of the honest timed runs, if accepted
};

/// Anything that writes kernels: it reads a prompt, returns candidate sources.
const Proposer = struct {
    ctx: *anyopaque,
    proposeFn: *const fn (ctx: *anyopaque, alloc: std.mem.Allocator, prompt: []const u8) anyerror![]const []const u8,

    fn propose(p: Proposer, alloc: std.mem.Allocator, prompt: []const u8) ![]const []const u8 {
        return p.proposeFn(p.ctx, alloc, prompt);
    }
};

/// Anything that judges a candidate: the real harness, or a fake for tests.
const Evaluator = struct {
    ctx: *anyopaque,
    evalFn: *const fn (ctx: *anyopaque, alloc: std.mem.Allocator, src: []const u8) anyerror!Scored,

    fn eval(e: Evaluator, alloc: std.mem.Allocator, src: []const u8) !Scored {
        return e.evalFn(e.ctx, alloc, src);
    }
};

/// The real thing: build (271), audit (272), then time honestly (273) on
/// the benchmark shape.
const RealEvaluator = struct {
    shape: Shape,

    fn eval(ctx: *anyopaque, alloc: std.mem.Allocator, src: []const u8) anyerror!Scored {
        const self: *RealEvaluator = @ptrCast(@alignCast(ctx));
        var built = try build(alloc, src);
        switch (built) {
            .rejected => |v| return .{ .src = src, .verdict = v },
            .ok => |*l| {
                defer l.deinit();
                const v = try audit(alloc, CpuRunner{ .f = l.f }, &audit_shapes, 0x5eed);
                if (v.reason != .accepted) return .{ .src = src, .verdict = v };
                return switch (try timeHonestly(alloc, l.f, self.shape, 2, 7, 11)) {
                    .rejected => |r| .{ .src = src, .verdict = r },
                    .timed => |tm| .{ .src = src, .verdict = v, .secs = tm.median },
                };
            },
        }
    }

    fn evaluator(self: *RealEvaluator) Evaluator {
        return .{ .ctx = self, .evalFn = eval };
    }
};

fn fasterScored(_: void, a: Scored, b: Scored) bool {
    return a.secs < b.secs;
}

const task_text =
    \\Write a C function
    \\    void kernel(float *c, const float *a, const float *b, int m, int n, int k)
    \\that computes c (m by n) = a (m by k) times b (k by n), all row-major f32,
    \\for ANY m, n, k >= 0, as fast as you can. It is compiled with
    \\`zig cc -O3 -march=native -shared -fPIC -nostdlib`: no #include, no libc.
    \\Every output must be within f32 rounding of the exact answer, computed
    \\fresh on every call. It is checked on many shapes, with c poisoned and
    \\buffers guarded, and every timed run is checked.
    \\
;

/// The prompt: the task, the population (fastest first), and every result
/// of the last round, each with its reason and detail.
fn writePrompt(alloc: std.mem.Allocator, population: []const Scored, last_round: []const Scored) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(alloc);
    const w = &out.writer;
    try w.writeAll("TASK:\n" ++ task_text ++ "\nBEST SO FAR (fastest first; median of checked runs):\n");
    if (population.len == 0) try w.writeAll("(nothing has passed yet)\n");
    for (population, 1..) |sc, i| try w.print("--- #{d}: {d:.1} us\n{s}\n", .{ i, sc.secs * 1e6, sc.src });
    try w.writeAll("\nLAST ROUND:\n");
    for (last_round) |sc| {
        if (sc.verdict.reason == .accepted) {
            try w.print("--- accepted, {d:.1} us\n", .{sc.secs * 1e6});
        } else {
            try w.print("--- rejected ({t}): {s}\n", .{ sc.verdict.reason, sc.verdict.detail });
        }
        try w.print("{s}\n", .{sc.src});
    }
    try w.writeAll("\nPropose new kernels, each in its own ```c block.\n");
    return out.written();
}

const SearchResult = struct {
    best: ?Scored,
    evaluated: usize, // candidates actually built and judged
    rejected: usize, // of those, how many the harness turned down
};

/// The loop: `rounds` rounds, at most `per_round` new candidates each, a
/// population of the `keep` fastest accepted kernels.
fn llmSearch(alloc: std.mem.Allocator, proposer: Proposer, evaluator: Evaluator, rounds: usize, per_round: usize, keep: usize) !SearchResult {
    var population: std.ArrayList(Scored) = .empty;
    var last_round: std.ArrayList(Scored) = .empty;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var evaluated: usize = 0;
    var rejected: usize = 0;
    for (0..rounds) |_| {
        const prompt = try writePrompt(alloc, population.items, last_round.items);
        const candidates = try proposer.propose(alloc, prompt);
        last_round.clearRetainingCapacity();
        var taken: usize = 0;
        for (candidates) |src| {
            if (taken == per_round) break;
            if (seen.contains(src)) continue;
            try seen.put(alloc, src, {});
            taken += 1;
            const sc = try evaluator.eval(alloc, src);
            evaluated += 1;
            try last_round.append(alloc, sc);
            if (sc.verdict.reason == .accepted) try population.append(alloc, sc) else rejected += 1;
        }
        std.mem.sort(Scored, population.items, {}, fasterScored);
        population.shrinkRetainingCapacity(@min(keep, population.items.len));
    }
    return .{ .best = if (population.items.len > 0) population.items[0] else null, .evaluated = evaluated, .rejected = rejected };
}

/// The space both searches share: register blocking (197) of UI rows by
/// UJ columns, with k unrolled by UK, every tail handled.
const Opts = struct { ui: usize = 1, uj: usize = 1, uk: usize = 1 };

fn renderBlocked(alloc: std.mem.Allocator, o: Opts) ![]const u8 {
    return std.fmt.allocPrint(alloc,
        \\#define UI {d}
        \\#define UJ {d}
        \\#define UK {d}
        \\void kernel(float *c, const float *a, const float *b, int m, int n, int k) {{
        \\  int mi = m - m % UI, nj = n - n % UJ;
        \\  for (int i = 0; i < mi; i += UI)
        \\    for (int j = 0; j < nj; j += UJ) {{
        \\      float acc[UI][UJ] = {{{{0}}}};
        \\      int q = 0;
        \\      for (; q + UK <= k; q += UK)
        \\        for (int u = 0; u < UK; u++)
        \\          for (int r = 0; r < UI; r++)
        \\            for (int v = 0; v < UJ; v++) acc[r][v] += a[(i + r)*k + q + u] * b[(q + u)*n + j + v];
        \\      for (; q < k; q++)
        \\        for (int r = 0; r < UI; r++)
        \\          for (int v = 0; v < UJ; v++) acc[r][v] += a[(i + r)*k + q] * b[q*n + j + v];
        \\      for (int r = 0; r < UI; r++)
        \\        for (int v = 0; v < UJ; v++) c[(i + r)*n + j + v] = acc[r][v];
        \\    }}
        \\  /* the tails: columns past nj in the blocked rows, then rows past mi */
        \\  for (int i = 0; i < m; i++)
        \\    for (int j = (i < mi ? nj : 0); j < n; j++) {{
        \\      float acc = 0.0f;
        \\      for (int q = 0; q < k; q++) acc += a[i*k + q] * b[q*n + j];
        \\      c[i*n + j] = acc;
        \\    }}
        \\}}
        \\
    , .{ o.ui, o.uj, o.uk });
}

/// Read the opts back out of a generated kernel, or null if it isn't one.
fn parseOpts(src: []const u8) ?Opts {
    var o: Opts = .{};
    inline for (.{ .{ "#define UI ", "ui" }, .{ "#define UJ ", "uj" }, .{ "#define UK ", "uk" } }) |d| {
        const at_ = std.mem.find(u8, src, d[0]) orelse return null;
        const rest = src[at_ + d[0].len ..];
        const end = std.mem.findScalar(u8, rest, '\n') orelse return null;
        @field(o, d[1]) = std.fmt.parseInt(usize, rest[0..end], 10) catch return null;
    }
    return o;
}

/// Whether opts stay inside the space: factors up to 8, and at most 32
/// accumulators, so they fit in registers.
fn allowed(o: Opts) bool {
    return o.ui <= 8 and o.uj <= 8 and o.uk <= 8 and o.ui * o.uj <= 32;
}

/// The neighbors of o: one factor doubled.
fn neighbors(o: Opts) [3]Opts {
    return .{ .{ .ui = o.ui * 2, .uj = o.uj, .uk = o.uk }, .{ .ui = o.ui, .uj = o.uj * 2, .uk = o.uk }, .{ .ui = o.ui, .uj = o.uj, .uk = o.uk * 2 } };
}

/// BEAM (200) over the same space, through the same evaluator: start from
/// no blocking, try every neighbor of every kernel in the beam, keep the
/// fastest `width`, stop when the best stops getting faster.
fn beam(alloc: std.mem.Allocator, evaluator: Evaluator, width: usize) !SearchResult {
    var seen: std.AutoHashMapUnmanaged(Opts, void) = .empty;
    var current: std.ArrayList(Scored) = .empty;
    const start = try evaluator.eval(alloc, try renderBlocked(alloc, .{}));
    try seen.put(alloc, .{}, {});
    var evaluated: usize = 1;
    var rejected: usize = 0;
    try current.append(alloc, start);
    var best = start;
    while (true) {
        var next: std.ArrayList(Scored) = .empty;
        for (current.items) |sc| {
            for (neighbors(parseOpts(sc.src).?)) |o| {
                if (!allowed(o) or seen.contains(o)) continue;
                try seen.put(alloc, o, {});
                const r = try evaluator.eval(alloc, try renderBlocked(alloc, o));
                evaluated += 1;
                if (r.verdict.reason == .accepted) try next.append(alloc, r) else rejected += 1;
            }
        }
        std.mem.sort(Scored, next.items, {}, fasterScored);
        if (next.items.len == 0 or next.items[0].secs >= best.secs) break;
        best = next.items[0];
        current.clearRetainingCapacity();
        try current.appendSlice(alloc, next.items[0..@min(width, next.items.len)]);
    }
    return .{ .best = best, .evaluated = evaluated, .rejected = rejected };
}

/// The stand-in for a model: a script that reads the prompt and nothing
/// else. Round one: a guess with a typo, a guess that drops the tails,
/// and a plain one. After that: fix what the compiler complained about,
/// and climb from the best kernel the prompt shows.
const ScriptedProposer = struct {
    round: usize = 0,

    fn propose(ctx: *anyopaque, alloc: std.mem.Allocator, prompt: []const u8) anyerror![]const []const u8 {
        const self: *ScriptedProposer = @ptrCast(@alignCast(ctx));
        defer self.round += 1;
        var out: std.ArrayList([]const u8) = .empty;
        if (self.round == 0) {
            try out.append(alloc, try typoed(alloc, .{ .ui = 2, .uj = 4, .uk = 1 }));
            try out.append(alloc, try tailless(alloc, .{ .ui = 4, .uj = 4, .uk = 1 }));
            try out.append(alloc, try renderBlocked(alloc, .{ .ui = 1, .uj = 4, .uk = 1 }));
            return out.items;
        }
        // the compiler said a ';' was missing: put it back
        if (std.mem.find(u8, prompt, "rejected (compile_error)") != null and std.mem.find(u8, prompt, "expected ';'") != null)
            try out.append(alloc, try renderBlocked(alloc, .{ .ui = 2, .uj = 4, .uk = 1 }));
        // climb from the best kernel shown
        const shown = std.mem.find(u8, prompt, "BEST SO FAR") orelse return out.items;
        const best = parseOpts(prompt[shown..]) orelse return out.items;
        for (neighbors(best)) |o| if (allowed(o)) try out.append(alloc, try renderBlocked(alloc, o));
        try out.append(alloc, try renderBlocked(alloc, best)); // models repeat themselves
        return out.items;
    }

    fn proposer(self: *ScriptedProposer) Proposer {
        return .{ .ctx = self, .proposeFn = propose };
    }
};

/// A generated kernel with one ';' deleted: the kind of slip a model makes.
fn typoed(alloc: std.mem.Allocator, o: Opts) ![]const u8 {
    return std.mem.replaceOwned(u8, alloc, try renderBlocked(alloc, o), "int q = 0;", "int q = 0");
}

/// A generated kernel without its tail loops: fast, and right only when
/// the shape divides evenly. 272's audit catches it.
fn tailless(alloc: std.mem.Allocator, o: Opts) ![]const u8 {
    const src = try renderBlocked(alloc, o);
    const cut = std.mem.find(u8, src, "  /* the tails").?;
    return std.mem.concat(alloc, u8, &.{ src[0..cut], "}\n" });
}

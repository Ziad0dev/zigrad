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
        if (kind != .string or !⟪std.mem.eql(u8, kind.string, "text")|||???⟫) continue;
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
        const start = ⟪line_end + 1|||???⟫;
        const close = std.mem.findPos(u8, text, start, "```") orelse break;
        try out.append(alloc, text[start..close]);
        pos = ⟪close + 3|||???⟫;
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
        if (⟪std.mem.find(u8, src, f[0]) != null|||???⟫) return std.fmt.allocPrint(alloc, "#error \"rejected before compiling: {s}\"\n", .{f[1]});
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
    if (⟪!std.mem.eql(u8, o, "1") or k.len == 0|||???⟫) return null;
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

//@include harness

//@include audit

//@include timing

//@include search

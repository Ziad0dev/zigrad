// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
//
// ─── Exercise 190b: week 1's tests, due Monday ────────────────────────
//
// The game from 190, now played the way 10-411 grades it. Each Monday you
// hand in ten test FILES. Each one is run first on the course's oracle,
// which is openly available, so a wrong test is caught before it counts.
// Then every student's compiler runs it, and a correct test that breaks
// other compilers earns bonus credit.
//
// A test's name says what should happen to it (190a):
//
//     div_by_zero.uir                 MATCH
//     mismatch_off_by_one.uir         MISMATCH
//     rejected_index_past_end.uir     REJECTED
//     overbudget_hidden_loop.uir      OVERBUDGET
//
// So a test can catch a bug in four ways, not one. It can compute a wrong
// value. It can be REJECTED when it's fine, or accepted when it isn't.
// Or it can be priced wrong, so it runs when it should be over budget, or
// is over budget when it should run.
//
// The "other compilers" are 190a's compiler with one bug planted in it.
// Each is a mistake that's easy to make when you read the spec quickly:
//
//     div_zero_is_zero    x DIV 0 is 0, as in tinygrad, not -1
//     cost_per_use        a node pays once per USE: cost(u) = own + the
//                         sum of cost(src), the obvious recursion
//     wrapped_bounds      bounds that overflow wrap around like values,
//                         instead of becoming I
//     loose_mod           x MOD d is always [0, d - 1], even when x's
//                         two ends have the same quotient
//     shl_no_mod          SHL shifts by y itself, not y MOD 32
//     unchecked_limits    a CALL's arguments are never checked against
//                         the PARAM's limits
//     trunc_div           DIV and MOD truncate toward zero, like C's /
//                         and %, instead of flooring
//     index_off_by_one    an index is checked against [0, n], not
//                         [0, n - 1]
//     scope_enters_calls  finding a CALL's PARAMs walks into the bodies of
//                         the CALLs inside it, and finds theirs too
//     count_repeats       the node limit counts every node the file asks
//                         for, so a literal used twice counts twice
//
// Bugs like to hide. x MOD 0 is x on both compilers, because MOD is
// defined from DIV and 0 times anything is 0. A program that shares no
// nodes costs the same counted either way. Bounds that wrap can still
// come out negative, so the file is rejected anyway. When x already
// lies in [0, d - 1], MOD gives x and the loose rule doesn't matter.
// A shift by less than 32 doesn't care about MOD 32. An argument that
// fits its limits passes with or without the check. Floor and truncation
// agree unless exactly one side is negative. A literal index past the end
// is caught anyway, when it runs: the off-by-one check only matters for a
// PARAM whose limits reach exactly n. A nested CALL whose PARAMs match the
// outer ones (same slot, same dtype) looks fine either way. And a file
// that never repeats a node has the same count both ways. Your test has
// to reach the case where the bug shows.
//
// That's ten bugs, so ten tests: one Monday's worth. Every one of them is
// a bug a real student compiler has. project/week1/tests has more, one
// file per edge case, and grade.sh runs any compiler over them.
//
// YOUR TASK: write ten tests, a name and a file each, one to catch each
// bug. Each must pass on the real compiler. The limits apply, so keep
// each file under 100 nodes (or exactly at it, for the last one).
//
const std = @import("std");

const Test = struct { name: []const u8, text: []const u8 };

const div_zero_test: Test = .{ .name = "div_by_zero.uir", .text =
    \\%q = div 7 0
    \\%t = assert %q -1
};

const cost_per_use_test: Test = .{ .name = "shared_adds.uir", .text =
    \\%a0 = add 1 1
    \\%a1 = add %a0 %a0
    \\%a2 = add %a1 %a1
    \\%a3 = add %a2 %a2
    \\%a4 = add %a3 %a3
    \\%a5 = add %a4 %a4
    \\%a6 = add %a5 %a5
    \\%a7 = add %a6 %a6
    \\%a8 = add %a7 %a7
    \\%a9 = add %a8 %a8
    \\%a10 = add %a9 %a9
    \\%a11 = add %a10 %a10
    \\%a12 = add %a11 %a11
    \\%a13 = add %a12 %a12
    \\%a14 = add %a13 %a13
    \\%a15 = add %a14 %a14
    \\%a16 = add %a15 %a15
    \\%a17 = add %a16 %a16
    \\%a18 = add %a17 %a17
    \\%a19 = add %a18 %a18
    \\%t = assert %a19 1048576
};

const wrapped_bounds_test: Test = .{ .name = "rejected_square_wraps.uir", .text =
    \\%x = param [] [0 65536] slot=0 dtype=i32 addrspace=ALU
    \\%s = mul %x %x
    \\%v = index [7] %s
    \\%c = call %v 0
    \\%t = assert %c 7
};

const loose_mod_test: Test = .{ .name = "mod_one_quotient.uir", .text =
    \\%x = param [] [5 8] slot=0 dtype=i32 addrspace=ALU
    \\%m = mod %x 5
    \\%v = index [10 20 30 40] %m
    \\%c = call %v 7
    \\%t = assert %c 30
};

const shl_no_mod_test: Test = .{ .name = "shl_by_33.uir", .text =
    \\%s = shl 1 33
    \\%t = assert %s 2
};

const unchecked_limits_test: Test = .{ .name = "rejected_argument_past_limit.uir", .text =
    \\%x = param [] [0 2] slot=0 dtype=i32 addrspace=ALU
    \\%y = add %x 1
    \\%c = call %y 5
    \\%t = assert %c 6
};

const trunc_div_test: Test = .{ .name = "div_floor_negative.uir", .text =
    \\%q = div -7 2
    \\%t = assert %q -4
};

const index_off_by_one_test: Test = .{ .name = "rejected_index_limit_one_past_end.uir", .text =
    \\%i = param [] [0 3] slot=0 dtype=i32 addrspace=ALU
    \\%v = index [10 20 30] %i
    \\%c = call %v 1
    \\%t = assert %c 20
};

const scope_enters_calls_test: Test = .{ .name = "nested_call_scopes.uir", .text =
    \\%b = param [] slot=0 dtype=bool addrspace=ALU
    \\%n = cast %b dtype=i32
    \\%inner = call %n true
    \\%x = param [] slot=0 dtype=i32 addrspace=ALU
    \\%s = add %x %inner
    \\%v = call %s 4
    \\%t = assert %v 5
};

const count_repeats_test: Test = .{ .name = "repeated_literals.uir", .text =
    \\%s = [1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1]
    \\%u = [1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1]
    \\%v = index %s 49
    \\%t = assert %v 1
};

fn outcomeWith(text: []const u8, bug: Bug) !Outcome {
    return compile(std.testing.allocator, text, bug, null);
}

fn expectCatches(tst: Test, bug: Bug) !void {
    const want = expectedOutcome(tst.name);
    const right = try outcomeWith(tst.text, .none);
    if (right != want) {
        std.debug.print("{s} expects {s}, but the CORRECT compiler says {s}:\n{s}\n", .{ tst.name, @tagName(want), @tagName(right), tst.text });
        return error.TestIsWrong;
    }
    if (try outcomeWith(tst.text, bug) == want) {
        std.debug.print("the {s} compiler passes {s} too:\n{s}\n", .{ @tagName(bug), tst.name, tst.text });
        return error.BugSurvived;
    }
}

test "the bugs hide: each of these passes on its buggy compiler" {
    const hiding = [_]struct { Bug, []const u8 }{
        .{ .div_zero_is_zero, "%q = mod 7 0\n%t = assert %q 7" },
        .{ .cost_per_use, "%a = add 2 4\n%b = add 3 3\n%p = mul %a %b\n%t = assert %p 36" },
        // 65535 squared wraps to -131071: still negative, so still rejected
        .{ .wrapped_bounds, "%x = param [] [0 65535] slot=0 dtype=i32 addrspace=ALU\n%s = mul %x %x\n%v = index [7] %s\n%c = call %v 0\n%t = assert %c 7" },
        .{ .loose_mod, "%x = param [] [0 9] slot=0 dtype=i32 addrspace=ALU\n%m = mod %x 4\n%v = index [10 20 30 40] %m\n%c = call %v 6\n%t = assert %c 30" },
        .{ .shl_no_mod, "%s = shl 1 31\n%t = assert %s -2147483648" },
        .{ .unchecked_limits, "%x = param [] [0 2] slot=0 dtype=i32 addrspace=ALU\n%y = add %x 1\n%c = call %y 2\n%t = assert %c 3" },
        .{ .trunc_div, "%q = div -8 2\n%t = assert %q -4" },
        .{ .index_off_by_one, "%v = index [10 20 30] 3\n%t = assert %v 30" },
        .{ .scope_enters_calls, "%x = param [] slot=0 dtype=i32 addrspace=ALU\n%d = add %x %x\n%y = add %x 1\n%i = call %d %y\n%v = call %i 4\n%t = assert %v 10" },
        .{ .count_repeats, "%s = add 1 2\n%t = assert %s 3" },
    };
    for (hiding) |h| {
        const right = try outcomeWith(h[1], .none);
        try std.testing.expectEqual(right, try outcomeWith(h[1], h[0]));
    }
}

test "catch DIV by zero being 0" {
    try expectCatches(div_zero_test, .div_zero_is_zero);
}

test "catch a cost that counts uses" {
    try expectCatches(cost_per_use_test, .cost_per_use);
}

test "catch bounds that wrap around" {
    try expectCatches(wrapped_bounds_test, .wrapped_bounds);
}

test "catch a loose MOD" {
    try expectCatches(loose_mod_test, .loose_mod);
}

test "catch SHL without MOD 32" {
    try expectCatches(shl_no_mod_test, .shl_no_mod);
}

test "catch unchecked limits" {
    try expectCatches(unchecked_limits_test, .unchecked_limits);
}

test "catch C's division" {
    try expectCatches(trunc_div_test, .trunc_div);
}

test "catch an index check off by one" {
    try expectCatches(index_off_by_one_test, .index_off_by_one);
}

test "catch a scope walk that enters CALLs" {
    try expectCatches(scope_enters_calls_test, .scope_enters_calls);
}

test "catch a node limit that counts repeats" {
    try expectCatches(count_repeats_test, .count_repeats);
}

test "ten tests, ten different files" {
    const all = [_]Test{ div_zero_test, cost_per_use_test, wrapped_bounds_test, loose_mod_test, shl_no_mod_test, unchecked_limits_test, trunc_div_test, index_off_by_one_test, scope_enters_calls_test, count_repeats_test };
    for (all, 0..) |a, i| {
        try std.testing.expect(std.mem.endsWith(u8, a.name, ".uir"));
        for (all[i + 1 ..]) |b| try std.testing.expect(!std.mem.eql(u8, a.name, b.name));
    }
}

test "every bug is caught by one of the ten, and the real compiler by none" {
    const all = [_]Test{ div_zero_test, cost_per_use_test, wrapped_bounds_test, loose_mod_test, shl_no_mod_test, unchecked_limits_test, trunc_div_test, index_off_by_one_test, scope_enters_calls_test, count_repeats_test };
    for (std.enums.values(Bug)) |bug| {
        var caught = false;
        for (all) |tst| {
            const got = try outcomeWith(tst.text, bug);
            if (bug == .none) try std.testing.expectEqual(expectedOutcome(tst.name), got);
            if (got != expectedOutcome(tst.name)) caught = true;
        }
        try std.testing.expect(caught == (bug != .none));
    }
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

pub const Outcome = enum { MATCH, MISMATCH, REJECTED, OVERBUDGET };

/// Bugs that 190b plants in this compiler, one at a time. `.none` is the
/// compiler as the spec describes it. Ignore this until 190b.
pub const Bug = enum {
    none,
    div_zero_is_zero,
    cost_per_use,
    wrapped_bounds,
    loose_mod,
    shl_no_mod,
    unchecked_limits,
    trunc_div,
    index_off_by_one,
    scope_enters_calls,
    count_repeats,
};

const max_bytes = 4096;
const max_nodes = 100;
const max_edges = 300;
const budget = 1_000_000;

const min_i32: i64 = std.math.minInt(i32);
const max_i32: i64 = std.math.maxInt(i32);

pub const DType = enum { void, bool, i32 };
pub const AddrSpace = enum { ALU, GLOBAL };

pub const Op = enum { @"const", param, call, stack, index, cast, add, mul, max, div, mod, xor, shl, cmplt, where, assert };

pub const Arg = union(enum) {
    none,
    literal: struct { dtype: DType, value: i64 }, // bools are 0 and 1
    param: struct { slot: u32, dtype: DType, space: AddrSpace },
    cast: DType,
};

pub const UOp = struct {
    op: Op,
    src: []const *UOp,
    arg: Arg,
    // Filled in by validate(), from the srcs (182's recursive properties).
    dtype: DType = .void,
    shape: []const u32 = &.{},
    bounds: [2]i64 = .{ 0, 0 },
};

const Error = error{ Rejected, OutOfMemory };

const Graph = struct {
    alloc: std.mem.Allocator,
    /// Every node, in the order they were made, so srcs come first.
    nodes: std.ArrayList(*UOp) = .empty,
    /// How many nodes the parser asked for, repeats included (190b's bug).
    asked: usize = 0,
    bug: Bug = .none,
    /// Why the file was rejected, for the tests' error messages.
    why: []const u8 = "",

    fn reject(g: *Graph, why: []const u8) error{Rejected} {
        g.why = why;
        return error.Rejected;
    }

    /// The node (op, src, arg), made only if it doesn't exist yet. A
    /// linear search is fine under 100 nodes. 182 hashes.
    fn make(g: *Graph, op: Op, src: []const *UOp, arg: Arg) Error!*UOp {
        g.asked += 1;
        for (g.nodes.items) |u| {
            if (u.op == op and std.mem.eql(*UOp, u.src, src) and std.meta.eql(u.arg, arg)) return u;
        }
        const u = try g.alloc.create(UOp);
        u.* = .{ .op = op, .src = try g.alloc.dupe(*UOp, src), .arg = arg };
        try g.nodes.append(g.alloc, u);
        return u;
    }
};

// ─── Tokens and parsing ───────────────────────────────────────────────

const Token = union(enum) {
    def: []const u8, //  %x=  or  %x =
    ref: []const u8,
    int: i64,
    boolean: bool,
    op: Op,
    attr: struct { key: []const u8, value: []const u8 },
    open,
    close,
    eof,
};

fn isNameChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r';
}

/// Where one word ends.
fn isBreak(c: u8) bool {
    return isSpace(c) or c == '[' or c == ']' or c == '#';
}

/// An INT is -?[0-9]+ or 0x[0-9a-fA-F]+, and it must fit in an i32.
/// (The spec doesn't say what 0xffffffff means. Here it's 4294967295,
/// too big, so it's rejected.)
fn parseLiteral(word: []const u8) ?i64 {
    const hex = std.mem.startsWith(u8, word, "0x");
    const digits = if (hex) word[2..] else if (std.mem.startsWith(u8, word, "-")) word[1..] else word;
    if (digits.len == 0) return null;
    for (digits) |c| if (!(if (hex) std.ascii.isHex(c) else std.ascii.isDigit(c))) return null;
    const v = (if (hex) std.fmt.parseInt(i64, digits, 16) else std.fmt.parseInt(i64, word, 10)) catch return null;
    return if (v >= min_i32 and v <= max_i32) v else null;
}

const Lexer = struct {
    text: []const u8,
    pos: usize = 0,

    /// Skip whitespace and # comments.
    fn skip(l: *Lexer) void {
        while (l.pos < l.text.len) {
            if (l.text[l.pos] == '#') {
                while (l.pos < l.text.len and l.text[l.pos] != '\n') l.pos += 1;
            } else if (isSpace(l.text[l.pos])) {
                l.pos += 1;
            } else break;
        }
    }

    fn next(l: *Lexer, g: *Graph) Error!Token {
        l.skip();
        if (l.pos == l.text.len) return .eof;
        switch (l.text[l.pos]) {
            '[' => {
                l.pos += 1;
                return .open;
            },
            ']' => {
                l.pos += 1;
                return .close;
            },
            '%' => {
                l.pos += 1;
                const start = l.pos;
                while (l.pos < l.text.len and isNameChar(l.text[l.pos])) l.pos += 1;
                const name = l.text[start..l.pos];
                if (name.len == 0) return g.reject("a name is % and then letters, digits or _");
                // "%x=" and "%x =" are both one token: look past the spaces
                // (only spaces, not comments) for an =
                var after = l.pos;
                while (after < l.text.len and isSpace(l.text[after])) after += 1;
                if (after < l.text.len and l.text[after] == '=') {
                    l.pos = after + 1;
                    return .{ .def = name };
                }
                if (l.pos < l.text.len and !isBreak(l.text[l.pos])) return g.reject("a name is % and then letters, digits or _");
                return .{ .ref = name };
            },
            else => {},
        }
        const start = l.pos;
        while (l.pos < l.text.len and !isBreak(l.text[l.pos])) l.pos += 1;
        const word = l.text[start..l.pos];
        if (std.mem.indexOfScalar(u8, word, '=')) |eq| {
            const key = word[0..eq];
            const value = word[eq + 1 ..];
            if (key.len == 0 or value.len == 0) return g.reject("an attribute is key=value, with no spaces");
            for (key) |c| if (!isNameChar(c)) return g.reject("an attribute's key is a word");
            return .{ .attr = .{ .key = key, .value = value } };
        }
        if (std.mem.eql(u8, word, "true")) return .{ .boolean = true };
        if (std.mem.eql(u8, word, "false")) return .{ .boolean = false };
        if (parseLiteral(word)) |v| return .{ .int = v };
        if (std.mem.eql(u8, word, "const")) return g.reject("a constant is written as its literal, not as const");
        if (std.meta.stringToEnum(Op, word)) |op| return .{ .op = op };
        return g.reject("not a token: an opcode is lowercase, and an int must fit in an i32");
    }
};

fn startsAtom(tok: Token) bool {
    return switch (tok) {
        .ref, .int, .boolean, .open => true,
        else => false,
    };
}

fn parseDType(g: *Graph, word: []const u8) Error!DType {
    if (std.mem.eql(u8, word, "i32")) return .i32;
    if (std.mem.eql(u8, word, "bool")) return .bool;
    return g.reject("week 1's dtypes are i32 and bool");
}

/// The arg that op's key=value attributes give it.
fn argOf(g: *Graph, op: Op, attrs: *std.StringHashMap([]const u8)) Error!Arg {
    switch (op) {
        .param => {
            const slot = attrs.get("slot") orelse return g.reject("a PARAM needs slot=");
            const dtype = attrs.get("dtype") orelse return g.reject("a PARAM needs dtype=");
            const space = attrs.get("addrspace") orelse return g.reject("a PARAM needs addrspace=");
            if (attrs.count() != 3) return g.reject("a PARAM has slot=, dtype= and addrspace=, and nothing else");
            for (slot) |c| if (!std.ascii.isDigit(c)) return g.reject("slot= is an unsigned decimal");
            return .{ .param = .{
                .slot = std.fmt.parseInt(u32, slot, 10) catch return g.reject("slot= is too big"),
                .dtype = try parseDType(g, dtype),
                .space = std.meta.stringToEnum(AddrSpace, space) orelse return g.reject("addrspace= is ALU or GLOBAL"),
            } };
        },
        .cast => {
            const dtype = attrs.get("dtype") orelse return g.reject("a CAST needs dtype=");
            if (attrs.count() != 1) return g.reject("a CAST has dtype= and nothing else");
            return .{ .cast = try parseDType(g, dtype) };
        },
        else => {
            if (attrs.count() != 0) return g.reject("only PARAM and CAST have attributes");
            return .none;
        },
    }
}

const Parser = struct {
    g: *Graph,
    lex: Lexer,
    tok: Token = .eof,
    names: std.StringHashMap(*UOp),

    fn advance(p: *Parser) Error!void {
        p.tok = try p.lex.next(p.g);
    }

    /// atom := REF | INT | BOOL | '[' atom* ']'
    fn atom(p: *Parser) Error!*UOp {
        const g = p.g;
        switch (p.tok) {
            .ref => |name| {
                const u = p.names.get(name) orelse return g.reject("a name is used before it's defined");
                try p.advance();
                return u;
            },
            .int => |v| {
                try p.advance();
                return g.make(.@"const", &.{}, .{ .literal = .{ .dtype = .i32, .value = v } });
            },
            .boolean => |b| {
                try p.advance();
                return g.make(.@"const", &.{}, .{ .literal = .{ .dtype = .bool, .value = @intFromBool(b) } });
            },
            .open => {
                try p.advance();
                var items: std.ArrayList(*UOp) = .empty;
                while (p.tok != .close) {
                    if (!startsAtom(p.tok)) return g.reject("a [ needs a ]");
                    try items.append(g.alloc, try p.atom());
                }
                try p.advance();
                return g.make(.stack, items.items, .none); // [1 2] is stack 1 2
            },
            else => return g.reject("expected a value"),
        }
    }

    /// binding := DEF rhs,  rhs := OP atom* ATTR* | atom
    fn binding(p: *Parser) Error!*UOp {
        const g = p.g;
        const name = switch (p.tok) {
            .def => |n| n,
            else => return g.reject("every line starts with %name ="),
        };
        try p.advance();
        const u = switch (p.tok) {
            .op => |op| blk: {
                try p.advance();
                var src: std.ArrayList(*UOp) = .empty;
                while (startsAtom(p.tok)) try src.append(g.alloc, try p.atom());
                var attrs = std.StringHashMap([]const u8).init(g.alloc);
                while (p.tok == .attr) {
                    if (attrs.contains(p.tok.attr.key)) return g.reject("attribute keys are unique");
                    try attrs.put(p.tok.attr.key, p.tok.attr.value);
                    try p.advance();
                }
                if (p.tok != .def and p.tok != .eof) return g.reject("attributes come after all the srcs");
                break :blk try g.make(op, src.items, try argOf(g, op, &attrs));
            },
            else => if (startsAtom(p.tok)) try p.atom() else return g.reject("expected an op or a value after ="),
        };
        if (p.names.contains(name)) return g.reject("each name is defined once");
        try p.names.put(name, u);
        return u;
    }
};

/// file := binding+ EOF. Gives the last line's node.
fn parse(g: *Graph, text: []const u8) Error!*UOp {
    var p = Parser{ .g = g, .lex = .{ .text = text }, .names = .init(g.alloc) };
    try p.advance();
    if (p.tok == .eof) return g.reject("a file has at least one line");
    var last: *UOp = undefined;
    while (p.tok != .eof) last = try p.binding();
    return last;
}

// ─── Bounds ───────────────────────────────────────────────────────────

/// I: everything a dtype can hold.
fn fullRange(dtype: DType) [2]i64 {
    return if (dtype == .bool) .{ 0, 1 } else .{ min_i32, max_i32 };
}

fn hullOf(xs: []const i64) [2]i64 {
    return .{ std.mem.min(i64, xs), std.mem.max(i64, xs) };
}

/// Keep the low 32 bits, as a signed number.
fn wrap(x: i64) i64 {
    return @as(i32, @truncate(x));
}

/// An interval worked out with exact maths, made into bounds of a dtype.
fn fitBounds(g: *Graph, dtype: DType, lo: i64, hi: i64) [2]i64 {
    if (dtype == .bool) {
        if (lo == 0 and hi == 0) return .{ 0, 0 }; //   always zero: false
        if (lo > 0 or hi < 0) return .{ 1, 1 }; //   never zero: true
        return .{ 0, 1 };
    }
    if (lo >= min_i32 and hi <= max_i32) return .{ lo, hi };
    if (g.bug == .wrapped_bounds) return hullOf(&.{ wrap(lo), wrap(hi) });
    // Some value wrapped around, and then it could be anything.
    return fullRange(.i32);
}

/// Floor division, and -1 for a zero divisor.
fn floorDiv(x: i64, y: i64) i64 {
    if (y == 0) return -1;
    return @divFloor(x, y);
}

/// x - y * floorDiv(x, y): so x MOD 0 is x.
fn floorMod(x: i64, y: i64) i64 {
    return x - y * floorDiv(x, y);
}

/// The k in SHL: how far y shifts.
fn shiftAmount(y: i64) i64 {
    return floorMod(y, 32);
}

fn modBounds(g: *Graph, x: [2]i64, y: [2]i64) [2]i64 {
    if (y[0] != y[1]) return fullRange(.i32); // y varies: anything
    const d = y[0];
    if (d == 0) return x; // x MOD 0 is x
    // If both ends of x have the same quotient, so does everything
    // between them, and the remainder just climbs from one end to the other.
    const same_quotient = g.bug != .loose_mod and floorDiv(x[0], d) == floorDiv(x[1], d);
    if (same_quotient) return hullOf(&.{ floorMod(x[0], d), floorMod(x[1], d) });
    // Otherwise, every remainder there is: they take the sign of d.
    return if (d > 0) .{ 0, d - 1 } else .{ d + 1, 0 };
}

fn shlBounds(g: *Graph, x: [2]i64, y: [2]i64) [2]i64 {
    var out = [2]i64{ std.math.maxInt(i64), std.math.minInt(i64) };
    // every k that y can give: 32 values of y in a row give them all
    var yy = y[0];
    while (yy <= y[1] and yy - y[0] < 32) : (yy += 1) {
        const power = @as(i64, 1) << @intCast(shiftAmount(yy));
        out[0] = @min(out[0], x[0] * power);
        out[1] = @max(out[1], x[1] * power);
    }
    return fitBounds(g, .i32, out[0], out[1]);
}

/// u's bounds, from its srcs' (which are already known).
fn boundsOf(g: *Graph, u: *UOp) [2]i64 {
    const s = u.src;
    const x = if (s.len > 0) s[0].bounds else fullRange(.i32);
    const y = if (s.len > 1) s[1].bounds else fullRange(.i32);
    return switch (u.op) {
        .@"const" => .{ u.arg.literal.value, u.arg.literal.value },
        .param => if (s.len == 2) .{ s[1].src[0].bounds[0], s[1].src[1].bounds[0] } else fullRange(u.dtype),
        .call => x, //  the body's: they hold for every argument that fits the limits
        .index => x,
        .stack => if (s.len == 0) fullRange(.i32) else bounds: {
            var out = x;
            for (s) |e| out = hullOf(&.{ out[0], out[1], e.bounds[0], e.bounds[1] });
            break :bounds out;
        },
        .cast => fitBounds(g, u.dtype, x[0], x[1]),
        .add => fitBounds(g, u.dtype, x[0] + y[0], x[1] + y[1]),
        .mul => m: {
            const c = hullOf(&.{ x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1] });
            break :m fitBounds(g, u.dtype, c[0], c[1]);
        },
        .max => fitBounds(g, u.dtype, @max(x[0], y[0]), @max(x[1], y[1])),
        .div => if (y[0] != y[1]) fullRange(.i32) else q: {
            const q = hullOf(&.{ floorDiv(x[0], y[0]), floorDiv(x[1], y[0]) });
            break :q fitBounds(g, .i32, q[0], q[1]);
        },
        .mod => modBounds(g, x, y),
        .xor => if (x[0] == x[1] and y[0] == y[1]) fitBounds(g, u.dtype, x[0] ^ y[0], x[0] ^ y[0]) else fullRange(u.dtype),
        .shl => shlBounds(g, x, y),
        .cmplt => if (x[1] < y[0]) .{ 1, 1 } else if (x[0] >= y[1]) .{ 0, 0 } else .{ 0, 1 },
        .where => w: {
            const a = s[1].bounds;
            const b = s[2].bounds;
            if (x[0] == 1) break :w a; //  always true
            if (x[1] == 0) break :w b; //  always false
            break :w hullOf(&.{ a[0], a[1], b[0], b[1] });
        },
        .assert => fullRange(.i32),
    };
}

// ─── Validation ───────────────────────────────────────────────────────

fn isVoid(u: *const UOp) bool {
    return u.op == .stack and u.src.len == 0;
}

fn isLiteral(u: *const UOp) bool {
    if (u.op == .@"const") return true;
    if (u.op != .stack or u.src.len == 0) return false;
    for (u.src) |e| if (e.op != .@"const") return false;
    return true;
}

fn elements(shape: []const u32) u64 {
    var count: u64 = 1;
    for (shape) |d| count *= d;
    return count;
}

fn requireValue(g: *Graph, u: *const UOp) Error!void {
    if (u.dtype == .void) return g.reject("[] is VOID, the scalar shape marker, not a value");
}

/// An ALU op's srcs: `count` of them, each a scalar value.
fn requireAlu(g: *Graph, s: []const *UOp, count: usize) Error!void {
    if (s.len != count) return g.reject("an ALU op has the wrong number of srcs");
    for (s) |x| {
        try requireValue(g, x);
        if (x.shape.len != 0) return g.reject("ALU ops take scalars");
    }
}

/// u's dtype, shape and bounds, or a rejection. Its srcs are done already.
fn check(g: *Graph, u: *UOp) Error!void {
    const s = u.src;
    switch (u.op) {
        .@"const" => u.dtype = u.arg.literal.dtype,
        .stack => if (s.len == 0) {
            u.dtype = .void;
        } else {
            for (s) |e| {
                try requireValue(g, e);
                if (e.dtype != s[0].dtype or !std.mem.eql(u32, e.shape, s[0].shape)) return g.reject("a STACK's elements share one dtype and one shape");
            }
            if (s[0].shape.len != 0) return g.reject("week 1 shapes have rank 0 or 1");
            u.dtype = s[0].dtype;
            u.shape = try g.alloc.dupe(u32, &.{@intCast(s.len)});
        },
        .param => {
            const a = u.arg.param;
            if (s.len == 0 or s.len > 2) return g.reject("a PARAM takes a shape, then optional limits");
            if (!isVoid(s[0])) return g.reject("week 1 PARAMs are scalars: param []");
            if (a.space != .ALU) return g.reject("week 1 PARAMs are in addrspace=ALU");
            u.dtype = a.dtype;
            if (s.len == 2) {
                const l = s[1];
                if (l.op != .stack or l.src.len != 2 or !isLiteral(l)) return g.reject("a PARAM's limits are [lo hi], two literals");
                if (l.dtype != a.dtype) return g.reject("a PARAM's limits have its dtype");
                if (l.src[0].bounds[0] > l.src[1].bounds[0]) return g.reject("a PARAM's limits need lo <= hi");
            }
        },
        .call => {
            if (s.len == 0) return g.reject("a CALL needs a body");
            for (s) |e| {
                try requireValue(g, e);
                if (e.shape.len != 0) return g.reject("ALU arguments and returns are scalars");
            }
            u.dtype = s[0].dtype;
        },
        .index => {
            if (s.len < 2) return g.reject("an INDEX takes a value and at least one index");
            try requireValue(g, s[0]);
            const k = s.len - 1;
            if (k > s[0].shape.len) return g.reject("an INDEX has more indices than axes");
            for (s[1..], s[0].shape[0..k]) |i, n| {
                try requireValue(g, i);
                if (i.dtype != .i32 or i.shape.len != 0) return g.reject("an index is a scalar i32");
                const last: i64 = if (g.bug == .index_off_by_one) n else @as(i64, n) - 1;
                if (i.bounds[0] < 0 or i.bounds[1] > last) return g.reject("an index can fall outside its axis");
            }
            u.dtype = s[0].dtype;
            u.shape = s[0].shape[k..];
        },
        .cast => {
            try requireAlu(g, s, 1);
            u.dtype = u.arg.cast;
        },
        .add, .mul, .max, .xor => {
            try requireAlu(g, s, 2);
            if (s[0].dtype != s[1].dtype) return g.reject("an ALU op's srcs have one dtype");
            u.dtype = s[0].dtype;
        },
        .div, .mod, .shl => {
            try requireAlu(g, s, 2);
            if (s[0].dtype != .i32 or s[1].dtype != .i32) return g.reject("DIV, MOD and SHL are i32 only");
            u.dtype = .i32;
        },
        .cmplt => {
            try requireAlu(g, s, 2);
            if (s[0].dtype != s[1].dtype) return g.reject("CMPLT compares two things of one dtype");
            u.dtype = .bool;
        },
        .where => {
            try requireAlu(g, s, 3);
            if (s[0].dtype != .bool) return g.reject("WHERE's condition is a bool");
            if (s[1].dtype != s[2].dtype) return g.reject("WHERE's two sides have one dtype");
            u.dtype = s[1].dtype;
        },
        .assert => {
            if (s.len != 2) return g.reject("an ASSERT compares two things");
            try requireValue(g, s[0]);
            if (s[0].shape.len != 0) return g.reject("the program's return value is a scalar");
            if (!isLiteral(s[1])) return g.reject("an ASSERT expects a literal, or a stack of literals");
            if (s[0].dtype != s[1].dtype or !std.mem.eql(u32, s[0].shape, s[1].shape)) return g.reject("an ASSERT's two sides have one dtype and one shape");
            u.dtype = s[0].dtype;
        },
    }
    u.bounds = boundsOf(g, u);
}

fn visit(g: *Graph, u: *UOp, enter_calls: bool, seen: *std.AutoHashMap(*UOp, void), out: *std.ArrayList(*UOp)) Error!void {
    if (seen.contains(u)) return;
    try seen.put(u, {});
    for (u.src, 0..) |s, i| {
        if (u.op == .call and i == 0 and !enter_calls) continue; // a body is a scope of its own
        try visit(g, s, enter_calls, seen, out);
    }
    try out.append(g.alloc, u);
}

/// Every node `root` reaches, each once. Without enter_calls, that's
/// root's scope: CALL arguments are followed, but not CALL bodies.
fn reach(g: *Graph, root: *UOp, enter_calls: bool) Error![]*UOp {
    var seen = std.AutoHashMap(*UOp, void).init(g.alloc);
    var out: std.ArrayList(*UOp) = .empty;
    try visit(g, root, enter_calls, &seen, &out);
    return out.items;
}

/// The PARAMs in a CALL's body each get an argument that fits them.
fn checkCall(g: *Graph, c: *UOp) Error!void {
    const args = c.src[1..];
    var by_slot = std.AutoHashMap(u32, *UOp).init(g.alloc);
    for (try reach(g, c.src[0], g.bug == .scope_enters_calls)) |p| {
        if (p.op != .param) continue;
        const slot = p.arg.param.slot;
        if (by_slot.get(slot)) |other| if (other != p) return g.reject("a function has one PARAM per slot");
        try by_slot.put(slot, p);
        if (slot >= args.len) return g.reject("a CALL has no argument for a slot its body uses");
        const a = args[slot];
        // (and the same address space: in week 1, everything is ALU)
        if (a.dtype != p.dtype or !std.mem.eql(u32, a.shape, p.shape)) return g.reject("an argument has its PARAM's dtype and shape");
        if (g.bug == .unchecked_limits) continue;
        if (a.bounds[0] < p.bounds[0] or a.bounds[1] > p.bounds[1]) return g.reject("an argument's bounds must fit its PARAM's limits");
    }
}

fn validate(g: *Graph, root: *UOp) Error!void {
    for (g.nodes.items) |u| try check(g, u);
    if (root.op != .assert) return g.reject("a test ends with an assert");
    for (g.nodes.items) |u| {
        if (u.op == .assert and u != root) return g.reject("a test has one assert");
        for (u.src) |s| if (s.op == .assert) return g.reject("an assert is never an operand");
        if (u.op == .call) try checkCall(g, u);
    }
    if ((try reach(g, root, true)).len != g.nodes.items.len) return g.reject("every node must be reachable from the assert");
    for (try reach(g, root, false)) |u| if (u.op == .param) return g.reject("this PARAM is in no CALL, so nothing gives it a value");
}

// ─── Cost ─────────────────────────────────────────────────────────────

const CostMemo = std.AutoHashMap(*UOp, u64);

/// What u pays itself. A CALL's price includes its body's.
fn ownCost(g: *Graph, u: *UOp, memo: *CostMemo) Error!u64 {
    return switch (u.op) {
        .@"const", .param, .assert => 0,
        .index => 1,
        .stack => if (u.src.len == 0) 1 else elements(u.shape),
        .call => 1 +| try scopeCost(g, u.src[0], memo),
        else => elements(u.shape), // ALU ops: 1 per element
    };
}

/// The cost of root's scope: each node in it pays, once. (+| saturates:
/// a cost past the budget is over, whatever its exact value.)
fn scopeCost(g: *Graph, root: *UOp, memo: *CostMemo) Error!u64 {
    if (memo.get(root)) |c| return c;
    var total: u64 = 0;
    for (try reach(g, root, false)) |u| total +|= try ownCost(g, u, memo);
    try memo.put(root, total);
    return total;
}

/// 190b's bug: a node pays once per use, as if the graph were a tree.
fn treeCost(g: *Graph, u: *UOp, memo: *CostMemo) Error!u64 {
    if (memo.get(u)) |c| return c;
    var total: u64 = if (u.op == .call) 1 else try ownCost(g, u, memo);
    for (u.src) |s| total +|= try treeCost(g, s, memo);
    try memo.put(u, total);
    return total;
}

fn programCost(g: *Graph, root: *UOp) Error!u64 {
    var memo = CostMemo.init(g.alloc);
    return if (g.bug == .cost_per_use) treeCost(g, root, &memo) else scopeCost(g, root, &memo);
}

// ─── Running it ───────────────────────────────────────────────────────

/// One CALL's run: its arguments by slot, and what it has computed.
const Frame = struct {
    args: []const []const i64,
    memo: std.AutoHashMap(*UOp, []const i64),
};

/// x << k, in 64 bits. Anything shifted 64 or more is 0.
fn shiftLeft(x: i64, k: i64) i64 {
    if (k < 0 or k > 63) return 0;
    const bits: u64 = @bitCast(x);
    return @bitCast(bits << @intCast(k));
}

fn fitValue(dtype: DType, v: i64) i64 {
    return if (dtype == .bool) @intFromBool(v != 0) else wrap(v);
}

fn alu(g: *Graph, u: *const UOp, x: i64, y: i64, z: i64) i64 {
    const r: i64 = switch (u.op) {
        .cast => x,
        .add => x + y, // exact in i64: two i32s can't overflow it
        .mul => x * y,
        .max => @max(x, y),
        .xor => x ^ y,
        .div => if (g.bug == .div_zero_is_zero and y == 0) 0 else if (g.bug == .trunc_div and y != 0) @divTrunc(x, y) else floorDiv(x, y),
        .mod => if (g.bug == .trunc_div and y != 0) @rem(x, y) else floorMod(x, y),
        .shl => shiftLeft(x, if (g.bug == .shl_no_mod) y else shiftAmount(y)),
        .cmplt => @intFromBool(x < y),
        .where => if (x != 0) y else z,
        else => unreachable,
    };
    return fitValue(u.dtype, r);
}

/// u's value, as its elements in row-major order.
fn evalNode(g: *Graph, f: *Frame, u: *UOp) Error![]const i64 {
    if (f.memo.get(u)) |v| return v;
    const v: []const i64 = switch (u.op) {
        .@"const" => try g.alloc.dupe(i64, &.{u.arg.literal.value}),
        .param => f.args[u.arg.param.slot],
        .stack => v: {
            var out: std.ArrayList(i64) = .empty;
            for (u.src) |e| try out.appendSlice(g.alloc, try evalNode(g, f, e));
            break :v out.items;
        },
        .index => v: {
            const whole = try evalNode(g, f, u.src[0]);
            var stride = whole.len;
            var offset: usize = 0;
            for (u.src[1..], u.src[0].shape[0 .. u.src.len - 1]) |i, n| {
                const at = (try evalNode(g, f, i))[0];
                // validation proved this can't happen, unless 190b broke it
                if (at < 0 or at >= n) return g.reject("an index fell outside its axis at run time");
                stride /= n;
                offset += @as(usize, @intCast(at)) * stride;
            }
            break :v whole[offset .. offset + stride];
        },
        .call => v: {
            const args = try g.alloc.alloc([]const i64, u.src.len - 1);
            for (args, u.src[1..]) |*a, e| a.* = try evalNode(g, f, e);
            var inner = Frame{ .args = args, .memo = .init(g.alloc) };
            break :v try evalNode(g, &inner, u.src[0]);
        },
        .assert => v: {
            const same = std.mem.eql(i64, try evalNode(g, f, u.src[0]), try evalNode(g, f, u.src[1]));
            break :v try g.alloc.dupe(i64, &.{@intFromBool(same)});
        },
        else => v: {
            var xyz = [3]i64{ 0, 0, 0 };
            for (u.src, 0..) |e, i| xyz[i] = (try evalNode(g, f, e))[0];
            break :v try g.alloc.dupe(i64, &.{alu(g, u, xyz[0], xyz[1], xyz[2])});
        },
    };
    try f.memo.put(u, v);
    return v;
}

// ─── The whole pipeline ───────────────────────────────────────────────

fn run(g: *Graph, text: []const u8) Error!Outcome {
    if (text.len > max_bytes) return .OVERBUDGET;
    const root = try parse(g, text);
    var edges: usize = 0;
    for (g.nodes.items) |u| edges += u.src.len;
    const nodes = if (g.bug == .count_repeats) g.asked else g.nodes.items.len;
    if (nodes >= max_nodes or edges >= max_edges) return .OVERBUDGET;
    try validate(g, root);
    if (try programCost(g, root) >= budget) return .OVERBUDGET;
    var top = Frame{ .args = &.{}, .memo = .init(g.alloc) };
    return if ((try evalNode(g, &top, root))[0] == 1) .MATCH else .MISMATCH;
}

/// One test file's outcome. With `why`, a rejection's reason is copied
/// there (as much as fits).
pub fn compile(alloc: std.mem.Allocator, text: []const u8, bug: Bug, why: ?*[128]u8) error{OutOfMemory}!Outcome {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    var g = Graph{ .alloc = arena.allocator(), .bug = bug };
    return run(&g, text) catch |err| switch (err) {
        error.Rejected => {
            if (why) |w| {
                @memset(w, 0);
                @memcpy(w[0..@min(w.len, g.why.len)], g.why[0..@min(w.len, g.why.len)]);
            }
            return .REJECTED;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
}

/// What a test file's name says it expects.
pub fn expectedOutcome(path: []const u8) Outcome {
    const name = std.fs.path.basename(path);
    if (std.mem.startsWith(u8, name, "mismatch_")) return .MISMATCH;
    if (std.mem.startsWith(u8, name, "rejected_")) return .REJECTED;
    if (std.mem.startsWith(u8, name, "overbudget_")) return .OVERBUDGET;
    return .MATCH;
}

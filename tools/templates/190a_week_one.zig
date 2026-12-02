//
// ─── Exercise 190a: week 1, the way it's graded ───────────────────────
//
// 10-411's first assignment (10-411.com/assignments/week1.pdf, the draft
// of November 2026) is one program, in any language:
//
//     ./compile [<file> ...]
//
// It prints one line per test file: the outcome, one space, the path.
//
//     REJECTED tests/week1/rejected_assert_dtype_mismatch.uir
//     MATCH tests/week1/add_fold.uir
//
// The outcome is decided in this order:
//
//     more than 4096 bytes                      OVERBUDGET   (not even parsed)
//     doesn't parse                             REJECTED
//     100+ nodes, or 300+ src edges             OVERBUDGET   (right after parsing)
//     breaks a dtype, shape, bounds or scope    REJECTED     (validation)
//       rule
//     static cost of 1,000,000 or more          OVERBUDGET   (nothing has run yet)
//     runs, and the assert's sides are equal    MATCH
//     runs, and they differ                     MISMATCH
//
// A test file's name says what it expects: no prefix means MATCH, and
// the prefixes mismatch_, rejected_ and overbudget_ mean the others.
// 190b is about writing those tests.
//
// 182–189 built tinygrad's UIR, which is much bigger. Week 1's is
// smaller and stricter, and where the two disagree, week 1 is what's
// graded:
//
//   * The dtypes are i32 and bool. f32 and RECIP come in week 3. A
//     literal has its own dtype, so 7 is an i32: nothing is weak (181).
//   * A line is `%x = op atom... key=value...` or `%x = atom`. An atom is
//     a %name, an int (-7, 0xff, 007), true or false, or [atoms]. There
//     are no (nested ops), {blocks} or floats, and `const` is not an op:
//     you write the literal itself.
//   * Shapes have rank 0 or 1, and ALU ops take only scalars.
//   * DIV by 0 is -1 (tinygrad says 0), and MOD by 0 gives back x. SHL
//     shifts by y MOD 32.
//   * `[]` is not an empty stack. It's VOID, the marker for a scalar
//     shape, as in `param []`.
//   * The file ends in its only assert, and every node must be reachable
//     from it.
//
// Three ideas are new.
//
// BOUNDS. Every node has an interval [lo, hi] that its value always lies
// in (185's vmin and vmax). It's computed from the node's srcs alone, so
// it holds on every call. A PARAM's bounds are its optional limits:
//
//     %i = param [] [0 2] slot=0 dtype=i32 addrspace=ALU
//     %v = index [10 20 30] %i         safe: indexes 0, 1 and 2 all exist
//
// With limits [0 3] instead, the file is REJECTED, even if every call
// passes 1. A CALL is rejected too if an argument's bounds don't fit
// inside its PARAM's limits. i32 arithmetic wraps around, so any bounds
// that leave i32 become I, the whole of i32: 2147483647 + 1 is
// -2147483648, and the bounds [2147483648, 2147483648] would be a lie.
// For a bool, the only bounds are [0, 0], [1, 1] and [0, 1], so every
// rule ends by fitting its interval to the result's dtype.
//
// COST. A price you can compute before running anything. Each node pays
// once, however many nodes use it. ALU ops and STACKs pay one per element
// of their result. INDEX and VOID pay 1. CONST, PARAM and ASSERT pay
// nothing. Because of hash-consing, that counts the work exactly:
//
//     %a = add 2 4      %b = add 3 3
//     mul %a %a         costs 2: there's one add, used twice
//     mul %a %b         costs 3: two adds
//
// A CALL costs 1 plus the cost of its body. A CALL with different
// arguments is a different node, so it pays again. A file can't hide a
// billion steps in 99 nodes: it would be OVERBUDGET.
//
// SCOPES. A PARAM belongs to the nearest CALL whose body reaches it
// without going through another CALL's body. Walking a scope means
// following a CALL's arguments but not its body (tinygrad's
// enter_calls=False, 184). The same scope walk does three jobs. It
// finds the PARAMs a CALL must give values to. It shows that the
// assert's own scope has no PARAMs, since nothing could give them values.
// And it sums the cost.
//
// Run it on your own files once it passes:
//
//     zig run solutions/190a_week_one.zig -- project/week1/tests/*.uir
//
// project/week1/ has a test suite, and a grader that works with any
// compiler, in any language: project/week1/grade.sh ./compile. The last
// test below runs this compiler over that suite.
//
// YOUR TASK: spot "%x =" in the lexer, fit bounds to their dtype, the MOD
// and SHL bounds, WHERE with a known condition, the INDEX check, the scope
// walk, the CALL's argument check, and what a CALL costs.
//
const std = @import("std");

//@export week_one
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
                if (⟪after < l.text.len and l.text[after] == '='|||???⟫) {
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
        if (⟪lo > 0 or hi < 0|||???⟫) return .{ 1, 1 }; //   never zero: true
        return .{ 0, 1 };
    }
    if (lo >= min_i32 and hi <= max_i32) return .{ lo, hi };
    if (g.bug == .wrapped_bounds) return hullOf(&.{ wrap(lo), wrap(hi) });
    // Some value wrapped around, and then it could be anything.
    return ⟪fullRange(.i32)|||???⟫;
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
    return ⟪floorMod(y, 32)|||???⟫;
}

fn modBounds(g: *Graph, x: [2]i64, y: [2]i64) [2]i64 {
    if (y[0] != y[1]) return fullRange(.i32); // y varies: anything
    const d = y[0];
    if (d == 0) return x; // x MOD 0 is x
    // If both ends of x have the same quotient, so does everything
    // between them, and the remainder just climbs from one end to the other.
    const same_quotient = g.bug != .loose_mod and ⟪floorDiv(x[0], d) == floorDiv(x[1], d)|||???⟫;
    if (same_quotient) return hullOf(&.{ floorMod(x[0], d), floorMod(x[1], d) });
    // Otherwise, every remainder there is: they take the sign of d.
    return if (d > 0) .{ 0, d - 1 } else ⟪.{ d + 1, 0 }|||???⟫;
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
            if (⟪x[0] == 1|||???⟫) break :w a; //  always true
            if (⟪x[1] == 0|||???⟫) break :w b; //  always false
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
                if (⟪i.bounds[0] < 0 or i.bounds[1] > last|||???⟫) return g.reject("an index can fall outside its axis");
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
        if (⟪u.op == .call and i == 0 and !enter_calls|||???⟫) continue; // a body is a scope of its own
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
        if (⟪a.bounds[0] < p.bounds[0] or a.bounds[1] > p.bounds[1]|||???⟫) return g.reject("an argument's bounds must fit its PARAM's limits");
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
        .call => ⟪1 +| try scopeCost(g, u.src[0], memo)|||???⟫,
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
//@end

/// ./compile [<file> ...]
pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = init.arena.allocator();
    const args = try init.minimal.args.toSlice(alloc);
    var buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &buf);
    for (args[1..]) |path| {
        const outcome: Outcome = if (std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(max_bytes + 1))) |text|
            try compile(init.gpa, text, .none, null)
        else |err| switch (err) {
            error.StreamTooLong => .OVERBUDGET,
            else => .REJECTED,
        };
        try out.interface.print("{s} {s}\n", .{ @tagName(outcome), path });
    }
    try out.interface.flush();
}

const t = std.testing;

fn expectOutcome(want: Outcome, text: []const u8) !void {
    var why: [128]u8 = undefined;
    const got = try compile(t.allocator, text, .none, &why);
    if (got == want) return;
    std.debug.print("\nexpected {s}, got {s}", .{ @tagName(want), @tagName(got) });
    if (got == .REJECTED) std.debug.print(" ({s})", .{std.mem.sliceTo(&why, 0)});
    std.debug.print(":\n{s}\n", .{text});
    return error.WrongOutcome;
}

test "the spec's first example: a program is a graph" {
    const program =
        \\%x = param [] slot=0 dtype=i32 addrspace=ALU
        \\%s = add %x %x
        \\%v = call %s 3
        \\%t = assert %v 6
    ;
    try expectOutcome(.MATCH, program);
    try expectOutcome(.MISMATCH, "%x = param [] slot=0 dtype=i32 addrspace=ALU\n%s = add %x %x\n%v = call %s 3\n%t = assert %v 7");
    // %y names the same node as %s, so it's reachable too
    try expectOutcome(.MATCH,
        \\%x = param [] slot=0 dtype=i32 addrspace=ALU
        \\%s = add %x %x
        \\%y = add %x %x
        \\%v = call %y 3
        \\%t = assert %v 6
    );
}

test "the outcomes in the spec's table" {
    try expectOutcome(.MATCH, "%t = assert 3 3");
    try expectOutcome(.MISMATCH, "%t = assert 3 4");
    try expectOutcome(.REJECTED, "%t = assert 3 true");
    try expectOutcome(.MATCH, "%sum = add 2 3\n%test = assert %sum 5");
}

test "tokens" {
    try expectOutcome(.MATCH, "%a= add 2 3\n%t =assert %a 5"); // %x= and %x = are one token
    try expectOutcome(.MATCH, "%a   =   add 0xff 1 # a comment\n%t = assert %a 256");
    try expectOutcome(.MATCH, "%a = add 007 -0\n%t = assert %a 7");
    try expectOutcome(.REJECTED, "%a = add 1 -0x1\n%t = assert %a 0"); // no negative hex
    try expectOutcome(.MATCH, "%a = add -2147483648 2147483647\n%t = assert %a -1");
    try expectOutcome(.REJECTED, "%a = add 2147483648 0\n%t = assert %a 0"); // too big for an i32
    try expectOutcome(.REJECTED, "%a = add 1 2.5\n%t = assert %a 3"); // no floats
    try expectOutcome(.REJECTED, "%a = ADD 1 2\n%t = assert %a 3"); // case-sensitive
    try expectOutcome(.REJECTED, "%a = const 7\n%t = assert %a 7");
    try expectOutcome(.REJECTED, "%a = add 1 2\n%t = assert %a 3 %"); // a % needs a name
    try expectOutcome(.REJECTED, "%a = add 1 2\n%t = assert %a% 3");
}

test "the grammar" {
    try expectOutcome(.MATCH, "%a = 5\n%b = %a\n%t = assert %b 5"); // rhs can be one atom
    try expectOutcome(.MATCH, "%v = index [10 20 30] 1\n%t = assert %v 20");
    try expectOutcome(.MATCH, "%s = stack 10 20 30\n%v = index %s 2\n%t = assert %v 30"); // [10 20 30] is stack 10 20 30
    try expectOutcome(.REJECTED, "%v = add (add 1 2) 3\n%t = assert %v 6"); // no nested ops
    try expectOutcome(.REJECTED, "%t = assert 1 1\n%t = assert 2 2"); // defined twice
    try expectOutcome(.REJECTED, "%a = add %b 1\n%b = 2\n%t = assert %a 3"); // used before it's defined
    try expectOutcome(.REJECTED, "%c = cast dtype=bool 1\n%t = assert %c true"); // attributes last
    try expectOutcome(.MATCH, "%c = cast 1 dtype=bool\n%t = assert %c true");
    try expectOutcome(.REJECTED, "%c = cast 1 dtype=bool dtype=bool\n%t = assert %c true");
    try expectOutcome(.REJECTED, "%c = add 1 2 dtype=i32\n%t = assert %c 3");
    try expectOutcome(.REJECTED, "");
    try expectOutcome(.REJECTED, "%v = [1 2\n%t = assert 1 1");
    try expectOutcome(.REJECTED, "add 1 2");
}

test "the file ends in its only assert, and reaches everything" {
    try expectOutcome(.REJECTED, "%t = assert 1 1\n%u = add 1 1");
    try expectOutcome(.REJECTED, "%t = assert 1 1\n%u = assert 2 2");
    try expectOutcome(.REJECTED, "%u = assert 1 1\n%t = assert %u 1");
    try expectOutcome(.REJECTED, "%unused = add 1 2\n%t = assert 3 3");
    // an unused argument is reachable, through its CALL
    try expectOutcome(.MATCH, "%x = param [] slot=0 dtype=i32 addrspace=ALU\n%v = call %x 4 99\n%t = assert %v 4");
}

test "dtypes and shapes" {
    try expectOutcome(.REJECTED, "%a = add 1 true\n%t = assert %a 2");
    try expectOutcome(.MATCH, "%a = add true true\n%t = assert %a true"); // a bool add is an OR
    try expectOutcome(.MATCH, "%a = mul true false\n%t = assert %a false"); // a bool mul is an AND
    try expectOutcome(.REJECTED, "%a = div true true\n%t = assert %a true"); // i32 only
    try expectOutcome(.REJECTED, "%a = shl 1 true\n%t = assert %a 2");
    try expectOutcome(.MATCH, "%a = cmplt false true\n%t = assert %a true");
    try expectOutcome(.REJECTED, "%a = cmplt 1 true\n%t = assert %a true");
    try expectOutcome(.REJECTED, "%a = where 1 2 3\n%t = assert %a 2"); // the condition is a bool
    try expectOutcome(.REJECTED, "%a = where true 2 false\n%t = assert %a 2");
    try expectOutcome(.REJECTED, "%a = add [1 2] [3 4]\n%t = assert 1 1"); // ALU ops take scalars
    try expectOutcome(.REJECTED, "%a = [[1 2] [3 4]]\n%v = index %a 0\n%t = assert 1 1"); // rank 2
    try expectOutcome(.REJECTED, "%a = [1 true]\n%v = index %a 0\n%t = assert %v 1");
    try expectOutcome(.REJECTED, "%a = add [] 1\n%t = assert %a 1"); // VOID isn't a value
    try expectOutcome(.REJECTED, "%t = assert [1 2] [1 2]"); // the return value is a scalar
    try expectOutcome(.REJECTED, "%a = add 1 2\n%t = assert 3 %a"); // the expected side is a literal
    try expectOutcome(.REJECTED, "%v = index [1 2] 0 0\n%t = assert %v 1"); // more indices than axes
    try expectOutcome(.REJECTED, "%v = index [1 2] true\n%t = assert %v 2");
}

test "what the ALU ops compute" {
    try expectOutcome(.MATCH, "%a = div -7 2\n%t = assert %a -4"); // floor, not C's -3
    try expectOutcome(.MATCH, "%a = mod -7 2\n%t = assert %a 1");
    try expectOutcome(.MATCH, "%a = mod 7 -2\n%t = assert %a -1");
    try expectOutcome(.MATCH, "%a = div 7 0\n%t = assert %a -1");
    try expectOutcome(.MATCH, "%a = mod 7 0\n%t = assert %a 7");
    try expectOutcome(.MATCH, "%a = div -2147483648 -1\n%t = assert %a -2147483648"); // wraps
    try expectOutcome(.MATCH, "%a = add 2147483647 1\n%t = assert %a -2147483648");
    try expectOutcome(.MATCH, "%a = mul 65536 65536\n%t = assert %a 0");
    try expectOutcome(.MATCH, "%a = shl 1 33\n%t = assert %a 2"); // shifts by 33 MOD 32
    try expectOutcome(.MATCH, "%a = shl 1 -1\n%t = assert %a -2147483648"); // -1 MOD 32 is 31
    try expectOutcome(.MATCH, "%a = shl 3 31\n%t = assert %a -2147483648");
    try expectOutcome(.MATCH, "%a = xor 6 3\n%t = assert %a 5");
    try expectOutcome(.MATCH, "%a = xor true true\n%t = assert %a false");
    try expectOutcome(.MATCH, "%a = max -1 -5\n%t = assert %a -1");
    try expectOutcome(.MATCH, "%a = cmplt -1 0\n%t = assert %a true");
    try expectOutcome(.MATCH, "%a = cast -5 dtype=bool\n%t = assert %a true");
    try expectOutcome(.MATCH, "%a = cast true dtype=i32\n%t = assert %a 1");
    try expectOutcome(.MATCH, "%p = cmplt 2 1\n%a = where %p 10 20\n%t = assert %a 20");
}

/// A file that indexes [7] at cast(cast(x, bool), i32) - 1, with x in [lo hi]:
/// it's safe only if the bool is surely true.
/// x in [lo hi], cast to bool and back, minus 1, indexes 1 element: the
/// file is rejected unless the bool is surely true. It's called with `arg`;
/// pick one that is nonzero, so the run itself would be fine and only the
/// bounds can reject it.
fn surelyTrue(comptime lo: []const u8, comptime hi: []const u8, comptime arg: []const u8) []const u8 {
    return "%x = param [] [" ++ lo ++ " " ++ hi ++ "] slot=0 dtype=i32 addrspace=ALU\n" ++
        \\%b = cast %x dtype=bool
        \\%i = cast %b dtype=i32
        \\%j = add %i -1
        \\%v = index [7] %j
        \\
    ++ "%c = call %v " ++ arg ++ "\n%t = assert %c 7";
}

test "bounds of a bool: [0, 0], [1, 1] or [0, 1]" {
    try expectOutcome(.MATCH, surelyTrue("1", "5", "5"));
    try expectOutcome(.MATCH, surelyTrue("-3", "-1", "-1"));
    // -3..0 and 0..4 can be zero, so they're rejected even when the call
    // passes a value that isn't
    try expectOutcome(.REJECTED, surelyTrue("-3", "0", "-3"));
    try expectOutcome(.REJECTED, surelyTrue("-1", "0", "-1"));
    try expectOutcome(.REJECTED, surelyTrue("0", "4", "4"));
    try expectOutcome(.REJECTED, surelyTrue("0", "0", "0")); // surely false, and 0 - 1 is out
}

test "is this index safe? (the spec's example)" {
    const safe =
        \\%i = param [] [0 2] slot=0 dtype=i32 addrspace=ALU
        \\%v = index [10 20 30] %i
        \\%c = call %v 1
        \\%t = assert %c 20
    ;
    try expectOutcome(.MATCH, safe);
    try expectOutcome(.REJECTED,
        \\%i = param [] [0 3] slot=0 dtype=i32 addrspace=ALU
        \\%v = index [10 20 30] %i
        \\%c = call %v 1
        \\%t = assert %c 20
    );
    try expectOutcome(.REJECTED,
        \\%i = param [] [-1 2] slot=0 dtype=i32 addrspace=ALU
        \\%v = index [10 20 30] %i
        \\%c = call %v 1
        \\%t = assert %c 20
    );
    try expectOutcome(.REJECTED, "%i = param [] slot=0 dtype=i32 addrspace=ALU\n%v = index [10 20 30] %i\n%c = call %v 1\n%t = assert %c 20");
    try expectOutcome(.MATCH, "%v = index [10 20 30] 2\n%t = assert %v 30");
    try expectOutcome(.REJECTED, "%v = index [10 20 30] 3\n%t = assert %v 30");
    try expectOutcome(.REJECTED, "%v = index [10 20 30] -1\n%t = assert %v 30");
}

/// x in [lo hi], `lines` define %e from it, and %e indexes 4 elements:
/// the file is rejected exactly when %e's bounds leave [0, 3]. If not,
/// it's a MISMATCH, since every element is more than 0.
fn indexWith(comptime lo: []const u8, comptime hi: []const u8, comptime lines: []const u8, comptime arg: []const u8) []const u8 {
    return "%x = param [] [" ++ lo ++ " " ++ hi ++ "] slot=0 dtype=i32 addrspace=ALU\n" ++
        lines ++ "\n" ++
        "%v = index [10 20 30 40] %e\n" ++
        "%c = call %v " ++ arg ++ "\n" ++
        "%t = assert %c 0";
}

test "MOD bounds" {
    // 5..6 MOD 4: one quotient, so 1..2; 5..7 gives 1..3
    try expectOutcome(.MISMATCH, indexWith("5", "6", "%e = mod %x 4", "5"));
    try expectOutcome(.MISMATCH, indexWith("5", "7", "%e = mod %x 4", "5"));
    // 5..8 MOD 5 is 0..3, but 5..10 MOD 5 has two quotients: 0..4
    try expectOutcome(.MISMATCH, indexWith("5", "8", "%e = mod %x 5", "5"));
    try expectOutcome(.REJECTED, indexWith("5", "10", "%e = mod %x 5", "5"));
    try expectOutcome(.MISMATCH, indexWith("4", "4", "%e = mod %x 4", "4")); // exactly 0
    // a negative divisor: 5..6 MOD -4 is -3..-2, and + 5 is 2..3
    try expectOutcome(.REJECTED, indexWith("5", "6", "%e = mod %x -4", "5"));
    try expectOutcome(.MISMATCH, indexWith("5", "6", "%m = mod %x -4\n%e = add %m 5", "5"));
    // 0..6 MOD -4 has two quotients: -3..0. So + 3 fits, + 2 and + 4 don't
    try expectOutcome(.MISMATCH, indexWith("0", "6", "%m = mod %x -4\n%e = add %m 3", "5"));
    // (called with 4: 4 MOD -4 + 2 is 2, in range, so only the bounds reject it)
    try expectOutcome(.REJECTED, indexWith("0", "6", "%m = mod %x -4\n%e = add %m 2", "4"));
    try expectOutcome(.REJECTED, indexWith("0", "6", "%m = mod %x -4\n%e = add %m 4", "5"));
    // MOD 0 is x; a divisor that varies gives anything
    try expectOutcome(.MISMATCH, indexWith("1", "3", "%e = mod %x 0", "2"));
    try expectOutcome(.REJECTED, indexWith("1", "3", "%e = mod 2 %x", "2"));
}

test "SHL bounds" {
    // 1 << (0..1) is 1..2, 1 << (0..2) is 1..4
    try expectOutcome(.MISMATCH, indexWith("0", "1", "%e = shl 1 %x", "1"));
    try expectOutcome(.REJECTED, indexWith("0", "2", "%e = shl 1 %x", "1"));
    // 32..33 and -32..-31 shift by 0..1
    try expectOutcome(.MISMATCH, indexWith("32", "33", "%e = shl 1 %x", "33"));
    try expectOutcome(.MISMATCH, indexWith("-32", "-31", "%e = shl 1 %x", "-32"));
    try expectOutcome(.REJECTED, indexWith("31", "32", "%e = shl 1 %x", "32")); // 1 << 31 wraps
    try expectOutcome(.MISMATCH, indexWith("0", "1", "%e = shl %x 1", "1")); // 0..2
    try expectOutcome(.REJECTED, indexWith("0", "2", "%e = shl %x 1", "1")); // 0..4
}

test "WHERE bounds: a condition known for sure picks its side" {
    // x < 10 is surely true for x in 0..3, so this is x: 0..3
    try expectOutcome(.MISMATCH,
        \\%x = param [] [0 3] slot=0 dtype=i32 addrspace=ALU
        \\%p = cmplt %x 10
        \\%w = where %p %x 100
        \\%v = index [10 20 30 40] %w
        \\%c = call %v 2
        \\%t = assert %c 0
    );
    // and x < 0 is surely false: 100 - 100
    try expectOutcome(.MISMATCH,
        \\%x = param [] [0 3] slot=0 dtype=i32 addrspace=ALU
        \\%p = cmplt %x 0
        \\%w = where %p 100 %x
        \\%v = index [10 20 30 40] %w
        \\%c = call %v 2
        \\%t = assert %c 0
    );
    // x < 2 could go either way: 0..100. (Called with 1, which takes the
    // safe side: only the bounds reject it.)
    try expectOutcome(.REJECTED,
        \\%x = param [] [0 3] slot=0 dtype=i32 addrspace=ALU
        \\%p = cmplt %x 2
        \\%w = where %p %x 100
        \\%v = index [10 20 30 40] %w
        \\%c = call %v 1
        \\%t = assert %c 0
    );
    try expectOutcome(.REJECTED,
        \\%x = param [] [0 3] slot=0 dtype=i32 addrspace=ALU
        \\%p = cmplt %x 2
        \\%w = where %p 100 %x
        \\%v = index [10 20 30 40] %w
        \\%c = call %v 2
        \\%t = assert %c 0
    );
}

test "bounds that wrap become I" {
    // 0..46340 squared fits in an i32, so it's never negative
    const square = "%x = param [] [0 46340] slot=0 dtype=i32 addrspace=ALU\n" ++
        \\%s = mul %x %x
        \\%p = cmplt %s 0
        \\%i = cast %p dtype=i32
        \\%v = index [7] %i
        \\%c = call %v 46340
        \\%t = assert %c 7
    ;
    try expectOutcome(.MATCH, square);
    // 0..65536 squared can wrap (46341 * 46341 does), so it could be negative
    try expectOutcome(.REJECTED, "%x = param [] [0 65536] slot=0 dtype=i32 addrspace=ALU\n" ++
        \\%s = mul %x %x
        \\%p = cmplt %s 0
        \\%i = cast %p dtype=i32
        \\%v = index [7] %i
        \\%c = call %v 2
        \\%t = assert %c 7
    );
    try expectOutcome(.REJECTED, "%x = param [] [0 65536] slot=0 dtype=i32 addrspace=ALU\n" ++
        \\%s = mul %x %x
        \\%v = index [7] %s
        \\%c = call %v 0
        \\%t = assert %c 7
    );
    try expectOutcome(.REJECTED, "%x = param [] [2147483647 2147483647] slot=0 dtype=i32 addrspace=ALU\n" ++
        \\%s = add %x 1
        \\%v = index [7] %s
        \\%c = call %v 2147483647
        \\%t = assert %c 7
    );
}

test "scopes: who gives a PARAM its value" {
    try expectOutcome(.REJECTED, "%x = param [] slot=0 dtype=i32 addrspace=ALU\n%t = assert %x 3");
    try expectOutcome(.REJECTED, "%x = param [] slot=1 dtype=i32 addrspace=ALU\n%v = call %x 3\n%t = assert %v 3"); // no slot 1
    try expectOutcome(.MATCH, "%x = param [] slot=1 dtype=i32 addrspace=ALU\n%v = call %x 3 4\n%t = assert %v 4");
    try expectOutcome(.REJECTED, "%x = param [] slot=0 dtype=bool addrspace=ALU\n%v = call %x 3\n%t = assert %v 3");
    try expectOutcome(.REJECTED, "%x = param [] slot=0 dtype=i32 addrspace=GLOBAL\n%v = call %x 3\n%t = assert %v 3");
    try expectOutcome(.REJECTED, "%x = param [3] slot=0 dtype=i32 addrspace=ALU\n%v = call %x 3\n%t = assert %v 3");
    try expectOutcome(.REJECTED, "%x = param [] [3 1] slot=0 dtype=i32 addrspace=ALU\n%v = call %x 2\n%t = assert %v 2");
    try expectOutcome(.REJECTED, "%x = param [] [true 1] slot=0 dtype=i32 addrspace=ALU\n%v = call %x 1\n%t = assert %v 1");
    try expectOutcome(.REJECTED, "%x = param [] slot=0 dtype=i32\n%v = call %x 3\n%t = assert %v 3");
    // one PARAM per slot
    try expectOutcome(.REJECTED,
        \\%x = param [] slot=0 dtype=i32 addrspace=ALU
        \\%y = param [] [0 9] slot=0 dtype=i32 addrspace=ALU
        \\%s = add %x %y
        \\%v = call %s 3
        \\%t = assert %v 6
    );
    // an inner CALL binds its own body's PARAMs; its arguments are ours
    const nested =
        \\%x = param [] slot=0 dtype=i32 addrspace=ALU
        \\%double = add %x %x
        \\%y = add %x 1
        \\%inner = call %double %y
        \\%v = call %inner 4
        \\%t = assert %v 10
    ;
    try expectOutcome(.MATCH, nested);
    // the body of a CALL is entered for reachability, but not for scope
    try expectOutcome(.REJECTED, "%x = param [] slot=0 dtype=i32 addrspace=ALU\n%v = call 5\n%s = add %v %x\n%t = assert %s 5");
}

test "a CALL's arguments must fit the PARAM's limits" {
    const call_with = struct {
        fn f(comptime arg: []const u8) []const u8 {
            return "%x = param [] [0 2] slot=0 dtype=i32 addrspace=ALU\n%v = index [10 20 30] %x\n%c = call %v " ++ arg ++ "\n%t = assert %c 30";
        }
    }.f;
    try expectOutcome(.MATCH, call_with("2"));
    try expectOutcome(.REJECTED, call_with("3"));
    try expectOutcome(.REJECTED, call_with("-1"));
    // the argument's bounds, not its value: y in 0..3 could be 3
    try expectOutcome(.REJECTED,
        \\%x = param [] [0 2] slot=0 dtype=i32 addrspace=ALU
        \\%v = index [10 20 30] %x
        \\%y = param [] [0 3] slot=0 dtype=i32 addrspace=ALU
        \\%y1 = add %y 0
        \\%inner = call %v %y1
        \\%c = call %inner 1
        \\%t = assert %c 20
    );
    // and y in -1..1 could be -1
    try expectOutcome(.REJECTED,
        \\%x = param [] [0 2] slot=0 dtype=i32 addrspace=ALU
        \\%v = index [10 20 30] %x
        \\%y = param [] [-1 1] slot=0 dtype=i32 addrspace=ALU
        \\%y1 = add %y 0
        \\%inner = call %v %y1
        \\%c = call %inner 1
        \\%t = assert %c 20
    );
}

fn costOf(text: []const u8) !u64 {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var g = Graph{ .alloc = arena.allocator() };
    const root = try parse(&g, text);
    validate(&g, root) catch |err| {
        std.debug.print("rejected: {s}\n", .{g.why});
        return err;
    };
    return programCost(&g, root);
}

test "cost: each node pays once (the spec's example)" {
    try t.expectEqual(2, try costOf("%a = add 2 4\n%p = mul %a %a\n%t = assert %p 36"));
    try t.expectEqual(3, try costOf("%a = add 2 4\n%b = add 3 3\n%p = mul %a %b\n%t = assert %p 36"));
    try t.expectEqual(0, try costOf("%t = assert 3 3"));
    try t.expectEqual(4, try costOf("%v = index [10 20 30] 1\n%t = assert %v 20")); // 3 + 1
    try t.expectEqual(6, try costOf("%v = index [10 20 30] 1\n%w = index [10 20 30] 2\n%a = add %v %w\n%t = assert %a 50")); // 3 + 1 + 1 + 1
}

test "cost: a CALL pays 1 plus its body, once per distinct CALL" {
    const body = "%x = param [] slot=0 dtype=i32 addrspace=ALU\n%s = add %x %x\n%m = mul %s %s\n";
    // the body: the mul, the add, and the [] in the PARAM (which itself is free)
    try t.expectEqual(1 + 3, try costOf(body ++ "%v = call %m 3\n%t = assert %v 36"));
    // the same CALL used twice is one node
    try t.expectEqual(4 + 1, try costOf(body ++ "%v = call %m 3\n%a = add %v %v\n%t = assert %a 72"));
    // a different argument is a different CALL, and pays again
    try t.expectEqual(4 + 4 + 1, try costOf(body ++ "%v = call %m 3\n%w = call %m 4\n%a = add %v %w\n%t = assert %a 100"));
    try t.expectEqual(1 + 1, try costOf("%x = param [] slot=0 dtype=i32 addrspace=ALU\n%v = call %x 3\n%t = assert %v 3"));
}

/// Each level calls the one before twice (the second time with an unused
/// extra argument, so the two CALLs are different nodes). So f_k(x) is
/// 2^(k+1) x, and the cost doubles at every level, in 3 more nodes.
fn doubling(comptime levels: usize, comptime expected: []const u8) []const u8 {
    return comptime text: {
        @setEvalBranchQuota(100_000);
        var text: []const u8 = "%x = param [] slot=0 dtype=i32 addrspace=ALU\n%f0 = add %x %x\n";
        for (1..levels + 1) |k| {
            text = text ++ std.fmt.comptimePrint("%a{d} = call %f{d} %x\n%b{d} = call %f{d} %x 0\n%f{d} = add %a{d} %b{d}\n", .{ k, k - 1, k, k - 1, k, k, k });
        }
        break :text text ++ std.fmt.comptimePrint("%v = call %f{d} 3\n%t = assert %v {s}", .{ levels, expected });
    };
}

test "cost: 99 nodes can hide a billion steps" {
    try expectOutcome(.MATCH, doubling(10, "6144")); // 3 * 2^11
    try expectOutcome(.MISMATCH, doubling(10, "6143"));
    // a body costs C(f0) = 2 (an add and the []), and then
    // C(f_k) = 4 + 2 C(f_k-1), so C(f_k) = 6 * 2^k - 4. Plus 1 for the CALL.
    try t.expectEqual(6 * 1024 - 4 + 1, try costOf(doubling(10, "6144")));
    try expectOutcome(.OVERBUDGET, doubling(20, "0"));
}

/// k chained adds: 2 + 1 + 1 ... = k + 1, in k + 3 nodes.
fn chain(comptime k: usize) []const u8 {
    return comptime text: {
        @setEvalBranchQuota(100_000);
        var text: []const u8 = "%v0 = add 1 1\n";
        for (1..k) |i| text = text ++ std.fmt.comptimePrint("%v{d} = add %v{d} 1\n", .{ i, i - 1 });
        break :text text ++ std.fmt.comptimePrint("%t = assert %v{d} {d}", .{ k - 1, k + 1 });
    };
}

test "the limits" {
    try expectOutcome(.MATCH, chain(96)); //      99 nodes
    try expectOutcome(.OVERBUDGET, chain(97)); // 100 nodes
    // The node limit comes before validation. Each of these has an
    // unreachable add (and a new 5): 100 nodes are too many, 99 are invalid.
    try expectOutcome(.OVERBUDGET, "%u = add 1 5\n" ++ comptime chain(95));
    try expectOutcome(.REJECTED, "%u = add 1 5\n" ++ comptime chain(94));
    // 300 src edges: a stack of 296 is 296, then 2 for the INDEX, 2 for the ASSERT
    const ones = "1 " ** 295;
    try expectOutcome(.MATCH, "%s = [" ++ ones ++ "]\n%v = index %s 0\n%t = assert %v 1");
    try expectOutcome(.OVERBUDGET, "%s = [" ++ ones ++ "1]\n%v = index %s 0\n%t = assert %v 1");
    // bytes: 4096 is fine, 4097 isn't even parsed
    const assert_line = "%t = assert 1 1\n#";
    try expectOutcome(.MATCH, assert_line ++ "x" ** (4096 - assert_line.len));
    try expectOutcome(.OVERBUDGET, assert_line ++ "x" ** (4097 - assert_line.len));
    try expectOutcome(.OVERBUDGET, "%t = assert 1 2 2\n#" ++ "x" ** 4096); // not even parsed
}

test "the expected outcome is in the file's name" {
    try t.expectEqual(.MATCH, expectedOutcome("tests/week1/add_fold.uir"));
    try t.expectEqual(.REJECTED, expectedOutcome("tests/week1/rejected_assert_dtype_mismatch.uir"));
    try t.expectEqual(.MISMATCH, expectedOutcome("mismatch_x.uir"));
    try t.expectEqual(.OVERBUDGET, expectedOutcome("a/overbudget_x.uir"));
    try t.expectEqual(.MATCH, expectedOutcome("rejected/x.uir")); // the file's name, not the folder's
}

test "project/week1's test suite: each file gets the outcome its name says" {
    const io = t.io;
    // (run from the repository's root, as zig build and tools/verify.sh do)
    var dir = std.Io.Dir.cwd().openDir(io, "project/week1/tests", .{ .iterate = true }) catch return error.SkipZigTest;
    defer dir.close(io);
    var files = dir.iterate();
    var count: usize = 0;
    while (try files.next(io)) |entry| {
        if (!std.mem.endsWith(u8, entry.name, ".uir")) continue;
        const text = try dir.readFileAlloc(io, entry.name, t.allocator, .limited(1 << 20));
        defer t.allocator.free(text);
        const want = expectedOutcome(entry.name);
        var why: [128]u8 = undefined;
        const got = try compile(t.allocator, text, .none, &why);
        if (got != want) {
            std.debug.print("\n{s}: expected {s}, got {s}", .{ entry.name, @tagName(want), @tagName(got) });
            if (got == .REJECTED) std.debug.print(" ({s})", .{std.mem.sliceTo(&why, 0)});
            std.debug.print("\n", .{});
            return error.WrongOutcome;
        }
        count += 1;
    }
    try t.expect(count >= 40);
}

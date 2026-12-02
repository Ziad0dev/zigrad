// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
//
// ─── Exercise 268: proving rewrite rules ──────────────────────────────
//
// Every rewrite rule in a compiler is a claim: "the left side always
// equals the right side". 025 and 156 wrote rules, 191's symbolic()
// leans on a dozen of them, and tinygrad has hundreds
// (tinygrad/uop/symbolic.py). A wrong one doesn't crash. It silently
// computes something else, on some inputs.
//
// To prove lhs == rhs for EVERY input, ask the opposite question: is
// there an input where they DIFFER? Bit-blast both sides over the same
// input variables (267), join them with "not equal", and solve:
//
//     UNSAT     no input makes them differ: proven, for all 2^32 values
//               of every input at once
//     SAT       the model IS an input where the rule is wrong: a
//               counterexample, for free
//
// That joined circuit is called a MITER (hardware people check two
// circuits for equivalence the same way). tinygrad's tests do exactly
// this with z3: check_equal_z3 in test/null/test_uop_symbolic.py asserts
// `solver.check(expr1 != expr2) == z3.unsat` for each simplification.
//
// The variables: a PARAM is any value of its dtype; a RANGE r with end n
// is a variable with 0 <= r < n, as tinygrad's create_bounded does for
// z3. A rule can also have side conditions ("c > 0"): assume them, by
// adding each as a clause, before asking.
//
// One thing tinygrad's z3 does differently, and it matters here. z3's
// integers are unbounded ("z3 does not model widths", says validate.py),
// so z3 proves rules about mathematical integers. Your circuits wrap at
// 32 bits, as an i32 really does (183). The rule
//
//     (a*c + y) DIV c  ->  a + y DIV c          (191's symbolic())
//
// is true of integers, and false of i32s: when a*c overflows, the left
// side wraps and the right side doesn't. On index maths, where values
// are small (bounded by RANGEs or side-condition assumptions), it holds:
// the solver proves it once we tell it the bounds. (The same miter
// machinery proves out-of-bounds safety too: negate `0 <= idx < len`
// and check for UNSAT, as tinygrad's validate_index_with_z3 does under
// CHECK_OOB=1.)
//
// YOUR TASK: the miter, the verdict, and reading the counterexample.
//
const std = @import("std");

/// Turns int and bool UOps into circuits, over a shared set of variables.
const Blaster = struct {
    c: Circuit,
    s: *Solver,
    done: std.AutoHashMap(*const UOp, Bits),
    leaves: std.ArrayList(*const UOp) = .empty, // every PARAM and RANGE, in the order met

    fn init(a: std.mem.Allocator, w: u16) *Blaster {
        const s = a.create(Solver) catch @panic("out of memory");
        s.* = Solver.init(a);
        const b = a.create(Blaster) catch @panic("out of memory");
        b.* = .{ .c = Circuit.init(s, a, w), .s = s, .done = .init(a) };
        return b;
    }

    fn blast(b: *Blaster, u: *const UOp) error{Unsupported}!Bits {
        if (b.done.get(u)) |bits| return bits;
        const c = &b.c;
        const out: Bits = switch (u.op) {
            .constant => switch (u.arg) {
                .int => |v| c.constant(v),
                .boolean => |v| c.a.dupe(Lit, &.{c.lit(v)}) catch @panic("out of memory"),
                else => return error.Unsupported, // floats aren't bit-blasted
            },
            .param, .range => blk: {
                if (u.shape.len != 0) return error.Unsupported;
                const v = if (u.dtype == .bool)
                    c.a.dupe(Lit, &.{c.s.newVar()}) catch @panic("out of memory")
                else if (u.dtype.isInt()) int: {
                    const bits = c.variable();
                    if (u.op == .range) { // 0 <= r < n
                        const n = u.src[0].intValue().?;
                        c.s.addClause(&.{-c.slt(bits, c.constant(0))});
                        c.s.addClause(&.{c.slt(bits, c.constant(n))});
                    }
                    break :int bits;
                } else return error.Unsupported;
                b.leaves.append(c.a, u) catch @panic("out of memory");
                break :blk v;
            },
            .cast => blk: {
                const x = try b.blast(u.src[0]);
                if (u.dtype == .bool) break :blk c.a.dupe(Lit, &.{-c.isZero(x)}) catch @panic("out of memory");
                if (!u.dtype.isInt()) return error.Unsupported;
                if (x.len == c.w) break :blk x; // int to int: the same bits
                const wide = c.constant(0); // bool to int: 0 or 1
                @constCast(wide)[0] = x[0];
                break :blk wide;
            },
            else => blk: {
                if (!u.op.isAlu() or u.op == .recip) return error.Unsupported;
                var src: [3]Bits = undefined;
                for (u.src, 0..) |s, i| src[i] = try b.blast(s);
                if (u.dtype == .bool and (u.op == .add or u.op == .mul or u.op == .max)) {
                    // bools: + is OR, * is AND (183), MAX is OR
                    const x = src[0][0];
                    const y = src[1][0];
                    const r = if (u.op == .mul) c.and_(x, y) else c.or_(x, y);
                    break :blk c.a.dupe(Lit, &.{r}) catch @panic("out of memory");
                }
                break :blk c.blastAlu(u.op, src[0..u.src.len]);
            },
        };
        b.done.put(u, out) catch @panic("out of memory");
        return out;
    }

    /// Require a bool UOp to be true.
    fn assume(b: *Blaster, cond: *const UOp) error{Unsupported}!void {
        b.s.addClause(&.{(try b.blast(cond))[0]});
    }

    /// The values of b.leaves in the solver's model: 0/1 for 1-bit bools,
    /// sign-extended i64 via b.c.valueOf for ints.
    fn bindings(b: *Blaster) []Binding {
        const out = b.c.a.alloc(Binding, b.leaves.items.len) catch @panic("out of memory");
        for (b.leaves.items, out) |leaf, *o| {
            const bits = b.done.get(leaf).?;
            o.* = .{ .leaf = leaf, .value = if (bits.len == 1) @intFromBool(b.s.modelValue(bits[0])) else b.c.valueOf(bits) };
        }
        return out;
    }
};

const Binding = struct { leaf: *const UOp, value: i64 };

const Proof = union(enum) {
    proven,
    counterexample: []const Binding,
};

/// Is lhs == rhs for every value of its PARAMs and RANGEs, at width w,
/// whenever every assumption holds?
fn prove(a: std.mem.Allocator, w: u16, lhs: *const UOp, rhs: *const UOp, assumptions: []const *const UOp) error{Unsupported}!Proof {
    const b = Blaster.init(a, w);
    const l = try b.blast(lhs);
    const r = try b.blast(rhs);
    for (assumptions) |cond| try b.assume(cond);
    b.s.addClause(&.{-b.c.eq(l, r)});
    if (!b.s.solve()) return .proven;
    return .{ .counterexample = b.bindings() };
}

const t = std.testing;

/// Evaluate an int or bool UOp the way 183 defines it, at width w,
/// given values for its leaves. (At w = 32 this is 183's execAlu on i32.)
fn evalAt(u: *const UOp, env: []const Binding, w: u16) i64 {
    const shift: u6 = @intCast(64 - w);
    const wrap = struct {
        fn f(v: i64, sh: u6) i64 {
            return (v << sh) >> sh;
        }
    }.f;
    var x: [3]i64 = undefined;
    for (u.src, 0..) |s, i| {
        if (u.op != .range and u.op != .param) x[i] = evalAt(s, env, w);
    }
    const isBool = u.dtype == .bool;
    return switch (u.op) {
        .constant => switch (u.arg) {
            .int => |v| wrap(v, shift),
            .boolean => |v| @intFromBool(v),
            else => unreachable,
        },
        .param, .range => for (env) |e| {
            if (e.leaf == u) break e.value;
        } else unreachable,
        .cast => if (isBool) @intFromBool(x[0] != 0) else x[0],
        .add => if (isBool) x[0] | x[1] else wrap(x[0] +% x[1], shift),
        .mul => if (isBool) x[0] & x[1] else wrap(x[0] *% x[1], shift),
        .max => @max(x[0], x[1]),
        .xor => x[0] ^ x[1],
        .shl => wrap(std.math.shl(i64, x[0], floorMod(x[1], w)), shift),
        .div => wrap(floorDiv(x[0], x[1]), shift),
        .mod => wrap(floorMod(x[0], x[1]), shift),
        .cmplt => @intFromBool(x[0] < x[1]),
        .cmpne => @intFromBool(x[0] != x[1]),
        .where => if (x[0] != 0) x[1] else x[2],
        else => unreachable,
    };
}

/// A counterexample must really be one: run both sides on it.
fn expectRefuted(a: std.mem.Allocator, w: u16, lhs: *const UOp, rhs: *const UOp, assumptions: []const *const UOp) ![]const Binding {
    const p = try prove(a, w, lhs, rhs, assumptions);
    try t.expect(p == .counterexample);
    const env = p.counterexample;
    try t.expect(evalAt(lhs, env, w) != evalAt(rhs, env, w));
    for (assumptions) |cond| try t.expectEqual(1, evalAt(cond, env, w));
    return env;
}

fn expectProven(a: std.mem.Allocator, w: u16, lhs: *const UOp, rhs: *const UOp, assumptions: []const *const UOp) !void {
    try t.expectEqual(Proof.proven, try prove(a, w, lhs, rhs, assumptions));
}

fn valueOfLeaf(env: []const Binding, leaf: *const UOp) i64 {
    for (env) |e| if (e.leaf == leaf) return e.value;
    unreachable;
}

test "strength reduction, proven for every i32" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(a);
    const x = g.param(0, .i32, null);
    // 158's rule: x * 2^k -> x SHL k, for every k
    for (0..32) |k| {
        const pow = @as(i64, 1) << @intCast(k);
        try expectProven(a, 32, try g.mul(x, g.int(pow)), try g.alu(.shl, &.{ x, g.int(@intCast(k)) }), &.{});
    }
    // and its near miss: x * 6 is not x SHL 2 + x SHL 1... it is! but x * 7 isn't
    const six = try g.add(try g.alu(.shl, &.{ x, g.int(2) }), try g.alu(.shl, &.{ x, g.int(1) }));
    try expectProven(a, 32, try g.mul(x, g.int(6)), six, &.{});
    _ = try expectRefuted(a, 32, try g.mul(x, g.int(7)), six, &.{});
}

test "the definition of MOD, for every divisor, even 0" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(a);
    const x = g.param(0, .i32, null);
    // (x DIV c) * c + x MOD c -> x: at 32 bits for powers of two and 0,
    // 16 bits for small odd constants, and 8 bits for negative constants
    // (two's-complement -3 has w - 1 set bits in the multiplier)
    for ([_]struct { c: i64, w: u16 }{
        .{ .c = 1, .w = 32 }, .{ .c = 2, .w = 32 }, .{ .c = 16, .w = 32 }, .{ .c = 0, .w = 32 },
        .{ .c = 3, .w = 16 }, .{ .c = 7, .w = 16 }, .{ .c = -3, .w = 8 },  .{ .c = -16, .w = 8 },
    }) |tc| {
        const lhs = try g.add(try g.mul(try g.alu(.div, &.{ x, g.int(tc.c) }), g.int(tc.c)), try g.alu(.mod, &.{ x, g.int(tc.c) }));
        try expectProven(a, tc.w, lhs, x, &.{});
    }
    // and for a variable divisor too, at 6 bits (a multiplier of two
    // unknowns is the hardest thing a SAT solver meets)
    const y = g.param(1, .i32, null);
    const lhs = try g.add(try g.mul(try g.alu(.div, &.{ x, y }), y), try g.alu(.mod, &.{ x, y }));
    try expectProven(a, 6, lhs, x, &.{});
}

test "floor division: what holds and what doesn't" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(a);
    const x = g.param(0, .i32, null);
    const div = struct {
        fn f(gg: *Graph, l: *const UOp, c: i64) !*const UOp {
            return gg.alu(.div, &.{ l, gg.int(c) });
        }
    }.f;
    // x DIV 2 DIV 3 -> x DIV 6: floor division nests (at 16 bits, to keep it quick)
    try expectProven(a, 16, try div(&g, try div(&g, x, 2), 3), try div(&g, x, 6), &.{});
    // -(x DIV 2) -> (-x) DIV 2: true for C's truncating division, false
    // for floor: -7 DIV 2 is -4, but -(7 DIV 2) is -3
    const neg = struct {
        fn f(gg: *Graph, l: *const UOp) !*const UOp {
            return gg.mul(l, gg.int(-1));
        }
    }.f;
    const env = try expectRefuted(a, 32, try neg(&g, try div(&g, x, 2)), try div(&g, try neg(&g, x), 2), &.{});
    try t.expect(@mod(valueOfLeaf(env, x), 2) == 1); // only odd x break it
    // MAX(x, y) -> WHERE(x < y, y, x)
    const y = g.param(1, .i32, null);
    try expectProven(a, 32, try g.alu(.max, &.{ x, y }), try g.where(try g.cmplt(x, y), y, x), &.{});
    // x < x + 1: not for every i32, and the solver knows which one
    const env2 = try expectRefuted(a, 32, try g.cmplt(x, try g.add(x, g.int(1))), g.boolean(true), &.{});
    try t.expectEqual(2147483647, valueOfLeaf(env2, x));
}

test "191's rule wraps on i32, and holds for small indexes" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(a);
    const r = g.param(0, .i32, null);
    const y = g.param(1, .i32, null);
    for ([_]struct { c: i64, w: u16, bound: i64 }{
        .{ .c = 2, .w = 32, .bound = 4096 },
        .{ .c = 4, .w = 32, .bound = 4096 },
        .{ .c = 16, .w = 32, .bound = 4096 },
        .{ .c = 3, .w = 16, .bound = 1024 },
    }) |tc| {
        const lhs = try g.alu(.div, &.{ try g.add(try g.mul(r, g.int(tc.c)), y), g.int(tc.c) });
        const rhs = try g.add(r, try g.alu(.div, &.{ y, g.int(tc.c) }));
        // a counterexample exists, and in it r * c + y overflows w signed bits
        const env = try expectRefuted(a, tc.w, lhs, rhs, &.{});
        const big = valueOfLeaf(env, r) * tc.c + valueOfLeaf(env, y);
        const half = @as(i64, 1) << @intCast(tc.w - 1);
        try t.expect(big >= half or big < -half);
        // with small non-negative indexes, it holds
        const small = [_]*const UOp{
            try g.cmplt(g.int(-1), r), try g.cmplt(r, g.int(tc.bound)),
            try g.cmplt(g.int(-1), y), try g.cmplt(y, g.int(tc.bound)),
        };
        try expectProven(a, tc.w, lhs, rhs, &small);
    }
}

test "ranges are bounded, params aren't" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(a);
    // x MOD 8 -> x: only when x already fits (191's rule, which uses 185's bounds)
    const p = g.param(0, .i32, null);
    _ = try expectRefuted(a, 32, try g.alu(.mod, &.{ p, g.int(8) }), p, &.{});
    const r = g.range(8, 0);
    try expectProven(a, 32, try g.alu(.mod, &.{ r, g.int(8) }), r, &.{});
    const r9 = g.range(9, 1); // one too many: r9 = 8 breaks it
    const env = try expectRefuted(a, 32, try g.alu(.mod, &.{ r9, g.int(8) }), r9, &.{});
    try t.expectEqual(8, valueOfLeaf(env, r9));
    // bools: true + x is true, x * false is false (183)
    const b = g.param(2, .bool, null);
    try expectProven(a, 32, try g.add(g.boolean(true), b), g.boolean(true), &.{});
    try expectProven(a, 32, try g.mul(b, g.boolean(false)), g.boolean(false), &.{});
    _ = try expectRefuted(a, 32, try g.add(b, b), g.boolean(false), &.{});
    // floats aren't ours to prove
    try t.expectError(error.Unsupported, prove(a, 32, g.float(1), g.float(1), &.{}));
}

test "a random proven rule really holds, on random inputs" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var g = Graph.init(a);
    const x = g.param(0, .i32, null);
    const y = g.param(1, .i32, null);
    var prng = std.Random.DefaultPrng.init(268);
    const rnd = prng.random();
    const ops = [_]Op{ .add, .mul, .max, .xor, .div, .mod };
    var proven: usize = 0;
    var refuted: usize = 0;
    // pairs of small random expressions over x, y and constants, at 6
    // bits: proven means equal on all 4096 inputs, refuted means the
    // counterexample differs. Some pairs swap operands of a random op so
    // both proven (commutative) and refuted cases are exercised.
    for (0..80) |trial| {
        var side: [2]*const UOp = undefined;
        if (trial < 16) {
            const op = ops[rnd.intRangeLessThan(usize, 0, ops.len)];
            const e0 = if (rnd.boolean()) x else try g.add(x, g.int(rnd.intRangeAtMost(i64, -3, 3)));
            const e1 = if (rnd.boolean()) y else try g.alu(.xor, &.{ y, g.int(rnd.intRangeAtMost(i64, -3, 3)) });
            side[0] = try g.alu(op, &.{ e0, e1 });
            side[1] = try g.alu(op, &.{ e1, e0 });
        } else for (&side) |*e| {
            e.* = if (rnd.boolean()) x else y;
            for (0..rnd.intRangeAtMost(usize, 1, 3)) |_| {
                const other = switch (rnd.intRangeAtMost(u8, 0, 2)) {
                    0 => x,
                    1 => y,
                    else => g.int(rnd.intRangeAtMost(i64, -3, 3)),
                };
                e.* = try g.alu(ops[rnd.intRangeLessThan(usize, 0, ops.len)], if (rnd.boolean()) &.{ e.*, other } else &.{ other, e.* });
            }
        }
        const p = try prove(a, 6, side[0], side[1], &.{});
        switch (p) {
            .proven => {
                proven += 1;
                var vx: i64 = -32;
                while (vx < 32) : (vx += 1) {
                    var vy: i64 = -32;
                    while (vy < 32) : (vy += 1) {
                        const env = [_]Binding{ .{ .leaf = x, .value = vx }, .{ .leaf = y, .value = vy } };
                        try t.expectEqual(evalAt(side[0], &env, 6), evalAt(side[1], &env, 6));
                    }
                }
            },
            .counterexample => |env| {
                refuted += 1;
                var full = [_]Binding{ .{ .leaf = x, .value = 0 }, .{ .leaf = y, .value = 0 } };
                for (env) |e| for (&full) |*f| {
                    if (f.leaf == e.leaf) f.value = e.value;
                };
                try t.expect(evalAt(side[0], &full, 6) != evalAt(side[1], &full, 6));
            },
        }
    }
    try t.expect(proven >= 5 and refuted >= 40);
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

/// A literal, DIMACS style (265): v or -v, for variables 1, 2, ...
const Lit = i32;

fn litVar(l: Lit) u32 {
    return @abs(l);
}

/// Where l's watch list lives: two per variable.
fn litIndex(l: Lit) usize {
    return 2 * @as(usize, @abs(l)) + @intFromBool(l < 0);
}

const no_reason = std.math.maxInt(u32);

const SatStats = struct { decisions: u64 = 0, propagations: u64 = 0, conflicts: u64 = 0, learned: u64 = 0, restarts: u64 = 0 };

/// The Luby sequence, 1 1 2 1 1 2 4 1 1 2 1 1 2 4 8 ...: how many
/// conflicts (times 100) to allow between restarts.
fn luby(i: u64) u64 {
    var k: u6 = 1;
    while ((@as(u64, 1) << k) - 1 < i) k += 1;
    if ((@as(u64, 1) << k) - 1 == i) return @as(u64, 1) << (k - 1);
    return luby(i - ((@as(u64, 1) << (k - 1)) - 1));
}

const Solver = struct {
    alloc: std.mem.Allocator,
    clauses: std.ArrayList([]Lit) = .empty, //       original and learned; c[0], c[1] are watched
    watches: std.ArrayList(std.ArrayList(u32)) = .empty, // by litIndex: the clauses watching that literal
    assign: std.ArrayList(i8) = .empty, //          by variable: 1, -1, or 0 for none yet
    level: std.ArrayList(u32) = .empty, //          the decision level it was assigned at
    reason: std.ArrayList(u32) = .empty, //         the clause that forced it, or no_reason
    phase: std.ArrayList(bool) = .empty, //         its last value (phase saving)
    activity: std.ArrayList(f64) = .empty, //       VSIDS score
    seen: std.ArrayList(bool) = .empty, //          scratch for analyze()
    heap: std.ArrayList(u32) = .empty, //           unassigned-variable candidates, by activity
    heap_pos: std.ArrayList(i32) = .empty, //       where each variable is in it, or -1
    trail: std.ArrayList(Lit) = .empty, //          every assignment, in order
    trail_lim: std.ArrayList(usize) = .empty, //    where each decision level starts on the trail
    qhead: usize = 0, //                            trail[qhead..] isn't propagated yet
    ok: bool = true, //                             false once the formula is known unsatisfiable
    bump: f64 = 1,
    stats: SatStats = .{},

    fn init(alloc: std.mem.Allocator) Solver {
        var s: Solver = .{ .alloc = alloc };
        s.grow(); // variable 0 doesn't exist, but keeps the indexes simple
        return s;
    }

    fn deinit(s: *Solver) void {
        for (s.clauses.items) |c| s.alloc.free(c);
        for (s.watches.items) |*w| w.deinit(s.alloc);
        inline for (.{ "clauses", "watches", "assign", "level", "reason", "phase", "activity", "seen", "heap", "heap_pos", "trail", "trail_lim" }) |f|
            @field(s, f).deinit(s.alloc);
    }

    fn grow(s: *Solver) void {
        const a = s.alloc;
        (blk: {
            s.assign.append(a, 0) catch |e| break :blk e;
            s.level.append(a, 0) catch |e| break :blk e;
            s.reason.append(a, no_reason) catch |e| break :blk e;
            s.phase.append(a, false) catch |e| break :blk e;
            s.activity.append(a, 0) catch |e| break :blk e;
            s.seen.append(a, false) catch |e| break :blk e;
            s.heap_pos.append(a, -1) catch |e| break :blk e;
            s.watches.append(a, .empty) catch |e| break :blk e;
            s.watches.append(a, .empty) catch |e| break :blk e;
        }) catch @panic("out of memory");
    }

    fn numVars(s: *const Solver) u32 {
        return @intCast(s.assign.items.len - 1);
    }

    /// A fresh variable, as its positive literal.
    fn newVar(s: *Solver) Lit {
        s.grow();
        const v = s.numVars();
        s.heapInsert(v);
        return @intCast(v);
    }

    fn value(s: *const Solver, l: Lit) i8 {
        const v = s.assign.items[litVar(l)];
        return if (l > 0) v else -v;
    }

    fn decisionLevel(s: *const Solver) u32 {
        return @intCast(s.trail_lim.items.len);
    }

    /// Add a clause (at level 0, between solves). Literals already false
    /// are dropped, a clause already true or containing x and NOT x is
    /// skipped, and a unit is simply assigned.
    fn addClause(s: *Solver, lits: []const Lit) void {
        s.backtrack(0);
        if (!s.ok) return;
        var c: std.ArrayList(Lit) = .empty;
        defer c.deinit(s.alloc);
        for (lits) |l| {
            std.debug.assert(l != 0 and litVar(l) <= s.numVars());
            if (s.value(l) == 1) return;
            if (s.value(l) == -1) continue;
            if (std.mem.indexOfScalar(Lit, c.items, -l) != null) return;
            if (std.mem.indexOfScalar(Lit, c.items, l) != null) continue;
            c.append(s.alloc, l) catch @panic("out of memory");
        }
        switch (c.items.len) {
            0 => s.ok = false,
            1 => {
                s.enqueue(c.items[0], no_reason);
                if (s.propagate() != null) s.ok = false;
            },
            else => _ = s.attach(c.items),
        }
    }

    /// Store a clause and watch its first two literals.
    fn attach(s: *Solver, lits: []const Lit) u32 {
        const c = s.alloc.dupe(Lit, lits) catch @panic("out of memory");
        const ci: u32 = @intCast(s.clauses.items.len);
        s.clauses.append(s.alloc, c) catch @panic("out of memory");
        for (c[0..2]) |l| s.watches.items[litIndex(l)].append(s.alloc, ci) catch @panic("out of memory");
        return ci;
    }

    fn enqueue(s: *Solver, l: Lit, reason: u32) void {
        const v = litVar(l);
        std.debug.assert(s.assign.items[v] == 0);
        s.assign.items[v] = if (l > 0) 1 else -1;
        s.level.items[v] = s.decisionLevel();
        s.reason.items[v] = reason;
        s.trail.append(s.alloc, l) catch @panic("out of memory");
    }

    /// Unit propagation with two watched literals. Returns the clause that
    /// conflicts, or null.
    fn propagate(s: *Solver) ?u32 {
        while (s.qhead < s.trail.items.len) {
            const p = s.trail.items[s.qhead];
            s.qhead += 1;
            s.stats.propagations += 1;
            const false_lit = -p; // every clause watching this needs a look
            const ws = &s.watches.items[litIndex(false_lit)];
            var i: usize = 0;
            next: while (i < ws.items.len) {
                const ci = ws.items[i];
                const c = s.clauses.items[ci];
                if (c[0] == false_lit) std.mem.swap(Lit, &c[0], &c[1]); // the false one goes in c[1]
                if (s.value(c[0]) == 1) { // already true: nothing to do
                    i += 1;
                    continue;
                }
                for (c[2..], 2..) |l, k| {
                    if (s.value(l) != -1) { // watch l instead of false_lit
                        c[1] = l;
                        c[k] = false_lit;
                        s.watches.items[litIndex(l)].append(s.alloc, ci) catch @panic("out of memory");
                        _ = ws.swapRemove(i);
                        continue :next;
                    }
                }
                // nothing to replace it with: c[0] is all that's left
                if (s.value(c[0]) == -1) return ci;
                s.enqueue(c[0], ci);
                i += 1;
            }
        }
        return null;
    }

    const Learned = struct { clause: []Lit, level: u32 };

    /// The 1UIP clause for a conflict, with its asserting literal (the
    /// negated UIP) first and a literal of the jump level second; and the
    /// level to jump back to.
    fn analyze(s: *Solver, conflict: u32) Learned {
        var learnt: std.ArrayList(Lit) = .empty;
        learnt.append(s.alloc, 0) catch @panic("out of memory"); // the UIP goes here
        var open: usize = 0; // literals of the current level still to resolve away
        var p: Lit = 0; //       the one we resolved on last (0: none yet)
        var c = s.clauses.items[conflict];
        var i = s.trail.items.len;
        while (true) {
            // a reason clause has its own (true) literal in c[0]: skip it
            for (c[if (p == 0) 0 else 1..]) |q| {
                const v = litVar(q);
                if (s.seen.items[v] or s.level.items[v] == 0) continue; // level 0 is always false
                s.seen.items[v] = true;
                s.bumpVar(v);
                if (s.level.items[v] == s.decisionLevel()) {
                    open += 1;
                } else {
                    learnt.append(s.alloc, q) catch @panic("out of memory");
                }
            }
            // the latest assignment we've seen on the trail: resolve on it next
            while (!s.seen.items[litVar(s.trail.items[i - 1])]) i -= 1;
            i -= 1;
            p = s.trail.items[i];
            s.seen.items[litVar(p)] = false;
            open -= 1;
            if (open == 0) break; // p is the UIP
            c = s.clauses.items[s.reason.items[litVar(p)]];
        }
        learnt.items[0] = -p;
        // move the literal assigned last (the highest level) to learnt[1]
        var best: usize = 1;
        for (learnt.items[1..], 1..) |q, k| {
            s.seen.items[litVar(q)] = false;
            if (s.level.items[litVar(q)] > s.level.items[litVar(learnt.items[best])]) best = k;
        }
        const level: u32 = if (learnt.items.len == 1) 0 else blk: {
            std.mem.swap(Lit, &learnt.items[1], &learnt.items[best]);
            break :blk s.level.items[litVar(learnt.items[1])];
        };
        return .{ .clause = learnt.toOwnedSlice(s.alloc) catch @panic("out of memory"), .level = level };
    }

    /// Undo every assignment above `level`. No watch needs fixing.
    fn backtrack(s: *Solver, level: u32) void {
        if (s.decisionLevel() <= level) return;
        const start = s.trail_lim.items[level];
        for (s.trail.items[start..]) |l| {
            const v = litVar(l);
            s.phase.items[v] = l > 0;
            s.assign.items[v] = 0;
            s.reason.items[v] = no_reason;
            if (s.heap_pos.items[v] < 0) s.heapInsert(v);
        }
        s.trail.shrinkRetainingCapacity(start);
        s.trail_lim.shrinkRetainingCapacity(level);
        s.qhead = start;
    }

    /// Satisfiable? If so, modelValue() reads the answer.
    fn solve(s: *Solver) bool {
        if (!s.ok) return false;
        s.backtrack(0);
        if (s.propagate() != null) {
            s.ok = false;
            return false;
        }
        var restarts: u64 = 1;
        var budget = 100 * luby(restarts);
        while (true) {
            if (s.propagate()) |conflict| {
                s.stats.conflicts += 1;
                if (s.decisionLevel() == 0) {
                    s.ok = false;
                    return false;
                }
                const l = s.analyze(conflict);
                defer s.alloc.free(l.clause);
                s.backtrack(l.level);
                if (l.clause.len == 1) {
                    s.enqueue(l.clause[0], no_reason);
                } else {
                    s.enqueue(l.clause[0], s.attach(l.clause));
                    s.stats.learned += 1;
                }
                s.bump /= 0.95; // newer conflicts count more (VSIDS decay)
                budget -|= 1;
            } else {
                if (budget == 0) { // restart, keeping what we learned
                    s.backtrack(0);
                    restarts += 1;
                    s.stats.restarts += 1;
                    budget = 100 * luby(restarts);
                }
                const v = s.pickBranch() orelse return true; // all assigned, no conflict
                s.stats.decisions += 1;
                s.trail_lim.append(s.alloc, s.trail.items.len) catch @panic("out of memory");
                s.enqueue(if (s.phase.items[v]) @intCast(v) else -@as(Lit, @intCast(v)), no_reason);
            }
        }
    }

    /// After solve() returned true: the value of l in the model.
    fn modelValue(s: *const Solver, l: Lit) bool {
        return s.value(l) == 1;
    }

    // ── VSIDS: a max-heap of variables by activity ──

    fn bumpVar(s: *Solver, v: u32) void {
        s.activity.items[v] += s.bump;
        if (s.activity.items[v] > 1e100) { // rescale everything, keeping the order
            for (s.activity.items) |*a| a.* *= 1e-100;
            s.bump *= 1e-100;
        }
        if (s.heap_pos.items[v] >= 0) s.siftUp(@intCast(s.heap_pos.items[v]));
    }

    fn pickBranch(s: *Solver) ?u32 {
        while (s.heap.items.len > 0) {
            const v = s.heap.items[0];
            const last = s.heap.pop().?;
            s.heap_pos.items[v] = -1;
            if (s.heap.items.len > 0) {
                s.heap.items[0] = last;
                s.heap_pos.items[last] = 0;
                s.siftDown(0);
            }
            if (s.assign.items[v] == 0) return v;
        }
        return null;
    }

    fn heapInsert(s: *Solver, v: u32) void {
        s.heap.append(s.alloc, v) catch @panic("out of memory");
        s.heap_pos.items[v] = @intCast(s.heap.items.len - 1);
        s.siftUp(s.heap.items.len - 1);
    }

    fn above(s: *const Solver, a: u32, b: u32) bool {
        return s.activity.items[a] > s.activity.items[b];
    }

    fn siftUp(s: *Solver, start: usize) void {
        var i = start;
        const v = s.heap.items[i];
        while (i > 0 and s.above(v, s.heap.items[(i - 1) / 2])) {
            s.heap.items[i] = s.heap.items[(i - 1) / 2];
            s.heap_pos.items[s.heap.items[i]] = @intCast(i);
            i = (i - 1) / 2;
        }
        s.heap.items[i] = v;
        s.heap_pos.items[v] = @intCast(i);
    }

    fn siftDown(s: *Solver, start: usize) void {
        var i = start;
        const v = s.heap.items[i];
        const n = s.heap.items.len;
        while (2 * i + 1 < n) {
            var child = 2 * i + 1;
            if (child + 1 < n and s.above(s.heap.items[child + 1], s.heap.items[child])) child += 1;
            if (!s.above(s.heap.items[child], v)) break;
            s.heap.items[i] = s.heap.items[child];
            s.heap_pos.items[s.heap.items[i]] = @intCast(i);
            i = child;
        }
        s.heap.items[i] = v;
        s.heap_pos.items[v] = @intCast(i);
    }
};

/// A number as wires, least significant bit first.
const Bits = []const Lit;

const Circuit = struct {
    s: *Solver,
    a: std.mem.Allocator, // an arena: Bits live as long as the circuit
    w: u16, //               the width of every number
    tru: Lit, //             a wire that's always true; -tru is false
    gates: std.AutoHashMap([3]Lit, Lit), // (kind, a, b) -> its output wire

    fn init(s: *Solver, a: std.mem.Allocator, w: u16) Circuit {
        const tru = s.newVar();
        s.addClause(&.{tru});
        return .{ .s = s, .a = a, .w = w, .tru = tru, .gates = .init(a) };
    }

    fn fls(c: *const Circuit) Lit {
        return -c.tru;
    }

    fn lit(c: *const Circuit, b: bool) Lit {
        return if (b) c.tru else -c.tru;
    }

    fn cached(c: *Circuit, kind: Lit, a: Lit, b: Lit) struct { out: Lit, new: bool } {
        const key = [3]Lit{ kind, @min(a, b), @max(a, b) };
        const e = c.gates.getOrPut(key) catch @panic("out of memory");
        if (e.found_existing) return .{ .out = e.value_ptr.*, .new = false };
        e.value_ptr.* = c.s.newVar();
        return .{ .out = e.value_ptr.*, .new = true };
    }

    fn and_(c: *Circuit, a: Lit, b: Lit) Lit {
        if (a == c.fls() or b == c.fls() or a == -b) return c.fls();
        if (a == c.tru or a == b) return b;
        if (b == c.tru) return a;
        const g = c.cached(0, a, b);
        if (g.new) {
            const o = g.out;
            c.s.addClause(&.{ -o, a });
            c.s.addClause(&.{ -o, b });
            c.s.addClause(&.{ o, -a, -b });
        }
        return g.out;
    }

    fn or_(c: *Circuit, a: Lit, b: Lit) Lit {
        return -c.and_(-a, -b);
    }

    fn xor(c: *Circuit, a: Lit, b: Lit) Lit {
        if (a == c.fls()) return b;
        if (b == c.fls()) return a;
        if (a == c.tru) return -b;
        if (b == c.tru) return -a;
        if (a == b) return c.fls();
        if (a == -b) return c.tru;
        // NOT a XOR b is NOT (a XOR b): one gate for all four sign patterns
        const flip = (a < 0) != (b < 0);
        const g = c.cached(1, @intCast(@abs(a)), @intCast(@abs(b)));
        if (g.new) {
            const o = g.out;
            const x: Lit = @intCast(@abs(a));
            const y: Lit = @intCast(@abs(b));
            c.s.addClause(&.{ -o, x, y });
            c.s.addClause(&.{ -o, -x, -y });
            c.s.addClause(&.{ o, -x, y });
            c.s.addClause(&.{ o, x, -y });
        }
        return if (flip) -g.out else g.out;
    }

    /// sel ? a : b
    fn mux(c: *Circuit, sel: Lit, a: Lit, b: Lit) Lit {
        if (sel == c.tru) return a;
        if (sel == c.fls()) return b;
        if (a == b) return a;
        return c.or_(c.and_(sel, a), c.and_(-sel, b));
    }

    // ── numbers ──

    fn bits(c: *Circuit, n: usize) []Lit {
        return c.a.alloc(Lit, n) catch @panic("out of memory");
    }

    /// The constant v, wrapped to w bits.
    fn constant(c: *Circuit, v: i64) Bits {
        const out = c.bits(c.w);
        for (out, 0..) |*o, i| o.* = c.lit((v >> @intCast(@min(i, 63))) & 1 == 1);
        return out;
    }

    /// w fresh variables: a number the solver gets to choose.
    fn variable(c: *Circuit) Bits {
        const out = c.bits(c.w);
        for (out) |*o| o.* = c.s.newVar();
        return out;
    }

    /// a + b + carry_in, as many bits as a has (the carry out is dropped).
    fn addCarry(c: *Circuit, a: Bits, b: Bits, carry_in: Lit) Bits {
        const out = c.bits(a.len);
        var carry = carry_in;
        for (a, b, out) |x, y, *o| {
            const xy = c.xor(x, y);
            o.* = c.xor(xy, carry);
            carry = c.or_(c.and_(x, y), c.and_(carry, xy));
        }
        return out;
    }

    fn not(c: *Circuit, a: Bits) Bits {
        const out = c.bits(a.len);
        for (a, out) |x, *o| o.* = -x;
        return out;
    }

    fn add(c: *Circuit, a: Bits, b: Bits) Bits {
        return c.addCarry(a, b, c.fls());
    }

    /// a - b = a + NOT b + 1 (two's complement)
    fn sub(c: *Circuit, a: Bits, b: Bits) Bits {
        return c.addCarry(a, c.not(b), c.tru);
    }

    fn neg(c: *Circuit, a: Bits) Bits {
        return c.sub(c.constant(0)[0..a.len], a);
    }

    /// Shift-and-add, keeping the low w bits: a partial product for each
    /// bit of b. A constant b folds to a few shifted adds.
    fn mul(c: *Circuit, a: Bits, b: Bits) Bits {
        var acc: Bits = c.constant(0)[0..a.len];
        for (b, 0..) |y, i| {
            const part = c.bits(a.len);
            for (part, 0..) |*p, k| p.* = if (k < i) c.fls() else c.and_(a[k - i], y);
            acc = c.add(acc, part);
        }
        return acc;
    }

    /// a SHL (b MOD w), w a power of two: a barrel shifter. Stage k shifts
    /// by 2^k when bit k of b is set.
    fn shl(c: *Circuit, a: Bits, b: Bits) Bits {
        std.debug.assert(std.math.isPowerOfTwo(c.w));
        var cur = a;
        for (0..std.math.log2_int(u16, c.w)) |k| {
            const by = @as(usize, 1) << @intCast(k);
            const next = c.bits(a.len);
            for (next, 0..) |*o, i| {
                const shifted = if (i >= by) cur[i - by] else c.fls();
                o.* = c.mux(b[k], shifted, cur[i]);
            }
            cur = next;
        }
        return cur;
    }

    fn eq(c: *Circuit, a: Bits, b: Bits) Lit {
        var all = c.tru;
        for (a, b) |x, y| all = c.and_(all, -c.xor(x, y));
        return all;
    }

    /// Unsigned a < b: a - b borrows. (a + NOT b + 1 carries out iff a >= b.)
    fn ult(c: *Circuit, a: Bits, b: Bits) Lit {
        var carry = c.tru;
        for (a, b) |x, y| {
            const ny = -y;
            carry = c.or_(c.and_(x, ny), c.and_(carry, c.xor(x, ny)));
        }
        return -carry;
    }

    /// Signed a < b.
    fn slt(c: *Circuit, a: Bits, b: Bits) Lit {
        const fa = c.a.dupe(Lit, a) catch @panic("out of memory");
        const fb = c.a.dupe(Lit, b) catch @panic("out of memory");
        fa[a.len - 1] = -a[a.len - 1];
        fb[b.len - 1] = -b[b.len - 1];
        return c.ult(fa, fb);
    }

    fn select(c: *Circuit, sel: Lit, a: Bits, b: Bits) Bits {
        const out = c.bits(a.len);
        for (a, b, out) |x, y, *o| o.* = c.mux(sel, x, y);
        return out;
    }

    fn isZero(c: *Circuit, a: Bits) Lit {
        var any = c.fls();
        for (a) |x| any = c.or_(any, x);
        return -any;
    }

    /// Unsigned long division: quotient and remainder. Dividing by zero
    /// gives all ones and a, which is what falls out of the circuit.
    fn udivmod(c: *Circuit, a: Bits, b: Bits) [2]Bits {
        const n = a.len;
        // one bit wider, so that rem * 2 + 1 never overflows
        const bw = c.bits(n + 1);
        @memcpy(bw[0..n], b);
        bw[n] = c.fls();
        const zero = c.bits(n + 1);
        @memset(zero, c.fls());
        var rem: Bits = zero;
        const q = c.bits(n);
        var i = n;
        while (i > 0) {
            i -= 1;
            // bring down the next bit of a
            const shifted = c.bits(n + 1);
            shifted[0] = a[i];
            @memcpy(shifted[1..], rem[0..n]);
            const fits = -c.ult(shifted, bw); // shifted >= b
            q[i] = fits;
            rem = c.select(fits, c.sub(shifted, bw), shifted);
        }
        return .{ q, rem[0..n] };
    }

    /// 183's DIV and MOD on w-bit signed numbers: floor division, x DIV 0
    /// is -1 and x MOD 0 is x.
    fn divmod(c: *Circuit, a: Bits, b: Bits) [2]Bits {
        const sa = a[a.len - 1];
        const sb = b[b.len - 1];
        const ua = c.select(sa, c.neg(a), a); // magnitudes (-2^(w-1) stays itself,
        const ub = c.select(sb, c.neg(b), b); // which unsigned is just right)
        const qr = c.udivmod(ua, ub);
        const differ = c.xor(sa, sb);
        // C's answer first: truncate toward zero, the remainder takes a's sign
        const tq = c.select(differ, c.neg(qr[0]), qr[0]);
        const tr = c.select(sa, c.neg(qr[1]), qr[1]);
        // floor: when the true quotient was negative and not whole, one lower
        const fix = c.and_(differ, -c.isZero(tr));
        const q = c.select(fix, c.sub(tq, c.constant(1)), tq);
        const r = c.select(fix, c.add(tr, b), tr);
        const by_zero = c.isZero(b);
        return .{ c.select(by_zero, c.constant(-1), q), c.select(by_zero, a, r) };
    }

    /// One of 182's ALU ops on w-bit numbers. Comparisons give one bit;
    /// WHERE takes one as its condition.
    fn blastAlu(c: *Circuit, op: Op, src: []const Bits) Bits {
        return switch (op) {
            .add => c.add(src[0], src[1]),
            .mul => c.mul(src[0], src[1]),
            .xor => blk: {
                const out = c.bits(src[0].len);
                for (src[0], src[1], out) |x, y, *o| o.* = c.xor(x, y);
                break :blk out;
            },
            .shl => c.shl(src[0], src[1]),
            .div => c.divmod(src[0], src[1])[0],
            .mod => c.divmod(src[0], src[1])[1],
            .max => c.select(c.slt(src[0], src[1]), src[1], src[0]),
            .cmplt => c.a.dupe(Lit, &.{c.slt(src[0], src[1])}) catch @panic("out of memory"),
            .cmpne => c.a.dupe(Lit, &.{-c.eq(src[0], src[1])}) catch @panic("out of memory"),
            .where => c.select(src[0][0], src[1], src[2]),
            else => unreachable, // no integer circuit for this op
        };
    }

    /// After a solve: the number on these wires, sign-extended.
    fn valueOf(c: *const Circuit, a: Bits) i64 {
        var v: i64 = 0;
        for (a, 0..) |x, i| {
            if (c.s.modelValue(x)) v |= @as(i64, 1) << @intCast(i);
        }
        const shift: u6 = @intCast(64 - a.len);
        return (v << shift) >> shift;
    }
};

const DType = enum {
    void,
    bool,
    weakint,
    i32,
    weakfloat,
    f32,

    fn isInt(d: DType) bool {
        return d == .weakint or d == .i32;
    }
    fn isFloat(d: DType) bool {
        return d == .weakfloat or d == .f32;
    }
};

/// A literal as written in a program: a bool, an integer or a float.
const Literal = union(enum) { boolean: bool, int: i64, float: f64 };

/// The dtype of a bare literal. tinygrad: the CONST case of dtype_from_uop.
fn literalDType(lit: Literal) DType {
    return switch (lit) {
        .boolean => .bool,
        .int => .weakint,
        .float => .weakfloat,
    };
}

/// Where a type sits on the chain bool -> weakint -> i32 -> weakfloat -> f32.
fn rank(d: DType) u8 {
    return switch (d) {
        .void => unreachable, // void has no value, so it never meets anything
        .bool => 0,
        .weakint => 1,
        .i32 => 2,
        .weakfloat => 3,
        .f32 => 4,
    };
}

/// The least upper bound: the dtype of a + b. tinygrad: least_upper_dtype.
fn lub(a: DType, b: DType) DType {
    return if (rank(a) >= rank(b)) a else b;
}

/// The dtype a value gets when it has to be stored. tinygrad: strong_dtype.
fn commit(d: DType) DType {
    return switch (d) {
        .weakint => .i32,
        .weakfloat => .f32,
        else => d,
    };
}

/// Float-only ops (RECIP, EXP2, ...) need a float. tinygrad: least_upper_float.
fn leastUpperFloat(d: DType) DType {
    if (d == .weakint) return .weakfloat;
    if (d.isFloat()) return d;
    return lub(d, .f32);
}

const Op = enum {
    constant, // a literal; its value is the arg
    param, //    an input of a CALL. arg: slot and dtype. src[0]: its shape
    call, //     src[0] is the body, src[1..] are the arguments
    buffer, //   memory that outlives everything. arg: slot and dtype. src[0]: its shape
    @"extern", // memory handed in from outside, like a C pointer argument. arg as BUFFER's
    alloc, //    memory that lives inside one call, like C's `float a[10]`
    range, //    a loop counter 0, 1, ..., src[0] - 1. arg: its slot (its name)
    end, //      closes the ranges src[1..] around src[0]
    after, //    src[0], once src[1..] have happened
    stack, //    a new leading axis, made of the srcs
    index, //    pops leading axes off src[0], one per index src
    load,
    store, //    writes src[1] into src[0]
    cast,
    bitcast, //  the same 32 bits, read as another dtype: f32 <-> i32
    recip,
    add,
    mul,
    max,
    xor,
    shl,
    div, //      floor division, like Python's //
    mod, //      floor modulo, like Python's %
    cmplt,
    cmpne,
    where,
    reshape,
    expand,
    permute,
    pad,
    shrink,
    reduce, //   arg: the op (add, mul or max) and how many leading axes to pop
    stage, //    materializes src[0] over the ranges src[1..]
    sink, //     groups its srcs: the root of a graph, or of a kernel
    assert, //   tests only: src[0] must equal src[1]

    fn isAlu(op: Op) bool {
        return switch (op) {
            .cast, .bitcast, .recip, .add, .mul, .max, .xor, .shl, .div, .mod, .cmplt, .cmpne, .where => true,
            else => false,
        };
    }
    /// Memory that a program reads and writes, but doesn't make itself.
    fn isStorage(op: Op) bool {
        return op == .buffer or op == .@"extern";
    }
    fn isMovement(op: Op) bool {
        return switch (op) {
            .reshape, .expand, .permute, .pad, .shrink => true,
            else => false,
        };
    }
};

/// Where a PARAM or a buffer lives: GLOBAL memory, or the ALU, as a plain
/// value (a scalar argument). 10-411 names these in week 2; tinygrad's
/// AddrSpace also has LOCAL and REG. tinygrad's default is GLOBAL.
const AddrSpace = enum { GLOBAL, ALU };
const Param = struct { slot: u32, dtype: DType, space: AddrSpace = .GLOBAL };
const Reduce = struct { op: Op, pop: u32 };

const Arg = union(enum) {
    none,
    int: i64, //       a weakint CONST, or a RANGE's slot
    float: f64, //     a weakfloat CONST
    boolean: bool, //  a bool CONST
    dtype: DType, //   a CAST's target
    param: Param, //   PARAM, BUFFER, ALLOC
    reduce: Reduce, // REDUCE
};

const UOp = struct {
    op: Op,
    src: []const *const UOp,
    arg: Arg,
    dtype: DType,
    shape: []const usize,

    /// A CONST's value as an int (a RANGE's end, a shape argument, ...).
    fn intValue(u: *const UOp) ?i64 {
        if (u.op != .constant) return null;
        return switch (u.arg) {
            .int => |v| v,
            else => null,
        };
    }
};

const Error = error{Spec};

/// What makes two UOps "the same": op, srcs (as pointers) and arg.
const Key = struct { op: Op, src: []const *const UOp, arg: Arg };

fn argBits(a: Arg) u64 {
    return switch (a) {
        .none => 0,
        .int => |v| @bitCast(v),
        .float => |v| @bitCast(v), // by bits: -0.0 and 0.0 are different literals
        .boolean => |v| @intFromBool(v),
        .dtype => |d| @intFromEnum(d),
        .param => |p| @as(u64, p.slot) << 9 | @as(u64, @intFromEnum(p.space)) << 8 | @intFromEnum(p.dtype),
        .reduce => |r| @as(u64, r.pop) << 8 | @intFromEnum(r.op),
    };
}

const KeyContext = struct {
    pub fn hash(_: KeyContext, k: Key) u64 {
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.asBytes(&k.op));
        h.update(std.mem.sliceAsBytes(k.src));
        h.update(std.mem.asBytes(&@intFromEnum(std.meta.activeTag(k.arg))));
        h.update(std.mem.asBytes(&argBits(k.arg)));
        return h.final();
    }
    pub fn eql(_: KeyContext, a: Key, b: Key) bool {
        return a.op == b.op and std.mem.eql(*const UOp, a.src, b.src) and
            std.meta.activeTag(a.arg) == std.meta.activeTag(b.arg) and argBits(a.arg) == argBits(b.arg);
    }
};

const Graph = struct {
    alloc: std.mem.Allocator, // an arena: UOps live as long as their graph
    cache: std.HashMap(Key, *const UOp, KeyContext, 80),
    why: []const u8 = "", //    why the last UOp couldn't be made

    fn init(alloc: std.mem.Allocator) Graph {
        return .{ .alloc = alloc, .cache = .init(alloc) };
    }

    /// The one way to make a UOp: hash-consed, with dtype and shape worked out.
    fn new(g: *Graph, op: Op, src: []const *const UOp, arg: Arg) Error!*const UOp {
        if (g.cache.get(.{ .op = op, .src = src, .arg = arg })) |u| return u;
        try g.checkSrcs(op, src);
        const dtype = try dtypeOf(g, op, src, arg);
        const shape = try shapeOf(g, op, src, arg);
        const u = g.alloc.create(UOp) catch @panic("out of memory");
        u.* = .{ .op = op, .src = g.alloc.dupe(*const UOp, src) catch @panic("out of memory"), .arg = arg, .dtype = dtype, .shape = shape };
        g.cache.put(.{ .op = op, .src = u.src, .arg = arg }, u) catch @panic("out of memory");
        return u;
    }

    /// The right number of srcs, and no void where a value is needed.
    fn checkSrcs(g: *Graph, op: Op, src: []const *const UOp) Error!void {
        const ok = switch (op) {
            .constant => src.len == 0,
            .param, .buffer, .@"extern", .alloc, .range, .cast, .bitcast, .recip, .load => src.len == 1,
            .add, .mul, .max, .xor, .shl, .div, .mod, .cmplt, .cmpne, .store, .assert, .reshape, .expand, .permute => src.len == 2,
            .where, .pad, .shrink => src.len == 3,
            .index, .after, .end, .stage, .call, .reduce => src.len >= 1,
            .stack, .sink => true,
        };
        if (!ok) return g.fail("wrong number of srcs for this op");
        if (op == .range and (src[0].intValue() orelse -1) < 0) return g.fail("a RANGE's end must be an int literal");
        if (op.isAlu() or (op == .stack and src.len > 0)) {
            for (src) |s| if (s.dtype == .void) return g.fail("a void value can't be used here");
        }
    }

    fn fail(g: *Graph, why: []const u8) Error {
        g.why = why;
        return error.Spec;
    }

    fn cat(g: *Graph, a: []const usize, b: []const usize) []const usize {
        return std.mem.concat(g.alloc, usize, &.{ a, b }) catch @panic("out of memory");
    }

    // ── literals ──
    fn int(g: *Graph, v: i64) *const UOp {
        return g.new(.constant, &.{}, .{ .int = v }) catch unreachable;
    }
    fn float(g: *Graph, v: f64) *const UOp {
        return g.new(.constant, &.{}, .{ .float = v }) catch unreachable;
    }
    fn boolean(g: *Graph, v: bool) *const UOp {
        return g.new(.constant, &.{}, .{ .boolean = v }) catch unreachable;
    }
    /// A list of ints the way tinygrad writes a shape: one int is a CONST,
    /// anything else a STACK of them. (tinygrad: shape_to_shape_arg)
    fn ints(g: *Graph, vs: []const usize) *const UOp {
        if (vs.len == 1) return g.int(@intCast(vs[0]));
        const c = g.alloc.alloc(*const UOp, vs.len) catch @panic("out of memory");
        for (vs, c) |v, *u| u.* = g.int(@intCast(v));
        return g.new(.stack, c, .none) catch unreachable;
    }
    /// Read a shape argument back.
    fn asInts(g: *Graph, u: *const UOp) Error![]const usize {
        if (u.intValue()) |v| {
            const out = g.alloc.alloc(usize, 1) catch @panic("out of memory");
            out[0] = std.math.cast(usize, v) orelse return g.fail("shape arguments can't be negative");
            return out;
        }
        if (u.op != .stack) return g.fail("a shape argument must be a CONST or a STACK of CONSTs");
        const out = g.alloc.alloc(usize, u.src.len) catch @panic("out of memory");
        for (u.src, out) |s, *o| {
            const v = s.intValue() orelse return g.fail("a shape argument must be a CONST or a STACK of CONSTs");
            o.* = std.math.cast(usize, v) orelse return g.fail("shape arguments can't be negative");
        }
        return out;
    }

    // ── memory and loops ──
    fn buffer(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
        const shape: []const usize = if (size) |n| &.{n} else &.{};
        return g.new(.buffer, &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
    }
    fn externBuf(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
        const shape: []const usize = if (size) |n| &.{n} else &.{};
        return g.new(.@"extern", &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
    }
    fn param(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
        const shape: []const usize = if (size) |n| &.{n} else &.{};
        return g.new(.param, &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
    }
    fn local(g: *Graph, slot: u32, dtype: DType, size: ?usize) *const UOp {
        const shape: []const usize = if (size) |n| &.{n} else &.{};
        return g.new(.alloc, &.{g.ints(shape)}, .{ .param = .{ .slot = slot, .dtype = dtype } }) catch unreachable;
    }
    fn range(g: *Graph, n: usize, slot: i64) *const UOp {
        return g.new(.range, &.{g.int(@intCast(n))}, .{ .int = slot }) catch unreachable;
    }
    fn index(g: *Graph, x: *const UOp, idx: []const *const UOp) Error!*const UOp {
        return g.new(.index, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, idx }) catch @panic("out of memory"), .none);
    }
    fn load(g: *Graph, x: *const UOp) Error!*const UOp {
        return g.new(.load, &.{x}, .none);
    }
    fn store(g: *Graph, target: *const UOp, value: *const UOp) Error!*const UOp {
        return g.new(.store, &.{ target, value }, .none);
    }
    fn after(g: *Graph, x: *const UOp, deps: []const *const UOp) Error!*const UOp {
        return g.new(.after, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, deps }) catch @panic("out of memory"), .none);
    }
    fn end(g: *Graph, x: *const UOp, ranges: []const *const UOp) Error!*const UOp {
        return g.new(.end, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, ranges }) catch @panic("out of memory"), .none);
    }
    fn stage(g: *Graph, x: *const UOp, ranges: []const *const UOp) Error!*const UOp {
        return g.new(.stage, std.mem.concat(g.alloc, *const UOp, &.{ &.{x}, ranges }) catch @panic("out of memory"), .none);
    }
    fn call(g: *Graph, body: *const UOp, args: []const *const UOp) Error!*const UOp {
        return g.new(.call, std.mem.concat(g.alloc, *const UOp, &.{ &.{body}, args }) catch @panic("out of memory"), .none);
    }
    fn sink(g: *Graph, srcs: []const *const UOp) Error!*const UOp {
        return g.new(.sink, srcs, .none);
    }
    fn assertEq(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
        return g.new(.assert, &.{ a, b }, .none);
    }

    // ── ALU ──
    fn stack(g: *Graph, srcs: []const *const UOp) Error!*const UOp {
        return g.new(.stack, srcs, .none);
    }
    fn alu(g: *Graph, op: Op, srcs: []const *const UOp) Error!*const UOp {
        return g.new(op, srcs, .none);
    }
    fn add(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
        return g.new(.add, &.{ a, b }, .none);
    }
    fn mul(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
        return g.new(.mul, &.{ a, b }, .none);
    }
    fn cmplt(g: *Graph, a: *const UOp, b: *const UOp) Error!*const UOp {
        return g.new(.cmplt, &.{ a, b }, .none);
    }
    fn where(g: *Graph, c: *const UOp, a: *const UOp, b: *const UOp) Error!*const UOp {
        return g.new(.where, &.{ c, a, b }, .none);
    }
    fn cast(g: *Graph, x: *const UOp, dtype: DType) Error!*const UOp {
        return g.new(.cast, &.{x}, .{ .dtype = dtype });
    }
    fn bitcast(g: *Graph, x: *const UOp, dtype: DType) Error!*const UOp {
        return g.new(.bitcast, &.{x}, .{ .dtype = dtype });
    }

    // ── movement and reduce ──
    fn reshape(g: *Graph, x: *const UOp, shape: []const usize) Error!*const UOp {
        return g.new(.reshape, &.{ x, g.ints(shape) }, .none);
    }
    fn expand(g: *Graph, x: *const UOp, front: []const usize) Error!*const UOp {
        return g.new(.expand, &.{ x, g.ints(front) }, .none);
    }
    fn permute(g: *Graph, x: *const UOp, perm: []const usize) Error!*const UOp {
        return g.new(.permute, &.{ x, g.ints(perm) }, .none);
    }
    fn pad(g: *Graph, x: *const UOp, offsets: []const usize, sizes: []const usize) Error!*const UOp {
        return g.new(.pad, &.{ x, g.ints(offsets), g.ints(sizes) }, .none);
    }
    fn shrink(g: *Graph, x: *const UOp, offsets: []const usize, sizes: []const usize) Error!*const UOp {
        return g.new(.shrink, &.{ x, g.ints(offsets), g.ints(sizes) }, .none);
    }
    fn reduce(g: *Graph, x: *const UOp, op: Op, pop: u32) Error!*const UOp {
        return g.new(.reduce, &.{x}, .{ .reduce = .{ .op = op, .pop = pop } });
    }
};

fn prod(s: []const usize) usize {
    var p: usize = 1;
    for (s) |v| p *= v;
    return p;
}

fn sameShape(a: []const usize, b: []const usize) bool {
    return std.mem.eql(usize, a, b);
}

/// Every UOp that root depends on, and root, with srcs before their users
/// (023). Unless enter_calls, a CALL's body (its src[0]) isn't walked into:
/// the PARAMs in there belong to that call, not to us. (tinygrad: toposort)
fn toposort(g: *Graph, root: *const UOp, enter_calls: bool) []const *const UOp {
    var seen = std.AutoHashMap(*const UOp, void).init(g.alloc);
    var out: std.ArrayList(*const UOp) = .empty;
    visit(g, root, enter_calls, &seen, &out);
    return out.items;
}

fn visit(g: *Graph, u: *const UOp, enter_calls: bool, seen: *std.AutoHashMap(*const UOp, void), out: *std.ArrayList(*const UOp)) void {
    if (seen.contains(u)) return;
    seen.put(u, {}) catch @panic("out of memory");
    for (u.src, 0..) |s, i| {
        if (u.op == .call and i == 0 and !enter_calls) continue;
        visit(g, s, enter_calls, seen, out);
    }
    out.append(g.alloc, u) catch @panic("out of memory");
}

fn shapeOf(g: *Graph, op: Op, src: []const *const UOp, arg: Arg) Error![]const usize {
    switch (op) {
        .constant, .range, .sink, .assert => return &.{},
        .param, .buffer, .@"extern", .alloc => {
            const s = try g.asInts(src[0]);
            if (s.len > 1) return g.fail("buffers are flat: their shape is () or (n,)");
            return s;
        },
        .stack => {
            if (src.len == 0) return &.{};
            for (src[1..]) |s| {
                if (!sameShape(s.shape, src[0].shape)) return g.fail("a STACK's srcs must have the same shape");
            }
            return g.cat(&.{src.len}, src[0].shape);
        },
        .index => {
            const idx = src[1..];
            if (idx.len > src[0].shape.len) return g.fail("INDEX pops more axes than there are");
            var front: []const usize = &.{};
            for (idx) |i| {
                if (!i.dtype.isInt()) return g.fail("indexes must be ints");
                front = g.cat(front, i.shape);
            }
            return g.cat(front, src[0].shape[idx.len..]);
        },
        .add, .mul, .max, .xor, .shl, .div, .mod, .cmplt, .cmpne, .where => {
            for (src[1..]) |s| {
                if (!sameShape(s.shape, src[0].shape)) return g.fail("ALU srcs must have the same shape (EXPAND first)");
            }
            return src[0].shape;
        },
        .cast, .bitcast, .recip, .load, .store, .after, .end, .call => return src[0].shape,
        .reshape => {
            const s = try g.asInts(src[1]);
            if (prod(s) != prod(src[0].shape)) return g.fail("RESHAPE can't change the number of elements");
            return s;
        },
        .expand => return g.cat(try g.asInts(src[1]), src[0].shape),
        .permute => {
            const p = try g.asInts(src[1]);
            const old = src[0].shape;
            if (p.len != old.len) return g.fail("PERMUTE needs one entry per axis");
            const out = g.alloc.alloc(usize, p.len) catch @panic("out of memory");
            for (p, out, 0..) |axis, *o, i| {
                if (axis >= old.len or std.mem.indexOfScalar(usize, p[0..i], axis) != null)
                    return g.fail("PERMUTE needs each axis exactly once");
                o.* = old[axis];
            }
            return out;
        },
        .pad, .shrink => {
            const offsets = try g.asInts(src[1]);
            const sizes = try g.asInts(src[2]);
            const old = src[0].shape;
            if (offsets.len != old.len or sizes.len != old.len) return g.fail("PAD and SHRINK need one offset and size per axis");
            for (old, offsets, sizes) |s, off, size| {
                // PAD puts s elements at off inside size; SHRINK takes size elements from off out of s
                const ok = if (op == .pad) off + s <= size else off + size <= s;
                if (!ok) return g.fail("PAD or SHRINK out of range");
            }
            return sizes;
        },
        .reduce => {
            if (arg.reduce.op != .add and arg.reduce.op != .mul and arg.reduce.op != .max) return g.fail("REDUCE's op must be add, mul or max");
            const pop = arg.reduce.pop;
            if (pop > src[0].shape.len) return g.fail("REDUCE pops more axes than there are");
            return src[0].shape[pop..];
        },
        .stage => {
            for (src[1..]) |r| if (r.op != .range) return g.fail("STAGE's axes are RANGEs");
            var front: []const usize = &.{};
            for (src[1..]) |r| front = g.cat(front, &.{@intCast(r.src[0].intValue().?)});
            return g.cat(front, src[0].shape);
        },
    }
}

fn dtypeOf(g: *Graph, op: Op, src: []const *const UOp, arg: Arg) Error!DType {
    switch (op) {
        .constant => return switch (arg) {
            .int => .weakint,
            .float => .weakfloat,
            .boolean => .bool,
            else => unreachable,
        },
        .param, .buffer, .@"extern", .alloc => return arg.param.dtype,
        .range => return .weakint,
        .cast => return arg.dtype,
        .bitcast => {
            // 32 bits in, 32 bits out. A weak literal is committed first (181),
            // so bitcast 1.0 dtype=i32 reads the bits of the f32 1.0.
            const from = commit(src[0].dtype);
            if ((from != .i32 and from != .f32) or (arg.dtype != .i32 and arg.dtype != .f32))
                return g.fail("BITCAST is between f32 and i32");
            return arg.dtype;
        },
        .cmplt, .cmpne => return .bool,
        .where => {
            if (src[0].dtype != .bool) return g.fail("WHERE's condition must be a bool");
            return lub(src[1].dtype, src[2].dtype);
        },
        .shl, .div, .mod => {
            if (!src[0].dtype.isInt() or !src[1].dtype.isInt()) return g.fail("SHL, DIV and MOD are for ints");
            return lub(src[0].dtype, src[1].dtype);
        },
        .xor => {
            if (src[0].dtype.isFloat() or src[1].dtype.isFloat()) return g.fail("XOR is for ints and bools");
            return lub(src[0].dtype, src[1].dtype);
        },
        .add, .mul, .max => return lub(src[0].dtype, src[1].dtype),
        .recip => return leastUpperFloat(src[0].dtype),
        .stack => {
            if (src.len == 0) return .void;
            var d = src[0].dtype;
            for (src[1..]) |x| d = lub(d, x.dtype);
            return d;
        },
        .store, .sink, .assert => return .void,
        .index, .load, .after, .end, .call, .reshape, .expand, .permute, .pad, .shrink, .reduce, .stage => return src[0].dtype,
    }
}

/// Python's //, and -1 for a zero divisor, as 10-411 specifies it.
/// (tinygrad.helpers.floordiv says 0.)
fn floorDiv(x: i64, y: i64) i64 {
    if (y == 0) return -1;
    return @divFloor(x, y);
}

/// Python's %, defined from floorDiv. (tinygrad.helpers.floormod)
fn floorMod(x: i64, y: i64) i64 {
    return x - floorDiv(x, y) * y;
}

/// Keep the low 32 bits, read as a signed number, like ctypes.c_int32.
fn wrapI32(x: i64) i64 {
    return @as(i32, @truncate(x));
}

/// Towards zero, like C. Where C gives up (NaN, or a number too big for
/// any int: undefined behaviour), we pick an answer instead of
/// crashing: NaN is 0, and the rest stop at the largest i64.
fn toInt(x: f64) i64 {
    if (std.math.isNan(x)) return 0;
    const limit: f64 = @floatFromInt(std.math.maxInt(i64));
    if (x >= limit) return std.math.maxInt(i64);
    if (x <= -limit) return std.math.minInt(i64);
    return @intFromFloat(@trunc(x));
}

fn fromInt(x: i64) f64 {
    return @floatFromInt(x);
}

fn fromBool(b: bool) f64 {
    return if (b) 1 else 0;
}

/// Make a freshly computed value fit its dtype.
fn fit(dtype: DType, x: f64) f64 {
    return switch (dtype) {
        .i32 => fromInt(wrapI32(toInt(x))),
        .f32 => @as(f32, @floatCast(x)),
        .bool => fromBool(x != 0),
        else => x, // weak types and void: as is
    };
}

/// An exact integer result as an f64. An i32 keeps its low 32 bits first:
/// an f64 holds every integer only up to 2^53, and the product of two
/// big i32s is up to 2^62, so converting first would lose the low bits
/// that wrapping keeps. (267's bit-blasted multiplier caught this.)
fn intResult(dtype: DType, v: i64) f64 {
    return fromInt(if (dtype == .i32) wrapI32(v) else v);
}

/// One ALU op on scalars. `dtype` is the dtype of the result (182).
fn execAlu(op: Op, dtype: DType, s: []const f64) f64 {
    // ints (and bools) are computed exactly in i64, floats in f64
    const int_math = dtype.isInt() or dtype == .bool;
    const r: f64 = switch (op) {
        .add => if (int_math) intResult(dtype, toInt(s[0]) +% toInt(s[1])) else s[0] + s[1],
        .mul => if (int_math) intResult(dtype, toInt(s[0]) *% toInt(s[1])) else s[0] * s[1],
        .max => @max(s[0], s[1]),
        .xor => fromInt(toInt(s[0]) ^ toInt(s[1])),
        .shl => fromInt(std.math.shl(i64, toInt(s[0]), if (dtype == .i32) floorMod(toInt(s[1]), 32) else toInt(s[1]))),
        .div => fromInt(floorDiv(toInt(s[0]), toInt(s[1]))),
        .mod => fromInt(floorMod(toInt(s[0]), toInt(s[1]))),
        .cmplt => fromBool(s[0] < s[1]),
        .cmpne => fromBool(s[0] != s[1]),
        .where => if (s[0] != 0) s[1] else s[2],
        .recip => 1 / s[0], // IEEE: 1/0 is inf, 1/-0.0 is -inf
        else => unreachable,
    };
    return fit(dtype, r);
}

/// CAST x (of any dtype) to `to`.
fn castValue(x: f64, to: DType) f64 {
    return switch (to) {
        .i32, .weakint => fit(to, @trunc(x)),
        else => fit(to, x),
    };
}

/// BITCAST x, an f32 or an i32 (a weak one is committed first, 181), to
/// `to`: the same 32 bits, read as the other type. (182 has checked the
/// dtypes.)
fn bitcastValue(x: f64, from: DType, to: DType) f64 {
    const bits: u32 = if (commit(from) == .f32)
        @bitCast(@as(f32, @floatCast(x)))
    else
        @bitCast(@as(i32, @intCast(wrapI32(toInt(x)))));
    return if (to == .f32) @as(f32, @bitCast(bits)) else fromInt(@as(i32, @bitCast(bits)));
}

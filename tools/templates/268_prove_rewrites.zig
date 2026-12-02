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

//@export prove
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
            o.* = .{ .leaf = leaf, .value = if (bits.len == 1) @intFromBool(b.s.modelValue(bits[0])) else ⟪b.c.valueOf(bits)|||???⟫ };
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
    //⟪
    b.s.addClause(&.{-b.c.eq(l, r)});
    if (!b.s.solve()) return .proven;
    //|||
    // ???: ask for an input where they differ; none means proven
    //⟫
    return .{ .counterexample = b.bindings() };
}
//@end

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

//@include sat

//@include bitblast

//@include dtypes

//@include uop_core

//@include uop_rules

//@include alu

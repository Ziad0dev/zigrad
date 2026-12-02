//
// ─── Exercise 265: a SAT solver ───────────────────────────────────────
//
// 10-411's week 10 asks one question: "How can we prove that a compiler
// transformation preserves a program's meaning?" Testing can't: 190's
// tests try some inputs, and a rewrite like (a*c + y) DIV c -> a + y DIV c
// is right on every input you are likely to try and wrong on a few you
// aren't (268). A proof covers ALL inputs. This chapter builds the
// machine that proves things, from nothing, and then points it at your
// compiler.
//
// tinygrad has one. With CHECK_OOB=1 it proves every load and store in
// bounds by handing the index expression to z3, a Microsoft Research
// solver (validate_index_with_z3 in tinygrad/uop/validate.py, called from
// tinygrad/uop/spec.py), and its tests prove each symbolic simplification
// equal to what it simplified (check_equal_z3 in
// test/null/test_uop_symbolic.py). z3 answers questions about integers.
// Underneath, for the bit-level ones (validate.py's z3_bv "bit-blasts"
// AND, OR and XOR), it turns everything into a question about booleans
// and gives that to a SAT solver. So that's where we start.
//
// SAT: given a formula over boolean variables, find values that make it
// true, or prove there are none. Solvers take it in CNF, an AND of
// clauses, each an OR of literals (a variable or its negation). We write a
// literal the way the DIMACS file format does, as a signed int: 3 is x3,
// -3 is NOT x3. So
//
//     (x1 OR NOT x2) AND (x2 OR x3) AND (NOT x1)      is   {1,-2} {2,3} {-1}
//
// and it's satisfiable: x1 = false forces x2 = false (first clause),
// which forces x3 = true. Notice how that went. Nobody guessed: each step
// was a clause with every literal false but one, so that one had to be
// true. That's UNIT PROPAGATION, and it is most of what a SAT solver does.
//
// DPLL (Davis, Putnam, Logemann, Loveland, 1962) adds guessing on top:
//
//     propagate units; a clause with every literal false is a CONFLICT
//     if there was a conflict: return false
//     if every variable has a value: return true
//     pick a variable v; try v = true, then v = false, recursively
//     (and undo everything the first try assigned before the second)
//
// Exponential in the worst case, since SAT is NP-complete. But on the
// formulas a compiler produces, propagation does nearly all the work; 266
// makes it fast and teaches the solver to learn from its conflicts.
//
// An assignment is one i8 per variable: 1 true, -1 false, 0 not yet.
// Index 0 is unused, so assign[v] is variable v.
//
// YOUR TASK: the value of a literal, unit propagation, and undoing a
// failed guess.
//
const std = @import("std");

const Lit = i32;
const Clause = []const Lit;

fn varOf(l: Lit) usize {
    return @abs(l);
}

const Stats = struct { decisions: u64 = 0, propagations: u64 = 0 };

/// The value of literal l: 1 true, -1 false, 0 not assigned yet.
fn value(assign: []const i8, l: Lit) i8 {
    const v = assign[varOf(l)];
    return ⟪if (l > 0) v else -v|||???⟫;
}

/// Assign every unit literal, again and again, until nothing changes.
/// Returns false on a conflict: a clause whose literals are all false.
fn propagate(f: []const Clause, assign: []i8, stats: *Stats) bool {
    var changed = true;
    while (changed) {
        changed = false;
        for (f) |c| {
            var open: usize = 0; // literals with no value yet
            var last: Lit = 0; //   the last of them
            var satisfied = false;
            for (c) |l| switch (value(assign, l)) {
                1 => {
                    satisfied = true;
                    break;
                },
                0 => {
                    open += 1;
                    last = l;
                },
                else => {},
            };
            if (satisfied) continue;
            if (⟪open == 0|||???⟫) return false;
            if (open == 1) {
                assign[varOf(last)] = ⟪if (last > 0) 1 else -1|||???⟫;
                stats.propagations += 1;
                changed = true;
            }
        }
    }
    return true;
}

fn dpll(alloc: std.mem.Allocator, f: []const Clause, assign: []i8, stats: *Stats) !bool {
    if (!propagate(f, assign, stats)) return false;
    // the first variable without a value; none left means every clause is true
    const v = for (assign[1..], 1..) |a, i| {
        if (a == 0) break i;
    } else return true;
    stats.decisions += 1;
    const before = try alloc.dupe(i8, assign);
    defer alloc.free(before);
    for ([_]i8{ 1, -1 }) |guess| {
        //⟪
        @memcpy(assign, before);
        //|||
        // ???: forget what the last try assigned
        //⟫
        assign[v] = guess;
        if (try dpll(alloc, f, assign, stats)) return true;
    }
    return false;
}

/// A model of f over variables 1..n (model[v] for variable v), or null if
/// f is unsatisfiable.
fn solve(alloc: std.mem.Allocator, n: usize, f: []const Clause, stats: *Stats) !?[]bool {
    const assign = try alloc.alloc(i8, n + 1);
    defer alloc.free(assign);
    @memset(assign, 0);
    if (!try dpll(alloc, f, assign, stats)) return null;
    const model = try alloc.alloc(bool, n + 1);
    for (assign, model) |a, *m| m.* = a == 1;
    return model;
}

const t = std.testing;

fn satisfies(f: []const Clause, model: []const bool) bool {
    for (f) |c| {
        const ok = for (c) |l| {
            if (model[varOf(l)] == (l > 0)) break true;
        } else false;
        if (!ok) return false;
    }
    return true;
}

/// The reference: try all 2^n assignments.
fn bruteForce(alloc: std.mem.Allocator, n: usize, f: []const Clause) !bool {
    const model = try alloc.alloc(bool, n + 1);
    defer alloc.free(model);
    var bits: u64 = 0;
    while (bits < @as(u64, 1) << @intCast(n)) : (bits += 1) {
        for (model[1..], 0..) |*m, i| m.* = (bits >> @intCast(i)) & 1 == 1;
        if (satisfies(f, model)) return true;
    }
    return false;
}

/// Pigeons into holes: n + 1 pigeons, n holes, each pigeon in some hole,
/// no two in the same one. Unsatisfiable, and famously hard to prove so.
fn pigeonhole(alloc: std.mem.Allocator, holes: usize) ![]const Clause {
    var f: std.ArrayList(Clause) = .empty;
    const pigeons = holes + 1;
    const x = struct {
        fn x(h: usize, p: usize, i: usize) Lit {
            return @intCast(p * h + i + 1);
        }
    }.x;
    for (0..pigeons) |p| {
        const c = try alloc.alloc(Lit, holes);
        for (c, 0..) |*l, i| l.* = x(holes, p, i);
        try f.append(alloc, c);
    }
    for (0..holes) |i| for (0..pigeons) |p| for (p + 1..pigeons) |q| {
        try f.append(alloc, try alloc.dupe(Lit, &.{ -x(holes, p, i), -x(holes, q, i) }));
    };
    return f.items;
}

test "the value of a literal" {
    const assign = [_]i8{ 0, 1, -1, 0 };
    try t.expectEqual(1, value(&assign, 1));
    try t.expectEqual(-1, value(&assign, -1));
    try t.expectEqual(-1, value(&assign, 2));
    try t.expectEqual(1, value(&assign, -2));
    try t.expectEqual(0, value(&assign, 3));
    try t.expectEqual(0, value(&assign, -3));
}

test "propagation alone: the example from the top, and a chain" {
    const a = t.allocator;
    var stats: Stats = .{};
    const m = (try solve(a, 3, &.{ &.{ 1, -2 }, &.{ 2, 3 }, &.{-1} }, &stats)).?;
    defer a.free(m);
    try t.expectEqualSlices(bool, &.{ false, false, true }, m[1..]);
    try t.expectEqual(0, stats.decisions); // nobody guessed
    try t.expectEqual(3, stats.propagations);
    // x1, x1 -> x2, x2 -> x3, ...: one unit, then a chain of them
    var chain: [21]Clause = undefined;
    var pairs: [19][2]Lit = undefined;
    chain[0] = &.{1};
    for (&pairs, 1..) |*p, i| {
        p.* = .{ -@as(Lit, @intCast(i)), @intCast(i + 1) };
        chain[i] = p;
    }
    stats = .{};
    const m2 = (try solve(a, 20, chain[0..20], &stats)).?;
    defer a.free(m2);
    for (m2[1..]) |b| try t.expect(b);
    try t.expectEqual(0, stats.decisions);
    try t.expectEqual(20, stats.propagations);
    // and a chain that ends in a contradiction is refuted without a guess
    chain[20] = &.{-20};
    stats = .{};
    try t.expectEqual(null, try solve(a, 20, &chain, &stats));
    try t.expectEqual(0, stats.decisions);
}

test "the corner cases" {
    const a = t.allocator;
    var stats: Stats = .{};
    const empty = (try solve(a, 0, &.{}, &stats)).?; // no clauses: true
    a.free(empty);
    try t.expectEqual(null, try solve(a, 1, &.{&.{}}, &stats)); // an empty clause: false
    try t.expectEqual(null, try solve(a, 1, &.{ &.{1}, &.{-1} }, &stats));
    const m = (try solve(a, 2, &.{ &.{ 1, -1 }, &.{ 2, 2 } }, &stats)).?; // a tautology, a repeat
    defer a.free(m);
    try t.expect(m[2]);
}

test "guessing: both branches, and undoing the first" {
    const a = t.allocator;
    var stats: Stats = .{};
    // x1 = true (the first guess) leads to a conflict through x2 and x3.
    // The second try must start clean, or x2's leftover value breaks it.
    const f = [_]Clause{ &.{ -1, 2 }, &.{ -1, 3 }, &.{ -2, -3 }, &.{ -2, 4 } };
    const m = (try solve(a, 4, &f, &stats)).?;
    defer a.free(m);
    try t.expect(satisfies(&f, m));
    try t.expect(!m[1]);
    try t.expect(stats.decisions >= 2);
    // xor chains need real search: x1 ^ x2 ^ x3 = 1 and x1 ^ x2 ^ x3 = 0
    const odd = [_]Clause{ &.{ 1, 2, 3 }, &.{ 1, -2, -3 }, &.{ -1, 2, -3 }, &.{ -1, -2, 3 } };
    const even = [_]Clause{ &.{ -1, -2, -3 }, &.{ -1, 2, 3 }, &.{ 1, -2, 3 }, &.{ 1, 2, -3 } };
    const m2 = (try solve(a, 3, &odd, &stats)).?;
    defer a.free(m2);
    try t.expect(satisfies(&odd, m2));
    try t.expectEqual(null, try solve(a, 3, &(odd ++ even), &stats));
}

test "pigeonhole: unsatisfiable, every size" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (1..5) |holes| {
        var stats: Stats = .{};
        try t.expectEqual(null, try solve(a, holes * (holes + 1), try pigeonhole(a, holes), &stats));
    }
    // and with one pigeon fewer it fits: drop pigeon 0's clause and its variables still exist
    const f = try pigeonhole(a, 4);
    var stats: Stats = .{};
    var fits: std.ArrayList(Clause) = .empty;
    for (f) |c| {
        if (c.len == 4 and c[0] == 1) continue; // "pigeon 0 is somewhere"
        try fits.append(a, c);
    }
    const m = (try solve(a, 20, fits.items, &stats)).?;
    try t.expect(satisfies(fits.items, m));
}

test "agrees with brute force on random 3-SAT" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(265);
    const rnd = prng.random();
    var sat: usize = 0;
    var unsat: usize = 0;
    for (0..400) |_| {
        const n = rnd.intRangeAtMost(usize, 1, 10);
        // about 4.3 clauses per variable: where random 3-SAT is hardest,
        // and about half the formulas are satisfiable
        const m = rnd.intRangeAtMost(usize, 1, n * 5);
        const f = try a.alloc(Clause, m);
        for (f) |*c| {
            const lits = try a.alloc(Lit, rnd.intRangeAtMost(usize, 1, 3));
            for (lits) |*l| {
                const v: Lit = @intCast(rnd.intRangeAtMost(usize, 1, n));
                l.* = if (rnd.boolean()) v else -v;
            }
            c.* = lits;
        }
        var stats: Stats = .{};
        const want = try bruteForce(a, n, f);
        const got = try solve(a, n, f, &stats);
        try t.expectEqual(want, got != null);
        if (got) |model| {
            try t.expect(satisfies(f, model));
            sat += 1;
        } else unsat += 1;
    }
    try t.expect(sat > 50 and unsat > 50); // both answers were really tested
}

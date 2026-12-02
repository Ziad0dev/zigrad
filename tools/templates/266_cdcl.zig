//
// ─── Exercise 266: learning from conflicts ────────────────────────────
//
// 265's DPLL proves small things. A compiler's questions are bigger: 267
// turns one 32-bit multiply into thousands of variables. Every solver
// that handles that, z3's SAT core included, is CDCL, "conflict-driven
// clause learning" (GRASP 1996, Chaff 2001, MiniSat 2003). Two ideas on
// top of DPLL make the difference.
//
// 1. WATCHED LITERALS. 265 rescans every clause after every assignment.
//    But a clause can only become unit or conflicting once all but one of
//    its literals are false, so it's enough to watch TWO literals that
//    aren't false yet. Only when a watched literal becomes false do we
//    look at the clause at all:
//
//      the other watch is true             nothing to do
//      some other literal isn't false      watch it instead
//      otherwise                           the other watch is unit; or,
//                                          if it's false too, a conflict
//
//    Each clause keeps its two watched literals in c[0] and c[1], and
//    watches[l] lists the clauses watching literal l. The beauty: going
//    back (undoing assignments) touches no watch at all. A watched
//    literal that becomes unassigned again is still "not false".
//
// 2. CLAUSE LEARNING. Every assignment on the TRAIL (the assignments in
//    order) has a decision LEVEL (how many guesses were active) and a
//    REASON (the clause that forced it, or none for a guess). At a
//    conflict, ask WHY: the conflicting clause is all false, and each of
//    its literals is false because of its reason clause. Resolving them,
//
//        (a OR b OR x)  and  (NOT x OR c)   give   (a OR b OR c)
//
//    walking the trail backwards, until exactly ONE literal of the
//    current level is left (the "first unique implication point", 1UIP),
//    gives a new clause that follows from the formula. Add it, and the
//    solver never makes that mistake again. Then jump back, not one level
//    but to the second-highest level in the learned clause: there it is
//    unit, so it assigns its UIP literal at once, and the guesses in
//    between, which had nothing to do with the conflict, are dropped.
//
// A worked example. Clauses {-1,2} {-1,3} {-2,-3,-4} {-2,-3,4}, and the
// solver guesses x1 at level 1. Propagation: x2 (reason {-1,2}), x3
// (reason {-1,3}), then x4 is forced by one of the last two clauses and
// the other is all false. Walk back from it: resolve on x4 with its
// reason, leaving {-2,-3}; two level-1 literals, keep going: x3's reason
// gives {-1,-2}, x2's gives {-1}. One literal of level 1 is left, so stop:
// learn {-1}, "x1 is false", jump to level 0 and assign it there.
//
// The rest is given: VSIDS (bump the activity of every variable in a
// conflict, pick the most active one next, from a heap), phase saving
// (guess a variable's last value again) and Luby restarts (start over
// now and then, keeping what was learned).
//
// YOUR TASK: in propagate(), the watch replacement and the unit/conflict
// case; in analyze(), the 1UIP walk and the jump level.
//
const std = @import("std");

//@export sat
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
                    if (⟪s.value(l) != -1|||???⟫) { // watch l instead of false_lit
                        c[1] = l;
                        c[k] = false_lit;
                        s.watches.items[litIndex(l)].append(s.alloc, ci) catch @panic("out of memory");
                        _ = ws.swapRemove(i);
                        continue :next;
                    }
                }
                // nothing to replace it with: c[0] is all that's left
                //⟪
                if (s.value(c[0]) == -1) return ci;
                s.enqueue(c[0], ci);
                //|||
                // ???: a conflict if c[0] is false too, else c[0] is forced
                //⟫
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
                if (⟪s.level.items[v] == s.decisionLevel()|||???⟫) {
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
            if (⟪open == 0|||???⟫) break; // p is the UIP
            c = s.clauses.items[s.reason.items[litVar(p)]];
        }
        learnt.items[0] = ⟪-p|||???⟫;
        // move the literal assigned last (the highest level) to learnt[1]
        var best: usize = 1;
        for (learnt.items[1..], 1..) |q, k| {
            s.seen.items[litVar(q)] = false;
            if (s.level.items[litVar(q)] > s.level.items[litVar(learnt.items[best])]) best = k;
        }
        const level: u32 = if (learnt.items.len == 1) 0 else blk: {
            std.mem.swap(Lit, &learnt.items[1], &learnt.items[best]);
            break :blk ⟪s.level.items[litVar(learnt.items[1])]|||???⟫;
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
//@end

const t = std.testing;

fn satisfies(f: []const []const Lit, model: []const bool) bool {
    for (f) |c| {
        const ok = for (c) |l| {
            if (model[litVar(l)] == (l > 0)) break true;
        } else false;
        if (!ok) return false;
    }
    return true;
}

/// Load f into a fresh solver with n variables.
fn load(alloc: std.mem.Allocator, n: usize, f: []const []const Lit) Solver {
    var s = Solver.init(alloc);
    for (0..n) |_| _ = s.newVar();
    for (f) |c| s.addClause(c);
    return s;
}

fn modelOf(alloc: std.mem.Allocator, s: *const Solver) ![]bool {
    const m = try alloc.alloc(bool, s.numVars() + 1);
    for (m, 0..) |*b, v| b.* = v > 0 and s.modelValue(@intCast(v));
    return m;
}

/// Every clause of 2+ literals is watched by exactly its c[0] and c[1].
fn checkWatches(s: *const Solver) !void {
    const count = try t.allocator.alloc(u8, s.clauses.items.len);
    defer t.allocator.free(count);
    @memset(count, 0);
    for (s.watches.items, 0..) |w, li| for (w.items) |ci| {
        const c = s.clauses.items[ci];
        try t.expect(litIndex(c[0]) == li or litIndex(c[1]) == li);
        count[ci] += 1;
    };
    for (count) |k| try t.expectEqual(2, k);
}

fn pigeonhole(alloc: std.mem.Allocator, holes: usize) ![]const []const Lit {
    var f: std.ArrayList([]const Lit) = .empty;
    const pigeons = holes + 1;
    for (0..pigeons) |p| {
        const c = try alloc.alloc(Lit, holes);
        for (c, 0..) |*l, i| l.* = @intCast(p * holes + i + 1);
        try f.append(alloc, c);
    }
    for (0..holes) |i| for (0..pigeons) |p| for (p + 1..pigeons) |q| {
        try f.append(alloc, try alloc.dupe(Lit, &.{ -@as(Lit, @intCast(p * holes + i + 1)), -@as(Lit, @intCast(q * holes + i + 1)) }));
    };
    return f.items;
}

test "the worked example: one conflict, learn NOT x1" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s = load(a, 4, &.{ &.{ -1, 2 }, &.{ -1, 3 }, &.{ -2, -3, -4 }, &.{ -2, -3, 4 } });
    // guess x1 by hand, as the comment does
    s.trail_lim.append(a, s.trail.items.len) catch unreachable;
    s.enqueue(1, no_reason);
    const conflict = s.propagate().?;
    try t.expectEqual(4, s.trail.items.len); // x1, then x2, x3, x4 forced
    try t.expectEqual(1, s.level.items[4]);
    try t.expectEqual(0, s.reason.items[2]); // x2 forced by clause 0, {-1,2}
    try t.expectEqual(1, s.reason.items[3]); // x3 by clause 1, {-1,3}
    try t.expectEqual(no_reason, s.reason.items[1]); // x1 was a guess
    const l = s.analyze(conflict);
    try t.expectEqualSlices(Lit, &.{-1}, l.clause);
    try t.expectEqual(0, l.level);
    for (s.seen.items) |b| try t.expect(!b); // analyze leaves no marks behind
    // and the whole solver agrees
    var s2 = load(a, 4, &.{ &.{ -1, 2 }, &.{ -1, 3 }, &.{ -2, -3, -4 }, &.{ -2, -3, 4 } });
    try t.expect(s2.solve());
    try t.expect(!s2.modelValue(1));
}

test "a learned clause that jumps back over unrelated guesses" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // x5 and x6 are guessed first and have nothing to do with the conflict;
    // x1 at level 3 conflicts together with x7 from level 1.
    var s = load(a, 7, &.{ &.{ -1, 2 }, &.{ -1, -7, 3 }, &.{ -2, -3, 4 }, &.{ -2, -3, -4 } });
    for ([_]Lit{ 7, 5, 1 }) |guess| {
        s.trail_lim.append(a, s.trail.items.len) catch unreachable;
        s.enqueue(guess, no_reason);
        if (guess != 1) try t.expectEqual(null, s.propagate());
    }
    const l = s.analyze(s.propagate().?);
    // resolving back to x1 leaves NOT x1 OR NOT x7: x7 is level 1, so jump there
    try t.expectEqual(2, l.clause.len);
    try t.expectEqual(-1, l.clause[0]);
    try t.expectEqual(-7, l.clause[1]);
    try t.expectEqual(1, l.level);
}

test "watches stay put, through search and backtracking" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s = load(a, 30, try pigeonhole(a, 5));
    try t.expect(!s.solve());
    try checkWatches(&s);
    try t.expect(s.stats.learned > 0 and s.stats.conflicts > 0);
    var s2 = load(a, 20, &.{});
    var prng = std.Random.DefaultPrng.init(2);
    for (0..80) |_| {
        var c: [4]Lit = undefined;
        for (&c) |*l| l.* = @as(Lit, @intCast(prng.random().intRangeAtMost(u32, 1, 20))) * (if (prng.random().boolean()) @as(Lit, 1) else -1);
        s2.addClause(&c);
    }
    _ = s2.solve();
    try checkWatches(&s2);
}

test "pigeonhole, bigger than 265 could do" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (1..7) |holes| {
        var s = load(a, holes * (holes + 1), try pigeonhole(a, holes));
        try t.expect(!s.solve());
    }
}

test "agrees with brute force, and everything it learns is true" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(266);
    const rnd = prng.random();
    var sat: usize = 0;
    var unsat: usize = 0;
    var learned: usize = 0; // conflicts: a learned clause each, units included
    var lc: usize = 0; //      learned clauses kept (2+ literals)
    for (0..400) |_| {
        // three literals per clause, about 4.3 clauses per variable: few
        // units, so the solver has to search (and conflict, and learn)
        const n = rnd.intRangeAtMost(usize, 3, 12);
        const f = try a.alloc([]const Lit, rnd.intRangeAtMost(usize, n * 3, n * 6));
        for (f) |*c| {
            const lits = try a.alloc(Lit, 3);
            for (lits) |*l| {
                const v: Lit = @intCast(rnd.intRangeAtMost(usize, 1, n));
                l.* = if (rnd.boolean()) v else -v;
            }
            c.* = lits;
        }
        var s = load(a, n, f);
        const first_learned = s.clauses.items.len;
        const got = s.solve();
        // brute force: is there a model? and does every model satisfy what was learned?
        var want = false;
        const model = try a.alloc(bool, n + 1);
        var bits: u64 = 0;
        while (bits < @as(u64, 1) << @intCast(n)) : (bits += 1) {
            for (model[1..], 0..) |*m, i| m.* = (bits >> @intCast(i)) & 1 == 1;
            if (!satisfies(f, model)) continue;
            want = true;
            try t.expect(satisfies(s.clauses.items[first_learned..], model));
            // learned units went straight onto the trail at level 0
            for (s.trail.items) |l| {
                if (s.level.items[litVar(l)] == 0) try t.expect(model[litVar(l)] == (l > 0));
            }
        }
        learned += s.stats.conflicts;
        lc += s.stats.learned;
        try t.expectEqual(want, got);
        if (got) {
            try t.expect(satisfies(f, try modelOf(a, &s)));
            sat += 1;
        } else unsat += 1;
    }
    try t.expect(sat > 50 and unsat > 50);
    // it conflicted and learned (554 and 196 times, with this seed), and
    // none of what it learned was wrong
    try t.expect(learned > 300 and lc > 100);
}

test "random 3-SAT with 150 variables, and solving again after adding clauses" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    var sat: usize = 0;
    for (0..20) |_| {
        const f = try a.alloc([]const Lit, 600); // 4 clauses per variable: usually satisfiable
        for (f) |*c| {
            const lits = try a.alloc(Lit, 3);
            for (lits) |*l| {
                const v: Lit = @intCast(rnd.intRangeAtMost(usize, 1, 150));
                l.* = if (rnd.boolean()) v else -v;
            }
            c.* = lits;
        }
        var s = load(a, 150, f);
        if (!s.solve()) continue;
        sat += 1;
        const m = try modelOf(a, &s);
        try t.expect(satisfies(f, m));
        // forbid this model: the next one must be a different one (or none)
        const block = try a.alloc(Lit, 150);
        for (block, 1..) |*l, v| l.* = if (m[v]) -@as(Lit, @intCast(v)) else @intCast(v);
        s.addClause(block);
        if (s.solve()) {
            const m2 = try modelOf(a, &s);
            try t.expect(satisfies(f, m2));
            try t.expect(!std.mem.eql(bool, m, m2));
        }
    }
    try t.expect(sat >= 10);
}

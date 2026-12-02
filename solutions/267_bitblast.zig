// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
//
// ─── Exercise 267: bit-blasting ───────────────────────────────────────
//
// A SAT solver knows booleans. A compiler's questions are about i32s:
// "is x * 2 always equal to x SHL 1?" Bit-blasting bridges the two. An
// i32 is 32 boolean variables, its bits, and every ALU op becomes a
// CIRCUIT of gates over those bits, the same circuit the hardware has
// (Part VII built them in Verilog: 209's adder, 217's ALU and shifter).
// Then each gate becomes a few clauses.
//
// One gate, o = a AND b, is three clauses (Tseitin's encoding, 1968):
//
//     o -> a          {-o, a}
//     o -> b          {-o, b}
//     a AND b -> o    {o, -a, -b}
//
// Together they say o <-> (a AND b), exactly: every assignment of a and b
// forces o, both ways. (One direction only, and the solver could set o
// "true" with a false, and "prove" anything.) XOR takes four clauses, OR
// is an AND with everything negated (De Morgan), and a whole adder is
// gates: bit i of a + b is a_i XOR b_i XOR carry_i, and the carry out is
// set when at least two of the three are.
//
// Two tricks keep circuits small. CONSTANT FOLDING: a gate with a
// constant input is often no gate at all (a AND false is false, a XOR
// true is NOT a), so x * 2, with the 2 folded in, is a shift and costs
// nothing. And HASH-CONSING (024 and 182, once more): asking for the
// same gate twice gives the same wire, so equal sub-circuits are shared.
// That's tinygrad's UOp idea, at the level of single bits.
//
// tinygrad does this through z3: its z3_bv in tinygrad/uop/validate.py
// bit-blasts AND, OR and XOR "through the narrowest BV that fits both
// sides" (a BV is z3's bit vector), because, as its comment says, "BV
// ops get exponentially slower with width". Everything else it leaves to
// z3's integer reasoning. We bit-blast everything, so we need the
// semantics down to the bit, and we have them: 183 defines the ALU ops on
// i32 exactly. Here they are for any width w, as circuits:
//
//   ADD, MUL     wrap around: keep the low w bits
//   SHL          by (y MOD w): only the low log2(w) bits of y count
//   CMPLT        signed: the sign bit decides first
//   DIV, MOD     floor division: divide the magnitudes (long division,
//                the way you learned it at school, in binary), then fix
//                the signs, then round toward -inf. x DIV 0 is -1, and
//                x MOD 0 is x, as in 183.
//
// For signed compare there's a neat trick. Flip the sign bit of both
// numbers and compare them unsigned: flipping maps -2^(w-1) .. 2^(w-1)-1
// onto 0 .. 2^w-1 in order.
//
// YOUR TASK: the three Tseitin clauses of AND, the full adder, a stage
// of the barrel shifter, signed less-than, and the floor correction of
// DIV.
//
const std = @import("std");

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

const t = std.testing;

/// 183's semantics at any width: compute exactly, keep the low w bits.
fn wrapTo(w: u16, v: i64) i64 {
    const shift: u6 = @intCast(64 - w);
    return (v << shift) >> shift;
}

fn reference(op: Op, w: u16, x: i64, y: i64) i64 {
    return switch (op) {
        .add => wrapTo(w, x +% y),
        .mul => wrapTo(w, x *% y),
        .xor => wrapTo(w, x ^ y),
        .shl => wrapTo(w, std.math.shl(i64, x, floorMod(y, w))),
        .div => wrapTo(w, floorDiv(x, y)),
        .mod => wrapTo(w, floorMod(x, y)),
        .max => @max(x, y),
        .cmplt => @intFromBool(x < y),
        .cmpne => @intFromBool(x != y),
        else => unreachable,
    };
}

const binary_ops = [_]Op{ .add, .mul, .xor, .shl, .div, .mod, .max, .cmplt, .cmpne };

/// Run op on x and y through the CLAUSES, not the folding: the inputs are
/// variables, pinned with unit clauses, and the solver works out the rest.
fn throughClauses(a: std.mem.Allocator, op: Op, w: u16, x: i64, y: i64) !i64 {
    var s = Solver.init(a);
    var c = Circuit.init(&s, a, w);
    const xv = c.variable();
    const yv = c.variable();
    const out = c.blastAlu(op, &.{ xv, yv });
    for (xv, c.constant(x)) |v, k| s.addClause(&.{if (k == c.tru) v else -v});
    for (yv, c.constant(y)) |v, k| s.addClause(&.{if (k == c.tru) v else -v});
    try t.expect(s.solve());
    try t.expectEqual(0, s.stats.decisions); // propagation alone computes a circuit
    return if (out.len == 1) @intFromBool(s.modelValue(out[0])) else c.valueOf(out);
}

/// The same with constant inputs: folding alone must give the answer.
fn byFolding(a: std.mem.Allocator, op: Op, w: u16, x: i64, y: i64) !i64 {
    var s = Solver.init(a);
    var c = Circuit.init(&s, a, w);
    const out = c.blastAlu(op, &.{ c.constant(x), c.constant(y) });
    for (out) |o| try t.expect(o == c.tru or o == c.fls()); // no gates were made
    try t.expectEqual(1, s.numVars());
    try t.expect(s.solve());
    return if (out.len == 1) @intFromBool(s.modelValue(out[0])) else c.valueOf(out);
}

test "each gate means exactly its truth table" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // every (x, y, o): satisfiable exactly when o = gate(x, y)
    for (0..3) |kind| for (0..8) |bits| {
        var s = Solver.init(a);
        var c = Circuit.init(&s, a, 1);
        const x = s.newVar();
        const y = s.newVar();
        const o = switch (kind) {
            0 => c.and_(x, y),
            1 => c.xor(x, y),
            else => c.or_(-x, y), // a negated input, and a negated output
        };
        const vx = bits & 1 == 1;
        const vy = bits & 2 == 2;
        const vo = bits & 4 == 4;
        s.addClause(&.{if (vx) x else -x});
        s.addClause(&.{if (vy) y else -y});
        s.addClause(&.{if (vo) o else -o});
        const want = switch (kind) {
            0 => vx and vy,
            1 => vx != vy,
            else => !vx or vy,
        };
        try t.expectEqual(vo == want, s.solve());
    };
}

test "folding and sharing" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s = Solver.init(a);
    var c = Circuit.init(&s, a, 8);
    const x = s.newVar();
    const y = s.newVar();
    try t.expectEqual(c.fls(), c.and_(x, c.fls()));
    try t.expectEqual(x, c.and_(x, c.tru));
    try t.expectEqual(c.fls(), c.and_(x, -x));
    try t.expectEqual(-x, c.xor(x, c.tru));
    try t.expectEqual(c.and_(x, y), c.and_(y, x)); // the same gate, not a copy
    try t.expectEqual(-c.xor(x, y), c.xor(-x, y));
    const v = c.variable();
    const before = s.numVars();
    // x * 2 and x SHL 1 fold to the very same wires: no gates at all
    try t.expectEqualSlices(Lit, c.shl(v, c.constant(1)), c.mul(v, c.constant(2)));
    try t.expectEqual(before, s.numVars());
}

test "every op, every pair of 4-bit numbers, through the clauses and by folding" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    for (binary_ops) |op| {
        var x: i64 = -8;
        while (x < 8) : (x += 1) {
            var y: i64 = -8;
            while (y < 8) : (y += 1) {
                _ = arena.reset(.retain_capacity);
                const want = reference(op, 4, x, y);
                try t.expectEqual(want, try throughClauses(arena.allocator(), op, 4, x, y));
                try t.expectEqual(want, try byFolding(arena.allocator(), op, 4, x, y));
            }
        }
    }
}

test "i32, exactly as 183 computes it" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(267);
    const rnd = prng.random();
    // the edges: wrapping, the most negative number, dividing by zero and
    // by -1, shifting by 31, 32 and -1, signs of DIV and MOD
    const edges = [_][2]i64{
        .{ 2147483647, 1 }, .{ -2147483648, -1 }, .{ -2147483648, 1 }, .{ 65536, 65536 },
        .{ 1, 31 },         .{ 1, 32 },           .{ 3, 33 },          .{ 1, -1 },
        .{ -7, 2 },         .{ 7, -2 },           .{ -7, -2 },         .{ 5, 0 },
        .{ -5, 0 },         .{ 0, 0 },
    };
    for (binary_ops) |op| for (0..28) |k| {
        _ = arena.reset(.retain_capacity);
        // the edges, then random numbers, big and small
        const x: i64 = if (k < edges.len) edges[k][0] else if (k % 2 == 0) rnd.int(i32) else rnd.intRangeAtMost(i32, -100, 100);
        const y: i64 = if (k < edges.len) edges[k][1] else if (k % 4 < 2) rnd.int(i32) else rnd.intRangeAtMost(i32, -40, 40);
        const want: i64 = @intFromFloat(execAlu(op, if (op == .cmplt or op == .cmpne) .bool else .i32, &.{ @floatFromInt(x), @floatFromInt(y) }));
        try t.expectEqual(want, try throughClauses(arena.allocator(), op, 32, x, y));
        try t.expectEqual(want, try byFolding(arena.allocator(), op, 32, x, y));
    };
}

test "the solver runs circuits backwards" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    {
        // x * 3 == 1 at 8 bits: the inverse of 3, mod 256
        var s = Solver.init(a);
        var c = Circuit.init(&s, a, 8);
        const x = c.variable();
        s.addClause(&.{c.eq(c.mul(x, c.constant(3)), c.constant(1))});
        try t.expect(s.solve());
        try t.expectEqual(-85, c.valueOf(x)); // 171 unsigned: 3 * 171 = 513 = 2 * 256 + 1
    }
    {
        // no square is 2 mod 256 (squares are 0 or 1 mod 4)
        var s = Solver.init(a);
        var c = Circuit.init(&s, a, 8);
        const x = c.variable();
        s.addClause(&.{c.eq(c.mul(x, x), c.constant(2))});
        try t.expect(!s.solve());
    }
    {
        // factor 143, with both factors in 2..15
        var s = Solver.init(a);
        var c = Circuit.init(&s, a, 8);
        const x = c.variable();
        const y = c.variable();
        s.addClause(&.{c.eq(c.mul(x, y), c.constant(143))});
        for ([_]Bits{ x, y }) |v| {
            s.addClause(&.{c.slt(c.constant(1), v)});
            s.addClause(&.{c.slt(v, c.constant(16))});
        }
        try t.expect(s.solve());
        try t.expectEqual(143, c.valueOf(x) * c.valueOf(y));
    }
    {
        // the one i32 with x + 1 < x, and then proof there is no other
        var s = Solver.init(a);
        var c = Circuit.init(&s, a, 32);
        const x = c.variable();
        s.addClause(&.{c.slt(c.add(x, c.constant(1)), x)});
        try t.expect(s.solve());
        try t.expectEqual(2147483647, c.valueOf(x));
        s.addClause(&.{-c.eq(x, c.constant(2147483647))});
        try t.expect(!s.solve());
    }
    {
        // x DIV y == -4 and x MOD y == 1 with |y| small: floor, not C's truncation
        var s = Solver.init(a);
        var c = Circuit.init(&s, a, 8);
        const x = c.variable();
        const y = c.variable();
        const qr = c.divmod(x, y);
        s.addClause(&.{c.eq(qr[0], c.constant(-4))});
        s.addClause(&.{c.eq(qr[1], c.constant(1))});
        s.addClause(&.{c.eq(y, c.constant(2))});
        try t.expect(s.solve());
        try t.expectEqual(-7, c.valueOf(x));
    }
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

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

//@export bitblast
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
            //⟪
            c.s.addClause(&.{ -o, a });
            c.s.addClause(&.{ -o, b });
            c.s.addClause(&.{ o, -a, -b });
            //|||
            // ???: o <-> (a AND b), as clauses
            //⟫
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
            //⟪
            o.* = c.xor(xy, carry);
            carry = c.or_(c.and_(x, y), c.and_(carry, xy));
            //|||
            // ???: the sum bit, and the next carry
            //⟫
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
                o.* = ⟪c.mux(b[k], shifted, cur[i])|||???⟫;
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
        //⟪
        fa[a.len - 1] = -a[a.len - 1];
        fb[b.len - 1] = -b[b.len - 1];
        //|||
        // ???: turn signed order into unsigned order
        //⟫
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
        const fix = ⟪c.and_(differ, -c.isZero(tr))|||???⟫;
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
//@end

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

//@include sat

//@include dtypes

//@include uop_core

//@include uop_rules

//@include alu

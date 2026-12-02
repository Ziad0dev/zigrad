//
// ─── Exercise 183: what the ALU ops compute ───────────────────────────
//
// A compiler is only right if it computes exactly what the spec says,
// down to the last bit. tinygrad defines every ALU op once, in Python, in
// tinygrad/uop/ops.py (python_alu and exec_alu). Its PYTHON device (043)
// and its constant folding both use that table, and every renderer has to
// agree with it. The parts that bite:
//
//   DIV, MOD     FLOOR division, like Python's // and %:
//                -7 DIV 2 = -4 and -7 MOD 2 = 1. C's / and % truncate
//                instead (-3 and -1); tinygrad calls those TRUNCDIV and
//                TRUNCMOD, and must turn one into the other when it renders
//                C (158). MOD is defined from DIV: x MOD y is
//                x - (x DIV y) * y. 10-411's spec says x DIV 0 is -1, so
//                x MOD 0 is x. (tinygrad's floordiv gives 0 instead, which
//                makes x MOD 0 x too.) In C both would be undefined.
//   SHL          on an i32 shifts by y MOD 32, so 1 SHL 33 is 2. That's
//                what x86's shift instruction does. (tinygrad shifts by y
//                itself.)
//   i32          wraps around: 2147483647 + 1 = -2147483648. Python ints
//                never overflow, so tinygrad computes the exact answer and
//                then keeps its low 32 bits (truncate in dtype.py, c_int32).
//   f32          every result is rounded to the nearest f32 (c_float), even
//                though Python computes in f64.
//   weakint,     not truncated or rounded at all: a weak value has no width
//   weakfloat    yet (181).
//   bool         stays 0 or 1: true + true is true (an OR), true * false is
//                false (an AND).
//   RECIP        1/x, where 1/0 is inf (and 1/-0.0 is -inf), never an error.
//   BITCAST      keeps the 32 bits and reads them as the other dtype:
//                bitcast 1.0 dtype=i32 is 1065353216 (0x3f800000), and
//                bitcast -2147483648 dtype=f32 is -0.0. C does it with a
//                memcpy or a union; a pointer cast breaks C's aliasing rules.
//   CMPLT, CMPNE give a bool. WHERE(c, a, b) is a if c, else b.
//   CAST         to an int truncates toward zero, like C; to bool is x != 0.
//
// 10-411 adds these by week. Week 1 has bool and i32 only, and its CAST is
// only between int and bool. Floats come in week 3 (the gist's revision of
// November 25, 2026): f32, RECIP ("there's no recip before floats") and
// BITCAST. tinygrad has them all at once, and so does this exercise.
//
// We keep every value as an f64. i32s and bools fit exactly, so one
// representation does for all of them, and the dtype says how to read it.
// Integer ops convert to i64 first, so nothing is lost on the way.
//
// YOUR TASK: floor division and modulo, the i32 wrap, f32 rounding, and
// BITCAST's two reinterpretations.
//
const std = @import("std");

//@export alu
/// Python's //, and -1 for a zero divisor, as 10-411 specifies it.
/// (tinygrad.helpers.floordiv says 0.)
fn floorDiv(x: i64, y: i64) i64 {
    if (y == 0) return -1;
    return ⟪@divFloor(x, y)|||???⟫;
}

/// Python's %, defined from floorDiv. (tinygrad.helpers.floormod)
fn floorMod(x: i64, y: i64) i64 {
    return ⟪x - floorDiv(x, y) * y|||???⟫;
}

/// Keep the low 32 bits, read as a signed number, like ctypes.c_int32.
fn wrapI32(x: i64) i64 {
    return ⟪@as(i32, @truncate(x))|||???⟫;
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
        .f32 => ⟪@as(f32, @floatCast(x))|||???⟫,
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
        ⟪@bitCast(@as(f32, @floatCast(x)))|||???⟫
    else
        @bitCast(@as(i32, @intCast(wrapI32(toInt(x)))));
    return if (to == .f32) ⟪@as(f32, @bitCast(bits))|||???⟫ else fromInt(@as(i32, @bitCast(bits)));
}
//@end

const t = std.testing;

test "floor division, not C's" {
    try t.expectEqual(-4, floorDiv(-7, 2));
    try t.expectEqual(1, floorMod(-7, 2));
    try t.expectEqual(-4, floorDiv(7, -2));
    try t.expectEqual(-1, floorMod(7, -2));
    try t.expectEqual(3, floorDiv(-7, -2));
    try t.expectEqual(-1, floorMod(-7, -2));
    try t.expectEqual(3, floorDiv(7, 2));
    try t.expectEqual(1, floorMod(7, 2));
    // the definition holds for every pair: x = (x DIV y) * y + x MOD y
    var x: i64 = -9;
    while (x <= 9) : (x += 1) {
        var y: i64 = -4;
        while (y <= 4) : (y += 1) {
            if (y == 0) continue;
            try t.expectEqual(x, floorDiv(x, y) * y + floorMod(x, y));
        }
    }
}

test "dividing by zero is -1, so x MOD 0 is x" {
    try t.expectEqual(-1, floorDiv(7, 0));
    try t.expectEqual(-1, floorDiv(-7, 0));
    try t.expectEqual(-7, floorMod(-7, 0));
    try t.expectEqual(7, floorMod(7, 0));
}

test "i32 wraps, weakint doesn't" {
    try t.expectEqual(-2147483648, execAlu(.add, .i32, &.{ 2147483647, 1 }));
    try t.expectEqual(2147483648, execAlu(.add, .weakint, &.{ 2147483647, 1 }));
    try t.expectEqual(0, execAlu(.mul, .i32, &.{ 65536, 65536 })); // 2^32
    try t.expectEqual(-2147483648, execAlu(.shl, .i32, &.{ 1, 31 }));
    try t.expectEqual(12, execAlu(.shl, .i32, &.{ 3, 2 }));
    try t.expectEqual(2, execAlu(.shl, .i32, &.{ 1, 33 })); // by 33 MOD 32
    try t.expectEqual(-2147483648, execAlu(.shl, .i32, &.{ 1, -1 })); // by 31
    // big products: exact, then wrapped (an f64 can't hold the exact one)
    try t.expectEqual(-1509707383, execAlu(.mul, .i32, &.{ 1234567891, 987654323 }));
    try t.expectEqual(5, execAlu(.xor, .i32, &.{ 6, 3 }));
    try t.expectEqual(-4, execAlu(.div, .i32, &.{ -7, 2 }));
    try t.expectEqual(1, execAlu(.mod, .i32, &.{ -7, 2 }));
}

test "f32 rounds every result, weakfloat doesn't" {
    const f: f32 = 0.1;
    const g: f32 = 0.2;
    try t.expectEqual(@as(f64, f + g), execAlu(.add, .f32, &.{ f, g }));
    // (Zig would add the literals 0.1 + 0.2 exactly, at compile time: use f64 variables)
    const a: f64 = 0.1;
    const b: f64 = 0.2;
    try t.expectEqual(a + b, execAlu(.add, .weakfloat, &.{ a, b }));
    try t.expect(execAlu(.add, .f32, &.{ 0.1, 0.2 }) != execAlu(.add, .weakfloat, &.{ 0.1, 0.2 }));
}

test "bools, comparisons, where, recip" {
    try t.expectEqual(1, execAlu(.add, .bool, &.{ 1, 1 })); // true OR true
    try t.expectEqual(0, execAlu(.mul, .bool, &.{ 1, 0 })); // true AND false
    try t.expectEqual(1, execAlu(.cmplt, .bool, &.{ -1, 0 }));
    try t.expectEqual(0, execAlu(.cmplt, .bool, &.{ 0, 0 }));
    try t.expectEqual(1, execAlu(.cmpne, .bool, &.{ 2, 3 }));
    try t.expectEqual(7, execAlu(.where, .i32, &.{ 1, 7, 9 }));
    try t.expectEqual(9, execAlu(.where, .i32, &.{ 0, 7, 9 }));
    try t.expectEqual(0.25, execAlu(.recip, .f32, &.{4}));
    try t.expectEqual(std.math.inf(f64), execAlu(.recip, .f32, &.{0}));
    try t.expectEqual(-std.math.inf(f64), execAlu(.recip, .f32, &.{-0.0}));
}

test "casts" {
    try t.expectEqual(-2, castValue(-2.7, .i32)); // toward zero, like C
    try t.expectEqual(2, castValue(2.7, .i32));
    try t.expectEqual(1, castValue(0.5, .bool));
    try t.expectEqual(0, castValue(0, .bool));
    try t.expectEqual(@as(f64, @as(f32, 0.1)), castValue(0.1, .f32));
    try t.expectEqual(-2147483648, castValue(2147483648, .i32)); // wraps
    // where C has no answer, we have one, rather than a crash
    try t.expectEqual(0, castValue(std.math.nan(f64), .i32));
    _ = castValue(std.math.inf(f64), .i32);
    _ = castValue(-1e300, .i32);
}

test "bitcasts keep the bits" {
    try t.expectEqual(1065353216, bitcastValue(1.0, .f32, .i32)); // 0x3f800000
    try t.expectEqual(-1073741824, bitcastValue(-2.0, .f32, .i32)); // 0xc0000000
    try t.expectEqual(1065353216, bitcastValue(1.0, .weakfloat, .i32)); // committed to f32
    try t.expectEqual(1.0, bitcastValue(1065353216, .i32, .f32));
    try t.expectEqual(1.0, bitcastValue(1065353216, .weakint, .f32));
    try t.expectEqual(std.math.inf(f64), bitcastValue(0x7f800000, .i32, .f32));
    const minus_zero = bitcastValue(-2147483648, .i32, .f32);
    try t.expect(minus_zero == 0 and std.math.signbit(minus_zero));
    try t.expectEqual(-2147483648, bitcastValue(-0.0, .f32, .i32));
    try t.expect(std.math.isNan(bitcastValue(-1, .i32, .f32))); // 0xffffffff is a NaN
    // the smallest f32 there is, a denormal: just the lowest bit
    try t.expectEqual(@as(f64, std.math.floatTrueMin(f32)), bitcastValue(1, .i32, .f32));
    // to its own type, nothing changes
    try t.expectEqual(7, bitcastValue(7, .i32, .i32));
    try t.expectEqual(0.5, bitcastValue(0.5, .f32, .f32));
    // there and back, for i32s that aren't NaN patterns
    var prng = std.Random.DefaultPrng.init(411);
    for (0..1000) |_| {
        const i: i64 = prng.random().int(i32);
        const f = bitcastValue(@floatFromInt(i), .i32, .f32);
        if (std.math.isNan(f)) continue;
        try t.expectEqual(@as(f64, @floatFromInt(i)), bitcastValue(f, .f32, .i32));
        try t.expectEqual(@as(f64, @as(f32, @bitCast(@as(i32, @intCast(i))))), f);
    }
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

//@include dtypes

//@include uop_core

//@include uop_rules

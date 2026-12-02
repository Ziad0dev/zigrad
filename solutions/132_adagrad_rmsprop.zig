// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
//
// ─── Exercise 132: Adagrad and RMSprop ─────────────────────────────────
//
// Adam (038) didn't come from nowhere. It combined momentum with two
// earlier ideas for giving every weight its own step size.
//
// Adagrad: divide each step by the square root of ALL the squared
// gradients so far:
//
//     G += g²
//     w -= lr * g / (sqrt(G) + ε)
//
// Weights with big, frequent gradients get small steps; rare features get
// big ones. But G only ever grows, so the steps shrink toward zero and
// eventually training stalls.
//
// RMSprop (proposed by Hinton in a Coursera lecture, never formally
// published!) fixes that by using a moving average instead of a sum, so
// it forgets old gradients:
//
//     v = ρ v + (1 - ρ) g²
//     w -= lr * g / (sqrt(v) + ε)
//
// Add momentum and bias correction and you have Adam.
//
// ε (1e-8 here) is not decoration. When the gradients so far are tiny,
// sqrt(G) is near 0 and the step would blow up; ε caps it. With g = 1e-8
// on the first step, sqrt(G) = ε exactly, and the step is lr / 2.
//
// YOUR TASK: write both steps.
//
const std = @import("std");

const Adagrad = struct {
    lr: f64,
    g2: f64 = 0,

    fn step(o: *Adagrad, w: *f64, g: f64) f64 {
        o.g2 += g * g;
        const delta = o.lr * g / (@sqrt(o.g2) + 1e-8);
        w.* -= delta;
        return delta;
    }
};

const RmsProp = struct {
    lr: f64,
    rho: f64 = 0.9,
    v: f64 = 0,

    fn step(o: *RmsProp, w: *f64, g: f64) f64 {
        o.v = o.rho * o.v + (1 - o.rho) * g * g;
        const delta = o.lr * g / (@sqrt(o.v) + 1e-8);
        w.* -= delta;
        return delta;
    }
};

test "Adagrad's steps keep shrinking, even with a steady gradient" {
    var o: Adagrad = .{ .lr = 0.1 };
    var w: f64 = 0;
    const first = o.step(&w, 1);
    var last: f64 = 0;
    for (0..99) |_| last = o.step(&w, 1);
    try std.testing.expectApproxEqAbs(0.1, first, 1e-6);
    try std.testing.expectApproxEqAbs(0.01, last, 1e-6); // 1/sqrt(100)
}

test "RMSprop's steps settle at lr" {
    var o: RmsProp = .{ .lr = 0.1 };
    var w: f64 = 0;
    var last: f64 = 0;
    for (0..200) |_| last = o.step(&w, 1);
    try std.testing.expectApproxEqAbs(0.1, last, 1e-4);
}

test "epsilon keeps a tiny gradient's step bounded" {
    var o: Adagrad = .{ .lr = 0.1 };
    var w: f64 = 0;
    // sqrt(G) = 1e-8 = ε: half of lr, not lr (and not infinity: note that
    // expectApproxEqRel would accept infinity, so this checks absolutely)
    try std.testing.expectApproxEqAbs(0.05, o.step(&w, 1e-8), 1e-12);
    var r: RmsProp = .{ .lr = 0.1, .rho = 0 };
    try std.testing.expectApproxEqAbs(0.05, r.step(&w, 1e-8), 1e-12);
    var z: Adagrad = .{ .lr = 0.1 };
    try std.testing.expectEqual(0, z.step(&w, 0)); // no gradient: no step, and no 0 / 0
}

test "both ignore the gradient's scale" {
    var small: RmsProp = .{ .lr = 0.1 };
    var big: RmsProp = .{ .lr = 0.1 };
    var a: f64 = 0;
    var b: f64 = 0;
    for (0..50) |_| {
        _ = small.step(&a, 0.001);
        _ = big.step(&b, 1000);
    }
    try std.testing.expectApproxEqRel(a, b, 1e-4);
    var small_ada: Adagrad = .{ .lr = 0.1 };
    var big_ada: Adagrad = .{ .lr = 0.1 };
    a = 0;
    b = 0;
    for (0..50) |_| {
        _ = small_ada.step(&a, 0.001);
        _ = big_ada.step(&b, 1000);
    }
    try std.testing.expectApproxEqRel(a, b, 1e-4);
}

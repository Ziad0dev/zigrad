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
//
// Bugs like to hide. x MOD 0 is x on both compilers, because MOD is
// defined from DIV and 0 times anything is 0. A program that shares no
// nodes costs the same counted either way. Bounds that wrap can still
// come out negative, so the file is rejected anyway. When x already
// lies in [0, d - 1], MOD gives x and the loose rule doesn't matter.
// A shift by less than 32 doesn't care about MOD 32. An argument that
// fits its limits passes with or without the check. Your test has to
// reach the case where the bug shows.
//
// YOUR TASK: write six tests, a name and a file each, one to catch each
// bug. Each must pass on the real compiler. The limits apply, so keep
// each file under 100 nodes.
//
const std = @import("std");

const Test = struct { name: []const u8, text: []const u8 };

//⟪
const div_zero_test: Test = .{ .name = "div_by_zero.uir", .text =
    \\%q = div 7 0
    \\%t = assert %q -1
};
//|||
const div_zero_test: Test = ???;
//⟫

//⟪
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
//|||
const cost_per_use_test: Test = ???;
//⟫

//⟪
const wrapped_bounds_test: Test = .{ .name = "rejected_square_wraps.uir", .text =
    \\%x = param [] [0 65536] slot=0 dtype=i32 addrspace=ALU
    \\%s = mul %x %x
    \\%v = index [7] %s
    \\%c = call %v 0
    \\%t = assert %c 7
};
//|||
const wrapped_bounds_test: Test = ???;
//⟫

//⟪
const loose_mod_test: Test = .{ .name = "mod_one_quotient.uir", .text =
    \\%x = param [] [5 8] slot=0 dtype=i32 addrspace=ALU
    \\%m = mod %x 5
    \\%v = index [10 20 30 40] %m
    \\%c = call %v 7
    \\%t = assert %c 30
};
//|||
const loose_mod_test: Test = ???;
//⟫

//⟪
const shl_no_mod_test: Test = .{ .name = "shl_by_33.uir", .text =
    \\%s = shl 1 33
    \\%t = assert %s 2
};
//|||
const shl_no_mod_test: Test = ???;
//⟫

//⟪
const unchecked_limits_test: Test = .{ .name = "rejected_argument_past_limit.uir", .text =
    \\%x = param [] [0 2] slot=0 dtype=i32 addrspace=ALU
    \\%y = add %x 1
    \\%c = call %y 5
    \\%t = assert %c 6
};
//|||
const unchecked_limits_test: Test = ???;
//⟫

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

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

//@include week_one

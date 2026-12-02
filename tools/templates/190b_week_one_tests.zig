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
//     trunc_div           DIV and MOD truncate toward zero, like C's /
//                         and %, instead of flooring
//     index_off_by_one    an index is checked against [0, n], not
//                         [0, n - 1]
//     scope_enters_calls  finding a CALL's PARAMs walks into the bodies of
//                         the CALLs inside it, and finds theirs too
//     count_repeats       the node limit counts every node the file asks
//                         for, so a literal used twice counts twice
//
// Bugs like to hide. x MOD 0 is x on both compilers, because MOD is
// defined from DIV and 0 times anything is 0. A program that shares no
// nodes costs the same counted either way. Bounds that wrap can still
// come out negative, so the file is rejected anyway. When x already
// lies in [0, d - 1], MOD gives x and the loose rule doesn't matter.
// A shift by less than 32 doesn't care about MOD 32. An argument that
// fits its limits passes with or without the check. Floor and truncation
// agree unless exactly one side is negative. A literal index past the end
// is caught anyway, when it runs: the off-by-one check only matters for a
// PARAM whose limits reach exactly n. A nested CALL whose PARAMs match the
// outer ones (same slot, same dtype) looks fine either way. And a file
// that never repeats a node has the same count both ways. Your test has
// to reach the case where the bug shows.
//
// That's ten bugs, so ten tests: one Monday's worth. Every one of them is
// a bug a real student compiler has. project/week1/tests has more, one
// file per edge case, and grade.sh runs any compiler over them.
//
// YOUR TASK: write ten tests, a name and a file each, one to catch each
// bug. Each must pass on the real compiler. The limits apply, so keep
// each file under 100 nodes (or exactly at it, for the last one).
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

//⟪
const trunc_div_test: Test = .{ .name = "div_floor_negative.uir", .text =
    \\%q = div -7 2
    \\%t = assert %q -4
};
//|||
const trunc_div_test: Test = ???;
//⟫

//⟪
const index_off_by_one_test: Test = .{ .name = "rejected_index_limit_one_past_end.uir", .text =
    \\%i = param [] [0 3] slot=0 dtype=i32 addrspace=ALU
    \\%v = index [10 20 30] %i
    \\%c = call %v 1
    \\%t = assert %c 20
};
//|||
const index_off_by_one_test: Test = ???;
//⟫

//⟪
const scope_enters_calls_test: Test = .{ .name = "nested_call_scopes.uir", .text =
    \\%b = param [] slot=0 dtype=bool addrspace=ALU
    \\%n = cast %b dtype=i32
    \\%inner = call %n true
    \\%x = param [] slot=0 dtype=i32 addrspace=ALU
    \\%s = add %x %inner
    \\%v = call %s 4
    \\%t = assert %v 5
};
//|||
const scope_enters_calls_test: Test = ???;
//⟫

//⟪
const count_repeats_test: Test = .{ .name = "repeated_literals.uir", .text =
    \\%s = [1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1]
    \\%u = [1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1]
    \\%v = index %s 49
    \\%t = assert %v 1
};
//|||
const count_repeats_test: Test = ???;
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
        .{ .trunc_div, "%q = div -8 2\n%t = assert %q -4" },
        .{ .index_off_by_one, "%v = index [10 20 30] 3\n%t = assert %v 30" },
        .{ .scope_enters_calls, "%x = param [] slot=0 dtype=i32 addrspace=ALU\n%d = add %x %x\n%y = add %x 1\n%i = call %d %y\n%v = call %i 4\n%t = assert %v 10" },
        .{ .count_repeats, "%s = add 1 2\n%t = assert %s 3" },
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

test "catch C's division" {
    try expectCatches(trunc_div_test, .trunc_div);
}

test "catch an index check off by one" {
    try expectCatches(index_off_by_one_test, .index_off_by_one);
}

test "catch a scope walk that enters CALLs" {
    try expectCatches(scope_enters_calls_test, .scope_enters_calls);
}

test "catch a node limit that counts repeats" {
    try expectCatches(count_repeats_test, .count_repeats);
}

test "ten tests, ten different files" {
    const all = [_]Test{ div_zero_test, cost_per_use_test, wrapped_bounds_test, loose_mod_test, shl_no_mod_test, unchecked_limits_test, trunc_div_test, index_off_by_one_test, scope_enters_calls_test, count_repeats_test };
    for (all, 0..) |a, i| {
        try std.testing.expect(std.mem.endsWith(u8, a.name, ".uir"));
        for (all[i + 1 ..]) |b| try std.testing.expect(!std.mem.eql(u8, a.name, b.name));
    }
}

test "every bug is caught by one of the ten, and the real compiler by none" {
    const all = [_]Test{ div_zero_test, cost_per_use_test, wrapped_bounds_test, loose_mod_test, shl_no_mod_test, unchecked_limits_test, trunc_div_test, index_off_by_one_test, scope_enters_calls_test, count_repeats_test };
    for (std.enums.values(Bug)) |bug| {
        var caught = false;
        for (all) |tst| {
            const got = try outcomeWith(tst.text, bug);
            if (bug == .none) try std.testing.expectEqual(expectedOutcome(tst.name), got);
            if (got != expectedOutcome(tst.name)) caught = true;
        }
        try std.testing.expect(caught == (bug != .none));
    }
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

//@include week_one

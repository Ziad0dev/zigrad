//
// ─── Exercise 282: the operating system, on your gates ────────────────
//
// Everything is in place. 237's kernel, the C one with processes, page
// tables, demand loading and a timer, was compiled by your compiler and
// has only ever run on the emulator. This exercise boots it on the
// Verilog machine of 280 and 281: the same image, byte for byte, in the
// same memory, with user programs linked on their own at 0x40000000 and
// left in memory the way 237's loader leaves them.
//
// Co-simulating a whole operating system step by step would print a
// line of state for every one of hundreds of thousands of instructions.
// So this check is coarser, and it is the one chip makers use for long
// runs: the two machines must take the SAME TRAPS, at the same step,
// for the same cause, with the same saved pc, and end with the same
// output and the same result. A kernel is nothing but its traps, so
// that leaves very little room to disagree unnoticed. (The bench prints
// a line only when the mode goes from user to kernel; 280's
// cosimMachine() without `trace` compares those.)
//
// One thing has to change first, and it is a lesson in itself. Booting
// 237's kernel to print one line takes 516 622 steps (counted on 233's
// Machine), and nearly all of them are libc's memset and memcpy (230),
// a byte at a time through C, zeroing and filling 4096-byte pages on
// every page fault: zeroing one page is 159 794 instructions. The emulator doesn't mind. A simulation of gates does: at a few
// hundred thousand cycles a second, so would a real processor, if not
// as much. So the kernel gets them in assembly, a word at a time when it
// can: 5 instructions per 4 bytes, 5 150 for a page, and the same boot
// takes 29 136 steps. (Real
// kernels go further: the widest stores the processor has, and a stock
// of pages zeroed while nothing else was running.)
//
// And because this is hardware, every step now has a price in clock
// cycles, which the emulator never knew. The bench stamps each trap with
// the cycle it happened at, and the cycle at which user mode came back.
// The difference is what the trap cost: the trap entry saving 17
// registers, the kernel's C, and the resume. Those numbers are why
// operating systems are designed the way they are. The tests print them
// for the three kinds of trap this kernel sees. On these gates (2 cycles
// an instruction, 3 a load, 19 a resume), measured by the tests below:
//
//     a system call (putchar)       461 cycles
//     a page fault, first touch    9299: mostly zeroing the page, even
//                                        a word at a time
//     a timer switch               1563: schedule(), and 237's flush of
//                                        all 8 TLB entries
//
// A page fault costing twenty system calls is the real proportion too,
// and it is why a program that touches memory it doesn't need is slow.
//
// YOUR TASK: memset's word loop, and what each trap cost, averaged by
// cause.
//
const std = @import("std");

/// memset's loop for whole words. r12 is where to store, r1 the byte
/// copied into all four lanes of a word, r2 how many bytes are left (a
/// multiple of 4). Until r2 is 0: store r1 at r12 and step r12 on by 4
/// (one instruction: post-indexed, 218), and take 4 off r2. Return with
/// `mov pc, lr` (or a conditional one) when it is done. Four or five
/// instructions; the label .Lset_words is the top of the loop.
//⟪
const memset_words =
    \\.Lset_words:
    \\        cmp   r2, #0
    \\        moveq pc, lr
    \\        str   r1, [r12], #4
    \\        sub   r2, r2, #4
    \\        b     .Lset_words
    \\
;
//|||
const memset_words = ???;
//⟫

/// memset(to, value, n) and memcpy(to, from, n) for the kernel, in
/// assembly: a word at a time when the addresses and the count are all
/// multiples of 4, else a byte at a time. Both return `to`.
const fast_memory_s =
    \\memset:
    \\        mov   r12, r0
    \\        and   r1, r1, #255
    \\        orr   r1, r1, r1, lsl #8
    \\        orr   r1, r1, r1, lsl #16     @ the byte, in all four lanes
    \\        orr   r3, r0, r2
    \\        tst   r3, #3
    \\        bne   .Lset_bytes
    \\
++ memset_words ++
    \\.Lset_bytes:
    \\        cmp   r2, #0
    \\        moveq pc, lr
    \\        strb  r1, [r12], #1
    \\        sub   r2, r2, #1
    \\        b     .Lset_bytes
    \\memcpy:
    \\        mov   r12, r0
    \\        orr   r3, r0, r1
    \\        orr   r3, r3, r2
    \\        tst   r3, #3
    \\        bne   .Lcopy_bytes
    \\.Lcopy_words:
    \\        cmp   r2, #0
    \\        moveq pc, lr
    \\        ldr   r3, [r1], #4
    \\        str   r3, [r12], #4
    \\        sub   r2, r2, #4
    \\        b     .Lcopy_words
    \\.Lcopy_bytes:
    \\        cmp   r2, #0
    \\        moveq pc, lr
    \\        ldrb  r3, [r1], #1
    \\        strb  r3, [r12], #1
    \\        sub   r2, r2, #1
    \\        b     .Lcopy_bytes
    \\
;

/// 230's libc, with its C memset and memcpy renamed out of the way.
const kernel_libc_c = blk: {
    @setEvalBranchQuota(1_000_000);
    const a = renamed(libc_c, "char *memset(", "char *memset_bytes(");
    break :blk renamed(a, "char *memcpy(", "char *memcpy_bytes(");
};

fn renamed(comptime text: []const u8, comptime from: []const u8, comptime to: []const u8) []const u8 {
    const at = std.mem.indexOf(u8, text, from).?;
    return text[0..at] ++ to ++ text[at + from.len ..];
}

/// What one trap cost: from the cycle the trap was taken to the cycle
/// user mode came back.
const TrapCost = struct { cause: u32, cycles: usize };

/// The machine's log (280): for each trap, its cause and the cycle it
/// was taken (`enter`), and the cycle of each return to user mode, in
/// order. The first return is the boot's: the kernel starting the first
/// process, after no trap at all. After that, return i + 1 belongs to
/// trap i. The last trap may have none (the machine stopped in the
/// kernel), and then it isn't counted. Returns one TrapCost per trap
/// that came back.
fn trapCosts(alloc: std.mem.Allocator, traps: []const TrapStamp, returns: []const usize) ![]TrapCost {
    var out: std.ArrayList(TrapCost) = .empty;
    errdefer out.deinit(alloc);
    //⟪
    for (traps, 0..) |t, i| {
        if (i + 1 >= returns.len) break;
        try out.append(alloc, .{ .cause = t.cause, .cycles = returns[i + 1] - t.enter });
    }
    //|||
    ???;
    //⟫
    return out.toOwnedSlice(alloc);
}

const Average = struct { count: usize, cycles: usize };

/// How many traps had this cause, and their average cost in cycles
/// (rounded down; 0 if there were none).
fn averageCost(costs: []const TrapCost, cause: u32) Average {
    var count: usize = 0;
    var total: usize = 0;
    //⟪
    for (costs) |c| {
        if (c.cause != cause) continue;
        count += 1;
        total += c.cycles;
    }
    //|||
    ???;
    //⟫
    return .{ .count = count, .cycles = if (count == 0) 0 else total / count };
}

/// 237's boot, for the gates: the kernel (with the fast memset and
/// memcpy) at 0, each program linked for
/// 0x40000000 and put at 0x20000 + 0x8000 * n, and the loader's table at
/// 0x1f000: the count, then (address, size) for each.
fn bootImages(alloc: std.mem.Allocator, programs: []const []const u8) ![]Placed {
    var placed: std.ArrayList(Placed) = .empty;
    const kernel = try buildProgram(alloc, &.{ vm_c, kernel_libc_c }, &.{ kernel_s, fast_memory_s }, 0);
    try std.testing.expect(kernel.len < 0xf000);
    try placed.append(alloc, .{ .addr = 0, .bytes = kernel });
    const table = try alloc.alloc(u8, 4 + 8 * programs.len);
    std.mem.writeInt(u32, table[0..4], @intCast(programs.len), .little);
    for (programs, 0..) |source, n| {
        const image = try buildProgramWith(alloc, user_start_s, &.{ source, user_lib_c }, &.{}, 0x40000000);
        try std.testing.expect(image.len <= 0x8000);
        const where: u32 = 0x20000 + 0x8000 * @as(u32, @intCast(n));
        try placed.append(alloc, .{ .addr = where, .bytes = image });
        std.mem.writeInt(u32, table[4 + 8 * n ..][0..4], where, .little);
        std.mem.writeInt(u32, table[8 + 8 * n ..][0..4], @intCast(image.len), .little);
    }
    try placed.append(alloc, .{ .addr = 0x1f000, .bytes = table });
    return placed.toOwnedSlice(alloc);
}

const ta = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;

const Booted = struct {
    run: MachineCosim,
    costs: []TrapCost,

    fn deinit(b: *Booted) void {
        b.run.deinit(ta);
        ta.free(b.costs);
    }
};

/// Boots the kernel with these programs on the Verilog machine with the
/// TLB, against 233's Machine(Tlb), comparing every trap.
fn bootOnGates(programs: []const []const u8) !Booted {
    var arena = std.heap.ArenaAllocator.init(ta);
    defer arena.deinit();
    const images = try bootImages(arena.allocator(), programs);
    var run = try cosimMachine(ta, Tlb, mmu_tlb, 0x80000, images, false, 5_000_000);
    errdefer run.deinit(ta);
    return .{ .run = run, .costs = try trapCosts(ta, run.trap_stamps, run.return_stamps) };
}

test "costs from stamps" {
    const traps = [_]TrapStamp{ .{ .cause = 1, .enter = 100 }, .{ .cause = 4, .enter = 300 }, .{ .cause = 1, .enter = 1000 }, .{ .cause = 2, .enter = 5000 } };
    const costs = try trapCosts(ta, &traps, &.{ 40, 150, 900, 1070 });
    defer ta.free(costs);
    try std.testing.expectEqualSlices(TrapCost, &.{ .{ .cause = 1, .cycles = 50 }, .{ .cause = 4, .cycles = 600 }, .{ .cause = 1, .cycles = 70 } }, costs);
    try expectEqual(Average{ .count = 2, .cycles = 60 }, averageCost(costs, 1));
    try expectEqual(Average{ .count = 1, .cycles = 600 }, averageCost(costs, 4));
    try expectEqual(Average{ .count = 0, .cycles = 0 }, averageCost(costs, 2)); // it never came back
    const odd = [_]TrapCost{ .{ .cause = 3, .cycles = 10 }, .{ .cause = 3, .cycles = 11 } };
    try expectEqual(Average{ .count = 2, .cycles = 10 }, averageCost(&odd, 3));
    const none = try trapCosts(ta, traps[0..1], &.{40});
    defer ta.free(none);
    try expectEqual(@as(usize, 0), none.len);
}

test "memset and memcpy, a word at a time when they can be" {
    const image = try buildProgram(ta, &.{
        \\char a[64];
        \\char b[64];
        \\int show() { for (int i = 0; i < 24; i++) { if (a[i]) putchar(a[i]); else putchar('.'); } putchar('\n'); return 0; }
        \\int main() {
        \\    memset(a, 'x', 16); show();               /* whole words */
        \\    memset(a + 1, 'y' + 256, 6); show();      /* not aligned; only the low byte counts */
        \\    memset(a + 8, 'z', 7); show();            /* aligned, but not a whole number of words */
        \\    memset(a, 0, 0); show();                  /* nothing */
        \\    for (int i = 0; i < 64; i++) b[i] = 'A' + i % 26;
        \\    memcpy(a, b, 12); show();
        \\    memcpy(a + 13, b + 2, 5); show();
        \\    if (memset(a, 0, 4) != a || memcpy(a, b, 4) != a) return 1;
        \\    return 0;
        \\}
        ,
        kernel_libc_c,
    }, &.{fast_memory_s}, 0);
    defer ta.free(image);
    const out = try runImage(ta, image, "");
    defer ta.free(out.output);
    try expectEqual(@as(u32, 0), out.result);
    try expectEqualStrings(
        \\xxxxxxxxxxxxxxxx........
        \\xyyyyyyxxxxxxxxx........
        \\xyyyyyyxzzzzzzzx........
        \\xyyyyyyxzzzzzzzx........
        \\ABCDEFGHIJKLzzzx........
        \\ABCDEFGHIJKLzCDEFG......
        \\
    , out.output);
}

test "zeroing a page: the price of a byte at a time" {
    var steps: [2]usize = undefined;
    for ([_]bool{ false, true }, 0..) |fast, n| {
        const image = try buildProgram(ta, &.{ "char page[4096];\nint main() { memset(page, 0, 4096); return 0; }\n", if (fast) kernel_libc_c else libc_c }, if (fast) &.{fast_memory_s} else &.{}, 0);
        defer ta.free(image);
        var board = try Board.init(ta, 0x10000);
        defer board.deinit();
        board.load(0, image);
        var cpu: Cpu = .{};
        var count: usize = 0;
        while (cpu.step(&board) == .ok) count += 1;
        steps[n] = count;
    }
    std.debug.print("\n  zeroing 4096 bytes: {d} instructions in C, {d} in assembly\n", .{ steps[0], steps[1] });
    try expect(steps[1] < 5200); // five instructions a word, and a few to start
    try expect(steps[0] > 20 * steps[1]);
}

test "hello, from the kernel, on the gates" {
    var b = try bootOnGates(&.{
        \\int main() { puts("hello from 0x"); print_int((int)&main >> 28); puts("0000000\n"); return 0; }
    });
    defer b.deinit();
    try expectEqualStrings("hello from 0x40000000\n", b.run.output);
    // the kernel stops with its count of page faults: code, data, stack
    try expect(b.run.result.? >= 2 and b.run.result.? <= 6);
    const calls = averageCost(b.costs, 1);
    const faults = averageCost(b.costs, 4);
    try expectEqual(@as(usize, 22), calls.count); // 22 characters; exit never returns
    try expectEqual(@as(usize, b.run.result.?), faults.count);
    std.debug.print("\n  {d} steps in {d} cycles; a system call {d} cycles, a page fault {d}\n", .{ b.run.steps, b.run.cycles, calls.cycles, faults.cycles });
    // a page fault zeroes a page, even a word at a time: many system calls
    try expect(faults.cycles > 10 * calls.cycles);
}

const counter_c =
    \\int count;
    \\int main() {
    \\    for (int i = 0; i < 3; i++) {
    \\        count++;
    \\        putchar('0' + syscall(5)); putchar(':'); putchar('0' + count); putchar(' ');
    \\        syscall(4);
    \\    }
    \\    return 0;
    \\}
;

test "the same program twice: the same addresses, different memory" {
    var b = try bootOnGates(&.{
        \\int main() { syscall(6, 1); syscall(6, 1); return 0; }
        ,
        counter_c,
    });
    defer b.deinit();
    try expectEqualStrings("1:1 2:1 1:2 2:2 1:3 2:3 ", b.run.output);
}

test "preempted by the timer, switched, flushed, and still right" {
    // Two copies of a program that never asks for anything until it has
    // an answer. Only the timer can switch between them.
    var b = try bootOnGates(&.{
        \\int main() { syscall(6, 1); syscall(6, 1); return 0; }
        ,
        \\int data[120];
        \\int main() {
        \\    int me = syscall(5);
        \\    for (int round = 0; round < 2; round++) {
        \\        for (int i = 0; i < 120; i++) data[i] = i * me;
        \\        int sum = 0;
        \\        for (int i = 0; i < 120; i++) sum += data[i];
        \\        putchar('a' + (sum == 7140 * me));
        \\    }
        \\    return 0;
        \\}
    });
    defer b.deinit();
    try expectEqualStrings("bbbb", b.run.output);
    const ticks = averageCost(b.costs, 2);
    const calls = averageCost(b.costs, 1);
    std.debug.print("\n  {d} steps in {d} cycles; {d} timer switches of {d} cycles, system calls {d}\n", .{ b.run.steps, b.run.cycles, ticks.count, ticks.cycles, calls.cycles });
    try expect(ticks.count >= 4); // they really were interleaved by the timer
    // schedule() and 237's flush of all 8 TLB entries: a switch costs
    // more than twice a plain system call (putchar: about 460 cycles)
    try expect(ticks.cycles > 1000);
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

//@include verilog_sim
//@include arm_enc
//@include arm_alu
//@include arm_asm_line
//@include arm_asm
//@include arm_emu
//@include v_datapath
//@include machine
//@include tlb
//@include v_machine
//@include v_tlb
//@include kernel_asm
//@include c_lex
//@include c_expr
//@include c_parse
//@include c_gen
//@include c_lower
//@include linker
//@include libc
//@include vm_kernel

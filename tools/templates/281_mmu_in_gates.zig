//
// ─── Exercise 281: the TLB, wired in ──────────────────────────────────
//
// 234 built the TLB's lookup in gates and then put it down: "wiring it
// between 221's processor and its bus is left for a rainy day". It is
// raining. 280's machine already sends every user address through a
// module called `mmu`, and asks it two questions: where does this
// address really go (`paddr`), and is it allowed (`fault`)? 280 plugged
// in a guard. This exercise plugs in the TLB, and the processor doesn't
// change at all. That is what an interface is for.
//
// One TLB serves both kinds of access. In FETCH the processor asks about
// pc; in EXEC, for a load or store, about the data address. They are
// never in the same cycle, so one lookup will do. A pipelined processor
// fetches one instruction while it loads for another, in the same cycle,
// and so has two: an instruction TLB and a data TLB. (The ARM9 had a
// 64-entry one of each.)
//
// The module also owns three system registers, 234's:
//
//     +0x40 index     which entry the next write to +0x44 fills
//     +0x48 physical  the physical page, as an address
//     +0x44 virtual   the virtual page; bit 0 valid, bit 1 writable.
//                     Writing this one fills the entry.
//
// The processor hands it every kernel store to a system register it
// doesn't know (`reg_we`, with the offset and the value), and asks it
// whether it knows one (`reg_known`) before letting the kernel read or
// write it. Index and physical can be read back; the virtual side can't
// (234's readReg doesn't know it).
//
// One detail matters for co-simulation. If two valid entries hold the
// same virtual page, which one answers? 234's Zig walks the entries in
// order and takes the FIRST that matches. Its Verilog let the last one
// win, and its test made sure that never mattered. Here it can: a kernel
// with a bug, or a test that wants to find one, may well map a page
// twice, and gates and model must still agree. So the loop runs from
// entry 7 down to entry 0: the last assignment wins, and the last one
// made is entry 0's. A *priority encoder*, in one `for`.
//
// The tests are 234's, now on gates, each step compared with 233's
// Machine(Tlb): a program that thinks it is at 0x40000000, pages mapped
// the moment they are touched, what user code can no longer reach, and
// random programs that touch more pages than the TLB has entries.
//
// YOUR TASK: the lookup, the fault, and the registers.
//
const std = @import("std");

//@export v_tlb
/// Inside the lookup's loop, for entries[i] (42 bits, as in 234:
/// [41] valid, [40] writable, [39:20] virtual page, [19:0] physical
/// page): if it is valid and its virtual page is vaddr's (vaddr[31:12]),
/// it is a hit: set `hit`, `writable` from the entry, and `paddr` to the
/// entry's physical page followed by vaddr's low 12 bits.
//⟪
const tlb_lookup =
    \\      if (entries[i][41] && entries[i][39:20] == vaddr[31:12]) begin
    \\        hit = 1;
    \\        writable = entries[i][40];
    \\        paddr = {entries[i][19:0], vaddr[11:0]};
    \\      end
;
//|||
const tlb_lookup = ???;
//⟫

/// When may this access not go ahead? When no entry has the page, or
/// when it is a `write` to a page that isn't `writable`.
const tlb_fault = ⟪"!hit || (write && !writable)"|||???⟫;

/// Inside the clocked block, when `reg_we`: the register at `reg_off`
/// takes `reg_wdata`. 0x40: index (only its low 3 bits). 0x48: physical.
/// 0x44: fills entries[index] with valid (bit 0 of the value), writable
/// (bit 1), the virtual page (bits 31..12), and the physical page from
/// the `physical` register (its bits 31..12).
//⟪
const tlb_registers =
    \\      case (reg_off)
    \\        12'h040: index <= reg_wdata[2:0];
    \\        12'h048: physical <= reg_wdata;
    \\        12'h044: entries[index] <= {reg_wdata[0], reg_wdata[1], reg_wdata[31:12], physical[31:12]};
    \\        default: ;
    \\      endcase
;
//|||
const tlb_registers = ???;
//⟫

const mmu_tlb =
    \\module mmu(
    \\  input clk, input user, input [31:0] vaddr, input write,
    \\  input reg_we, input [11:0] reg_off, input [31:0] reg_wdata,
    \\  output [31:0] reg_rdata, output reg_known,
    \\  output reg [31:0] paddr, output fault
    \\);
    \\  reg [41:0] entries [0:7];
    \\  reg [2:0] index;
    \\  reg [31:0] physical;
    \\  reg hit, writable;
    \\  integer i, k;
    \\  initial begin
    \\    for (k = 0; k < 8; k = k + 1) entries[k] = 0;
    \\    index = 0;
    \\    physical = 0;
    \\  end
    \\  always @(posedge clk) if (reg_we) begin
    \\
++ tlb_registers ++
    \\
    \\  end
    \\  // reading: index and physical; writing: those and the entry
    \\  assign reg_rdata = (reg_off == 12'h040) ? {29'b0, index} : physical;
    \\  assign reg_known = (reg_off == 12'h040) || (reg_off == 12'h048) || (write && reg_off == 12'h044);
    \\  // all eight at once; the lowest-numbered hit wins
    \\  always @* begin
    \\    hit = 0;
    \\    writable = 0;
    \\    paddr = 0;
    \\    for (i = 7; i >= 0; i = i - 1) begin
    \\
++ tlb_lookup ++
    \\
    \\    end
    \\  end
    \\  assign fault =
++ " " ++ tlb_fault ++ ";\n" ++
    \\endmodule
    \\
;
//@end

const ta = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

/// 234's set-up: `kernel` at 0, and `user`, assembled to run at virtual
/// 0x40000000, placed at physical 0x3000. Co-simulated step by step.
fn gatesWithTlb(kernel: []const u8, user: []const u8) !MachineCosim {
    var line_no: usize = 0;
    var k = assemble(ta, kernel, 0, &line_no) catch |err| {
        std.debug.print("the kernel: line {d}: {s}\n", .{ line_no, @errorName(err) });
        return err;
    };
    defer k.deinit(ta);
    var u = assemble(ta, user, 0x40000000, &line_no) catch |err| {
        std.debug.print("the user program: line {d}: {s}\n", .{ line_no, @errorName(err) });
        return err;
    };
    defer u.deinit(ta);
    try expect(k.code.len <= 0x2000);
    try expect(u.code.len <= 0x1000); // the one page entry 0 maps
    return cosimMachine(ta, Tlb, mmu_tlb, 0x20000, &.{ .{ .addr = 0, .bytes = k.code }, .{ .addr = 0x3000, .bytes = u.code } }, true, 300_000);
}

// Maps the user's code page (entry 0, read-only) and starts it at
// 0x40000000 with its sp at 0x80000000.
const kernel_setup =
    \\        mov   sp, #0x2000
    \\        mov   r12, #0x20000000
    \\        ldr   r0, =handler
    \\        str   r0, [r12]
    \\        mov   r0, #0
    \\        str   r0, [r12, #0x40]        @ entry 0:
    \\        mov   r0, #0x3000
    \\        str   r0, [r12, #0x48]        @   physical 0x3000
    \\        mov   r0, #0x40000000
    \\        orr   r0, r0, #1
    \\        str   r0, [r12, #0x44]        @   is virtual 0x40000000, read-only
    \\        mov   r0, #0x40000000
    \\        str   r0, [r12, #0x08]
    \\        mov   r0, #1
    \\        str   r0, [r12, #0x0c]
    \\        mov   r0, #0x80000000
    \\        str   r0, [r12, #0x10]
    \\        mov   r9, #0
    \\        str   r0, [r12, #0x18]
    \\
;

// 234's handler: the page of fault_addr becomes physical page 8, 9, ...
// in entry 1, 2, ... 7, 1, ... A system call stops, with r0. It uses
// r9 to r12, which the user programs leave alone.
const demand_handler =
    \\handler:
    \\        mov   r12, #0x20000000
    \\        ldr   r11, [r12, #0x04]
    \\        cmp   r11, #4
    \\        swine 0
    \\        add   r11, r9, #8
    \\        and   r11, r11, #15           @ physical pages 8 to 15, then round again
    \\        add   r11, r11, #8
    \\        mov   r11, r11, lsl #12
    \\        str   r11, [r12, #0x48]
    \\        mov   r10, r9
    \\.Lmod:  cmp   r10, #7
    \\        subge r10, r10, #7
    \\        bge   .Lmod
    \\        add   r10, r10, #1
    \\        str   r10, [r12, #0x40]
    \\        ldr   r10, [r12, #0x40]       @ (index reads back)
    \\        ldr   r11, [r12, #0x14]
    \\        mov   r11, r11, lsr #12
    \\        mov   r11, r11, lsl #12
    \\        orr   r11, r11, #3
    \\        str   r11, [r12, #0x44]
    \\        add   r9, r9, #1
    \\        str   r12, [r12, #0x18]
    \\
;

test "a program at 0x40000000 that is really at 0x3000" {
    var run = try gatesWithTlb(kernel_setup ++
        \\handler:
        \\        swi   0
    ,
        \\        ldr   r0, value
        \\        add   r0, r0, pc, lsr #28
        \\        swi   0
        \\value:  .word 1000
    );
    defer run.deinit(ta);
    try expectEqual(@as(?u32, 1004), run.result);
}

test "pages on demand" {
    var run = try gatesWithTlb(kernel_setup ++ demand_handler,
        \\        mov   r0, #42
        \\        str   r0, [sp, #-4]!
        \\        mov   r1, #0x50000000
        \\        mov   r2, #7
        \\        str   r2, [r1, #0x10]
        \\        strb  r2, [r1, #0x17]
        \\        ldr   r3, [sp], #4
        \\        ldr   r4, [r1, #0x14]
        \\        add   r0, r3, r4, lsr #24
        \\        add   r0, r0, r9, lsl #8
        \\        swi   0
    );
    defer run.deinit(ta);
    try expectEqual(@as(?u32, 42 + 7 + (2 << 8)), run.result);
}

test "what user code can't reach" {
    // its own code, for writing; and the UART, the kernel, the system
    // registers and the code's physical address, for anything
    var code = try gatesWithTlb(kernel_setup ++
        \\handler:
        \\        mov   r12, #0x20000000
        \\        ldr   r0, [r12, #0x14]
        \\        swi   0
    ,
        \\        mov   r1, #0x40000000
        \\        ldr   r2, [r1, #8]            @ reading it is fine
        \\        str   r2, [r1, #8]
        \\        swi   0
    );
    defer code.deinit(ta);
    try expectEqual(@as(?u32, 0x40000008), code.result);
    inline for (.{ "0x10000000", "0x0", "0x20000000", "0x3000" }) |target| {
        var run = try gatesWithTlb(kernel_setup ++
            \\handler:
            \\        mov   r12, #0x20000000
            \\        ldr   r0, [r12, #0x14]
            \\        ldr   r1, [r12, #0x04]
            \\        add   r0, r0, r1
            \\        swi   0
        , "        ldr   r1, =" ++ target ++ "\n        ldr   r0, [r1]\n        mov   r0, #99\n        swi   0\n");
        defer run.deinit(ta);
        try expectEqual(@as(?u32, try std.fmt.parseInt(u32, target, 0) + 4), run.result);
    }
}

test "running off the mapped page faults on the fetch" {
    var run = try gatesWithTlb(kernel_setup ++
        \\handler:
        \\        mov   r12, #0x20000000
        \\        ldr   r0, [r12, #0x14]        @ fault_addr: the first word of the next page
        \\        ldr   r1, [r12, #0x08]
        \\        eor   r0, r0, r1              @ saved_pc: the same; 0 if they agree
        \\        ldr   r1, [r12, #0x04]
        \\        add   r0, r0, r1
        \\        swi   0
    ,
        \\        mov   r0, #0x40000000
        \\        add   r0, r0, #0xff0
        \\        mov   pc, r0                  @ near the end of the page...
        \\        .space 0xfe4
        \\        mov   r0, #1                  @ 0x40000ff0
        \\        mov   r0, #2
        \\        mov   r0, #3
        \\        mov   r0, #4                  @ ...and over the edge into nothing
    );
    defer run.deinit(ta);
    try expectEqual(@as(?u32, 4), run.result);
}

test "a page mapped twice: the first entry decides" {
    // entry 0 maps the code page read-only; entry 5 maps it again,
    // writable. A store must still fault: entry 0 answers first.
    var run = try gatesWithTlb(kernel_setup ++
        \\handler:
        \\        mov   r12, #0x20000000
        \\        ldr   r11, [r12, #0x04]
        \\        cmp   r11, #1
        \\        moveq r0, #55
        \\        swieq 0                       @ the system call: stop with 55
        \\        add   r9, r9, #1
        \\        cmp   r9, #1
        \\        movne r0, r9
        \\        swine 0                       @ a second fault: stop with 2
        \\        mov   r11, #5                 @ the first: map the page again, writable
        \\        str   r11, [r12, #0x40]
        \\        mov   r11, #0x3000
        \\        str   r11, [r12, #0x48]
        \\        mov   r11, #0x40000000
        \\        orr   r11, r11, #3
        \\        str   r11, [r12, #0x44]
        \\        str   r12, [r12, #0x18]
    ,
        \\        mov   r1, #0x40000000
        \\        str   r1, [r1, #0x40]         @ faults twice: entry 0 still says no
        \\        swi   0
    );
    defer run.deinit(ta);
    try expectEqual(@as(?u32, 2), run.result);
}

/// A user program that touches random places in 16 pages from
/// 0x50000000, with words and bytes, loads and stores, from the stack
/// too. 7 TLB entries go round for them, so it misses all the time.
fn randomPagesProgram(seed: u64, count: usize) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    var out: std.Io.Writer.Allocating = .init(ta);
    errdefer out.deinit();
    try out.writer.writeAll("        mov   r1, #0x50000000\n        mov   r0, #0\n");
    for (0..count) |n| {
        const page = rand.uintLessThan(u32, 16);
        const byte = rand.uintLessThan(u8, 4) == 0;
        const off = if (byte) rand.uintLessThan(u32, 4096) else 4 * rand.uintLessThan(u32, 1024);
        try out.writer.print("        ldr   r2, =0x{x}\n", .{page << 12 | off});
        const b = if (byte) "b" else "";
        switch (rand.uintLessThan(u8, 5)) {
            0, 1 => try out.writer.print("        add   r3, r0, #{d}\n        str{s}  r3, [r1, r2]\n", .{ n % 256, b }),
            2, 3 => try out.writer.print("        ldr{s}  r3, [r1, r2]\n        add   r0, r0, r3\n", .{b}),
            else => try out.writer.print("        str   r0, [sp, #-{d}]\n        ldr   r4, [sp, #-{d}]\n        eor   r0, r0, r4, ror #3\n", .{ 4 * rand.uintLessThan(u32, 512) + 4, 4 * rand.uintLessThan(u32, 512) + 4 }),
        }
    }
    try out.writer.writeAll("        swi   0\n");
    return out.toOwnedSlice();
}

test "random pages, more than the TLB holds, four times" {
    for (0..4) |seed| {
        const user = try randomPagesProgram(281 + seed, 150);
        defer ta.free(user);
        var run = try gatesWithTlb(kernel_setup ++ demand_handler, user);
        defer run.deinit(ta);
        try expect(run.traps > 40); // it really did miss, over and over
    }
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

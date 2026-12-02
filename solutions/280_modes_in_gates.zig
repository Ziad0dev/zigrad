// Reference solution. Try the exercise in exercises/ first:
// struggling a bit is how this stuff sticks.
//
// ─── Exercise 280: kernel mode, in gates ──────────────────────────────
//
// Part IX: joining the machine. Part VII left two seams on purpose. Its
// operating system (233 to 240) runs on the emulator, because the
// processor it needs, one with a kernel mode, traps and a TLB, was only
// ever built in Zig. And its file system, network stack and browser are
// Zig on your own machine. This part closes both seams. First the
// processor: 233's privileged half, in Verilog, next to 221's datapath.
//
// It is less than it sounds. 233 needed three favours from the hardware,
// and each is a handful of flip-flops and one `if`:
//
//   A MODE BIT     one flip-flop, `user`. In user mode, every address
//                  goes through a box called `mmu` before it reaches the
//                  bus; the box can say no. (Here the box only guards the
//                  system registers, like 233's GuardOnly. 281 swaps in
//                  234's TLB, the way Machine(Mmu) takes a type.)
//   A TRAP         one clock edge that saves what is about to be
//                  overwritten and jumps to `vector`. All of it happens at
//                  ONE edge, as nonblocking assignments (211): there is no
//                  moment at which user code runs with kernel rights.
//   A WAY BACK     the same, in reverse, when the kernel writes the
//                  `return` register.
//
// THE STACK POINTER is the one register both modes need at once: a trap
// must not trust the user's sp. Real ARM *banks* it: each of its modes
// has its own r13 and r14 (and a saved copy of the flags, the SPSR), and
// the mode bits pick which copy the instruction sees. We keep 221's
// register file of 15 and bank by swapping: r[13] is always the sp of
// the mode we are in, `other_sp` the other one's, and a mode change
// swaps them. In gates that is two 32-bit registers trading values on
// one edge, which nonblocking assignments make trivial:
//
//     r[13] <= other_sp;  other_sp <= r[13];       // both read the OLD values
//
// THE SYSTEM REGISTERS (233's list, at 0x20000000) live inside the
// processor, not on the bus. A load or store in kernel mode whose address
// is in that page goes to them instead of memory. That is how RISC-V
// does it too, except that it gives them their own instructions
// (csrr, csrw): its mtvec, mepc, mcause and mtval are our vector,
// saved_pc, cause and fault_addr, and its `mret` is our `return`.
// (ARM itself has fixed vectors instead of one: 0x04 for an undefined
// instruction, 0x08 for swi, 0x18 for an interrupt.)
//
// THE TIMER, 233's countdown, is the interrupt: it counts user
// instructions and traps the moment it reaches zero, BEFORE the
// instruction at pc. Real timers count clock cycles; ours counts
// instructions so that gates and emulator agree on exactly when it
// fires, and can be compared step by step. (A cycle timer would fire at
// a moment that depends on how many cycles each instruction took, which
// the emulator doesn't model. Co-simulators of real chips handle that by
// *injecting* the interrupt into the reference model at the instruction
// where the hardware took it.)
//
// RESUME (233's +0x24) loads 17 words from memory. A block RAM gives one
// word per cycle, so it is a state of its own, RESUME, that walks the
// frame: address k goes out while word k - 1 comes in. When the last one
// has arrived, the way back is the same as `return`'s. That is finished
// below; read it, it is the LOAD state of 221 in a loop.
//
// The test is co-simulation again (220), with more on each line: after
// EVERY step, the registers and flags, and the mode, other_sp, saved_pc,
// cause, timer and fault_addr, must be the same in your Verilog and in
// 233's Machine. A step is an instruction, or a trap.
//
// YOUR TASK: which words are undefined, what a trap saves, the way
// back, and the timer.
//
const std = @import("std");

/// Is this an instruction 218's emulator doesn't know? Its step() says
/// so, in this order: condition 1111 (whatever else the word says);
/// otherwise, only if the condition passes (`pass`): a multiply with
/// bit 21 set (`is_mul`); a data-processing instruction (`is_dp`) that
/// neither writes (`alu_writes`) nor has the S bit (`s_bit`); one whose
/// operand is a register (bit 25 clear) shifted by a register (bit 4)
/// with bit 7 set; a load or store (`is_mem`) with a register offset
/// (bit 25) and bit 4 set; bits 27..25 = 100 (ldm, stm); and bits
/// 27..26 = 11 that aren't a swi (`is_swi`).
const machine_undefined = "(insn[31:28] == 4'b1111) || (pass && ((is_mul && insn[21]) || (is_dp && !alu_writes && !s_bit) || (is_dp && !insn[25] && insn[4] && insn[7]) || (is_mem && insn[25] && insn[4]) || (insn[27:25] == 3'b100) || (insn[27:26] == 2'b11 && !is_swi)))";

/// The body of the task take_trap(why, resume_at): 233's trap(). The
/// cause becomes `why`; saved_pc, `resume_at`; saved_user, the mode;
/// saved_flags, the four flags as one 4-bit value {fn, fz, fc, fv}. Then
/// kernel mode, the two stack pointers swap, and pc goes to the vector.
const machine_trap =
    \\      cause <= why;
    \\      saved_pc <= resume_at;
    \\      saved_user <= user;
    \\      saved_flags <= {fn, fz, fc, fv};
    \\      user <= 0;
    \\      r[13] <= other_sp;
    \\      other_sp <= r[13];
    \\      pc <= vector;
;

/// The body of the task leave_trap(sp_now): 233's trapReturn(). The mode
/// comes back from saved_user and the flags from saved_flags; if that
/// mode is user, the stacks swap again, where the sp of the kernel is
/// `sp_now` (what r[13] holds once this instruction is done); and pc
/// goes to saved_pc.
const machine_return =
    \\      user <= saved_user;
    \\      {fn, fz, fc, fv} <= saved_flags;
    \\      if (saved_user) begin
    \\        r[13] <= other_sp;
    \\        other_sp <= sp_now;
    \\      end
    \\      pc <= saved_pc;
;

/// The FETCH state. First the timer: in user mode, if it isn't 0, it
/// counts down by one, and if it was 1 (so it reaches 0 now), that is a
/// trap (TIMER), resuming at this very pc, and a finished step
/// (`retired <= 1`): no fetch. Otherwise, if `fault` (the mmu refused pc
/// itself), fault_addr is pc, a trap (FAULT) resuming at pc, and also a
/// finished step. Otherwise on to EXEC.
const machine_fetch =
    \\          if (user && timer != 0) timer <= timer - 1;
    \\          if (user && timer == 1) begin
    \\            take_trap(TIMER, pc);
    \\            retired <= 1;
    \\          end else if (fault) begin
    \\            fault_addr <= pc;
    \\            take_trap(FAULT, pc);
    \\            retired <= 1;
    \\          end else state <= EXEC;
;

const machine_head =
    \\module arm_machine(
    \\  input clk, input reset,
    \\  output [31:0] mem_addr, output [31:0] mem_wdata, output [3:0] mem_wstrb,
    \\  input [31:0] mem_rdata,
    \\  output reg halted,          // a swi in kernel mode: the machine stops, r0 is the result
    \\  output reg crashed,         // trouble in the kernel itself (233): it stops too
    \\  output reg retired          // high for one cycle after each step
    \\);
    \\  localparam FETCH = 0, EXEC = 1, LOAD = 2, RESUME = 3;
    \\  localparam SYSCALL = 1, TIMER = 2, BAD = 3, FAULT = 4;
    \\  reg [1:0] state;
    \\  reg [31:0] r [0:14];
    \\  reg [31:0] pc;
    \\  reg fn, fz, fc, fv;
    \\  reg [31:0] insn_q;
    \\  wire [31:0] insn = (state == EXEC) ? mem_rdata : insn_q;
    \\
    \\  // the privileged state: 233's Machine, as flip-flops
    \\  reg user;
    \\  reg [31:0] vector, saved_pc, other_sp, fault_addr, timer, frame;
    \\  reg [2:0] cause;
    \\  reg saved_user;
    \\  reg [3:0] saved_flags;
    \\  reg [4:0] k;                // RESUME: the frame word being asked for
    \\  reg [31:0] sys_q;           // a load from a system register: its value...
    \\  reg from_sys;               // ...and that it was one
    \\
    \\  // decode, as in 220 and 221
    \\  wire [3:0] rn = insn[19:16];
    \\  wire [3:0] rd = insn[15:12];
    \\  wire [3:0] rs = insn[11:8];
    \\  wire [3:0] rm = insn[3:0];
    \\  wire s_bit = insn[20];
    \\  wire is_swi = (insn[27:24] == 4'b1111);
    \\  wire is_branch = (insn[27:25] == 3'b101);
    \\  wire is_mul = (insn[27:22] == 6'b000000) && (insn[7:4] == 4'b1001);
    \\  wire is_dp = (insn[27:26] == 2'b00) && !is_mul;
    \\  wire is_mem = (insn[27:26] == 2'b01);
    \\  wire [31:0] rn_val = (rn == 15) ? pc + 8 : r[rn];
    \\  wire [31:0] rd_val = (rd == 15) ? pc + 8 : r[rd];
    \\  wire [31:0] rs_val = (rs == 15) ? pc + 8 : r[rs];
    \\  wire [31:0] rm_val = (rm == 15) ? pc + 8 : r[rm];
    \\  wire pass;
    \\  arm_cond condition(insn[31:28], fn, fz, fc, fv, pass);
    \\  wire dp_imm = is_dp && insn[25];
    \\  wire by_register = is_dp && !insn[25] && insn[4];
    \\  wire [31:0] sh_out;
    \\  wire sh_carry;
    \\  arm_shifter shifter(
    \\    dp_imm ? 2'd3 : insn[6:5],
    \\    dp_imm ? {24'b0, insn[7:0]} : rm_val,
    \\    dp_imm ? {3'b0, insn[11:8], 1'b0} : (by_register ? rs_val[7:0] : {3'b0, insn[11:7]}),
    \\    !dp_imm && !by_register,
    \\    fc, sh_out, sh_carry);
    \\  wire [31:0] alu_y;
    \\  wire alu_n, alu_z, alu_c, alu_v, alu_writes;
    \\  arm_alu alu(insn[24:21], rn_val, sh_out, fc, fv, sh_carry, alu_y, alu_n, alu_z, alu_c, alu_v, alu_writes);
    \\  wire [31:0] product = rm_val * rs_val;
    \\  wire [31:0] target = pc + 8 + {{6{insn[23]}}, insn[23:0], 2'b00};
    \\  wire undefined =
++ " " ++ machine_undefined ++ ";\n" ++
    \\
    \\  // a load or store: where (221)
    \\  wire is_load = insn[20];
    \\  wire is_byte = insn[22];
    \\  wire [31:0] offset = insn[25] ? sh_out : {20'b0, insn[11:0]};
    \\  wire [31:0] moved = insn[23] ? rn_val + offset : rn_val - offset;
    \\  wire updates_rn = !insn[24] || insn[21];
    \\  wire [31:0] addr = insn[24] ? moved : rn_val;
    \\  wire mem_op = (state == EXEC) && pass && is_mem && !undefined;
    \\
    \\  // The mmu sees every address user code uses: the data address
    \\  // during a load or store, otherwise pc. It answers at once.
    \\  wire [31:0] vaddr = mem_op ? addr : pc;
    \\  wire sys_sel = !user && (addr[31:12] == 20'h20000);   // the kernel, at its own registers
    \\  wire [11:0] sys_reg = addr[11:0];
    \\  wire [31:0] paddr, mmu_rdata;
    \\  wire mmu_fault, mmu_known;
    \\  mmu translation(clk, user, vaddr, mem_op && !is_load,
    \\    mem_op && !is_load && sys_sel, sys_reg, rd_val, mmu_rdata, mmu_known, paddr, mmu_fault);
    \\  wire fault = user && mmu_fault;
    \\
    \\  // the bus: the frame during RESUME; otherwise the translated address in user mode
    \\  wire storing = mem_op && !is_load && !fault && !sys_sel;
    \\  assign mem_addr = (state == RESUME) ? frame + {25'b0, k, 2'b00} : (user ? paddr : vaddr);
    \\  assign mem_wdata = is_byte ? {4{rd_val[7:0]}} : rd_val;
    \\  assign mem_wstrb = !storing ? 4'b0000 : is_byte ? (4'b0001 << mem_addr[1:0]) : 4'b1111;
    \\  wire [7:0] loaded_byte = mem_rdata >> {addr[1:0], 3'b000};
    \\  wire [31:0] loaded = from_sys ? sys_q : is_byte ? {24'b0, loaded_byte} : mem_rdata;
    \\
    \\  // reading a system register; the ones that aren't the processor's are the mmu's
    \\  reg [31:0] sys_value;
    \\  reg sys_readable;
    \\  always @* begin
    \\    sys_readable = 1;
    \\    case (sys_reg)
    \\      12'h000: sys_value = vector;
    \\      12'h004: sys_value = cause;
    \\      12'h008: sys_value = saved_pc;
    \\      12'h00c: sys_value = saved_user;
    \\      12'h010: sys_value = other_sp;
    \\      12'h014: sys_value = fault_addr;
    \\      12'h01c: sys_value = timer;
    \\      12'h020: sys_value = saved_flags;
    \\      default: begin sys_value = mmu_rdata; sys_readable = mmu_known; end
    \\    endcase
    \\  end
    \\  wire sys_writable = (sys_reg == 12'h000) || (sys_reg == 12'h008) || (sys_reg == 12'h00c) ||
    \\    (sys_reg == 12'h010) || (sys_reg == 12'h018) || (sys_reg == 12'h01c) || (sys_reg == 12'h020) ||
    \\    (sys_reg == 12'h024) || mmu_known;
    \\  // the kernel's sp once a store that writes its base back is done
    \\  wire [31:0] sp_after = (updates_rn && rn == 13) ? moved : r[13];
    \\
    \\  task take_trap(input [2:0] why, input [31:0] resume_at);
    \\    begin
    \\
++ machine_trap ++
    \\
    \\    end
    \\  endtask
    \\
    \\  task leave_trap(input [31:0] sp_now);
    \\    begin
    \\
++ machine_return ++
    \\
    \\    end
    \\  endtask
    \\
    \\  task stop(input bad);
    \\    begin halted <= 1; crashed <= bad; retired <= 0; pc <= pc; end
    \\  endtask
    \\
    \\  always @(posedge clk) begin
    \\    retired <= 0;
    \\    if (reset) begin
    \\      pc <= 0; state <= FETCH; halted <= 0; crashed <= 0;
    \\      fn <= 0; fz <= 0; fc <= 0; fv <= 0;
    \\      user <= 0; vector <= 0; saved_pc <= 0; other_sp <= 0; fault_addr <= 0;
    \\      timer <= 0; cause <= 0; saved_user <= 0; saved_flags <= 0; from_sys <= 0;
    \\    end else if (!halted) begin
    \\      case (state)
    \\        FETCH: begin
    \\
++ machine_fetch ++
    \\
    \\        end
    \\        EXEC: begin
    \\          insn_q <= mem_rdata;
    \\          state <= FETCH;
    \\          retired <= 1;
    \\          pc <= pc + 4;
    \\          if (undefined) begin
    \\            if (user) take_trap(BAD, pc);
    \\            else stop(1);
    \\          end else if (pass) begin
    \\            if (is_swi) begin
    \\              if (user) take_trap(SYSCALL, pc + 4);
    \\              else stop(0);
    \\            end else if (is_branch) begin
    \\              if (insn[24]) r[14] <= pc + 4;
    \\              pc <= target;
    \\            end else if (is_mul) begin
    \\              r[rn] <= product;
    \\              if (s_bit) begin fn <= product[31]; fz <= (product == 0); end
    \\            end else if (is_dp) begin
    \\              if (s_bit) begin
    \\                fn <= alu_n; fz <= alu_z; fc <= alu_c; fv <= alu_v;
    \\              end
    \\              if (alu_writes) begin
    \\                if (rd == 15) pc <= alu_y;
    \\                else r[rd] <= alu_y;
    \\              end
    \\            end else if (is_mem) begin
    \\              if (fault) begin
    \\                // nothing changes; the kernel hears where, and why
    \\                fault_addr <= addr;
    \\                take_trap(FAULT, pc);
    \\              end else if (sys_sel && !(is_load ? sys_readable : sys_writable)) begin
    \\                stop(1);
    \\              end else if (is_load) begin
    \\                state <= LOAD; retired <= 0; pc <= pc;
    \\                sys_q <= sys_value; from_sys <= sys_sel;
    \\              end else begin
    \\                if (updates_rn) r[rn] <= moved;
    \\                if (sys_sel) case (sys_reg)
    \\                  12'h000: vector <= rd_val;
    \\                  12'h008: saved_pc <= rd_val;
    \\                  12'h00c: saved_user <= rd_val[0];
    \\                  12'h010: other_sp <= rd_val;
    \\                  12'h01c: timer <= rd_val;
    \\                  12'h020: saved_flags <= rd_val[3:0];
    \\                  12'h018: leave_trap(sp_after);
    \\                  12'h024: if (rd_val == 0) leave_trap(sp_after);
    \\                           else begin
    \\                             frame <= rd_val; k <= 0;
    \\                             state <= RESUME; retired <= 0;
    \\                           end
    \\                  default: ;      // the mmu's: it takes them itself
    \\                endcase
    \\              end
    \\            end
    \\          end
    \\        end
    \\        LOAD: begin
    \\          if (updates_rn) r[rn] <= moved;
    \\          if (rd == 15) pc <= loaded;
    \\          else begin
    \\            r[rd] <= loaded;
    \\            pc <= pc + 4;
    \\          end
    \\          from_sys <= 0;
    \\          retired <= 1;
    \\          state <= FETCH;
    \\        end
    \\        RESUME: begin
    \\          // address k is on the bus; word k - 1 of the frame has arrived
    \\          k <= k + 1;
    \\          if (k >= 1 && k <= 13) r[k - 1] <= mem_rdata;      // r0 to r12
    \\          if (k == 14) other_sp <= mem_rdata;                // the user's sp
    \\          if (k == 15) r[14] <= mem_rdata;                   // lr
    \\          if (k == 16) saved_pc <= mem_rdata;
    \\          if (k == 17) begin
    \\            saved_flags <= mem_rdata[3:0];
    \\            saved_user <= 1;
    \\          end
    \\          if (k == 18) begin
    \\            // the frame is in: from here it is an ordinary return
    \\            leave_trap(r[13]);
    \\            retired <= 1;
    \\            state <= FETCH;
    \\          end
    \\        end
    \\      endcase
    \\    end
    \\  end
    \\endmodule
    \\
;

/// The whole processor, around a given `mmu` module.
const arm_machine = machine_head;

/// 233's GuardOnly, in gates: every address is itself, and user code
/// may not touch the system registers. It owns no registers.
const mmu_guard =
    \\module mmu(
    \\  input clk, input user, input [31:0] vaddr, input write,
    \\  input reg_we, input [11:0] reg_off, input [31:0] reg_wdata,
    \\  output [31:0] reg_rdata, output reg_known,
    \\  output [31:0] paddr, output fault
    \\);
    \\  assign reg_rdata = 0;
    \\  assign reg_known = 0;
    \\  assign paddr = vaddr;
    \\  assign fault = (vaddr[31:12] == 20'h20000);
    \\endmodule
    \\
;

// The bench: the machine, RAM of WORDS words, and 218's UART as the
// emulator's Board has it (always ready to send, nothing arriving). With
// TRACE, a line of state after every step. Without, one line per trap
// and one per return to user mode, each with its clock cycle: lighter,
// for long runs (282). Bytes sent to the UART come as
// lines of their own, "uart 41", and the end as "halted STEPS CYCLES
// CRASHED R0".
const machine_bench =
    \\  reg clk = 0;
    \\  reg reset = 1;
    \\  wire [31:0] addr, wdata;
    \\  wire [3:0] wstrb;
    \\  reg [31:0] rdata;
    \\  wire halted, crashed, retired;
    \\  reg [31:0] mem [0:WORDS-1];
    \\  arm_machine dut(clk, reset, addr, wdata, wstrb, rdata, halted, crashed, retired);
    \\  always #1 clk = ~clk;
    \\  wire uart = (addr[31:28] == 4'b0001);
    \\  wire [31:0] word = addr[31:2] % WORDS;
    \\  integer i;
    \\  integer cycles = 0;
    \\  integer steps = 0;
    \\  reg was_user = 0;
    \\  always @(posedge clk) begin
    \\    rdata <= uart ? (addr[3:0] == 4 ? 1 : 0) : mem[word];
    \\    if (uart && addr[3:0] == 0 && wstrb != 0) $display("uart %h", wdata[7:0]);
    \\    if (!uart) begin
    \\      if (wstrb[0]) mem[word][7:0] <= wdata[7:0];
    \\      if (wstrb[1]) mem[word][15:8] <= wdata[15:8];
    \\      if (wstrb[2]) mem[word][23:16] <= wdata[23:16];
    \\      if (wstrb[3]) mem[word][31:24] <= wdata[31:24];
    \\    end
    \\    if (!reset) cycles <= cycles + 1;
    \\  end
    \\  always @(posedge clk) if (retired) begin
    \\    steps = steps + 1;
    \\    if (TRACE) $display("%h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %h %b%b%b%b %b %h %h %0d %h %h %b %h", dut.pc,
    \\      dut.r[0], dut.r[1], dut.r[2], dut.r[3], dut.r[4], dut.r[5], dut.r[6], dut.r[7],
    \\      dut.r[8], dut.r[9], dut.r[10], dut.r[11], dut.r[12], dut.r[13], dut.r[14],
    \\      dut.fn, dut.fz, dut.fc, dut.fv, dut.user, dut.other_sp, dut.saved_pc, dut.cause, dut.timer, dut.fault_addr,
    \\      dut.saved_user, dut.saved_flags);
    \\    else begin
    \\      if (was_user && !dut.user) $display("trap %0d %0d %h %0d", steps, dut.cause, dut.saved_pc, cycles);
    \\      if (!was_user && dut.user) $display("back %0d", cycles);
    \\    end
    \\    was_user = dut.user;
    \\  end
    \\  initial begin
    \\    for (i = 0; i < WORDS; i = i + 1) mem[i] = 0;
    \\    for (i = 0; i < 15; i = i + 1) dut.r[i] = 0;
    \\    `include_image
    \\    repeat (2) @(negedge clk);
    \\    reset = 0;
    \\    wait (halted);
    \\    @(negedge clk);
    \\    $display("halted %0d %0d %0d %h", steps, cycles, crashed, dut.r[0]);
    \\    $finish;
    \\  end
    \\endmodule
    \\
;

/// Bytes to put in memory before the machine starts.
const Placed = struct { addr: u32, bytes: []const u8 };

/// A trap, as the bench saw it without TRACE: its cause, and the clock
/// cycle at which it was taken.
const TrapStamp = struct { cause: u32, enter: usize };

const MachineCosim = struct {
    steps: usize,
    cycles: usize,
    /// r0 when the machine stopped; null if it crashed
    result: ?u32,
    /// what was sent to the UART
    output: []u8,
    traps: usize,
    /// without `trace`: every trap, and the cycle of every return to user mode
    trap_stamps: []TrapStamp = &.{},
    return_stamps: []usize = &.{},

    fn deinit(c: *MachineCosim, gpa: std.mem.Allocator) void {
        gpa.free(c.output);
        gpa.free(c.trap_stamps);
        gpa.free(c.return_stamps);
    }
};

/// What the simulation said on the side: UART bytes, and the cycles of
/// the returns to user mode.
const SideLines = struct {
    uart: std.ArrayList(u8) = .empty,
    returns: std.ArrayList(usize) = .empty,

    /// Takes in `line` if it is one of those.
    fn take(side: *SideLines, alloc: std.mem.Allocator, line: []const u8) !bool {
        if (std.mem.startsWith(u8, line, "uart ")) {
            try side.uart.append(alloc, try std.fmt.parseInt(u8, line["uart ".len..], 16));
        } else if (std.mem.startsWith(u8, line, "back ")) {
            try side.returns.append(alloc, try std.fmt.parseInt(usize, line["back ".len..], 10));
        } else return false;
        return true;
    }
};

/// The next line of the simulation's output that isn't a side line.
fn nextLine(lines: *std.mem.TokenIterator(u8, .scalar), alloc: std.mem.Allocator, side: *SideLines) ![]const u8 {
    while (lines.next()) |l| {
        if (!try side.take(alloc, l)) return l;
    }
    return "(nothing: the simulation ended)";
}

/// Runs the same memory image on the Verilog machine (with `mmu_v` as its
/// mmu) and on 233's Machine(Mmu), from address 0 in kernel mode, until it
/// stops. With `trace`, the two must agree after every step; without, at
/// every trap (its step number, cause and saved_pc) and at the end.
/// `ram_size` is a power of two. The caller frees `output`.
fn cosimMachine(gpa: std.mem.Allocator, comptime Mmu: type, mmu_v: []const u8, ram_size: u32, images: []const Placed, trace: bool, limit: usize) !MachineCosim {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    var board = try Board.init(alloc, ram_size);
    for (images) |image| board.load(image.addr, image.bytes);
    var image: std.Io.Writer.Allocating = .init(alloc);
    var at: u32 = 0;
    while (at < ram_size) : (at += 4) {
        const w = std.mem.readInt(u32, board.ram[at..][0..4], .little);
        if (w != 0) try image.writer.print("    mem[{d}] = 32'h{x};\n", .{ at / 4, w });
    }
    const head = try std.fmt.allocPrint(alloc, "module bench;\n  parameter WORDS = {d};\n  parameter TRACE = {d};\n", .{ ram_size / 4, @intFromBool(trace) });
    const body = try std.mem.replaceOwned(u8, alloc, machine_bench, "    `include_image\n", image.written());
    const out = try simulateOrSkip(alloc, try std.mem.concat(alloc, u8, &.{ datapath_modules, arm_machine, mmu_v, head, body }));

    var m: Machine(Mmu) = .{ .board = &board };
    var lines = std.mem.tokenizeScalar(u8, out, '\n');
    var side: SideLines = .{};
    var stamps: std.ArrayList(TrapStamp) = .empty;
    var traps: usize = 0;
    var line = try nextLine(&lines, alloc, &side);
    var step: usize = 0;
    while (step < limit) : (step += 1) {
        const pc = m.cpu.r[PC];
        const was_user = m.user;
        const where = if (m.user) m.mmu.translate(pc, false) catch pc else pc;
        const insn = m.board.read(where, 4) catch 0;
        const Outcome = union(enum) { running, halted: u32, crashed };
        // a kernel that faults, or meets a bad instruction, has crashed
        const outcome: Outcome = if (m.step()) |stopped|
            (if (stopped) |r0| .{ .halted = r0 } else .running)
        else |_|
            .crashed;

        if (outcome != .running) {
            // the emulator has stopped: so must the Verilog, after as many steps
            var fields = std.mem.tokenizeScalar(u8, line, ' ');
            const agree = std.mem.eql(u8, fields.next() orelse "", "halted") and blk: {
                const v_steps = std.fmt.parseInt(usize, fields.next() orelse "", 10) catch break :blk false;
                _ = fields.next(); // cycles
                const v_crashed = std.mem.eql(u8, fields.next() orelse "", "1");
                const v_r0 = std.fmt.parseInt(u32, fields.next() orelse "", 16) catch break :blk false;
                break :blk v_steps == step and v_crashed == (outcome == .crashed) and (outcome == .crashed or v_r0 == outcome.halted);
            };
            if (!agree) {
                std.debug.print("\nafter {d} steps the emulator {s} (r0 = 0x{x}); the Verilog machine says:\n  {s}\n", .{ step, if (outcome == .crashed) "crashed" else "halted", m.cpu.r[0], line });
                return error.MachinesDisagree;
            }
            var again = std.mem.tokenizeScalar(u8, line["halted ".len..], ' ');
            _ = again.next();
            const cycles = try std.fmt.parseInt(usize, again.next().?, 10);
            while (lines.next()) |l| _ = try side.take(alloc, l);
            if (!std.mem.eql(u8, side.uart.items, board.uart_out.items)) {
                std.debug.print("\nthe UART: emulator \"{s}\", Verilog \"{s}\"\n", .{ board.uart_out.items, side.uart.items });
                return error.MachinesDisagree;
            }
            const output = try gpa.dupe(u8, side.uart.items);
            errdefer gpa.free(output);
            const trap_stamps = try gpa.dupe(TrapStamp, stamps.items);
            errdefer gpa.free(trap_stamps);
            return .{
                .steps = step,
                .cycles = cycles,
                .result = if (outcome == .halted) outcome.halted else null,
                .output = output,
                .traps = traps,
                .trap_stamps = trap_stamps,
                .return_stamps = try gpa.dupe(usize, side.returns.items),
            };
        }

        const trapped = was_user and !m.user;
        if (trapped) traps += 1;
        if (!trace) {
            if (!trapped) continue;
            var want_buf: [64]u8 = undefined;
            const want = try std.fmt.bufPrint(&want_buf, "trap {d} {d} {x:0>8} ", .{ step + 1, @intFromEnum(m.cause), m.saved_pc });
            if (!std.mem.startsWith(u8, line, want)) {
                std.debug.print("\ntrap number {d}: emulator \"{s}\", Verilog \"{s}\"\n", .{ traps, want, line });
                return error.MachinesDisagree;
            }
            try stamps.append(alloc, .{ .cause = @intFromEnum(m.cause), .enter = try std.fmt.parseInt(usize, line[want.len..], 10) });
            line = try nextLine(&lines, alloc, &side);
            continue;
        }
        var want: std.Io.Writer.Allocating = .init(alloc);
        try want.writer.print("{x:0>8}", .{m.cpu.r[PC]});
        for (m.cpu.r[0..15]) |value| try want.writer.print(" {x:0>8}", .{value});
        const f = m.cpu.flags;
        const sf = m.saved_flags;
        const sf_bits = @as(u4, @intFromBool(sf.n)) << 3 | @as(u4, @intFromBool(sf.z)) << 2 | @as(u4, @intFromBool(sf.c)) << 1 | @intFromBool(sf.v);
        try want.writer.print(" {d}{d}{d}{d}", .{ @intFromBool(f.n), @intFromBool(f.z), @intFromBool(f.c), @intFromBool(f.v) });
        try want.writer.print(" {d} {x:0>8} {x:0>8} {d}", .{ @intFromBool(m.user), m.other_sp, m.saved_pc, @intFromEnum(m.cause) });
        try want.writer.print(" {x:0>8} {x:0>8} {d} {x}", .{ m.timer, m.fault_addr, @intFromBool(m.saved_user), sf_bits });
        if (!std.mem.eql(u8, want.written(), line)) {
            std.debug.print("\nstep {d}, in {s} mode, the word 0x{x:0>8} at pc 0x{x}: the machines disagree afterwards.\n", .{ step + 1, if (was_user) "user" else "kernel", insn, pc });
            std.debug.print("            pc       r0       r1       r2       r3       r4       r5       r6       r7       r8       r9       r10      r11      r12      sp       lr       NZCV U other_sp saved_pc C timer    fault    U F\n", .{});
            std.debug.print("  emulator  {s}\n  Verilog   {s}\n", .{ want.written(), line });
            return error.MachinesDisagree;
        }
        line = try nextLine(&lines, alloc, &side);
    }
    return error.RanTooLong;
}

const ta = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;

/// Assembles `source` at 0 and co-simulates it on the guarded machine,
/// step by step.
fn gates(source: []const u8) !MachineCosim {
    var line_no: usize = 0;
    var prog = assemble(ta, source, 0, &line_no) catch |err| {
        std.debug.print("assembling failed on line {d}: {s}\n", .{ line_no, @errorName(err) });
        return err;
    };
    defer prog.deinit(ta);
    return cosimMachine(ta, GuardOnly, mmu_guard, 0x10000, &.{.{ .addr = 0, .bytes = prog.code }}, true, 200_000);
}

// 233's little kernel: starts `user` in user mode with its own stack;
// traps go to the test's `handler`.
const kernel_setup =
    \\        mov   sp, #0xf000             @ the kernel's stack
    \\        mov   r12, #0x20000000
    \\        ldr   r0, =handler
    \\        str   r0, [r12]               @ vector
    \\        ldr   r0, =user
    \\        str   r0, [r12, #0x08]        @ saved_pc
    \\        mov   r0, #1
    \\        str   r0, [r12, #0x0c]        @ saved_mode: user
    \\        mov   r0, #0x4000
    \\        str   r0, [r12, #0x10]        @ other_sp: the user's stack
    \\
;

const kernel_go =
    \\        mov   r0, #0
    \\        str   r0, [r12, #0x18]        @ return: into user mode
    \\
;

test "a system call, and back" {
    var run = try gates(kernel_setup ++ kernel_go ++
        \\handler:
        \\        mov   r12, #0x10000000
        \\        str   r0, [r12]               @ print r0
        \\        mov   r12, #0x20000000
        \\        ldr   r11, [r12, #0x04]       @ cause
        \\        cmp   r11, #1
        \\        swine 0
        \\        cmp   r0, #33                 @ "!": stop, with how far into `user` we got
        \\        ldreq r0, [r12, #0x08]
        \\        ldreq r1, =user
        \\        subeq r0, r0, r1
        \\        swieq 0
        \\        str   r0, [r12, #0x18]
        \\user:   mov   r0, #72
        \\        swi   0
        \\        mov   r0, #105
        \\        swi   0
        \\        mov   r0, #33
        \\        swi   0
    );
    defer run.deinit(ta);
    try expectEqualStrings("Hi!", run.output);
    try expectEqual(@as(?u32, 6 * 4), run.result);
    try expectEqual(@as(usize, 3), run.traps);
}

test "each mode has its own stack" {
    var run = try gates(kernel_setup ++ kernel_go ++
        \\handler:
        \\        mov   r12, #0x20000000
        \\        ldr   r1, [r12, #0x10]        @ other_sp: the user's, now
        \\        add   r0, sp, r1
        \\        ldr   r2, [r12, #0x0c]
        \\        add   r0, r0, r2
        \\        cmp   r3, #0
        \\        swine 0
        \\        mov   r3, #1
        \\        sub   sp, sp, #8              @ the kernel moves ITS stack, too
        \\        str   r0, [r12, #0x18]
        \\user:   sub   sp, sp, #0x100
        \\        swi   0
        \\        add   r4, sp, #1
        \\        mov   sp, r4
        \\        swi   0
    );
    defer run.deinit(ta);
    try expectEqual(@as(?u32, 0xf000 - 8 + 0x3f01 + 1), run.result);
}

test "user code can't touch the system registers" {
    var run = try gates(kernel_setup ++ kernel_go ++
        \\handler:
        \\        mov   r12, #0x20000000
        \\        ldr   r0, [r12, #0x04]        @ cause: 4
        \\        ldr   r1, [r12, #0x14]        @ fault_addr
        \\        add   r0, r0, r1
        \\        ldr   r1, [r12, #0x08]        @ saved_pc: AT the store
        \\        ldr   r2, =user
        \\        sub   r1, r1, r2
        \\        add   r0, r0, r1, lsl #8
        \\        ldr   r1, [r12]               @ the vector is unharmed
        \\        ldr   r2, =handler
        \\        cmp   r1, r2
        \\        addne r0, r0, #1
        \\        swi   0
        \\user:   mov   r5, #0x20000000
        \\        mov   r6, #0
        \\        str   r6, [r5, #4]!           @ not even the base moves
        \\        swi   0
    );
    defer run.deinit(ta);
    try expectEqual(@as(?u32, 4 + 0x20000004 + (8 << 8)), run.result);
}

test "a fault can be repaired, and the instruction runs again" {
    var run = try gates(kernel_setup ++ kernel_go ++
        \\handler:
        \\        mov   r12, #0x20000000
        \\        ldr   r11, [r12, #0x04]
        \\        cmp   r11, #4
        \\        swine 0
        \\        ldr   r5, =number             @ repair the pointer
        \\        str   r0, [r12, #0x18]
        \\user:   mov   r5, #0x20000000
        \\        ldr   r0, [r5, #0x10]         @ faults; then, repaired, loads 1234
        \\        swi   0
        \\number: .word 0, 0, 0, 0, 1234
    );
    defer run.deinit(ta);
    try expectEqual(@as(?u32, 1234), run.result);
    try expectEqual(@as(usize, 2), run.traps);
}

test "every kind of undefined instruction traps, when its condition holds" {
    // The handler counts the traps in r9 and steps over the instruction.
    // Z is set while the words run, so the `ne` ones are skipped.
    var run = try gates(kernel_setup ++ kernel_go ++
        \\handler:
        \\        mov   r12, #0x20000000
        \\        ldr   r11, [r12, #0x04]
        \\        cmp   r11, #3
        \\        movne r0, r9
        \\        swine 0                       @ the swi at the end: stop, with the count
        \\        add   r9, r9, #1
        \\        ldr   r11, [r12, #0x08]
        \\        add   r11, r11, #4
        \\        str   r11, [r12, #0x08]
        \\        str   r11, [r12, #0x18]
        \\user:   cmp   r0, r0                  @ Z
        \\        .word 0xe0200091              @ mla: multiply with bit 21
        \\        .word 0x10200091              @ the same, but `ne`: skipped
        \\        .word 0xe1400001              @ cmp without S
        \\        .word 0xe1500001              @ cmp WITH S: an instruction
        \\        .word 0xe1a000b1              @ shifted by a register, with bit 7
        \\        .word 0xe1a00031              @ shifted by a register, bit 7 clear: fine
        \\        .word 0xe7900011              @ ldr, register offset, bit 4
        \\        .word 0xe7900001              @ ldr, register offset, bit 4 clear: fine
        \\        .word 0xe8bd0001              @ ldm
        \\        .word 0xee000010              @ a coprocessor
        \\        .word 0x1e000010              @ ...`ne`: skipped
        \\        .word 0xf0000000              @ condition 1111: always
        \\        .word 0xe0000091              @ mul: an instruction
        \\        swi   0
    );
    defer run.deinit(ta);
    try expectEqual(@as(?u32, 7), run.result);
}

test "the timer takes the processor back" {
    var run = try gates(kernel_setup ++
        \\        mov   r0, #50
        \\        str   r0, [r12, #0x1c]        @ timer
        \\
    ++ kernel_go ++
        \\handler:
        \\        mov   r12, #0x20000000
        \\        ldr   r11, [r12, #0x04]
        \\        cmp   r11, #2
        \\        swine 0
        \\        mov   r11, #50
        \\        str   r11, [r12, #0x1c]       @ wind it up again
        \\        mov   r11, #0x10000000
        \\        mov   r12, #46
        \\        str   r12, [r11]
        \\        mov   r12, #0x20000000
        \\        str   r12, [r12, #0x18]
        \\user:   mov   r0, #0
        \\        mov   r1, #0
        \\count:  add   r1, r1, #1
        \\        add   r0, r0, r1
        \\        cmp   r1, #200
        \\        bne   count                   @ a trap between the cmp and the bne must keep Z
        \\        swi   0
    );
    defer run.deinit(ta);
    try expectEqual(@as(?u32, 20100), run.result);
    try expectEqual(@as(usize, 803 / 49), run.output.len);
}

test "returning with a whole set of registers" {
    var run = try gates(
        \\        mov   r12, #0x20000000
        \\        mov   sp, #0xf000
        \\        ldr   r0, =handler
        \\        str   r0, [r12]
        \\        ldr   r0, =frame
        \\        str   r0, [r12, #0x24]        @ resume
        \\handler:
        \\        mov   r12, #0x20000000
        \\        ldr   r1, [r12, #0x10]        @ the user's sp
        \\        add   r0, r0, r1
        \\        add   r0, r0, sp, lsl #4      @ and the kernel's, back
        \\        swi   0
        \\user:   addeq r0, r0, r7
        \\        addne r0, r0, #1000
        \\        addvs r0, r0, #2000           @ V too: the frame's flags are N, Z, V
        \\        add   r0, r0, r12
        \\        add   r0, r0, lr
        \\        add   r0, r0, r3
        \\        swi   0
        \\frame:  .word 1, 0, 0, 4000, 0, 0, 0, 20, 0, 0, 0, 0, 300
        \\        .word 0x4000, 50000, user, 13
    );
    defer run.deinit(ta);
    try expectEqual(@as(?u32, 1 + 20 + 2000 + 300 + 50000 + 4000 + 0x4000 + (0xf000 << 4)), run.result);
}

test "a jump to where user code may not go faults on the fetch" {
    var run = try gates(kernel_setup ++ kernel_go ++
        \\handler:
        \\        mov   r12, #0x20000000
        \\        ldr   r0, [r12, #0x04]        @ cause: 4
        \\        ldr   r1, [r12, #0x08]        @ saved_pc: the address it jumped to
        \\        ldr   r2, [r12, #0x14]        @ fault_addr: the same
        \\        add   r0, r0, r1
        \\        add   r0, r0, r2, lsr #4
        \\        add   r0, r0, r9              @ untouched since the jump
        \\        swi   0
        \\user:   mov   r9, #3
        \\        mov   r4, #0x20000000
        \\        add   r4, r4, #0x30
        \\        mov   pc, r4
        \\        mov   r9, #100                @ never runs
    );
    defer run.deinit(ta);
    try expectEqual(@as(?u32, 4 + 0x20000030 + (0x20000030 >> 4) + 3), run.result);
    try expectEqual(@as(usize, 1), run.traps);
}

test "trouble in the kernel stops the machine" {
    var run = try gates(" mov r12, #0x20000000\n ldr r0, [r12, #0x18]\n");
    try expectEqual(@as(?u32, null), run.result);
    run.deinit(ta);
    run = try gates(" mov r0, #5\n .word 0xe7f000f0\n");
    try expectEqual(@as(?u32, null), run.result);
    run.deinit(ta);
    run = try gates(" mov r0, #5\n swi 0\n");
    try expectEqual(@as(?u32, 5), run.result);
    run.deinit(ta);
}

/// A random user program (220's, with loads and stores) with system
/// calls and undefined words scattered through it, some of them on
/// conditions, and a timer that keeps interrupting it.
fn randomUserRun(seed: u64) !MachineCosim {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const body = try randomProgram(ta, seed, 600, true);
    defer ta.free(body);
    var src: std.Io.Writer.Allocating = .init(ta);
    defer src.deinit();
    try src.writer.writeAll(
        \\        mov   sp, #0xf000
        \\        mov   r12, #0x20000000
        \\        ldr   r0, =handler
        \\        str   r0, [r12]
        \\        ldr   r0, =user
        \\        str   r0, [r12, #0x08]
        \\        mov   r0, #1
        \\        str   r0, [r12, #0x0c]
        \\        mov   r0, #0xe000
        \\        str   r0, [r12, #0x10]
        \\        mov   r0, #9
        \\        str   r0, [r12, #0x1c]
        \\        str   r0, [r12, #0x18]
        \\@ The handler may use r12 (the user's programs don't), and pushes the rest.
        \\handler:
        \\        str   r0, [sp, #-4]!
        \\        str   r1, [sp, #-4]!
        \\        ldr   r0, [r12, #0x04]
        \\        cmp   r0, #1
        \\        bne   .Lnot_call
        \\        ldr   r1, [r12, #0x08]
        \\        ldr   r0, =user_end
        \\        cmp   r1, r0
        \\        moveq r0, #77
        \\        swieq 0                       @ the last swi: stop
        \\        ldr   r0, [r12, #0x04]
        \\.Lnot_call:
        \\        cmp   r0, #3                  @ undefined: step over it
        \\        ldreq r1, [r12, #0x08]
        \\        addeq r1, r1, #4
        \\        streq r1, [r12, #0x08]
        \\        ldr   r0, [r12, #0x1c]        @ the timer ran out: wind it up again,
        \\        cmp   r0, #0                  @ for 5 to 20 instructions
        \\        ldreq r1, =ticks
        \\        ldreq r0, [r1]
        \\        addeq r0, r0, #7
        \\        streq r0, [r1]
        \\        andeq r0, r0, #15
        \\        addeq r0, r0, #5
        \\        streq r0, [r12, #0x1c]
        \\        ldr   r1, [sp], #4
        \\        ldr   r0, [sp], #4
        \\        str   r12, [r12, #0x18]
        \\ticks:  .word 0
        \\user:
        \\
    );
    const odd = [_]u32{ 0x0f000000, 0x00200091, 0x01400001, 0x01a000b1, 0x07900011, 0x08bd0001, 0x0e000010 };
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        if (std.mem.eql(u8, line, " swi 0")) break;
        try src.writer.print("{s}\n", .{line});
        if (rand.uintLessThan(u8, 100) < 6) {
            const cond: u32 = if (rand.boolean()) 14 else rand.uintLessThan(u32, 14);
            const word = if (rand.uintLessThan(u8, 8) == 0) 0xf0000000 | rand.uintLessThan(u32, 1 << 24) else cond << 28 | odd[rand.uintLessThan(usize, odd.len)] | (if (rand.boolean()) 0 else rand.uintLessThan(u32, 1 << 8) << 12);
            try src.writer.print(" .word 0x{x:0>8}\n", .{word});
        }
    }
    try src.writer.writeAll(" swi 0\nuser_end:\n");
    return gates(src.written());
}

test "random user programs, with traps and a timer, five times" {
    for (0..5) |seed| {
        var run = try randomUserRun(280 + seed);
        defer run.deinit(ta);
        try expectEqual(@as(?u32, 77), run.result);
        try expect(run.traps > 40); // the timer, the system calls and the bad words all got in
    }
}

// ─── Finished code from earlier exercises ─────────────────────────────
//
// Everything below is code you finished in earlier exercises, pasted in
// whole so this file compiles on its own. You don't need to read it
// again: this exercise is everything above.

/// Runs Verilog source in Icarus Verilog and returns everything the
/// simulation printed. error.NoSimulator when iverilog isn't installed.
fn simulate(gpa: std.mem.Allocator, source: []const u8) ![]u8 {
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa); // for everything but the result
    defer arena.deinit();
    const alloc = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "design.v", .data = source });
    var dir_buf: [4096]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    const v_path = try std.fs.path.join(alloc, &.{ dir, "design.v" });
    const vvp_path = try std.fs.path.join(alloc, &.{ dir, "design.vvp" });
    // 1. compile the design for the simulator...
    const compiled = std.process.run(alloc, io, .{
        .argv = &.{ "iverilog", "-g2012", "-o", vvp_path, v_path },
    }) catch |err| return if (err == error.FileNotFound) error.NoSimulator else err;
    if (compiled.term != .exited or compiled.term.exited != 0) {
        std.debug.print("iverilog failed:\n{s}\n", .{compiled.stderr});
        return error.VerilogError;
    }
    // 2. ...and run it. -n: stop at $finish instead of asking what to do.
    // A design can run forever (a bench that never reaches $finish, a
    // loop of gates that never settles), so give it a minute; run() stops
    // the simulator when the time is up.
    const minute: std.Io.Timeout = .{ .duration = .{ .raw = .fromSeconds(60), .clock = .awake } };
    const ran = std.process.run(alloc, io, .{
        .argv = &.{ "vvp", "-n", vvp_path },
        .cwd = .{ .path = dir },
        .timeout = minute.toDeadline(io),
    }) catch |err| {
        if (err == error.Timeout) std.debug.print("the simulation was still running after a minute: does it reach $finish?\n", .{});
        return err;
    };
    if (ran.term != .exited or ran.term.exited != 0) {
        std.debug.print("vvp failed:\n{s}\n{s}\n", .{ ran.stdout, ran.stderr });
        return error.SimulationFailed;
    }
    // Icarus announces "$finish called at ..." on stdout: leave that line out.
    var kept: std.ArrayList(u8) = .empty;
    var lines = std.mem.splitScalar(u8, ran.stdout, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, "$finish called") != null) continue;
        try kept.appendSlice(alloc, line);
        if (lines.peek() != null) try kept.append(alloc, '\n');
    }
    return gpa.dupe(u8, kept.items);
}

/// simulate(), for a test: skips the test when there is no simulator.
fn simulateOrSkip(gpa: std.mem.Allocator, source: []const u8) ![]u8 {
    return simulate(gpa, source) catch |err| return if (err == error.NoSimulator) error.SkipZigTest else err;
}
const Cond = enum(u4) { eq, ne, cs, cc, mi, pl, vs, vc, hi, ls, ge, lt, gt, le, al };
const Op = enum(u4) { @"and", eor, sub, rsb, add, adc, sbc, rsc, tst, teq, cmp, cmn, orr, mov, bic, mvn };
const Shift = enum(u2) { lsl, lsr, asr, ror };
const SP: u4 = 13;
const LR: u4 = 14;
const PC: u4 = 15;

/// The 12-bit operand for the constant `value`: rotate in bits 11..8,
/// imm8 in bits 7..0. null if no rotation works. imm8 rotated RIGHT by
/// 2 * rotate gives the value, so the value rotated LEFT by that much is
/// imm8: try each rotate from 0 up, and take the first that fits in 8 bits.
fn encodeImm(value: u32) ?u12 {
    for (0..16) |rotate| {
        const imm8 = std.math.rotl(u32, value, 2 * rotate);
        if (imm8 <= 0xff) return @intCast((rotate << 8) | imm8);
    }
    return null;
}

/// The constant that a 12-bit immediate operand stands for.
fn decodeImm(operand: u12) u32 {
    const rotate: u32 = operand >> 8;
    const imm8: u32 = operand & 0xff;
    return std.math.rotr(u32, imm8, 2 * rotate);
}

/// Operand 2 for "Rm, shifted by a constant amount".
fn shiftedReg(rm: u4, kind: Shift, amount: u5) u12 {
    return @as(u12, amount) << 7 | @as(u12, @intFromEnum(kind)) << 5 | rm;
}

/// Operand 2 for "Rm, shifted by the amount in Rs": bit 4 is set, and Rs
/// sits where the top of the amount was.
fn shiftedByReg(rm: u4, kind: Shift, rs: u4) u12 {
    return @as(u12, rs) << 8 | @as(u12, @intFromEnum(kind)) << 5 | 1 << 4 | rm;
}

/// A data-processing instruction. `imm` is the I bit.
fn dataProc(cond: Cond, op: Op, s: bool, rd: u4, rn: u4, imm: bool, operand2: u12) u32 {
    return @as(u32, @intFromEnum(cond)) << 28 |
        @as(u32, @intFromBool(imm)) << 25 |
        @as(u32, @intFromEnum(op)) << 21 |
        @as(u32, @intFromBool(s)) << 20 |
        @as(u32, rn) << 16 |
        @as(u32, rd) << 12 |
        operand2;
}

/// rd = rm * rs.
fn mulInsn(cond: Cond, s: bool, rd: u4, rm: u4, rs: u4) u32 {
    return @as(u32, @intFromEnum(cond)) << 28 | @as(u32, @intFromBool(s)) << 20 |
        @as(u32, rd) << 16 | @as(u32, rs) << 8 | 0b1001 << 4 | rm;
}

const Mem = struct {
    load: bool,
    byte: bool = false,
    rd: u4,
    rn: u4,
    /// P: true for [rn, #offset], false for [rn], #offset
    pre: bool = true,
    /// W: the ! in [rn, #offset]!
    writeback: bool = false,
};

fn memBits(cond: Cond, m: Mem, up: bool) u32 {
    return @as(u32, @intFromEnum(cond)) << 28 | 0b01 << 26 |
        @as(u32, @intFromBool(m.pre)) << 24 | @as(u32, @intFromBool(up)) << 23 |
        @as(u32, @intFromBool(m.byte)) << 22 | @as(u32, @intFromBool(m.writeback)) << 21 |
        @as(u32, @intFromBool(m.load)) << 20 | @as(u32, m.rn) << 16 | @as(u32, m.rd) << 12;
}

/// A load or store with a constant offset, from -4095 to 4095. The
/// instruction holds the offset's SIZE in 12 bits, and its sign as the U
/// bit: up for an offset of zero or more.
fn memImm(cond: Cond, m: Mem, offset: i32) u32 {
    const up = offset >= 0;
    const size: u32 = @abs(offset);
    std.debug.assert(size < 4096);
    return memBits(cond, m, up) | size;
}

/// A load or store whose offset is a (shifted) register: the I bit, and
/// the same layout as operand 2 of a data-processing instruction.
fn memReg(cond: Cond, m: Mem, up: bool, operand: u12) u32 {
    return memBits(cond, m, up) | 1 << 25 | @as(u32, operand);
}

/// A branch from the instruction at address `from` to address `to`. The
/// offset counts words, from 8 bytes past the branch, and is stored in
/// 24 bits (two's complement when it is negative).
fn branch(cond: Cond, link: bool, from: u32, to: u32) u32 {
    const bytes: i32 = @bitCast(to -% (from +% 8));
    const words: u32 = @bitCast(@divExact(bytes, 4));
    return @as(u32, @intFromEnum(cond)) << 28 | 0b101 << 25 | @as(u32, @intFromBool(link)) << 24 | (words & 0xffffff);
}

/// A system call.
fn swiInsn(cond: Cond, number: u24) u32 {
    return @as(u32, @intFromEnum(cond)) << 28 | 0b1111 << 24 | @as(u32, number);
}
const Flags = struct { n: bool = false, z: bool = false, c: bool = false, v: bool = false };

const Sum = struct { value: u32, carry: bool, overflow: bool };

/// a + b + carry_in, with the two flags only an adder can know.
fn addWithCarry(a: u32, b: u32, carry_in: bool) Sum {
    const wide = @as(u64, a) + @as(u64, b) + @intFromBool(carry_in);
    const value: u32 = @truncate(wide);
    return .{
        .value = value,
        // did the true sum need a 33rd bit?
        .carry = wide >> 32 != 0,
        // does the result's sign differ from a's AND from b's?
        .overflow = ((a ^ value) & (b ^ value)) >> 31 != 0,
    };
}

/// Does an instruction with this condition run, given the flags?
fn condPasses(cond: Cond, f: Flags) bool {
    return switch (cond) {
        .eq => f.z,
        .ne => !f.z,
        .cs => f.c,
        .cc => !f.c,
        .mi => f.n,
        .pl => !f.n,
        .vs => f.v,
        .vc => !f.v,
        .hi => f.c and !f.z,
        .ls => !f.c or f.z,
        .ge => f.n == f.v,
        .lt => f.n != f.v,
        .gt => !f.z and f.n == f.v,
        .le => f.z or f.n != f.v,
        .al => true,
    };
}

const Shifted = struct { value: u32, carry: bool };

/// The barrel shifter, for any amount from 0 to 255. The carry out is
/// the last bit that fell off the end. An amount of 0 changes nothing,
/// not even the carry.
fn barrelShift(kind: Shift, value: u32, amount: u32, carry_in: bool) Shifted {
    if (amount == 0) return .{ .value = value, .carry = carry_in };
    const sign = value >> 31 != 0;
    switch (kind) {
        .lsl => {
            if (amount > 32) return .{ .value = 0, .carry = false };
            // the last bit out is bit (32 - amount)
            const carry = (value >> @intCast(32 - amount)) & 1 != 0;
            return .{ .value = if (amount == 32) 0 else value << @intCast(amount), .carry = carry };
        },
        .lsr => {
            if (amount > 32) return .{ .value = 0, .carry = false };
            // the last bit out is bit (amount - 1)
            const carry = (value >> @intCast(amount - 1)) & 1 != 0;
            return .{ .value = if (amount == 32) 0 else value >> @intCast(amount), .carry = carry };
        },
        .asr => {
            // an ARITHMETIC shift right copies the sign bit in from the left,
            // so that -8 asr 1 is -4. Past 31 places, only sign bits are left.
            if (amount >= 32) return .{ .value = if (sign) 0xffffffff else 0, .carry = sign };
            const signed: i32 = @bitCast(value);
            return .{ .value = @bitCast(signed >> @intCast(amount)), .carry = (value >> @intCast(amount - 1)) & 1 != 0 };
        },
        .ror => {
            // a ROTATE puts the bits that fall off back in at the top
            const out = std.math.rotr(u32, value, amount % 32);
            return .{ .value = out, .carry = out >> 31 != 0 };
        },
    }
}

/// How the 5-bit shift amount of an instruction is meant (215's
/// shiftAmount(), backwards): for lsr and asr, 0 means 32. And `ror #0`
/// is a different shift altogether, "rotate right extended": one place,
/// through the carry flag, which makes a 33-bit rotation.
fn shiftByImmediate(kind: Shift, value: u32, amount: u5, carry_in: bool) Shifted {
    return switch (kind) {
        .lsl => barrelShift(.lsl, value, amount, carry_in),
        .lsr, .asr => barrelShift(kind, value, if (amount == 0) 32 else amount, carry_in),
        .ror => if (amount == 0)
            .{ .value = @as(u32, @intFromBool(carry_in)) << 31 | value >> 1, .carry = value & 1 != 0 }
        else
            barrelShift(.ror, value, amount, carry_in),
    };
}

const AluResult = struct {
    value: u32,
    /// The flags, if the instruction has its S bit.
    flags: Flags,
    /// false for tst, teq, cmp, cmn: they only set flags.
    writes: bool,
};

/// One data-processing operation: a <op> b. `flags` are the flags before,
/// and `shifter_carry` is the carry out of the barrel shifter that made b.
fn alu(op: Op, a: u32, b: u32, flags: Flags, shifter_carry: bool) AluResult {
    const sum: ?Sum = switch (op) {
        .add, .cmn => addWithCarry(a, b, false),
        .adc => addWithCarry(a, b, flags.c),
        .sub, .cmp => addWithCarry(a, ~b, true),
        .sbc => addWithCarry(a, ~b, flags.c),
        .rsb => addWithCarry(b, ~a, true), // "reverse subtract": b - a
        .rsc => addWithCarry(b, ~a, flags.c),
        else => null,
    };
    const writes = switch (op) {
        .tst, .teq, .cmp, .cmn => false,
        else => true,
    };
    if (sum) |s| {
        return .{ .value = s.value, .writes = writes, .flags = .{ .n = s.value >> 31 != 0, .z = s.value == 0, .c = s.carry, .v = s.overflow } };
    }
    const value = switch (op) {
        .@"and", .tst => a & b,
        .eor, .teq => a ^ b,
        .orr => a | b,
        .mov => b,
        .bic => a & ~b, // "bit clear"
        .mvn => ~b,
        else => unreachable,
    };
    // A logical operation: N and Z from the result, C from the shifter, V untouched.
    return .{ .value = value, .writes = writes, .flags = .{ .n = value >> 31 != 0, .z = value == 0, .c = shifter_carry, .v = flags.v } };
}
/// The addresses of labels. Filled in by the caller (216 does it from the
/// labels in a file).
/// Where a name was used: the address of the word that used it, and
/// whether that word IS the name's address (a `.word`, or a constant in
/// the literal pool) or an instruction that reaches it relative to pc.
const SymbolUse = struct { name: []const u8, site: u32, absolute: bool };

const Symbols = struct {
    map: std.StringHashMapUnmanaged(u32) = .empty,
    /// After error.UndefinedSymbol: the name that wasn't found.
    missing: []const u8 = "",
    /// Only the assembler of an *object file* sets this (229). Then every
    /// lookup is written down, with `site` and `absolute`, which say
    /// what is being assembled; and a name nobody has defined is no
    /// error. It reads as 0, for the linker to fill in later.
    uses: ?*std.ArrayList(SymbolUse) = null,
    uses_alloc: std.mem.Allocator = undefined,
    site: u32 = 0,
    absolute: bool = false,

    fn get(sy: *Symbols, name: []const u8) !u32 {
        if (sy.uses) |uses| {
            try uses.append(sy.uses_alloc, .{ .name = name, .site = sy.site, .absolute = sy.absolute });
            return sy.map.get(name) orelse 0;
        }
        return sy.map.get(name) orelse {
            sy.missing = name;
            return error.UndefinedSymbol;
        };
    }
};

fn parseReg(name: []const u8) ?u4 {
    const named = [_]struct { []const u8, u4 }{ .{ "sp", 13 }, .{ "lr", 14 }, .{ "pc", 15 }, .{ "fp", 11 }, .{ "ip", 12 } };
    for (named) |entry| {
        if (std.mem.eql(u8, name, entry[0])) return entry[1];
    }
    if (name.len < 2 or name[0] != 'r') return null;
    return std.fmt.parseInt(u4, name[1..], 10) catch null;
}

/// Reads operands, left to right.
const Scanner = struct {
    text: []const u8,
    at: usize = 0,

    /// The next character that isn't a space (0 at the end), not consumed.
    fn peek(sc: *Scanner) u8 {
        while (sc.at < sc.text.len and (sc.text[sc.at] == ' ' or sc.text[sc.at] == '\t')) sc.at += 1;
        return if (sc.at < sc.text.len) sc.text[sc.at] else 0;
    }

    /// Consumes `c` if it is next.
    fn eat(sc: *Scanner, c: u8) bool {
        if (sc.peek() != c) return false;
        sc.at += 1;
        return true;
    }

    fn need(sc: *Scanner, c: u8) !void {
        if (!sc.eat(c)) return error.BadOperand;
    }

    fn done(sc: *Scanner) bool {
        return sc.peek() == 0;
    }

    /// A run of letters, digits, '_', '.' and '$': a name or a number.
    fn word(sc: *Scanner) []const u8 {
        _ = sc.peek();
        const start = sc.at;
        while (sc.at < sc.text.len) : (sc.at += 1) {
            const c = sc.text[sc.at];
            if (!std.ascii.isAlphanumeric(c) and c != '_' and c != '.' and c != '$') break;
        }
        return sc.text[start..sc.at];
    }

    fn reg(sc: *Scanner) !u4 {
        return parseReg(sc.word()) orelse error.BadRegister;
    }

    /// 12, -12, 0x1f, or a character like 'a'. Returned as 32 bits.
    fn number(sc: *Scanner) !u32 {
        if (sc.eat('\'')) {
            if (sc.at + 1 >= sc.text.len or sc.text[sc.at + 1] != '\'') return error.BadNumber;
            sc.at += 2;
            return sc.text[sc.at - 2];
        }
        const negative = sc.eat('-');
        const v = std.fmt.parseInt(u32, sc.word(), 0) catch return error.BadNumber;
        return if (negative) 0 -% v else v;
    }

    /// A number, or a symbol's address.
    fn value(sc: *Scanner, syms: *Symbols) !u32 {
        const c = sc.peek();
        if (std.ascii.isDigit(c) or c == '-' or c == '\'') return sc.number();
        const name = sc.word();
        if (name.len == 0) return error.BadOperand;
        return syms.get(name);
    }
};

const Kind = union(enum) {
    data: Op,
    mul,
    mem: struct { load: bool, byte: bool },
    branch: struct { link: bool },
    swi,
};

const Mnemonic = struct { kind: Kind, s: bool = false, cond: Cond = .al };

const bases = [_]struct { []const u8, Kind }{
    .{ "and", .{ .data = .@"and" } },
    .{ "eor", .{ .data = .eor } },
    .{ "sub", .{ .data = .sub } },
    .{ "rsb", .{ .data = .rsb } },
    .{ "add", .{ .data = .add } },
    .{ "adc", .{ .data = .adc } },
    .{ "sbc", .{ .data = .sbc } },
    .{ "rsc", .{ .data = .rsc } },
    .{ "tst", .{ .data = .tst } },
    .{ "teq", .{ .data = .teq } },
    .{ "cmp", .{ .data = .cmp } },
    .{ "cmn", .{ .data = .cmn } },
    .{ "orr", .{ .data = .orr } },
    .{ "mov", .{ .data = .mov } },
    .{ "bic", .{ .data = .bic } },
    .{ "mvn", .{ .data = .mvn } },
    .{ "mul", .mul },
    .{ "ldrb", .{ .mem = .{ .load = true, .byte = true } } },
    .{ "strb", .{ .mem = .{ .load = false, .byte = true } } },
    .{ "ldr", .{ .mem = .{ .load = true, .byte = false } } },
    .{ "str", .{ .mem = .{ .load = false, .byte = false } } },
    .{ "bl", .{ .branch = .{ .link = true } } },
    .{ "b", .{ .branch = .{ .link = false } } },
    .{ "swi", .swi },
    .{ "svc", .swi }, // the modern name
};

fn parseCond(text: []const u8) ?Cond {
    if (std.mem.eql(u8, text, "hs")) return .cs; // "higher or same": another name for carry set
    if (std.mem.eql(u8, text, "lo")) return .cc;
    return std.meta.stringToEnum(Cond, text);
}

/// base name, then an optional "s", then an optional condition.
fn parseMnemonic(text: []const u8) ?Mnemonic {
    for (bases) |base| {
        if (!std.mem.startsWith(u8, text, base[0])) continue;
        var m: Mnemonic = .{ .kind = base[1] };
        var rest = text[base[0].len..];
        // Only data-processing instructions and mul can set the flags.
        const may_set_flags = m.kind == .data or m.kind == .mul;
        if (may_set_flags and rest.len > 0 and rest[0] == 's') {
            m.s = true;
            rest = rest[1..];
        }
        if (rest.len > 0) {
            // Whatever is left must be a condition. If it isn't, this
            // base name was the wrong guess: try the next one.
            m.cond = parseCond(rest) orelse continue;
        }
        return m;
    }
    return null;
}

/// How a constant shift amount is stored in 5 bits. lsl goes from 0 to 31.
/// The others go from 1 to 32 (a shift right by 0 would do nothing, so the
/// encoding 0 is reused to mean 32); ror stops at 31.
fn shiftAmount(kind: Shift, n: u32) !u5 {
    const max: u32 = switch (kind) {
        .lsl, .ror => 31,
        .lsr, .asr => 32,
    };
    if (n > max or (n == 0 and kind != .lsl)) return error.BadShift;
    return @truncate(n);
}

const Operand2 = struct { imm: bool, bits: u12 };

/// After the register rm: nothing, or ", lsl #n", or ", lsl rs".
fn parseShift(sc: *Scanner, rm: u4) !u12 {
    if (!sc.eat(',')) return shiftedReg(rm, .lsl, 0); // a plain register is "shifted left by 0"
    const kind = std.meta.stringToEnum(Shift, sc.word()) orelse return error.BadShift;
    if (sc.eat('#')) return shiftedReg(rm, kind, try shiftAmount(kind, try sc.number()));
    return shiftedByReg(rm, kind, try sc.reg());
}

fn parseOperand2(sc: *Scanner) !Operand2 {
    if (sc.eat('#')) {
        const v = try sc.number();
        return .{ .imm = true, .bits = encodeImm(v) orelse return error.ImmediateDoesNotFit };
    }
    return .{ .imm = false, .bits = try parseShift(sc, try sc.reg()) };
}

fn encodeData(sc: *Scanner, m: Mnemonic, op: Op) !u32 {
    switch (op) {
        .mov, .mvn => {
            const rd = try sc.reg();
            try sc.need(',');
            const op2 = try parseOperand2(sc);
            return dataProc(m.cond, op, m.s, rd, 0, op2.imm, op2.bits);
        },
        .tst, .teq, .cmp, .cmn => {
            const rn = try sc.reg();
            try sc.need(',');
            const op2 = try parseOperand2(sc);
            return dataProc(m.cond, op, true, 0, rn, op2.imm, op2.bits);
        },
        else => {
            const rd = try sc.reg();
            try sc.need(',');
            const rn = try sc.reg();
            try sc.need(',');
            const op2 = try parseOperand2(sc);
            return dataProc(m.cond, op, m.s, rd, rn, op2.imm, op2.bits);
        },
    }
}

/// The offset part of an address: #n, or rm, -rm, rm with a shift.
const Offset = union(enum) {
    imm: i32,
    reg: struct { up: bool, bits: u12 },
};

fn parseOffset(sc: *Scanner) !Offset {
    if (sc.eat('#')) return .{ .imm = @bitCast(try sc.number()) };
    const up = !sc.eat('-');
    return .{ .reg = .{ .up = up, .bits = try parseShift(sc, try sc.reg()) } };
}

fn encodeOffset(cond: Cond, m: Mem, offset: Offset) !u32 {
    switch (offset) {
        .imm => |n| {
            if (n < -4095 or n > 4095) return error.OffsetTooFar;
            return memImm(cond, m, n);
        },
        .reg => |r| return memReg(cond, m, r.up, r.bits),
    }
}

fn encodeMem(sc: *Scanner, cond: Cond, load: bool, byte: bool, addr: u32, syms: *Symbols) !u32 {
    var m: Mem = .{ .load = load, .byte = byte, .rd = try sc.reg(), .rn = 0 };
    try sc.need(',');
    if (!sc.eat('[')) {
        // A label: the word stored there. Its address is written as a
        // distance from pc, which reads as this instruction's address + 8.
        const target = try sc.value(syms);
        m.rn = PC;
        return encodeOffset(cond, m, .{ .imm = @bitCast(target -% (addr +% 8)) });
    }
    m.rn = try sc.reg();
    if (sc.eat(']')) {
        if (!sc.eat(',')) return memImm(cond, m, 0); // [rn]
        // [rn], offset: use rn as it is, then add the offset to it
        m.pre = false;
        return encodeOffset(cond, m, try parseOffset(sc));
    }
    // [rn, offset] or [rn, offset]!
    try sc.need(',');
    const offset = try parseOffset(sc);
    try sc.need(']');
    m.writeback = sc.eat('!');
    return encodeOffset(cond, m, offset);
}

/// Assembles one instruction, which will live at address `addr`.
fn encodeLine(line: []const u8, addr: u32, syms: *Symbols) !u32 {
    var sc: Scanner = .{ .text = line };
    const m = parseMnemonic(sc.word()) orelse return error.UnknownMnemonic;
    const encoded = switch (m.kind) {
        .data => |op| try encodeData(&sc, m, op),
        .mul => blk: {
            const rd = try sc.reg();
            try sc.need(',');
            const rm = try sc.reg();
            try sc.need(',');
            break :blk mulInsn(m.cond, m.s, rd, rm, try sc.reg());
        },
        .mem => |k| try encodeMem(&sc, m.cond, k.load, k.byte, addr, syms),
        .branch => |k| branch(m.cond, k.link, addr, try sc.value(syms)),
        .swi => blk: {
            _ = sc.eat('#');
            const n = try sc.number();
            if (n > 0xffffff) return error.BadNumber;
            break :blk swiInsn(m.cond, @intCast(n));
        },
    };
    if (!sc.done()) return error.BadOperand;
    return encoded;
}
/// The line without its comment: from `@` or `//` to the end, unless it
/// is inside quotes.
fn stripComment(line: []const u8) []const u8 {
    var quote: u8 = 0;
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        const c = line[i];
        if (quote != 0) {
            if (c == '\\') i += 1 else if (c == quote) quote = 0;
        } else if (c == '"' or c == '\'') {
            quote = c;
        } else if (c == '@' or (c == '/' and i + 1 < line.len and line[i + 1] == '/')) {
            return line[0..i];
        }
    }
    return line;
}

const Labelled = struct { name: []const u8, rest: []const u8 };

/// If the text starts with "name:", the name and what follows it.
fn takeLabel(text: []const u8) ?Labelled {
    var sc: Scanner = .{ .text = text };
    const name = sc.word();
    if (name.len == 0 or sc.at >= text.len or text[sc.at] != ':') return null;
    return .{ .name = name, .rest = std.mem.trim(u8, text[sc.at + 1 ..], " \t") };
}

/// The lines of a file, without comments or surrounding spaces.
const Lines = struct {
    it: std.mem.SplitIterator(u8, .scalar),
    number: usize = 0,

    fn init(source: []const u8) Lines {
        return .{ .it = std.mem.splitScalar(u8, source, '\n') };
    }

    fn next(l: *Lines) ?[]const u8 {
        const line = l.it.next() orelse return null;
        l.number += 1;
        return std.mem.trim(u8, stripComment(line), " \t\r");
    }
};

const Directive = enum { word, byte, ascii, asciz, p2align, balign, space, equ, ltorg, ignored };

fn parseDirective(name: []const u8) ?Directive {
    const table = [_]struct { []const u8, Directive }{
        .{ ".word", .word },
        .{ ".long", .word },
        .{ ".byte", .byte },
        .{ ".ascii", .ascii },
        .{ ".asciz", .asciz },
        .{ ".string", .asciz },
        .{ ".align", .p2align },
        .{ ".balign", .balign },
        .{ ".space", .space },
        .{ ".skip", .space },
        .{ ".equ", .equ },
        .{ ".set", .equ },
        .{ ".ltorg", .ltorg },
        .{ ".pool", .ltorg },
        .{ ".global", .ignored },
        .{ ".globl", .ignored },
        .{ ".text", .ignored },
        .{ ".data", .ignored },
        .{ ".section", .ignored },
        .{ ".type", .ignored },
    };
    for (table) |entry| {
        if (std.mem.eql(u8, name, entry[0])) return entry[1];
    }
    return null;
}

/// `addr`, moved up to the next multiple of `to` (a power of two).
fn alignUp(addr: u32, to: u32) u32 {
    return (addr + to - 1) & ~(to - 1);
}

/// How many comma-separated things follow. (The comma in ',' is a
/// character, not a separator.)
fn countItems(sc: *Scanner) u32 {
    const rest = sc.text[sc.at..];
    var count: u32 = 1;
    for (rest, 0..) |c, i| {
        const quoted = i > 0 and i + 1 < rest.len and rest[i - 1] == '\'' and rest[i + 1] == '\'';
        if (c == ',' and !quoted) count += 1;
    }
    return count;
}

/// The bytes of a quoted string, with \n, \t, \r, \0, \\ and \" decoded.
fn parseString(alloc: std.mem.Allocator, sc: *Scanner) ![]u8 {
    try sc.need('"');
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    while (sc.at < sc.text.len and sc.text[sc.at] != '"') : (sc.at += 1) {
        var c = sc.text[sc.at];
        if (c == '\\') {
            sc.at += 1;
            if (sc.at >= sc.text.len) return error.BadString;
            c = switch (sc.text[sc.at]) {
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                '0' => 0,
                '\\', '"' => sc.text[sc.at],
                else => return error.BadString,
            };
        }
        try out.append(alloc, c);
    }
    if (sc.at >= sc.text.len) return error.BadString;
    sc.at += 1;
    return out.toOwnedSlice(alloc);
}

const Literal = struct { head: []const u8, expr: []const u8 };

/// If the statement is a wish, "ldr r0, =something": the part before the
/// `=` and the something.
fn takeLiteral(text: []const u8) ?Literal {
    const comma = std.mem.indexOfScalar(u8, text, ',') orelse return null;
    const after = std.mem.trimStart(u8, text[comma + 1 ..], " \t");
    if (after.len == 0 or after[0] != '=') return null;
    return .{ .head = text[0 .. comma + 1], .expr = after[1..] };
}

/// What pass 1 learns.
const Layout = struct {
    syms: Symbols = .{},
    /// The address of each literal-pool word, in the order the wishes
    /// appear in the file.
    literals: std.ArrayList(u32) = .empty,
    end: u32 = 0,

    fn deinit(lay: *Layout, alloc: std.mem.Allocator) void {
        lay.syms.map.deinit(alloc);
        lay.literals.deinit(alloc);
    }
};

/// Pass 1: where is everything? `line` follows along, for error messages.
fn layout(alloc: std.mem.Allocator, source: []const u8, base: u32, line: *usize) !Layout {
    var lay: Layout = .{};
    errdefer lay.deinit(alloc);
    var addr = base;
    var waiting: u32 = 0; // wishes since the last pool
    var lines = Lines.init(source);
    while (lines.next()) |full| {
        line.* = lines.number;
        var text = full;
        while (takeLabel(text)) |l| {
            if (lay.syms.map.contains(l.name)) return error.DuplicateLabel;
            try lay.syms.map.put(alloc, l.name, addr);
            text = l.rest;
        }
        if (text.len == 0) continue;
        var sc: Scanner = .{ .text = text };
        const first = sc.word();
        if (first.len == 0 or first[0] != '.') {
            // an instruction
            if (takeLiteral(text) != null) waiting += 1;
            addr += 4;
            continue;
        }
        switch (parseDirective(first) orelse return error.UnknownDirective) {
            .word => addr += 4 * countItems(&sc),
            .byte => addr += countItems(&sc),
            .ascii, .asciz => |d| {
                const bytes = try parseString(alloc, &sc);
                defer alloc.free(bytes);
                addr += @intCast(bytes.len + @intFromBool(d == .asciz));
            },
            .p2align => addr = alignUp(addr, @as(u32, 1) << @intCast(if (sc.done()) 2 else try sc.number())),
            .balign => addr = alignUp(addr, try sc.number()),
            .space => addr += try sc.number(),
            .equ => {
                const name = sc.word();
                try sc.need(',');
                try lay.syms.map.put(alloc, name, try sc.number());
            },
            .ltorg => {
                addr = try placePool(alloc, &lay, addr, waiting);
                waiting = 0;
            },
            .ignored => {},
        }
    }
    lay.end = try placePool(alloc, &lay, addr, waiting);
    return lay;
}

/// Gives each of the `waiting` wishes a word, starting at the next
/// multiple of 4 from addr. Returns the address after the pool.
fn placePool(alloc: std.mem.Allocator, lay: *Layout, addr: u32, waiting: u32) !u32 {
    if (waiting == 0) return addr;
    var at = alignUp(addr, 4);
    for (0..waiting) |_| {
        try lay.literals.append(alloc, at);
        at += 4;
    }
    return at;
}

/// An assembled program: its bytes, and where its labels ended up.
const Program = struct {
    code: []u8,
    base: u32,
    syms: Symbols,

    fn deinit(p: *Program, alloc: std.mem.Allocator) void {
        alloc.free(p.code);
        p.syms.map.deinit(alloc);
    }

    fn word(p: *const Program, addr: u32) u32 {
        return std.mem.readInt(u32, p.code[addr - p.base ..][0..4], .little);
    }
};

fn appendWord(alloc: std.mem.Allocator, out: *std.ArrayList(u8), value: u32) !void {
    // ARM here is little-endian: the least significant byte comes first.
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, value, .little);
    try out.appendSlice(alloc, &bytes);
}

fn padTo(alloc: std.mem.Allocator, out: *std.ArrayList(u8), size: usize) !void {
    while (out.items.len < size) try out.append(alloc, 0);
}

/// Assembles `source` to run at address `base`. If it fails and
/// `err_line` isn't null, the line number of the mistake is put there.
fn assemble(alloc: std.mem.Allocator, source: []const u8, base: u32, err_line: ?*usize) !Program {
    return assembleNoting(alloc, source, base, err_line, null);
}

/// assemble(), for a file that is only part of a program (229): with a
/// list in `uses`, every use of a name is added to it, and names that
/// aren't defined in this file are let through.
fn assembleNoting(alloc: std.mem.Allocator, source: []const u8, base: u32, err_line: ?*usize, uses: ?*std.ArrayList(SymbolUse)) !Program {
    var line: usize = 0;
    defer if (err_line) |e| {
        e.* = line;
    };
    var lay = try layout(alloc, source, base, &line);
    defer lay.literals.deinit(alloc);
    errdefer lay.syms.map.deinit(alloc);
    lay.syms.uses = uses;
    lay.syms.uses_alloc = alloc;

    // Pass 2: the bytes. The address of the next byte is base + out.items.len.
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var wishes: std.ArrayList([]const u8) = .empty; // what each pool word should hold
    defer wishes.deinit(alloc);
    var granted: usize = 0; // pool words written so far
    var lines = Lines.init(source);
    while (lines.next()) |full| {
        line = lines.number;
        var text = full;
        while (takeLabel(text)) |l| text = l.rest;
        if (text.len == 0) continue;
        var sc: Scanner = .{ .text = text };
        const first = sc.word();
        const addr: u32 = base + @as(u32, @intCast(out.items.len));
        lay.syms.site = addr;
        lay.syms.absolute = false;
        if (first.len == 0 or first[0] != '.') {
            if (takeLiteral(text)) |lit| {
                // "ldr r0, =x" becomes "ldr r0, <address of its pool word>",
                // which 215 encodes as a pc-relative load.
                const pool_word = lay.literals.items[wishes.items.len];
                try wishes.append(alloc, lit.expr);
                var buf: [128]u8 = undefined;
                const rewritten = std.fmt.bufPrint(&buf, "{s} {d}", .{ lit.head, pool_word }) catch return error.LineTooLong;
                try appendWord(alloc, &out, try encodeLine(rewritten, addr, &lay.syms));
            } else {
                try appendWord(alloc, &out, try encodeLine(text, addr, &lay.syms));
            }
            continue;
        }
        switch (parseDirective(first).?) {
            .word => while (true) {
                lay.syms.site = base + @as(u32, @intCast(out.items.len));
                lay.syms.absolute = true;
                try appendWord(alloc, &out, try sc.value(&lay.syms));
                if (!sc.eat(',')) break;
            },
            .byte => while (true) {
                try out.append(alloc, @truncate(try sc.number()));
                if (!sc.eat(',')) break;
            },
            .ascii, .asciz => |d| {
                const bytes = try parseString(alloc, &sc);
                defer alloc.free(bytes);
                try out.appendSlice(alloc, bytes);
                if (d == .asciz) try out.append(alloc, 0);
            },
            .p2align => try padTo(alloc, &out, alignUp(addr, @as(u32, 1) << @intCast(if (sc.done()) 2 else try sc.number())) - base),
            .balign => try padTo(alloc, &out, alignUp(addr, try sc.number()) - base),
            .space => try padTo(alloc, &out, out.items.len + try sc.number()),
            .ltorg => granted = try writePool(alloc, &out, base, &lay, wishes.items, granted),
            .equ, .ignored => continue,
        }
        if (!sc.done()) return error.BadOperand;
    }
    _ = try writePool(alloc, &out, base, &lay, wishes.items, granted);
    std.debug.assert(base + out.items.len == lay.end); // the two passes must agree
    return .{ .code = try out.toOwnedSlice(alloc), .base = base, .syms = lay.syms };
}

/// Writes the pool words for the wishes not granted yet. Returns how
/// many have been granted now.
fn writePool(alloc: std.mem.Allocator, out: *std.ArrayList(u8), base: u32, lay: *Layout, wishes: []const []const u8, granted: usize) !usize {
    for (wishes[granted..], granted..) |expr, k| {
        try padTo(alloc, out, lay.literals.items[k] - base);
        var sc: Scanner = .{ .text = expr };
        lay.syms.site = lay.literals.items[k];
        lay.syms.absolute = true;
        try appendWord(alloc, out, try sc.value(&lay.syms));
        if (!sc.done()) return error.BadOperand;
    }
    return wishes.len;
}
const Access = enum { read, write, execute };
const Fault = struct { addr: u32, access: Access };

/// What happened in one step, when it wasn't just "an instruction ran".
const Event = union(enum) {
    ok,
    /// A `swi` instruction: a request to whoever is in charge.
    swi: u24,
    /// A word that is no instruction we know. Its address is still in pc.
    undefined: u32,
    /// Memory said no. pc still points at the instruction.
    fault: Fault,
};

fn bit(insn: u32, comptime n: u5) bool {
    return (insn >> n) & 1 != 0;
}

fn field(insn: u32, comptime low: u5) u4 {
    return @truncate(insn >> low);
}

const Cpu = struct {
    /// r[15] is the address of the instruction about to run.
    r: [16]u32 = @splat(0),
    flags: Flags = .{},

    /// A register's value as an instruction at address `pc` sees it.
    fn get(cpu: *const Cpu, n: u4, pc: u32) u32 {
        return if (n == PC) pc +% 8 else cpu.r[n];
    }

    /// Runs one instruction. `mem` is anything with
    ///     read(addr: u32, size: u3) !u32    and
    ///     write(addr: u32, size: u3, value: u32) !void
    /// where size is 1 (a byte) or 4 (a word).
    fn step(cpu: *Cpu, mem: anytype) Event {
        const pc = cpu.r[PC];
        const insn = mem.read(pc, 4) catch return .{ .fault = .{ .addr = pc, .access = .execute } };
        const cond = std.enums.fromInt(Cond, insn >> 28) orelse return .{ .undefined = insn };
        cpu.r[PC] = pc +% 4; // unless the instruction says otherwise
        if (!condPasses(cond, cpu.flags)) return .ok;

        const event: Event = if (field(insn, 24) == 0b1111)
            .{ .swi = @truncate(insn) }
        else if (insn >> 25 & 0b111 == 0b101)
            cpu.branchInsn(insn, pc)
        else if (insn & 0x0fc000f0 == 0x00000090)
            cpu.multiply(insn, pc)
        else switch (insn >> 26 & 0b11) {
            0b00 => cpu.dataProcessing(insn, pc),
            0b01 => cpu.loadStore(insn, pc, mem),
            else => .{ .undefined = insn },
        };
        if (event == .undefined or event == .fault) cpu.r[PC] = pc;
        return event;
    }

    fn branchInsn(cpu: *Cpu, insn: u32, pc: u32) Event {
        // bits 23..0 are a signed number of WORDS, counted from pc + 8
        const words: i24 = @bitCast(@as(u24, @truncate(insn)));
        const bytes: i32 = @as(i32, words) * 4;
        if (bit(insn, 24)) cpu.r[LR] = pc +% 4; // bl: where to come back to
        cpu.r[PC] = pc +% 8 +% @as(u32, @bitCast(bytes));
        return .ok;
    }

    fn multiply(cpu: *Cpu, insn: u32, pc: u32) Event {
        if (bit(insn, 21)) return .{ .undefined = insn }; // multiply-accumulate: not built
        const product = cpu.get(field(insn, 0), pc) *% cpu.get(field(insn, 8), pc);
        cpu.r[field(insn, 16)] = product;
        if (bit(insn, 20)) {
            cpu.flags.n = product >> 31 != 0;
            cpu.flags.z = product == 0;
        }
        return .ok;
    }

    fn dataProcessing(cpu: *Cpu, insn: u32, pc: u32) Event {
        const op: Op = @enumFromInt(field(insn, 21));
        const s = bit(insn, 20);
        var b: Shifted = undefined;
        if (bit(insn, 25)) {
            // a constant: 8 bits, anywhere. Its carry is its top bit, if it was rotated at all.
            const value = decodeImm(@truncate(insn));
            b = .{ .value = value, .carry = if (field(insn, 8) == 0) cpu.flags.c else value >> 31 != 0 };
        } else {
            const rm = cpu.get(field(insn, 0), pc);
            const kind: Shift = @enumFromInt(insn >> 5 & 0b11);
            if (bit(insn, 4)) {
                // shifted by the low byte of register Rs
                if (bit(insn, 7)) return .{ .undefined = insn };
                b = barrelShift(kind, rm, cpu.get(field(insn, 8), pc) & 0xff, cpu.flags.c);
            } else {
                b = shiftByImmediate(kind, rm, @truncate(insn >> 7), cpu.flags.c);
            }
        }
        const result = alu(op, cpu.get(field(insn, 16), pc), b.value, cpu.flags, b.carry);
        // cmp and friends exist only to set flags; without S they are other instructions
        if (!result.writes and !s) return .{ .undefined = insn };
        if (s) cpu.flags = result.flags;
        if (result.writes) cpu.r[field(insn, 12)] = result.value; // into r15, this is a jump
        return .ok;
    }

    fn loadStore(cpu: *Cpu, insn: u32, pc: u32, mem: anytype) Event {
        const pre = bit(insn, 24); // P
        const up = bit(insn, 23); // U
        const size: u3 = if (bit(insn, 22)) 1 else 4; // B
        const writeback = bit(insn, 21); // W
        const load = bit(insn, 20); // L
        const rn = field(insn, 16);
        const rd = field(insn, 12);

        var offset: u32 = insn & 0xfff;
        if (bit(insn, 25)) {
            // a register offset, shifted by a constant
            if (bit(insn, 4)) return .{ .undefined = insn };
            offset = shiftByImmediate(@enumFromInt(insn >> 5 & 0b11), cpu.get(field(insn, 0), pc), @truncate(insn >> 7), cpu.flags.c).value;
        }
        const base = cpu.get(rn, pc);
        const moved = if (up) base +% offset else base -% offset;
        // [rn, #n] uses the moved address. [rn], #n uses rn as it was.
        const addr = if (pre) moved else base;
        // rn itself changes for [rn], #n and for [rn, #n]!
        const updates_rn = !pre or writeback;

        if (load) {
            const value = mem.read(addr, size) catch return .{ .fault = .{ .addr = addr, .access = .read } };
            if (updates_rn) cpu.r[rn] = moved;
            cpu.r[rd] = value;
        } else {
            mem.write(addr, size, cpu.get(rd, pc)) catch return .{ .fault = .{ .addr = addr, .access = .write } };
            if (updates_rn) cpu.r[rn] = moved;
        }
        return .ok;
    }

    /// Steps until something other than .ok happens. null: `limit`
    /// instructions went by and nothing did.
    fn run(cpu: *Cpu, mem: anytype, limit: usize) ?Event {
        for (0..limit) |_| {
            const event = cpu.step(mem);
            if (event != .ok) return event;
        }
        return null;
    }
};

const uart_base: u32 = 0x10000000;

/// The whole computer, so far: RAM from address 0, and a UART.
const Board = struct {
    ram: []u8,
    alloc: std.mem.Allocator,
    /// Every byte the program has sent.
    uart_out: std.ArrayList(u8) = .empty,
    /// Bytes on their way to the program.
    uart_in: []const u8 = "",

    fn init(alloc: std.mem.Allocator, ram_size: usize) !Board {
        const ram = try alloc.alloc(u8, ram_size);
        @memset(ram, 0);
        return .{ .ram = ram, .alloc = alloc };
    }

    fn deinit(b: *Board) void {
        b.alloc.free(b.ram);
        b.uart_out.deinit(b.alloc);
    }

    /// Copies a program into RAM.
    fn load(b: *Board, addr: u32, bytes: []const u8) void {
        @memcpy(b.ram[addr..][0..bytes.len], bytes);
    }

    fn read(b: *Board, addr: u32, size: u3) !u32 {
        if (addr >= uart_base) {
            switch (addr - uart_base) {
                // status: always ready to send (bit 0); bit 1 when input is waiting
                4 => return 1 | @as(u32, @intFromBool(b.uart_in.len > 0)) << 1,
                8 => {
                    if (b.uart_in.len == 0) return 0;
                    const byte = b.uart_in[0];
                    b.uart_in = b.uart_in[1..]; // reading the register takes the byte
                    return byte;
                },
                else => return error.NoDevice,
            }
        }
        if (size == 1) {
            if (addr >= b.ram.len) return error.NoDevice;
            return b.ram[addr];
        }
        // a word must sit at a multiple of 4
        if (addr % 4 != 0 or @as(usize, addr) + 4 > b.ram.len) return error.NoDevice;
        return std.mem.readInt(u32, b.ram[addr..][0..4], .little);
    }

    fn write(b: *Board, addr: u32, size: u3, value: u32) !void {
        if (addr == uart_base) return b.uart_out.append(b.alloc, @truncate(value));
        if (size == 1) {
            if (addr >= b.ram.len) return error.NoDevice;
            b.ram[addr] = @truncate(value);
            return;
        }
        if (addr % 4 != 0 or @as(usize, addr) + 4 > b.ram.len) return error.NoDevice;
        std.mem.writeInt(u32, b.ram[addr..][0..4], value, .little);
    }
};
/// hi, ls, ge, lt, gt, le (conditions 8 to 13): 217's table, as Verilog.
const cond_cases =
    \\      8: pass = c && !z;
    \\      9: pass = !c || z;
    \\      10: pass = (n == v);
    \\      11: pass = (n != v);
    \\      12: pass = !z && (n == v);
    \\      13: pass = z || (n != v);
;

const cond_module =
    \\module arm_cond(input [3:0] cond, input n, input z, input c, input v, output reg pass);
    \\  always @* begin
    \\    case (cond)
    \\      0: pass = z;
    \\      1: pass = !z;
    \\      2: pass = c;
    \\      3: pass = !c;
    \\      4: pass = n;
    \\      5: pass = !n;
    \\      6: pass = v;
    \\      7: pass = !v;
    \\
++ cond_cases ++
    \\
    \\      14: pass = 1;
    \\      default: pass = 0;
    \\    endcase
    \\  end
    \\endmodule
    \\
;

/// What goes into the adder for each subtracting operation. The defaults
/// (x = a, w = b, carry_in = 0) are already right for ADD and CMN, and
/// ADC is done for you. `begin ... end` groups several statements.
const adder_inputs =
    \\      SUB, CMP: begin w = ~b; carry_in = 1; end
    \\      SBC: begin w = ~b; carry_in = c_in; end
    \\      RSB: begin x = b; w = ~a; carry_in = 1; end
    \\      RSC: begin x = b; w = ~a; carry_in = c_in; end
;

/// The result and flags of an arithmetic operation, from the 33-bit sum.
/// Overflow (217): the result's sign differs from the sign of BOTH adder
/// inputs. `^` is XOR, on single bits here.
const adder_flags =
    \\      y = sum[31:0];
    \\      c = sum[32];
    \\      v = (x[31] ^ y[31]) & (w[31] ^ y[31]);
;

const alu_module =
    \\module arm_alu(
    \\  input [3:0] op, input [31:0] a, input [31:0] b,
    \\  input c_in, input v_in,      // the C and V flags before
    \\  input shifter_carry,         // the barrel shifter's carry out
    \\  output reg [31:0] y, output n, output z, output reg c, output reg v,
    \\  output writes                // 0 for tst, teq, cmp, cmn
    \\);
    \\  localparam AND = 0, EOR = 1, SUB = 2, RSB = 3, ADD = 4, ADC = 5, SBC = 6, RSC = 7,
    \\             TST = 8, TEQ = 9, CMP = 10, CMN = 11, ORR = 12, MOV = 13, BIC = 14, MVN = 15;
    \\  reg [31:0] x, w;      // the adder's two inputs
    \\  reg carry_in;
    \\  reg arithmetic;
    \\  reg [32:0] sum;
    \\  always @* begin
    \\    x = a; w = b; carry_in = 0; arithmetic = 1;
    \\    case (op)
    \\      ADD, CMN: begin end
    \\      ADC: carry_in = c_in;
    \\
++ adder_inputs ++
    \\
    \\      default: arithmetic = 0;
    \\    endcase
    \\    sum = {1'b0, x} + {1'b0, w} + {32'b0, carry_in};
    \\    if (arithmetic) begin
    \\
++ adder_flags ++
    \\
    \\    end else begin
    \\      case (op)
    \\        AND, TST: y = a & b;
    \\        EOR, TEQ: y = a ^ b;
    \\        ORR: y = a | b;
    \\        MOV: y = b;
    \\        BIC: y = a & ~b;
    \\        default: y = ~b;       // MVN
    \\      endcase
    \\      c = shifter_carry;
    \\      v = v_in;
    \\    end
    \\  end
    \\  assign n = y[31];
    \\  assign z = (y == 0);
    \\  assign writes = (op[3:2] != 2'b10);   // opcodes 8 to 11 only set flags
    \\endmodule
    \\
;

/// Shifts right by n, where n is 1 to 255 (0 was dealt with above).
/// LSR: zeros come in. Below 32 the last bit out is value[n - 1]; at
/// exactly 32 it is value[31]; beyond that it's 0. The result is 0 from
/// 32 up.
/// ASR: copies of the sign bit come in. From 32 up, the result is the
/// sign bit 32 times and the carry is the sign bit.
/// LSL, just above in the module, is the pattern to follow.
const right_shifts =
    \\        LSR: begin
    \\          out = (n < 32) ? value >> n : 0;
    \\          c_out = (n <= 32) ? value[n - 1] : 0;
    \\        end
    \\        ASR: begin
    \\          if (n < 32) begin
    \\            out = $signed(value) >>> n;
    \\            c_out = value[n - 1];
    \\          end else begin
    \\            out = {32{value[31]}};
    \\            c_out = value[31];
    \\          end
    \\        end
;

const shifter_module =
    \\module arm_shifter(
    \\  input [1:0] kind, input [31:0] value, input [7:0] amount,
    \\  input from_insn,   // the amount is an instruction's 5-bit field, where 0 is special
    \\  input c_in, output reg [31:0] out, output reg c_out
    \\);
    \\  localparam LSL = 0, LSR = 1, ASR = 2, ROR = 3;
    \\  reg [7:0] n;
    \\  always @* begin
    \\    n = amount;
    \\    if (from_insn && amount == 0 && (kind == LSR || kind == ASR)) n = 32;
    \\    out = value;       // the defaults: a shift by 0 changes nothing
    \\    c_out = c_in;
    \\    if (from_insn && amount == 0 && kind == ROR) begin
    \\      out = {c_in, value[31:1]};   // rrx: one place right, through the carry
    \\      c_out = value[0];
    \\    end else if (n != 0) begin
    \\      case (kind)
    \\        LSL: begin
    \\          out = (n < 32) ? value << n : 0;
    \\          c_out = (n <= 32) ? value[32 - n] : 0;
    \\        end
    \\
++ right_shifts ++
    \\
    \\        ROR: begin
    \\          out = (value >> n[4:0]) | (value << (6'd32 - n[4:0]));
    \\          c_out = out[31];
    \\        end
    \\      endcase
    \\    end
    \\  end
    \\endmodule
    \\
;

const datapath_modules = cond_module ++ alu_module ++ shifter_module;
/// A random program of data-processing and multiply instructions, as
/// assembly source: `.word` lines, with a swi at the end. Registers r0 to
/// r7 are the playground.
fn randomProgram(alloc: std.mem.Allocator, seed: u64, count: usize, comptime with_memory: bool) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    var out: std.Io.Writer.Allocating = .init(alloc);
    errdefer out.deinit();
    // some starting values: constants that fit 8 bits anywhere, some inverted
    for (0..8) |reg| {
        try out.writer.print(" {s} r{d}, #0x{x}\n", .{ if (rand.boolean()) "mov" else "mvn", reg, std.math.rotr(u32, rand.int(u8), 2 * rand.uintLessThan(u32, 16)) });
    }
    if (with_memory) try out.writer.writeAll(" mov r8, #5\n mov r11, #0x4000\n mov r10, #0x8000\n");
    for (0..count) |_| {
        const cond: u32 = if (rand.uintLessThan(u8, 3) == 0) rand.uintLessThan(u32, 14) else 14;
        const reg = struct {
            fn pick(r: std.Random) u32 {
                return r.uintLessThan(u32, 8);
            }
        }.pick;
        var word: u32 = cond << 28;
        const roll = rand.uintLessThan(u8, 100);
        if (with_memory and roll < 30) {
            const load: u32 = rand.uintLessThan(u32, 2);
            const byte: u32 = rand.uintLessThan(u32, 2);
            word |= 1 << 26 | byte << 22 | load << 20 | reg(rand) << 12;
            switch (rand.uintLessThan(u8, 3)) {
                // [r11, #n]: a fixed base
                0 => word |= 1 << 24 | 1 << 23 | 11 << 16 | (if (byte == 1) rand.uintLessThan(u32, 1024) else 4 * rand.uintLessThan(u32, 256)),
                // [r11, r8, lsl #2]: r8 stays 5
                1 => word |= 1 << 25 | 1 << 24 | 1 << 23 | 11 << 16 | 2 << 7 | 8,
                // r10 wanders: [r10, #n]! and [r10], #n, up and down, in whole words
                else => {
                    const pre: u32 = rand.uintLessThan(u32, 2);
                    word |= pre << 24 | rand.uintLessThan(u32, 2) << 23 | pre << 21 | 10 << 16 | 4 * rand.uintLessThan(u32, 16);
                },
            }
        } else if (roll < 40) {
            const rd = reg(rand);
            var rm = reg(rand);
            if (rm == rd) rm = (rd + 1) % 8;
            word |= rand.uintLessThan(u32, 2) << 20 | rd << 16 | reg(rand) << 8 | 0b1001 << 4 | rm;
        } else {
            const op = rand.uintLessThan(u32, 16);
            const compare = op >= 8 and op <= 11;
            const s: u32 = if (compare) 1 else rand.uintLessThan(u32, 2);
            const rd: u32 = if (compare) 0 else reg(rand);
            const rn: u32 = if (op == 13 or op == 15) 0 else reg(rand);
            word |= op << 21 | s << 20 | rn << 16 | rd << 12;
            word |= switch (rand.uintLessThan(u8, 3)) {
                0 => 1 << 25 | rand.uintLessThan(u32, 4096), // a constant
                1 => rand.uintLessThan(u32, 32) << 7 | rand.uintLessThan(u32, 4) << 5 | reg(rand), // shifted by a constant
                else => reg(rand) << 8 | rand.uintLessThan(u32, 4) << 5 | 1 << 4 | reg(rand), // shifted by a register
            };
        }
        try out.writer.print(" .word 0x{x:0>8}\n", .{word});
    }
    try out.writer.writeAll(" swi 0\n");
    return out.toOwnedSlice();
}
const sys_base: u32 = 0x20000000;

const Cause = enum(u32) { none = 0, syscall = 1, timer = 2, bad_instruction = 3, fault = 4 };

/// No memory management: every address is what it says. (234 has a
/// better one.)
const NoMmu = struct {
    fn translate(_: *NoMmu, addr: u32, _: bool) !u32 {
        return addr;
    }
    fn readReg(_: *NoMmu, _: u32) !u32 {
        return error.NoDevice;
    }
    fn writeReg(_: *NoMmu, _: u32, _: u32) !void {
        return error.NoDevice;
    }
    fn switched(_: *NoMmu) void {}
};

/// A computer with a kernel mode: 218's processor and board, plus the
/// mode, the trap machinery, and an Mmu that decides which addresses
/// user code may use.
fn Machine(comptime Mmu: type) type {
    return struct {
        const M = @This();

        cpu: Cpu = .{},
        board: *Board,
        mmu: Mmu = .{},
        /// The mode. The machine starts in kernel mode.
        user: bool = false,
        vector: u32 = 0,
        cause: Cause = .none,
        saved_pc: u32 = 0,
        saved_user: bool = false,
        saved_flags: Flags = .{},
        other_sp: u32 = 0,
        fault_addr: u32 = 0,
        timer: u32 = 0,
        /// The kernel wrote to the `return` register during this step,
        /// and what it wrote.
        returning: bool = false,
        frame: u32 = 0,

        /// The bus, as the processor sees it. This is what Cpu.step()
        /// reads and writes through.
        fn read(m: *M, addr: u32, size: u3) !u32 {
            if (m.user) return m.board.read(try m.mmu.translate(addr, false), size);
            if (addr < sys_base or addr >= sys_base + 0x1000) return m.board.read(addr, size);
            return switch (addr - sys_base) {
                0x00 => m.vector,
                0x04 => @intFromEnum(m.cause),
                0x08 => m.saved_pc,
                0x0c => @intFromBool(m.saved_user),
                0x10 => m.other_sp,
                0x14 => m.fault_addr,
                0x1c => m.timer,
                0x20 => @as(u32, @intFromBool(m.saved_flags.n)) << 3 | @as(u32, @intFromBool(m.saved_flags.z)) << 2 |
                    @as(u32, @intFromBool(m.saved_flags.c)) << 1 | @intFromBool(m.saved_flags.v),
                else => |reg| m.mmu.readReg(reg),
            };
        }

        fn write(m: *M, addr: u32, size: u3, value: u32) !void {
            if (m.user) return m.board.write(try m.mmu.translate(addr, true), size, value);
            if (addr < sys_base or addr >= sys_base + 0x1000) return m.board.write(addr, size, value);
            switch (addr - sys_base) {
                0x00 => m.vector = value,
                0x08 => m.saved_pc = value,
                0x0c => m.saved_user = value & 1 != 0,
                0x10 => m.other_sp = value,
                0x18 => {
                    m.returning = true;
                    m.frame = 0;
                },
                0x24 => {
                    m.returning = true;
                    m.frame = value;
                },
                0x1c => m.timer = value,
                0x20 => m.saved_flags = .{ .n = value & 8 != 0, .z = value & 4 != 0, .c = value & 2 != 0, .v = value & 1 != 0 },
                else => |reg| try m.mmu.writeReg(reg, value),
            }
        }

        /// Into the kernel. cpu.r[PC] already says where the trapped
        /// code should continue.
        fn trap(m: *M, cause: Cause) void {
            m.cause = cause;
            m.saved_pc = m.cpu.r[PC];
            m.saved_user = m.user;
            m.saved_flags = m.cpu.flags;
            m.user = false;
            std.mem.swap(u32, &m.cpu.r[SP], &m.other_sp);
            m.cpu.r[PC] = m.vector;
        }

        /// And back out.
        fn trapReturn(m: *M) !void {
            if (m.frame != 0) {
                // a whole set of user registers, from the kernel's memory
                var words: [17]u32 = undefined;
                for (&words, 0..) |*w, n| w.* = try m.board.read(m.frame + 4 * @as(u32, @intCast(n)), 4);
                @memcpy(m.cpu.r[0..13], words[0..13]);
                m.other_sp = words[13];
                m.cpu.r[LR] = words[14];
                m.saved_pc = words[15];
                m.saved_flags = .{ .n = words[16] & 8 != 0, .z = words[16] & 4 != 0, .c = words[16] & 2 != 0, .v = words[16] & 1 != 0 };
                m.saved_user = true;
            }
            m.user = m.saved_user;
            m.cpu.flags = m.saved_flags;
            // the stacks swap back only if we really change mode
            if (m.user) std.mem.swap(u32, &m.cpu.r[SP], &m.other_sp);
            m.cpu.r[PC] = m.saved_pc;
            m.mmu.switched();
        }

        /// One instruction, or one trap. Returns r0 when the machine
        /// stops (a swi in kernel mode), and null while it runs.
        fn step(m: *M) !?u32 {
            if (m.user and m.timer != 0) {
                m.timer -= 1;
                if (m.timer == 0) {
                    // time is up, BEFORE the instruction at pc: it runs
                    // when the program is resumed
                    m.trap(.timer);
                    return null;
                }
            }
            const event = m.cpu.step(m);
            if (event == .ok) {
                if (m.returning) {
                    m.returning = false;
                    m.trapReturn() catch return error.KernelFault;
                }
                return null;
            }
            if (!m.user) {
                // Trouble in the kernel itself: there is nobody to tell.
                return switch (event) {
                    .swi => m.cpu.r[0],
                    .fault => error.KernelFault,
                    else => error.KernelBadInstruction,
                };
            }
            switch (event) {
                .swi => m.trap(.syscall),
                .undefined => m.trap(.bad_instruction),
                .fault => |f| {
                    m.fault_addr = f.addr;
                    m.trap(.fault);
                },
                .ok => unreachable,
            }
            return null;
        }

        fn run(m: *M, limit: usize) !u32 {
            for (0..limit) |_| {
                if (try m.step()) |result| return result;
            }
            return error.RanTooLong;
        }
    };
}

/// User code may use everything except the system registers.
const GuardOnly = struct {
    fn translate(_: *GuardOnly, addr: u32, _: bool) !u32 {
        if (addr >= sys_base and addr < sys_base + 0x1000) return error.Forbidden;
        return addr;
    }
    fn readReg(_: *GuardOnly, _: u32) !u32 {
        return error.NoDevice;
    }
    fn writeReg(_: *GuardOnly, _: u32, _: u32) !void {
        return error.NoDevice;
    }
    fn switched(_: *GuardOnly) void {}
};

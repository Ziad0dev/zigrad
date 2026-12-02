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

//@export v_machine
/// Is this an instruction 218's emulator doesn't know? Its step() says
/// so, in this order: condition 1111 (whatever else the word says);
/// otherwise, only if the condition passes (`pass`): a multiply with
/// bit 21 set (`is_mul`); a data-processing instruction (`is_dp`) that
/// neither writes (`alu_writes`) nor has the S bit (`s_bit`); one whose
/// operand is a register (bit 25 clear) shifted by a register (bit 4)
/// with bit 7 set; a load or store (`is_mem`) with a register offset
/// (bit 25) and bit 4 set; bits 27..25 = 100 (ldm, stm); and bits
/// 27..26 = 11 that aren't a swi (`is_swi`).
const machine_undefined = ⟪"(insn[31:28] == 4'b1111) || (pass && ((is_mul && insn[21]) || (is_dp && !alu_writes && !s_bit) || (is_dp && !insn[25] && insn[4] && insn[7]) || (is_mem && insn[25] && insn[4]) || (insn[27:25] == 3'b100) || (insn[27:26] == 2'b11 && !is_swi)))"|||???⟫;

/// The body of the task take_trap(why, resume_at): 233's trap(). The
/// cause becomes `why`; saved_pc, `resume_at`; saved_user, the mode;
/// saved_flags, the four flags as one 4-bit value {fn, fz, fc, fv}. Then
/// kernel mode, the two stack pointers swap, and pc goes to the vector.
//⟪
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
//|||
const machine_trap = ???;
//⟫

/// The body of the task leave_trap(sp_now): 233's trapReturn(). The mode
/// comes back from saved_user and the flags from saved_flags; if that
/// mode is user, the stacks swap again, where the sp of the kernel is
/// `sp_now` (what r[13] holds once this instruction is done); and pc
/// goes to saved_pc.
//⟪
const machine_return =
    \\      user <= saved_user;
    \\      {fn, fz, fc, fv} <= saved_flags;
    \\      if (saved_user) begin
    \\        r[13] <= other_sp;
    \\        other_sp <= sp_now;
    \\      end
    \\      pc <= saved_pc;
;
//|||
const machine_return = ???;
//⟫

/// The FETCH state. First the timer: in user mode, if it isn't 0, it
/// counts down by one, and if it was 1 (so it reaches 0 now), that is a
/// trap (TIMER), resuming at this very pc, and a finished step
/// (`retired <= 1`): no fetch. Otherwise, if `fault` (the mmu refused pc
/// itself), fault_addr is pc, a trap (FAULT) resuming at pc, and also a
/// finished step. Otherwise on to EXEC.
//⟪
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
//|||
const machine_fetch = ???;
//⟫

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
//@end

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

//@include verilog_sim
//@include arm_enc
//@include arm_alu
//@include arm_asm_line
//@include arm_asm
//@include arm_emu
//@include v_datapath
//@include cpu_fuzz
//@include machine

# Integrator notes: `machine` track (Part IX: joining the machine)

Exercises **280–284** close the two seams left open at the end of Part VII: running the C operating system (237) on the Verilog processor instead of the Zig emulator, and moving the SD card driver and FAT filesystem from Zig on the host into C compiled by your own compiler and running on the machine.

## README.md chapter-table rows

Add a new section (or append under the Part VII / Part IX heading; chapter numbers below assume chapter 48 follows chapter 47 — adjust if another track inserts chapters before Part IX):

```markdown
## Part IX: joining the machine

Part VII left two seams on purpose: its kernel ran on the Zig emulator rather than the Verilog processor, and its storage stack was Zig on your own computer. These five exercises close both seams.

| Chapter | Exercises | You learn |
|---|---|---|
| 48. The OS on gates | 280–282 | kernel and user mode, banked `sp`, traps, `return`/`resume` and an instruction timer in Verilog, co-simulated step by step against 233's `Machine`; wiring 234's TLB (as a priority encoder) into the Verilog processor's MMU interface; booting 237's C kernel on the gates with word-at-a-time assembly `memset`/`memcpy` and measuring real cycle costs per trap |
| 49. Storage in C | 283–284 | an SD card SPI driver in the course's own C dialect (CRC-7, command frames, timeouts, block reads/writes) running on the machine against 238's card model; FAT16 in C on top of it (BPB layout, cluster chains, reads, creates, deletes), cross-checked both ways against 239's Zig implementation |
```

## README.md prose & learning-path updates

- **Part VII "Where each layer runs" paragraph** (`README.md`, lines 173): update the two simplifications note to point to Part IX (280–284) — the privileged processor + TLB now run in Verilog (280–282), and the SD driver + FAT filesystem now run in C on the machine (283–284); only the network stack and browser remain Zig on the host.
- **Learning paths table** (`README.md`, line 82):
  ```markdown
  | understand the machine underneath (gates, a CPU in Verilog, a C compiler, an operating system, TCP) | Part VII (209–245), then Part IX (280–284) to boot the kernel on your gates and run storage in C. Needs none of the earlier parts, only the Zig that 001–010 teach |
  ```
- **Exercise count**: update total count (+5 exercises: 280–284) when all tracks are merged.

## RESOURCES.md entries

Under `## From the transistor up [chapters 42–47]` (extend bracket to `[chapters 42–49]` or add a short note):

- [From the Transistor to the Web Browser](https://github.com/geohot/fromthetransistor), George Hotz — the outline Part VII and Part IX follow.
- [The RISC-V Instruction Set Manual, Volume II: Privileged Architecture](https://github.com/riscv/riscv-isa-manual) — free, open specification; its `mtvec`/`mepc`/`mcause`/`mtval`/`mret` trap registers are the clean modern counterpart to 280's system registers and `return`. [chapter 48]
- [Operating Systems: Three Easy Pieces](https://pages.cs.wisc.edu/~remzi/OSTEP/), Arpaci-Dusseau — free; chapters on limited direct execution, paging, and TLBs match 280–282's measured trap, page-fault, and context-switch cycle costs. [chapter 48]
- [SD Physical Layer Simplified Specification](https://www.sdcard.org/downloads/pls/) and Microsoft's *FAT: General Overview of On-Disk Format* (FAT32/FAT16 spec) — the protocol and on-disk layout implemented in C in 283–284. [chapter 49]

## project/README.md week-map lines

None — this track extends Part VII (hardware / OS / storage), not 10-411.

## What the integrator must know

1. **Touch to `tools/templates/237_address_spaces.zig`**: added `//@export vm_kernel` … `//@end` markers around the kernel C source (`flush_tlb` through `user_lib_c`) so `282_kernel_on_gates.zig` can `//@include vm_kernel` without duplicating 237's kernel. `237`'s generated files (`exercises/`, `hard/`, `solutions/`) are unchanged functionally and verified with `tools/verify.sh 237` and `tools/check_holes.py 237`.
2. **`build.zig`**: appended the `// ── Part IX: joining the machine (machine)` block (`280_modes_in_gates.zig` through `284_fat_in_c.zig`) right after `c7_checkpoint_part_seven.zig`, per `BRIEF.md`.
3. **`tools/mutants_ok.txt`**: appended equivalent-mutant entries for `280_modes_in_gates` (1), `281_mmu_in_gates` (5), `283_sd_from_c` (2), and `284_fat_in_c` (1); verified with `python3 tools/check_allowlist.py`.
4. **Cross-track dependencies**: none — 280–284 only `//@include` existing Part VII exports (plus `vm_kernel` exported from 237, and `v_machine`, `v_tlb`, `sd_c`, `fat_c` exported within 280–284).
5. **Icarus Verilog**: 280, 281, and 282 simulate Verilog via `iverilog` (in the Nix dev shell) and skip cleanly if `iverilog` is absent, matching 209–223.

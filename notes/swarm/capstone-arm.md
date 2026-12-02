# capstone-arm: notes for the integrator

Track: Part V's compiler ported to Part VII's ARM, the end of Part VIII.
Exercises 276–279, plus `project/FINAL_PROJECTS.md` (a new file this
track owns). Branch `swarm/capstone-arm`.

## A shared-tool change: gen.py (its own commit, 93d1263)

An indented `//@include` is now indented to match its line, so it can
sit inside `const arm = struct { ... };` and the file stays `zig fmt`
clean. This is needed because Part V and Part VII both declare `Op` and
`Literal` at top level, and Zig rejects that in one file (it also rejects
a nested declaration whose name shadows an outer one). Includes at
column 0, which is every existing one, are unchanged: regenerating
changed no file, and `verify.sh` passed on all 254 before the commit.

What this means for other tracks: inside a file that uses `ml` and
`arm`, no top-level name, and no local in your code, may equal a name in
either namespace (for example `t`, `one`, `Op`, `buildProgram`). That is
why 276–279 use `testing` rather than `t`.

The README's "Maintaining the exercises" paragraph should get this
sentence after the one about `//@include`: "An indented `//@include` is
indented to match, so two parts whose names collide can each go in their
own `const ns = struct { ... };` (276–279 put Part V in `ml` and Part VII
in `arm`)."

## README: chapter table (Part VIII; renumber the chapter to fit)

| Chapter | Exercises | You learn |
|---|---|---|
| NN. Your compiler, on your computer | 276–279 | floats as Q16.16 fixed point, with a 64-bit product built from a 32-bit `mul` and a cycle meter checked against the Verilog CPU; DIV and MOD without a divider: shifts, magic multiplies proven exact by 185's bounds, or libc's `__divsi3`; a backend from 199's linearized UOps to ARM assembly, with live intervals, linear-scan register allocation and spilling; a 4-8-3 MLP on the Verilog CPU, matching the emulator to the cycle, and a roofline for a machine you built |

A paragraph for under the table: "Part V's compiler meets Part VII's
machine, which is 10-411's 'port it to unusual hardware' in miniature.
The ARM has no FPU, no divider and 64 KB of RAM, and each exercise deals
with one of those gaps. Every cycle count comes from a meter that the
tests check against the Verilog CPU in Icarus Verilog."

## README: learning paths

Add to the "build an ML compiler" row: "…, and Part VIII's 276–279 to
port it to the computer of Part VII." Optional new row: "| port a
compiler to new hardware | 181–199, then 214–230, then 276–279 |".

## RESOURCES.md entries

Under "Performance, kernels and hardware", or a new "## Compiling for
small machines [chapter NN]":

- [CMSIS-NN: Efficient Neural Network Kernels for Arm Cortex-M CPUs](https://arxiv.org/abs/1801.06601) (Lai et al., 2018): how real microcontroller ML does fixed-point kernels. [276, 279]
- [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) (Jacob et al., 2017): the integer-only inference that TFLite uses. [276]
- [TensorFlow Lite Micro](https://arxiv.org/abs/2010.08678) (David et al., 2020) and [MCUNet](https://arxiv.org/abs/2007.10319) (Lin et al., 2020): ML in kilobytes of memory. [279]
- [Division by Invariant Integers using Multiplication](https://gmplib.org/~tege/divcnst-pldi94.pdf) (Granlund and Montgomery, PLDI 1994): the magic-number division in 277.
- Linear Scan Register Allocation (Poletto and Sarkar, TOPLAS 1999), [doi:10.1145/330249.330250](https://doi.org/10.1145/330249.330250): the allocator in 278. (ACM's page returns 403 to automated fetches, so this link wasn't fetched. The DOI is the paper's.)
- Roofline (Williams, Waterman and Patterson, CACM 2009), [doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785): if 044 doesn't list it already. [279] (Same note about ACM.)

Every link was fetched on 2026-12-02 except the two ACM DOIs. The arXiv
titles and authors match what is written above. The PDFs (Granlund,
Halide, Triton) loaded with HTTP 200, but their titles couldn't be read
from the binary.

## project/README.md

Replace the "Weeks 12–14" ideas list's first bullet, or add after it:

- **This course's own hardware:** Part VIII (276–279) ports the compiler to Part VII's ARM, which has no FPU, no divider and 64 KB of RAM, and runs an MLP on the Verilog CPU. It is a worked example of the whole project, and [FINAL_PROJECTS.md](FINAL_PROJECTS.md) lists extensions of it.

And at the end of that section: "**[FINAL_PROJECTS.md](FINAL_PROJECTS.md)**
has concrete, three-week projects: hardware ports, papers to implement
(with links), and compiler research. Each says what done means and how
to verify it."

Also worth updating there, from 10-411.com as read on 2026-12-02:
- proposal due Monday, April 12, 10 AM;
- code, reproducible results and a short report due Friday, April 30,
  10 AM;
- the project is 20% of the grade on the site and 25% in the gist (the
  gist had 204 revisions, last active December 1, 2026).

## Measured (this machine, solutions, in the dev shell)

- `__fixmul`: 13 instructions, 26 cycles, plus 2 for the `bl`. An int
  `mul` is 2. The meter matched Icarus Verilog exactly (100
  instructions, 215 cycles, in 276's harness).
- DIV and MOD together by a constant: 4 cycles as a shift, 21 as a magic
  multiply, 4641 as a call to libc's `__divsi3` through `__floordiv`.
- (3,4)@(4,5) matmul cycles, by number of registers 0–8: 8137, 7317,
  6347, 6052, 5877, 5192, 5162, 5116, 4935. The results are
  bit-identical at every count.
- MLP 4-8-3, batch 6: 28084 cycles on the emulator, largest error
  1.8e-4 against the interpreter (proven bound 1.5e-3), same classes.
  Batch 2 on the Verilog CPU: 4394 instructions and 9673 cycles, equal
  to the emulator's, with the logits in r0–r5.
- Roofline (roof = max(3·words_in + 2·words_out, 24·muls + 2·adds)):
  elementwise x*w+x on 256 elements, 12862 cycles (52% of the roof);
  16x16 row sums, 4794 (17%); 8x8x8 matmul, 37041 (36%). Inlining
  `__fixmul` gives 11838, 4794 and 34993: exactly 4 cycles saved per
  multiply.
- 64 KB: the MLP image is 2676 bytes. A 64-256-10 MLP is 80008 bytes
  and is refused.

## Open issues

- 279's Verilog test takes a few seconds in Icarus. It skips cleanly
  without `iverilog`, the same way 211–223 do.
- The backend rejects RECIP, CAST and ALLOCs larger than one element,
  with a clear message. Float division is left as a project in
  FINAL_PROJECTS.md.
- Six mutants are allowlisted in `tools/mutants_ok.txt`, each with its
  reason. They are boundary comparisons that can't change behaviour,
  and a swapped `@max`.

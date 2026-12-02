# memory-gpu track: notes for the integrator

Branch `swarm/memory-gpu`. Exercises 253–258 (259 unused). Facts about
10-411 were read on 2026-12-02: 10-411.com, and the syllabus gist at
revision bc18ad83 ("last active December 1, 2026"). tinygrad facts were
checked against the pinned commit 411dd8d.

Note: the site and the gist now disagree on the order of weeks 7 and 8. The
site has week 7 "Memory hierarchies, kernels, and threading" (CPU, `LOCAL`,
multithreading; its example is a CPU range with `axis=LOCAL`) and week 8
"GPUs" (`GLOBAL`, tensor cores, flash attention; example with
`device=GPU`). The gist has week 7 "GPUs & Threads & Hardware Accelerators"
(BARRIER, axistype LOOP/GLOBAL/LOCAL, addrspace GLOBAL/LOCAL/ALU) and week 8
"Memory Hierarchies & Multithreading & Fast Kernels" (axis types LOOP,
UPCAST, THREAD; flash attention). project/README follows the site, so the
lines below do too. project/README's week 9 ("GPUs, part 2: tensor cores,
flash attention") is now inside the site's week 8.

## build.zig

One block, after `c7_checkpoint_part_seven.zig`, headed
`// ── Part VIII: memory hierarchies, threads and GPUs, from the compiler (memory-gpu)`.

## README chapter table rows

Chapter numbers depend on the autodiff track's chapter (246–252); these
assume it is chapter 48.

| Chapter | Exercises | You learn |
|---|---|---|
| 49. The compiler meets the memory hierarchy | 253–256 | LOCAL axes as the GPU block, chosen the way tinygrad's heuristic does (expand axes first), with GLOBAL and LOCAL ranges from the block and thread index; GROUP: a reduce split across a block through shared memory, with the barriers placed by rule (read after write, write after read) and the store gated; staging tiles in shared memory, ordered by stride so the copies coalesce, and measuring whether it pays; LOCAL on the CPU as threads, and split_reduceop for reductions |
| 50. Tensor cores and flash attention, from the compiler | 257–258 | the TC opt: tinygrad's tensor cores written as data (fragment bit layouts), 205's layouts derived from them, M/N/K matching, and `mma.sync` kernels with several tiles per warp; the online softmax found by a pass over attention's reductions, one pass over the keys instead of three |

Part heading suggestion, if Part VIII gets an intro line: "Part VI wrote
GPU kernels by hand; here the compiler writes them."

## Learning paths

- "write fast kernels": append `, then 253–258`.
- "build an ML compiler (10-411)": after "Part VI (201–208) for GPUs", add
  "and 253–258 for the compiler's own memory hierarchy, threads, tensor
  cores and flash attention".

## RESOURCES.md

Under "Performance, kernels and hardware":

- [tinygrad's hand-coded heuristic](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/codegen/opt/heuristic.py): the rules 253 and 254 implement (local axes, grouping), and the TC opt's caller. Read it after chapter 49. [chapters 38, 49, 50]
- [tinygrad's tensor core descriptions](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/renderer/tc.py): every tensor core as fragment bit layouts, the data 257 derives its indexes from. [chapter 50]
- [Flash-Decoding (Dao, Haziza, Massa, Sizov, 2023)](https://crfm.stanford.edu/2023/10/12/flashdecoding.html): splitting attention's keys across threads and merging the partial softmax states with the same rescale; the next step after 258. [chapter 50]

Existing entries to extend: the PTX ISA line's chapters `[chapters 39, 40]`
-> `[chapters 39, 40, 50]`; Simon Boehm's matmul article -> add 49.

Under "Papers":

| [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) (2018) | 206, 258 |
| [FlashAttention-2](https://arxiv.org/abs/2307.08691) (2023) | 206, 258 |

(and the existing FlashAttention row: `095, 206` -> `095, 206, 258`).

## project/README week map

Replace the "Build" lists' last items / add these lines:

Week 7 (Memory hierarchies, kernels and multithreading), heading becomes
`(196–200, 253–256, 044–048, 151–155, 161–165)`, Build gains:
- `LOCAL` on the CPU as threads, and `split_reduceop` so reductions can be threaded too (256).

Week 8 (GPUs), heading becomes `(198, 201–208, 253–258, 077–080, 095, 106–108, 166–168)`, Build gains:
- `GLOBAL` and `LOCAL` axes chosen by the compiler, tinygrad's way (253), `GROUP` reductions with barriers (254), and tiles staged in shared memory (255).
- Tensor cores from the compiler: the TC opt and fragment layouts as index maths (257).
- Flash attention from the attention graph: the online softmax as a fusion pass (258).

If week 9 is folded into week 8 to follow the site, move 205–207 there too.

## Measured on this machine (for the integrator's information)

All on this machine's NVIDIA GPU (compute capability 8.0 or newer) and
CPU, under the swarm's `Nice=19`, `CPUWeight=idle` runs while other
tracks were also running, so the CPU numbers in particular are noisy.

- 253, 2048² f32 matmul from the compiler: 1 thread per block 0.03
  TFLOPS; tinygrad's locals (16×8 block) 1.50; locals 16×16 + 4×4 upcast
  5.89 TFLOPS. For comparison on the same GPU: 204's hand-written naive
  1.28, tiled 2.07, blocked 4.81; 208's compiler output 1.15 (at 1024²).
- 254, 2048 row sums of 8192: one thread per row 0.574 ms (117 GB/s);
  group top=true (tinygrad's choice) 0.534 ms (126 GB/s); group
  top=false 0.178 ms (377 GB/s). tinygrad's top=True split is
  uncoalesced on a GPU; the exercise asks students to predict this.
- 255, staging in shared memory: without upcast 1.51 -> 1.80 TFLOPS;
  with the 4×4 upcast 5.89 -> 5.43 (TK 16) and 4.76 (TK 32). On this GPU
  the L1 cache already captures the reuse; staging pays only without
  register blocking. Reported honestly in the exercise ("Predict...").
  Before ordering tile ranges by stride, the staged kernels ran at 0.65
  and 2.42 TFLOPS (uncoalesced copies, bank conflicts).
- 256, CPU, 8 threads (power of two below the core count): 512² matmul
  measured 13.1 -> 20.5 GFLOPS in one run and 43.7 -> 29.6 in another (the
  machine was busy with other tracks); sum of 2^24: 3.2 -> 6.9 GB/s with
  split_reduceop and threads. Needs a quiet re-measurement.
- 257, 2048² matmul on tensor cores from the compiler (f32 loads, f16
  multiplies): 1×1 tiles per warp 5.04 TFLOPS (205's hand-written
  kernel: 4.99), 2×2 9.86, 2×4 12.79, 4×4 4.87 (register spills).
- 258, attention N=4096, d=64, one thread per row: fused (online) 31.7
  ms, unfused (three passes) 63.7 ms. 206's hand-written kernels on the
  same GPU: naive 8.13 ms, flash 3.68 ms. The compiler's kernel has too
  few threads (one per row); the exercise says so and names the fix.

## Things to know

- 253 exports `gpu_kernel` (renderGpu, GpuKernel with Hooks, GpuRun,
  toGlobal, localOpts, loadsOf, isExpandAxis). 254 exports
  `group_reduce`. Both are new export names; no existing template was
  changed. 254–257 include `gpu_kernel`.
- 256's split_reduceop needs the partial sums realized: our scheduler has
  no `.contiguous()`, so the partials are passed to `schedule` as an extra
  output (192's rule 1). Explained in the exercise.
- 258 uses its own tiny expression type for attention's reductions, because
  10-411's UIR (and Part V) has no EXP2 op. It includes only `cuda`.
- Equivalent mutants added to tools/mutants_ok.txt (3, with reasons).
- Open: 259 is free. A natural next exercise is splitting 258's keys
  across threads (FlashDecoding) or applying 255's staging to 258.

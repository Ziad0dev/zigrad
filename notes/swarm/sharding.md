# Track: sharding (exercises 260–264)

Part VIII, chapter "Multiple devices and sharding": the compiler itself
handles sharding, on Part V's real UOps. Numbered 48 below, the first
chapter after Part VII's 47; renumber if other Part VIII tracks come first.

Sources, read December 2, 2026:
- 10-411.com, week 9: "Multiple GPUs and sharding. Scale up training jobs
  by using `DEVICE` to partition tensors and their computation across GPUs."
  No UIR example for this week yet.
- The technical gist (last active December 1, 2026) has no multi-device
  week at all right now: its week list stops at "Weeks 7: GPUs & Threads",
  "8: Memory Hierarchies", "9–11: Real Models". So the exercises follow
  the site's sentence and tinygrad's implementation at 411dd8d.
- tinygrad 411dd8d: `tinygrad/schedule/multi.py` (UNSHARD, multi_pm,
  alu/reduce/reshape/shrink/pad_multi, shard_subview, copy_multi),
  `tinygrad/schedule/allreduce.py` (handle_allreduce: naive, ring,
  all2all; the 256,000-element and >2-device ring threshold),
  `UOp.shard/_shard/unshard/_axis_after` in `uop/ops.py`,
  `Tensor.shard`, `examples/beautiful_mnist_multigpu.py`, and the
  tensor-parallel shard rules in `tinygrad/llm/model.py`. The experiment
  quoted in 261 (`NAIVE ALLREDUCE 2x6 | dtypes.f32` for a sum over the
  sharded axis, none for the other axis) was run in the dev shell on
  `DEV=CPU` with devices `CPU:0`, `CPU:1`.

## README: chapter table

A new part, after Part VII (the integrator may already have a Part VIII
heading from other tracks; this is one row of it):

```markdown
## Part VIII: the rest of 10-411

| Chapter | Exercises | You learn |
|---|---|---|
| 48. Multiple devices and sharding | 260–264 | a sharded tensor as UOps: one program over a device RANGE, and selecting a device by substitution; how ALU, movement ops and REDUCE move the sharded axis, and when a reduce needs an all-reduce; lowering the all-reduce to copies and kernels, naive and ring, and what each moves; data-parallel training and a Megatron MLP through the compiler, checked against one device |
```

Learning paths: the 10-411 row ("build an ML compiler") should add
`and 48 (260–264) for multiple devices` after Part VI. The "everything"
row's range changes with the integrator's final count.

Part VIII intro line, if one is wanted: "These exercises simulate N
devices on your CPU: each has its own memory and runs its own kernels
through Part V's scheduler and interpreter, so they run everywhere."

## RESOURCES.md entries

Under "Training at scale":

```markdown
- [tinygrad's multi.py](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/schedule/multi.py) and [allreduce.py](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/schedule/allreduce.py): how tinygrad shards, at the commit the course was checked against: UNSHARD, the rules per op, and the naive and ring all-reduce as COPYs and ALU ops. [chapter 48]
- [Bringing HPC techniques to deep learning (Andrew Gibiansky)](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/): the ring all-reduce explained with pictures, and why its cost doesn't grow with the number of GPUs. [chapters 20, 48]
- [NCCL collective operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html): AllReduce, ReduceScatter and AllGather as the real libraries define them. [chapter 48]
- [How to Scale Your Model: sharded matrices](https://jax-ml.github.io/scaling-book/sharding/): the same propagation rules, in JAX's notation: which shardings of a matmul need which collective. [chapter 48]
```

(The existing How to Scale Your Model line could just get chapter 48
added instead of the last entry; either is fine.)

Papers table:

```markdown
| [GSPMD: General and Scalable Parallelization for ML Computation Graphs](https://arxiv.org/abs/2105.04663) (2021) | 260–262 |
```

and change the existing Megatron-LM row's exercises from `138` to
`138, 264`.

All links checked (HTTP 200) on December 2, 2026; GitHub returned 503
now and then and 200 on retry.

## project/README.md week map

The site now numbers this week 9 (week 8 is GPUs, week 10 formal
verification, week 11 LLM-based optimization). project/README.md still
has it as week 10, from the November 4 revision; the spec-sync track (or
the integrator) owns the renumbering. The line for this week, wherever
it lands:

```markdown
### Week 9. Multiple GPUs and sharding (260–264, 053, 109, 138–140)

**Spec:** "Scale up training jobs by using `DEVICE` to partition tensors and their computation across GPUs." In tinygrad this is a RANGE with `AxisType.DEVICE`, `UNSHARD`, `MSELECT`/`MSTACK`, `ALLREDUCE` and `COPY`.

**Build:**
- A sharded tensor as one program over a device range, and device i's program by substitution (260).
- Propagation rules for ALU, movement and REDUCE, with the all-reduce inserted where a reduce pops the sharded axis (261).
- The all-reduce lowered to copies and kernels, naive and ring (262, after 109).
- Data-parallel training (263) and a Megatron MLP (264) through the compiler, checked against one device; tensor and pipeline parallelism and ZeRO by hand (138–140).

These exercises simulate several devices on the CPU. Real ones need two GPUs and peer copies.

**Done when:** training on two devices matches training on one (bit for bit on integer data, within rounding on floats), every device's weights stay identical, and it is faster on real hardware.
```

## For the integrator

- build.zig: one block after `c7_checkpoint_part_seven.zig`, headed
  `// ── Part VIII, chapter 48: multiple devices and sharding (sharding)`.
- New exports: `multi_core` (260), `multi_rules` (261),
  `allreduce_plans` (262), `data_parallel` (263), `tensor_parallel`
  (264). 260–264 include Part V's exports up to `kernels` (and 262 also
  `render_c`). Nothing in Part V or any shared snippet was changed.
- Our Op enum (182) has no UNSHARD, ALLREDUCE, COPY, MSELECT or MSTACK.
  Rather than edit 182 (which every Part V exercise includes), UNSHARD is
  a Zig struct (`Multi`: local UOp, axis, device RANGE), ALLREDUCE a
  recorded `Collective`, and COPY a plan step. 260's header says so. If a
  later track adds those ops to 182, these exercises could move onto them.
- The optional multi-context CUDA exercise was not written: on one GPU,
  several contexts or streams would add driver plumbing without teaching
  anything the CPU simulation doesn't (no peer links, no real bandwidth to
  measure), and 201–208 already cover the driver.
- No hardware numbers are claimed: traffic counts in 262 are derived and
  tested exactly (naive N(N-1)n numbers, ring 2(N-1)n; equal at N = 2).

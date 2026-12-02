# Final project: your own ML compiler

The project follows **[10-411: Compilers for Machine Learning](https://10-411.com/)**, George Hotz's course at Carnegie Mellon (Spring 2027), its **[technical syllabus](https://gist.github.com/geohot/4768597d9dc536446ee2d5de1f29e89d)**, which specifies the compiler week by week, and its weekly assignments (so far, the **[week 1 PDF](https://10-411.com/assignments/week1.pdf)**). You build a compiler from scratch over eleven weeks, starting with elementwise programs and ending with LLM-driven kernel optimization. Then you spend three weeks on a project of your own.

All three documents are drafts and still change often: the gist had over 60 revisions in October and November 2026. **This guide was checked on December 2, 2026** against 10-411.com, the gist's revision `bc18ad8` of November 25, 2026 (its latest), and the week 1 PDF of November 19, 2026. When they disagree with this page, they win. When 10-411.com and the gist disagree with each other (the order of weeks 7 and 8, the grading split), this page follows 10-411.com, the course's own page.

## First: the rules, if you're taking 10-411 for credit

10-411's policy: AI "may help explain concepts, debug code you wrote, and write tests or tooling. It may not write or rewrite your compiler implementation." Disclose its use. And: "Study existing compilers, but do not copy their implementations."

Everything in this repository was written with AI. That includes `minicompiler.zig` and the compiler pieces of Part V: the UOp, the UIR parser and interpreter, the week 1 compiler (190a), rangeify, the renderers. So for credit:

- **Use the exercises to understand**, then close them and write your own.
- **Write your own oracle** (an interpreter). In 10-411 it's part of the week 1 compiler, not tooling.
- **Writing tests and tooling is allowed.** 190 and 190b are practice for the tests, and `week1/grade.sh` is tooling.

If you're following along on your own, none of this binds you. It's still the best way to learn.

## The format: UIR

Every student's compiler, in any language, reads the same text format. Tests are shared through it. tinygrad reads and writes it too (`tinygrad/uop/uir.py`, "(mostly) studentgrad compatible", added November 2026), which makes it a free second opinion on your parser. Exercises 186–190 build a parser, a printer and an interpreter for it, and 190a is the week 1 compiler, to the letter of the PDF.

```
# gemm_256x256.uir
%0 = buffer 65536 dtype=f32 slot=0
%1 = buffer 65536 dtype=f32 slot=1
%2 = reshape %0 [256 256 1]
%3 = reshape %1 [256 1 256]
%4 = mul %2 %3
%5 = reduce %4 op=add pop=1
```

One line per UOp: `%name = op srcs key=value`. Each test ends in an `assert`, like the site's week 3 example:

```
%buf = extern 3 slot=0 dtype=f32
%i = range 3 slot=0
%write = store (index %buf %i) (cast %i dtype=f32)
%done = end %write %i
%test = assert (after %buf %done) [0.0 1.0 2.0]
```

Week 1's grammar is small and strict (190a). A line is `%x = op atom... key=value...` or `%x = atom`, and an atom is a `%name`, an int (`-7`, `0xff`, `007`), `true`, `false`, or a `[stack]` of atoms. `const` is not an op: you write the literal. Later weeks add more: the site's examples use nested `(op srcs args)`, float literals from week 3, and `{ %a = ... %b = ... }` blocks, whose value is their last line ("lexical scopes", week 6). 186 parses all of that, the way tinygrad does.

Six conventions trip people up (182, 190a):

- **Shapes act at the front.** `STACK` adds a leading axis. `EXPAND` *adds* leading axes; it doesn't stretch size-1 ones. `INDEX` and `REDUCE pop=k` remove leading axes. To reduce another axis, `PERMUTE` it to the front first.
- **Shape arguments are srcs**, a CONST or a STACK of CONSTs: `reshape %x [2 2]`. `PAD` and `SHRINK` take two, the offsets and the sizes.
- **`[]` is VOID, the scalar shape**, not an empty stack: `param []` and `extern []` are scalars, and `extern 3` has three elements.
- **A test's memory is an `extern`**: memory handed in from outside at a slot, like a pointer argument to a C function. A `buffer` is memory the program owns.
- **Literals have their own dtype in 10-411**: `7` is an i32 and `true` a bool, so `add 1 true` is rejected. (tinygrad's literals are weak instead, 181, so `add %i32 1` is an i32 there. The spec doesn't say yet how an int literal meets an f32 in week 3: write floats as floats, `1.0`.)
- **`DIV` and `MOD` are floor division, like Python's**, and `x DIV 0` is `-1`, so `x MOD 0` is `x` (183). C's `/` truncates instead, and tinygrad's `DIV` by 0 gives 0.

## How tests are graded

From the week 1 PDF. Your compiler is one program:

```
./compile [<file> ...]
```

It prints one line per file, `<outcome> <path>`, with one space and the path as given. The outcome is decided in this order, and a test file's name says which one it expects:

| Outcome | When | File name |
|---|---|---|
| `OVERBUDGET` | over 4096 bytes (before parsing); 100 or more distinct nodes, or 300 or more src edges (right after parsing) | `overbudget_...` |
| `REJECTED` | doesn't parse, or breaks a dtype, shape, bounds or scope rule | `rejected_...` |
| `OVERBUDGET` | static cost of 1,000,000 or more (after validation, before running) | `overbudget_...` |
| `MISMATCH` | runs, and the assert's two sides differ | `mismatch_...` |
| `MATCH` | runs, and they're equal | anything else |

**Bounds** are checked before anything runs: every `INDEX` must fit its axis for every value its inputs can take, and every `CALL` argument must fit its `PARAM`'s limits (`param [] [0 2] ...`). **Cost** charges each distinct node once, so hash-consing is part of the spec, and a `CALL` pays 1 plus its body's cost.

`week1/` has a test suite of 76 files, one per edge case (floor division, DIV by 0, i32 wraparound, SHL by `y MOD 32`, bool bounds, MOD, SHL and WHERE bounds, scopes, limits, shared cost, the byte, node and edge limits, grammar errors), and a grader that works with any compiler, in any language:

```sh
project/week1/grade.sh ./compile                                # your compiler
project/week1/grade.sh "zig run solutions/190a_week_one.zig --" # the course's
```

## Week by week

Each week below has what the spec adds, what to build, the exercises that teach it, and when you're done. Weeks follow the 10-411.com schedule; op lists come from the gist.

### Week 1. UOps and rewrites (181–187, 190a–190b, 021–025, 071–072, 156–158)

**Spec:** "Hash-consed graphs, elementwise operations, lambda calculus, and bounds checking."
- `UOp(op, src, arg)`, hash-consed, with recursive properties `dtype` (void, bool, i32), `shape`, `cost` and `bounds`.
- Ops: `CONST`, `PARAM`/`CALL` ("lambda calculus"), `STACK`, `INDEX`, `CAST` (between int and bool), `ADD`/`MUL`/`MAX`/`XOR`, `CMPLT` (gives bool), `SHL`/`DIV`/`MOD` (i32 only), `WHERE`, and `ASSERT` (tests only).
- Shapes have rank 0 or 1, and ALU ops take scalars. Inputs can only be `STACK` or `CONST` until week 4. The rewrite engine "runs" programs as an interpreter.

**Build:**
- The UOp with its dtype and shape rules (181, 182) and the exact ALU semantics (183).
- `CALL` by substitution (184) and `bounds` (185).
- A rewrite engine with constant folding and symbolic simplification (025, 156, 072, 191's `symbolic`).
- A UIR parser and printer (186, 187).
- The whole assignment, as graded: limits, validation, bounds, scopes and cost (190a). Then ten tests that break other compilers (190b).

**Done when:** `week1/grade.sh ./compile` passes all 76 files, your own ten tests pass on your compiler, and parse(print(x)) gives back x.

### Week 2. Loads, stores and memory (185, 188, 188a, 023, 041–043, 050, 159)

**Spec:** "Introduce external buffers, loads, stores, and memory ordering."
- Properties: `addrspace` (GLOBAL, ALU), `accesses`, `storage_base`.
- Ops: `BUFFER` (global, never inside a call), `ALLOC` (call-scoped, like `float a[10]`), `SHRINK(offset, shape)` with a symbolic offset, `LOAD`/`STORE`, and `AFTER(buf, <store>)`. The site's tests take their memory as `extern`.
- "Loads and stores must be fully ordered for programs to be valid." They are also bounds checked, never out of range.

**Build:**
- Memory, with `AFTER` as the only thing that orders a read after a write (188).
- The three properties, and the ordering check that rejects a program with a race (188a).
- The bounds check, done at compile time with `bounds` (185).
- Toposort and render loopless C (023, 041, 042), plus a runtime (043, 052).

**Done when:** the site's week 2 example passes (store 7 into `extern []`, `after`, `load`, `assert` 7), and a load that doesn't `AFTER` its store is rejected.

### Week 3. Loops, floats, rendering and runtime (183, 188, 195, 019–020, 052, 076)

**Spec:** "Introduce ranges, floats, render and execute C programs, and express matrix multiplication and convolutions."
- Ops: `RANGE` (src is the end, arg names it: `range 3 slot=0`), `END` (srcs are a passthrough and the ranges), and, with f32, `RECIP` and `BITCAST` (f32 to i32 and back, no shape change).
- Properties: `ranges`, `ended_ranges`; dtype adds f32.
- "If you still have an interpreter at this point, it's time to write a renderer." This is also the first week you'll likely need the rewrite engine, to order the ranges.

**Build:** loops in the interpreter (188), `BITCAST` (183), then render loops to C, compile and run them (195).

**Done when:** the week 3 example passes (store `cast %i dtype=f32` at `index %buf %i` for `i` in 0..3, then assert `[0.0 1.0 2.0]`). Hand-written GEMM and convolution programs should match the oracle.

### Week 4. Rangeify, reduce and materialization (191–194, 012, 017, 040, 081)

**Spec:** "Rank > 0 ALU operations are now allowed. Lower shapes to loops, add reductions and staging, and decide what to materialize." Ops: `REDUCE` (an op and an axis count), `STAGE` (a temporary buffer) and `EXPAND`. "Rangeify removes shapes from all ops."

**Build:**
- Movement ops as index maths on ranges (191).
- The rangeify walk that decides which values get buffers (192).
- Lowering to `STORE`/`INDEX`/`END`/`AFTER` (193).
- The cost check that removes cheap buffers, and kernels as `CALL`s (194).

**Done when:** the week 4 example passes (`add [1 2 3] (expand 1 3)`, then `reduce op=add pop=1`, is 9), and you can predict the kernel count of any graph. Softmax over a batch of rows should be three kernels (tinygrad needs only two for a single vector: the divide joins the scalar sum's kernel).

### Week 5. Movement ops (189, 191, 009–014, 073–074, 147–150)

**Spec:** "Reshape, permute, and pad. Rank > 1 shapes are now allowed."
- `RESHAPE`/`PERMUTE`/`PAD`; `FLIP` is a composite.
- `STACK` takes arbitrary inputs, and `SHRINK` takes `STACK`s in its params.
- Autodiff works on pure shape graphs only: not `STORE`, `CALL`, `AFTER`, `RANGE` or `END`.
- "Here you will run Qwen", and learn Taylor expansions for `SIN`/`LOG2`/`EXP2`/`SQRT` (147–150): they aren't ALU ops in this spec.

**Build:** movement ops in the interpreter (189) and in rangeify (191). GEMMs and convolutions now fall out of reshape, expand, permute and reduce (189's tests, 195).

**Done when:** the week 5 example passes (`reshape`, `permute [1 0]`, `index 1 0` is 2), then a small real LLM matches a reference's tokens.

### Week 6. Autodiff and speed (246–251, 026–036, 065–070, 103–104, 110, 177, 196–197)

**Spec:** "Differentiate f32 values, use lexical scopes and file-backed buffers, train on MNIST, and run LLM/ResNet inference."
- Ops: `GRADIENT`/`DETACH`. The site's example: `%dx = gradient %loss %x` for `%loss = reduce (mul %x %x) op=add pop=2` is `2*x`, inside a `{ }` block.
- `url=` and `sha256=` on buffers, to read weights from disk: `extern [2 2] slot=0 dtype=f32 url=data/x.bin`.
- "In week 6, timing starts to really matter."

**Build:**
- `GRADIENT` as a rewrite into more UOps: tinygrad's `compute_gradient`, one rule per op (246), movement ops and `REDUCE` (247).
- The backward pass through rangeify and the renderer like any other graph, compiled once (248).
- The optimizer as graph, with in-place `ASSIGN` and its hazard checks (249).
- MNIST through your compiler (250) and a ResNet block for inference (251).
- FLOP counting (177), and the first fast CPU kernels: split and upcast (196, 197).

**Done when:**
- The site's week 6 example passes (the gradient of `sum(x * x)` at `[1 0]` is 6.0).
- MNIST trains through your compiler: 250 reaches 98% on 28×28 generated digits in 300 steps, and real MNIST is a `url=` buffer away.
- A pretrained model's inference matches a reference (251 checks a ResNet block against an f64 reference).

### Week 7. Memory hierarchies, kernels and threading (196–200, 253–256, 044–048, 151–155, 161–165)

**Spec:** "CPU memory hierarchies, kernels, LOCAL, and multithreading." Ranges get an axis type (`LOOP`, `UPCAST`, `THREAD`, and `LOCAL`: `range 4 slot=0 axis=LOCAL`), and a kernel is an `END` you `call`. The bar is state-of-the-art-competitive C for GEMMs, reduces and convolutions. This week pauses for spring break.

**Build:**
- `UPCAST` as register blocking (197): from 3 to 85 GFLOPS on a 256² matmul, measured on one desktop CPU; measure yours.
- Linearize with tinygrad's priorities (199).
- BEAM search over real compiled kernels (200).
- `LOCAL` on the CPU as threads, and `split_reduceop` so reductions can be threaded too (256, after 162).

**Done when:** the week 7 example passes, and a 256×256 matmul runs at least 10× faster than your first version. Compare with a BLAS library: benchmark it, don't call it.

### Week 8. GPUs (198, 201–208, 253–258, 077–080, 095, 106–108, 166–170)

**Spec:** "GLOBAL, tensor cores, flash attention, and competitive CUDA/HIP code." Buffers and calls take `device=GPU`, and kernels map ranges to `axis=GLOBAL` and `axis=LOCAL`. The gist's GPU week (its week 7) adds a `BARRIER` op and the `LOCAL` address space. Performance is graded from this week on.

**Build:**
- The driver path, the way tinygrad does it (201), and fitting axes to the grid (198).
- Coalescing (202), reductions (203), tiled and register-blocked GEMMs (204), `mma.sync` (205), flash attention (206) and blocked convolution (207) by hand, then your compiler's kernels on the GPU (208).
- `GLOBAL` and `LOCAL` axes chosen by the compiler, tinygrad's way (253), `GROUP` reductions with barriers (254), and tiles staged in shared memory (255).
- Tensor cores from the compiler: the TC opt and fragment layouts as index maths (257).
- Flash attention from the attention graph: the online softmax as a fusion pass (258).

Measure everything: 202 gives your GPU's real bandwidth and FLOPs.

**Done when:** the week 8 example passes on the GPU, the fuzz test passes on the GPU backend, and a large matmul is competitive with PyTorch on the same GPU. 10-411 grades performance on RTX 3080s, tentatively.

### Week 9. Multiple GPUs and sharding (260–264, 053, 109, 138–140)

**Spec:** "Scale up training jobs by using DEVICE to partition tensors and their computation across GPUs." In tinygrad this is a `RANGE` with `AxisType.DEVICE`, `UNSHARD`, `MSELECT`/`MSTACK`, `ALLREDUCE` and `COPY`.

**Build:**
- A sharded tensor as one program over a device range, and device `i`'s program by substitution (260).
- Propagation rules for ALU, movement and `REDUCE`, with the all-reduce inserted where a reduce pops the sharded axis (261).
- The all-reduce lowered to copies and kernels, naive and ring (262, after 109).
- Data-parallel training (263) and a Megatron MLP (264) through the compiler, checked against one device; tensor and pipeline parallelism and ZeRO by hand (138–140).

These exercises simulate several devices on the CPU. Real ones need two GPUs and peer copies.

**Done when:** training on two devices matches training on one (bit for bit on integer data, within rounding on floats), every device's weights stay identical, and it is faster on real hardware.

### Week 10. Formal verification (265–268, 185, 190a)

**Spec:** "How can we prove that a compiler transformation preserves a program's meaning?" New on 10-411.com since November; the gist doesn't cover it yet.

**Build:**
- Prove rewrite rules and index bounds with a SAT solver and bit-blasting (265–268): DPLL (265), CDCL with watched literals and 1UIP learning (266), bit-blasting ALU ops (267), and miter-based equivalence proofs with counterexamples (268).
- Static bounds (185) and validation (190a) prove simpler properties without a solver.

**Done when:** your prover verifies every rewrite rule in your simplifier and returns a concrete counterexample whenever a rule breaks on an edge case (like wrapping `i32` or division by zero).

### Week 11. LLM-based optimization (271–275, 048, 176, 200)

**Spec:** "Use an LLM to propose kernel optimizations, verify correctness, and benchmark against the state of the art. The goal: exceed SOTA on everything, everywhere." Also new since November.

**Build:**
- A compile/load/check harness with a provable numerical tolerance and compiler-error feedback (271).
- An adversarial audit catching shape hacks, dropped tails, uninitialized/poisoned outputs, out-of-bounds writes, caching, precision shortcuts and GPU data races (272).
- Honest timing where every timed run is checked on mutated inputs and compared median-vs-minimum (273, after 176).
- A proposer-in-the-loop search with deduplication and verdict feedback, compared against BEAM (274, after 048, 200).
- An opt-in HTTPS proposer talking to a real model, with pre-compile screening (275).

**Done when:** the harness rejects every cheating kernel in your suite with a specific reason, and the proposer loop finds a verified kernel faster than your baseline.

### Running real models (063, 093–101, 110, 116–117, 141–145, 171–180)

The gist's weeks 9–11 are "Real models": "Here we implement a real LLM and train models." 10-411.com spreads this over the weeks above (Qwen in week 5, MNIST and inference in week 6, sharded training in week 9), so it's here as one list:

- Inference with real weights from safetensors (110) and a BPE tokenizer (116–117).
- A KV cache (094) and sampling (063, 174).
- The modern blocks: RMSNorm, SwiGLU, RoPE and GQA (093, 171–173).
- A symbolic sequence length (075) and a JIT (051).
- Training: AdamW (098), schedules (097), clipping (099) and mixed precision (100).

**Done when:** your compiler generates the same tokens as a reference implementation under greedy decoding, and a model trained by your compiler matches a reference loss curve.

## Weeks 12–14: your own project

"Extend your compiler: implement a paper, port it to unusual hardware, or pursue another project." 10-411 asks for a short proposal (Monday, April 12, 10 AM), then code, reproducible results and a short report (Friday, April 30, 10 AM). Some ideas:

- **This course's own hardware:** Part VIII (276–279) ports the compiler to Part VII's ARM, which has no FPU, no divider and 64 KB of RAM, and runs an MLP on the Verilog CPU. It is a worked example of the whole project, and [FINAL_PROJECTS.md](FINAL_PROJECTS.md) lists extensions of it.
- **Strange hardware:** WebGPU in a browser, a Raspberry Pi, a microcontroller with no floats (int8 everywhere, 141), or Apple's AMX.
- **A paper:** speculative decoding (144), LoRA fine-tuning (059), mixture of experts (175), or a small diffusion model (123–124).
- **A smarter scheduler:** fuse softmax into one kernel (206's online trick, applied in rangeify, 258), or overlap copies with compute (107).
- **Quantization:** int4 weights with group-wise scales (142–143), and a fast GEMV for decoding (179).
- **Compare with tinygrad:** run the same model through tinygrad with `DEBUG=5` (which prints UIR) and explain every difference from your kernels.

**[FINAL_PROJECTS.md](FINAL_PROJECTS.md)** has concrete, three-week projects: hardware ports, papers to implement (with links), and compiler research. Each says what done means and how to verify it.

## How 10-411 is graded

From 10-411.com, as of December 2, 2026:

- **55% compiler** (weeks 1–11).
  - 5% for ten tests due each Monday in weeks 1–10, judged on correctness. Up to 3% bonus if other students' compilers, or the reference compiler, fail your correct tests (190, 190b).
  - 25% for correctness: the percentage of student and instructor tests each weekly submission passes. Compilers are due the Wednesday after each week.
  - 15% for style: is it readable, can it be simpler?
  - 10% for performance in weeks 8–11, on a linear curve (0 for the slowest submission, 100 for the fastest), on a fixed benchmark suite on identical GPUs.
- **25% quizzes:** in person and closed book, at least 20 of them, lowest two dropped.
- **20% final project** (weeks 12–14).

Three 24-hour late days, for weekly compiler submissions only, at most one per submission. No late tests. (The gist's own split differs: performance in weeks 6–10, 25% final project, 20% quizzes. The site is newer.)

"This course aggressively builds on the previous week, and is an exercise in slop management. If you let any slop in early, it will compound and you will not finish the class."

## What changed since this page was last checked (November 4, 2026)

In the gist (revisions of November 15 to 25):
- Week 1's dtypes are void, bool and i32. **f32 moved to week 3**, with `RECIP` ("there's no recip before floats") and the new `BITCAST` (f32 ↔ i32, no shape change). Week 1's `CAST` is only between int and bool.
- The GPU week (week 7 in the gist's order) gained a `BARRIER` op.
- "Real models" became weeks 9–11, and student projects weeks 12 onward.

On 10-411.com:
- The tests take their memory as **`extern`**, not `buffer`: `extern [] slot=0 dtype=i32` (week 2), `extern 3 slot=0 dtype=f32` (week 3). tinygrad added `Ops.EXTERN` on November 16, after the commit this course pins; Part V now has it (182, 186–188).
- The week 3 example is now f32: `cast %i dtype=f32` and `[0.0 1.0 2.0]`.
- Examples for weeks 6–8 appeared: `{ }` scopes, `gradient`, `url=`, `axis=LOCAL` and `axis=GLOBAL`, `device=GPU`, and a `call` with no arguments.
- The schedule after week 6 changed: week 7 is memory hierarchies and threading, week 8 is all of GPUs (tensor cores and flash attention included), week 9 is multi-GPU, and **week 10 (formal verification) and week 11 (LLM-based optimization) are new**. The final project is weeks 12–14.
- The week 1 assignment was published, with the full grammar, the four outcomes, the limits, and every op's dtype, shape, bounds and cost rules. 190a implements it and `week1/` tests it.

What this repository changed to match: EXTERN, BITCAST and `addrspace=` in 182–195; 188a for week 2's ordering rule; 190a and 190b for week 1 as graded; the `week1/` suite and grader; this page.

Not covered yet: `SHRINK` with a symbolic offset (week 2) and `STACK`s in `SHRINK`'s params (week 5); Part V's offsets are constants. `axis=`, `device=`, `url=` and multi-axis externs (`extern [2 2]`, weeks 6 and 8) aren't parsed by 186, so the site's week 6–8 examples don't run in 188 yet.

## What's here

`minicompiler.zig` is a small, deliberately simple ML compiler in one file. It takes a tensor graph, turns movement ops into index strings, fuses everything between reductions, renders C, compiles it with `zig cc` and runs it. It also has an oracle and a fuzz test. It is not the 10-411 spec (its header lists the differences): it's the short version of the idea.

```sh
zig test project/minicompiler.zig
```

Part V does all of this the way tinygrad and 10-411 do: hash-consed UOps, UIR, rangeify, kernels as `CALL`s, and renderers for C and the GPU. `week1/` holds the week 1 test suite and its grader.

## Rules worth following anyway

- **Tests first.** Each week, write tests that would break a careless compiler, then make yours pass them (190, 190b).
- **No borrowed kernels or compilers.** General-purpose libraries (graph and DAG utilities too), Clang, LLVM, and the CUDA APIs or thin wrappers like cuda-python are allowed. Prewritten numerical kernels (BLAS, cuBLAS) and ML or kernel-compiler frameworks (MLIR, PyTorch, tinygrad, Triton, TileLang, cuTile, ...) aren't. Benchmark against them; don't call them.
- **Measure, don't claim** (176). Later weeks are graded on a fixed benchmark suite, on a curve. Never trust a speedup you didn't measure.

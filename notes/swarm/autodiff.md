# Track: autodiff (Part VIII, chapter 48: 10-411 week 6)

Exercises 246-251 on branch `swarm/autodiff`. 10-411.com and the gist were
read on December 2, 2026 (the gist showed "last active December 1, 2026").

## README: Part VIII heading, intro and first chapter row

Proposed intro paragraph (two lines) for a new `## Part VIII` section, to go
after Part VII's table and its "Where each layer runs" paragraph:

```
## Part VIII: the rest of 10-411

Part V built the compiler of 10-411's weeks 1-5. Part VIII carries it through the weeks after: training and serving real models through your own compiler (week 6), then the speed, GPU, multi-device and state-of-the-art weeks that follow.
```

Chapter row (chapter number 48 assumes Part VII ends at 47; renumber if the
integrator orders tracks differently):

```
| Chapter | Exercises | You learn |
|---|---|---|
| 48. Autodiff and speed | 246–251 | reverse-mode autodiff as a graph transformation on UOps, tinygrad's `compute_gradient` and `pm_gradient`; gradients of movement ops and REDUCE (EXPAND and REDUCE as exact adjoints); the backward pass through your rangeify, compiled once into one library; the optimizer step as graph, with ASSIGN written in place and checked for hazards; an MLP trained on 28x28 digits through your compiler (98% test accuracy); a ResNet block with BatchNorm folded in, as two kernels |
```

Other README edits the integrator should make:
- The exercise count in the intro ("There are 245 exercises in seven parts")
  and in "Learning paths" ("245 exercises is a lot", "001 to 245 in order").
- Learning path for "build an ML compiler (10-411)": append "then Part VIII
  (246–) for autodiff, training and inference through your compiler".
- Learning path for "learn the maths of deep learning": optionally add
  246-247 (autodiff as graph rewriting).

## RESOURCES.md entries (links checked December 2, 2026)

Under "tinygrad itself", or a new "## Part VIII" heading:

- [`tinygrad/mixin/gradient.py`](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/mixin/gradient.py): `compute_gradient` and `pm_gradient`, the per-op gradient rules 246-247 rebuild; and [`tinygrad/nn/optim.py`](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/nn/optim.py), where SGD, LARS and Adam end in `assign` (249). [chapter 48]
- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul, Siskind)](https://arxiv.org/abs/1502.05767): forward and reverse mode, and why reverse mode is "source transformation" when done on a graph. [chapters 13, 48]
- [Calculus on Computational Graphs: Backpropagation (Chris Olah)](https://colah.github.io/posts/2015-08-Backprop/): reverse mode on a graph, with pictures; why a value used twice sums its gradients. [chapters 5, 48]
- [Deep Residual Learning for Image Recognition (He, Zhang, Ren, Sun, 2015)](https://arxiv.org/abs/1512.03385): the ResNet basic block of 251. [chapters 16, 48]
- [Batch Normalization (Ioffe and Szegedy, 2015)](https://arxiv.org/abs/1502.03167): the inference-time form that 251 folds into the convolution. [chapters 16, 48]
- [Gradient-Based Learning Applied to Document Recognition (LeCun et al., 1998)](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf): the original MNIST paper; its networks trained with a squared-error loss, like 250. [chapters 19, 48]

(The GitHub link to `nn/optim.py` answered 503 to a script during the check,
a GitHub rate limit; the file exists at the pinned commit `411dd8d`.)

## project/README.md, week 6

Replace the week-6 header and its Build/Done-when with:

```
### Week 6. Autodiff and speed (246–251, 026–036, 065–070, 103–104, 110, 177, 196–197)

**Spec:**
- Ops: `GRADIENT`/`DETACH`. The site's example: `%dx = gradient %loss %x` for `%loss = reduce (mul %x %x) op=add pop=2` is `2*x`, and `index %dx 1 0` is 6.
- Add `url=` and `sha256=` to `BUFFER` (the site's example uses `extern ... url=data/x.bin`), to read weights from disk; lexical scopes `{ ... }`.
- Train MNIST, and run LLM and ResNet inference. "In week 6, timing starts to really matter."

**Build:**
- `GRADIENT` as a rewrite into more UOps: tinygrad's `compute_gradient`, one rule per op (246), movement ops and `REDUCE` (247).
- The backward pass through rangeify and the renderer like any other graph, compiled once (248).
- The optimizer as graph, with in-place `ASSIGN` and its hazard checks (249).
- MNIST through your compiler (250) and a ResNet block for inference (251).
- FLOP counting (177), and the first fast CPU kernels: split and upcast (196, 197).

**Done when:**
- MNIST trains through your compiler: 250 reaches 98% on 28x28 generated digits in 300 steps, and real MNIST is a `url=` buffer away.
- A pretrained model's inference matches a reference (251 checks a ResNet block against an f64 reference).
```

## Things the integrator must know

- **Shared change in Part V (commit 3b5c49b):** 195's `render_c` export gave a
  REDUCE nested inside another REDUCE (in the same kernel) the same
  accumulator name, so the outer sum stayed 0. Fixed by claiming the name
  before rendering inner reduces; a new 195 test covers it. 197, 199, 200 and
  208 include `render_c`, so their generated files changed too (no behaviour
  change for them: they have no nested reduces). verify passes on 19x/20x.
- **New exports** other tracks can include (in this order, after Part V's
  includes up to `render_c`): `autodiff` (246: `full`, `neg`, `aluGrads`,
  `gradient`), `autodiff_movement` (247: `movementGrads`, `localGrads`),
  `c_program` (248: `Program`, one zig cc run per schedule, bodies deduped),
  `matmul` (248), `assign_step` (249: `Assign`, `scheduleStep`,
  `sgdMomentum`). A file that includes `autodiff` must also include
  `autodiff_movement` (or define its own `localGrads`, as 246 does).
- **Op set gaps that shape the chapter:** Part V's UOp has no EXP2, LOG2 or
  SQRT (10-411 builds them from Taylor series in week 5). So 250 trains with
  squared error instead of softmax cross-entropy, and 249 has momentum SGD
  but not Adam. Whoever does week 5's transcendental functions as UOps can
  turn these into cross-entropy and Adam directly. GRADIENT and DETACH are
  not added as Op tags (that would change `uop_core` for all of Part V);
  `gradient()` is the rewrite a GRADIENT node would trigger.
- **Name clashes:** Part II's engine snippets (`tensor_engine_core`,
  `nn_engine`) define `Op` and `Tensor`, which clash with the UOp's, so 248
  checks its gradients against Part II's formulas written out in the test
  rather than including 068's engine. (Zig rejects the clash even inside a
  namespace struct.) The `glyphs` snippet defines `pixels = 64` and
  `classes`; 250 includes it and calls its own 784 `area`.
- **No GPU exercise** in this chapter. 208's `renderCuda`/`GpuRunner` are not
  exported, and week 8 is where the GPU belongs; a later track could export
  them from 208 and run 250's step on the GPU.
- `zig build -Dn=246`..`251` and `-Dsolutions` work; build.zig has one block
  after `c7_checkpoint_part_seven.zig`.

## Measured (this machine, CPU, best of 5 where timed, December 2, 2026)

- 248: a 784-128-10 MLP, batch 64, loss + gradients: forward alone 2 kernels,
  gradients alone 6, together 7; about 9.7-9.9 ms per run, about 4 GFLOPS.
- 249: the same MLP's full momentum-SGD step: 10 kernels (7 for loss and
  gradients, plus 6 assigns, minus the 3 gradient kernels fused into their
  momentum updates).
- 250: training step 12 kernels (12 bodies), evaluation 2 kernels; schedule +
  compile 0.09-0.14 s (one zig cc run, also measured with an empty zig cache);
  300 steps of batch 64 in 3.0-3.6 s (about 10-12 ms per step, 3.3-3.9
  GFLOPS); loss 0.989 -> 0.096; test accuracy 98.2% on 1000 held-out digits.
- 251: ResNet basic block, 32 channels at 28x28, BatchNorm folded: 2 kernels,
  about 34 ms, 0.85 GFLOPS (the STACK's WHERE chain in the inner loop).

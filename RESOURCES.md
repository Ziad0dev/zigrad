# Resources

The best books, courses, videos, articles and papers to go with this course, grouped roughly in course order. Nearly everything here is free. Where a resource fits particular exercises, the chapter numbers are in brackets.

**How to use this list.** Don't try to read it all. When an exercise's comments make you curious, look up that topic here, watch or read one thing, and come back. If you only pick three, pick: Karpathy's *Zero to Hero* videos, 3Blue1Brown's *Essence of linear algebra*, and *Understanding Deep Learning* by Simon Prince.

## tinygrad itself

- [tinygrad on GitHub](https://github.com/tinygrad/tinygrad): the source. Everything in this course, for real. Start with `tinygrad/tensor.py` and the `tinygrad/mixin/` folder (most Tensor methods live there now), then `tinygrad/uop/ops.py`.
- [tinygrad docs](https://docs.tinygrad.org/): user docs, plus a developer section with [an intro to the internals](https://docs.tinygrad.org/developer/developer/) and [UOps](https://docs.tinygrad.org/developer/uop/). [chapters 4, 8, 14, 15, 30]
- [tinygrad-notes](https://mesozoic-egg.github.io/tinygrad-notes/): a long series of community write-ups walking through tinygrad's internals. Many were written for older versions (with ShapeTracker), so check details against the current source. [chapters 8, 14, 15, 30]
- [teenygrad](https://github.com/tinygrad/teenygrad): a sub-1000-line MNIST trainer sharing most of its code with (an older) tinygrad. A great next read after this course.
- [george hotz archive](https://www.youtube.com/@geohotarchive/videos): recordings of George Hotz's live-coding streams, many of them building tinygrad. Try ["tinygrad refactoring + new tour"](https://www.youtube.com/watch?v=nyDGXlLp578) (2025), or the original ["a tiny tour through tinygrad"](https://www.youtube.com/watch?v=-MhwhiReY-s) (2022, a much older tinygrad).
- [10-411: Compilers for Machine Learning (CMU, Spring 2027)](https://10-411.com/): George Hotz's course on building an ML compiler from scratch, from UOps and rewrites to GPUs, formal verification and LLM-based kernel optimization. Its [technical syllabus](https://gist.github.com/geohot/4768597d9dc536446ee2d5de1f29e89d) specifies the UOps week by week. Both are drafts that change often (checked December 2, 2026). The [final project](project/README.md) follows them. [chapters 4, 8, 14, 15, 30, 35-40, 48-54]
- [10-411 week 1 assignment (draft PDF)](https://10-411.com/assignments/week1.pdf): the week 1 compiler's full spec: grammar, the four outcomes (MATCH, MISMATCH, REJECTED, OVERBUDGET), the byte, node, edge and cost limits, and each op's dtype, shape, bounds and cost rules. 190a implements it; `project/week1` tests it. [chapter 36]
- tinygrad's source, for Part V and Part VIII (at the pinned commit `411dd8d`, where `schedule/` still lived before moving into `codegen/`): [`tinygrad/uop/ops.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/uop/ops.py) (the UOp, its shape and dtype rules, `_min_max`), [`uop/uir.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/uop/uir.py) (UIR), [`schedule/indexing.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/schedule/indexing.py) and [`schedule/rangeify.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/schedule/rangeify.py) (rangeify), [`mixin/gradient.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/mixin/gradient.py) (`compute_gradient` and `pm_gradient`, 246–247), [`nn/optim.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/nn/optim.py) (optimizers ending in `assign`, 249), [`codegen/opt/postrange.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/codegen/opt/postrange.py) (OptOps), [`codegen/gpudims.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/codegen/gpudims.py), [`codegen/late/linearizer.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/codegen/late/linearizer.py), [`renderer/ptx.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/renderer/ptx.py), and tinygrad's formal spec [`spec/tinyspec.tex`](https://github.com/tinygrad/tinygrad/blob/master/spec/tinyspec.tex). Each Part V and Part VIII exercise names the function it mirrors. [chapters 35-38, 48]
- [micrograd](https://github.com/karpathy/micrograd): Karpathy's ~150-line scalar autograd engine, the idea behind exercises 030-031.

## Zig

- [ziglang.org/learn](https://ziglang.org/learn/): the official docs and language reference.
- [Ziglings](https://codeberg.org/ziglings/exercises): the course that inspired this one's format. Do it alongside if Zig itself is new to you.
- [zig.guide](https://zig.guide): a friendly tutorial-style introduction. It tracks Zig's development version, so small details can differ from 0.16.

## Maths

### Linear algebra [chapters 2, 11]

- [Essence of linear algebra (3Blue1Brown)](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab): short videos that make vectors, matrices, determinants and eigenvectors *visual*. The best starting point there is.
- [MIT 18.06 Linear Algebra (Gilbert Strang)](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/): the classic university course, free video lectures.
- [Mathematics for Machine Learning (Deisenroth, Faisal, Ong)](https://mml-book.github.io/): free book covering the linear algebra, calculus and probability behind ML.

### Calculus and matrix calculus [chapters 5, 6, 13, 48]

- [Essence of calculus (3Blue1Brown)](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr): derivatives, the chain rule and e, visually.
- [The Matrix Calculus You Need For Deep Learning (Parr and Howard)](https://explained.ai/matrix-calculus/): Jacobians and gradients of vector functions, from scratch. [chapter 13]
- [Automatic Differentiation in Machine Learning: a Survey (Baydin, Pearlmutter, Radul, Siskind)](https://arxiv.org/abs/1502.05767): forward and reverse mode, and why reverse mode is "source transformation" when done on a graph. [chapters 13, 48]
- [Calculus on Computational Graphs: Backpropagation (Chris Olah)](https://colah.github.io/posts/2015-08-Backprop/): reverse mode on a graph, with pictures; why a value used twice sums its gradients. [chapters 5, 48]

### Probability and information theory [chapter 12]

- [Seeing Theory](https://seeing-theory.brown.edu/): an interactive, visual introduction to probability and statistics.
- [Information Theory, Inference, and Learning Algorithms (MacKay)](http://www.inference.org.uk/mackay/itila/book.html): free book, and a beautiful one. Entropy, coding, and where it all meets learning.

### Optimization [chapters 5, 7, 18, 25]

- [Convex Optimization (Boyd and Vandenberghe)](https://web.stanford.edu/~boyd/cvxbook/): the standard text, free online.

### Floating point and numerics [chapters 1, 18, 28]

- [What Every Computer Scientist Should Know About Floating-Point Arithmetic (Goldberg)](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): the classic paper on rounding error, cancellation and IEEE 754.
- *Hacker's Delight* (Henry S. Warren): a book of bit tricks, from fast division by constants (158) to counting bits.

## Deep learning

### Courses and videos

- [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html): builds micrograd, then language models, up to GPT, all in code. The perfect video companion to this course. ([notebooks](https://github.com/karpathy/nn-zero-to-hero)) [chapters 5, 17, 22]
- [Neural networks (3Blue1Brown)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi): what a network is, gradient descent and backprop, then transformers and attention, visually.
- [Practical Deep Learning for Coders (fast.ai)](https://course.fast.ai/): top-down and practical, the opposite direction from this course. Great for balance.
- [CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/): Stanford's course notes. The backprop and CNN notes are excellent. [chapters 6, 16]

### Books

- [Understanding Deep Learning (Simon Prince)](https://udlbook.github.io/udlbook/): free, modern, clear, with great figures. Goes from basics to transformers, diffusion and RL. The best single deep learning book right now.
- [Dive into Deep Learning](https://d2l.ai/): free interactive book, with code for every idea.
- [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/): the classic reference, free online. Chapters 2-4 are a maths refresher.
- [Neural Networks and Deep Learning (Nielsen)](http://neuralnetworksanddeeplearning.com/): a free, gentle book, excellent on backprop.

### Transformers and language models [chapters 17, 21, 22]

- [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/): the transformer, in pictures.
- [The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/): the original paper as a line-by-line runnable implementation.
- [Understanding LSTM Networks (Chris Olah)](https://colah.github.io/posts/2015-08-Understanding-LSTMs/): the clearest explanation of LSTMs. [exercise 114]
- [nanoGPT](https://github.com/karpathy/nanoGPT) and [llm.c](https://github.com/karpathy/llm.c): minimal GPT training code, in PyTorch and in plain C/CUDA.

### Generative models [chapter 23]

- [What are Diffusion Models? (Lilian Weng)](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/): the maths of diffusion models, carefully derived. Her [blog](https://lilianweng.github.io/) covers much more.

### Reinforcement learning [chapter 24]

- [Reinforcement Learning: An Introduction (Sutton and Barto)](http://incompleteideas.net/book/the-book-2nd.html): *the* RL textbook, free online.
- [Spinning Up in Deep RL (OpenAI)](https://spinningup.openai.com/): a practical introduction to deep RL and policy gradients.

## Performance, kernels and hardware

- [Making Deep Learning Go Brrrr From First Principles (Horace He)](https://horace.io/brrr_intro.html): compute-bound vs memory-bound vs overhead-bound. Chapter 9's roofline, in prose. [chapters 9, 20]
- [How to Optimize a CUDA Matmul Kernel (Simon Boehm)](https://siboehm.com/articles/22/CUDA-MMM): a naive matmul optimized step by step to near cuBLAS speed. Coalescing, shared memory, tiling, register blocking. [chapters 9, 15, 29, 40, 49]
- [GPU MODE lectures](https://github.com/gpu-mode/lectures): a community lecture series on GPU programming, from CUDA basics to Triton and FlashAttention.
- [CUDA Programming Guide (NVIDIA)](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html): the reference for GPU threads, blocks, shared memory and the memory model. It replaced the older CUDA C++ Programming Guide. [chapters 15, 20, 29, 39, 40]
- [CUDA Driver API (NVIDIA)](https://docs.nvidia.com/cuda/cuda-driver-api/index.html): `cuModuleLoadData`, `cuLaunchKernel` and the rest of what exercise 201 calls, the same functions tinygrad's CUDA backend uses. [chapter 39]
- [PTX ISA (NVIDIA)](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html): the GPU's portable assembly. Its section on `mma.sync` matrix fragments is the source of exercise 205's layouts. [chapters 39, 40, 50]
- [tinygrad's hand-coded heuristic](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/codegen/opt/heuristic.py): the rules 253 and 254 implement (local axes, grouping), and the TC opt's caller. Read it after chapter 49. [chapters 38, 49, 50]
- [tinygrad's tensor core descriptions](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/renderer/tc.py): every tensor core as fragment bit layouts, the data 257 derives its indexes from. [chapter 50]
- [Flash-Decoding (Dao, Haziza, Massa, Sizov, 2023)](https://crfm.stanford.edu/2023/10/12/flashdecoding.html): splitting attention's keys across threads and merging the partial softmax states with the same rescale; the next step after 258. [chapter 50]
- [tinygrad `slopkernels/`](https://github.com/tinygrad/tinygrad/tree/master/slopkernels) (introduced in [PR #19665](https://github.com/tinygrad/tinygrad/pull/19665)): tinygrad's LLM-generated kernels and `slopkernels/bench.py` adversarial verification suite, which 271–274 model in small. [chapter 53]
- *Accuracy and Stability of Numerical Algorithms* (Nicholas J. Higham, 2nd ed., SIAM): chapter 3 derives the `gamma_k = ku / (1 - ku)` dot-product rounding bound used as the exact tolerance in 271. [chapter 53]
- [Anthropic Messages API](https://docs.anthropic.com/en/api/messages): the HTTP endpoint (`POST /v1/messages`) called directly from Zig's `std.http.Client` in 275. [chapter 53]
- *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj): the standard textbook on GPU programming.
- [What Every Programmer Should Know About Memory (Drepper)](https://people.freebsd.org/~lstewart/articles/cpumemory.pdf): caches, from the hardware up. [chapter 29]
- [Anatomy of High-Performance Matrix Multiplication (Goto and van de Geijn, 2008)](https://dl.acm.org/doi/10.1145/1356052.1356053): the paper behind GotoBLAS and the microkernel design every fast CPU matmul still uses. [chapter 31]
- [Algorithms for Modern Hardware (Sergey Slotin)](https://en.algorithmica.org/hpc/): a free online book on making code fast on real CPUs: SIMD, caches, branch prediction, with benchmarks for everything. Still being written. [chapters 29, 31]
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html): start with [fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html), the kernel exercise 170 imitates. [chapter 32]
- [Parallel Prefix Sum (Scan) with CUDA (GPU Gems 3, chapter 39)](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda): Hillis-Steele and Blelloch scans on a GPU, step by step. [chapter 32]
- [Crafting Interpreters (Robert Nystrom)](https://craftinginterpreters.com/): a free, wonderful book on building languages. The best intro to how compilers think. [chapters 4, 8]

## Training at scale

- [How to Scale Your Model (Google DeepMind)](https://jax-ml.github.io/scaling-book/): a free book on the parallelism and hardware maths of LLMs: rooflines, [sharding](https://jax-ml.github.io/scaling-book/sharding/), communication costs. [chapters 10, 26, 51]
- [The Ultra-Scale Playbook (Hugging Face)](https://huggingface.co/spaces/nanotron/ultrascale-playbook): data, tensor, pipeline and context parallelism and ZeRO, with thousands of measured experiments. [chapter 26]
- [Machine Learning Engineering Open Book (Stas Bekman)](https://github.com/stas00/ml-engineering): the practical side of training big models: hardware, networking, debugging.
- [tinygrad's `multi.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/schedule/multi.py) and [`allreduce.py`](https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/schedule/allreduce.py): how tinygrad shards, at the commit the course was checked against: UNSHARD, the rules per op, and the naive and ring all-reduce as COPYs and ALU ops. [chapter 51]
- [Bringing HPC techniques to deep learning (Andrew Gibiansky)](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/): the ring all-reduce explained with pictures, and why its cost doesn't grow with the number of GPUs. [chapters 20, 51]
- [NCCL collective operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html): AllReduce, ReduceScatter and AllGather as the real libraries define them. [chapter 51]

## Formal verification [chapter 52]

- [Z3 Prover](https://github.com/Z3Prover/z3) and the [Programming Z3 guide](https://microsoft.github.io/z3guide/): Microsoft Research's SMT solver, used by tinygrad's `tinygrad/uop/validate.py` (`validate_index_with_z3`, `z3_bv`) and `test/null/test_uop_symbolic.py` (`check_equal_z3`). [exercises 265–268]
- [SAT/SMT by Example](https://smt.st/) (Dennis Yurichev): free book packed with worked examples of SAT, bit-blasting, and proving bit-vector equivalence. [exercises 265–268]
- [MiniSat](https://github.com/niklasso/minisat) (Niklas Eén and Niklas Sörensson, *An Extensible SAT-solver*, 2003): the compact CDCL architecture (two watched literals, 1UIP learning, VSIDS, restarts) that exercise 266 follows. [exercise 266]
- *The Art of Computer Programming*, Vol. 4, Fascicle 6: *Satisfiability* (Donald E. Knuth, 2015): DPLL, watched literals, CDCL, and Tseitin encodings in full depth. [exercises 265–267]

## Compiling for small machines [chapter 54]

- [CMSIS-NN: Efficient Neural Network Kernels for Arm Cortex-M CPUs](https://arxiv.org/abs/1801.06601) (Lai et al., 2018): how real microcontroller ML does fixed-point kernels. [276, 279]
- [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) (Jacob et al., 2017): the integer-only inference that TFLite uses. [276]
- [TensorFlow Lite Micro](https://arxiv.org/abs/2010.08678) (David et al., 2020) and [MCUNet](https://arxiv.org/abs/2007.10319) (Lin et al., 2020): ML in kilobytes of memory. [279]
- [Division by Invariant Integers using Multiplication](https://gmplib.org/~tege/divcnst-pldi94.pdf) (Granlund and Montgomery, PLDI 1994): the magic-number division in 277.
- Linear Scan Register Allocation (Poletto and Sarkar, TOPLAS 1999), [doi:10.1145/330249.330250](https://doi.org/10.1145/330249.330250): the allocator in 278.
- Roofline (Williams, Waterman and Patterson, CACM 2009), [doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785): the roofline model applied to your own CPU in 279. [chapters 9, 54]

## From the transistor up [chapters 42–47, 55–56]

- [From the Transistor to the Web Browser](https://github.com/geohot/fromthetransistor), George Hotz. The outline Part VII and Part IX follow, section by section.
- [The Elements of Computing Systems](https://www.nand2tetris.org/) (nand2tetris), Nisan and Schocken. The same journey with a simpler machine; the best companion to chapters 42–45.
- *Digital Design and Computer Architecture, ARM Edition*, Harris and Harris. Gates to a multi-cycle ARM processor in Verilog: chapters 42–44 in full depth.
- The ARM7TDMI data sheet (ARM DDI 0029). The instruction encodings of 214, and the cycle counts 221 mentions.
- [The RISC-V Instruction Set Manual, Volume II: Privileged Architecture](https://github.com/riscv/riscv-isa-manual): free, open specification; its `mtvec`/`mepc`/`mcause`/`mtval`/`mret` trap registers are the clean modern counterpart to 280's system registers and `return`. [chapter 55]
- [Crafting Interpreters](https://craftinginterpreters.com/), Robert Nystrom, and [chibicc](https://github.com/rui314/chibicc), Rui Ueyama: a C compiler built one commit at a time, in the same stack-machine style as 224–228.
- *Linkers and Loaders*, John Levine ([drafts online](https://www.iecc.com/linker/)). Relocations (229) and dynamic linking (244).
- [Operating Systems: Three Easy Pieces](https://pages.cs.wisc.edu/~remzi/OSTEP/), Arpaci-Dusseau. Free. Traps, scheduling, page tables and TLBs: chapters 46 and 55 (limited direct execution and measured trap/fault costs). And [xv6](https://pdos.csail.mit.edu/6.828/2023/xv6.html), a whole teaching kernel to read next.
- Microsoft's *FAT: General Overview of On-Disk Format* and the [SD Physical Layer Simplified Specification](https://www.sdcard.org/downloads/pls/): the two documents behind 238–239 and 283–284. [chapters 46, 56]
- [RFC 791](https://www.rfc-editor.org/rfc/rfc791) (IP), [RFC 9293](https://www.rfc-editor.org/rfc/rfc9293) (TCP), [RFC 1071](https://www.rfc-editor.org/rfc/rfc1071) (the checksum), [RFC 1945](https://www.rfc-editor.org/rfc/rfc1945) (HTTP/1.0): 241–245. The RFCs are more readable than their reputation.
- *TCP/IP Illustrated, Volume 1*, W. Richard Stevens. What 242 leaves out: windows and congestion control.

## Papers

The original papers behind the exercises, all free on arXiv. They're easier to read AFTER doing the exercise.

| Paper | Exercises |
|---|---|
| [Gradient-Based Learning Applied to Document Recognition (LeCun et al., 1998)](http://yann.lecun.com/exdb/publis/pdf/lecun-01a.pdf) | 103, 250 |
| [Auto-Encoding Variational Bayes (VAE)](https://arxiv.org/abs/1312.6114) (2013) | 122 |
| [Playing Atari with Deep Reinforcement Learning (DQN)](https://arxiv.org/abs/1312.5602) (2013) | 128 |
| [Adam](https://arxiv.org/abs/1412.6980) (2014) | 038 |
| [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661) (2014) | 125 |
| [Batch Normalization](https://arxiv.org/abs/1502.03167) (2015) | 084, 251 |
| [Deep Residual Learning (ResNet)](https://arxiv.org/abs/1512.03385) (2015) | 115, 251 |
| [Neural Machine Translation of Rare Words with Subword Units (BPE)](https://arxiv.org/abs/1508.07909) (2015) | 117 |
| [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174) (2016) | 137 |
| [Layer Normalization](https://arxiv.org/abs/1607.06450) (2016) | 083 |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) | 090-093 |
| [Mixed Precision Training](https://arxiv.org/abs/1710.03740) (2017) | 100 |
| [Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/abs/1711.05101) (2017) | 098 |
| [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347) (2017) | 129 |
| [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) (2018) | 206, 258 |
| [GPipe](https://arxiv.org/abs/1811.06965) (2018) | 139 |
| [Megatron-LM](https://arxiv.org/abs/1909.08053) (2019) | 138, 264 |
| [ZeRO](https://arxiv.org/abs/1910.02054) (2019) | 140 |
| [Fast Transformer Decoding: One Write-Head is All You Need (MQA)](https://arxiv.org/abs/1911.02150) (2019) | 173 |
| [Root Mean Square Layer Normalization (RMSNorm)](https://arxiv.org/abs/1910.07467) (2019) | 171 |
| [The Curious Case of Neural Text Degeneration (nucleus sampling)](https://arxiv.org/abs/1904.09751) (2019) | 174 |
| [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (2020) | 123-124 |
| [GLU Variants Improve Transformer (SwiGLU)](https://arxiv.org/abs/2002.05202) (2020) | 172 |
| [RoFormer (rotary embeddings)](https://arxiv.org/abs/2104.09864) (2021) | 093 |
| [GSPMD: General and Scalable Parallelization for ML Computation Graphs](https://arxiv.org/abs/2105.04663) (2021) | 260–262 |
| [LoRA](https://arxiv.org/abs/2106.09685) (2021) | 059 |
| [Training language models to follow instructions (InstructGPT, RLHF)](https://arxiv.org/abs/2203.02155) (2022) | 130 |
| [FlashAttention](https://arxiv.org/abs/2205.14135) (2022) | 095, 206, 258 |
| [GPTQ](https://arxiv.org/abs/2210.17323) (2022) | 143 |
| [Fast Inference via Speculative Decoding](https://arxiv.org/abs/2211.17192) (2022) | 144 |
| [Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556) (2022) | 178 |
| [PaLM (introduces MFU)](https://arxiv.org/abs/2204.02311) (2022) | 177 |
| [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (2023) | 130 |
| [FlashAttention-2](https://arxiv.org/abs/2307.08691) (2023) | 206, 258 |
| [PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180) (2023) | 145 |
| [GQA](https://arxiv.org/abs/2305.13245) (2023) | 173 |
| [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (2024) | 175 |

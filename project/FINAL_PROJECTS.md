# Final projects: weeks 12–14

10-411 ends with three weeks of your own work: "Extend your compiler: implement a paper, port it to unusual hardware, or pursue another project" ([10-411.com](https://10-411.com/), read December 2, 2026). The draft schedule has a short proposal due Monday, April 12, and code, reproducible results and a short report due Friday, April 30. The project is worth 20% of the grade. The [technical syllabus](https://gist.github.com/geohot/4768597d9dc536446ee2d5de1f29e89d) words it as "implement a paper, port it to strange hardware, mostly anything", and gives it 25%. Both are drafts. Check them before you plan.

This page lists projects that fit in three weeks. Each one says where in this course to start, what "done" means, and how to check it. Two rules apply to all of them:

- **"Done" is a number checked against a reference**, not a demo. Every project below has an oracle: 188's interpreter, tinygrad, PyTorch, a published table, or the emulator. If yours has no oracle, build one first.
- **Measure, don't claim** (176). Report the hardware, the sizes, the best of several runs and the reference you compared with. A speedup without its baseline means nothing.

If you take 10-411 for credit, its AI policy applies here too: see [project/README.md](README.md#first-the-rules-if-youre-taking-10-411-for-credit).

## The worked example: your compiler on your computer (276–279)

Part VIII ports Part V's compiler to Part VII's ARM, which has no FPU, no divider and 64 KB of RAM. A 4-8-3 MLP runs on the Verilog CPU and matches the emulator to the cycle. Use those four exercises as the model for any hardware port: find what the target lacks, write the runtime that fills the gap, write a backend, check it against the interpreter, and draw a roofline from the target's own costs. Each extension below is a full project.

- **Spill less, schedule better.** 278's linear scan spills a value for its whole lifetime. Add interval splitting, or rematerialize constants and params instead of spilling them. *Done:* the 8x8x8 matmul in 279 runs in fewer cycles with every register count from 0 to 8 (278's table), and the results are still bit-identical. *Verify:* 278's tests, plus the cycle table before and after.
- **Get close to the roof.** 279 measures 36% of the compute roof on an 8x8x8 matmul. Raise it: unroll the reduce loop (UPCAST, 197), hoist the literal loads, and keep the accumulator in a register without the copy. *Done:* 60% or more of the roof on the matmul, with the roof unchanged. *Verify:* 279's roofline test. The roof is a lower bound, so a result above 100% means a bug.
- **int8 instead of Q16.16.** Quantize weights and activations to int8 with a per-tensor scale (141, 143; [Jacob et al. 2017](https://arxiv.org/abs/1712.05877)). Then a multiply-add is a single `mul` and `add`, with no `__fixmul`. *Done:* the MLP picks the same classes as the f32 interpreter on a test set, and you report the cycles and the accuracy change. *Verify:* argmax agreement over at least 1000 inputs, and the Meter's cycle counts.
- **A real FPU, in Verilog.** Add a single-precision multiplier to 221's CPU as a coprocessor instruction, then emit it from the backend. *Done:* the MLP runs in f32 on the Verilog CPU and matches the interpreter to 1 ulp per operation, and the cycles drop by a measured amount. *Verify:* cosim against an emulator that you extend with the same instruction, and random operands checked against Zig's `f32` multiply, NaN and infinity included.
- **MNIST on the machine.** Train a small network on 8x8 downsampled MNIST with your compiler (weeks 6–7), and run inference on the ARM. 279 shows that a 64-256-10 network doesn't fit in 64 KB, so the model has to be designed for the memory, as [MCUNet](https://arxiv.org/abs/2007.10319) does. *Done:* at least 90% test accuracy on the emulator, the image passes `fitsInMemory`, and one image is classified on the Verilog CPU. *Verify:* the accuracy on the full test set, and the image size.

## Port it to unusual hardware

- **A microcontroller.** Pick a Cortex-M0 or an RP2040 (no FPU, like ours) or a RISC-V board. Emit C or assembly for it, flash it, and time a matmul with the board's cycle counter. [CMSIS-NN](https://arxiv.org/abs/1801.06601) and [TensorFlow Lite Micro](https://arxiv.org/abs/2010.08678) are the baselines to compare against. Benchmark them; don't call them. *Done:* a kernel suite (elementwise, reduce, matmul, a conv) is correct on the board, and you report cycles per MAC next to CMSIS-NN's. *Verify:* the outputs, returned over serial, against the interpreter.
- **WebGPU.** Render kernels as WGSL and run them in a browser ([spec](https://www.w3.org/TR/webgpu/)). Use 198 to map axes to workgroups. *Done:* the fuzz tests from week 8 pass on WebGPU, and a 1024x1024 matmul reaches a measured fraction of the same GPU's CUDA speed (204). *Verify:* the outputs read back and compared with the CPU backend, in two browsers.
- **Apple AMX or Intel AMX.** These are matrix units with their own instructions. Add a tensor-core-like opt (205) that targets them. *Done:* an f16 or bf16 GEMM beats your best vectorized CPU kernel by a measured factor. *Verify:* against the interpreter, and timed with 176's method.

## Implement a paper

Each of these papers has an exercise to start from, and a result that can be checked.

| Paper | Start from | Done means | Verify against |
|---|---|---|---|
| [FlashAttention](https://arxiv.org/abs/2205.14135) (Dao et al., 2022), with the [online softmax](https://arxiv.org/abs/1805.02867) (Milakov and Gimelshein, 2018) | 206, 095 | rangeify fuses attention into one kernel, and its memory grows linearly with sequence length | the unfused kernels' output, and peak memory measured at 4 lengths |
| [Speculative decoding](https://arxiv.org/abs/2211.17192) (Leviathan et al., 2022) | 144, 094 | the same greedy tokens as plain decoding, in fewer target-model steps | token-for-token equality, and a measured speedup at a stated draft acceptance rate |
| [GPTQ](https://arxiv.org/abs/2210.17323) (Frantar et al., 2022) or [AWQ](https://arxiv.org/abs/2306.00978) (Lin et al., 2023) | 141–143 | int4 weights with group-wise scales for a small LLM, with a fast dequantize-GEMV (179) | perplexity within the paper's reported gap of f16, on the same text |
| [LoRA](https://arxiv.org/abs/2106.09685) (Hu et al., 2021) | 059, 098 | fine-tune with rank-r adapters, frozen base weights, and a merge afterwards | the merged model gives the same outputs as base plus adapter; report the trainable parameter count |
| [PagedAttention](https://arxiv.org/abs/2309.06180) (Kwon et al., 2023) | 145, 094 | a block-table KV cache in your compiler, with batched requests of mixed lengths | the same logits as a contiguous cache; report memory used against the batch |
| [BitNet b1.58](https://arxiv.org/abs/2402.17764) (Ma et al., 2024) | 141, 276 | ternary weights, so a matmul needs only adds and subtracts, rendered with no multiplies | outputs match a reference implementation of the same ternary model; count the multiplies in the rendered code (there should be none) |
| [Switch Transformers](https://arxiv.org/abs/2101.03961) (Fedus et al., 2021) | 175, 138 | top-1 expert routing with a capacity factor, scheduled as gathered matmuls | the same outputs as a dense loop over experts; report the tokens dropped at a given capacity |
| [Checkmate](https://arxiv.org/abs/1910.02653) (Jain et al., 2019) | 137, 081 | choose which activations to recompute under a memory budget, as a pass in your scheduler | the same gradients as without recomputation; peak memory at or under the budget |

## Make the compiler smarter

- **Equality saturation** ([TENSAT](https://arxiv.org/abs/2101.01332), Yang et al., 2021). Replace 025's greedy rewrites with an e-graph and extract the cheapest program. *Done:* on a set of graphs, the extracted program never costs more than greedy rewriting by your cost model, and costs less on at least some. *Verify:* every extracted program agrees with the interpreter.
- **A learned or searched schedule.** [Ansor](https://arxiv.org/abs/2006.06762) (Zheng et al., 2020) and [TVM](https://arxiv.org/abs/1802.04799) (Chen et al., 2018) search over schedules with a cost model. Extend 200's BEAM with a cost model trained on your own timings. *Done:* the model ranks unseen kernels' schedules with a stated rank correlation, and search under a fixed time budget finds faster kernels than BEAM alone. *Verify:* measured timings, best of N.
- **Superoptimize a runtime routine.** [STOKE](https://arxiv.org/abs/1211.0557) (Schkufza et al., 2012) searches for shorter instruction sequences. Point it at 276's `__fixmul` or 277's magic-number division on our ARM, with the emulator as the cost model and random tests plus an SMT check for correctness. *Done:* a sequence with fewer cycles than the hand-written one, proven equivalent. *Verify:* the Meter, and the solver's proof.
- **Compare with tinygrad.** Run a model through tinygrad with `DEBUG=5`, which prints UIR (TINYGRAD.md), and through your compiler. Explain every difference in kernel count, fusion and order. *Done:* a written account of every kernel difference, each one confirmed by changing one side to match the other. *Verify:* the kernel counts and timings before and after each change.

## Writing the proposal

One page. Say what you will build, the oracle you will check it against, the number that will mean "done", and what you will cut if week 13 goes badly. Every project above has a smaller version: one kernel instead of a suite, or one paper result instead of the whole table. Say up front which one is your fallback.

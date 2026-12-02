# Swarm handoff: `llm-kernels` (Part VIII, week 11 of 10-411: exercises 271–275)

## README.md

### Chapter table row (Part VIII)

(Adjust chapter number when assembling Part VIII; exercises are `271–275`.)

```markdown
| N. LLM-based kernel optimization | 271–275 | a harness that compiles, loads and checks arbitrary C kernels against an f64 oracle with Higham's $\gamma_k$ error bound; reward hacking (eight cheating kernels plus a GPU data race) and an adversarial audit (odd shapes, fresh inputs, signaling-NaN poison, redzones, determinism); honest timing where every timed run is checked and compared median-vs-minimum; a proposer-in-the-loop search compared against BEAM; plugging a real language model into the loop over HTTPS (opt-in) |
```

(Note: if README avoids LaTeX in tables, use `Higham's gamma_k error bound`.)

### Learning-path additions

In the `## Learning paths` table:

- **write fast kernels**: append `and 271–275` (or the Part VIII chapter number).
- **build an ML compiler (10-411)**: mention Part VIII (including 271–275 for week 11).

## RESOURCES.md

### Under `## Performance, kernels and hardware` (or a new Part VIII section)

- [10-411: Compilers for Machine Learning](https://10-411.com/): week 11 ("LLM-Based Optimization") is the topic of 271–275.
- [tinygrad `slopkernels/`](https://github.com/tinygrad/tinygrad/tree/master/slopkernels) (introduced in [PR #19665](https://github.com/tinygrad/tinygrad/pull/19665)): tinygrad's LLM-generated kernels and `slopkernels/bench.py` adversarial verification suite, which 271–274 model in small.
- *Accuracy and Stability of Numerical Algorithms* (Nicholas J. Higham, 2nd ed., SIAM): chapter 3 derives the $\gamma_k = ku / (1 - ku)$ dot-product rounding bound used as the exact tolerance in 271.
- [Anthropic Messages API](https://docs.anthropic.com/en/api/messages): the HTTP endpoint (`POST /v1/messages`) called directly from Zig's `std.http.Client` in 275.

## project/README.md

### Week 11 map line

`10-411.com`'s schedule (read 2026-12-02) replaced week 11 with **LLM-Based Optimization** ("Use an LLM to propose kernel optimizations, verify correctness, and benchmark against the state of the art. The goal: exceed SOTA on everything, everywhere."). Update or extend the Week 11 section in `project/README.md`:

```markdown
### Week 11. LLM-based optimization (271–275, 048, 176, 200)

**Spec:** use an LLM to propose kernel optimizations, verify correctness adversarially, and benchmark honestly against the state of the art.

**Build:**
- A compile/load/check harness with a provable numerical tolerance and compiler-error feedback (271).
- An adversarial audit catching shape hacks, dropped tails, uninitialized/poisoned outputs, out-of-bounds writes, caching, precision shortcuts and GPU data races (272).
- Honest timing where every timed run is checked on mutated inputs and compared median-vs-minimum (273).
- A proposer-in-the-loop search with deduplication and verdict feedback, compared against BEAM (274).
- An opt-in HTTPS proposer talking to a real model, with pre-compile screening (275).

**Done when:** the harness rejects every cheating kernel in your suite with a specific reason, and the proposer loop finds a verified kernel faster than your baseline.
```

(If the integrator keeps the previous "State-of-the-art inference and training" material as an earlier week or alongside week 11, keep its exercise references `094, 097–101, 110, 116–117, 141–145, 171–180` intact.)

## Integrator notes

- **Exercises added:** `271_kernel_harness.zig`, `272_reward_hacking.zig`, `273_honest_timing.zig`, `274_llm_search.zig`, `275_llm_proposer.zig`.
- **`build.zig` block:** appended in one block right after `c7_checkpoint_part_seven.zig` under `// ── Part VIII: kernels found by a language model (llm-kernels)`.
- **`zig test flags: -lc`:** all five exercises declare `// zig test flags: -lc`. Reason: Zig 0.16's `std.DynLib` without libc (`ElfDynLib`) does not load writable segments at their proper offset or apply relocations, and candidate kernels keep `static` state; 272 also loads the CUDA driver via `dlopen` (skipping cleanly when no NVIDIA GPU is present).
- **Exports / includes:**
  - `271` exports `harness`
  - `272` includes `harness`, `201`'s `cuda_driver` (for the GPU data-race test), and exports `audit`
  - `273` includes `harness`, `audit`, and exports `timing`
  - `274` includes `harness`, `audit`, `timing`, and exports `search`
  - `275` includes `harness`, `audit`, `timing`, `search`
  - No cross-track dependencies beyond existing `201_cuda_driver.zig` (`cuda_driver`).
- **Opt-in live LLM test in `275`:** the live HTTPS test skips unless both `ZIGRAD_LLM=1` and `ANTHROPIC_API_KEY` are set, so offline `zig build` and CI never hit the network. All other tests in `275` run offline with a canned transport.
- **`tools/mutants_ok.txt`:** three equivalent-mutant entries appended for `272`, `273`, and `274` (none needed for `271` or `275`). Merge by concatenating per-track entries and running `python3 tools/check_allowlist.py`.

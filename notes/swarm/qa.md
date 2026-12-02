# QA track: notes for the integrator

Branch `swarm/qa`. No new exercises, no new build.zig entries: this track
only strengthened tests, fixed claims and rewrote hints of 001–245 and
c1–c7. Nothing here touches README.md, RESOURCES.md or project/README.md,
so there are no table rows to paste.

## 1. Mutation testing

`tools/mutate.py` over the whole course, prefix by prefix (00 … 24, c), at
idle priority, `--jobs` 3–4. The default sample is 12 mutants per hole;
only 483 mutants in the whole course lie beyond that sample (mostly in the
checkpoints and Part VII), so those prefixes (21–24, c, and the few earlier
exercises with big holes: 025, 045, 055, 061, 071, 087, 117, 133, 152,
176) were then run again with `--max-per-hole 1000`, i.e. every mutant.

Results (default pass, before fixes):

| prefix | killed / viable | survivors not on the allowlist |
|---|---|---|
| 00–18, 20 | all killed but allowlisted ones | none |
| 19 | 79 / 85 | 4, all in 190a (below) |
| 21–24, c | see the exhaustive pass | |

Exhaustive pass (`--max-per-hole 1000`) on `237`, `240`, `c1`, `c2` after
strengthening tests: `364` mutants total, `312 of 335` viable mutants killed
(`29 didn't compile, 0 skipped`). The only 7 remaining survivors were genuine
equivalents (added to `tools/mutants_ok.txt`; `check_allowlist.py` ok). A
follow-up default-sample pass (`mutate.py --jobs 4 237 240 c1 c2`) killed
`141 of 156` viable mutants (`22 didn't compile, 0 skipped`), 0 unallowlisted
survivors.

### Survivors killed

- **190a_week_one** (4 survivors: `lo > 0 or hi <= 0`, `lo > 0 or hi < 1`,
  `.{ d + 2, 0 }`, `x[1] == 1`). The tests that expect a static REJECTED
  called the program with an argument that *also* failed at run time
  (index -1 or 100), so a compiler with wrong bounds was rejected anyway,
  for the wrong reason. Each such call now passes an argument that runs
  fine, so only the bounds can reject the file; `surelyTrue()` takes the
  argument explicitly, and a `[-1, 0]` case was added. All 50 viable
  mutants now die.
- **132_adagrad_rmsprop** (3 allowlisted "equivalents" that weren't:
  ε = `- 1e-8`, `1e-9`, `1e-7`). ε is what bounds a tiny gradient's step;
  with `- 1e-8` a first gradient of 1e-8 divides by zero. New test: g = 1e-8
  gives exactly lr / 2 (Adagrad and RMSprop), g = 0 gives no step; the
  header now says what ε is for. The entries are gone from
  tools/mutants_ok.txt; all 13 mutants die; `check_allowlist.py`: ok.
- **237_address_spaces**: added `test "all 8 TLB entries are used"` — a
  working set that fits in the 8-entry TLB faults once per page and then
  zero times on repeated reads, catching handlers that leave entries unused
  (e.g. masking `next_tlb` with a smaller bitmask).
- **240_shell**: added `test "the first file can be removed too"` — `rm` on
  slot 0 (`find()` returns `0`, which is a valid slot, not "no such file"),
  catching `i <= 0` vs `i < 0`.
- **c1_checkpoint_part_one**: added a zero-input ReLU check at `(2, -1)` in
  `test "backprop agrees with the slope"` (gradient is `0` at input `0`,
  matching PyTorch and tinygrad in 031), catching `> 0` mutated to `>= 0`.
- **c2_checkpoint_part_two**: added a 4×4 partial-pivoting trap one column in
  (`a[1,1] = 1e-20`, `a[2,1] = 1`) in `test "solve"`, catching pivot searches
  that don't inspect column `col` of every row below.

### A trap worth knowing: `expectApproxEqRel` accepts infinity

Zig 0.16's `std.math.approxEqRel(x, y, tol)` returns
`|x - y| <= max(|x|, |y|) * tol`, which is `inf <= inf`, true, for any finite
x against an infinite y. So `expectApproxEqRel(0.05, inf, 1e-9)` passes.
That is how the `- 1e-8` mutant of 132 first survived the new test. 132 now
checks with `expectApproxEqAbs`. 16 other templates use `expectApproxEqRel`
(049, 081, 090, 100, 147, 165, 176–179, 195, 197, 200, 202, 203, 206); none
has a surviving mutant, and in each the value under test can't plausibly be
infinite, so I left them. New tests should prefer `expectApproxEqAbs`, or
check `std.math.isFinite` first, when a wrong answer could be infinite.

### Allowlist review

Every entry in tools/mutants_ok.txt was re-read. Removed: the three 132
entries above. The rest are genuinely equivalent in their exercise's model
(symmetric arguments, ties of probability zero, return values nobody reads,
Verilog truncating to the target width, loops whose extra iteration is a
no-op modulo 8, etc.). Added 11 genuinely equivalent mutants surfaced by the
exhaustive pass:
- **212_uart_tx** (1): `{2'b1, shift[9:1]}` is truncated to `shift`'s 10 bits.
- **219_datapath** (3): ASR by 32 already yields 32 copies of the sign bit
  (`n <= 32`, `n < 33`), and `{33{value[31]}}` truncates to 32 bits.
- **237_address_spaces** (2): `(next_tlb - 1) & 7` steps round-robin backwards
  through all 8 symmetric TLB slots; deleting `return 1;` falls through with
  `(addr & -4096) | 3` (always non-zero) in `r0`.
- **240_shell** (1): deleting `return 0;` in `rm()` (callers ignore its
  return value).
- **c1_checkpoint_part_one** (1): `@max(b.len, a.len)` is symmetric.
- **c2_checkpoint_part_two** (3): `(v + mean) * (v - mean)` equals
  `v^2 - mean^2` (identical variance), `>=` tie-break in partial pivoting,
  and `var s: f64 = 1;` in attention (constant score shift cancels in
  softmax's `s - biggest`).
`python3 tools/check_allowlist.py`: `allowlist ok`.

## 2. Holes

`python3 tools/check_holes.py` over everything: `holes ok`. Every hole's
first error is on the hole, before and after this track's changes.

## 3. Accuracy review

Checked against the source the dev shell pins (tinygrad 411dd8d, November
9, 2026; `PYTHONPATH` in `nix develop`), and, where a claim is about
behaviour, by running tinygrad on `DEV=CPU` in the dev shell.

Fixed:

- **045**: said the new loop's axis type is UNROLL when it's cut off a
  reduce axis. Pinned tinygrad has no UNROLL axis type (AxisType is
  DEVICE, GLOBAL, LOCAL, WARP, WEAK, LOOP, UPCAST, PLACEHOLDER in
  uop/ops.py); a SPLIT makes an UPCAST range either way, and
  codegen/opt/postrange.py applies "don't unroll more than 32" when the
  range is a reduce range, "don't upcast more than 16" otherwise. 196
  already said this correctly.
- **181**: "checked against tinygrad master in November 2026" → the pinned
  commit 411dd8d (November 9, 2026), which is what was actually checked.
- **186**: quoted uir.py as added "to be studentgrad compatible". The
  commit that introduced tinygrad/uop/uir.py (#19242, which is the pinned
  411dd8d itself) is "switch to (mostly) studentgrad compatible uir"; now
  quoted exactly (checked with `gh api …/commits?path=tinygrad/uop/uir.py`).
- **193**: the "almost word for word" quote of bufferize_to_store
  (schedule/rangeify.py) now matches the source:
  `buf.index(idx).store(x.src[0].cast(dtype)).end(*rngs)` and
  `buf.after(do_store).cast(x.dtype)`; the cast is the dtype commit the
  exercise teaches.
- **202** and **TINYGRAD.md**: removed hardware specifics of the test
  machine (a "32 MB L2" for "a GPU like this one"; a GPU model name in
  TINYGRAD.md), per the brief's no-hardware-names rule. Now "a recent GPU:
  its L2 cache, tens of megabytes" and "an NVIDIA GPU".

Checked and correct (source file, or experiment):

- 025 "this can be wrong for loaded NaN": uop/symbolic.py:191.
- 040 `sum(a*b) + c` is ONE kernel, a batched softmax is THREE: measured
  (GlobalCounters.kernel_count, DEV=CPU). 192: a single-vector softmax is
  TWO: measured.
- 042/052 CPU backend renders C, compiles with clang `-nostdlib`:
  runtime/support/compiler_cpu.py; renderer/llvmir.py and renderer/x86.py
  exist.
- 043/199 REDUCE lowering (REG accumulator, identity store, update in the
  loop): codegen/__init__.py lower_reduce. 199's linearize priorities
  (PARAM -20, ALLOC -18, LOAD -1, STORE 1, RANGE 5, END -5, key
  (len(ranges), priority, slot)) and pm_add_control_flow:
  codegen/late/linearizer.py.
- 045/196 the two limits: codegen/opt/postrange.py:105–106; split_targets:
  postrange.py:15.
- 048/200 BEAM_MIN_PROGRESS 0.01 µs and the exit rule, early stop at 3x the
  best, disk cache: codegen/opt/search.py.
- 050 memory planner packs buffers at offsets in per-device arenas (TLSF),
  allocator LRU cache keyed by size: schedule/memory.py, device.py.
- 051 TinyJit runs normally on call 1, captures on call 2, replays after:
  engine/jit.py (cnt 0/1/>=2).
- 053 Tensor.shard(devices, axis): tensor.py:353.
- 076 `DEV=CPU NOOPT=1 DEBUG=4` on a [4, 3] sum(1): Lidx1 rows, Lidx0
  reduce, `float buf0[1]`: run, output matches.
- 109 ring all-reduce for > 2 devices above 256k elements: schedule/allreduce.py.
- 157/181 promo_lattice (weakint above bool, weakfloat between the 64-bit
  ints and fp8), least_upper_float, strong_dtype, commit_int: dtype.py.
- 158 signed power-of-two TRUNCDIV fix-up, magicgu "adapted from Hacker's
  Delight, Chapter 10": codegen/decomp/op.py.
- 182 _rop permutes reduced axes to the front, DISALLOW_BROADCAST,
  recursive_property, shape_to_shape_arg: uop/ops.py, helpers.py.
- 183 python_alu/exec_alu, floordiv(x, 0) = 0, SHL is plain `<<`,
  truncate: uop/ops.py, helpers.py, dtype.py.
- 184 substitute/toposort `enter_calls=False`: uop/ops.py:281, 504.
- 185 _min_max, pm_simplify_valid: uop/ops.py:1054, uop/symbolic.py:461.
- 187 DEBUG >= 5 prints render_uir: codegen/__init__.py:270.
- 191 apply_movement_op cases and the _apply_reshape "heavy lifting"
  comment: schedule/indexing.py:158–176.
- 192 new_range (size 1 → const 0), the three consumer cases, "fusion
  decision: REDUCE before the broadcast": schedule/indexing.py.
- 194 remove_bufferize (> 3 buffers, a REDUCE reading a buffer), its
  comment, split_store, to_define_global, "renumber the ranges starting
  with 0 so that kernel deduping works": schedule/rangeify.py.
- 198 get_grouped_dims, _group_dims, _split_dims (smallest divisor),
  reverse=True, CUDA limits (2^31-1, 65535, 65535)/(1024, 1024, 64):
  codegen/gpudims.py, renderer/cstyle.py:419–420.
- 205 cuda_sm80 in renderer/tc.py; the mma.sync m16n8k16 string:
  renderer/ptx.py render_wmma.
- 206 exp is exp2(x / ln 2): mixin/elementwise.py exp.
- Parts I–IV tinygrad mentions: README's "~25 low level ops" (015);
  Context(TRAINING=1) (039, 084); BatchNorm's running variance scaled by
  N / (N - C), i.e. B / (B - 1) for a linear layer (084); nn.Linear's
  uniform ±1/sqrt(in) (037, 082); nn.Embedding as an arange compare,
  where and sum (088); std's default correction=1 (102); MAX's gradient
  split evenly between ties (087, mixin/gradient.py); Threefry and the
  1.0-exponent trick (064, mixin/rand.py); Payne-Hanek in xsin (148);
  hand-written flash attention UOps for AMD in llm/kernels/amd.py (095).
- Every `tinygrad/...` path cited in the templates exists, and every
  snake_case or CAPS identifier on a line that mentions tinygrad exists in
  the pinned source (scripted check).

Maths spot-checks (Parts II–IV), all correct: 044 intensities (1/12, n/6);
057's system; 058's eigenvectors and the all-ones failure case; 059 LoRA
(65,536, 256x); 070's Newton iterates; 087's pooled values; 104's 80
parameters; 113's 0.5^50 < 1e-15; 127's γ^(4-s); 137's ties at 6 layers
and 20 at 100; 140's 112 GB; 142's 140 → 35 GB; 143's 100/127 and 4.5
bits; 145's 512 KB per token and 2 GB; 149's ~3.5%; 153's 32x/8x; 161's
12 loads for 32 FMAs; 164's 20x; 165's 500,000 bytes and 125,000 loads;
172's h = 8d/3; 178's C = 120 N² and Chinchilla's 70B/1.4T; 179's 239
tokens/s.

## 4. Hints

Rewrote 31 hints in build.zig that had become the answer itself (the
Verilog expression, the assembly lines, the whole C function, or in
190b's case the six tests): 190a, 190b, 196, 205, 210–213, 220–223, 225,
227, 229–245. Each now says what to look at and which question to ask,
pointing at the doc comment or diagram that already has the spec. Checked
each new hint against its template, and `zig build -Dn=211` / `-Dn=237`
print them. The other hints already guide without answering; 190a's hint
was also stale after the test changes and is rewritten.

## 5. Whole-course verify

`bash tools/verify.sh` over the whole course (`001`–`245`, `190a`, `190b`,
`c1`–`c7`): **254/254 `ok`** (every exercise and hard version fails as
shipped, every solution passes and is `zig fmt` clean). `zig build -Dsolutions
-Dn=237` / `-Dn=240` pass (`✓`), and `zig build -Dn=237` / `-Dn=240` fail at
the first hole with the updated hints.

## Found, not fixed

- `zig build -Dsolutions -Dn=190a` fails at argument parsing: `-Dn` is a
  `usize`, so the lettered exercises (190a, 190b) can't be selected alone.
  Not this track's to change (build.zig's option handling); `zig build`
  without `-Dn` still checks them in order.
- The `expectApproxEqRel` trap above, in 16 templates (no live gap found).
- TINYGRAD.md's GPU model name was in the history before this branch; only
  the working copy is fixed.

# spec-sync track: notes for the integrator

Checked on 2026-12-02 against:
- https://10-411.com/ (fetched 2026-12-02)
- the syllabus gist, revision `bc18ad8331` of 2026-11-25 (latest; the gist's
  `updated_at` of 2026-12-01 has no newer file revision)
- https://10-411.com/assignments/week1.pdf (PDF created 2026-11-19)
- tinygrad `tinygrad/uop/uir.py` at the pinned commit `411dd8d` (2026-11-09)
  and at master (2026-12-02)

project/README.md is mine and is already updated (commit "project/README:
checked against 10-411 on December 2, 2026"). Other tracks' week lines go
under the week headings there; each week has the same shape (Spec / Build /
Done when), so a track adds a bullet under **Build** and its numbers to the
week's title. Weeks 10 (formal verification) and 11 (LLM-based optimization)
are new and have no exercises yet: those are the natural places for them.

## README chapter-table rows (replace the current 35 and 36 rows)

| 35. The UOp | 181–185 | weak dtypes and the promotion lattice; the hash-consed UOp with tinygrad's leading-axis shape rules, EXTERN and BITCAST; exact ALU semantics (floor DIV/MOD, i32 wraparound, f32 rounding, bit casts); functions as PARAM and CALL; vmin/vmax and compile-time bounds checks |
| 36. UIR, the text format | 186–190, 188a, 190a–190b | parsing and printing UIR, 10-411's interchange format (and tinygrad's `uir.py`); an interpreter for memory, AFTER ordering, loops, movement ops and REDUCE; week 2's memory-ordering check (addrspace, storage_base, accesses); week 1's compiler exactly as graded (limits, bounds, scopes, cost); writing tests that catch other people's compiler bugs |

Rows 37 and 38 are unchanged.

## RESOURCES.md

Replace the 10-411 entry's "(checked November 2026)" with "(checked December
2, 2026)" and add the assignment:

- [10-411 week 1 assignment (draft PDF)](https://10-411.com/assignments/week1.pdf): the week 1 compiler's full spec: grammar, the four outcomes (MATCH, MISMATCH, REJECTED, OVERBUDGET), the byte, node, edge and cost limits, and each op's dtype, shape, bounds and cost rules. 190a implements it; project/week1 tests it. [chapter 36]

Broken links to fix in the tinygrad-source entry: on 2026-11-17 tinygrad moved
`tinygrad/schedule/` into `tinygrad/codegen/` ("schedule is codegen", #19395),
so the master links to `schedule/indexing.py` and `schedule/rangeify.py` are
404s. Either point them at `codegen/indexing.py` and `codegen/rangeify.py`, or
(better, since the course pins a commit) link the pinned commit:
https://github.com/tinygrad/tinygrad/blob/411dd8d54e8b1ddaa22dcfc760553f44e32ea95b/tinygrad/schedule/indexing.py
and .../tinygrad/schedule/rangeify.py. The templates cite `schedule/...`,
which is right for the pinned commit. Also new upstream and worth a link:
tinygrad's own formal spec, https://github.com/tinygrad/tinygrad/blob/master/spec/tinyspec.tex

## Spec changes found (since the November 4 revision project/README was checked against)

Gist:
1. Week 1 dtypes are void, bool, i32 (f32 removed). Week 1 CAST is "int <-> bool" only; RECIP removed from week 1.
2. Week 3 adds f32, RECIP ("no recip before floats") and BITCAST (f32 <-> i32, no shape change).
3. Week 7 (GPUs, in the gist's order) adds a BARRIER op.
4. "Real Models" is weeks 9–11; student projects weeks 12–End.

10-411.com (no history available; compared with what project/README said):
5. Test memory is `extern`, not `buffer` (weeks 2, 3, 6, 7, 8 examples).
6. Week 3's example is f32: `cast %i dtype=f32`, assert `[0.0 1.0 2.0]`.
7. New examples for weeks 6–8: `{ }` scopes, `gradient`, `url=`, `axis=LOCAL/GLOBAL`, `device=GPU`, `call` with no args, multi-axis `extern [2 2]`, multi-index into memory.
8. Schedule: week 7 memory hierarchies/kernels/threading (LOCAL), week 8 GPUs incl. tensor cores and flash attention, week 9 multi-GPU, week 10 formal verification (new), week 11 LLM-based optimization (new), final project 12–14.
9. Grading: compiler weeks 1–11; performance weeks 8–11 on a linear 0–100 curve; late days. The gist still has the older split (perf weeks 6–10, 25% project, 20% quizzes).
10. The week 1 PDF: typed literals (not weak), `param [] [lo hi] ... addrspace=ALU`, VOID `[]`, four outcomes, limits, cost and bounds rules.

tinygrad (after the pinned commit, not adopted since the pin predates them):
`Ops.EXTERN` (Nov 16, ParamArg, flat shape), UOp.range defaults to LOOP not
WEAK (Nov 17), CUSTOM_FUNCTION renamed NATIVE (Nov 18), schedule/ moved to
codegen/ (Nov 17), BufferizeOpts renamed StageOpts (Nov 27). 196's "LOOP,
WEAK" is right for the pin.

## What I changed for them

- 182: EXTERN, BITCAST, AddrSpace on PARAM/BUFFER/EXTERN/ALLOC args.
- 183: BITCAST semantics (two holes, tests); week-by-week dtype note.
- 186/187: parse and print extern, bitcast, addrspace=; tests use the site's current examples and week1.pdf's.
- 188: runs EXTERN and BITCAST; site's week 2/3 and week1.pdf examples pass.
- 185, 191–195: EXTERN treated as an input buffer; BITCAST renders to C (memcpy helpers) with a compiled bit-exact test.
- New 188a: week 2's ordering rule (addrspace, storage_base, accesses).
- 190a: four more plantable bugs; a test that runs project/week1/tests.
- 190b: ten bugs and ten tests (was six).
- project/week1/: 76 test files and grade.sh.
- minicompiler.zig: header lists where it differs from the spec (unchanged code).

## Open issues

- Week 2's SHRINK with a symbolic offset, and week 5's STACKs in SHRINK's
  params: Part V's offsets are constants (182 asInts). Supporting them touches
  182, 189, 191 and 193.
- 186 doesn't parse `axis=`, `device=`, `url=`; 182 rejects multi-axis
  buffers. So the site's week 6–8 examples don't run yet. tinygrad's EXTERN
  is flat too; the site writes `extern [2 2]`.
- Ambiguities in week1.pdf that 190a resolves one way: `0xffffffff` (too big,
  rejected); whether a node shared between a CALL body and the outer scope is
  charged in both (it is); "ALU returns must be scalar" read as the assert's
  left side being a scalar.
- TINYGRAD.md names a GPU model ("an RTX 5060 Ti"); the brief forbids
  hardware model names. Not my file; flagging it.

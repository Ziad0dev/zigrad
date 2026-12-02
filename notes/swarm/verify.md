# Integrator notes: `verify` track (Part VIII — Formal verification, 265–268)

## Scope & completeness

Exercises **265–268** form a complete, self-contained 4-exercise chapter on formal verification for an ML compiler (10-411 week 10):

- `265_dpll.zig`: DPLL SAT solver with unit propagation and backtracking, cross-checked against brute force on 400 random 3-SAT instances and pigeonhole formulas.
- `266_cdcl.zig`: CDCL solver with two watched literals, 1UIP conflict analysis, non-chronological backjumping, VSIDS, phase saving, and Luby restarts; every learned clause is verified to follow from the formula. Exports `//@export sat`.
- `267_bitblast.zig`: bit-blasting UOp ALU operations (wrapping ADD/MUL, barrel-shifter SHL, signed CMPLT, floor DIV/MOD including div-by-zero) into Tseitin CNF with constant folding and hash-consed gates; verified exhaustively at 4 bits and against `183_alu.zig`'s `execAlu` at 32 bits. Exports `//@export bitblast`.
- `268_prove_rewrites.zig`: miter-based equivalence prover for UOp rewrite rules with side-condition assumptions, bounded `RANGE`s, and counterexample extraction; proves strength reduction, MOD identities, floor-division properties, and shows where `191`'s `(r*c + y) DIV c -> r + y DIV c` wraps on full i32s and holds under index bounds. Exports `//@export prove`.

Quality over quantity: `265–268` is cohesive and complete as a 4-exercise chapter (no 269/270 added; `268`'s header comment notes that the same miter/solver checks out-of-bounds safety as in tinygrad's `validate_index_with_z3`).

## README.md chapter-table row

Ready to paste into the Part VIII table (adjust chapter number when integrating):

```markdown
| XX. Formal verification | 265–268 | a DPLL SAT solver; CDCL with two watched literals, 1UIP clause learning and backjumping; bit-blasting UOp ALU ops with Tseitin clauses, constant folding and hash-consed gates; proving compiler rewrite rules with a miter and extracting counterexamples |
```

## Learning-path update (optional)

In the 10-411 learning path row in `README.md`, add `265–268` for formal verification of rewrites (week 10).

## RESOURCES.md entries

```markdown
## Formal verification [chapter XX]

- [Z3 Prover](https://github.com/Z3Prover/z3) and the [Programming Z3 guide](https://microsoft.github.io/z3guide/): Microsoft Research's SMT solver, used by tinygrad's `tinygrad/uop/validate.py` (`validate_index_with_z3`, `z3_bv`) and `test/null/test_uop_symbolic.py` (`check_equal_z3`). [exercises 265–268]
- [SAT/SMT by Example](https://smt.st/) (Dennis Yurichev): free book packed with worked examples of SAT, bit-blasting, and proving bit-vector equivalence. [exercises 265–268]
- [MiniSat](https://github.com/niklasso/minisat) (Niklas Eén and Niklas Sörensson, *An Extensible SAT-solver*, 2003): the compact CDCL architecture (two watched literals, 1UIP learning, VSIDS, restarts) that exercise 266 follows. [exercise 266]
- *The Art of Computer Programming*, Vol. 4, Fascicle 6: *Satisfiability* (Donald E. Knuth, 2015): DPLL, watched literals, CDCL, and Tseitin encodings in full depth. [exercises 265–267]
```

## project/README.md week-map lines

For 10-411 Week 10 (if the syllabus's week 10 formal-verification topic is mapped alongside or in place of multi-GPU):

```markdown
- Prove rewrite rules and index bounds with a SAT solver and bit-blasting (265–268): DPLL (265), CDCL with watched literals and 1UIP learning (266), bit-blasting ALU ops (267), and miter-based equivalence proofs with counterexamples (268).
```

## Integrator checklist / cross-track notes

- **`build.zig`**: entries for `265_dpll.zig` through `268_prove_rewrites.zig` are appended in one block under `// ── Part VIII, formal verification: 10-411 week 10 (verify)` right after `c7_checkpoint_part_seven.zig`.
- **`tools/mutants_ok.txt`**: contains equivalent-mutant entries for `266_cdcl`, `267_bitblast`, and `268_prove_rewrites` (symmetry of `eq(l, r)` vs `eq(r, l)`). All pass `python3 tools/check_allowlist.py`.
- **Exports / includes**: `266` exports `sat`; `267` includes `sat`, `dtypes`, `uop_core`, `uop_rules`, `alu` and exports `bitblast`; `268` includes `sat`, `bitblast`, `dtypes`, `uop_core`, `uop_rules`, `alu` and exports `prove`. No modifications were made to any earlier exercises.
- **No hardware-specific or personal data** appears in any file or commit message.

# Tooling track: notes for the integrator

Branch `swarm/tooling`. No exercises. Changes: `build.zig` (logic only, the
`exercises` list is untouched), `tools/gen.py`, `tools/verify.sh`,
`tools/check_holes.py`, `tools/check_allowlist.py`, `tools/mutate.py` (a lint
fix), the new `tools/check_all.sh`, and `.github/workflows/check.yml`.

## Merging

- `build.zig`: other tracks only append entries after the `c7` line; this
  branch changes nothing in that list, only the code below it and the doc
  comment above it. Their blocks should merge without conflicts.
- `tools/verify.sh` and `tools/check_holes.py` were largely rewritten. If the
  `qa` or `verify` track also edits them, take this branch's version and
  re-apply their change on top.
- After merging every track, run `bash tools/verify.sh` once: it now also
  checks that `build.zig` lists every template exactly once and nothing else.

## README.md is now read by `zig build`

`-Dchapter`, `-Dpart`, `-Dpath`, `-Dlist` and `-Dprogress` read the course's
map from README.md at build time, so there is one source of truth and a new
chapter needs only its README row. Keep these formats (they are the current
ones):

- a part is a heading `## Part <Roman numeral>: <title>` (`## Part VIII: ...`
  works; checkpoint `cN` belongs to Part N);
- a chapter is a table row under it, `| 48. Title | 246–250 | ... |`: the
  chapter number, a dot and a space, then the exercise range (three-digit
  numbers, an en dash or a hyphen; one number for a one-exercise chapter);
- the learning paths are the table under `## Learning paths`. Its second
  column's three-digit numbers and ranges are the path (`001 to 245` also
  counts as a range). So when exercises past 245 are added, update the
  "everything" row to `001 to <last>`, and Part VII's row if Part VII grows.
  A row without numbers (the hard-mode row) is not a runnable path.

A selection that contains every numbered exercise of a part also gets that
part's checkpoint (so `-Dpath=compiler` includes c5 and c6, `-Dchapter=41`
does not include c6, but a chapter that is a whole part, like a one-chapter
Part VIII, does include its checkpoint).

Tested with fixtures in a fresh clone: exercises 246, 247a, 247b, 248 and
checkpoints c8, c9 under new `## Part VIII` / `## Part IX` sections and a new
learning-path row all work with -Dn, -Dcheckpoint, -Dchapter, -Dpart (8 and
IX), -Dpath, -Dlist, -Dprogress, -Dhard, -Dsolutions, verify.sh,
check_holes.py and mutate.py.

## README "Getting started" table: rows to add

Replace the command table with this (it keeps the existing rows and adds the
new ones where they fit):

```markdown
| Command | What it does |
|---|---|
| `zig build` | Check all exercises in order |
| `zig build -Dwatch` | The same, but it stays running: save the file and it is checked again |
| `zig build -Dn=17` | Check only exercise 17 (`-Dn=190` checks 190, 190a and 190b) |
| `zig build -Dchapter=3` | Check only chapter 3 |
| `zig build -Dpart=2` | Check only Part II, with its checkpoint (`-Dpart=II` works too) |
| `zig build -Dpath=compiler` | Follow a learning path, by number or by a word of its goal (`-Dpath=list` shows them) |
| `zig build -Dprogress` | Progress bars per part and chapter, filled in and in hard mode, and what to do next |
| `zig build -Dlist` | Every exercise, and whether it passes |
| `zig build -Dsolutions` | Check the reference solutions |
| `zig build -Dcheckpoint=2` | Check only checkpoint 2 |
| `zig build -Dhard` | Hard mode: the same course from `hard/`, where you write whole functions instead of filling blanks |
| `zig build -Dfresh` | Recheck everything, ignoring remembered passes |
| `zig test exercises/017_reduce_axis.zig` | Run one file's tests directly (`zig test -lc ...` for Part VI, which loads the GPU driver; `zig build` adds it for you) |
```

And after the table, one sentence:

```markdown
The options combine: `zig build -Dhard -Dchapter=3 -Dwatch` works through chapter 3 in hard mode, rechecking on every save, and `zig build -Dprogress -Dpath=compiler` shows how far along a path you are.
```

In "Fix the file, run `zig build` again, and repeat.", optionally add:
"Or run `zig build -Dwatch` once and keep it open beside your editor."

## README "How to get the most out of it": one line for spacing

After "A good rhythm: fill in a chapter today, do the previous chapter in hard
mode tomorrow.", add: "`zig build -Dprogress` tracks both, and names the
chapter that is due for hard mode."

## README "Learning paths": make the rows runnable

After the table's closing sentence ("`zig build -Dn=N` checks a single
exercise."), add:

```markdown
Every row is runnable: `zig build -Dpath=compiler` checks just that path's exercises in order (and the checkpoint of each part it covers whole), and `-Dpath=maths`, `-Dpath=kernels`, `-Dpath=llm`, `-Dpath=machine`, `-Dpath=today` pick the others. Any word of the goal that no other row has works, or the row's number; `zig build -Dpath=list` lists them.
```

## README "Maintaining the exercises": the tools block and CI paragraph

Replace the `sh` block with:

```sh
python3 tools/gen.py           # regenerate exercises/, hard/ and solutions/ (writes only what changed)
python3 tools/gen.py --check   # are they up to date? (changes nothing)
tools/verify.sh                # every exercise fails (both versions), every solution passes and is zig fmt clean, build.zig lists every template
tools/verify.sh 07 c1          # just exercises 070-079 and checkpoint 1 (JOBS=N to change how many run at once)
python3 tools/check_holes.py   # every compile error points at a ??? hole
python3 tools/mutate.py 18     # mutation testing: do the tests catch wrong answers?
python3 tools/check_allowlist.py   # every allowlisted mutant matches exactly one hole
tools/check_all.sh             # all of the above and the rest of CI, in order, with a summary
tools/check_all.sh --mutate-since origin/main   # ... plus mutation testing of what you changed
```

And the CI paragraph:

```markdown
GitHub Actions runs `tools/check_all.sh` on every push and pull request (`.github/workflows/check.yml`), with mutation testing on the templates a change touches, and on everything once a week. CI has no GPU, so Part VI's tests compile their kernels there and skip the rest. It installs Icarus Verilog, so Part VII runs in full; if that install fails, those tests skip and CI says so in a warning.
```

## Open issues

- `zig build -Dwatch` polls `stat` every 300 ms rather than using inotify:
  it is portable (Linux, macOS, Windows) and costs nothing measurable; while
  waiting the build runner process used 0.0% CPU in `ps`.
- `-Dlist` over the whole course prints about 320 lines; it is meant to be
  combined with `-Dchapter`, `-Dpart` or `-Dpath`, or piped to `less`.

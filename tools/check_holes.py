#!/usr/bin/env python3
"""Check that every ??? hole gives a helpful error.

For each template, answer the first k holes (k = 0, 1, 2, ...) and leave the
rest as shipped. `zig ast-check` must then report its first error on a line
that still has a ??? in it, so a student is always pointed at a hole, never
at some confusing line elsewhere.

Usage: python3 tools/check_holes.py [prefix ...]   e.g. tools/check_holes.py 16 c1
  options: --jobs N (default: the number of CPUs)
"""
import argparse
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import gen  # noqa: E402

INLINE = re.compile(r"⟪(.*?)\|\|\|(.*?)⟫")


def render(text, k):
    """Answer the first k ??? holes; leave the rest as in the exercise."""
    count = [0]

    def pick(sol, ex):
        if "???" in ex:
            count[0] += 1
            return sol if count[0] <= k else ex
        return ex

    lines, mode, sol, ex = [], None, [], []
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s == "//⟪":
            mode, sol, ex = "sol", [], []
            continue
        if s == "//|||" and mode == "sol":
            mode = "ex"
            continue
        if s == "//⟫" and mode:
            lines.append(pick("".join(sol), "".join(ex)))
            mode = None
            continue
        if mode == "sol":
            sol.append(line)
            continue
        if mode == "ex":
            ex.append(line)
            continue
        lines.append(INLINE.sub(lambda m: pick(m.group(1), m.group(2)), line))
    return "".join(lines), count[0]


def code_has_hole(src):
    return any("???" in l and not l.strip().startswith("//") for l in src.splitlines())


def first_error(path):
    """(line number, message) of the first error `zig ast-check` reports, or None."""
    r = subprocess.run(["zig", "ast-check", str(path)], capture_output=True, text=True)
    errs = re.findall(r":(\d+):\d+: error: (.*)", r.stderr)
    return (int(errs[0][0]), errs[0][1]) if errs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefixes", nargs="*")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    tpls = [t for t in sorted(gen.TPL.glob("*.zig")) if not a.prefixes or t.name.startswith(tuple(a.prefixes))]
    if not tpls:
        print("no templates match", " ".join(a.prefixes))
        sys.exit(1)

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        # One job per source to check: (what it is, the source).
        jobs = []
        for tpl in tpls:
            text = gen.expand_includes(tpl.read_text())
            _, holes = render(text, 0)
            for k in range(holes):
                src, _ = render(text, k)
                if code_has_hole(src):
                    jobs.append((f"{tpl.name}, {k} holes answered", src))
            # hard mode: the first error must be on a ??? too
            src = gen.render_raw(gen.harden(text), False)
            if code_has_hole(src):  # else only planted bugs, kept as they are: it compiles, and its tests fail
                jobs.append((f"{tpl.name}, hard mode", src))

        def check(job):
            i, (what, src) = job
            f = pathlib.Path(tmp) / f"{i}.zig"
            f.write_text(src)
            err = first_error(f)
            if err is None:
                return f"BAD  {what}: no error, but ??? remain"
            line = src.splitlines()[err[0] - 1]
            if "???" not in line:
                return f"BAD  {what}: first error is not on a hole: {line.strip()}"
            return None

        with ThreadPoolExecutor(a.jobs) as pool:
            bad = [r for r in pool.map(check, enumerate(jobs)) if r]
    for line in bad:
        print(line)
    summary = f"{len(jobs)} sources of {len(tpls)} templates checked in {time.time() - t0:.0f}s"
    print(f"holes ok: {summary}" if not bad else f"{len(bad)} problems: {summary}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

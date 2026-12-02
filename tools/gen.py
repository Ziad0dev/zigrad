#!/usr/bin/env python3
"""Generate exercises/ and solutions/ from tools/templates/.

Usage: python3 tools/gen.py            regenerate exercises/, hard/ and solutions/
       python3 tools/gen.py --check    only check that they are up to date
                                       (exit status 1, and the stale files, if not)

Template syntax:
  inline:  ⟪solution text|||exercise text⟫
  block:   a line containing only //⟪  starts the solution part,
           a line //|||  switches to the exercise part,
           a line //⟫  ends it.
  include: a line //@include name  pastes in shared code: a region some
           template exported, or else tools/templates/snippets/name.zig.
           An indented //@include is indented to match, so it can sit in
           `const ns = struct { ... };` to keep colliding names apart.
  export:  lines //@export name ... //@end  around code (holes allowed)
           make its finished version includable by later exercises, so
           an exercise and the code that builds on it can't drift apart.

Each template also gives a third file, in hard/: the same exercise with
no blanks to fill in. Every function that has a hole loses its whole
body instead (see harden()), and the same tests check it.
"""
import argparse
import os
import pathlib
import re
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent  # repo root
TPL = pathlib.Path(__file__).resolve().parent / "templates"
INLINE = re.compile(r"⟪(.*?)\|\|\|(.*?)⟫")

SOLUTION_BANNER = (
    "// Reference solution. Try the exercise in exercises/ first:\n"
    "// struggling a bit is how this stuff sticks.\n"
)


_exports: dict[str, str] | None = None
_export_owner: dict[str, str] = {}  # export name -> the template that defines it


def exports() -> dict[str, str]:
    """Every //@export region of every template, as finished (solution) code."""
    global _exports
    if _exports is None:
        _exports = {}
        for tpl in sorted(TPL.glob("*.zig")):
            name, region = None, []
            for line in tpl.read_text().splitlines(keepends=True):
                s = line.strip()
                if s.startswith("//@export "):
                    name, region = s.split()[1], []
                    assert not (TPL / "snippets" / f"{name}.zig").exists(), f"{tpl.name}: //@export {name} would hide snippets/{name}.zig"
                    assert name not in _exports, f"{tpl.name}: //@export {name} is exported twice"
                elif s == "//@end" and name is not None:
                    _exports[name] = render_raw(expand_includes("".join(region)), True)
                    _export_owner[name] = tpl.name
                    name = None
                elif name is not None:
                    region.append(line)
            assert name is None, f"{tpl.name}: //@export {name} has no //@end"
    return _exports


def expand_includes(text: str) -> str:
    out = []
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("//@include "):
            name = s.split()[1]
            ex = exports()
            code = ex[name] if name in ex else (TPL / "snippets" / f"{name}.zig").read_text()
            # An indented include lands inside a container (`const arm =
            # struct { ... };`), so two parts of the course whose names
            # collide (Part V's Op and Part VII's) can share one file.
            # Indent it to match, so the file stays zig fmt clean.
            pad = line[: len(line) - len(line.lstrip())]
            if pad:
                code = "".join(pad + l if l.strip() else l for l in code.splitlines(keepends=True))
            out.append(code)
        elif s.startswith("//@export ") or s == "//@end":
            continue
        else:
            out.append(line)
    return "".join(out)


def render(text: str, want_solution: bool) -> str:
    return render_raw(expand_includes(text), want_solution)


def render_raw(text: str, want_solution: bool) -> str:
    out = []
    mode = None  # None, "sol", "ex"
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s == "//⟪":
            mode = "sol"
            continue
        if s == "//|||" and mode == "sol":
            mode = "ex"
            continue
        if s == "//⟫" and mode is not None:
            mode = None
            continue
        if mode == "sol" and not want_solution:
            continue
        if mode == "ex" and want_solution:
            continue
        out.append(INLINE.sub(lambda m: m.group(1) if want_solution else m.group(2), line))
    assert mode is None, "unterminated block"
    return "".join(out)


FN_START = re.compile(r"^(\s*)(?:pub )?(?:inline )?fn \w+\(")
HARD_MAX_BODY = 40  # lines; a longer function keeps its fill-in holes
HARD_BANNER = (
    "// HARD MODE (zig build -Dhard): no blanks to fill in. Every function\n"
    "// marked ??? has lost its whole body: write it, from its doc comment,\n"
    "// its signature and the tests. The gentler version of this file is in\n"
    "// exercises/, and the answer in solutions/.\n"
)
HARD_BODY = "???; // write this function's body\n"


def functions(lines: list[str]) -> list[tuple[int, int]]:
    """(last header line, closing brace line) of every function, by zig fmt's layout."""
    out = []
    for i, line in enumerate(lines):
        m = FN_START.match(line)
        if not m:
            continue
        indent = m.group(1)
        head = next((k for k in range(i, min(i + 12, len(lines))) if lines[k].rstrip().endswith("{")), None)
        if head is None:
            continue
        close = next((j for j in range(head + 1, len(lines)) if lines[j].rstrip("\n") == indent + "}"), None)
        if close is not None:
            out.append((head, close))
    return out


def planted_bug(lines: list[str], h: int) -> bool:
    """Whether the hole starting on line h shows the student a wrong
    answer to find (⟪1|||0⟫), rather than a blank to fill in."""
    if lines[h].strip() == "//⟪":
        j = next(i for i in range(h, len(lines)) if lines[i].strip() == "//|||")
        k = next(i for i in range(j, len(lines)) if lines[i].strip() == "//⟫")
        return "???" not in "".join(lines[j + 1 : k])
    return any("???" not in m.group(2) for m in INLINE.finditer(lines[h]))


def harden(text: str) -> str:
    """The template with the body of each function that has a hole replaced
    by one hole. Holes outside functions (in tests, in constants) stay."""
    own, sep, rest = text.partition("// ─── Finished code from earlier exercises")
    lines = own.splitlines(keepends=True)
    is_hole = [("⟪" in l or l.strip() in ("//|||", "//⟫")) for l in lines]
    fns = functions(lines)
    chosen, keep = set(), set()
    for h in (i for i, x in enumerate(is_hole) if x and "⟪" in lines[i]):
        inside = [(a, b) for a, b in fns if a < h < b]
        if not inside:
            continue
        a, b = max(inside)  # the innermost: the one that starts last
        if planted_bug(lines, h):
            # "find the bug in this function" needs the function: keep it
            keep.add((a, b))
        elif b - a - 1 <= HARD_MAX_BODY:
            chosen.add((a, b))
    chosen -= keep
    out, skip_to = [], -1
    for i, line in enumerate(lines):
        if i < skip_to:
            continue
        out.append(line)
        hit = next(((a, b) for a, b in chosen if a == i), None)
        if hit:
            indent = re.match(r"\s*", lines[hit[1]]).group(0) + "    "
            out.append(indent + HARD_BODY)
            skip_to = hit[1]
    return "".join(out) + sep + rest


def generate() -> dict[pathlib.Path, str]:
    """Every generated file, path -> contents."""
    exports()  # fills _export_owner
    out = {}
    for tpl in sorted(TPL.glob("*.zig")):
        text = tpl.read_text()
        # An exercise may only build on EARLIER ones: including a later
        # exercise's export would paste that exercise's answers into this one.
        for line in text.splitlines():
            if line.strip().startswith("//@include "):
                owner = _export_owner.get(line.split()[1])
                if owner is not None and owner >= tpl.name:
                    raise SystemExit(f"{tpl.name}: //@include {line.split()[1]} comes from {owner}, which isn't an earlier exercise")
        ex = render(text, False)
        sol = render(text, True)
        if ex == sol:
            raise SystemExit(f"{tpl.name}: exercise has no holes")
        out[ROOT / "exercises" / tpl.name] = ex
        hard = render_raw(harden(expand_includes(text)), False)
        out[ROOT / "hard" / tpl.name] = (HARD_BANNER if hard != ex else "") + hard
        out[ROOT / "solutions" / tpl.name] = SOLUTION_BANNER + sol
    return out


UMASK = os.umask(0)
os.umask(UMASK)


def write(path: pathlib.Path, text: str) -> None:
    """Replace path atomically, so a learner's editor or a running
    `zig build -Dwatch` never sees half a file."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.chmod(tmp, 0o666 & ~UMASK)  # mkstemp makes it 0600
        os.replace(tmp, path)
    except BaseException:
        pathlib.Path(tmp).unlink(missing_ok=True)
        raise


def main():
    ap = argparse.ArgumentParser(description="Generate exercises/, hard/ and solutions/ from tools/templates/.")
    ap.add_argument("--check", action="store_true", help="change nothing; fail if a generated file is stale")
    a = ap.parse_args()

    want = generate()
    have = {f for d in ("exercises", "solutions", "hard") if (ROOT / d).is_dir() for f in (ROOT / d).glob("*.zig")}
    stale = sorted(f for f, text in want.items() if not f.exists() or f.read_text() != text)
    extra = sorted(have - want.keys())
    rel = lambda f: f.relative_to(ROOT)  # noqa: E731

    if a.check:
        for f in stale:
            print(f"stale    {rel(f)}")
        for f in extra:
            print(f"no template for {rel(f)}")
        n = len(want) // 3
        if stale or extra:
            print(f"{len(stale) + len(extra)} generated files are out of date: run python3 tools/gen.py")
            sys.exit(1)
        print(f"generated files up to date ({n} templates)")
        return

    # Write only what changed, so file times (and editors, and -Dwatch) are
    # left alone for everything else.
    for d in ("exercises", "solutions", "hard"):
        (ROOT / d).mkdir(exist_ok=True)
    for f in stale:
        write(f, want[f])
        print("generated", rel(f))
    for f in extra:
        f.unlink()
        print("removed", rel(f))
    print(f"{len(want) // 3} templates: {len(stale)} files written, {len(extra)} removed")


if __name__ == "__main__":
    main()

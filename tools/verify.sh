#!/usr/bin/env bash
# Regenerate exercises/, hard/ and solutions/, then check that every
# exercise fails as shipped (in both versions), every solution passes, and
# solutions are zig-fmt clean. Also checks that build.zig lists exactly the
# templates there are.
# Exercises that need extra `zig test` flags say so in a line
# `// zig test flags: ...` (the GPU exercises link libc: -lc).
#
# Usage: tools/verify.sh [prefix ...]     e.g. tools/verify.sh 05 c1
#   JOBS=N tools/verify.sh                how many files to check at once
#                                         (default: the number of CPUs)
set -u
cd "$(dirname "$0")/.." || exit 1
python3 tools/gen.py > /dev/null || exit 1
start=$SECONDS

jobs=${JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}

# The templates to check: all, or those starting with one of the prefixes.
files=()
for t in tools/templates/*.zig; do
  f=${t##*/}
  if [ $# -eq 0 ]; then files+=("$f"); continue; fi
  for p in "$@"; do
    case $f in "$p"*) files+=("$f"); break ;; esac
  done
done
if [ ${#files[@]} -eq 0 ]; then echo "no templates match: $*"; exit 1; fi

# build.zig must list every template, and nothing else. (Its order is the
# course order, which only a person can judge: new parts are appended.)
listed=$(sed -n 's/^ *\.{ \.file = "\([^"]*\)".*/\1/p' build.zig | sort)
have=$(cd tools/templates && printf '%s\n' *.zig | sort)
registry=$(
  comm -23 <(echo "$have") <(echo "$listed") | sed 's/^/BAD  not in build.zig: /'
  comm -13 <(echo "$have") <(echo "$listed") | sed 's/^/BAD  in build.zig, but no template: /'
  echo "$listed" | uniq -d | sed 's/^/BAD  twice in build.zig: /'
)

check() {
  f=$1
  flags=$(sed -n 's#^// zig test flags: ##p' "solutions/$f" | head -1)
  # shellcheck disable=SC2086
  if zig test $flags "exercises/$f" > /dev/null 2>&1; then echo "BAD  exercise passes: $f"; return; fi
  # hard/ is often the very same file as exercises/: don't check it twice
  # shellcheck disable=SC2086
  if ! cmp -s "exercises/$f" "hard/$f" && zig test $flags "hard/$f" > /dev/null 2>&1; then echo "BAD  hard exercise passes: $f"; return; fi
  # shellcheck disable=SC2086
  if ! out=$(zig test $flags "solutions/$f" 2>&1); then echo "BAD  solution fails: $f"; echo "$out" | tail -25 | sed 's/^/     /'; return; fi
  if ! zig fmt --check "solutions/$f" > /dev/null 2>&1; then echo "BAD  not zig fmt clean: $f"; return; fi
  # Tests skip themselves without a GPU or without iverilog: say so.
  if grep -Eq "[1-9][0-9]* skipped" <<< "$out"; then echo "ok   $f  (some tests skipped)"; return; fi
  echo "ok   $f"
}
export -f check
# Each file's report goes to its own file, then all of them in order: a
# failing solution's report has several lines, which must stay together.
VERIFY_TMP=$(mktemp -d)
export VERIFY_TMP
trap 'rm -rf "$VERIFY_TMP"' EXIT
# shellcheck disable=SC2016 # expanded by the inner bash
printf '%s\n' "${files[@]}" | xargs -P "$jobs" -I{} bash -c 'check "$1" > "$VERIFY_TMP/$1.out"' _ {}
out=$(for f in "${files[@]}"; do cat "$VERIFY_TMP/$f.out"; done)
if [ -n "$registry" ]; then out=$(printf '%s\n%s' "$registry" "$out"); fi
echo "$out"

ok=$(grep -c "^ok " <<< "$out")
skips=$(grep -c "(some tests skipped)" <<< "$out")
bad=$(grep "^BAD" <<< "$out")
echo
summary="verify: $ok of ${#files[@]} ok in $((SECONDS - start))s, $jobs at a time"
if [ "$skips" -gt 0 ]; then summary+=" ($skips with tests skipped: no GPU, or no iverilog?)"; fi
echo "$summary"
if [ -n "$bad" ]; then
  echo "$(grep -c . <<< "$bad") problems:"
  echo "$bad"
  exit 1
fi

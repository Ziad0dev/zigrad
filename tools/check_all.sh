#!/usr/bin/env bash
# The whole verification suite, in order: what CI runs, and what to run
# before you commit. Each step runs even if an earlier one failed, and a
# summary at the end says which failed.
#
# Usage: tools/check_all.sh [options] [prefix ...]
#   prefix ...           narrow verify.sh, check_holes.py and --mutate-all to
#                        these exercises (e.g. 18 c2); the other steps always
#                        cover everything
#   --mutate-since REF   also mutation-test the templates changed since REF
#                        (and the exercises that include them)
#   --mutate-all         also mutation-test every exercise (slow)
#
# GPU tests skip without an NVIDIA GPU, and Part VII's hardware tests skip
# without iverilog: the suite still passes, and verify.sh counts the skips.
set -u
cd "$(dirname "$0")/.." || exit 1

mutate=()
prefixes=()
while [ $# -gt 0 ]; do
  case $1 in
    --mutate-since)
      if [ $# -lt 2 ]; then echo "--mutate-since needs a git ref"; exit 2; fi
      mutate=(--since "$2"); shift 2 ;;
    --mutate-all) mutate=(all); shift ;;
    -h|--help) sed -n '2,/^set -u/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option $1 (try --help)"; exit 2 ;;
    *) prefixes+=("$1"); shift ;;
  esac
done

names=()
results=()
times=()
step() {
  local name=$1 t=$SECONDS status
  shift
  printf '\n━━ %s\n' "$name"
  "$@"
  status=$?
  names+=("$name")
  results+=("$status")
  times+=($((SECONDS - t)))
}

step "generated files are up to date (gen.py --check)" python3 tools/gen.py --check
step "every exercise fails, every solution passes (verify.sh)" bash tools/verify.sh "${prefixes[@]}"
step "every error points at a ??? hole (check_holes.py)" python3 tools/check_holes.py "${prefixes[@]}"
step "allowlisted mutants each match one hole (check_allowlist.py)" python3 tools/check_allowlist.py
step "the build runner passes on the solutions (zig build -Dsolutions)" zig build -Dsolutions
step "the one-file example (examples/tinygrad_in_one_file.zig)" zig test examples/tinygrad_in_one_file.zig
step "the final project's compiler (project/minicompiler.zig)" zig test project/minicompiler.zig
step "formatting (zig fmt --check)" zig fmt --check build.zig examples project
if [ "${mutate[0]:-}" = all ]; then
  step "mutation testing (mutate.py)" python3 tools/mutate.py "${prefixes[@]}"
elif [ ${#mutate[@]} -gt 0 ]; then
  step "mutation testing, changed since ${mutate[1]} (mutate.py)" python3 tools/mutate.py "${mutate[@]}"
fi

printf '\n━━ summary\n'
failed=0
for i in "${!names[@]}"; do
  if [ "${results[$i]}" -eq 0 ]; then mark="ok  "; else mark="FAIL"; failed=$((failed + 1)); fi
  printf '%s %5ss  %s\n' "$mark" "${times[$i]}" "${names[$i]}"
done
if [ "$failed" -gt 0 ]; then
  echo "$failed of ${#names[@]} steps failed"
  exit 1
fi
echo "all ${#names[@]} steps passed"

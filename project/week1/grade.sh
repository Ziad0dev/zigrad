#!/usr/bin/env bash
# Grade a week-1 compiler against test files, the way 10-411 does: the
# compiler prints one line per file, "<OUTCOME> <path>", and each file's
# name says the outcome it expects (no prefix: MATCH; mismatch_, rejected_,
# overbudget_). Works with a compiler in any language.
#
# Usage:  project/week1/grade.sh <compiler command> [test files...]
#   project/week1/grade.sh ./compile
#   project/week1/grade.sh "zig run solutions/190a_week_one.zig --"
# With no files, it runs every .uir file in project/week1/tests.
set -euo pipefail
if [ $# -lt 1 ]; then
  echo "usage: $0 <compiler command> [test files...]" >&2
  exit 2
fi
read -r -a compiler <<< "$1"
shift
if [ $# -eq 0 ]; then
  set -- "$(dirname "$0")"/tests/*.uir
fi

expected() {
  case "$(basename -- "$1")" in
    mismatch_*) echo MISMATCH ;;
    rejected_*) echo REJECTED ;;
    overbudget_*) echo OVERBUDGET ;;
    *) echo MATCH ;;
  esac
}

out=$(mktemp)
trap 'rm -f -- "$out"' EXIT
# one run for all the files, as the autograder does
"${compiler[@]}" "$@" > "$out" || true

pass=0
fail=0
for f in "$@"; do
  want=$(expected "$f")
  # the line for this file: "<OUTCOME> <path>", the path exactly as given
  got=$(awk -v p="$f" 'substr($0, index($0, " ") + 1) == p { print $1; exit }' "$out")
  if [ "$got" = "$want" ]; then
    pass=$((pass + 1))
  else
    fail=$((fail + 1))
    echo "FAIL $f: expected $want, got ${got:-no line}"
  fi
done
echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]

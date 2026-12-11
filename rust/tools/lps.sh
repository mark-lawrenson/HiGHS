#!/usr/bin/env bash
# lps.sh [option=value ...]
# Runs diff.sh on every LP in check/instances (no integer markers, semi bounds or quadratic
# terms, under 3 MB) with the options given, and prints one line per model: match, DIFFERS
# with the fields that differ, or no-answer. Full outputs stay in target/lps/<model>.txt.
#   tools/lps.sh presolve=off
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out=$here/target/lps
mkdir -p "$out"
match=0 differ=0 none=0
for f in "$here"/../check/instances/*.mps; do
    grep -qiE 'MARKER|^ *(BV|UI|LI|SC|SI) |QUADOBJ|QMATRIX|QSECTION' "$f" && continue
    [ "$(stat -c%s "$f")" -lt 3000000 ] || continue
    name=$(basename "$f" .mps)
    DIFF_TIMEOUT=${DIFF_TIMEOUT:-60} "$here/tools/diff.sh" "$f" "$@" >"$out/$name.txt" 2>&1
    case $? in
        0) echo "$name match"; match=$((match + 1)) ;;
        1) echo "$name DIFFERS $(grep 'differs' "$out/$name.txt" | awk '{print $1}' | tr '\n' ' ')"; differ=$((differ + 1)) ;;
        *) echo "$name no-answer $(grep -m1 -E 'did not answer|panicked' "$out/$name.txt")"; none=$((none + 1)) ;;
    esac
done
echo "match $match, differ $differ, no answer $none"

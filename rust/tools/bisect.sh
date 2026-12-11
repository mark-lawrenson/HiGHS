#!/usr/bin/env bash
# bisect.sh <model> <max-iterations> [option=value ...]
# The smallest simplex_iteration_limit at which the C++ and the Rust differ in model status,
# objective bits or iteration count, with both answers there and one iteration before: the
# iteration where the two paths part. Use after diff.sh shows an LP that differs.
set -uo pipefail
model=$1; hi=$2; shift 2
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
"$here/tools/diff.sh" "$model" "$@" >/dev/null 2>&1  # builds both probes
o=${HIGHS_ORACLE:-$HOME/oracle/$(tr -d "[:space:]" <"$here/PORT_BASE")}
cpp=$o/highs-probe
rs=$here/target/release/highs-rs-probe
key() { local bin=$1; shift; "$bin" "$model" "$@" 2>/dev/null | awk '/^model_status=|^simplex_iterations=/ { printf "%s ", $0 } /^objective=/ { printf "objective=%s ", $NF }'; }
same() { local a b; a=$(key "$cpp" simplex_iteration_limit=$1 "${opts[@]}"); b=$(key "$rs" simplex_iteration_limit=$1 "${opts[@]}"); [ "$a" = "$b" ]; }
opts=("$@")
lo=0
same 0 || { echo "differs already at limit 0"; hi=0; }
while [ $((hi - lo)) -gt 1 ]; do
    mid=$(((lo + hi) / 2))
    if same $mid; then lo=$mid; else hi=$mid; fi
done
echo "first differing limit: $hi"
echo "C++:  $(key "$cpp" simplex_iteration_limit=$hi "${opts[@]}")"
echo "Rust: $(key "$rs" simplex_iteration_limit=$hi "${opts[@]}")"
echo "at $lo both: $(key "$cpp" simplex_iteration_limit=$lo "${opts[@]}")"

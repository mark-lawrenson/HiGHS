#!/usr/bin/env bash
# ekk-compare.sh [solve|ranging|run] instance.mps...: runs the Rust HEkk (example
# ekk_compare_<mode>) and the C++ Highs::run on each instance, presolve and
# scaling off, less_infeasible_DSE_check off, and prints SAME or DIFF with both
# lines. Solve compares status, iterations, objective bits and hashes of the
# primal values and row duals; ranging compares a hash of each ranging record;
# run is solve through Highs::run with default scaling (solveLpSimplex).
# The C++ side links the shared library of a C++ build of this tree:
# HIGHS_CPP_BUILD (default ~/workspace/build-cpp, configured with
# -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release).
set -euo pipefail
mode=$1; shift
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); root=$(cd "$here/../../.." && pwd)
B=${HIGHS_CPP_BUILD:-$HOME/workspace/build-cpp}
oracle=/tmp/ekk_oracle_$mode
g++ -O2 -std=c++17 "$here/oracle_$mode.cpp" -I"$root/highs" -I"$B" -I"$root/extern" \
    -o "$oracle" -L"$B/lib" -lhighs -Wl,-rpath,"$B/lib"
(cd "$root/rust" && cargo build -q --release --example "ekk_compare_$mode" 2>/dev/null)
for p in "$@"; do
  r=$(timeout 300 "$root/rust/target/release/examples/ekk_compare_$mode" "$p" 2>&1 | tail -1)
  c=$(timeout 300 "$oracle" "$p" | tail -1)
  if [ "$mode" = solve ]; then
    # Rust: "col C dual D lpobj O status S model M iters I obj E"; C++: "col C dual D Status iters I obj O"
    r=$(echo "$r" | sed -E 's/^col ([0-9a-f]+) dual ([0-9a-f]+) lpobj ([0-9a-f]+) status [A-Za-z]+ model k([A-Za-z]+) iters ([0-9]+).*/col \1 dual \2 \4 iters \5 obj \3/')
    c=$(echo "$c" | sed -E 's/ (Primal|Dual) / /; s/Unbounded or infeasible/UnboundedOrInfeasible/')
  fi
  [ "$r" = "$c" ] && echo "$(basename "$p" .mps) SAME $c" || printf '%s DIFF\n  R: %s\n  C: %s\n' "$(basename "$p" .mps)" "$r" "$c"
done

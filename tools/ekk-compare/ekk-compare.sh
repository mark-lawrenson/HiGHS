#!/usr/bin/env bash
# ekk-compare.sh [solve|ranging|run] instance.mps...: runs the Rust HEkk (example
# ekk_compare_<mode>) and the C++ Highs::run on each instance, presolve and
# scaling off, less_infeasible_DSE_check off, and prints SAME or DIFF with both
# lines. Solve compares status, iterations, objective bits and hashes of the
# primal values and row duals; ranging compares a hash of each ranging record;
# run is solve through Highs::run with default scaling (solveLpSimplex).
# The C++ side requires a separate HIGHS_CPP_SRC and its shared-library build
# HIGHS_CPP_BUILD (configured with -DBUILD_SHARED_LIBS=ON).
set -euo pipefail
mode=$1; shift
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); root=$(cd "$here/../.." && pwd)
S=${HIGHS_CPP_SRC:?Set HIGHS_CPP_SRC to the separate C++ reference checkout}
B=${HIGHS_CPP_BUILD:?Set HIGHS_CPP_BUILD to its shared-library build}
mkdir -p "$root/target"
oracle=$root/target/ekk_oracle_$mode
g++ -O2 -std=c++17 "$here/oracle_$mode.cpp" -I"$S/highs" -I"$B" -I"$S/extern" \
    -o "$oracle" -L"$B/lib" -lhighs -Wl,-rpath,"$B/lib"
cargo build --manifest-path "$root/Cargo.toml" --target-dir "$root/target" --locked -q --release --example "ekk_compare_$mode"
for p in "$@"; do
  r=$(timeout 300 "$root/target/release/examples/ekk_compare_$mode" "$p" 2>&1 | tail -1)
  c=$(timeout 300 "$oracle" "$p" | tail -1)
  if [ "$mode" = solve ]; then
    # Rust: "col C dual D lpobj O status S model M iters I obj E"; C++: "col C dual D Status iters I obj O"
    r=$(echo "$r" | sed -E 's/^col ([0-9a-f]+) dual ([0-9a-f]+) lpobj ([0-9a-f]+) status [A-Za-z]+ model k([A-Za-z]+) iters ([0-9]+).*/col \1 dual \2 \4 iters \5 obj \3/')
    c=$(echo "$c" | sed -E 's/ (Primal|Dual) / /; s/Unbounded or infeasible/UnboundedOrInfeasible/')
  fi
  [ "$r" = "$c" ] && echo "$(basename "$p" .mps) SAME $c" || printf '%s DIFF\n  R: %s\n  C: %s\n' "$(basename "$p" .mps)" "$r" "$c"
done

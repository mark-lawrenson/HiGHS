#!/usr/bin/env bash
# diff.sh <model> [option=value ...]
#
# Solves <model> with the C++ oracle (HiGHS at rust/PORT_BASE) and with the Rust port,
# both with threads=1 and the given HiGHS options, and compares the model status, the
# objective and MIP dual bound to the bit, the simplex (for a MIP: its total LP)
# iterations, the IPM, crossover, PDLP and QP iterations and the MIP nodes.
# Exit 0 if all agree, 1 if anything differs, 2 if either side could not run.
#
# The oracle is built by `oracle.sh` into $HIGHS_ORACLE (default ~/oracle/<PORT_BASE>);
# this script builds its probe (tools/probe.cpp) and the Rust probe as needed.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ $# -ge 1 ] || { echo "usage: $0 <model> [option=value ...]" >&2; exit 2; }
model=$1; shift

base=$(tr -d '[:space:]' <"$here/PORT_BASE")
oracle=${HIGHS_ORACLE:-$HOME/oracle/$base}
[ -e "$oracle/.built" ] || "$here/tools/oracle.sh" >&2
cpp=$oracle/highs-probe
if [ ! "$cpp" -nt "$here/tools/probe.cpp" ]; then
    g++ -O2 -std=c++17 "$here/tools/probe.cpp" -I"$oracle/src/highs" -I"$oracle/build" \
        -L"$oracle/build/lib" -lhighs -lpthread -lz -o "$cpp"
fi
cargo build --quiet --release --manifest-path "$here/Cargo.toml" -p highs-rs --bin highs-rs-probe >&2
rs=$here/target/release/highs-rs-probe

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
timeout "${DIFF_TIMEOUT:-600}" "$cpp" "$model" "$@" >"$out/cpp" 2>"$out/cpp.err" || true
timeout "${DIFF_TIMEOUT:-600}" "$rs" "$model" "$@" >"$out/rs" 2>"$out/rs.err" || echo "rust_exit=$?" >>"$out/rs"
grep -q '^model_status=' "$out/cpp" || { echo "the C++ did not answer:"; cat "$out/cpp" "$out/cpp.err"; exit 2; }

# The value compared: the bits for a real, the whole value otherwise.
key() { awk '{ split($1, kv, "="); print kv[1] "\t" ($2 != "" ? $2 : kv[2]) }' "$1"; }
status=0
printf '%-24s %-28s %-28s\n' "" "C++" "Rust"
while IFS=$'\t' read -r name want; do
    line_c=$(grep "^$name=" "$out/cpp" | cut -d= -f2-)
    line_r=$(grep "^$name=" "$out/rs" | cut -d= -f2- || true)
    got=$(key "$out/rs" | awk -F'\t' -v k="$name" '$1 == k { print $2 }')
    mark=""
    [ "$want" = "$got" ] || { mark="  <-- differs"; status=1; }
    printf '%-24s %-28s %-28s%s\n' "$name" "$line_c" "${line_r:-(none)}" "$mark"
done < <(key "$out/cpp")
if ! grep -q '^model_status=' "$out/rs"; then
    echo "the Rust did not answer:"; cat "$out/rs"; tail -20 "$out/rs.err"; exit 2
fi
exit $status

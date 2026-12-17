#!/usr/bin/env bash
# Run the original CLI test registrations against highs-rs. Pass CTest filters as
# arguments, e.g. tools/cli.sh -R '^afiro' --output-on-failure. HIGHS_CLI=<path> runs
# them against another executable instead, such as an installed `highs`.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
target=${CARGO_TARGET_DIR:-$here/target}
case "$target" in /*) ;; *) target=$PWD/$target ;; esac
build=$target/cli-ctest

if [ -n "${HIGHS_CLI:-}" ]; then
    cli=$(command -v "$HIGHS_CLI")
    build=$build-$(printf '%s' "$cli" | cksum | cut -d' ' -f1)
else
    cargo build --release --locked --manifest-path "$here/Cargo.toml" --bin highs-rs --target-dir "$target"
    cli=$target/release/highs-rs
fi
cmake -S "$here" -B "$build" -DCMAKE_BUILD_TYPE=Release -DHIGHS_RUST_CLI="$cli"
exec ctest --test-dir "$build" --no-tests=error --timeout 300 "$@"

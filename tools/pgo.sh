#!/usr/bin/env bash
# Build highs-rs and highs-rs-worker with profile-guided optimisation.
#
#   tools/pgo.sh TRAINING_DIR [--int64] [--time-limit SECONDS] [--jobs N]
#
# Builds an instrumented highs-rs, solves every .mps or .mps.gz file of TRAINING_DIR with
# one thread, and builds both binaries again with the merged profile, into
# target/pgo-32/release or target/pgo-64/release. Train on models other than the ones
# you time: the mip-torture short corpus (`toolchain/build.sh corpus`) for the long
# benchmark, never the holdout or Mittelmann files.
#
# PGO changes only code layout, inlining and branch order. The arithmetic, and so the
# search path, is the same as the plain release build: check nodes and LP iterations.
# Needs `rustup component add llvm-tools`.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
train=${1:?usage: tools/pgo.sh TRAINING_DIR [--int64] [--time-limit SECONDS] [--jobs N]}
shift
limit=30 jobs=$(( $(nproc) / 2 )) features=() suffix=32
while [ $# -gt 0 ]; do
    case $1 in
        --int64) features=(--features highs/highsint64) suffix=64 ;;
        --time-limit) limit=$2; shift ;;
        --jobs) jobs=$2; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
[ "$jobs" -ge 1 ] || jobs=1
profdata=$(ls "$(rustc --print sysroot)"/lib/rustlib/*/bin/llvm-profdata 2>/dev/null | head -1)
[ -x "$profdata" ] || { echo "llvm-profdata not found: rustup component add llvm-tools" >&2; exit 2; }
models=$(find "$train" -maxdepth 1 -name '*.mps' -o -maxdepth 1 -name '*.mps.gz' | sort)
[ -n "$models" ] || { echo "no .mps files in $train" >&2; exit 2; }

target=$root/target/pgo-$suffix
raw=$target/profraw
rm -rf "$raw"
mkdir -p "$raw"
RUSTFLAGS="${RUSTFLAGS:-} -Cprofile-generate=$raw" cargo build --release --locked \
    --manifest-path "$root/Cargo.toml" --bin highs-rs "${features[@]}" --target-dir "$target/gen"

opts=$(mktemp)
trap 'rm -f "$opts"' EXIT
printf 'threads = 1\ntime_limit = %s\nmip_rel_gap = 0\nmip_abs_gap = 0\n' "$limit" > "$opts"
echo "training on $(echo "$models" | wc -l) models, $jobs at a time" >&2
echo "$models" | xargs -P "$jobs" -I{} sh -c '"$1" --options_file "$2" "$3" > /dev/null 2>&1 || true' \
    sh "$target/gen/release/highs-rs" "$opts" {}

"$profdata" merge -o "$target/merged.profdata" "$raw"
RUSTFLAGS="${RUSTFLAGS:-} -Cprofile-use=$target/merged.profdata" cargo build --release --locked \
    --manifest-path "$root/Cargo.toml" --bin highs-rs --bin highs-rs-worker "${features[@]}" --target-dir "$target"
echo "$target/release/highs-rs" "$target/release/highs-rs-worker"

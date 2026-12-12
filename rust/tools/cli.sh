#!/usr/bin/env bash
# Run check/CMakeLists.txt's CLI tests against highs-rs. Pass CTest filters as
# arguments, e.g. tools/cli.sh -R '^afiro' --output-on-failure.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
build=$here/target/cli-ctest

cargo build --release --manifest-path "$here/Cargo.toml" --bin highs-rs
# Only configure CMake. Its generated commands, options files and pass/fail
# regexes stay unchanged; put the Rust executable where CTest expects highs.
cmake -S "$here/.." -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DFAST_BUILD=ON -DBUILD_TESTING=ON -DALL_TESTS=ON -DHIGHS_TEST_EXACT_ITERATIONS=ON
install -m 755 "$here/target/release/highs-rs" "$build/bin/highs"
exec ctest --test-dir "$build/check" --no-tests=error --timeout 300 \
    -E '^(capi_unit_tests|unit-test-build|unit_tests_all)$' "$@"

# HiGHS in Rust

This branch builds the HiGHS solver from a Cargo workspace at the repository root.
The `highs` crate contains the solver, `highs-rs` is the command-line client, and
`highs-rs-worker` runs the mip-torture worker protocol. The C++ solver is kept in
its separate reference checkout at `PORT_BASE`.

```sh
cargo build --workspace --release --locked
cargo test --workspace --release --locked -- --test-threads=1
target/release/highs-rs check/instances/afiro.mps
tools/cli.sh --output-on-failure
```

The solver crate is `#![forbid(unsafe_code)]` on every target. Its only foreign
call, the Mach memory statistics that HiGHS reads on Apple systems, is in
`mach/` behind a safe function, as rustix and winsafe do for Linux and Windows.
It type-checks for macOS and iOS; it has not been run on Apple hardware here.

`--features highs/highsint64` makes `HighsInt` 64-bit, as the C++ `HIGHSINT64`
build option does.

For mip-torture, stage only `target/release/highs-rs-worker` in its own directory
and set `MT_CANDIDATE` to that absolute path. The harness's default worker and
native `toolchain/build.sh candidate` are not the direct Rust worker path.

The [optional C compatibility adapter](compat/README.md) has a separate build
and links only the Rust solver. See [test coverage](TESTS.md) and the
[porting guide](PORTING.md) for comparison with the C++ reference.

# C compatibility subset

On Linux, build the optional `libhighs.so` and test it with a C client and the
unmodified mip-torture C++ shim:

```sh
bash compat/test.sh /path/to/mip-torture/workers/highs-shim/shim.cpp
```

The adapter lives outside the root Cargo workspace because exchanging C pointers
requires a small, explicitly unsafe boundary. The solver receives Rust values
and references and builds independently, with its existing unsafe-code policy.
The adapter uses 32-bit `HighsInt` and requires UTF-8 strings and paths. Callers
must serialize calls on each handle, including reads and destruction.

The `highsint64` feature builds the library with 64-bit `HighsInt`, as C++ HiGHS
built with `HIGHSINT64`. Its consumers need an `HConfig.h` that defines
`HIGHSINT64`, ahead of `include/` on the include path; `include/HConfig.h` is
for the 32-bit library and refuses `HIGHSINT64`. `HIGHSINT64=1 bash compat/test.sh`
builds it into `target/highsint64`, generates that header and runs the C tests
and examples. It skips the mip-torture shim, which mip-torture runs on the
32-bit build, and the Fortran and C# bindings, which declare `HighsInt` as a C
`int`.
`Highs_getSizeofHighsInt` tells a caller which library it loaded.

The adapter exports every function declared in the preserved header (183
symbols), ported from `reference/highs_c_api.cpp` onto the Rust `Highs` API,
including callbacks, the Hessian oracle and the deprecated wrappers. There is no
C++ solver fallback. The legacy C test `reference/TestCAPI.c` and both C examples,
`reference/call_highs_from_c.c` and `call_highs_from_c_minimal.c`, pass against it
as they do against C++ HiGHS 1.16.1. Where the C++ would dereference a null pointer
or overrun a 512-byte name buffer, the adapter returns an error or truncates.

`reference/` keeps the original C dispatcher, C++ class declaration, examples and
legacy C test as contracts. The C++ `Highs` class is not a linkable SDK here.
`test.sh` also runs the Fortran binding and its test (`bindings/`, with gfortran)
and the C# binding and its cancellation test (with dotnet 8) when those compilers
are installed. The external `highs-sys` crate's tests pass against this library
through its `discover` feature with a `highs.pc` that points here.

Not yet validated: highspy, Pyomo and PuLP, which need the C++ class through
highspy, and native package installers.

# Tests that are not ported, or are ignored

Each line: the C++ test, and why it is not a Rust test that runs.

| Test | Why |
| --- | --- |
| `check/TestCAPI.c` | The C API. A Rust port of `highs_c_api` would be tested here once it exists. |
| `check/TestFortranAPI.f90` | The Fortran API. |
| `check/TestCSharpCancellation.cs` | The C# API. |
| `check/pythontest.py`, `check/test_highspy_hipo.py`, `check/interfaces/*` | Python and other bindings. |
| `check/cublas_example.cpp`, `check/cublas_gpu_start.cpp` | CUDA. |
| `TestThrow.cpp` `ThrowCatch` | It only checks that C++ catches `std::invalid_argument`, `std::logic_error` and `std::bad_alloc` by type and as `std::exception`. It calls no HiGHS code. |
| `TestPdlp.cpp` `pdlp-distillation-lp`, `CUPDLP_GPU` variant | CUDA; the `CUPDLP_CPU` variant is ported. |
| `TestQpSolver.cpp`, `TestQpOracle.cpp`: the `kHipoString` solver | HiPO is not in the default build; behind the `hipo` feature, as in the C++ `#ifdef HIPO`. |
| `TestBasisSolves.cpp`: 9 `REQUIRE`s that pass null pointers | The Rust methods take slices, which cannot be null; a comment in `test_basis_solves.rs` marks the place. |
| `TestHighsExternalDeps.cpp` `HighsExternalDeps-reload` | It `dlopen`s a shared extras library; the Rust build has the extras built in. |
| `TestHipo.cpp` `test-hipo-serial-blas` | Ported, but returns early, as the C++ does in a build without OpenBLAS. |
| `TestLpSolvers.cpp` `highs-debug-level` | Commented out in the C++. |
| `TestPresolveRules.cpp` `test-weakly-dominated-col-upper` | Commented out in the C++. |
| `TestPresolve.cpp` `hipo-ipx-pdlp-no-crossover` | HiPO is not in the default build; behind the `hipo` feature, as in the C++ `#ifdef HIPO`. |
| `TestMipSolver.cpp` `MIP-rowless`, `MIP-2084`, `mip-sub-solver-time`, `unresolved-infeasible-or-unbounded`, `large-int-bounds` | Commented out in the C++. |

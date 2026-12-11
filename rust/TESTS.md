# Tests that are not ported, or are ignored

Each line: the C++ test, and why it is not a Rust test that runs.

| Test | Why |
| --- | --- |
| `check/TestCAPI.c` | The C API. A Rust port of `highs_c_api` would be tested here once it exists. |
| `check/TestFortranAPI.f90` | The Fortran API. |
| `check/TestCSharpCancellation.cs` | The C# API. |
| `check/pythontest.py`, `check/test_highspy_hipo.py`, `check/interfaces/*` | Python and other bindings. |
| `check/cublas_example.cpp`, `check/cublas_gpu_start.cpp` | CUDA. |
| `TestPdlp.cpp` `pdlp-distillation-lp`, `CUPDLP_GPU` variant | CUDA; the `CUPDLP_CPU` variant is ported. |
| `TestQpSolver.cpp`, `TestQpOracle.cpp`: the `kHipoString` solver | HiPO is not in the default build; behind the `hipo` feature, as in the C++ `#ifdef HIPO`. |

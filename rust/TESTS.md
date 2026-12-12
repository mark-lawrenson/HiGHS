# Coverage of the fork's `check/` suite

At Rust `a9f0d7be5`, the two Linux `check` configurations together register
**526 distinct Rust tests covering 525 of 556 Catch2 cases** at `PORT_BASE`
`d8141faf0`. Both include one Rust-only scheduler check,
`test_highs_parallel::one_thread_runs_tasks_serially_newest_first`. No test is
`#[ignore]`d. A failing test still counts as present.

| Rust run | Registered | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: |
| Default | 525 | 470 | 55 | 0 |
| `--features hipo` | 526 | 471 | 55 | 0 |

The same 55 tests failed in both runs. The only additional registration,
`test_presolve::hipo_ipx_pdlp_no_crossover`, passed. A different solver branch
within a shared test does not add a case. The 11 dedicated HiPO tests and the LP
and MIP solver option checks use built-in HiPO in both configurations.

| C++ configuration | Cases | In Rust `check` | Absent |
| --- | ---: | ---: | ---: |
| Linux, CPU PDLP, no HiPO or shared extras | 543 | 513 | 30 |
| Additional `TestHipo.cpp` cases | 11 | 11 | 0 |
| Additional HiPO presolve case | 1 | 1 | 0 |
| Additional shared extras case | 1 | 0 | 1 |
| All configurations, counting each case once | 556 | 525 | 31 |

To recount, run `cargo nextest list --release --test check --run-ignored all
--message-format oneline` with and without `--features hipo`. Compare the union
of the names with `TEST_CASE` names in `check/Test*.cpp` at the pin.
Match within each file, ignoring punctuation and case. `2913` and `3015` become
`test_2913` and `t_3015`. The 571 source occurrences include 11 commented cases,
two under `#if 0` and two pairs of alternative definitions. Preprocess before
counting. This is a case inventory, not proof that every assertion is equivalent.

## 29 cases are missing from the port

| Source | Missing | What is absent |
| --- | ---: | --- |
| `TestLpFileFormat.cpp` | 17 of 17 | `test_lp_file_format.rs` contains only the module comment. All `lp-file-format-*` cases are missing, including parser errors and warnings, model semantics, large inputs, UTF-8 and corrupt gzip. |
| `TestFilereader.cpp` | 4 of 31 | No tests for `read-highs-lp-file0`, `read-highs-lp-file1`, `lp-duplicate-variable` or `lp-file-format-corrupt-files`. These are separate from the 17 above. |
| `TestMipSolver.cpp` | 8 of 78 | The Rust file has comments reserving hand ports, but no test bodies for the eight cases below. |

The eight MIP cases are `MIP-equality-clique-fixing`, `MIP-equality-clique-fixing-to-zero`,
`MIP-clique-table-duplicate-size-two-cliques`, `redcost-fixing-large-bounds`,
`dual-fix-probing-nonzero-cost`, `dual-fix-probing-tentative-global-fix`,
`dual-fix-probing-tentative-clique-complement` and `dual-fix-probing-tentative-clique-equivalence`.

## Two more cases do not run in Rust

| Case | Reason |
| --- | --- |
| `TestHighsExternalDeps.cpp` `HighsExternalDeps-reload` | It loads a shared extras library with `dlopen`. Rust builds the extras in. |
| `TestThrow.cpp` `ThrowCatch` | It only catches `std::invalid_argument`, `std::logic_error` and `std::bad_alloc` by type and as `std::exception`. It calls no HiGHS code. |

## Registered cases can cover only part of the C++ test

These are included in the 525 matched cases. Do not subtract them again.

| Cases | Difference or condition |
| --- | --- |
| `TestBasisSolves.cpp` `basis-solves` | Nine null-pointer `REQUIRE`s have no equivalent with non-null Rust slices. |
| `TestRunData.cpp` `highs-timer-monotonic` | Rust uses `Instant` in place of the C++ `wall_clock::is_steady` assertion. The clock-index and solve checks remain. |
| `TestPresolve.cpp`, `TestQpSolver.cpp`, `TestQpOracle.cpp` | `--features hipo` adds HiPO to solver lists used by 11 presolve tests, 14 QP solver tests and `hessian-oracle-primal1`. It also compiles the HiPO block in `test-qp-terminations`, but the test fails in the LP reader before reaching it at this revision. |
| `TestCrossover.cpp` `issue-3459`, `TestSpecialLps.cpp` `LP-425` | `--features hipo` selects the C++ HiPO branches. The default run selects the alternatives. |
| `TestHighsParallel.cpp` `AffinityReducedCoreCount` | Linux only, returns early without `taskset`. The Windows implementation is the other definition of this case. |
| `TestPdlp.cpp` `pdlp-distillation-lp` | Rust covers the CPU definition. The alternative needs CUDA. |
| `TestHighsVersion.cpp` `sizeof-highs-int`, `TestMipSolver.cpp` `MIP-integrality` | Rust uses 32-bit `HighsInt`, so the `HIGHSINT64` branches do not run. |
| `TestHipo.cpp` `test-hipo-serial-blas`, `test-hipo-ordering-stop`, `test-hipo-linear-solver` | These return early without OpenBLAS, without both METIS and AMD, or on factor initialization failure, respectively. `HighsExternalDeps-openblasThreads` also returns early without BLAS. These runtime guards do not count as nextest skips. |
| `TestMipSolver.cpp` `get-integrality` | The body is empty in both languages. It adds one test to both counts but checks nothing. |

## 13 inactive source cases are outside the 556

`TestHighsParallel.cpp` disables `MatrixMultOmp` and `FibonacciTasksOmp` with
`#if 0`. The remaining 11 are commented out:

| Source | Inactive cases |
| --- | --- |
| `TestFilereader.cpp` | `filereader-comment` |
| `TestLpModification.cpp` | `issue-3476` |
| `TestLpSolvers.cpp` | `highs-debug-level` |
| `TestMipSolver.cpp` | `MIP-rowless`, `MIP-2084`, `mip-sub-solver-time`, `unresolved-infeasible-or-unbounded`, `large-int-bounds` |
| `TestPresolve.cpp` | `test-fuzzing` |
| `TestPresolveRules.cpp` | `test-weakly-dominated-col-upper` |
| `TestQpSolver.cpp` | `issue-2894` |

## Other `check/` programs are separate from Catch2

`check/CMakeLists.txt` also drives the C++ CLI. On Linux x86-64 with `FAST_BUILD`,
all tests and exact iterations enabled, it defines 193 instance runs: 20 LPs and
10 MIPs at five settings each, 10 MIPs at three solver-selection strategies and
13 PDLP runs without presolve. They are not Rust `check` registrations.

The other entry points test bindings or CUDA, outside the native Rust API:

- `TestCAPI.c` (26 calls from `main`), `TestFortranAPI.f90` and `TestCSharpCancellation.cs`.
- `pythontest.py`, `test_highspy_hipo.py`, `interfaces/pulp_smoke.py` and `interfaces/pyomo_smoke.py`.
- `interfaces/rust` uses the external `highs` and `highs-sys` crates to test the installed C++ library.
- `cublas_example.cpp` and `cublas_gpu_start.cpp` require CUDA.

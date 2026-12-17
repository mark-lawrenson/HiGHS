# Coverage of the fork's `check/` suite

At Rust `16899a710`, the two Linux release configurations together passed
**564 distinct `check` tests**. They cover **554 of 556 Catch2 cases** at
`PORT_BASE` `d8141faf0`, plus two cases from later `master` and eight Rust-only
checks. The 193 original CLI cases also passed and count separately.

| Rust run | Registered | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: | ---: |
| Default | 563 | 563 | 0 | 0 |
| `--features hipo` | 564 | 564 | 0 | 0 |

The only additional registration with `--features hipo` is the pinned case
`test_presolve::hipo_ipx_pdlp_no_crossover`. A different solver branch
within a shared test does not add a case. The 11 dedicated HiPO tests and the LP
and MIP solver option checks use built-in HiPO in both configurations.

The default workspace run passed 597 tests: 563 in `check` and 34 library
tests, including the MIP pool teardown regression. Neither `check` run ignored
any tests.

| C++ configuration | Cases | In Rust `check` | Absent |
| --- | ---: | ---: | ---: |
| Linux, CPU PDLP, no HiPO or shared extras | 543 | 542 | 1 |
| Additional `TestHipo.cpp` cases | 11 | 11 | 0 |
| Additional HiPO presolve case | 1 | 1 | 0 |
| Additional shared extras case | 1 | 0 | 1 |
| All configurations, counting each case once | 556 | 554 | 2 |

To recount, run `cargo nextest list --release --test check --run-ignored all
--message-format oneline` with and without `--features hipo`. Compare the union
of the names with `TEST_CASE` names in `check/Test*.cpp` at the pin.
Match within each file, ignoring punctuation and case. `2913` and `3015` become
`test_2913` and `t_3015`. The 571 source occurrences include 11 commented cases,
two under `#if 0` and two pairs of alternative definitions. Preprocess before
counting. This is a case inventory, not proof that every assertion is equivalent.

## Ten tests in both runs are beyond the pin

`master` at `0592079e3` adds `TestCheckSolution.cpp` `raw-tiny-primal` (API,
ported in `9f66034f6`) and `TestHighsGFkSolve.cpp` `GFkSolve-solvable` (MIP cuts,
ported in `2aae0a2cb`). Both passed in each Rust run. Neither counts toward
the 556 cases at `d8141faf0`.

The other eight are Rust-only checks:

| Module | Tests |
| --- | --- |
| `test_highs_parallel` | `one_thread_runs_tasks_serially_newest_first` |
| `test_mip_solver` | `integer_knapsack_after_root_cuts`, `expired_cut_has_no_coefficients_until_reused`, `centring_after_basis_switch`, `propagate_both_row_sides_and_cuts_in_batches` |
| `test_presolve` | `dependent_equations_include_the_right_hand_side` |
| `test_presolve_rules` | `restart_returns_cuts_to_pool_with_presolve_off`, `scale_integer_equation_before_root_lp` |

## Only two C++ cases have no Rust test

Both builds register all 78 `TestMipSolver`, 31 `TestFilereader` and 17
`TestLpFileFormat` cases. The two exclusions are specific to the C++ runtime.

| Case | Reason |
| --- | --- |
| `TestHighsExternalDeps.cpp` `HighsExternalDeps-reload` | It loads a shared extras library with `dlopen`. Rust builds the extras in. |
| `TestThrow.cpp` `ThrowCatch` | It only catches `std::invalid_argument`, `std::logic_error` and `std::bad_alloc` by type and as `std::exception`. It calls no HiGHS code. |

## Registered cases can cover only part of the C++ test

These are included in the 554 matched cases. Do not subtract them again.

| Cases | Difference or condition |
| --- | --- |
| `TestBasisSolves.cpp` `basis-solves` | Nine null-pointer `REQUIRE`s have no equivalent with non-null Rust slices. |
| `TestRunData.cpp` `highs-timer-monotonic` | Rust uses `Instant` in place of the C++ `wall_clock::is_steady` assertion. The clock-index and solve checks remain. |
| `TestPresolve.cpp`, `TestQpSolver.cpp`, `TestQpOracle.cpp` | `--features hipo` adds HiPO to solver lists used by 11 presolve tests, 14 QP solver tests and `hessian-oracle-primal1`. It also enables the HiPO block in `test-qp-terminations`. |
| `TestCrossover.cpp` `issue-3459`, `TestSpecialLps.cpp` `LP-425` | `--features hipo` selects the C++ HiPO branches. The default run selects the alternatives. |
| `TestHighsParallel.cpp` `AffinityReducedCoreCount` | Linux only, returns early without `taskset`. The Windows implementation is the other definition of this case. |
| `TestPdlp.cpp` `pdlp-distillation-lp` | Rust covers the CPU definition. The alternative needs CUDA. |
| `TestHighsVersion.cpp` `sizeof-highs-int`, `TestMipSolver.cpp` `MIP-integrality` | Rust uses 32-bit `HighsInt`, so the `HIGHSINT64` branches do not run. |
| `TestHipo.cpp` `test-hipo-serial-blas`, `test-hipo-ordering-stop`, `test-hipo-linear-solver` | These return early without OpenBLAS, without both METIS and AMD, or on factor initialization failure, respectively. `HighsExternalDeps-openblasThreads` also returns early without BLAS. These runtime guards do not count as nextest skips. |
| `TestMipSolver.cpp` `get-integrality` | The C++ body is empty. Rust checks column types after set, mask and range edits and verifies that rejected slices preserve the original and presolved models. |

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

The C++ reference's `check/CMakeLists.txt` also drives its CLI. On Linux x86-64 with `FAST_BUILD`,
all tests and exact iterations enabled, it defines 193 instance runs: 20 LPs and
10 MIPs at five settings each, 10 MIPs at three solver-selection strategies and
13 PDLP runs without presolve. All 193 passed at `16899a710`. These runs are
separate from the Rust `check` registrations.

Run `tools/cli.sh` from the root to exercise the CLI-only registrations in
`check/cli-tests.cmake` against the release `highs-rs`. CMake needs no native
compiler and does not build anything. CTest gets a 300-second timeout per process. `tools/cli.sh -N` lists
the cases and `tools/cli.sh -R '^afiro' --output-on-failure` selects one model.

The other entry points from the C++ reference test bindings or CUDA, outside the native Rust API:

- `TestCAPI.c` (26 calls from `main`), `TestFortranAPI.f90` and `TestCSharpCancellation.cs`.
- `pythontest.py`, `test_highspy_hipo.py`, `interfaces/pulp_smoke.py` and `interfaces/pyomo_smoke.py`.
- `interfaces/rust` uses the external `highs` and `highs-sys` crates to test the installed C++ library.
- `cublas_example.cpp` and `cublas_gpu_start.cpp` require CUDA.

The C ABI subset built here has its own [C and C++ consumer tests](compat/README.md).
The full legacy C test remains a reference and is not a passing compatibility test for the subset.

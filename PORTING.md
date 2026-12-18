# HiGHS in Rust

This branch is a port of HiGHS from C++ to Rust. Done is a
solver with no C++ in it that passes HiGHS's own test suite (`check/`, ported to
`highs/tests/check`) and the gates of [mip-torture](https://github.com/mark-lawrenson/mip-torture),
and then gets faster than upstream C++ HiGHS 1.16.1.

The port follows the fork's `master`, not upstream: `master` has fixes for wrong
answers that upstream still gives. `PORT_BASE` names the commit of `master` the Rust
code matches. Build the C++ oracle separately from that commit; this branch has no C++ solver.

## The port is faithful

Every function is ported line by line, with the same algorithm, the same constants,
the same order of floating-point operations and the same order of iteration. With one
thread the Rust solver must take exactly the path the C++ takes: the same simplex
iterations, the same nodes, the same cuts, the same answer to the last bit. That is
what makes 200k lines checkable: when the Rust and the C++ differ on a model, the
first point where their traces part is the bug. Redesign comes later, while climbing
on speed, one measured change at a time.

What that takes:

- `HighsInt` is `i32` (`util::highs_int::HighsInt`), as in the default C++ build.
  Hashes, random numbers and tie-breaks depend on integer widths. Index with
  `x as usize` at the point of use; keep `-1` sentinels where the C++ has them.
- Integer arithmetic that the C++ lets wrap (hashing, random numbers) uses
  `wrapping_*` explicitly. Tests and `dev` builds run with overflow checks, so an
  accidental overflow is found.
- No reordering of sums, no `mul_add` unless the C++ calls `std::fma`, no
  `-ffast-math` thinking. `HighsCDouble` is ported exactly. `f64::sqrt`, `abs`,
  `floor`, `ceil` match C++; for `exp`, `log`, `pow` call the same libm functions.
- Sorting and heaps: the C++ uses `pdqsort` (port it exactly: `ext::pdqsort`),
  `std::sort`, `std::nth_element`, `std::make_heap`/`push_heap`/`pop_heap`,
  `std::priority_queue` and `std::shuffle`. On ties these give an order that a Rust
  sort does not. `util::std_algo` holds exact ports of libstdc++'s algorithms; use
  them wherever the C++ uses the std one. `std::stable_sort` may be any stable sort.
- `std::move` is not `mem::take`. A moved-from C++ object keeps its scalar members
  (counts, flags, enums); only its vectors and strings are emptied. Where the C++
  reads a moved-from object afterwards, as HApp reads `incumbent_lp` after
  `ekk.lp_ = std::move(incumbent_lp)`, the Rust must leave those scalars in place:
  use the type's `take_moved()` where it has one, and otherwise copy them back after
  the take. `mem::take` resets every field to its default and silently changes the
  path (this left every scaled LP unscaled until it was found).
- `std::map`/`std::set` become `BTreeMap`/`BTreeSet`. Where the C++ iterates a
  `std::unordered_map` and the order reaches the result, say so in a comment and tell
  the coordinator: that order is libstdc++'s and needs emulating.
- HiGHS's own containers (`HighsHashTable`, `HighsHashTree`, `HighsRbTree`,
  `HighsSplay`, `HighsDataStack`, ...) are ported, not replaced by std ones, because
  their iteration order is part of the path.
- The task scheduler (`parallel/`) is ported with its semantics. With one thread it
  must give exactly the serial result; the benchmark times one thread.

- HiPO uses scoped tasks for independent nodes at the same tree depth, blocks of
  the dense update and diagonal solves. Parents combine child contributions in
  the original order, regardless of which task finishes first.

## Scaled MIPs preserve objective proof units

Rust deliberately differs from the pinned C++ solver on user-scaled MIPs. For
requested exponents `o` (objective) and `b` (bounds), it uses
`effective_o = max(o, 0, -b)` during the solve. Continuous costs use
`2**effective_o`; integer costs and the objective offset use `2**(effective_o+b)`.
This stops objective downscaling from making unchanged absolute tolerances more
aggressive than in an unscaled solve. The bound scale itself stays as requested.
When this raises the requested exponent, the log says so in one line. The cost
and bound assessment, with its "excessively small costs" warning and suggested
exponent, is computed on the costs as requested, so it gives the advice C++ gives.
On a model whose requested costs fall below the MIP's absolute tolerances, C++
treats them as zero and can stop at a worse point; Rust solves the original costs.

Set `objective_target` and `mip_abs_gap` in original objective units. The solver
converts them for the search and restores the options on return. The reported
objective and dual bound are in original units. Relative gaps and count limits
are unchanged. Normalization applies to MIP solves only.

Even with the same limits, normalization can change which event stops the
solver. In the 1,440-case diagnostic, unit conversion alone gave 126 solution
limits, 114 objective targets and 1,200 optimal exits. With normalization those
counts were 60, 60 and 1,320, with no invalid bounds in the diagnostic. These
counts describe the diagnostic, not a guarantee about search order.

## Conventions

- Module tree: one Rust file per C++ stem, in the mirrored directory, already
  created: `highs/simplex/HEkkDual.cpp` -> `src/simplex/h_ekk_dual.rs`,
  `extern/metis/libmetis/fm.c` -> `src/ext/metis/libmetis/fm.rs`. A class whose
  methods are spread over several `.cpp` files keeps them spread: an `impl` block may
  live in any module. Do not edit `mod.rs` or `lib.rs` unless you add a file that
  has no C++ counterpart (then add it next to the code that uses it).
- Names: types keep their C++ names (`HighsLp`, `HEkkDual`). Functions, methods,
  fields and locals are snake_case of the C++ name (`passModel` -> `pass_model`,
  `col_cost_` -> `col_cost_`). Constants keep their C++ name (`kHighsInf`), and so do
  enum variants (`HighsModelStatus::kOptimal`). Free functions stay free functions
  in the module of the file that defines them.
- Overloads: when C++ overloads differ only in the type of a value
  (`setOptionValue(name, bool|int|double|string)`), one generic method takes a trait
  (`set_option_value(name, value: impl Into<OptionValue>)`). Other overloads take
  the C API's name for them (`Highs_changeColsBoundsByRange` ->
  `change_cols_bounds_by_range`). Default arguments become explicit arguments.
- A C++ `enum class` is a Rust enum (`HighsModelStatus::kOptimal`); an unscoped C++
  enum is a set of `HighsInt` consts (`kSolutionStatusFeasible`).
- `HighsLogOptions` holds the values of `output_flag`, `log_to_console` and
  `log_dev_level`, where the C++ holds pointers to them. Every option setter refreshes
  them; code that writes one of those fields of `HighsOptions` directly calls
  `options.set_log_options()` afterwards.
- Fields are `pub`. Structs that C++ value-initialises implement `Default` with the
  C++ initial values.
- Back-pointers and shared mutable state (`HighsMipSolver` <-> `mipdata_` <->
  `HighsDomain`, `HEkk` <-> `HighsSimplexAnalysis`, ...): pass the context as an
  argument where that is natural; where the C++ object graph is cyclic and a faithful
  port would fight the borrow checker, a raw pointer is allowed, with one line of
  `// SAFETY:` saying who owns the target and why it outlives the user. Correct
  first; it is cleaned up later, measured.
- Logging, timers and debug checks are ported, but only as far as something reads
  them: `HighsTimer` drives time limits and must work; analysis/report code that only
  prints may be a no-op until a test needs it.
- No dependencies beyond std, except where the C++ uses an external library:
  `flate2` may stand in for zlib (`zstr`). Ask the coordinator before adding any.
- No C++ is linked into the Rust crate, ever. The C++ is a separate oracle binary.

## Tests first

`highs/tests/check/` is HiGHS's own suite, one module per C++ file (`check/TestFactor.cpp`
-> `tests/check/test_factor.rs`), one `#[test]` per Catch2 `TEST_CASE`, named as the
snake_case of the case's name. A `SECTION` becomes either its own test or a block,
as the C++ structure allows. Port the test exactly: the same models, the same options,
the same `REQUIRE`s, including exact iteration counts and exact floating-point
comparisons. A faithful port makes them hold.

- Port the tests of an area before its code. A test may call an API that does not
  exist yet: add the signature where it belongs, with a body of `todo!()`. A test
  then fails with a panic until the code exists. The test target must always
  compile.
- Instances: `crate::instance("afiro.mps")` is `check/instances/afiro.mps`.
- What cannot be ported (the C, Fortran, C#, Python and CUDA tests, a test of a
  build option we do not have) is listed in `TESTS.md` with the reason, and so is
  each `#[ignore]`d test.
- Progress is the count of tests that pass:
  `cargo nextest run --release --test check` (install with
  `cargo install cargo-nextest --locked`). The config in `.config/nextest.toml`
  kills a test that hangs.

## Workflow

- Everyone works on the branch `rust` of https://github.com/mark-lawrenson/HiGHS.
  Never push to `master`, never force-push, never rewrite pushed history. Commit
  small and often; `git pull --rebase` and push at least every hour, so that other
  threads see your types early. Push types and signatures before their bodies.
- Before every push: `cargo build --release --all-targets` passes on the rebased
  tree (judge it by the exit code, never by the last line of output), and `cargo nextest run --release --test check` passes no fewer tests than
  before (except a test that was passing by accident, said in the commit).
- Each thread owns the files listed for it below. Do not edit another thread's
  files beyond adding a missing signature with a `todo!()` body (say so in the
  commit) or fixing a compile break your rebase exposed. To get something else
  changed, message the owner with `send_thread_message`.
- Commit messages say what the commit makes work, in a sentence ("Port HFactor::build
  and its kernel; TestFactor passes 3 of 5").
- `PORT_BASE` moves only with a merge of `origin/master` into `rust` (never the
  other way), done by the integration thread, which ports the C++ diff or hands
  each part to its owner.

## Working within the usage limit

All threads share one account-wide usage limit, a five-hour window. Together they use
it up in about 25 minutes of work, and then every thread stops until the window
ends. When the limit ends a turn, the orb is suspended within minutes, and that
kills a build, a test run or a gate, even one running as an `amp orb service`.

- Spend turns on porting. Never poll a build, a test run or a harness run in a loop
  of short waits: each check costs the same limit as writing code.
- For anything longer than a few minutes, start it as an `amp orb service`, keep
  the orb awake with `tools/keepawake.sh` (its header says how), set a
  schedule for when it should be done, and end the turn.
- Never trust a timing that was suspended part way: the wall clock and
  `/proc/uptime` must have advanced by the same amount over the run
  (`keepawake.sh gaps` lists every suspension).
- Commit and push before a long pause, so that nothing is lost if an orb goes.

## The oracle

The integration thread builds the C++ of `PORT_BASE` (`cmake -DCMAKE_BUILD_TYPE=Release`)
and keeps `tools/` with:

- `highs-rs` (workspace member `cli`), a command line like the C++ `highs`
  (`--model_file`, `--options_file`, `--solution_file`);
- `diff.sh <model> [options]`: runs both with one thread and compares the model
  status, the objective to the bit, and the simplex iterations, the MIP nodes and
  the MIP LP iterations. Equal counts are the strongest evidence a port has;
- `progress.sh`: the test count, per area.

## The harness

The Rust worker (`worker`, binary `highs-rs-worker`) speaks the protocol of
mip-torture's `crates/mip-torture/src/protocol.rs`, as `workers/highs-shim/shim.cpp`
does for C++: the same options, statuses and fields. `MT_CANDIDATE` is its path.
Gate in this order, as soon as a worker answers: `run light`, `run wide`, then
`run gate`, `run corpus`. Never change the harness to get something through; report
what looks wrong in it to the coordinator.

Speed comes after `gate` and `corpus` pass. Until the Rust is as fast as upstream,
track the ratio from `bench` and compare each change with the previous build on the
same `--seed`. A speed claim counts only when it is measured twice: on the orb that
found it, and again on a fresh orb with another explicit `--seed`. Nothing else may
run on an orb while it times.

## Who owns what

The active areas are API, LP files, factor, presolve, MIP core, MIP tests,
MIP cuts and integration. Other rows identify archived work; send follow-ups
for those areas to the coordinator:
https://ampcode.com/threads/T-01a261bb-fbf7-71f2-b763-e10664ff191f.

| Area | Thread | C++ it ports | Tests it ports first |
| --- | --- | --- | --- |
| util | T-01a268a6-6551-72aa-aa6b-548fbbc54914 | `highs/util` except HFactor*, HVector*, HighsSolverSelect*; `highs/parallel`; `extern/pdqsort`; `util::std_algo` | HighsCDouble, HighsHash, HighsRbTree, Sort, HSet, HighsSparseMatrix, SparseGraphUtils, HighsIntegers, HighsParallel |
| api | T-01a268a6-12dc-72d1-add0-9ae94fd5c6bb | `highs/Highs.h`, `lp_data/` Highs, HighsLp, HighsOptions, HighsInfo, HighsStatus, HConst, HStruct, HighsSolve, HighsInterface, HighsModelUtils, HighsSolution, HighsDebug, HighsDeprecated, HighsAnalysis; `highs/model`; other `highs/io` | Filereader except LP cases, Options, Info, IO, HighsModel, HighsHessian, HighsVersion, Logging, Setup, Throw, Names, ModelProperties, LpOrientation |
| LP files | T-01a26c3e-974c-7102-92a4-1ae78587dfff | LP reader, writer and gzip | LpFileFormat and LP cases in Filereader |
| api-checks | T-01a268a6-5b85-701a-8850-8d2ff7ba4b46 | `lp_data/` HighsLpUtils, HighsIis, HighsCallback*, HighsRunData, HighsSolutionDebug, HighsInfoDebug; `util/HighsSolverSelect*` | LpValidation, CheckSolution, RunData, UserScale, MultiObjective, Callbacks, Iis, SolverSelect |
| factor | T-01a26c3e-ae93-7281-af30-653b1d305540 | `util/HFactor*`, `util/HVector*`, `simplex/HSimplexNla*`, primal and parallel dual simplex | Factor, BasisSolves |
| simplex | T-01a268a6-4ab1-775f-96b6-c85db7d387ee | the rest of `highs/simplex`, `lp_data/HighsRanging` | Ekk, Basis, AlienBasis, Rays, Ranging, SpecialLps, LpSolvers, Dualize |
| presolve | T-01a268a6-013f-749e-b2d6-0ec689bfd924 | `highs/presolve` (with HighsSymmetry and ICrash) | Presolve, PresolveRules, ICrash, Symmetry |
| mip-core | T-01a26c3e-a6ad-73de-b936-591ba06b25fd | `highs/mip`: MipSolverData, root evaluation, runMipPresolve, MipWorker, Search, NodeQueue, Domain, DomainChange, Pseudocost, ConflictPool, CutPool, RedcostFixing, ObjectiveFunction, DebugSol, DynamicRowMatrix, CliqueTable | Numerical regressions, SemiVariables, TspSolver |
| MIP tests | T-01a26c3e-b76b-7435-9fb1-aca188c4b92b | `check/TestMipSolver.cpp` | MipSolver |
| mip-cuts | T-01a268a6-0950-7227-906f-18dd25641a9e | `highs/mip`: MipSolver driver, LpRelaxation, Implications, CutGeneration, Separation, Separator, Modk, Path, Tableau, MachineSched separators, TransformedLp, LpAggregator, GFkSolve, PrimalHeuristics, FeasibilityJump | HighsGFkSolve, LpModification |
| ipx | T-01a268a6-a18a-7137-9b46-4b6aee23fb82 | `ipm/ipx`, `ipm/basiclu`, `ipm/IpxWrapper` | Ipx, Ipm, Crossover |
| hipo | T-01a268a6-b16d-742b-b52e-94187e284ab5 | `ipm/hipo`, `extern/amd`, `extern/metis`, `extern/rcm`, `extern/qdldl`, `extern/blas` | Hipo, HighsExternalDeps |
| pdlp-qp | T-01a268a6-c0e3-72ae-b720-c12e37c8fd6b | `highs/pdlp`, `highs/qpsolver` | Pdlp, HiPdlp, QpSolver, QpOracle |
| integration | T-01a268a6-ca33-743a-bf9a-b46d7a06ccff | `rust/worker`, `rust/cli`, `rust/tools`, `PORT_BASE`, `TESTS.md`; the oracle, the harness runs, tracking `master` | none: it runs everyone's |

//! Port of `check/TestICrash.cpp`.
// Off until the types these tests call are pushed: Highs, HighsLp, HighsOptions
// and the constants of HConst (api), HighsMipSolver, HighsMipSolverData,
// HighsCliqueTable and HighsDomain (mip-core), HighsTimer and HighsTaskExecutor
// (util). Remove this line then, and fix the calls to the real signatures.
#![cfg(any())]
use highs::highs_api::highs::*;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_options::*;
use highs::lp_data::highs_status::*;
use highs::presolve::i_crash::*;
use highs::simplex::simplex_const::*;

const dev_run: bool = false;
const kOptimalQap04: f64 = 32.0;

#[test]
fn icrash_qap04() {
    let filename = crate::instance("qap04.mps");

    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    let highs_status = highs.read_model(&filename);
    assert_eq!(highs_status, HighsStatus::kOk);

    let mut options = HighsOptions::default();

    options.icrash = true;
    options.icrash_starting_weight = 10.0;
    options.icrash_approx_iter = 100;
    options.simplex_strategy = kSimplexStrategyPrimal;
    options.output_flag = dev_run;

    let highs_status = highs.pass_options(&options);
    assert_eq!(highs_status, HighsStatus::kOk);

    let run_status = highs.run();
    assert_eq!(run_status, HighsStatus::kOk);

    let info: ICrashInfo = highs.get_i_crash_info();

    // assert objective is close enough to the optimal one
    // c'x
    assert!((info.final_lp_objective - kOptimalQap04).abs() < 0.18);

    // assert residual is below threshold
    assert!(info.final_residual_norm_2 >= -1e08);
    assert!(info.final_residual_norm_2 < 1e08);

    highs.reset_thread_scheduler(true);
}

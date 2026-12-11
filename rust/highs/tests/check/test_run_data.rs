//! Port of `check/TestRunData.cpp`.

use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::h_const::HighsModelStatus;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;
use highs::lp_data::h_struct::HighsProfiling;
use highs::lp_data::highs_options::*;
use highs::util::highs_timer::HighsTimer;

use crate::instance;

const dev_run: bool = false;

fn solvers() -> Vec<&'static str> {
    vec![
        //    kHighsChooseString
        kSimplexString,
        //  kIpxString,
        kHipoString,
        //    kQpAsmString
        //    kHiPdlpString
    ]
}

#[test]
fn run_data_md() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", dev_run);
    // Use this name so that it can be copied to docs and provides code
    // coverage. The test runs in its own directory-relative file, removed
    // after.
    let run_data_file = "HighsRunData.md";
    assert!(h.write_run_data(run_data_file) == HighsStatus::kOk);
    if !dev_run {
        let _ = std::fs::remove_file(run_data_file);
    }
}

#[test]
fn highs_run_data() {
    // Doesn't work for MIPs yet, but wait until profiling is merged in
    // to avoid conflicts
    let models = ["adlittle", "egout-ac"];
    let run_data_file = "highs-run-data.run_data";

    let mut h = Highs::new();
    h.set_option_value("output_flag", dev_run);
    let irreducible = false;
    for model in models {
        let filename = instance(&format!("{model}.mps"));
        assert!(h.read_model(&filename) == HighsStatus::kOk);
        let return_status = h.read_model(&filename);
        assert!(return_status == HighsStatus::kOk);
        let reduces_to_empty = model == "egout-ac";

        for _solver in solvers() {
            test_run_data(&mut h, irreducible, reduces_to_empty, run_data_file);
        }
    }
    if !dev_run {
        let _ = std::fs::remove_file(run_data_file);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn highs_run_data_presolve() {
    let models = ["adlittle", "flugpl"];
    let run_data_file = "highs-run-data-presolve.run_data";
    let mut h = Highs::new();
    h.set_option_value("output_flag", dev_run);
    for model in models {
        let filename = instance(&format!("{model}.mps"));
        assert!(h.read_model(&filename) == HighsStatus::kOk);
        let irreducible = true;
        let reduces_to_empty = false;
        for solver in solvers() {
            h.set_option_value("solver", solver);
            if dev_run {
                println!("\n!>>>>{model}-{solver}<<<<");
            }

            assert!(h.presolve() == HighsStatus::kOk);
            let presolved_lp: HighsLp = h.get_presolved_lp().clone();

            h.pass_model(presolved_lp);
            h.set_option_value("solve_relaxation", true);
            h.set_option_value(kPresolveString, kHighsOffString);
            test_run_data(&mut h, irreducible, reduces_to_empty, run_data_file);
        }
    }
    let _ = std::fs::remove_file(run_data_file);

    Highs::reset_thread_scheduler(true);
}

fn test_run_data(h: &mut Highs, irreducible: bool, reduces_to_empty: bool, run_data_file: &str) {
    assert!(!(irreducible && reduces_to_empty));

    let mut presolve = String::new();
    h.get_option_value(kPresolveString, &mut presolve);
    let run_presolve = presolve != kHighsOffString;

    // Cannot write run_data since not valid before run()
    let mut return_status = h.write_run_data("");
    assert!(return_status == HighsStatus::kWarning);

    let mut run_data_type = HighsRunDataType::kInt;
    return_status = h.get_run_data_type("presolved_num_col", &mut run_data_type);
    assert!(return_status == HighsStatus::kError);
    return_status = h.get_run_data_type("presolved_model_num_col", &mut run_data_type);
    assert!(return_status == HighsStatus::kOk);
    assert!(run_data_type == HighsRunDataType::kInt);

    return_status = h.get_run_data_type("presolving_time", &mut run_data_type);
    assert!(return_status == HighsStatus::kError);
    return_status = h.get_run_data_type("presolve_time", &mut run_data_type);
    assert!(return_status == HighsStatus::kOk);
    assert!(run_data_type == HighsRunDataType::kDouble);

    // Run data not valid before run()
    let mut presolved_model_num_col: HighsInt = 0;
    return_status = h.get_run_data_value("presolved_model_num_col", &mut presolved_model_num_col);
    assert!(return_status == HighsStatus::kWarning);

    return_status = h.run();
    assert!(return_status == HighsStatus::kOk);

    if dev_run {
        return_status = h.write_run_data("");
        assert!(return_status == HighsStatus::kOk);
    }

    return_status = h.write_run_data(run_data_file);
    assert!(return_status == HighsStatus::kOk);

    // Wrong name for objective
    return_status = h.get_run_data_value("presolved_num_col", &mut presolved_model_num_col);
    assert!(return_status == HighsStatus::kError);

    // Right name for objective
    return_status = h.get_run_data_value("presolved_model_num_col", &mut presolved_model_num_col);
    assert!(return_status == HighsStatus::kOk);

    let mut presolve_time: f64 = 0.0;
    // Wrong name for presolve_time
    return_status = h.get_run_data_value("presolving_time", &mut presolve_time);
    assert!(return_status == HighsStatus::kError);

    // Right name for presolve time
    return_status = h.get_run_data_value("presolve_time", &mut presolve_time);
    assert!(return_status == HighsStatus::kOk);

    let run_data = h.get_run_data();
    let lp = h.get_lp();
    if run_presolve {
        assert!(run_data.presolve_time >= 0.0);
        assert!(run_data.presolve_time < kHighsInf);
        assert!(run_data.presolved_model_num_col >= 0);
        assert!(run_data.presolved_model_num_row >= 0);
        assert!(run_data.presolved_model_num_nz >= 0);
        if !irreducible {
            assert!(run_data.presolved_model_num_col < lp.num_col_);
            assert!(run_data.presolved_model_num_row < lp.num_row_);
            assert!(run_data.presolved_model_num_nz < lp.a_matrix_.num_nz());
        }
        if reduces_to_empty {
            assert!(run_data.presolved_model_num_col == 0);
            assert!(run_data.presolved_model_num_row == 0);
            assert!(run_data.presolved_model_num_nz == 0);
        }
        assert!(run_data.postsolve_time >= 0.0);
        assert!(run_data.postsolve_time < kHighsInf);
        if !lp.is_mip() {
            assert!(run_data.num_simplex_iterations_after_postsolve == 0);
        }
    } else {
        assert!(run_data.presolve_time == kHighsIllegalDoubleMeasure);
        assert!(run_data.presolved_model_num_col == kHighsIllegalIntMeasure);
        assert!(run_data.presolved_model_num_row == kHighsIllegalIntMeasure);
        assert!(run_data.presolved_model_num_nz == kHighsIllegalIntMeasure);
        assert!(run_data.postsolve_time == kHighsIllegalDoubleMeasure);
        assert!(run_data.num_simplex_iterations_after_postsolve == kHighsIllegalIntMeasure);
    }
    assert!(run_data.solve_time >= 0.0);
    assert!(run_data.solve_time < kHighsInf);
    h.clear_solver();
}

#[test]
fn highs_timer_monotonic() {
    // Run times are differences of clock readings, and profiling clocks
    // are marked as running by negative start times, so a clock that goes
    // back when the system clock is set back leads to negative run times
    // (#3801). The C++ asserts that wall_clock::is_steady; the Rust timer
    // reads std::time::Instant, which is monotonic by definition.

    let mut timer = HighsTimer::new();
    let mut profiling = HighsProfiling::default();
    profiling.multi_threaded = false;
    profiling.initialize(&mut timer, true, false);
    assert!(!profiling.valid_clock(-1));
    assert!(profiling.valid_clock(kSubSolverDuSimplexBasis));
    assert!(!profiling.valid_clock(profiling.num_profiling_clock_));

    // Solve the LP of #3801 with sub-solver profiling (log_dev_level > 0),
    // so that the simplex clock is started and stopped
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1.0, 1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![1.0];
    lp.row_upper_ = vec![kHighsInf];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1.0, 2.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", dev_run);
    h.set_option_value("presolve", kHighsOffString);
    h.set_option_value("log_dev_level", 1);
    assert!(h.pass_model(lp) == HighsStatus::kOk);
    assert!(h.run() == HighsStatus::kOk);
    assert!(*h.get_model_status() == HighsModelStatus::kOptimal);
    assert!(h.get_info().objective_function_value == 0.5);
    assert!(h.get_run_time() >= 0.0);
}

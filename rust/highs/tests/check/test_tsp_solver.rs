//! Port of `check/TestTspSolver.cpp`.
// Off until the types these tests call are pushed: Highs and the HighsLp
// methods (api). Remove this line then, and fix the calls to the real signatures.
#![cfg(any())]

use highs::highs_api::highs::Highs;

const DEV_RUN: bool = false;
const DOUBLE_EQUAL_TOLERANCE: f64 = 1e-5;

#[test]
fn tsp_p01() {
    let filename = crate::instance("p01.mps");
    let optimal_obective_value: f64 = 263.0;
    let mut highs = Highs::new();
    if !DEV_RUN {
        highs.set_option_value("output_flag", false);
    }
    highs.read_model(&filename);
    highs.run();
    assert!(highs.get_objective_value() == optimal_obective_value);

    Highs::reset_thread_scheduler(true);
}

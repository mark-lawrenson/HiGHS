//! Port of `check/TestMultiObjective.cpp`.

use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::HighsLinearObjective;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::highs_int::HighsInt;

const dev_run: bool = false;

fn small_double_difference(v0: f64, v1: f64) -> bool {
    let difference = (v0 - v1).abs();
    difference < 1e-4
}

#[test]
fn multi_objective() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![0.0, 0.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![kHighsInf, kHighsInf];
    lp.row_lower_ = vec![-kHighsInf, -kHighsInf, -kHighsInf];
    lp.row_upper_ = vec![18.0, 8.0, 14.0];
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![3.0, 1.0, 1.0, 1.0, 1.0, 2.0];
    let mut h = Highs::new();
    h.set_option_value("output_flag", dev_run);

    for k in 0..2 as HighsInt {
        // Pass 0 is continuous; pass 1 integer
        for l in 0..2 as HighsInt {
            // Pass 0 is with unsigned weights and coefficients
            let obj_mu: f64 = if l == 0 { 1.0 } else { -1.0 };

            if k == 0 {
                lp.integrality_.clear();
            } else if k == 1 {
                lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
            }
            h.pass_model(lp.clone());

            h.set_option_value("blend_multi_objectives", true);

            let mut linear_objective = HighsLinearObjective::default();
            let mut linear_objectives: Vec<HighsLinearObjective> = Vec::new();
            assert!(h.clear_linear_objectives() == HighsStatus::kOk);

            // Begin with an illegal linear objective
            linear_objective.weight = -obj_mu;
            linear_objective.offset = -obj_mu;
            linear_objective.coefficients = vec![obj_mu * 1.0, obj_mu * 1.0, obj_mu * 0.0];
            linear_objective.abs_tolerance = 0.0;
            linear_objective.rel_tolerance = 0.0;
            assert!(h.add_linear_objective(&linear_objective, -1) == HighsStatus::kError);
            // Now legalise the linear objective so LP has nonunique optimal
            // solutions on the line joining (2, 6) and (5, 3)
            linear_objective.coefficients = vec![obj_mu * 1.0, obj_mu * 1.0];
            assert!(h.add_linear_objective(&linear_objective, -1) == HighsStatus::kOk);

            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);
            assert!(small_double_difference(h.get_info().objective_function_value, -7.0));
            // Save the linear objective for the next
            linear_objectives.push(linear_objective.clone());

            // Add a second linear objective with a very small minimization
            // weight that should push the optimal solution to (2, 6)
            linear_objective.weight = obj_mu * 1e-4;
            linear_objective.offset = 0.0;
            linear_objective.coefficients = vec![obj_mu * 1.0, obj_mu * 0.0];
            assert!(h.add_linear_objective(&linear_objective, -1) == HighsStatus::kOk);

            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);
            assert!(small_double_difference(h.get_solution().col_value[0], 2.0));
            assert!(small_double_difference(h.get_solution().col_value[1], 6.0));
            linear_objectives.push(linear_objective.clone());

            assert!(h.clear_linear_objectives() == HighsStatus::kOk);
            assert!(h.pass_linear_objectives(2, &linear_objectives[0]) == HighsStatus::kOk);
            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);
            assert!(small_double_difference(h.get_solution().col_value[0], 2.0));
            assert!(small_double_difference(h.get_solution().col_value[1], 6.0));

            // Set illegal priorities - that can be passed OK since
            // blend_multi_objectives = true
            linear_objectives[0].priority = 0;
            linear_objectives[1].priority = 0;
            assert!(h.pass_linear_objectives(2, &linear_objectives[0]) == HighsStatus::kOk);

            // Now test lexicographic optimization
            h.set_option_value("blend_multi_objectives", false);

            // Lexicographic using illegal priorities
            assert!(h.run() == HighsStatus::kError);

            // Priorities are illegal now blend_multi_objectives = false
            assert!(h.pass_linear_objectives(2, &linear_objectives[0]) == HighsStatus::kError);

            // Legal priorities for blend_multi_objectives = false
            linear_objectives[0].priority = 10;
            assert!(h.pass_linear_objectives(2, &linear_objectives[0]) == HighsStatus::kOk);

            // Lexicographic using existing multi objective data
            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);
            assert!(small_double_difference(h.get_solution().col_value[0], 2.0));
            assert!(small_double_difference(h.get_solution().col_value[1], 6.0));

            // Back to blending
            h.set_option_value("blend_multi_objectives", true);
            assert!(h.clear_linear_objectives() == HighsStatus::kOk);
            linear_objectives[0].coefficients = vec![obj_mu * 1.0001, obj_mu * 1.0];
            linear_objectives[0].abs_tolerance = 1e-5;
            linear_objectives[0].rel_tolerance = 0.05;
            linear_objectives[1].weight = obj_mu * 1e-3;
            // Blending: first solve objective just giving unique optimal
            // solution
            assert!(h.pass_linear_objectives(1, &linear_objectives[0]) == HighsStatus::kOk);

            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);

            assert!(h.pass_linear_objectives(2, &linear_objectives[0]) == HighsStatus::kOk);

            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);

            // Back to lexicographic optimization
            h.set_option_value("blend_multi_objectives", false);

            // Lexicographic using non-trivial tolerances
            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);

            if k == 0 {
                assert!(small_double_difference(h.get_solution().col_value[0], 4.9));
                assert!(small_double_difference(h.get_solution().col_value[1], 3.1));
            } else {
                assert!(small_double_difference(h.get_solution().col_value[0], 5.0));
                assert!(small_double_difference(h.get_solution().col_value[1], 3.0));
            }

            linear_objectives[0].abs_tolerance = kHighsInf;

            assert!(h.pass_linear_objectives(2, &linear_objectives[0]) == HighsStatus::kOk);

            assert!(h.run() == HighsStatus::kOk);
            h.write_solution("", kSolutionStylePretty);

            if k == 0 {
                assert!(small_double_difference(h.get_solution().col_value[0], 1.30069));
                assert!(small_double_difference(h.get_solution().col_value[1], 6.34966));
            } else {
                assert!(small_double_difference(h.get_solution().col_value[0], 2.0));
                assert!(small_double_difference(h.get_solution().col_value[1], 6.0));
            }
        }
    }

    Highs::reset_thread_scheduler(true);
}

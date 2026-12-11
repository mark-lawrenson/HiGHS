//! Port of `check/TestBasisSolves.cpp`.
//!
//! The C++ checks the NULL pointer traps of getBasisSolve and friends. The
//! Rust signatures take slices, so a null RHS, solution or basic variables
//! array cannot be passed: those REQUIREs are left out (see the comment where
//! they were). The index traps and the no-INVERT traps are ported.
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_options::{kIpmString, kSimplexString};
use highs::lp_data::highs_status::HighsStatus;
use highs::simplex::simplex_const::{kSimplexStrategyMax, kSimplexStrategyMin};
use highs::util::highs_int::HighsInt;
use highs::util::highs_random::HighsRandom;

const dev_run: bool = false;

fn get_basis_solves_solution_nz_ok(
    num_row: HighsInt,
    pass_solution_vector: &[f64],
    solution_num_nz: Option<HighsInt>,
    solution_indices: &[HighsInt],
) -> bool {
    let Some(solution_num_nz) = solution_num_nz else { return true };
    let mut solution_vector: Vec<f64> = pass_solution_vector[..num_row as usize].to_vec();
    let mut solution_nz_ok = true;
    // Check that the indexed entries are nonzero
    for ix in 0..solution_num_nz as usize {
        let row = solution_indices[ix] as usize;
        if solution_vector[row] == 0.0 {
            if dev_run {
                println!("SolutionNzOk: Indexed entry solution_vector[{row:2}] = {:11.4}", solution_vector[row]);
            }
            solution_nz_ok = false;
        } else {
            solution_vector[row] = 0.0;
        }
    }
    // Solution should now be zero
    for row in 0..num_row as usize {
        if solution_vector[row] != 0.0 {
            if dev_run {
                println!("SolutionNzOk: Non-indexed entry solution_vector[{row:2}] = {:11.4}", solution_vector[row]);
            }
            solution_nz_ok = false;
        }
    }
    solution_nz_ok
}

fn get_basis_solves_check_solution(
    lp: &HighsLp,
    basic_variables: &[HighsInt],
    rhs: &[f64],
    solution: &[f64],
    transpose: bool,
) -> f64 {
    let residual_tolerance = 1e-8;
    let mut residual_norm = 0.0;
    let a = &lp.a_matrix_;
    if transpose {
        for k in 0..lp.num_row_ as usize {
            let mut residual = 0.0;
            let var = basic_variables[k];
            if var < 0 {
                let row = (-(1 + var)) as usize;
                residual = (rhs[k] - solution[row]).abs();
                if residual > residual_tolerance && dev_run {
                    println!("Row |[B^Tx-b]_{{{k:2}}}| = {residual:11.4}");
                }
            } else {
                let col = var as usize;
                for el in a.start_[col] as usize..a.start_[col + 1] as usize {
                    let row = a.index_[el] as usize;
                    residual += a.value_[el] * solution[row];
                }
                residual = (rhs[k] - residual).abs();
                if residual > residual_tolerance && dev_run {
                    println!("Col |[B^Tx-b]_{{{k:2}}}| = {residual:11.4}");
                }
            }
            residual_norm += residual;
        }
    } else {
        let mut basis_matrix_times_solution = vec![0.0; lp.num_row_ as usize];
        for k in 0..lp.num_row_ as usize {
            let var = basic_variables[k];
            if var < 0 {
                let row = (-(1 + var)) as usize;
                basis_matrix_times_solution[row] += solution[k];
            } else {
                let col = var as usize;
                for el in a.start_[col] as usize..a.start_[col + 1] as usize {
                    let row = a.index_[el] as usize;
                    basis_matrix_times_solution[row] += a.value_[el] * solution[k];
                }
            }
        }
        for k in 0..lp.num_row_ as usize {
            let residual = (rhs[k] - basis_matrix_times_solution[k]).abs();
            if residual > residual_tolerance && dev_run {
                println!("|[B^Tx-b]_{{{k:2}}}| = {residual:11.4}");
            }
            residual_norm += residual;
        }
    }
    residual_norm
}

fn get_basis_solves_form_rhs(
    lp: &HighsLp,
    basic_variables: &[HighsInt],
    solution: &[f64],
    rhs: &mut [f64],
    transpose: bool,
) {
    let a = &lp.a_matrix_;
    if transpose {
        for k in 0..lp.num_row_ as usize {
            rhs[k] = 0.0;
            let var = basic_variables[k];
            if var < 0 {
                let row = (-(1 + var)) as usize;
                rhs[k] = solution[row];
            } else {
                let col = var as usize;
                for el in a.start_[col] as usize..a.start_[col + 1] as usize {
                    let row = a.index_[el] as usize;
                    rhs[k] += a.value_[el] * solution[row];
                }
            }
        }
    } else {
        for k in 0..lp.num_row_ as usize {
            rhs[k] = 0.0;
        }
        for k in 0..lp.num_row_ as usize {
            let var = basic_variables[k];
            if var < 0 {
                let row = (-(1 + var)) as usize;
                rhs[row] += solution[k];
            } else {
                let col = var as usize;
                for el in a.start_[col] as usize..a.start_[col + 1] as usize {
                    let row = a.index_[el] as usize;
                    rhs[row] += a.value_[el] * solution[k];
                }
            }
        }
    }
}

/// `if (k < max_k) k++; else k *= 2;`
fn next_k(k: HighsInt, max_k: HighsInt) -> HighsInt {
    if k < max_k { k + 1 } else { k * 2 }
}

fn test_basis_solve(highs: &mut Highs) {
    let lp = highs.get_lp().clone();
    let num_row = lp.num_row_;
    let num_col = lp.num_col_;
    let mut basic_variables = vec![0 as HighsInt; num_row as usize];
    let mut known_solution = vec![0.0; num_row as usize];
    let mut rhs = vec![0.0; num_row as usize];
    let mut solution_row = vec![0.0; num_col as usize];
    let mut solution_col = vec![0.0; num_row as usize];
    let mut solution_row_indices = vec![0 as HighsInt; num_col as usize];
    let mut solution_col_indices = vec![0 as HighsInt; num_row as usize];

    let mut solution_num_nz: [HighsInt; 1] = [0];

    let residual_norm_tolerance = 1e-8;
    let solution_error_tolerance = 1e-8;
    let mut random = HighsRandom::new(0);

    let highs_status = highs.get_basic_variables(&mut basic_variables);
    assert!(highs_status == HighsStatus::kOk);

    let transpose = true;
    let num_ix: HighsInt = 3;
    let mut col: usize = 6;
    known_solution[col] = random.fraction();
    if num_ix > 1 {
        col = 15;
        known_solution[col] = random.fraction();
    }
    if num_ix > 2 {
        col = 12;
        known_solution[col] = random.fraction();
    }

    get_basis_solves_form_rhs(&lp, &basic_variables, &known_solution, &mut rhs, transpose);
    let highs_status = if transpose {
        highs.get_basis_transpose_solve(&rhs, &mut solution_col, None, None)
    } else {
        highs.get_basis_solve(&rhs, &mut solution_col, None, None)
    };
    assert!(highs_status == HighsStatus::kOk);
    let residual_norm = get_basis_solves_check_solution(&lp, &basic_variables, &rhs, &solution_col, transpose);
    assert!(residual_norm.abs() < residual_norm_tolerance);
    let mut solution_error_norm = 0.0;
    for ix in 0..num_row as usize {
        let solution_error = (known_solution[ix] - solution_col[ix]).abs();
        if solution_error > solution_error_tolerance {
            if dev_run {
                println!("Row {ix:2}: |x-x^|_i = {solution_error:11.4}");
            }
            solution_error_norm += solution_error;
        }
    }
    if dev_run {
        println!(
            "Test 0:     residual_norm = {residual_norm:11.4}\n      solution_error_norm = {solution_error_norm:11.4} (Known solution)"
        );
    }

    let mut max_k = num_row.min(9);

    // Test 1: basic columns
    let mut k: HighsInt = 0;
    let mut max_residual_norm: f64 = 0.0;
    for row in 0..num_row as usize {
        let var = basic_variables[row];
        if var >= 0 {
            let basic_col = var as usize;
            for ix in 0..num_row as usize {
                rhs[ix] = 0.0;
            }
            for el in lp.a_matrix_.start_[basic_col] as usize..lp.a_matrix_.start_[basic_col + 1] as usize {
                rhs[lp.a_matrix_.index_[el] as usize] = lp.a_matrix_.value_[el];
            }
            let highs_status = highs.get_basis_solve(
                &rhs,
                &mut solution_col,
                Some(&mut solution_num_nz),
                Some(&mut solution_col_indices),
            );
            assert!(highs_status == HighsStatus::kOk);
            assert!(get_basis_solves_solution_nz_ok(
                num_row,
                &solution_col,
                Some(solution_num_nz[0]),
                &solution_col_indices
            ));
            let residual_norm = get_basis_solves_check_solution(&lp, &basic_variables, &rhs, &solution_col, false);
            max_residual_norm = residual_norm.max(max_residual_norm);
            if residual_norm > residual_norm_tolerance && dev_run {
                println!("getBasisSolve({k}): residual_norm = {residual_norm}");
            }
            assert!(residual_norm.abs() < residual_norm_tolerance);
            k = next_k(k, max_k);
        }
        if k >= num_row {
            break;
        }
    }
    if dev_run {
        println!("Test 1: max_residual_norm = {max_residual_norm:11.4} (Basic column)");
    }

    // Test 2: getBasisInverseRow
    k = 0;
    max_residual_norm = 0.0;
    loop {
        let check_row = k;
        let highs_status = highs.get_basis_inverse_row(
            check_row,
            &mut solution_col,
            Some(&mut solution_num_nz),
            Some(&mut solution_col_indices),
        );
        assert!(highs_status == HighsStatus::kOk);
        assert!(get_basis_solves_solution_nz_ok(num_row, &solution_col, Some(solution_num_nz[0]), &solution_col_indices));
        for row in 0..num_row as usize {
            rhs[row] = 0.0;
        }
        rhs[check_row as usize] = 1.0;
        let residual_norm = get_basis_solves_check_solution(&lp, &basic_variables, &rhs, &solution_col, true);
        max_residual_norm = residual_norm.max(max_residual_norm);
        if residual_norm > residual_norm_tolerance && dev_run {
            println!("getBasisInverseRow({k}): residual_norm = {residual_norm}");
        }
        assert!(residual_norm.abs() < residual_norm_tolerance);
        k = next_k(k, max_k);
        if k >= num_row {
            break;
        }
    }
    if dev_run {
        println!("Test 2: max_residual_norm = {max_residual_norm:11.4} (getBasisInverseRow)");
    }

    // Test 3: getBasisInverseCol
    k = 0;
    max_residual_norm = 0.0;
    loop {
        let check_col = k;
        let highs_status = highs.get_basis_inverse_col(
            check_col,
            &mut solution_col,
            Some(&mut solution_num_nz),
            Some(&mut solution_col_indices),
        );
        assert!(highs_status == HighsStatus::kOk);
        assert!(get_basis_solves_solution_nz_ok(num_row, &solution_col, Some(solution_num_nz[0]), &solution_col_indices));
        for row in 0..num_row as usize {
            rhs[row] = 0.0;
        }
        rhs[check_col as usize] = 1.0;
        let residual_norm = get_basis_solves_check_solution(&lp, &basic_variables, &rhs, &solution_col, false);
        max_residual_norm = residual_norm.max(max_residual_norm);
        if residual_norm > residual_norm_tolerance && dev_run {
            println!("getBasisInverseCol({k}): residual_norm = {residual_norm}");
        }
        assert!(residual_norm.abs() < residual_norm_tolerance);
        k = next_k(k, max_k);
        if k >= num_row {
            break;
        }
    }
    if dev_run {
        println!("Test 3: max_residual_norm = {max_residual_norm:11.4} (getBasisInverseCol)");
    }

    // Test 4: getBasisSolve
    k = 0;
    max_residual_norm = 0.0;
    loop {
        for row in 0..num_row as usize {
            rhs[row] = random.fraction();
        }
        let highs_status = highs.get_basis_solve(&rhs, &mut solution_col, None, None);
        assert!(highs_status == HighsStatus::kOk);
        let residual_norm = get_basis_solves_check_solution(&lp, &basic_variables, &rhs, &solution_col, false);
        max_residual_norm = residual_norm.max(max_residual_norm);
        if residual_norm > residual_norm_tolerance && dev_run {
            println!("getBasisSolve({k}): residual_norm = {residual_norm}");
        }
        assert!(residual_norm.abs() < residual_norm_tolerance);
        k = next_k(k, max_k);
        if k >= num_row {
            break;
        }
    }
    if dev_run {
        println!("Test 4: max_residual_norm = {max_residual_norm:11.4} (getBasisSolve)");
    }

    // Test 5: getBasisTransposeSolve
    k = 0;
    max_residual_norm = 0.0;
    loop {
        for row in 0..num_row as usize {
            rhs[row] = random.fraction();
        }
        let highs_status = highs.get_basis_transpose_solve(&rhs, &mut solution_col, None, None);
        assert!(highs_status == HighsStatus::kOk);
        let residual_norm = get_basis_solves_check_solution(&lp, &basic_variables, &rhs, &solution_col, true);
        max_residual_norm = residual_norm.max(max_residual_norm);
        if residual_norm > residual_norm_tolerance && dev_run {
            println!("getBasisTransposeSolve({k}): residual_norm = {residual_norm}");
        }
        assert!(residual_norm.abs() < residual_norm_tolerance);
        k = next_k(k, max_k);
        if k >= num_row {
            break;
        }
    }
    if dev_run {
        println!("Test 5: max_residual_norm = {max_residual_norm:11.4} (getBasisTransposeSolve)");
    }

    // Test 6: getReducedRow
    k = 0;
    max_k = num_row.min(9);
    loop {
        let check_row = k;
        let highs_status = highs.get_reduced_row(
            check_row,
            &mut solution_row,
            Some(&mut solution_num_nz),
            Some(&mut solution_row_indices),
            None,
        );
        assert!(highs_status == HighsStatus::kOk);
        assert!(get_basis_solves_solution_nz_ok(num_col, &solution_row, Some(solution_num_nz[0]), &solution_row_indices));
        k = next_k(k, max_k);
        if k >= num_row {
            break;
        }
    }

    // Test 7: getReducedColumn
    k = 0;
    max_residual_norm = 0.0;
    max_k = num_col.min(9);
    loop {
        let check_col = k as usize;
        let highs_status = highs.get_reduced_column(
            k,
            &mut solution_col,
            Some(&mut solution_num_nz),
            Some(&mut solution_col_indices),
        );
        assert!(highs_status == HighsStatus::kOk);
        for row in 0..num_row as usize {
            rhs[row] = 0.0;
        }
        for el in lp.a_matrix_.start_[check_col] as usize..lp.a_matrix_.start_[check_col + 1] as usize {
            rhs[lp.a_matrix_.index_[el] as usize] = lp.a_matrix_.value_[el];
        }
        let residual_norm = get_basis_solves_check_solution(&lp, &basic_variables, &rhs, &solution_col, false);
        max_residual_norm = residual_norm.max(max_residual_norm);
        if residual_norm > residual_norm_tolerance && dev_run {
            println!("getBasisTransposeSolve({k}): residual_norm = {residual_norm}");
        }
        assert!(residual_norm.abs() < residual_norm_tolerance);
        k = next_k(k, max_k);
        if k >= num_col {
            break;
        }
    }
    if dev_run {
        println!("Test 7: max_residual_norm = {max_residual_norm:11.4} (getReducedColumn)");
    }
}

#[test]
fn basis_solves() {
    // The C++ assigns chip, then avgas, then adlittle: adlittle is used
    let filename = crate::instance("adlittle.mps");

    let mut highs = Highs::new();
    highs.set_option_value("output_flag", dev_run);

    // Read the LP given by filename
    let highs_status = highs.read_model(&filename);
    assert!(highs_status == HighsStatus::kOk);

    let highs_status = highs.write_model("");
    assert!(highs_status == HighsStatus::kOk);

    let num_row = highs.get_num_row();
    let num_col = highs.get_num_col();
    let mut basic_variables = vec![0 as HighsInt; num_row as usize];
    let rhs = vec![0.0; num_row as usize];
    let mut solution_row = vec![0.0; num_col as usize];
    let mut solution_col = vec![0.0; num_row as usize];

    // The NULL pointer traps of getBasisSolve (rhs and solution),
    // getBasicVariables, getBasisInverseRow, getBasisInverseCol,
    // getBasisTransposeSolve, getReducedRow and getReducedColumn are not
    // ported: the Rust signatures take slices, which cannot be null.

    // Check the indexing traps
    assert!(highs.get_basis_inverse_row(-1, &mut solution_col, None, None) == HighsStatus::kError);
    assert!(highs.get_basis_inverse_row(num_row, &mut solution_col, None, None) == HighsStatus::kError);
    assert!(highs.get_basis_inverse_col(-1, &mut solution_col, None, None) == HighsStatus::kError);
    assert!(highs.get_basis_inverse_col(num_col, &mut solution_col, None, None) == HighsStatus::kError);

    // Check the no INVERSE traps
    assert!(highs.get_basic_variables(&mut basic_variables) == HighsStatus::kError);
    assert!(highs.get_basis_inverse_row(0, &mut solution_col, None, None) == HighsStatus::kError);
    assert!(highs.get_basis_inverse_col(0, &mut solution_col, None, None) == HighsStatus::kError);
    assert!(highs.get_basis_solve(&rhs, &mut solution_col, None, None) == HighsStatus::kError);
    assert!(highs.get_basis_transpose_solve(&rhs, &mut solution_col, None, None) == HighsStatus::kError);
    assert!(highs.get_reduced_row(0, &mut solution_row, None, None, None) == HighsStatus::kError);
    assert!(highs.get_reduced_column(0, &mut solution_col, None, None) == HighsStatus::kError);

    // Solve and perform numerical tests
    let highs_status = highs.run();
    assert!(highs_status == HighsStatus::kOk);

    test_basis_solve(&mut highs);

    // Save the optimal basis and clear the model
    let basis = highs.get_basis().clone();

    highs.clear_model();

    // Read the LP given by filename
    highs.read_model(&filename);

    // Load the optimal basis
    let highs_status = highs.set_basis(&basis, "");
    assert!(highs_status == HighsStatus::kOk);

    test_basis_solve(&mut highs);

    // Solve
    highs.run();
    assert!(highs.get_info().simplex_iteration_count == 0);

    Highs::reset_thread_scheduler(true);
}

#[test]
fn kappa() {
    // chip optimal basis matrix is B=[1, 2; 1, 4] with kappa_1 = 15
    let chip_kappa = 15.0;

    let mut model = "chip";
    let mut filename = crate::instance(&format!("{model}.mps"));

    let mut highs = Highs::new();
    highs.set_option_value("output_flag", dev_run);

    // Read the LP given by filename
    highs.read_model(&filename);

    let mut kappa = 0.0;
    assert!(highs.get_kappa(&mut kappa, false, false) == HighsStatus::kError);

    highs.run();

    assert!(highs.get_kappa(&mut kappa, false, false) == HighsStatus::kOk);
    if dev_run {
        println!("highs.getKappa for {model} yields {kappa}");
    }

    if model == "chip" {
        assert!((kappa - chip_kappa).abs() < 1e-4);
    }

    highs.clear_model();

    let test_mip = true;
    if test_mip {
        model = "flugpl";
        filename = crate::instance(&format!("{model}.mps"));
        highs.read_model(&filename);
        highs.run();
        assert!(highs.get_kappa(&mut kappa, false, false) == HighsStatus::kError);
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn test_2913() {
    // The C++ names the file after the test case
    let basis_file = "2913.bas";

    let model_file = crate::instance("adlittle.mps");

    let mut h = Highs::new();
    h.set_option_value("output_flag", dev_run);

    h.read_model(&model_file);
    h.set_option_value("solver", kIpmString);
    h.set_option_value("run_crossover", kHighsOffString);
    h.run();
    // The C++ holds `const HighsBasis& basis = h.getBasis()`, so each read
    // below sees the current basis
    assert!(!h.get_basis().valid);
    let basis = h.get_basis().clone();
    assert!(h.write_basis(basis_file) == HighsStatus::kWarning);
    let _ = basis;

    h.set_option_value("solver", kSimplexString);
    h.set_option_value("simplex_strategy", 1);
    h.run();
    assert!(h.get_basis().valid);
    assert!(h.write_basis(basis_file) == HighsStatus::kOk);

    let simplex_iteration_count0 = h.get_info().simplex_iteration_count;

    // Change constraint 1 to force simplex iteration(s) when starting from
    // saved basis
    let row1_value = h.get_solution().row_value[1];
    let row1_lower = h.get_lp().row_lower_[1];
    let row1_upper = h.get_lp().row_upper_[1];
    assert!(row1_value == 52.6);
    assert!(row1_upper == 52.6);
    h.change_row_bounds(1, row1_lower - 1.0, row1_upper - 1.0);

    for simplex_strategy in kSimplexStrategyMin..=kSimplexStrategyMax {
        h.set_option_value("simplex_strategy", simplex_strategy);
        h.clear_solver();
        assert!(h.read_basis(basis_file) == HighsStatus::kOk);
        h.run();
        assert!(h.get_info().simplex_iteration_count < simplex_iteration_count0);
        if dev_run {
            println!(
                "Simplex strategy {simplex_strategy} requires {} simplex iterations",
                h.get_info().simplex_iteration_count
            );
        }
    }

    let _ = std::fs::remove_file(basis_file);
    Highs::reset_thread_scheduler(true);
}

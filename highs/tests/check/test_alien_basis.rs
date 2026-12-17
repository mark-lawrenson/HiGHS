//! Port of `check/TestAlienBasis.cpp`.
//!
//! HFactor's default arguments are passed explicitly. The dev_run reports are left out except where they compute.
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::h_struct::HighsBasis;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::HighsStatus;
use highs::util::h_factor::HFactor;
use highs::util::h_factor_const::*;
use highs::util::h_vector::HVector;
use highs::util::highs_int::{HighsInt, HighsUInt};
use highs::util::highs_random::HighsRandom;
use highs::util::highs_sparse_matrix::HighsSparseMatrix;

const inf: f64 = kHighsInf;
const dev_run: bool = false;
const double_equal_tolerance: f64 = 1e-5;

#[test]
fn hessian_rank_detection() {
    let mut matrix = HighsSparseMatrix::default();
    matrix.num_col_ = 7;
    matrix.num_row_ = 7;
    matrix.start_ = vec![0, 2, 2, 4, 6, 8, 8, 11];
    matrix.index_ = vec![0, 3, 2, 6, 0, 3, 4, 6, 2, 4, 6];
    matrix.value_ = vec![1.0, 2.0, 1.0, 1.0, 2.0, 4.0, 1.0, 2.0, 1.0, 2.0, 8.0];
    let mut col_set: Vec<HighsInt> = vec![0, 1, 2, 3, 4, 5, 6];
    let mut dependent_col_set = Vec::new();
    let required_rank_deficiency = 3;
    get_dependent_cols(&matrix, &mut col_set, &mut dependent_col_set, required_rank_deficiency);
}

#[test]
fn alien_basis_rank_detection() {
    let mut matrix = HighsSparseMatrix::default();
    matrix.num_col_ = 5;
    matrix.num_row_ = 3;
    matrix.start_ = vec![0, 2, 4, 6, 8, 11];
    matrix.index_ = vec![0, 1, 0, 1, 0, 2, 0, 2, 0, 1, 2];
    matrix.value_ = vec![1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 6.0, 3.0, 3.0];
    let mut dependent_col_set = Vec::new();
    // Case 1
    let mut col_set: Vec<HighsInt> = vec![0, 1, 2, 3, 4];
    get_dependent_cols(&matrix, &mut col_set, &mut dependent_col_set, 3);
    // Case 2
    let mut col_set: Vec<HighsInt> = vec![2, 0, 1, 3];
    get_dependent_cols(&matrix, &mut col_set, &mut dependent_col_set, 2);
}

#[test]
fn alien_basis_rectangular_completion() {
    let mut matrix = HighsSparseMatrix::default();
    matrix.num_col_ = 5;
    matrix.num_row_ = 6;
    matrix.start_ = vec![0, 4, 6, 12, 17, 20];
    matrix.index_ = vec![0, 2, 4, 5, 0, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 4, 5, 1, 4, 5];
    matrix.value_ = vec![
        1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 2.0, -1.0, 2.0, 1.0,
        1.0, 2.0, 1.0,
    ];
    let num_row = matrix.num_row_;
    let num_col = matrix.num_col_;
    let num_basic_col = num_col - 1;
    let mut required_rank_deficiency = 1;
    // The column set is all matrix columns except 2
    let mut col_set: Vec<HighsInt> = vec![0, 1, 3, 4];
    let mut factor = HFactor::default();
    factor.setup(&matrix, col_set.len() as HighsInt, kDefaultPivotThreshold, kDefaultPivotTolerance, kHighsDebugLevelMin, None);
    let mut rank_deficiency = factor.build(&matrix, &mut col_set, None);
    assert!(rank_deficiency == required_rank_deficiency);
    // Now illustrate how col_set can be extended with two more logicals
    for k in rank_deficiency..num_row - num_basic_col + 1 {
        let introduce_logical = factor.row_with_no_pivot[k as usize];
        let introduce_column = num_col + introduce_logical;
        col_set.push(introduce_column);
    }
    // Need to call HFactor::setup again as the dimension of col_set has changed
    factor.setup(&matrix, col_set.len() as HighsInt, kDefaultPivotThreshold, kDefaultPivotTolerance, kHighsDebugLevelMin, None);
    required_rank_deficiency = 0;
    rank_deficiency = factor.build(&matrix, &mut col_set, None);
    assert!(rank_deficiency == required_rank_deficiency);
    // Demonstrate the existence of a factorizaion
    let mut random = HighsRandom::default();
    let mut solution = Vec::new();
    let mut rhs = HVector::default();
    rhs.setup(num_row);
    rhs.clear();
    for iRow in 0..num_row as usize {
        let iVar = col_set[iRow];
        let solution_value = random.fraction();
        solution.push(solution_value);
        if iVar < num_col {
            let iv = iVar as usize;
            for iEl in matrix.start_[iv] as usize..matrix.start_[iv + 1] as usize {
                rhs.array[matrix.index_[iEl] as usize] += solution_value * matrix.value_[iEl];
            }
        } else {
            rhs.array[(iVar - num_col) as usize] += solution_value;
        }
    }
    // std::iota over the whole of rhs.index
    for (i, v) in rhs.index.iter_mut().enumerate() {
        *v = i as HighsInt;
    }
    rhs.count += 1;
    factor.ftran_call(&mut rhs, 1.0, None);
    let mut solution_error = 0.0;
    for iRow in 0..num_row as usize {
        solution_error += (rhs.array[iRow] - solution[iRow]).abs();
    }
    assert!(solution_error < 1e-8);
}

#[test]
fn alien_basis_delay_singularity0() {
    let mut matrix = HighsSparseMatrix::default();
    matrix.num_col_ = 6;
    matrix.num_row_ = 5;
    matrix.start_ = vec![0, 2, 4, 9, 12, 15, 18];
    matrix.index_ = vec![0, 1, 0, 1, 0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4];
    matrix.value_ = vec![
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 4.0, 1.0, 2.0, 3.0, 1.0, -1.0,
        -1.0,
    ];
    let perturbed_entry = 3;
    let perturbation = -1e-12;
    matrix.value_[perturbed_entry] += perturbation;
    let required_rank_deficiency = 2;
    let mut col_set: Vec<HighsInt> = vec![0, 1, 2, 3, 4, 5];
    let mut factor = HFactor::default();
    factor.setup(&matrix, col_set.len() as HighsInt, kDefaultPivotThreshold, kDefaultPivotTolerance, kHighsDebugLevelMin, None);
    let rank_deficiency = factor.build(&matrix, &mut col_set, None);
    assert!(rank_deficiency == required_rank_deficiency);
}

#[test]
fn alien_basis_delay_singularity1() {
    let mut matrix = HighsSparseMatrix::default();
    matrix.num_col_ = 5;
    matrix.num_row_ = 5;
    matrix.start_ = vec![0, 5, 10, 14, 17, 20];
    matrix.index_ = vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4];
    matrix.value_ = vec![
        1.0, 1.0, 2.0, -1.0, 3.0, 1.0, 1.0, 2.0, -1.0, 3.0, 1.0, 1.0, 2.0, 4.0, 1.0, 1.0, 1.0,
        1.0, 2.0, 3.0,
    ];
    let perturbed_from_entry = 6;
    let perturbed_to_entry = 10;
    let perturbation_multiplier = 1.0 + 1e-12;
    for iEl in perturbed_from_entry..perturbed_to_entry {
        matrix.value_[iEl] *= perturbation_multiplier;
    }
    let required_rank_deficiency = 1;
    let mut col_set: Vec<HighsInt> = vec![0, 1, 2, 3, 4];
    let mut factor = HFactor::default();
    factor.setup(&matrix, col_set.len() as HighsInt, kDefaultPivotThreshold, kDefaultPivotTolerance, kHighsDebugLevelMin, None);
    let rank_deficiency = factor.build(&matrix, &mut col_set, None);
    assert!(rank_deficiency == required_rank_deficiency);
}

#[test]
fn alien_basis_qap10() {
    let mut matrix = HighsSparseMatrix::default();
    matrix.num_col_ = 15;
    matrix.num_row_ = 3;
    matrix.start_ = vec![0, 3, 5, 6, 8, 9, 10, 12, 14, 17, 20, 23, 26, 29, 31, 32];
    matrix.index_ = vec![
        2, 0, 1, 2, 0, 0, 2, 0, 0, 0, 0, 2, 0, 2, 2, 0, 1, 1, 0, 2, 0, 1, 2, 2, 1, 0, 2, 1, 0, 2,
        0, 1,
    ];
    matrix.value_ = vec![
        1.0, 0.5, 0.5, 0.75, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 2.0, 0.5, 1.0, -1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, -1.0, 0.5, 0.5, 1.125, 1.5, 1.0, 1.0, -0.5, 2.0, 2.0, -0.5, 1.0, 1.0,
    ];
    let mut col_set: Vec<HighsInt> = vec![0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 15];
    let required_rank_deficiency = 10;
    let mut factor = HFactor::default();
    factor.setup(&matrix, col_set.len() as HighsInt, kDefaultPivotThreshold, kDefaultPivotTolerance, kHighsDebugLevelMin, None);
    let rank_deficiency = factor.build(&matrix, &mut col_set, None);
    assert!(rank_deficiency == required_rank_deficiency);
}

#[test]
fn alien_basis_lp() {
    let num_seed = 10;
    for seed in 0..num_seed {
        test_alien_basis(true, seed);
    }
    for seed in 0..num_seed {
        test_alien_basis(false, seed);
    }
}

fn get_dependent_cols(
    matrix: &HighsSparseMatrix,
    col_set: &mut Vec<HighsInt>,
    dependent_col_set: &mut Vec<HighsInt>,
    required_rank_deficiency: HighsInt,
) {
    let mut factor = HFactor::default();
    factor.setup(matrix, col_set.len() as HighsInt, kDefaultPivotThreshold, kDefaultPivotTolerance, kHighsDebugLevelMin, None);
    let rank_deficiency = factor.build(matrix, col_set, None);
    assert!(rank_deficiency == required_rank_deficiency);
    dependent_col_set.clear();
    for k in 0..rank_deficiency as usize {
        dependent_col_set.push(factor.var_with_no_pivot[k]);
    }
}

/// A random basis of `num_basic` picks among `num_var` variables, as the C++ loops do.
fn random_basis(basis: &mut HighsBasis, num_col: HighsInt, num_var: HighsInt, seed: HighsInt, num_pick: HighsInt) {
    let mut random = HighsRandom::new(seed as HighsUInt);
    for _ in 0..num_pick {
        let iVar = random.integer_sup(num_var);
        if iVar < num_col {
            basis.col_status[iVar as usize] = HighsBasisStatus::kBasic;
        } else {
            basis.row_status[(iVar - num_col) as usize] = HighsBasisStatus::kBasic;
        }
    }
}

fn test_alien_basis(avgas: bool, seed: HighsInt) {
    let model = if avgas { "avgas" } else { "israel" };
    let filename = crate::instance(&format!("{model}.mps"));

    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }

    let read_status = highs.read_model(&filename);
    assert!(read_status == HighsStatus::kOk);

    let lp = highs.get_lp().clone();
    let mut num_col = lp.num_col_;
    let mut num_row = lp.num_row_;
    // Assumes that the test LP has fewer columns than rows (portrait).
    assert!(num_col < num_row);
    let num_var = num_col + num_row;
    let mut basis = HighsBasis::default();
    basis.col_status.resize(num_col as usize, HighsBasisStatus::kLower);
    basis.row_status.resize(num_row as usize, HighsBasisStatus::kLower);
    if seed == 0 {
        basis.debug_origin_name = format!("AlienBasis: {model} square");
        // Create a full-dimension basis using struturals and then enough logicals
        let mut status = HighsBasisStatus::kBasic;
        for iCol in 0..num_col {
            if iCol >= num_row {
                status = HighsBasisStatus::kNonbasic;
            }
            basis.col_status[iCol as usize] = status;
        }
        for iRow in 0..num_row {
            if num_col + iRow >= num_row {
                status = HighsBasisStatus::kNonbasic;
            }
            basis.row_status[iRow as usize] = status;
        }
        assert!(highs.set_basis(&basis, "") == HighsStatus::kOk);
        highs.run();
    }
    {
        basis.debug_origin_name = format!("AlienBasis: {model} random-{seed} square");
        // Create a full-dimension basis using random selection of num_row variables
        basis.col_status = vec![HighsBasisStatus::kNonbasic; num_col as usize];
        basis.row_status = vec![HighsBasisStatus::kNonbasic; num_row as usize];
        let mut random = HighsRandom::new(seed as HighsUInt);
        let mut num_basic = 0;
        loop {
            let iVar = random.integer_sup(num_var);
            if iVar < num_col {
                if basis.col_status[iVar as usize] == HighsBasisStatus::kNonbasic {
                    basis.col_status[iVar as usize] = HighsBasisStatus::kBasic;
                    num_basic += 1;
                }
            } else if basis.row_status[(iVar - num_col) as usize] == HighsBasisStatus::kNonbasic {
                basis.row_status[(iVar - num_col) as usize] = HighsBasisStatus::kBasic;
                num_basic += 1;
            }
            if num_basic == num_row {
                break;
            }
        }
        assert!(highs.set_basis(&basis, "") == HighsStatus::kOk);
        highs.run();
    }

    let mut profile = if num_col < num_row { "portrait" } else { "landscape" };
    if seed == 0 {
        // Create a rectangular basis using just struturals
        basis.debug_origin_name = format!("AlienBasis: {model} primal {profile}");
        basis.col_status.fill(HighsBasisStatus::kBasic);
        basis.row_status.fill(HighsBasisStatus::kNonbasic);
        assert!(highs.set_basis(&basis, "") == HighsStatus::kOk);
        highs.run();
    }
    {
        // Create a rectangular basis using random selection of num_col variables
        basis.col_status = vec![HighsBasisStatus::kNonbasic; num_col as usize];
        basis.row_status = vec![HighsBasisStatus::kNonbasic; num_row as usize];
        basis.debug_origin_name = format!("AlienBasis: {model} primal random-{seed} {profile}");
        random_basis(&mut basis, num_col, num_var, seed, num_col);
        assert!(highs.set_basis(&basis, "") == HighsStatus::kOk);
        highs.run();
    }

    // Test opposite profile using dual LP.
    let mut dual_lp = HighsLp::default();
    dual_lp.num_col_ = lp.num_row_;
    dual_lp.num_row_ = lp.num_col_;
    dual_lp.sense_ = ObjSense::kMinimize;
    dual_lp.col_lower_ = vec![0.0; dual_lp.num_col_ as usize];
    dual_lp.col_upper_ = vec![inf; dual_lp.num_col_ as usize];
    if lp.row_lower_[0] > -inf {
        // avgas
        for iCol in 0..dual_lp.num_col_ as usize {
            dual_lp.col_cost_.push(-lp.row_lower_[iCol]);
        }
        dual_lp.row_lower_ = vec![-inf; dual_lp.num_row_ as usize];
        dual_lp.row_upper_ = lp.col_cost_.clone();
    } else {
        // israel
        dual_lp.col_cost_ = lp.row_upper_.clone();
        for iRow in 0..dual_lp.num_row_ as usize {
            dual_lp.row_lower_.push(-lp.col_cost_[iRow]);
        }
        dual_lp.row_upper_ = vec![inf; dual_lp.num_row_ as usize];
    }
    dual_lp.a_matrix_ = lp.a_matrix_.clone();
    dual_lp.a_matrix_.num_col_ = dual_lp.num_col_;
    dual_lp.a_matrix_.num_row_ = dual_lp.num_row_;
    dual_lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    dual_lp.a_matrix_.ensure_colwise();
    num_col = dual_lp.num_col_;
    num_row = dual_lp.num_row_;
    highs.pass_model(dual_lp);

    basis.col_status.resize(num_col as usize, HighsBasisStatus::kLower);
    basis.row_status.resize(num_row as usize, HighsBasisStatus::kLower);
    profile = if num_col < num_row { "portrait" } else { "landscape" };
    if seed == 0 {
        basis.debug_origin_name = format!("AlienBasis: {model} dual {profile}");
        basis.col_status.fill(HighsBasisStatus::kBasic);
        basis.row_status.fill(HighsBasisStatus::kNonbasic);
        assert!(highs.set_basis(&basis, "") == HighsStatus::kOk);
        highs.run();
    }
    {
        basis.col_status = vec![HighsBasisStatus::kNonbasic; num_col as usize];
        basis.row_status = vec![HighsBasisStatus::kNonbasic; num_row as usize];
        basis.debug_origin_name = format!("AlienBasis: {model} dual random-{seed} {profile}");
        // num_var is still that of the primal LP, as in the C++
        random_basis(&mut basis, num_col, num_var, seed, num_col);
        assert!(highs.set_basis(&basis, "") == HighsStatus::kOk);
        highs.run();
    }

    Highs::reset_thread_scheduler(true);
}

#[test]
fn alien_basis_reuse_basis() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 3;
    lp.col_cost_ = vec![400.0, 650.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![inf, inf];
    lp.row_lower_ = vec![-inf, -inf, -inf];
    lp.row_upper_ = vec![140.0, 14.0, 85.0];
    lp.a_matrix_.start_ = vec![0, 3, 6];
    lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
    lp.a_matrix_.value_ = vec![15.0, 2.0, 10.0, 25.0, 3.0, 20.0];
    lp.sense_ = ObjSense::kMaximize;
    let mut highs = Highs::default();
    if !dev_run {
        highs.set_option_value("output_flag", false);
    }
    highs.pass_model(lp);
    highs.run();
    let mut basis = highs.get_basis().clone();
    // Add another variable
    let new_index: Vec<HighsInt> = vec![0, 1, 2];
    let mut new_value = vec![50.0, 4.0, 30.0];
    highs.add_col(850.0, 0.0, inf, 3, &new_index, &new_value);
    // Add a new constraint
    new_value[0] = 15.0;
    new_value[1] = 24.0;
    new_value[2] = 30.0;
    highs.add_row(-inf, 108.0, 3, &new_index, &new_value);
    let singlar_also = true;
    if singlar_also {
        let from_col = 0;
        let to_col = 0;
        let mut get_num_col: HighsInt = 0;
        let mut get_cost = [0.0];
        let mut get_lower = [0.0];
        let mut get_upper = [0.0];
        let mut get_num_nz: HighsInt = 0;
        highs.get_cols_by_range(
            from_col, to_col, &mut get_num_col, &mut get_cost, &mut get_lower, &mut get_upper,
            &mut get_num_nz, &mut [], &mut [], &mut [],
        );
        let mut get_start = vec![0; (get_num_col + 1) as usize];
        let mut get_index = vec![0; get_num_nz as usize];
        let mut get_value = vec![0.0; get_num_nz as usize];
        highs.get_cols_by_range(
            from_col, to_col, &mut get_num_col, &mut get_cost, &mut get_lower, &mut get_upper,
            &mut get_num_nz, &mut get_start, &mut get_index, &mut get_value,
        );

        // Make the first two columns parallel, so that the saved basis is
        // singular, as well as having too few basic variables
        assert!(highs.change_coeff(0, 1, 30.0) == HighsStatus::kOk);
        assert!(highs.change_coeff(1, 1, 4.0) == HighsStatus::kOk);
        assert!(highs.change_coeff(2, 1, 20.0) == HighsStatus::kOk);
        assert!(highs.change_coeff(3, 1, 30.0) == HighsStatus::kOk);
    }

    highs.set_option_value("simplex_scale_strategy", 0);
    // Make the basis status for new row and column nonbasic
    basis.col_status.push(HighsBasisStatus::kNonbasic);
    basis.row_status.push(HighsBasisStatus::kNonbasic);
    basis.alien = true;
    assert!(highs.set_basis(&basis, "") == HighsStatus::kOk);
    highs.run();

    Highs::reset_thread_scheduler(true);
}

#[test]
fn alien_basis_singular_basis() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-1.0, -1.0];
    lp.col_lower_ = vec![0.0, 0.0];
    lp.col_upper_ = vec![inf, inf];
    lp.row_lower_ = vec![-inf, -inf];
    lp.row_upper_ = vec![3.0, 2.0];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1.0, 2.0, 3.0, 1.0];
    lp.sense_ = ObjSense::kMinimize;
    let num_row = lp.num_row_;
    let mut highs = Highs::default();
    highs.set_option_value("output_flag", dev_run);
    highs.pass_model(lp);
    highs.run();
    let basis = highs.get_basis().clone();
    // Change the second constraint so that it's a copy of the first
    highs.change_coeff(1, 0, 1.0);
    highs.change_coeff(1, 1, 3.0);
    highs.change_row_bounds(1, -inf, 3.0);
    // INVERT will fail due to singularity, so an error is returned.
    highs.set_basis(&basis, "");
    let mut basic_variables: Vec<HighsInt> = vec![0; num_row as usize];
    let return_status = highs.get_basic_variables(&mut basic_variables);
    assert!(return_status == HighsStatus::kError);

    Highs::reset_thread_scheduler(true);
}

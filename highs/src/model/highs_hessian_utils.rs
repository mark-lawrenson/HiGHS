//! Port of `highs/model/HighsHessianUtils.cpp`, `highs/model/HighsHessianUtils.h`.

use crate::io::highs_io::{c_format_g, highs_log_dev, highs_log_user};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::{highs_status_to_string, interpret_call_status, HighsStatus};
use crate::model::highs_hessian::HighsHessian;
use crate::util::highs_int::HighsInt;
use crate::util::highs_matrix_utils::assess_matrix;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

pub fn extract_triangular_hessian(options: &HighsOptions, hessian: &mut HighsHessian) -> HighsStatus {
    debug_assert!(!hessian.is_oracle());
    if hessian.is_oracle() {
        return HighsStatus::kError;
    }
    let dim = hessian.dim_ as usize;
    let mut nnz = 0;
    for col in 0..dim {
        let first = nnz;
        for el in hessian.start_[col] as usize..hessian.start_[col + 1] as usize {
            let row = hessian.index_[el];
            if row < col as HighsInt {
                continue;
            }
            hessian.index_[nnz] = row;
            hessian.value_[nnz] = hessian.value_[el];
            if row == col as HighsInt && nnz > first {
                hessian.index_[nnz] = hessian.index_[first];
                hessian.value_[nnz] = hessian.value_[first];
                hessian.index_[first] = row;
                hessian.value_[first] = hessian.value_[el];
            }
            nnz += 1;
        }
        hessian.start_[col] = first as HighsInt;
    }
    let ignored = hessian.start_[dim] - nnz as HighsInt;
    let mut status = HighsStatus::kOk;
    if ignored != 0 && hessian.format_ == HessianFormat::kTriangular {
        highs_log_user(&options.log_options, HighsLogType::kWarning,
            &format!("Ignored {ignored} entries of Hessian in opposite triangle\n"));
        status = HighsStatus::kWarning;
    }
    hessian.start_[dim] = nnz as HighsInt;
    hessian.format_ = HessianFormat::kTriangular;
    status
}

/// `assessHessian`
pub fn assess_hessian(hessian: &mut HighsHessian, options: &HighsOptions, col_names: Option<&[String]>) -> HighsStatus {
    if hessian.is_oracle() {
        return HighsStatus::kOk;
    }
    let log_options = &options.log_options;
    if !hessian.legal_dimensions(log_options) {
        return HighsStatus::kError;
    }
    let mut return_status = hessian.trim_dimensions(log_options);
    if hessian.dim_ == 0 {
        hessian.clear();
        return return_status;
    }
    if hessian.start_[0] != 0 {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!("Hessian has nonzero value ({}) for the start of column 0\n", hessian.start_[0]),
        );
        return HighsStatus::kError;
    }
    let name = hessian.name_.clone();
    let dim = hessian.dim_;
    let call_status = assess_matrix(
        log_options,
        "HighsHessian",
        &name,
        dim,
        dim,
        &mut hessian.start_,
        &mut hessian.index_,
        &mut hessian.value_,
        0.0,
        kHighsInf,
        true,
        col_names,
        col_names,
    );
    return_status = interpret_call_status(log_options, call_status, return_status, "assessMatrix");
    if return_status == HighsStatus::kError {
        return return_status;
    }
    let call_status = normalise_hessian(options, hessian);
    return_status = interpret_call_status(log_options, call_status, return_status, "normaliseHessian");
    if return_status == HighsStatus::kError {
        return return_status;
    }
    let call_status = assess_matrix(
        log_options,
        "HighsHessian",
        &name,
        dim,
        dim,
        &mut hessian.start_,
        &mut hessian.index_,
        &mut hessian.value_,
        options.small_matrix_value,
        options.large_matrix_value,
        false,
        col_names,
        col_names,
    );
    return_status = interpret_call_status(log_options, call_status, return_status, "assessMatrix");
    if return_status == HighsStatus::kError {
        return return_status;
    }
    let mut hessian_num_nz = hessian.num_nz();
    if hessian_num_nz != 0 {
        complete_hessian_diagonal(options, hessian);
        hessian_num_nz = hessian.num_nz();
    }
    if hessian.index_.len() as HighsInt > hessian_num_nz {
        hessian.index_.truncate(hessian_num_nz as usize);
    }
    if hessian.value_.len() as HighsInt > hessian_num_nz {
        hessian.value_.truncate(hessian_num_nz as usize);
    }
    if return_status != HighsStatus::kOk {
        highs_log_dev(
            log_options,
            HighsLogType::kInfo,
            &format!("assessHessian returns HighsStatus = {}\n", highs_status_to_string(return_status)),
        );
    }
    return_status
}

/// `completeHessianDiagonal`
pub fn complete_hessian_diagonal(options: &HighsOptions, hessian: &mut HighsHessian) {
    debug_assert!(!hessian.is_oracle());
    let mut num_missing_diagonal_entries: HighsInt = 0;
    let dim = hessian.dim_;
    let num_nz = hessian.num_nz();
    for i_col in 0..dim {
        let i_el = hessian.start_[i_col as usize];
        if i_el < num_nz {
            if hessian.index_[i_el as usize] != i_col {
                num_missing_diagonal_entries += 1;
            }
        } else {
            num_missing_diagonal_entries += 1;
        }
    }
    if num_missing_diagonal_entries > 0 {
        highs_log_dev(
            &options.log_options,
            HighsLogType::kInfo,
            &format!(
                "Hessian has dimension {} and {} nonzeros: inserting {} zeros onto the diagonal\n",
                dim, num_nz, num_missing_diagonal_entries
            ),
        );
    }
    debug_assert!(num_missing_diagonal_entries >= dim - num_nz);
    if num_missing_diagonal_entries == 0 {
        return;
    }
    let new_num_nz = hessian.num_nz() + num_missing_diagonal_entries;
    let mut to_i_el = new_num_nz;
    hessian.index_.resize(new_num_nz as usize, 0);
    hessian.value_.resize(new_num_nz as usize, 0.0);
    let mut next_start = hessian.num_nz();
    hessian.start_[dim as usize] = to_i_el;
    let mut num_missing_diagonal_entries_added: HighsInt = 0;
    for i_col in (0..dim).rev() {
        let c = i_col as usize;
        let mut i_el = next_start - 1;
        while i_el > hessian.start_[c] {
            debug_assert!(hessian.index_[i_el as usize] != i_col);
            to_i_el -= 1;
            hessian.index_[to_i_el as usize] = hessian.index_[i_el as usize];
            hessian.value_[to_i_el as usize] = hessian.value_[i_el as usize];
            i_el -= 1;
        }
        let no_diagonal_entry;
        if hessian.start_[c] < next_start {
            let i_el = hessian.start_[c] as usize;
            to_i_el -= 1;
            hessian.index_[to_i_el as usize] = hessian.index_[i_el];
            hessian.value_[to_i_el as usize] = hessian.value_[i_el];
            no_diagonal_entry = hessian.index_[i_el] != i_col;
        } else {
            no_diagonal_entry = true;
        }
        if no_diagonal_entry {
            to_i_el -= 1;
            hessian.index_[to_i_el as usize] = i_col;
            hessian.value_[to_i_el as usize] = 0.0;
            num_missing_diagonal_entries_added += 1;
            debug_assert!(num_missing_diagonal_entries_added <= num_missing_diagonal_entries);
        }
        next_start = hessian.start_[c];
        hessian.start_[c] = to_i_el;
    }
    debug_assert!(to_i_el == 0);
}

/// `normaliseHessian`
pub fn normalise_hessian(options: &HighsOptions, hessian: &mut HighsHessian) -> HighsStatus {
    debug_assert!(!hessian.is_oracle());
    if hessian.is_oracle() {
        return HighsStatus::kError;
    }
    let dim = hessian.dim_ as usize;
    let triangular = hessian.format_ == HessianFormat::kTriangular;
    let square = !triangular;
    let mut upper = HighsSparseMatrix::default();
    let mut upper_length: Vec<HighsInt> = vec![0; dim];
    let mut num_upper_nz: HighsInt = 0;
    let mut num_lower_nz: HighsInt = 0;
    for i_col in 0..dim {
        for i_el in hessian.start_[i_col] as usize..hessian.start_[i_col + 1] as usize {
            let i_row = hessian.index_[i_el] as usize;
            if i_row < i_col {
                upper_length[i_row] += 1;
                num_upper_nz += 1;
            } else if i_row > i_col {
                num_lower_nz += 1;
            }
        }
    }
    if triangular && num_upper_nz == 0 {
        return HighsStatus::kOk;
    }
    if square && num_upper_nz != num_lower_nz {
        highs_log_user(
            &options.log_options,
            HighsLogType::kError,
            &format!(
                "Hessian has {} / {} lower / upper triangular entries so is not symmetric\n",
                num_lower_nz, num_upper_nz
            ),
        );
        return HighsStatus::kError;
    }
    if num_upper_nz > 0 {
        num_lower_nz = 0;
        for i_row in 0..dim {
            let s = upper.start_[i_row] + upper_length[i_row];
            upper.start_.push(s);
            upper_length[i_row] = upper.start_[i_row];
        }
        upper.index_.resize(num_upper_nz as usize, 0);
        upper.value_.resize(num_upper_nz as usize, 0.0);
        for i_col in 0..dim {
            let from_el = hessian.start_[i_col] as usize;
            hessian.start_[i_col] = num_lower_nz;
            for i_el in from_el..hessian.start_[i_col + 1] as usize {
                let i_row = hessian.index_[i_el] as usize;
                if i_row < i_col {
                    let p = upper_length[i_row] as usize;
                    upper.index_[p] = i_col as HighsInt;
                    upper.value_[p] = hessian.value_[i_el];
                    upper_length[i_row] += 1;
                } else {
                    hessian.index_[num_lower_nz as usize] = i_row as HighsInt;
                    hessian.value_[num_lower_nz as usize] = hessian.value_[i_el];
                    num_lower_nz += 1;
                }
            }
        }
        hessian.start_[dim] = num_lower_nz;
        for i_row in 0..dim {
            debug_assert!(upper_length[i_row] == upper.start_[i_row + 1]);
        }
        debug_assert!(upper_length[dim - 1] == num_upper_nz);
    } else {
        upper.start_.resize(dim + 1, 0);
    }
    // For a triangular Hessian the entries are read from a copy, since
    // they are written back to hessian as the columns are processed
    let hessian_copy: Option<HighsHessian> = if triangular { Some(hessian.clone()) } else { None };
    let (from_start, from_index, from_value): (Vec<HighsInt>, Vec<HighsInt>, Vec<f64>) = match &hessian_copy {
        Some(h) => (h.start_.clone(), h.index_.clone(), h.value_.clone()),
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    let mut lower_on_below_diagonal: Vec<f64> = vec![0.0; dim];
    let mut upper_off_diagonal: Vec<f64> = vec![0.0; dim];
    let mut debug_num_duplicate: HighsInt = 0;
    let mut num_summation: HighsInt = 0;
    let mut num_upper_triangle: HighsInt = 0;
    let mut num_hessian_el: HighsInt = 0;
    let mut num_illegal_asymmetry: HighsInt = 0;
    let mut min_illegal_asymmetry = kHighsInf;
    let mut max_illegal_asymmetry = 0.0f64;
    let mut num_ok_asymmetry: HighsInt = 0;
    let mut min_ok_asymmetry = kHighsInf;
    let mut max_ok_asymmetry = 0.0f64;
    for i_col in 0..dim {
        // from_hessian is hessian itself when square: its start_[i_col] is
        // read before it is overwritten, and start_[i_col + 1] not yet
        // written, as in the C++
        let fs = |h: &HighsHessian, k: usize| if triangular { from_start[k] } else { h.start_[k] };
        let fi = |h: &HighsHessian, k: usize| if triangular { from_index[k] } else { h.index_[k] };
        let fv = |h: &HighsHessian, k: usize| if triangular { from_value[k] } else { h.value_[k] };
        for i_el in fs(hessian, i_col) as usize..fs(hessian, i_col + 1) as usize {
            let i_row = fi(hessian, i_el) as usize;
            debug_assert!(i_row >= i_col);
            if lower_on_below_diagonal[i_row] != 0.0 {
                debug_num_duplicate += 1;
            }
            lower_on_below_diagonal[i_row] = fv(hessian, i_el);
        }
        for i_el in upper.start_[i_col] as usize..upper.start_[i_col + 1] as usize {
            let i_row = upper.index_[i_el] as usize;
            debug_assert!(i_row > i_col);
            if upper_off_diagonal[i_row] != 0.0 {
                debug_num_duplicate += 1;
            }
            upper_off_diagonal[i_row] = upper.value_[i_el];
            if square {
                let asymmetry = (upper_off_diagonal[i_row] - lower_on_below_diagonal[i_row]).abs();
                if asymmetry > kSquareHessianAsymmetryTolerance {
                    num_illegal_asymmetry += 1;
                    min_illegal_asymmetry = asymmetry.min(min_illegal_asymmetry);
                    max_illegal_asymmetry = asymmetry.max(max_illegal_asymmetry);
                } else if asymmetry != 0.0 {
                    num_ok_asymmetry += 1;
                    min_ok_asymmetry = asymmetry.min(min_ok_asymmetry);
                    max_ok_asymmetry = asymmetry.max(max_ok_asymmetry);
                    let average = (upper_off_diagonal[i_row] + lower_on_below_diagonal[i_row]) * 0.5;
                    upper_off_diagonal[i_row] = average;
                    lower_on_below_diagonal[i_row] = average;
                }
            } else {
                num_upper_triangle += 1;
                if lower_on_below_diagonal[i_row] != 0.0 {
                    num_summation += 1;
                }
                lower_on_below_diagonal[i_row] += upper_off_diagonal[i_row];
                upper_off_diagonal[i_row] = 0.0;
            }
        }
        let from_el = fs(hessian, i_col) as usize;
        let to_el = fs(hessian, i_col + 1) as usize;
        hessian.start_[i_col] = num_hessian_el;
        let i_row = i_col;
        if lower_on_below_diagonal[i_row] != 0.0 {
            hessian.index_[num_hessian_el as usize] = i_row as HighsInt;
            hessian.value_[num_hessian_el as usize] = lower_on_below_diagonal[i_row];
            num_hessian_el += 1;
            lower_on_below_diagonal[i_row] = 0.0;
        }
        for i_el in from_el..to_el {
            let i_row = fi(hessian, i_el) as usize;
            if lower_on_below_diagonal[i_row] != 0.0 {
                hessian.index_[num_hessian_el as usize] = i_row as HighsInt;
                hessian.value_[num_hessian_el as usize] = lower_on_below_diagonal[i_row];
                num_hessian_el += 1;
                lower_on_below_diagonal[i_row] = 0.0;
            }
        }
        for i_el in upper.start_[i_col] as usize..upper.start_[i_col + 1] as usize {
            let i_row = upper.index_[i_el] as usize;
            if triangular {
                debug_assert!(upper_off_diagonal[i_row] == 0.0);
            }
            if lower_on_below_diagonal[i_row] != 0.0 {
                hessian.index_[num_hessian_el as usize] = i_row as HighsInt;
                hessian.value_[num_hessian_el as usize] = lower_on_below_diagonal[i_row];
                num_hessian_el += 1;
                lower_on_below_diagonal[i_row] = 0.0;
            }
            upper_off_diagonal[i_row] = 0.0;
        }
    }
    hessian.start_[dim] = num_hessian_el;
    hessian.format_ = HessianFormat::kTriangular;
    hessian.index_.resize(num_hessian_el as usize, 0);
    hessian.value_.resize(num_hessian_el as usize, 0.0);
    debug_assert!(debug_num_duplicate == 0);
    let mut warning_found = false;
    let mut error_found = false;
    if num_ok_asymmetry != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::kInfo,
            &format!(
                "Square Hessian contains {} non-symmetr{} in [{}, {}] within tolerance of {}\n",
                num_ok_asymmetry,
                if num_ok_asymmetry == 1 { "y" } else { "ies" },
                c_format_g(min_ok_asymmetry, 2),
                c_format_g(max_ok_asymmetry, 2),
                c_format_g(kSquareHessianAsymmetryTolerance, 1)
            ),
        );
    }
    if num_illegal_asymmetry != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::kError,
            &format!(
                "Square Hessian contains {} non-symmetr{} in [{}, {}] exceeding tolerance of {}\n",
                num_illegal_asymmetry,
                if num_illegal_asymmetry == 1 { "y" } else { "ies" },
                c_format_g(min_illegal_asymmetry, 2),
                c_format_g(max_illegal_asymmetry, 2),
                c_format_g(kSquareHessianAsymmetryTolerance, 1)
            ),
        );
        error_found = true;
    }
    if num_upper_triangle != 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::kWarning,
            &format!(
                "Triangular Hessian contains {} entr{} in upper triangle: added to lower triangle, requiring {} non-trivial summation{}\n",
                num_upper_triangle,
                if num_upper_triangle == 1 { "y" } else { "ies" },
                num_summation,
                if num_summation == 1 { "" } else { "s" }
            ),
        );
        debug_assert!(num_summation <= num_upper_triangle);
        warning_found = true;
    }
    if error_found {
        HighsStatus::kError
    } else if warning_found {
        HighsStatus::kWarning
    } else {
        HighsStatus::kOk
    }
}

/// `completeHessian`
pub fn complete_hessian(full_dim: HighsInt, hessian: &mut HighsHessian) {
    // Ensure that any non-zero Hessian of dimension less than the
    // number of columns in the model is completed with explicit zero
    // diagonal entries
    debug_assert!(!hessian.is_oracle());
    if hessian.is_oracle() {
        return;
    }
    debug_assert!(hessian.dim_ <= full_dim);
    if hessian.dim_ == full_dim {
        return;
    }
    let mut nnz = hessian.num_nz();
    hessian.exact_resize();
    for i_col in hessian.dim_..full_dim {
        hessian.index_.push(i_col);
        hessian.value_.push(0.0);
        nnz += 1;
        hessian.start_.push(nnz);
    }
    hessian.dim_ = full_dim;
    debug_assert!(hessian.start_.len() as HighsInt == hessian.dim_ + 1);
}

pub fn ok_hessian_diagonal(
    options: &crate::lp_data::highs_options::HighsOptions,
    hessian: &mut crate::model::highs_hessian::HighsHessian,
    sense: crate::lp_data::h_const::ObjSense,
) -> bool {
    use crate::lp_data::h_const::{kHighsInf, HighsLogType, ObjSense};
    let mut min_diagonal_value = kHighsInf;
    let mut max_diagonal_value = -kHighsInf;
    let dim = if hessian.is_oracle() { hessian.oracle_.dim_ } else { hessian.dim_ };
    let sense_sign = sense as crate::util::highs_int::HighsInt;
    let mut num_illegal_diagonal_value: crate::util::highs_int::HighsInt = 0;
    for i_col in 0..dim {
        let diagonal_value = sense_sign as f64 * hessian.diag(i_col);
        min_diagonal_value = if diagonal_value < min_diagonal_value { diagonal_value } else { min_diagonal_value };
        max_diagonal_value = if max_diagonal_value < diagonal_value { diagonal_value } else { max_diagonal_value };
        // Diagonal entries signed by sense must be non-negative
        if diagonal_value < 0.0 {
            num_illegal_diagonal_value += 1;
        }
    }
    let _ = max_diagonal_value;
    let certainly_not_positive_semidefinite = num_illegal_diagonal_value > 0;
    if certainly_not_positive_semidefinite {
        use crate::io::highs_io::{c_format_g, highs_log_user};
        if sense == ObjSense::kMinimize {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "Hessian has {} diagonal entries in [{}, 0) so is not positive semidefinite for minimization\n",
                    num_illegal_diagonal_value,
                    c_format_g(min_diagonal_value, 6)
                ),
            );
        } else {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!(
                    "Hessian has {} diagonal entries in (0, {}] so is not negative semidefinite for maximization\n",
                    num_illegal_diagonal_value,
                    c_format_g(-min_diagonal_value, 6)
                ),
            );
        }
    }
    !certainly_not_positive_semidefinite
}

pub fn user_scale_hessian(
    hessian: &mut crate::model::highs_hessian::HighsHessian,
    data: &mut crate::lp_data::h_struct::HighsUserScaleData,
    apply: bool,
) {
    debug_assert!(!hessian.is_oracle());
    if hessian.is_oracle() {
        return;
    }
    data.num_infinite_hessian_values = 0;
    if hessian.dim_ == 0 {
        return;
    }
    let user_objective_scale = data.user_objective_scale;
    let user_bound_scale = data.user_bound_scale;
    if user_objective_scale == 0 && user_bound_scale == 0 {
        return;
    }
    let objective_scale_value = 2.0f64.powi(user_objective_scale as i32);
    let bound_scale_value = 2.0f64.powi(-user_bound_scale as i32);
    for i_el in 0..hessian.start_[hessian.dim_ as usize] as usize {
        let value = hessian.value_[i_el] * objective_scale_value * bound_scale_value;
        if value.abs() > data.infinite_cost {
            data.num_infinite_hessian_values += 1;
        }
        if apply {
            hessian.value_[i_el] = value;
        }
    }
}

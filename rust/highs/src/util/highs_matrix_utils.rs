//! Port of `highs/util/HighsMatrixUtils.cpp`, `highs/util/HighsMatrixUtils.h`.

use std::collections::{HashMap, HashSet};

use crate::io::highs_io::{c_format_g, highs_int_to_plural, highs_log_user, HighsLogOptions};
use crate::lp_data::h_const::{kHighsInf, HighsLogType};
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;

/// `%.2g`
fn g2(v: f64) -> String {
    c_format_g(v, 2)
}

/// `assessMatrix` without a partition
#[allow(clippy::too_many_arguments)]
pub fn assess_matrix(
    log_options: &HighsLogOptions,
    class_name: &str,
    matrix_name: &str,
    vec_dim: HighsInt,
    num_vec: HighsInt,
    matrix_start: &mut Vec<HighsInt>,
    matrix_index: &mut Vec<HighsInt>,
    matrix_value: &mut Vec<f64>,
    small_matrix_value: f64,
    large_matrix_value: f64,
    sum_duplicates: bool,
    col_names: Option<&[String]>,
    row_names: Option<&[String]>,
) -> HighsStatus {
    let mut matrix_p_end: Vec<HighsInt> = Vec::new();
    assess_matrix_partitioned(
        log_options,
        class_name,
        matrix_name,
        vec_dim,
        num_vec,
        false,
        matrix_start,
        &mut matrix_p_end,
        matrix_index,
        matrix_value,
        small_matrix_value,
        large_matrix_value,
        sum_duplicates,
        col_names,
        row_names,
    )
}

/// `assessMatrix` with a partition. The hash set and map are only looked
/// up, inserted into and cleared, so std collections give the same result.
#[allow(clippy::too_many_arguments)]
pub fn assess_matrix_partitioned(
    log_options: &HighsLogOptions,
    class_name: &str,
    matrix_name: &str,
    vec_dim: HighsInt,
    num_vec: HighsInt,
    partitioned: bool,
    matrix_start: &mut Vec<HighsInt>,
    matrix_p_end: &mut Vec<HighsInt>,
    matrix_index: &mut Vec<HighsInt>,
    matrix_value: &mut Vec<f64>,
    small_matrix_value: f64,
    large_matrix_value: f64,
    sum_duplicates: bool,
    col_names: Option<&[String]>,
    row_names: Option<&[String]>,
) -> HighsStatus {
    if partitioned {
        debug_assert!(small_matrix_value == 0.0);
        debug_assert!(large_matrix_value == kHighsInf);
        debug_assert!(!sum_duplicates);
    }
    if !legal_matrix_dimensions(
        log_options,
        class_name,
        matrix_name,
        num_vec,
        partitioned,
        matrix_start,
        matrix_p_end,
        matrix_index,
        matrix_value,
    ) {
        return HighsStatus::kError;
    }
    if (vec_dim == 0 || num_vec == 0) && matrix_start.len() > 1 && !matrix_index.is_empty() && !matrix_value.is_empty()
    {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!(
                "{} {} number of vectors ({}) and vector dimension ({}) with (start, index, value) sizes of ({}, {}, {})\n",
                class_name,
                matrix_name,
                vec_dim,
                num_vec,
                matrix_start.len(),
                matrix_index.len(),
                matrix_value.len()
            ),
        );
        highs_log_user(
            log_options,
            HighsLogType::kError,
            "   Suggests that the number of vectors and/or vector dimension have not been set\n",
        );
        return HighsStatus::kError;
    }
    // The C++ caller passes vector::data(), null for an unnamed LP.
    let possible_col_name = |ix: HighsInt| -> String {
        match col_names.and_then(|n| n.get(ix as usize)) {
            Some(name) => format!(" (col {})", name),
            None => String::new(),
        }
    };
    let possible_row_name = |component: HighsInt| -> String {
        match row_names.and_then(|n| n.get(component as usize)) {
            Some(name) => format!(" (row {})", name),
            None => String::new(),
        }
    };
    let mut error_found = false;
    let mut warning_found = false;

    let num_nz = matrix_start[num_vec as usize];
    if matrix_start[0] != 0 {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!(
                "{} {} matrix start vector begins with {} rather than 0\n",
                class_name, matrix_name, matrix_start[0]
            ),
        );
        return HighsStatus::kError;
    }
    let mut previous_start = matrix_start[0];
    let mut this_start = matrix_start[0];
    let mut this_p_end: HighsInt = 0;
    for ix in 0..num_vec {
        this_start = matrix_start[ix as usize];
        if this_start < previous_start {
            highs_log_user(
                log_options,
                HighsLogType::kError,
                &format!(
                    "{} {} matrix packed vector {} has illegal start of {} < {} = previous start\n",
                    class_name, matrix_name, ix, this_start, previous_start
                ),
            );
            return HighsStatus::kError;
        }
        if partitioned {
            this_p_end = matrix_p_end[ix as usize];
            if this_p_end < this_start {
                highs_log_user(
                    log_options,
                    HighsLogType::kError,
                    &format!(
                        "{} {} matrix packed vector {} has illegal partition end of {} < {} =  start\n",
                        class_name, matrix_name, ix, this_p_end, this_start
                    ),
                );
                return HighsStatus::kError;
            }
        }
        previous_start = this_start;
    }
    if this_start > num_nz {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!(
                "{} {} matrix packed vector {} has illegal start of {} > {} = number of nonzeros\n",
                class_name, matrix_name, num_vec, this_start, num_nz
            ),
        );
        return HighsStatus::kError;
    }
    if partitioned && this_p_end > num_nz {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!(
                "{} {} matrix packed vector {} has illegal partition end of {} > {} = number of nonzeros\n",
                class_name, matrix_name, num_vec, this_p_end, num_nz
            ),
        );
        return HighsStatus::kError;
    }

    let mut new_num_nz: HighsInt = 0;
    let mut num_small_value: HighsInt = 0;
    let mut max_small_value = 0.0f64;
    let mut min_small_value = kHighsInf;
    let mut num_large_value: HighsInt = 0;
    let mut max_large_value = 0.0f64;
    let mut min_large_value = kHighsInf;
    let mut num_duplicate: HighsInt = 0;
    let illegal_el: HighsInt = -1;
    let use_highs_hash = !sum_duplicates;
    let mut highs_hash: HashSet<HighsInt> = HashSet::new();
    let mut index_el_map: HashMap<HighsInt, HighsInt> = HashMap::new();

    let mut ok_matrix_value_magnitude = |value: f64,
                                         num_small_value: &mut HighsInt,
                                         num_large_value: &mut HighsInt|
     -> bool {
        let abs_value = value.abs();
        if abs_value >= large_matrix_value {
            if max_large_value < abs_value {
                max_large_value = abs_value;
            }
            if min_large_value > abs_value {
                min_large_value = abs_value;
            }
            *num_large_value += 1;
            return false;
        }
        if abs_value <= small_matrix_value {
            if max_small_value < abs_value {
                max_small_value = abs_value;
            }
            if min_small_value > abs_value {
                min_small_value = abs_value;
            }
            *num_small_value += 1;
            return false;
        }
        true
    };

    for ix in 0..num_vec {
        let mut from_el = matrix_start[ix as usize];
        let mut to_el = matrix_start[ix as usize + 1];
        matrix_start[ix as usize] = new_num_nz;
        for el in from_el..to_el {
            let component = matrix_index[el as usize];
            if component < 0 {
                highs_log_user(
                    log_options,
                    HighsLogType::kError,
                    &format!(
                        "{} {} matrix packed vector {}{}, entry {}, is illegal index {}\n",
                        class_name,
                        matrix_name,
                        ix,
                        possible_col_name(ix),
                        el,
                        component
                    ),
                );
                return HighsStatus::kError;
            }
            if component >= vec_dim {
                highs_log_user(
                    log_options,
                    HighsLogType::kError,
                    &format!(
                        "{} {} matrix packed vector {}{}, entry {}, is illegal index {:12} >= {} = vector dimension\n",
                        class_name,
                        matrix_name,
                        ix,
                        possible_col_name(ix),
                        el,
                        component,
                        vec_dim
                    ),
                );
                return HighsStatus::kError;
            }
            if !sum_duplicates
                && !ok_matrix_value_magnitude(matrix_value[el as usize], &mut num_small_value, &mut num_large_value)
            {
                continue;
            }
            let mut previous_el = illegal_el;
            let found = if use_highs_hash {
                highs_hash.contains(&component)
            } else {
                match index_el_map.get(&component) {
                    Some(&p) => {
                        previous_el = p;
                        true
                    }
                    None => false,
                }
            };
            if found {
                if sum_duplicates {
                    num_duplicate += 1;
                    debug_assert!(previous_el != illegal_el);
                    matrix_value[previous_el as usize] += matrix_value[el as usize];
                    continue;
                }
                highs_log_user(
                    log_options,
                    HighsLogType::kError,
                    &format!(
                        "{} {} matrix packed vector {}{}, has duplicate entries for index {}{}\n",
                        class_name,
                        matrix_name,
                        ix,
                        possible_col_name(ix),
                        component,
                        possible_row_name(component)
                    ),
                );
                return HighsStatus::kError;
            }
            if use_highs_hash {
                highs_hash.insert(component);
            } else {
                index_el_map.entry(component).or_insert(new_num_nz);
            }
            matrix_index[new_num_nz as usize] = matrix_index[el as usize];
            matrix_value[new_num_nz as usize] = matrix_value[el as usize];
            new_num_nz += 1;
        }
        if sum_duplicates {
            from_el = matrix_start[ix as usize];
            to_el = new_num_nz;
            new_num_nz = matrix_start[ix as usize];
            for el in from_el..to_el {
                if !ok_matrix_value_magnitude(matrix_value[el as usize], &mut num_small_value, &mut num_large_value) {
                    continue;
                }
                matrix_index[new_num_nz as usize] = matrix_index[el as usize];
                matrix_value[new_num_nz as usize] = matrix_value[el as usize];
                new_num_nz += 1;
            }
        }
        if use_highs_hash {
            highs_hash.clear();
        } else {
            index_el_map.clear();
        }
    }
    if num_duplicate != 0 {
        highs_log_user(
            log_options,
            HighsLogType::kInfo,
            &format!(
                "{} {} matrix contains {} duplicate entr{}: summed\n",
                class_name,
                matrix_name,
                num_duplicate,
                highs_int_to_plural(num_duplicate, true)
            ),
        );
    }
    if num_large_value != 0 {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!(
                "{} {} matrix contains {} |value| in [{}, {}] at/above tolerance of {}\n",
                class_name,
                matrix_name,
                num_large_value,
                g2(min_large_value),
                g2(max_large_value),
                c_format_g(large_matrix_value, 6)
            ),
        );
        error_found = true;
    }
    if max_small_value > 0.0 {
        debug_assert!(num_small_value > 0);
        highs_log_user(
            log_options,
            HighsLogType::kWarning,
            &format!(
                "{} {} matrix contains {} |value| in [{}, {}] at/below tolerance of {}: ignored\n",
                class_name,
                matrix_name,
                num_small_value,
                g2(min_small_value),
                g2(max_small_value),
                c_format_g(small_matrix_value, 6)
            ),
        );
        warning_found = true;
    }
    if partitioned && num_nz > new_num_nz {
        let loss = num_nz - new_num_nz;
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!(
                "Partitioned matrix with {} entries has lost {} entr{}\n",
                num_nz,
                loss,
                highs_int_to_plural(loss, true)
            ),
        );
        error_found = true;
    }
    if num_nz < new_num_nz {
        let gain = new_num_nz - num_nz;
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!(
                "Matrix with {} entries has gained {} entr{}\n",
                num_nz,
                gain,
                highs_int_to_plural(gain, true)
            ),
        );
        error_found = true;
    }
    matrix_start[num_vec as usize] = new_num_nz;
    let mut log_trimming = |trimmed: HighsInt, name: &str| {
        debug_assert!(trimmed > 0);
        highs_log_user(
            log_options,
            HighsLogType::kWarning,
            &format!(
                "Trimmed {} excess entr{} from {} {} data member {}\n",
                trimmed,
                highs_int_to_plural(trimmed, true),
                matrix_name,
                class_name,
                name
            ),
        );
        warning_found = true;
    };
    let trimmed = matrix_start.len() as HighsInt - num_vec - 1;
    if trimmed != 0 {
        matrix_start.truncate(num_vec as usize + 1);
        log_trimming(trimmed, "start_");
    }
    let trimmed = matrix_index.len() as HighsInt - num_nz;
    if trimmed != 0 {
        log_trimming(trimmed, "index_");
    }
    matrix_index.resize(new_num_nz as usize, 0);
    let trimmed = matrix_value.len() as HighsInt - num_nz;
    if trimmed != 0 {
        log_trimming(trimmed, "value_");
    }
    matrix_value.resize(new_num_nz as usize, 0.0);
    if error_found {
        HighsStatus::kError
    } else if warning_found {
        HighsStatus::kWarning
    } else {
        HighsStatus::kOk
    }
}

/// `legalMatrixDimensions`
#[allow(clippy::too_many_arguments)]
pub fn legal_matrix_dimensions(
    log_options: &HighsLogOptions,
    class_name: &str,
    matrix_name: &str,
    num_vec: HighsInt,
    partitioned: bool,
    start: &[HighsInt],
    p_end: &[HighsInt],
    index: &[HighsInt],
    value: &[f64],
) -> bool {
    let mut ok = true;
    let legal_num_vec = num_vec >= 0;
    if !legal_num_vec {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!(
                "Matrix dimension validation for {} {} fails on number of vectors = {} < 0\n",
                class_name, matrix_name, num_vec
            ),
        );
    }
    ok = legal_num_vec && ok;
    let legal_start_size = start.len() as HighsInt >= num_vec + 1;
    if !legal_start_size {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!(
                "Matrix dimension validation for {} {} fails on start size = {} < {} = num vectors + 1\n",
                class_name,
                matrix_name,
                start.len(),
                num_vec + 1
            ),
        );
    }
    ok = legal_start_size && ok;
    if partitioned {
        let legal_p_end_size = p_end.len() as HighsInt >= num_vec;
        if !legal_p_end_size {
            highs_log_user(
                log_options,
                HighsLogType::kError,
                &format!(
                    "Matrix dimension validation for {} {} fails on p_end size = {} < {} = num vectors\n",
                    class_name,
                    matrix_name,
                    p_end.len(),
                    num_vec + 1
                ),
            );
        }
        ok = p_end.len() as HighsInt >= num_vec && ok;
    }
    let num_nz = if legal_start_size { start[num_vec as usize] } else { 0 };
    if num_nz >= 0 {
        let legal_index_size = index.len() as HighsInt >= num_nz;
        if !legal_index_size {
            highs_log_user(
                log_options,
                HighsLogType::kError,
                &format!(
                    "Matrix dimension validation for {} {} fails on index size = {} < {} = number of nonzeros\n",
                    class_name,
                    matrix_name,
                    index.len(),
                    num_nz
                ),
            );
        }
        ok = legal_index_size && ok;
        let legal_value_size = value.len() as HighsInt >= num_nz;
        if !legal_value_size {
            highs_log_user(
                log_options,
                HighsLogType::kError,
                &format!(
                    "Matrix dimension validation for {} {} fails on value size = {} < {} = number of nonzeros\n",
                    class_name,
                    matrix_name,
                    value.len(),
                    num_nz
                ),
            );
        }
        ok = legal_value_size && ok;
    } else {
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!(
                "Matrix dimension validation for {} {} fails on number of nonzeros = {} < 0\n",
                class_name, matrix_name, num_nz
            ),
        );
        ok = false;
    }
    ok
}

/// `trimMatrixDimensions`
#[allow(clippy::too_many_arguments)]
pub fn trim_matrix_dimensions(
    log_options: &HighsLogOptions,
    class_name: &str,
    matrix_name: &str,
    num_vec: HighsInt,
    partitioned: bool,
    start: &mut Vec<HighsInt>,
    p_end: &mut Vec<HighsInt>,
    index: &mut Vec<HighsInt>,
    value: &mut Vec<f64>,
) -> HighsStatus {
    debug_assert!(num_vec >= 0);
    debug_assert!(start.len() >= num_vec as usize + 1);
    let mut status = HighsStatus::kOk;
    let mut log_trimming = |trimmed: HighsInt, name: &str| {
        debug_assert!(trimmed > 0);
        highs_log_user(
            log_options,
            HighsLogType::kWarning,
            &format!(
                "Trimmed {} excess entr{} from {} {} data member {}\n",
                trimmed,
                highs_int_to_plural(trimmed, true),
                matrix_name,
                class_name,
                name
            ),
        );
        status = HighsStatus::kWarning;
    };
    let trimmed = start.len() as HighsInt - num_vec - 1;
    if trimmed != 0 {
        start.truncate(num_vec as usize + 1);
        log_trimming(trimmed, "start_");
    }
    let num_nz = start[num_vec as usize];
    debug_assert!(num_nz >= 0);
    if partitioned {
        let trimmed = p_end.len() as HighsInt - num_vec;
        if trimmed != 0 {
            p_end.resize(num_vec as usize, 0);
            log_trimming(trimmed, "p_end_");
        }
    }
    let trimmed = index.len() as HighsInt - num_nz;
    if trimmed != 0 {
        index.resize(num_nz as usize, 0);
        log_trimming(trimmed, "index_");
    }
    let trimmed = value.len() as HighsInt - num_nz;
    if trimmed != 0 {
        value.resize(num_nz as usize, 0.0);
        log_trimming(trimmed, "value_");
    }
    status
}

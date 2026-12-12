//! Port of `highs/util/HighsUtils.cpp`, `highs/util/HighsUtils.h`.

use crate::util::highs_int::HighsInt;

#[derive(Clone, Debug)]
pub struct HighsIndexCollection {
    pub dimension_: HighsInt,
    pub is_interval_: bool,
    pub from_: HighsInt,
    pub to_: HighsInt,
    pub is_set_: bool,
    pub set_num_entries_: HighsInt,
    pub set_: Vec<HighsInt>,
    pub is_mask_: bool,
    pub mask_: Vec<HighsInt>,
}

impl Default for HighsIndexCollection {
    fn default() -> Self {
        HighsIndexCollection {
            dimension_: -1,
            is_interval_: false,
            from_: -1,
            to_: -2,
            is_set_: false,
            set_num_entries_: -1,
            set_: Vec::new(),
            is_mask_: false,
            mask_: Vec::new(),
        }
    }
}

use crate::io::highs_io::HighsLogOptions;
use crate::lp_data::h_const::kHighsInf;
use crate::util::highs_c_double::{std_frexp, std_ldexp};
use crate::util::highs_sort::increasing_set_ok;

/// `enum DoubleStatus`
pub type DoubleStatus = HighsInt;
pub const kDoubleStatusFinite: DoubleStatus = 0;
pub const kDoubleStatusInfinite: DoubleStatus = 1;
pub const kDoubleStatusNan: DoubleStatus = 2;
pub const kDoubleStatusIllegal: DoubleStatus = 3;

pub const kIndexCollectionCreateOk: HighsInt = 0;
pub const kIndexCollectionCreateIllegalInterval: HighsInt = 1;
pub const kIndexCollectionCreateIllegalSetSize: HighsInt = 1;
pub const kIndexCollectionCreateIllegalSetDimension: HighsInt = 2;
pub const kIndexCollectionCreateIllegalSetOrder: HighsInt = 3;
pub const kIndexCollectionCreateIllegalMaskSize: HighsInt = 1;

/// `create(index_collection, from_col, to_col, dimension)`
pub fn create_by_range(index_collection: &mut HighsIndexCollection, from_col: HighsInt, to_col: HighsInt, dimension: HighsInt) -> HighsInt {
    if from_col < 0 {
        return kIndexCollectionCreateIllegalInterval;
    }
    if to_col >= dimension {
        return kIndexCollectionCreateIllegalInterval;
    }
    index_collection.dimension_ = dimension;
    index_collection.is_interval_ = true;
    index_collection.from_ = from_col;
    index_collection.to_ = to_col;
    kIndexCollectionCreateOk
}

/// `create(index_collection, num_set_entries, set, dimension)`: the set must be
/// strictly increasing
pub fn create_by_set(index_collection: &mut HighsIndexCollection, num_set_entries: HighsInt, set: &[HighsInt], dimension: HighsInt) -> HighsInt {
    if num_set_entries < 0 {
        return kIndexCollectionCreateIllegalSetSize;
    }
    if dimension < 0 {
        return kIndexCollectionCreateIllegalSetDimension;
    }
    index_collection.dimension_ = dimension;
    index_collection.is_set_ = true;
    index_collection.set_ = set[..num_set_entries as usize].to_vec();
    index_collection.set_num_entries_ = num_set_entries;
    if !increasing_set_ok(&index_collection.set_, 1, 0, true) {
        return kIndexCollectionCreateIllegalSetOrder;
    }
    for ix in 0..num_set_entries {
        let s = set[ix as usize];
        if s < 0 || s >= dimension {
            return -(ix + 1);
        }
    }
    kIndexCollectionCreateOk
}

/// `create(index_collection, mask, dimension)`
pub fn create_by_mask(index_collection: &mut HighsIndexCollection, mask: &[HighsInt], dimension: HighsInt) -> HighsInt {
    if dimension < 0 {
        return kIndexCollectionCreateIllegalMaskSize;
    }
    index_collection.dimension_ = dimension;
    index_collection.is_mask_ = true;
    index_collection.mask_ = mask[..dimension as usize].to_vec();
    kIndexCollectionCreateOk
}

pub fn highs_sparse_transpose(
    num_row: HighsInt,
    num_col: HighsInt,
    a_start: &[HighsInt],
    a_index: &[HighsInt],
    a_value: &[f64],
    ar_start: &mut Vec<HighsInt>,
    ar_index: &mut Vec<HighsInt>,
    ar_value: &mut Vec<f64>,
) {
    let mut iwork = vec![0 as HighsInt; num_row as usize];
    ar_start.resize((num_row + 1) as usize, 0);
    let a_count_x = a_start[num_col as usize] as usize;
    ar_index.resize(a_count_x, 0);
    ar_value.resize(a_count_x, 0.0);
    for k in 0..a_count_x {
        debug_assert!(a_index[k] < num_row);
        iwork[a_index[k] as usize] += 1;
    }
    for i in 1..=num_row as usize {
        ar_start[i] = ar_start[i - 1] + iwork[i - 1];
    }
    for i in 0..num_row as usize {
        iwork[i] = ar_start[i];
    }
    for i_col in 0..num_col as usize {
        for k in a_start[i_col] as usize..a_start[i_col + 1] as usize {
            let i_row = a_index[k] as usize;
            let i_put = iwork[i_row] as usize;
            iwork[i_row] += 1;
            ar_index[i_put] = i_col as HighsInt;
            ar_value[i_put] = a_value[k];
        }
    }
}

pub fn ok(index_collection: &HighsIndexCollection) -> bool {
    let ic = index_collection;
    if ic.is_interval_ {
        if ic.is_set_ {
            println!("Index collection is both interval and set");
            return false;
        }
        if ic.is_mask_ {
            println!("Index collection is both interval and mask");
            return false;
        }
        if ic.from_ < 0 {
            println!("Index interval lower limit is {} < 0", ic.from_);
            return false;
        }
        if ic.to_ > ic.dimension_ - 1 {
            println!("Index interval upper limit is {} > {}", ic.to_, ic.dimension_ - 1);
            return false;
        }
    } else if ic.is_set_ {
        if ic.is_mask_ {
            println!("Index collection is both set and mask");
            return false;
        }
        if ic.set_.is_empty() {
            println!("Index set is NULL");
            return false;
        }
        let set = &ic.set_;
        let entry_upper = ic.dimension_ - 1;
        let mut prev_set_entry: HighsInt = -1;
        for k in 0..ic.set_num_entries_ as usize {
            if set[k] < 0 || set[k] > entry_upper {
                println!("Index set entry set[{}] = {} is out of bounds [0, {}]", k, set[k], entry_upper);
                return false;
            }
            if set[k] <= prev_set_entry {
                println!(
                    "Index set entry set[{}] = {} is not greater than previous entry {}",
                    k, set[k], prev_set_entry
                );
                return false;
            }
            prev_set_entry = set[k];
        }
        debug_assert!(increasing_set_ok(set, 0, entry_upper, true));
    } else if ic.is_mask_ {
        if ic.mask_.is_empty() {
            println!("Index mask is NULL");
            return false;
        }
    } else {
        println!("Undefined index collection");
        return false;
    }
    true
}

pub fn limits(index_collection: &HighsIndexCollection, from_k: &mut HighsInt, to_k: &mut HighsInt) {
    let ic = index_collection;
    if ic.is_interval_ {
        *from_k = ic.from_;
        *to_k = ic.to_;
    } else if ic.is_set_ {
        *from_k = 0;
        *to_k = ic.set_num_entries_ - 1;
    } else if ic.is_mask_ {
        *from_k = 0;
        *to_k = ic.dimension_ - 1;
    } else {
        debug_assert!(false);
    }
}

pub fn update_out_in_index(
    index_collection: &HighsIndexCollection,
    out_from_ix: &mut HighsInt,
    out_to_ix: &mut HighsInt,
    in_from_ix: &mut HighsInt,
    in_to_ix: &mut HighsInt,
    current_set_entry: &mut HighsInt,
) {
    let ic = index_collection;
    if ic.is_interval_ {
        *out_from_ix = ic.from_;
        *out_to_ix = ic.to_;
        *in_from_ix = ic.to_ + 1;
        *in_to_ix = ic.dimension_ - 1;
    } else if ic.is_set_ {
        *out_from_ix = ic.set_[*current_set_entry as usize];
        *out_to_ix = *out_from_ix;
        *current_set_entry += 1;
        let current_set_entry0 = *current_set_entry;
        for set_entry in current_set_entry0..ic.set_num_entries_ {
            let ix = ic.set_[set_entry as usize];
            if ix > *out_to_ix + 1 {
                break;
            }
            *out_to_ix = ic.set_[*current_set_entry as usize];
            *current_set_entry += 1;
        }
        *in_from_ix = *out_to_ix + 1;
        if *current_set_entry < ic.set_num_entries_ {
            *in_to_ix = ic.set_[*current_set_entry as usize] - 1;
        } else {
            *in_to_ix = ic.dimension_ - 1;
        }
    } else {
        *out_from_ix = *in_to_ix + 1;
        *out_to_ix = ic.dimension_ - 1;
        for ix in (*in_to_ix + 1)..ic.dimension_ {
            if ic.mask_[ix as usize] == 0 {
                *out_to_ix = ix - 1;
                break;
            }
        }
        *in_from_ix = *out_to_ix + 1;
        *in_to_ix = ic.dimension_ - 1;
        for ix in (*out_to_ix + 1)..ic.dimension_ {
            if ic.mask_[ix as usize] != 0 {
                *in_to_ix = ix - 1;
                break;
            }
        }
    }
}

pub fn data_size(index_collection: &HighsIndexCollection) -> HighsInt {
    let ic = index_collection;
    if ic.is_set_ {
        ic.set_num_entries_
    } else if ic.is_interval_ {
        ic.to_ - ic.from_ + 1
    } else {
        ic.dimension_
    }
}

pub fn get_norm2(values: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &v in values {
        sum += v * v;
    }
    sum
}

pub fn highs_is_infinity(val: f64) -> bool {
    val >= kHighsInf
}

pub fn highs_relative_difference(v0: f64, v1: f64) -> f64 {
    (v0 - v1).abs() / v0.max(v1.max(1.0))
}

#[test]
fn vector_analysis_matches_cpp_dev_log() {
    use std::sync::{Arc, Mutex};
    let output = Arc::new(Mutex::new(String::new()));
    let sink = output.clone();
    let options = HighsLogOptions {
        output_flag: true,
        log_dev_level: 1,
        user_callback_active: true,
        user_callback: Some(Arc::new(move |_, s, _| sink.lock().unwrap().push_str(s))),
        ..Default::default()
    };
    let log = Some(&options);
    analyse_vector_values(log, "empty", 0, &[], true, "");
    let delta = [0., -0.02, 0.5, -1., 10., 1000., 1e23, -kHighsInf, kHighsInf];
    analyse_vector_values(log, "Delta duals", 9, &delta, false, "");
    analyse_vector_values(log, "v", 4, &[2., -1., 1., 2.], true, "demo");
    analyse_vector_values_int(log, "i", 4, &[3, -2, 0, 3], "");
    // Recorded from both overloads of HighsUtils.cpp, including the repeated
    // message and literal double percent sign in the nonzero summary.
    assert_eq!(*output.lock().unwrap(), "Delta duals of dimension 9Delta duals with 8 nonzeros (88%%): values in [0.02, inf]
           1 values are -Inf
           1 values are +Inf
           1 values satisfy 10^( 20) <= v < Inf
           1 values satisfy 10^(  2) <= v < 10^(  3)
           1 values satisfy 10^(  0) <= v < 10^(  1)
           2 values satisfy 10^( -1) <= v < 10^(  0)
           1 values satisfy 10^( -2) <= v < 10^( -1)
           1 values are zero
v of dimension 4: values in [1, 2]
           4 values satisfy 10^( -1) <= v < 10^(  0)
           Value distribution:
            Value        Count
                1            1 ( 25%)
               -1            1 ( 25%)
                2            2 ( 50%)
grep_value_distrib,demo,3,,1,-1,2
i of dimension 4 with 3 nonzeros ( 75%) in [-2, 3]
           Value distribution:
            Value        Count
               -2            1 ( 25%)
                0            1 ( 25%)
                3            2 ( 50%)
");
}

fn count_value<T: PartialEq>(values: &mut Vec<(T, HighsInt)>, v: T, excess: &mut bool) {
    if let Some((_, count)) = values.iter_mut().find(|(value, _)| *value == v) {
        *count += 1;
    } else if values.len() < 10 {
        values.push((v, 1));
    } else {
        *excess = true;
    }
}

fn report_values<T: Copy>(
    log: impl Fn(&str),
    dim: HighsInt,
    values: &[(T, HighsInt)],
    excess: bool,
    format_value: impl Fn(T) -> String,
) {
    log("           Value distribution:");
    if excess {
        log(&format!(" More than {} different values", values.len()));
    }
    log("\n            Value        Count\n");
    for &(v, count) in values {
        if count == 0 { continue; }
        let pct = (100.0 * count as f64 / dim as f64 + 0.5) as HighsInt;
        log(&format!("     {:>12} {count:12} ({pct:3}%)\n", format_value(v)));
    }
}

/// `analyseVectorValues` for doubles, including the C++ log-bin labels.
pub fn analyse_vector_values(
    log_options: Option<&HighsLogOptions>,
    message: &str,
    vec_dim: HighsInt,
    vec: &[f64],
    analyse_value_list: bool,
    model_name: &str,
) {
    use crate::io::highs_io::{c_format_g, highs_report_dev_info};
    debug_assert!(vec_dim as usize == vec.len());
    if vec_dim == 0 { return; }
    let log = |line: &str| highs_report_dev_info(log_options, line);
    let (mut nz, mut pos_inf, mut neg_inf) = (0, 0, 0);
    let mut bins = [0; 41];
    let mut values = vec![(1., 0), (-1., 0)];
    let mut excess = false;
    let (mut min_abs, mut max_abs) = (kHighsInf, 0.0_f64);
    for &v in &vec[..vec_dim as usize] {
        let a = v.abs();
        if a != 0.0 {
            if !(min_abs < a) { min_abs = a; }
            if !(max_abs > a) { max_abs = a; }
        }
        if a > 0.0 {
            nz += 1;
            if highs_is_infinity(-v) {
                neg_inf += 1;
            } else if highs_is_infinity(v) {
                pos_inf += 1;
            } else {
                // C++ truncates towards zero, rather than flooring the logarithm.
                let exponent = match a {
                    1.0 => 0,
                    10.0 => 1,
                    100.0 => 2,
                    1000.0 => 3,
                    _ => (a.ln() / 10.0_f64.ln()) as HighsInt,
                };
                bins[(20 + exponent.clamp(-20, 20)) as usize] += 1;
            }
        }
        if analyse_value_list { count_value(&mut values, v, &mut excess); }
    }
    if nz == 0 { min_abs = 0.; }
    let mut heading = format!("{message} of dimension {vec_dim}");
    if nz < vec_dim {
        let pct = (100.0 * nz as f64 / vec_dim as f64) as HighsInt;
        heading.push_str(&format!("{message} with {nz} nonzeros ({pct}%%)"));
    }
    log(&format!("{heading}: values in [{}, {}]\n", c_format_g(min_abs, 2), c_format_g(max_abs, 2)));
    if neg_inf > 0 { log(&format!("{neg_inf:12} values are -Inf\n")); }
    if pos_inf > 0 { log(&format!("{pos_inf:12} values are +Inf\n")); }
    if bins[40] > 0 { log(&format!("{:12} values satisfy 10^( 20) <= v < Inf\n", bins[40])); }
    for k in (-20..20).rev() {
        let count = bins[(20 + k) as usize];
        if count > 0 {
            log(&format!("{count:12} values satisfy 10^({:3}) <= v < 10^({k:3})\n", k - 1));
        }
    }
    if nz < vec_dim { log(&format!("{:12} values are zero\n", vec_dim - nz)); }
    if analyse_value_list {
        report_values(log, vec_dim, &values, excess, |v| c_format_g(v, 6));
        log(&format!("grep_value_distrib,{model_name},{}", values.len()));
        log(",");
        if excess { log("!"); }
        for (v, _) in values { log(&format!(",{}", c_format_g(v, 6))); }
        log("\n");
    }
}

/// `analyseVectorValues` for integers reports the first ten distinct values in sorted order.
pub fn analyse_vector_values_int(
    log_options: Option<&HighsLogOptions>,
    message: &str,
    vec_dim: HighsInt,
    vec: &[HighsInt],
    _model_name: &str,
) {
    if vec_dim == 0 { return; }
    let log = |line: &str| crate::io::highs_io::highs_report_dev_info(log_options, line);
    let mut values = Vec::new();
    let mut excess = false;
    let (mut min, mut max, mut nz) = (crate::lp_data::h_const::kHighsIInf, 0, 0_i32);
    for &v in &vec[..vec_dim as usize] {
        min = min.min(v);
        max = max.max(v);
        if v != 0 { nz += 1; }
        count_value(&mut values, v, &mut excess);
    }
    crate::util::std_algo::sort(&mut values);
    let pct = nz.wrapping_mul(100) / vec_dim;
    log(&format!("{message} of dimension {vec_dim} with {nz} nonzeros ({pct:3}%) in [{min}, {max}]\n"));
    report_values(log, vec_dim, &values, excess, |v| v.to_string());
}

#[derive(Clone, Debug, Default)]
pub struct HighsValueDistribution {
    pub distribution_name_: String,
    pub value_name_: String,
    pub num_count_: HighsInt,
    pub num_zero_: HighsInt,
    pub num_one_: HighsInt,
    pub min_value_: f64,
    pub max_value_: f64,
    pub limit_: Vec<f64>,
    pub count_: Vec<HighsInt>,
    pub sum_count_: HighsInt,
}

pub fn initialise_value_distribution(
    distribution_name: &str, value_name: &str, min: f64, max: f64, base: f64, d: &mut HighsValueDistribution,
) -> bool {
    debug_assert!(min > 0.0 && max > 0.0 && base > 1.0);
    d.distribution_name_ = distribution_name.into();
    d.value_name_ = value_name.into();
    if min <= 0.0 || max < min || (min != max && base <= 0.0) {
        return false;
    }
    let n = if min == max { 1 } else { ((max / min).ln() / base.ln() + 1.0) as usize };
    d.count_ = vec![0; n + 1];
    d.limit_ = vec![min; n];
    for i in 1..n {
        d.limit_[i] = base * d.limit_[i - 1];
    }
    d.num_count_ = n as HighsInt;
    d.num_zero_ = 0;
    d.num_one_ = 0;
    d.min_value_ = crate::lp_data::h_const::kHighsInf;
    d.max_value_ = 0.0;
    d.sum_count_ = 0;
    true
}

pub fn update_value_distribution(value: f64, d: &mut HighsValueDistribution) -> bool {
    if d.num_count_ < 0 {
        return false;
    }
    d.sum_count_ += 1;
    let v = value.abs();
    d.min_value_ = if d.min_value_ < v { d.min_value_ } else { v };
    d.max_value_ = if v < d.max_value_ { d.max_value_ } else { v };
    if v == 0.0 {
        d.num_zero_ += 1;
    } else if v == 1.0 {
        d.num_one_ += 1;
    } else {
        let i = d.limit_.iter().position(|&limit| v < limit).unwrap_or(d.num_count_ as usize);
        d.count_[i] += 1;
    }
    true
}

#[derive(Clone, Debug, Default)]
pub struct HighsScatterData {
    pub max_num_point_: HighsInt,
    pub num_point_: HighsInt,
    pub last_point_: HighsInt,
    pub value0_: Vec<f64>,
    pub value1_: Vec<f64>,
    pub have_regression_coeff_: bool,
    pub linear_coeff0_: f64,
    pub linear_coeff1_: f64,
    pub linear_regression_error_: f64,
    pub log_coeff0_: f64,
    pub log_coeff1_: f64,
    pub log_regression_error_: f64,
    pub num_error_comparison_: HighsInt,
    pub num_awful_linear_: HighsInt,
    pub num_awful_log_: HighsInt,
    pub num_bad_linear_: HighsInt,
    pub num_bad_log_: HighsInt,
    pub num_fair_linear_: HighsInt,
    pub num_fair_log_: HighsInt,
    pub num_better_linear_: HighsInt,
    pub num_better_log_: HighsInt,
}

pub fn initialise_scatter_data(max_num_point: HighsInt, d: &mut HighsScatterData) -> bool {
    if max_num_point < 1 {
        return false;
    }
    d.max_num_point_ = max_num_point;
    d.num_point_ = 0;
    d.last_point_ = -1;
    d.value0_.resize(max_num_point as usize, 0.0);
    d.value1_.resize(max_num_point as usize, 0.0);
    d.have_regression_coeff_ = false;
    d.num_error_comparison_ = 0;
    d.num_awful_linear_ = 0;
    d.num_awful_log_ = 0;
    d.num_bad_linear_ = 0;
    d.num_bad_log_ = 0;
    d.num_fair_linear_ = 0;
    d.num_fair_log_ = 0;
    d.num_better_linear_ = 0;
    d.num_better_log_ = 0;
    true
}

pub fn update_scatter_data(value0: f64, value1: f64, d: &mut HighsScatterData) -> bool {
    if value0 <= 0.0 || value1 <= 0.0 {
        return false;
    }
    d.num_point_ += 1;
    d.last_point_ += 1;
    if d.last_point_ == d.max_num_point_ {
        d.last_point_ = 0;
    }
    d.value0_[d.last_point_ as usize] = value0;
    d.value1_[d.last_point_ as usize] = value1;
    true
}

pub fn regress_scatter_data(d: &mut HighsScatterData) -> bool {
    if d.num_point_ < 5 {
        return true;
    }
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    let (mut lx, mut ly, mut lxx, mut lxy) = (0.0, 0.0, 0.0, 0.0);
    let n = d.num_point_.min(d.max_num_point_) as usize;
    let last = d.last_point_ as usize;
    // The C++ sums the newest point first, then wraps around the buffer.
    for i in (last..n).chain(0..last) {
        let x = d.value0_[i];
        let y = d.value1_[i];
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
        let log_x = x.ln();
        let log_y = y.ln();
        lx += log_x;
        ly += log_y;
        lxx += log_x * log_x;
        lxy += log_x * log_y;
    }
    let n = n as f64;
    let det = n * sxx - sx * sx;
    if det.abs() < 1e-8 {
        return true;
    }
    d.linear_coeff0_ = (sxx * sy - sx * sxy) / det;
    d.linear_coeff1_ = (-sx * sy + n * sxy) / det;
    let det = n * lxx - lx * lx;
    if det.abs() < 1e-8 {
        return true;
    }
    d.log_coeff0_ = ((lxx * ly - lx * lxy) / det).exp();
    d.log_coeff1_ = (-lx * ly + n * lxy) / det;
    d.have_regression_coeff_ = true;
    if d.num_point_ < d.max_num_point_ {
        return true;
    }
    d.num_error_comparison_ += 1;
    compute_scatter_data_regression_error(d, false);
    let linear = d.linear_regression_error_;
    let log = d.log_regression_error_;
    d.num_awful_linear_ += (linear > 2.0) as HighsInt;
    d.num_awful_log_ += (log > 2.0) as HighsInt;
    d.num_bad_linear_ += (linear > 0.2) as HighsInt;
    d.num_bad_log_ += (log > 0.2) as HighsInt;
    d.num_fair_linear_ += (linear > 0.02) as HighsInt;
    d.num_fair_log_ += (log > 0.02) as HighsInt;
    d.num_better_linear_ += (linear < log) as HighsInt;
    d.num_better_log_ += (linear > log) as HighsInt;
    true
}

pub fn predict_from_scatter_data(d: &HighsScatterData, x: f64, prediction: &mut f64, log_regression: bool) -> bool {
    if !d.have_regression_coeff_ {
        return false;
    }
    *prediction = if log_regression {
        d.log_coeff0_ * x.powf(d.log_coeff1_)
    } else {
        d.linear_coeff0_ + d.linear_coeff1_ * x
    };
    true
}

pub fn compute_scatter_data_regression_error(d: &mut HighsScatterData, print: bool) -> bool {
    use crate::io::highs_io::c_format_g;
    if !d.have_regression_coeff_ || d.num_point_ < d.max_num_point_ {
        return false;
    }
    for (name, log) in [("Log", true), ("Linear", false)] {
        let mut sum = 0.0;
        if print {
            println!("{name} regression\nPoint     Value0     Value1 PredValue1      Error");
        }
        for i in 0..d.max_num_point_ as usize {
            let x = d.value0_[i];
            let y = d.value1_[i];
            let mut prediction = 0.0;
            predict_from_scatter_data(d, x, &mut prediction, log);
            let error = (prediction - y).abs();
            if print {
                println!("{i:5} {:>10} {:>10} {:>10} {:>10}", c_format_g(x, 4), c_format_g(y, 4), c_format_g(prediction, 4), c_format_g(error, 4));
            }
            sum += error;
        }
        if print {
            println!("{:>49}", c_format_g(sum, 4));
        }
        if log {
            d.log_regression_error_ = sum;
        } else {
            d.linear_regression_error_ = sum;
        }
    }
    true
}

pub fn print_scatter_data(name: &str, d: &HighsScatterData) -> bool {
    use crate::io::highs_io::c_format_g;
    if d.num_point_ == 0 { return true; }
    let g = |x| c_format_g(x, 4);
    println!("{name} scatter data");
    let end = d.num_point_.min(d.max_num_point_) as usize;
    let next = (d.last_point_ + 1) as usize;
    for (n, i) in (next..end).chain(0..next).enumerate() {
        println!("{i},{:>10},{:>10},{}", g(d.value0_[i]), g(d.value1_[i]), n + 1);
    }
    println!("Linear regression coefficients,{:>10},{:>10}", g(d.linear_coeff0_), g(d.linear_coeff1_));
    println!("Log    regression coefficients,{:>10},{:>10}", g(d.log_coeff0_), g(d.log_coeff1_));
    true
}

pub fn print_scatter_data_regression_comparison(name: &str, d: &HighsScatterData) {
    if d.num_error_comparison_ == 0 { return; }
    println!("\n{name} scatter data regression");
    println!("{:10} regression error comparisons", d.num_error_comparison_);
    for (grade, limit, linear, log) in [
        ("awful", 2.0, d.num_awful_linear_, d.num_awful_log_),
        ("bad", 0.2, d.num_bad_linear_, d.num_bad_log_),
        ("fair", 0.02, d.num_fair_linear_, d.num_fair_log_),
    ] {
        println!("{linear:10} regression {grade:<6} linear (>{limit:10})");
        println!("{log:10} regression {grade:<6} log    (>{limit:10})");
    }
    println!("{:10} regression better linear", d.num_better_linear_);
    println!("{:10} regression better log", d.num_better_log_);
}

pub fn log_value_distribution(options: &crate::io::highs_io::HighsLogOptions, d: &HighsValueDistribution, mu: HighsInt) -> bool {
    use crate::io::highs_io::{c_format_g, highs_log_dev};
    use crate::lp_data::h_const::HighsLogType;
    if d.sum_count_ <= 0 || d.num_count_ < 0 { return false; }
    let log = |s: &str| highs_log_dev(options, HighsLogType::kInfo, s);
    if !d.distribution_name_.is_empty() {
        log(&format!("\n{}\n", d.distribution_name_));
    }
    let total = d.num_zero_ + d.num_one_ + d.count_.iter().sum::<HighsInt>();
    if total == 0 { return false; }
    let name = &d.value_name_;
    let g = |x| c_format_g(x, 4);
    let scale = |x: f64| (x * mu as f64) as HighsInt;
    log(&format!("Min value = {}\n", c_format_g(d.min_value_, 6)));
    for (label, v) in [("Minimum", d.min_value_), ("Maximum", d.max_value_)] {
        log(&format!("     {label} {name}value is {:>10}", g(v)));
        if mu > 0 { log(&format!("  corresponding to  {:10} / {mu:10}", scale(v))); }
        log("\n");
    }
    let prefix = |n| format!("{n:12} {name}values ({:3}%)", double_percentage(n, total) as HighsInt);
    if d.num_zero_ != 0 { log(&format!("{} are {:>10}\n", prefix(d.num_zero_), 0)); }
    let mut ones = d.num_one_;
    for (i, &count) in d.count_.iter().enumerate() {
        let lower = if i == 0 { 0.0 } else { d.limit_[i - 1] };
        let last = i == d.limit_.len();
        let report_ones = |n| {
            log(&format!("{} are             {:>10}", prefix(n), 1));
            if mu > 0 {
                let space = if last { "  " } else { " " };
                log(&format!("{space}corresponding to{space}{mu:10}"));
            }
            log("\n");
        };
        if ones != 0 && lower >= 1.0 {
            report_ones(ones);
            ones = 0;
        }
        if count > 0 {
            let open = if i == 0 { '(' } else { '[' };
            let upper = d.limit_.get(i).copied();
            let high = upper.map(g).unwrap_or_else(|| "inf".into());
            log(&format!("{} in {open}{:>10}, {high:>10})", prefix(count), g(lower)));
            if mu > 0 {
                let high = upper.map(|v| scale(v).to_string()).unwrap_or_else(|| "inf".into());
                log(&format!(" corresponding to {open}{:10}, {high:>10})", scale(lower)));
            }
            log("\n");
        }
        if last && ones != 0 { report_ones(ones); }
    }
    log(&format!("{total:12} {name}values\n"));
    true
}

pub fn double_percentage(of: HighsInt, in_: HighsInt) -> f64 {
    ((100.0 * of as f64) / in_ as f64)
}

pub fn integer_percentage(of: HighsInt, in_: HighsInt) -> HighsInt {
    let double_percentage = ((100.0 * of as f64) / in_ as f64) + 0.4999;
    double_percentage as HighsInt
}

pub fn nearest_power_of_two_scale(value: f64) -> f64 {
    let mut exp_scale: i32 = 0;
    let mut check_x = std_frexp(value, &mut exp_scale);
    if check_x.abs() == 0.5 {
        check_x *= 2.0;
        exp_scale -= 1;
    }
    debug_assert!(check_x * 2f64.powi(exp_scale) == value);
    exp_scale = -exp_scale;
    std_ldexp(1.0, exp_scale)
}

/// true if the term val * x with x in [lb, ub] is negligible
pub fn term_is_zero(val: f64, lb: f64, ub: f64, epsilon: f64) -> bool {
    let abs_val = val.abs();
    if abs_val <= f64::MIN_POSITIVE {
        return true;
    }
    abs_val <= epsilon && abs_val * lb.abs().max(ub.abs()) <= epsilon
}

/// `fractionality(input, intval)`: |input - round(input)|; round is C's,
/// halfway cases away from zero, as f64::round.
#[inline]
pub fn fractionality(input: f64, intval: Option<&mut f64>) -> f64 {
    let val = input.round();
    if let Some(iv) = intval {
        *iv = val;
    }
    (input - val).abs()
}

/// `infeasibility(lower, value, upper, tolerance)`: (infeasibility, residual)
#[inline]
pub fn infeasibility(lower: f64, value: f64, upper: f64, tolerance: f64) -> (f64, f64) {
    let mut residual = 0.0;
    let mut infeasibility = 0.0;
    if value < lower - tolerance {
        infeasibility = lower - value;
    }
    if value > upper + tolerance {
        infeasibility = value - upper;
    }
    if tolerance > 0.0 {
        if value < lower {
            residual = lower - value;
        }
        if value > upper {
            residual = value - upper;
        }
    } else {
        residual = infeasibility;
    }
    if infeasibility == 0.0 {
        residual = f64::min(residual, tolerance);
    }
    (infeasibility, residual)
}

/// C `strtod`: parse the longest prefix of `s` that is a floating-point
/// number and return it with the number of bytes consumed (0 when there is
/// none, as when `endptr == nptr`). The decimal conversion is Rust's, which
/// rounds correctly as glibc does. Hexadecimal floats are not recognised:
/// "0x1p3" parses as 0 with one byte consumed.
pub fn strtod(s: &str) -> (f64, usize) {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let num_start = i;
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let rest = &s[i..];
    let lower: String = rest.chars().take(8).collect::<String>().to_ascii_lowercase();
    if lower.starts_with("inf") {
        let len = if lower.starts_with("infinity") { 8 } else { 3 };
        let v = if neg { f64::NEG_INFINITY } else { f64::INFINITY };
        return (v, i + len);
    }
    if lower.starts_with("nan") {
        let mut end = i + 3;
        // nan(n-char-sequence)
        if end < b.len() && b[end] == b'(' {
            let mut j = end + 1;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                j += 1;
            }
            if j < b.len() && b[j] == b')' {
                end = j + 1;
            }
        }
        return (f64::NAN, end);
    }
    let mut j = i;
    let mut num_digits = 0;
    while j < b.len() && b[j].is_ascii_digit() {
        j += 1;
        num_digits += 1;
    }
    if j < b.len() && b[j] == b'.' {
        j += 1;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
            num_digits += 1;
        }
    }
    if num_digits == 0 {
        return (0.0, 0);
    }
    if j < b.len() && (b[j] == b'e' || b[j] == b'E') {
        let mut k = j + 1;
        if k < b.len() && (b[k] == b'+' || b[k] == b'-') {
            k += 1;
        }
        if k < b.len() && b[k].is_ascii_digit() {
            while k < b.len() && b[k].is_ascii_digit() {
                k += 1;
            }
            j = k;
        }
    }
    let v: f64 = s[num_start..j].parse().unwrap_or(0.0);
    (v, j)
}

/// C `atof`
pub fn atof(s: &str) -> f64 {
    strtod(s).0
}

/// `wordIsFiniteDouble(word, value)`: returns the status and the value
pub fn word_is_finite_double(word: &str, value: &mut f64) -> HighsInt {
    let whitespace: &[char] = &[' ', '\t'];
    let mut local_word = word.trim_matches(whitespace).to_string();
    if let Some(ix) = local_word.find('D') {
        local_word.replace_range(ix..ix + 1, "E");
    } else if let Some(ix) = local_word.find('d') {
        local_word.replace_range(ix..ix + 1, "E");
    }
    let (v, end) = strtod(&local_word);
    *value = v;
    if end == local_word.len() {
        if v.is_finite() {
            return kDoubleStatusFinite;
        }
        if v.is_nan() {
            return kDoubleStatusNan;
        }
        return kDoubleStatusInfinite;
    }
    kDoubleStatusIllegal
}

/// `doubleUserDataNotNull`: a NULL pointer is `None`. Added by mip-cuts in
/// util's file by agreement.
pub fn double_user_data_not_null(log_options: &HighsLogOptions, user_data: Option<&[f64]>, name: &str) -> bool {
    let mut null_data = false;
    if user_data.is_none() {
        crate::io::highs_io::highs_log_user(
            log_options,
            crate::lp_data::h_const::HighsLogType::kError,
            &format!("User-supplied {name} are NULL\n"),
        );
        null_data = true;
    }
    debug_assert!(!null_data);
    null_data
}

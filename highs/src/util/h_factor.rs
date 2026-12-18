//! Port of `highs/util/HFactor.cpp`, `highs/util/HFactor.h`.
//!
//! Basis matrix factorization PBQ=LU, update and solves (FTRAN and BTRAN).
//! Builds borrow the current matrix and basis. Solves share the resulting factors.
use std::time::Instant;

use crate::io::highs_io::{highs_log_dev, HighsLogOptions, HighsLogStream};
use crate::lp_data::h_const::HighsLogType;
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::RefactorInfo;
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::util::factor_timer::*;
use crate::util::h_factor_const::*;
use crate::util::h_factor_debug::*;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_type::HighsBool;

pub const kBuildKernelReturnTimeout: HighsInt = -1;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct InvertibleRepresentation {
    // Factor L
    pub l_pivot_index: Vec<HighsInt>,
    pub l_pivot_lookup: Vec<HighsInt>,
    pub l_start: Vec<HighsInt>,
    pub l_index: Vec<HighsInt>,
    pub l_value: Vec<f64>,
    pub lr_start: Vec<HighsInt>,
    pub lr_index: Vec<HighsInt>,
    pub lr_value: Vec<f64>,

    // Factor U
    pub u_pivot_lookup: Vec<HighsInt>,
    pub u_pivot_index: Vec<HighsInt>,
    pub u_pivot_value: Vec<f64>,

    pub u_start: Vec<HighsInt>,
    pub u_last_p: Vec<HighsInt>,
    pub u_index: Vec<HighsInt>,
    pub u_value: Vec<f64>,

    pub ur_start: Vec<HighsInt>,
    pub ur_lastp: Vec<HighsInt>,
    pub ur_space: Vec<HighsInt>,
    pub ur_index: Vec<HighsInt>,
    pub ur_value: Vec<f64>,
    pub pf_start: Vec<HighsInt>,
    pub pf_index: Vec<HighsInt>,
    pub pf_value: Vec<f64>,
    pub pf_pivot_index: Vec<HighsInt>,
    pub pf_pivot_value: Vec<f64>,
}

impl InvertibleRepresentation {
    pub fn clear(&mut self) {
        self.l_pivot_index.clear();
        self.l_pivot_lookup.clear();
        self.l_start.clear();
        self.l_index.clear();
        self.l_value.clear();
        self.lr_start.clear();
        self.lr_index.clear();
        self.lr_value.clear();

        self.u_pivot_lookup.clear();
        self.u_pivot_index.clear();
        self.u_pivot_value.clear();
        self.u_start.clear();
        self.u_last_p.clear();
        self.u_index.clear();
        self.u_value.clear();

        self.ur_start.clear();
        self.ur_lastp.clear();
        self.ur_space.clear();
        self.ur_index.clear();
        self.ur_value.clear();
        self.pf_start.clear();
        self.pf_index.clear();
        self.pf_value.clear();
        self.pf_pivot_index.clear();
        self.pf_pivot_value.clear();
    }
}


/// Column storage borrowed from either a simplex matrix or a transposed QP matrix.
#[derive(Clone, Copy)]
pub struct FactorMatrix<'a> {
    pub(crate) num_col: HighsInt,
    pub(crate) num_row: HighsInt,
    pub(crate) start: &'a [HighsInt],
    pub(crate) index: &'a [HighsInt],
    pub(crate) value: &'a [f64],
}

impl<'a> From<&'a HighsSparseMatrix> for FactorMatrix<'a> {
    fn from(matrix: &'a HighsSparseMatrix) -> Self {
        Self {
            num_col: matrix.num_col_,
            num_row: matrix.num_row_,
            start: &matrix.start_,
            index: &matrix.index_,
            value: &matrix.value_,
        }
    }
}

/// Basis matrix factorization, update and solves for HiGHS
#[derive(Debug)]
pub struct HFactor {
    /// Wall clock time for INVERT
    pub build_real_tick: f64,
    /// The synthetic clock for INVERT
    pub build_synthetic_tick: f64,
    /// Degree of rank deficiency in B
    pub rank_deficiency: HighsInt,
    /// Rows not pivoted on
    pub row_with_no_pivot: Vec<HighsInt>,
    /// (Basis matrix) columns not pivoted on
    pub col_with_no_pivot: Vec<HighsInt>,
    /// Variables not pivoted on
    pub var_with_no_pivot: Vec<HighsInt>,

    /// Information required to perform refactorization of the current basis
    pub refactor_info_: RefactorInfo,

    // Properties of data held in HFactor
    pub basis_matrix_num_el: HighsInt,
    pub invert_num_el: HighsInt,
    pub kernel_dim: HighsInt,
    pub kernel_num_el: HighsInt,
    pub num_active_nz_: HighsInt,
    pub min_time_bound_: f64,
    pub max_time_bound_: f64,

    // Problem size, coefficient matrix and update method
    pub num_row: HighsInt,
    pub num_col: HighsInt,
    pub num_basic: HighsInt,
    pub inv_num_row: f64,

    pub pivot_threshold: f64,
    pub pivot_tolerance: f64,
    pub highs_debug_level: HighsInt,
    pub time_limit_: f64,

    // Solves share the factor, never the caller's callback data.
    log_stream: Option<HighsLogStream>,
    output_flag: bool,
    log_to_console: bool,
    log_dev_level: HighsInt,

    pub use_original_h_factor_logic: bool,
    pub debug_report_: bool,
    pub basis_matrix_limit_size: HighsInt,
    pub update_method: HighsInt,

    /// Internal timing: the C++ starts a local HighsTimer in build() and
    /// reads its clock 0, which is wall time since that start.
    pub build_timer_: Option<Instant>,

    // Working buffer
    pub nwork: HighsInt,
    pub iwork: Vec<HighsInt>,
    pub dwork: Vec<f64>,

    // Basis matrix
    pub b_var: Vec<HighsInt>,
    pub b_start: Vec<HighsInt>,
    pub b_index: Vec<HighsInt>,
    pub b_value: Vec<f64>,

    // Permutation
    pub permute: Vec<HighsInt>,

    // Kernel matrix
    pub mc_var: Vec<HighsInt>,
    pub mc_start: Vec<HighsInt>,
    pub mc_count_a: Vec<HighsInt>,
    pub mc_count_n: Vec<HighsInt>,
    pub mc_space: Vec<HighsInt>,
    pub mc_index: Vec<HighsInt>,
    pub mc_value: Vec<f64>,
    pub mc_min_pivot: Vec<f64>,

    // Row wise kernel matrix
    pub mr_start: Vec<HighsInt>,
    pub mr_count: Vec<HighsInt>,
    pub mr_space: Vec<HighsInt>,
    pub mr_count_before: Vec<HighsInt>,
    pub mr_index: Vec<HighsInt>,

    // Kernel column buffer
    pub mwz_column_index: Vec<HighsInt>,
    // Stamp of the pivot (or of the column being updated) that last
    // marked each row: see HFactor::buildKernel
    pub mwz_column_mark: Vec<HighsInt>,
    pub mwz_column_array: Vec<f64>,

    // Count link list
    pub col_link_first: Vec<HighsInt>,
    pub col_link_next: Vec<HighsInt>,
    pub col_link_last: Vec<HighsInt>,

    pub row_link_first: Vec<HighsInt>,
    pub row_link_next: Vec<HighsInt>,
    pub row_link_last: Vec<HighsInt>,

    // Factor L
    pub l_pivot_lookup: Vec<HighsInt>,
    pub l_pivot_index: Vec<HighsInt>,

    pub l_start: Vec<HighsInt>,
    pub l_index: Vec<HighsInt>,
    pub l_value: Vec<f64>,
    pub lr_start: Vec<HighsInt>,
    pub lr_index: Vec<HighsInt>,
    pub lr_value: Vec<f64>,

    // Factor U
    pub u_pivot_lookup: Vec<HighsInt>,
    pub u_pivot_index: Vec<HighsInt>,
    pub u_pivot_value: Vec<f64>,

    // Live rows in the leading run of empty U columns with unit diagonal.
    pub u_unit_end: HighsInt,
    pub u_unit_rows: Vec<HighsInt>,

    pub u_merit_x: HighsInt,
    pub u_total_x: HighsInt,
    pub u_start: Vec<HighsInt>,
    pub u_last_p: Vec<HighsInt>,
    pub u_index: Vec<HighsInt>,
    pub u_value: Vec<f64>,
    pub ur_start: Vec<HighsInt>,
    pub ur_lastp: Vec<HighsInt>,
    pub ur_space: Vec<HighsInt>,
    pub ur_index: Vec<HighsInt>,
    pub ur_value: Vec<f64>,

    // Update buffer
    pub pf_pivot_value: Vec<f64>,
    pub pf_pivot_index: Vec<HighsInt>,
    pub pf_start: Vec<HighsInt>,
    pub pf_index: Vec<HighsInt>,
    pub pf_value: Vec<f64>,

    pub rhs_: HVector,
}

impl Default for HFactor {
    fn default() -> Self {
        HFactor {
            build_real_tick: 0.0,
            build_synthetic_tick: 0.0,
            rank_deficiency: 0,
            row_with_no_pivot: Vec::new(),
            col_with_no_pivot: Vec::new(),
            var_with_no_pivot: Vec::new(),
            refactor_info_: RefactorInfo::default(),
            basis_matrix_num_el: 0,
            invert_num_el: 0,
            kernel_dim: 0,
            kernel_num_el: 0,
            num_active_nz_: 0,
            min_time_bound_: 0.0,
            max_time_bound_: 0.0,
            num_row: 0,
            num_col: 0,
            num_basic: 0,
            inv_num_row: 0.0,
            pivot_threshold: 0.0,
            pivot_tolerance: 0.0,
            highs_debug_level: 0,
            time_limit_: 0.0,
            log_stream: None,
            output_flag: false,
            log_to_console: false,
            log_dev_level: 0,
            use_original_h_factor_logic: false,
            debug_report_: false,
            basis_matrix_limit_size: 0,
            update_method: 0,
            build_timer_: None,
            nwork: 0,
            iwork: Vec::new(),
            dwork: Vec::new(),
            b_var: Vec::new(),
            b_start: Vec::new(),
            b_index: Vec::new(),
            b_value: Vec::new(),
            permute: Vec::new(),
            mc_var: Vec::new(),
            mc_start: Vec::new(),
            mc_count_a: Vec::new(),
            mc_count_n: Vec::new(),
            mc_space: Vec::new(),
            mc_index: Vec::new(),
            mc_value: Vec::new(),
            mc_min_pivot: Vec::new(),
            mr_start: Vec::new(),
            mr_count: Vec::new(),
            mr_space: Vec::new(),
            mr_count_before: Vec::new(),
            mr_index: Vec::new(),
            mwz_column_index: Vec::new(),
            mwz_column_mark: Vec::new(),
            mwz_column_array: Vec::new(),
            col_link_first: Vec::new(),
            col_link_next: Vec::new(),
            col_link_last: Vec::new(),
            row_link_first: Vec::new(),
            row_link_next: Vec::new(),
            row_link_last: Vec::new(),
            l_pivot_lookup: Vec::new(),
            l_pivot_index: Vec::new(),
            l_start: Vec::new(),
            l_index: Vec::new(),
            l_value: Vec::new(),
            lr_start: Vec::new(),
            lr_index: Vec::new(),
            lr_value: Vec::new(),
            u_pivot_lookup: Vec::new(),
            u_pivot_index: Vec::new(),
            u_pivot_value: Vec::new(),
            u_unit_end: 0,
            u_unit_rows: Vec::new(),
            u_merit_x: 0,
            u_total_x: 0,
            u_start: Vec::new(),
            u_last_p: Vec::new(),
            u_index: Vec::new(),
            u_value: Vec::new(),
            ur_start: Vec::new(),
            ur_lastp: Vec::new(),
            ur_space: Vec::new(),
            ur_index: Vec::new(),
            ur_value: Vec::new(),
            pf_pivot_value: Vec::new(),
            pf_pivot_index: Vec::new(),
            pf_start: Vec::new(),
            pf_index: Vec::new(),
            pf_value: Vec::new(),
            rhs_: HVector::default(),
        }
    }
}

fn solve_matrix_t(
    x_start: HighsInt,
    x_end: HighsInt,
    y_start: HighsInt,
    y_end: HighsInt,
    t_index: &[HighsInt],
    t_value: &[f64],
    t_pivot: f64,
    rhs_count: &mut HighsInt,
    rhs_index: &mut [HighsInt],
    rhs_array: &mut [f64],
) {
    // Collect by X
    let mut pivot_multiplier = 0.0;
    for k in x_start as usize..x_end as usize {
        pivot_multiplier += t_value[k] * rhs_array[t_index[k] as usize];
    }

    // Scatter by Y
    if pivot_multiplier.abs() > kHighsTiny {
        let mut work_count = *rhs_count;

        pivot_multiplier /= t_pivot;
        for k in y_start as usize..y_end as usize {
            let index = t_index[k] as usize;
            let value0 = rhs_array[index];
            let value1 = value0 - pivot_multiplier * t_value[k];
            if value0 == 0.0 {
                rhs_index[work_count as usize] = index as HighsInt;
                work_count += 1;
            }
            rhs_array[index] = if value1.abs() < kHighsTiny { kHighsZero } else { value1 };
        }

        *rhs_count = work_count;
    }
}

/// Largest share of the rows a sparse solve visits pivot by pivot
pub const kReachedPivotsLimit: f64 = 0.05;

/// Finds the pivots that a solve can reach from the nonzeros of rhs:
/// h_lookup maps a row to its pivot, and the entries of pivot i are
/// h_index[h_start[i]..h_end[i]). Returns their number, sorted increasing in
/// rhs.iwork[num_row..], or -1 if there are more than max_reach. A sparse
/// solve that visits only these pivots, in the order of the full loop,
/// computes what the full loop does: every other pivot has a zero value
/// throughout.
fn reached_pivots(
    num_row: HighsInt,
    h_lookup: &[HighsInt],
    h_start: &[HighsInt],
    h_end: &[HighsInt],
    h_index: &[HighsInt],
    rhs: &mut HVector,
    max_reach: HighsInt,
) -> HighsInt {
    let mark = &mut rhs.cwork;
    let (queue, reached) = rhs.iwork.split_at_mut(num_row as usize);
    let mut tail: HighsInt = 0;
    let mut i = 0;
    while i < rhs.count && tail <= max_reach {
        let i_row = rhs.index[i as usize] as usize;
        i += 1;
        if mark[i_row] != 0 {
            continue;
        }
        mark[i_row] = 1;
        queue[tail as usize] = i_row as HighsInt;
        tail += 1;
    }
    let mut head: HighsInt = 0;
    while head < tail && tail <= max_reach {
        let i_pivot = h_lookup[queue[head as usize] as usize];
        reached[head as usize] = i_pivot;
        let end = h_end[i_pivot as usize];
        for k in h_start[i_pivot as usize]..end {
            let i_row = h_index[k as usize] as usize;
            if mark[i_row] != 0 {
                continue;
            }
            mark[i_row] = 1;
            queue[tail as usize] = i_row as HighsInt;
            tail += 1;
        }
        head += 1;
    }
    for i in 0..tail as usize {
        mark[queue[i] as usize] = 0;
    }
    if tail > max_reach {
        return -1;
    }
    // std::sort of distinct integers: any correct sort gives the same order
    reached[..tail as usize].sort_unstable();
    tail
}

#[allow(clippy::too_many_arguments)]
fn solve_hyper(
    h_size: HighsInt,
    h_lookup: &[HighsInt],
    h_pivot_index: &[HighsInt],
    h_pivot_value: Option<&[f64]>,
    h_start: &[HighsInt],
    h_end: &[HighsInt],
    h_index: &[HighsInt],
    h_value: &[f64],
    rhs: &mut HVector,
) {
    let mut rhs_count = rhs.count;
    let rhs_index = &mut rhs.index[..];
    let rhs_array = &mut rhs.array[..];

    // Arrays read with the same index share one length, so that one bounds
    // check covers both and fewer lengths compete for registers. An index
    // out of range of either still panics.
    let n = h_start.len().min(h_end.len());
    let (h_start, h_end) = (&h_start[..n], &h_end[..n]);
    let n = h_index.len().min(h_value.len());
    let (h_index, h_value) = (&h_index[..n], &h_value[..n]);

    // Build list
    let n = rhs.cwork.len().min(h_lookup.len());
    let (list_mark, h_lookup) = (&mut rhs.cwork[..n], &h_lookup[..n]);
    let (list_index, list_stack) = rhs.iwork.split_at_mut(h_size as usize);
    let mut list_count: usize = 0;

    let mut count_pivot: HighsInt = 0;
    let mut count_entry: HighsInt = 0;

    // Pivots are marked by their row, which h_lookup maps one to one to
    // pivots (h_pivot_index[h_lookup[row]] == row), so that h_lookup is
    // read once for each pivot reached rather than for each entry.
    for i in 0..rhs_count as usize {
        // Skip touched index
        let i_row = rhs_index[i] as usize;
        if list_mark[i_row] != 0 {
            continue;
        }

        let mut hi = h_lookup[i_row]; // H matrix pivot index
        let mut hk = h_start[hi as usize]; // H matrix non zero position
        let mut n_stack: HighsInt = -1; // Usage of the stack (-1 not used)

        list_mark[i_row] = 1; // Mark this as touched

        loop {
            let mut end = h_end[hi as usize];
            while hk < end {
                let sub_row = h_index[hk as usize] as usize;
                hk += 1;
                if list_mark[sub_row] != 0 {
                    continue;
                }
                list_mark[sub_row] = 1; // Mark as touched
                let hi_sub = h_lookup[sub_row];
                let sub_start = h_start[hi_sub as usize];
                let sub_end = h_end[hi_sub as usize];
                if hi_sub >= h_size {
                    count_pivot += 1;
                    count_entry += sub_end - sub_start;
                }
                if sub_start == sub_end {
                    // A child without entries is finished as soon as it is reached
                    list_index[list_count] = hi_sub;
                    list_count += 1;
                    continue;
                }
                n_stack += 1;
                list_stack[n_stack as usize] = hi; // Store current into stack
                n_stack += 1;
                list_stack[n_stack as usize] = hk;
                hi = hi_sub; // Replace current with child
                hk = sub_start;
                end = sub_end;
            }
            list_index[list_count] = hi;
            list_count += 1;
            if n_stack == -1 {
                // Quit on empty stack
                break;
            }
            hk = list_stack[n_stack as usize]; // Back to last in stack
            n_stack -= 1;
            hi = list_stack[n_stack as usize];
            n_stack -= 1;
        }
    }

    rhs.synthetic_tick += (count_pivot * 20 + count_entry * 10) as f64;

    // Solve with list
    match h_pivot_value {
        None => {
            rhs_count = 0;
            for i_list in (0..list_count).rev() {
                let i = list_index[i_list] as usize;
                let pivot_row = h_pivot_index[i] as usize;
                list_mark[pivot_row] = 0;
                let pivot_multiplier = rhs_array[pivot_row];
                if pivot_multiplier.abs() > kHighsTiny {
                    rhs_index[rhs_count as usize] = pivot_row as HighsInt;
                    rhs_count += 1;
                    let start = h_start[i] as usize;
                    let end = h_end[i] as usize;
                    let (idx, val) = (&h_index[start..end], &h_value[start..end]);
                    for (&j, &x) in idx.iter().zip(val) {
                        rhs_array[j as usize] -= pivot_multiplier * x;
                    }
                } else {
                    rhs_array[pivot_row] = 0.0;
                }
            }
            rhs.count = rhs_count;
        }
        Some(h_pivot_value) => {
            rhs_count = 0;
            for i_list in (0..list_count).rev() {
                let i = list_index[i_list] as usize;
                let pivot_row = h_pivot_index[i] as usize;
                list_mark[pivot_row] = 0;
                let mut pivot_multiplier = rhs_array[pivot_row];
                if pivot_multiplier.abs() > kHighsTiny {
                    pivot_multiplier /= h_pivot_value[i];
                    rhs_array[pivot_row] = pivot_multiplier;
                    rhs_index[rhs_count as usize] = pivot_row as HighsInt;
                    rhs_count += 1;
                    let start = h_start[i] as usize;
                    let end = h_end[i] as usize;
                    let (idx, val) = (&h_index[start..end], &h_value[start..end]);
                    for (&j, &x) in idx.iter().zip(val) {
                        rhs_array[j as usize] -= pivot_multiplier * x;
                    }
                } else {
                    rhs_array[pivot_row] = 0.0;
                }
            }
            rhs.count = rhs_count;
        }
    }
}

impl HFactor {
    pub fn set_debug_report(&mut self, debug_report: bool) {
        self.debug_report_ = debug_report;
    }

    fn log_options(&self) -> HighsLogOptions {
        HighsLogOptions {
            log_stream: self.log_stream.clone(),
            output_flag: self.output_flag,
            log_to_console: self.log_to_console,
            log_dev_level: self.log_dev_level,
            ..HighsLogOptions::default()
        }
    }

    /// highsLogDev(log_options, HighsLogType::kWarning, ...)
    pub(crate) fn log_dev_warning(&self, args: std::fmt::Arguments) {
        highs_log_dev(&self.log_options(), HighsLogType::kWarning, &args.to_string());
    }

    /// Reserve space for INVERT without retaining the model's buffers.
    pub fn setup<'a>(
        &mut self,
        a_matrix: impl Into<FactorMatrix<'a>>,
        num_basic: HighsInt,
        pivot_threshold: f64,
        pivot_tolerance: f64,
        highs_debug_level: HighsInt,
        log_options: Option<&HighsLogOptions>,
    ) {
        if num_basic == 0 {
            return;
        }
        self.setup_general(
            a_matrix,
            num_basic,
            pivot_threshold,
            pivot_tolerance,
            highs_debug_level,
            log_options,
            true,
            kUpdateMethodFt,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn setup_general<'a>(
        &mut self,
        matrix: impl Into<FactorMatrix<'a>>,
        num_basic_: HighsInt,
        pivot_threshold_: f64,
        pivot_tolerance_: f64,
        highs_debug_level_: HighsInt,
        log_options_: Option<&HighsLogOptions>,
        use_original_h_factor_logic_: bool,
        update_method_: HighsInt,
    ) {
        let matrix = matrix.into();
        self.num_row = matrix.num_row;
        self.num_col = matrix.num_col;
        self.num_basic = num_basic_;
        self.inv_num_row = 1.0 / self.num_row as f64;
        self.pivot_threshold = kMinPivotThreshold.max(pivot_threshold_.min(kMaxPivotThreshold));
        self.pivot_tolerance = kMinPivotTolerance.max(pivot_tolerance_.min(kMaxPivotTolerance));
        self.highs_debug_level = highs_debug_level_;
        self.time_limit_ = kHighsInf;
        self.output_flag = log_options_.is_some_and(|lo| lo.output_flag);
        self.log_to_console = log_options_.is_none_or(|lo| lo.log_to_console);
        self.log_dev_level = log_options_.map_or(0, |lo| lo.log_dev_level);
        self.log_stream = log_options_.and_then(|lo| lo.log_stream.clone());

        self.use_original_h_factor_logic = use_original_h_factor_logic_;
        self.update_method = update_method_;

        let num_row = self.num_row;
        let num_col = self.num_col;
        let num_basic = self.num_basic;

        // Allocate for working buffer
        self.dwork.clear();
        self.dwork.resize(num_row as usize, 0.0);

        // Find Basis matrix limit size
        self.basis_matrix_limit_size = 0;

        self.iwork.clear();
        self.iwork.resize((num_row + 1) as usize, 0);
        for i in 0..num_col {
            let count = matrix.start[i as usize + 1] - matrix.start[i as usize];
            self.iwork[count as usize] += 1;
        }
        let b_max_dim = num_row.max(num_basic);
        {
            let mut i = num_row;
            let mut counted: HighsInt = 0;
            while i >= 0 && counted < b_max_dim {
                self.basis_matrix_limit_size += i * self.iwork[i as usize];
                counted += self.iwork[i as usize];
                i -= 1;
            }
        }
        self.basis_matrix_limit_size += b_max_dim;
        let limit = self.basis_matrix_limit_size as usize;

        // Allocate space for basis matrix, L, U factor and Update buffer
        self.b_var.resize(b_max_dim as usize, 0);
        self.b_start.resize((b_max_dim + 1) as usize, 0);
        self.b_index.resize(limit, 0);
        self.b_value.resize(limit, 0.0);

        // Allocate space for pivot records
        let permute_max_dim = num_row.max(num_basic);
        self.permute.resize(permute_max_dim as usize, 0);

        // Allocate space for Markowitz matrices
        let mc_dim = num_basic as usize;
        self.mc_var.resize(mc_dim, 0);
        self.mc_start.resize(mc_dim, 0);
        self.mc_count_a.resize(mc_dim, 0);
        self.mc_count_n.resize(mc_dim, 0);
        self.mc_space.resize(mc_dim, 0);
        self.mc_min_pivot.resize(mc_dim, 0.0);
        self.mc_index.resize(limit * kMCExtraEntriesMultiplier as usize, 0);
        self.mc_value.resize(limit * kMCExtraEntriesMultiplier as usize, 0.0);

        self.mr_start.resize(num_row as usize, 0);
        self.mr_count.resize(num_row as usize, 0);
        self.mr_space.resize(num_row as usize, 0);
        self.mr_count_before.resize(num_row as usize, 0);
        self.mr_index.resize(limit * kMRExtraEntriesMultiplier as usize, 0);

        self.mwz_column_mark.clear();
        self.mwz_column_mark.resize(num_row as usize, 0);
        self.mwz_column_index.resize(num_row as usize, 0);
        self.mwz_column_array.clear();
        self.mwz_column_array.resize(num_row as usize, 0.0);

        // Allocate space for count-link-list
        let col_link_max_count = num_row as usize;
        let col_link_dim = num_basic as usize;
        self.col_link_first.clear();
        self.col_link_first.resize(col_link_max_count + 1, -1);
        self.col_link_next.resize(col_link_dim, 0);
        self.col_link_last.resize(col_link_dim, 0);

        let row_link_max_count = num_basic as usize;
        let row_link_dim = num_row as usize;
        self.row_link_first.clear();
        self.row_link_first.resize(row_link_max_count + 1, -1);
        self.row_link_next.resize(row_link_dim, 0);
        self.row_link_last.resize(row_link_dim, 0);

        // Allocate space for L factor
        self.l_pivot_lookup.resize(num_row as usize, 0);
        self.l_pivot_index.reserve(num_row as usize);
        self.l_start.reserve((num_row + 1) as usize);
        self.l_index.reserve(limit * kLFactorExtraEntriesMultiplier as usize);
        self.l_value.reserve(limit * kLFactorExtraEntriesMultiplier as usize);

        self.lr_start.reserve((num_row + 1) as usize);
        self.lr_index.reserve(limit * kLFactorExtraEntriesMultiplier as usize);
        self.lr_value.reserve(limit * kLFactorExtraEntriesMultiplier as usize);

        // Allocate space for U factor
        let u_vectors = (num_row + kUFactorExtraVectors) as usize;
        self.u_pivot_lookup.resize(num_row as usize, 0);
        self.u_pivot_index.reserve(u_vectors);
        self.u_pivot_value.reserve(u_vectors);

        self.u_start.reserve(u_vectors + 1);
        self.u_last_p.reserve(u_vectors);
        self.u_index.reserve(limit * kUFactorExtraEntriesMultiplier as usize);
        self.u_value.reserve(limit * kUFactorExtraEntriesMultiplier as usize);

        self.ur_start.reserve(u_vectors + 1);
        self.ur_lastp.reserve(u_vectors);
        self.ur_space.reserve(u_vectors);
        self.ur_index.reserve(limit * kUFactorExtraEntriesMultiplier as usize);
        self.ur_value.reserve(limit * kUFactorExtraEntriesMultiplier as usize);

        // Allocate spaces for Update buffer
        self.pf_pivot_value.reserve(kPFFPivotEntries as usize);
        self.pf_pivot_index.reserve(kPFFPivotEntries as usize);
        self.pf_start.reserve((kPFVectors + 1) as usize);
        self.pf_index.reserve(limit * kPFEntriesMultiplier as usize);
        self.pf_value.reserve(limit * kPFEntriesMultiplier as usize);

        // Set up the local HVector for use when RHS is std::vector<double>.
        self.rhs_.setup(num_row);
        self.rhs_.count = -1;
    }

    // ---- Local in-line functions of HFactor.h
    #[inline]
    pub(crate) fn col_insert(&mut self, i_col: HighsInt, i_row: HighsInt, value: f64) {
        let ic = i_col as usize;
        let iput = (self.mc_start[ic] + self.mc_count_a[ic]) as usize;
        self.mc_count_a[ic] += 1;
        self.mc_index[iput] = i_row;
        self.mc_value[iput] = value;
    }

    #[inline]
    pub(crate) fn col_store_n(&mut self, i_col: HighsInt, i_row: HighsInt, value: f64) {
        let ic = i_col as usize;
        self.mc_count_n[ic] += 1;
        let iput = (self.mc_start[ic] + self.mc_space[ic] - self.mc_count_n[ic]) as usize;
        self.mc_index[iput] = i_row;
        self.mc_value[iput] = value;
    }

    #[inline]
    pub(crate) fn col_fix_max(&mut self, i_col: HighsInt) {
        let ic = i_col as usize;
        let mut max_value: f64 = 0.0;
        let start = self.mc_start[ic] as usize;
        let end = start + self.mc_count_a[ic] as usize;
        for k in start..end {
            max_value = std_max(max_value, self.mc_value[k].abs());
        }
        self.col_set_min_pivot(i_col, max_value);
    }

    #[inline]
    pub(crate) fn col_set_min_pivot(&mut self, i_col: HighsInt, max_value: f64) {
        let ic = i_col as usize;
        // Record the minimum value for an acceptable pivot in this column.
        // Note that it can't just be max_value * pivot_threshold, since this
        // may be less than pivot_tolerance (see #3352)
        self.mc_min_pivot[ic] = std_max(max_value * self.pivot_threshold, self.pivot_tolerance);
    }

    #[inline]
    pub(crate) fn col_delete(&mut self, i_col: HighsInt, i_row: HighsInt) -> f64 {
        let ic = i_col as usize;
        let start = self.mc_start[ic];
        self.mc_count_a[ic] -= 1;
        let imov = start + self.mc_count_a[ic];
        let idel = find_index(&self.mc_index, start, imov + 1, i_row) as usize;
        let imov = imov as usize;
        let pivot_multiplier = self.mc_value[idel];
        self.mc_index[idel] = self.mc_index[imov];
        self.mc_value[idel] = self.mc_value[imov];
        pivot_multiplier
    }

    #[inline]
    pub(crate) fn row_insert(&mut self, i_col: HighsInt, i_row: HighsInt) {
        let ir = i_row as usize;
        let iput = (self.mr_start[ir] + self.mr_count[ir]) as usize;
        self.mr_count[ir] += 1;
        self.mr_index[iput] = i_col;
    }

    #[inline]
    pub(crate) fn row_delete(&mut self, i_col: HighsInt, i_row: HighsInt) {
        let ir = i_row as usize;
        let start = self.mr_start[ir];
        self.mr_count[ir] -= 1;
        let imov = start + self.mr_count[ir];
        let idel = find_index(&self.mr_index, start, imov + 1, i_col) as usize;
        let imov = imov as usize;
        self.mr_index[idel] = self.mr_index[imov];
    }

    #[inline]
    pub(crate) fn clink_add(&mut self, index: HighsInt, count: HighsInt) {
        let mover = self.col_link_first[count as usize];
        self.col_link_last[index as usize] = -2 - count;
        self.col_link_next[index as usize] = mover;
        self.col_link_first[count as usize] = index;
        if mover >= 0 {
            self.col_link_last[mover as usize] = index;
        }
    }

    #[inline]
    pub(crate) fn clink_del(&mut self, index: HighsInt) {
        let xlast = self.col_link_last[index as usize];
        let xnext = self.col_link_next[index as usize];
        if xlast >= 0 {
            self.col_link_next[xlast as usize] = xnext;
        } else {
            self.col_link_first[(-xlast - 2) as usize] = xnext;
        }
        if xnext >= 0 {
            self.col_link_last[xnext as usize] = xlast;
        }
    }

    #[inline]
    pub(crate) fn rlink_add(&mut self, index: HighsInt, count: HighsInt) {
        let mover = self.row_link_first[count as usize];
        self.row_link_last[index as usize] = -2 - count;
        self.row_link_next[index as usize] = mover;
        self.row_link_first[count as usize] = index;
        if mover >= 0 {
            self.row_link_last[mover as usize] = index;
        }
    }

    #[inline]
    pub(crate) fn rlink_del(&mut self, index: HighsInt) {
        let xlast = self.row_link_last[index as usize];
        let xnext = self.row_link_next[index as usize];
        if xlast >= 0 {
            self.row_link_next[xlast as usize] = xnext;
        } else {
            self.row_link_first[(-xlast - 2) as usize] = xnext;
        }
        if xnext >= 0 {
            self.row_link_last[xnext as usize] = xlast;
        }
    }
}

/// The C++ HFactor::findIndex: the position of target in index[k, end),
/// where it is known to be
#[inline]
fn find_index(index: &[HighsInt], mut k: HighsInt, end: HighsInt, target: HighsInt) -> HighsInt {
    // Compare eight entries at a time, which compilers vectorize
    while k + 8 <= end {
        let chunk = &index[k as usize..k as usize + 8];
        let mut hits = false;
        for &x in chunk {
            hits |= x == target;
        }
        if hits {
            break;
        }
        k += 8;
    }
    while index[k as usize] != target {
        k += 1;
    }
    k
}

/// std::max(a, b) for doubles: b if a < b, else a
#[inline]
fn std_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// std::min(a, b) for doubles: b if b < a, else a
#[inline]
fn std_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

impl HFactor {
    /// Form PBQ=LU for basis matrix B or report degree of rank deficiency.
    /// Returns 0 if successful, otherwise rank_deficiency>0
    pub fn build<'a>(
        &mut self,
        matrix: impl Into<FactorMatrix<'a>>,
        basic_index: &mut [HighsInt],
        factor_timer_clock_pointer: Option<&HighsTimerClock>,
    ) -> HighsInt {
        // Set up a timer to prevent build running longer than time_limit_,
        // which is kHighsInf by default, and only set to a finite value in
        // HPresolve::removeDependentEquations
        self.build_timer_ = Some(Instant::now());

        let report_lu = false;
        let matrix = matrix.into();
        debug_assert_eq!(matrix.num_row, self.num_row);
        debug_assert_eq!(matrix.num_col, self.num_col);
        debug_assert!(basic_index.len() >= self.num_basic as usize);
        let factor_timer = FactorTimer;
        // Possibly use the refactorization information!
        if self.refactor_info_.use_ {
            factor_timer.start(FactorReinvert, factor_timer_clock_pointer);
            self.rank_deficiency = self.rebuild(matrix, basic_index);
            factor_timer.stop(FactorReinvert, factor_timer_clock_pointer);
            if self.rank_deficiency == 0 {
                return 0;
            }
        }
        // Refactoring from just the list of basic variables. Initialise the
        // refactorization information.
        self.refactor_info_.clear();
        // Start the timer
        factor_timer.start(FactorInvert, factor_timer_clock_pointer);
        self.build_synthetic_tick = 0.0;
        factor_timer.start(FactorInvertSimple, factor_timer_clock_pointer);
        // Build the L, U factor
        self.build_simple(matrix, basic_index);
        if report_lu {
            println!("\nAfter units and singletons");
            self.report_lu(kReportLuBoth, false);
        }
        factor_timer.stop(FactorInvertSimple, factor_timer_clock_pointer);
        factor_timer.start(FactorInvertKernel, factor_timer_clock_pointer);
        let build_kernel_return = self.build_kernel(basic_index);
        factor_timer.stop(FactorInvertKernel, factor_timer_clock_pointer);
        //
        // build_kernel_return of kBuildKernelReturnTimeout (<0) indicates
        // that time limit has been reached, otherwise it's the rank
        // deficiency of the basic variables. If num_basic < num_row, then
        // have to identify the logicals required to complete the basis by
        // continuing as if a full-dimension set of basic variables was rank
        // deficient.
        if build_kernel_return == kBuildKernelReturnTimeout {
            return kBuildKernelReturnTimeout;
        }
        self.rank_deficiency = build_kernel_return;
        let incomplete_basis = self.num_basic < self.num_row;
        if self.rank_deficiency != 0 || incomplete_basis {
            factor_timer.start(FactorInvertDeficient, factor_timer_clock_pointer);
            if self.num_basic == self.num_row {
                self.log_dev_warning(format_args!(
                    "Rank deficiency of {} identified in basis matrix\n",
                    self.rank_deficiency
                ));
            }
            // Singular matrix B: reorder the basic variables so that the
            // singular columns are in the position corresponding to the
            // logical which replaces them
            self.build_handle_rank_deficiency(basic_index);
            self.build_mark_sing_c(basic_index);
            factor_timer.stop(FactorInvertDeficient, factor_timer_clock_pointer);
        }
        if incomplete_basis {
            // Completing the factorization is not relevant if the basis
            // matrix is incomplete, so clear any refactorization information
            // and return
            self.refactor_info_.clear();
            debug_assert!(!self.refactor_info_.use_);
            let basic_index_rank_deficiency = self.rank_deficiency - (self.num_row - self.num_basic);
            return basic_index_rank_deficiency;
        }
        // Complete INVERT
        if report_lu {
            println!("\nFactored INVERT");
            self.report_lu(kReportLuBoth, false);
        }
        factor_timer.start(FactorInvertFinish, factor_timer_clock_pointer);
        self.build_finish(basic_index);
        factor_timer.stop(FactorInvertFinish, factor_timer_clock_pointer);
        //
        // Indicate that the refactorization information is known unless the
        // basis was rank deficient
        if self.rank_deficiency != 0 {
            self.refactor_info_.clear();
        } else {
            // Check that the refactorization information is not (yet) flagged
            // to be used in a future call
            debug_assert!(!self.refactor_info_.use_);
            // Record build_synthetic_tick to use as the value of
            // build_synthetic_tick if refactorization is performed
            self.refactor_info_.build_synthetic_tick = self.build_synthetic_tick;
        }

        // Record the number of entries in the INVERT
        let num_row = self.num_row as usize;
        self.invert_num_el = self.l_start[num_row] + self.u_last_p[num_row - 1] + self.num_row;

        self.kernel_dim -= self.rank_deficiency;
        debug_log_rank_deficiency(
            self.highs_debug_level,
            &self.log_options(),
            self.rank_deficiency,
            self.basis_matrix_num_el,
            self.invert_num_el,
            self.kernel_dim,
            self.kernel_num_el,
            self.nwork,
        );
        factor_timer.stop(FactorInvert, factor_timer_clock_pointer);
        self.rank_deficiency
    }

    /// Solve Bx=b (FTRAN)
    pub fn ftran_call(&self, vector: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        let use_indices = vector.count >= 0;
        let factor_timer = FactorTimer;
        factor_timer.start(FactorFtran, factor_timer_clock_pointer);
        self.ftran_l(vector, expected_density, factor_timer_clock_pointer);
        self.ftran_u(vector, expected_density, factor_timer_clock_pointer);
        // Possibly find the indices in order
        if use_indices {
            vector.re_index();
        }
        factor_timer.stop(FactorFtran, factor_timer_clock_pointer);
    }

    /// The C++ overload of ftranCall for a std::vector<double> RHS
    pub fn ftran_call_vec(&mut self, vector: &mut Vec<f64>, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        let factor_timer = FactorTimer;
        factor_timer.start(FactorFtran, factor_timer_clock_pointer);
        // Only have to clear the scalars of the local HVector, since the
        // array is moved in. Set the count to -1 to indicate that indices
        // aren't known.
        let mut rhs = std::mem::take(&mut self.rhs_);
        rhs.clear_scalars();
        rhs.array = std::mem::take(vector);
        rhs.count = -1;
        let expected_density = 1.0;
        self.ftran_call(&mut rhs, expected_density, factor_timer_clock_pointer);
        *vector = std::mem::take(&mut rhs.array);
        self.rhs_ = rhs;
        factor_timer.stop(FactorFtran, factor_timer_clock_pointer);
    }

    /// Append the bytes of everything btranCall reads, so that two
    /// factors with the same bytes give the same btran results
    pub fn append_btran_inputs(&self, bytes: &mut Vec<u8>) {
        // The C++ appendBytes: a scalar is its own bytes; a vector is its
        // size (a size_t) followed by the bytes of its entries
        fn append_ints(bytes: &mut Vec<u8>, v: &[HighsInt]) {
            bytes.extend_from_slice(&v.len().to_ne_bytes());
            for x in v {
                bytes.extend_from_slice(&x.to_ne_bytes());
            }
        }
        fn append_doubles(bytes: &mut Vec<u8>, v: &[f64]) {
            bytes.extend_from_slice(&v.len().to_ne_bytes());
            for x in v {
                bytes.extend_from_slice(&x.to_ne_bytes());
            }
        }
        bytes.extend_from_slice(&self.num_row.to_ne_bytes());
        bytes.extend_from_slice(&self.update_method.to_ne_bytes());
        append_ints(bytes, &self.l_pivot_index);
        append_ints(bytes, &self.l_pivot_lookup);
        append_ints(bytes, &self.lr_start);
        append_ints(bytes, &self.lr_index);
        append_doubles(bytes, &self.lr_value);
        append_ints(bytes, &self.u_pivot_lookup);
        append_ints(bytes, &self.u_pivot_index);
        append_doubles(bytes, &self.u_pivot_value);
        append_ints(bytes, &self.ur_start);
        append_ints(bytes, &self.ur_lastp);
        append_ints(bytes, &self.ur_index);
        append_doubles(bytes, &self.ur_value);
        append_ints(bytes, &self.pf_start);
        append_ints(bytes, &self.pf_index);
        append_doubles(bytes, &self.pf_value);
        append_ints(bytes, &self.pf_pivot_index);
        append_doubles(bytes, &self.pf_pivot_value);
    }

    /// Solve B^Tx=b (BTRAN)
    pub fn btran_call(&self, vector: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        let use_indices = vector.count >= 0;
        let factor_timer = FactorTimer;
        factor_timer.start(FactorBtran, factor_timer_clock_pointer);
        self.btran_u(vector, expected_density, factor_timer_clock_pointer);
        self.btran_l(vector, expected_density, factor_timer_clock_pointer);
        // Possibly find the indices in order
        if use_indices {
            vector.re_index();
        }
        factor_timer.stop(FactorBtran, factor_timer_clock_pointer);
    }

    /// btranCall without the final reIndex, for a caller that reads
    /// the result in its own order
    pub fn btran_call_unindexed(&self, vector: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        let factor_timer = FactorTimer;
        factor_timer.start(FactorBtran, factor_timer_clock_pointer);
        self.btran_u(vector, expected_density, factor_timer_clock_pointer);
        self.btran_l(vector, expected_density, factor_timer_clock_pointer);
        factor_timer.stop(FactorBtran, factor_timer_clock_pointer);
    }

    /// The C++ overload of btranCall for a std::vector<double> RHS
    pub fn btran_call_vec(&mut self, vector: &mut Vec<f64>, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        let mut rhs = std::mem::take(&mut self.rhs_);
        rhs.clear_scalars();
        rhs.array = std::mem::take(vector);
        rhs.count = -1;
        let expected_density = 1.0;
        self.btran_call(&mut rhs, expected_density, factor_timer_clock_pointer);
        *vector = std::mem::take(&mut rhs.array);
        self.rhs_ = rhs;
    }

    /// Update according to B'=B+(a_q-Be_p)e_p^T.
    pub fn update<'a>(
        &mut self,
        aq: &HVector,
        ep: &HVector,
        i_row: HighsInt,
        hint: &mut HighsInt,
        matrix: impl Into<FactorMatrix<'a>>,
        basic_index: &[HighsInt],
    ) {
        // Updating implies a change of basis. Since the refactorizaion info
        // no longer corresponds to the current basis, it must be invalidated
        self.refactor_info_.clear();
        if self.update_method == kUpdateMethodFt {
            self.update_ft(aq, ep, i_row);
        }
        if self.update_method == kUpdateMethodPf {
            self.update_pf(aq, i_row, hint);
        }
        if self.update_method == kUpdateMethodMpf {
            self.update_mpf(aq, ep, i_row, hint);
        }
        if self.update_method == kUpdateMethodApf {
            self.update_apf(aq, ep, i_row, matrix.into(), basic_index[i_row as usize]);
        }
    }

    /// Sets pivoting threshold
    pub fn set_pivot_threshold(&mut self, new_pivot_threshold: f64) -> bool {
        if new_pivot_threshold < kMinPivotThreshold {
            return false;
        }
        if new_pivot_threshold > kMaxPivotThreshold {
            return false;
        }
        self.pivot_threshold = new_pivot_threshold;
        true
    }

    /// Sets a time limit
    pub fn set_time_limit(&mut self, time_limit: f64) {
        self.time_limit_ = kHighsInf;
        if time_limit < 0.0 {
            return;
        }
        self.time_limit_ = time_limit;
    }

    pub(crate) fn lu_clear(&mut self) {
        self.l_start.clear();
        self.l_start.push(0);
        self.l_index.clear();
        self.l_value.clear();

        self.u_pivot_index.clear();
        self.u_pivot_value.clear();
        self.u_start.clear();
        self.u_start.push(0);
        self.u_index.clear();
        self.u_value.clear();
    }

    fn build_simple(&mut self, matrix: FactorMatrix<'_>, basic_index: &[HighsInt]) {
        // 0. Clear L and U factor
        self.lu_clear();

        let num_row = self.num_row;
        let num_col = self.num_col;
        let num_basic = self.num_basic;

        // Set all values of permute to -1 so that unpermuted (rank
        // deficient) columns can be identified
        let permute_dim = num_basic as usize;
        self.permute.clear();
        self.permute.resize(permute_dim, -1);

        // 1. Prepare basis matrix and deal with unit columns
        let mut bcount_x: HighsInt = 0;
        for v in self.mr_count_before[..num_row as usize].iter_mut() {
            *v = 0;
        }
        self.nwork = 0;
        // Compile a vector iwork of the indices within basic_index of the
        // its nwork non-unit structural columns: they will be formed into
        // the B matrix as the kernel
        let iwork_dim = num_basic as usize;
        self.iwork.clear();
        self.iwork.resize(iwork_dim + 1, 0);
        for i_col in 0..num_basic {
            let i_mat = basic_index[i_col as usize];
            let mut i_row: HighsInt = -1;
            let mut pivot_type: i8 = kPivotIllegal;
            // Look for unit columns as pivots. If there is already a pivot
            // corresponding to the nonzero in a unit column - evidenced by
            // mr_count_before[iRow] being negative - then, obviously, it
            // can't be used. Treat it as a column to be handled in the
            // kernel, so that any rank deficiency or singularity is detected
            // as late as possible.
            if i_mat >= num_col {
                // 1.1 Logical column
                //
                // Check for double pivot
                let lc_i_row = i_mat - num_col;
                if self.mr_count_before[lc_i_row as usize] >= 0 {
                    pivot_type = kPivotLogical;
                    i_row = lc_i_row;
                } else {
                    self.mr_count_before[lc_i_row as usize] += 1;
                    self.b_index[bcount_x as usize] = lc_i_row;
                    self.b_value[bcount_x as usize] = 1.0;
                    bcount_x += 1;
                    self.iwork[self.nwork as usize] = i_col;
                    self.nwork += 1;
                }
            } else {
                // 1.2 Structural column
                let start = matrix.start[i_mat as usize];
                let count = matrix.start[i_mat as usize + 1] - start;
                // If this column and all subsequent columns are zero (so
                // count is 0) then a_index[start] and a_value[start] are
                // unassigned, so determine a unit column in two stages
                let mut ok_unit_col = false;
                if count == 1 {
                    // Column has only one nonzero, but have to make sure that
                    // the value is 1 and that there's not already a pivot
                    // corresponding to this unit column
                    ok_unit_col = matrix.value[start as usize] == 1.0
                        && self.mr_count_before[matrix.index[start as usize] as usize] >= 0;
                }
                if ok_unit_col {
                    // Don't exploit this special case in case the matrix is
                    // re-factorized after scaling has been applied, making
                    // this column non-unit.
                    pivot_type = kPivotColSingleton; //;kPivotUnit;//
                    i_row = matrix.index[start as usize];
                } else {
                    for k in start..start + count {
                        let a_i = matrix.index[k as usize];
                        self.mr_count_before[a_i as usize] += 1;
                        debug_assert!((bcount_x as usize) < self.b_index.len());
                        self.b_index[bcount_x as usize] = a_i;
                        self.b_value[bcount_x as usize] = matrix.value[k as usize];
                        bcount_x += 1;
                    }
                    self.iwork[self.nwork as usize] = i_col;
                    self.nwork += 1;
                }
            }

            if i_row >= 0 {
                // 1.3 Record unit column
                self.permute[i_col as usize] = i_row;
                self.l_start.push(self.l_index.len() as HighsInt);
                self.u_pivot_index.push(i_row);
                self.u_pivot_value.push(1.0);
                self.u_start.push(self.u_index.len() as HighsInt);
                // Was -num_row, but this is incorrect since the negation
                // needs to be great enough so that, starting from it, the
                // accumulated count can never reach zero
                self.mr_count_before[i_row as usize] = -num_basic;
                debug_assert!(pivot_type != kPivotIllegal);
                self.refactor_info_.pivot_row.push(i_row);
                self.refactor_info_.pivot_var.push(i_mat);
                self.refactor_info_.pivot_type.push(pivot_type);
            }
            self.b_start[(i_col + 1) as usize] = bcount_x;
            self.b_var[i_col as usize] = i_mat;
        }
        // Record the number of elements in the basis matrix, remebering that
        // BcountX is the number of entries in the nwork structural columns,
        // so have to add num_row - nwork to get the entries in logical
        // columns. In particular, if the basis matrix is an identity,
        // BcountX = nwork = 0
        self.basis_matrix_num_el = num_row - self.nwork + bcount_x;

        // Comments: for pds-20, dfl001: 60 / 80
        // Comments: when system is large: enlarge
        // Comments: when system is small: decrease
        self.build_synthetic_tick += (bcount_x * 60 + (num_row - self.nwork) * 80) as f64;

        // 2. Search for and deal with singletons
        let mut t2_search: f64 = 0.0;
        let mut t2_store_l: f64 = self.l_index.len() as f64;
        let mut t2_store_u: f64 = self.u_index.len() as f64;
        let mut t2_store_p: f64 = self.nwork as f64;
        while self.nwork > 0 {
            let nwork_last = self.nwork;
            self.nwork = 0;
            for i in 0..nwork_last as usize {
                let i_col = self.iwork[i];
                let start = self.b_start[i_col as usize];
                let end = self.b_start[(i_col + 1) as usize];
                let mut pivot_k: HighsInt = -1;
                let mut found_row_singleton = false;
                let mut count: HighsInt = 0;

                // 2.1 Search for singleton
                t2_search += (end - start) as f64;
                for k in start..end {
                    let i_row = self.b_index[k as usize];
                    if self.mr_count_before[i_row as usize] == 1 {
                        pivot_k = k;
                        found_row_singleton = true;
                        break;
                    }
                    if self.mr_count_before[i_row as usize] > 1 {
                        pivot_k = k;
                        count += 1;
                    }
                }

                if found_row_singleton {
                    // 2.2 Deal with row singleton
                    let pivot_multiplier = 1.0 / self.b_value[pivot_k as usize];
                    for section in 0..2 {
                        let p0 = if section == 0 { start } else { pivot_k + 1 };
                        let p1 = if section == 0 { pivot_k } else { end };
                        for k in p0..p1 {
                            let i_row = self.b_index[k as usize];
                            if self.mr_count_before[i_row as usize] > 0 {
                                self.l_index.push(i_row);
                                self.l_value.push(self.b_value[k as usize] * pivot_multiplier);
                            } else {
                                self.u_index.push(i_row);
                                self.u_value.push(self.b_value[k as usize]);
                            }
                            self.mr_count_before[i_row as usize] -= 1;
                        }
                    }
                    let i_row = self.b_index[pivot_k as usize];
                    self.mr_count_before[i_row as usize] = 0;
                    self.permute[i_col as usize] = i_row;
                    self.l_start.push(self.l_index.len() as HighsInt);

                    self.u_pivot_index.push(i_row);
                    self.u_pivot_value.push(self.b_value[pivot_k as usize]);
                    self.u_start.push(self.u_index.len() as HighsInt);
                    debug_assert!(self.b_var[i_col as usize] == basic_index[i_col as usize]);

                    let var = basic_index[i_col as usize];
                    self.refactor_info_.pivot_row.push(i_row);
                    self.refactor_info_.pivot_var.push(var);
                    self.refactor_info_.pivot_type.push(kPivotRowSingleton);
                } else if count == 1 {
                    // 2.3 Deal with column singleton
                    for k in start..pivot_k {
                        self.u_index.push(self.b_index[k as usize]);
                        self.u_value.push(self.b_value[k as usize]);
                    }
                    for k in pivot_k + 1..end {
                        self.u_index.push(self.b_index[k as usize]);
                        self.u_value.push(self.b_value[k as usize]);
                    }

                    let i_row = self.b_index[pivot_k as usize];
                    self.mr_count_before[i_row as usize] = 0;
                    self.permute[i_col as usize] = i_row;
                    self.l_start.push(self.l_index.len() as HighsInt);

                    self.u_pivot_index.push(i_row);
                    self.u_pivot_value.push(self.b_value[pivot_k as usize]);
                    self.u_start.push(self.u_index.len() as HighsInt);
                    debug_assert!(self.b_var[i_col as usize] == basic_index[i_col as usize]);
                    let var = basic_index[i_col as usize];
                    self.refactor_info_.pivot_row.push(i_row);
                    self.refactor_info_.pivot_var.push(var);
                    self.refactor_info_.pivot_type.push(kPivotColSingleton);
                } else {
                    self.iwork[self.nwork as usize] = i_col;
                    self.nwork += 1;
                }
            }

            // No singleton found in the last pass
            if nwork_last == self.nwork {
                break;
            }
        }
        t2_store_l = self.l_index.len() as f64 - t2_store_l;
        t2_store_u = self.u_index.len() as f64 - t2_store_u;
        t2_store_p -= self.nwork as f64;

        self.build_synthetic_tick += t2_search * 20.0 + (t2_store_p + t2_store_l + t2_store_u) * 80.0;

        // 3. Prepare the kernel parts
        //
        // 3.1 Prepare row links, row matrix spaces
        self.row_link_first.clear();
        self.row_link_first.resize((num_basic + 1) as usize, -1);
        self.mr_count.clear();
        self.mr_count.resize(num_row as usize, 0);
        let mut mr_count_x: HighsInt = 0;
        // Determine the initial number of active nonzeros - to be updated
        // as values are eliminated and fill-in or cancellation occur
        self.num_active_nz_ = 0;
        for i_row in 0..num_row {
            let count = self.mr_count_before[i_row as usize];
            if count > 0 {
                // In the active part of the kernel
                self.mr_start[i_row as usize] = mr_count_x;
                self.mr_space[i_row as usize] = count * 2;
                mr_count_x += count * 2;
                self.rlink_add(i_row, count);
                self.num_active_nz_ += count;
            }
        }
        self.mr_index.resize(mr_count_x as usize, 0);

        // 3.2 Prepare column links, kernel matrix
        self.col_link_first.clear();
        self.col_link_first.resize((num_row + 1) as usize, -1);
        let mc_dim = num_basic as usize;
        self.mc_index.clear();
        self.mc_value.clear();
        self.mc_count_a.clear();
        self.mc_count_a.resize(mc_dim, 0);
        self.mc_count_n.clear();
        self.mc_count_n.resize(mc_dim, 0);
        let mut mc_count_x: HighsInt = 0;
        for i in 0..self.nwork as usize {
            let i_col = self.iwork[i];
            let ic = i_col as usize;
            self.mc_var[ic] = self.b_var[ic];
            self.mc_start[ic] = mc_count_x;
            self.mc_space[ic] = (self.b_start[ic + 1] - self.b_start[ic]) * 2;
            mc_count_x += self.mc_space[ic];
            self.mc_index.resize(mc_count_x as usize, 0);
            self.mc_value.resize(mc_count_x as usize, 0.0);
            for k in self.b_start[ic] as usize..self.b_start[ic + 1] as usize {
                let i_row = self.b_index[k];
                let value = self.b_value[k];
                if self.mr_count_before[i_row as usize] > 0 {
                    // In the active part of the kernel
                    self.col_insert(i_col, i_row, value);
                    self.row_insert(i_col, i_row);
                } else {
                    // Above the active part of the kernel
                    self.col_store_n(i_col, i_row, value);
                }
            }
            self.col_fix_max(i_col);
            let count_a = self.mc_count_a[ic];
            self.clink_add(i_col, count_a);
        }
        self.build_synthetic_tick += ((num_row + self.nwork + mc_count_x) * 40 + mr_count_x * 20) as f64;
        // Record the dimension and number of entries in the kernel.
        self.kernel_dim = self.nwork;
        self.kernel_num_el = self.num_active_nz_;
        self.min_time_bound_ = kHighsInf;
        self.max_time_bound_ = 0.0;
        debug_assert!(self.refactor_info_.pivot_row.len() as HighsInt == num_basic - self.nwork);
    }

    fn build_timer_read(&self) -> f64 {
        self.build_timer_.map_or(0.0, |t| t.elapsed().as_secs_f64())
    }

    fn build_kernel(&mut self, basic_index: &[HighsInt]) -> HighsInt {
        // Deal with the kernel part by 'n-work' pivoting

        let mut fake_search: f64 = 0.0;
        let mut fake_fill: f64 = 0.0;
        let mut fake_eliminate: f64 = 0.0;

        let mut search_k: HighsInt = 0;

        let num_row = self.num_row;
        let num_basic = self.num_basic;

        // Normally time_limit_ is kHighsInf, but if there is a finite time
        // limit, it implies that buildKernel can bail out. This is
        // (currently) used only with the dependent equations rule in
        // presolve
        let check_for_timeout = self.time_limit_ < kHighsInf;
        // If a pivot is deferred, nwork is increased to force another loop,
        // so have to count the number of deferred pivots to know how many
        // iterations might be needed
        let mut num_defer_pivot: HighsInt = 0;
        // Initial timer frequency: may be reduced if iterations get slow
        let max_timer_frequency: HighsInt = 1000;
        let mut timer_frequency: HighsInt = 100;
        // Need to maintain an averate iteration time
        let mut previous_iteration_time = self.build_timer_read();
        let mut average_iteration_time: f64 = 0.0;
        // Need to maintain an average rate of change of the number of active
        // nonzeros - in order to predict when it will go to zero
        let mut previous_num_active_nz = self.num_active_nz_;
        let mut average_num_active_nz_change_rate: f64 = 0.0;
        // Very occasionally, vectors of indices and values have to be moved
        // in order to be resized, in which caes the cost of an iteration is
        // abnormally high and needs to be excluded from the average
        // calculation, so record when it happens
        let mut resize_data_shift = false;

        // Work out the parameters for the running average claculation
        let running_average_mu = |timer_frequency: HighsInt| -> (f64, f64) {
            let mu0 = (1.0 * timer_frequency as f64) / (10.0 * max_timer_frequency as f64);
            debug_assert!(mu0 <= 0.2);
            (mu0, 1.0 - mu0)
        };

        let (mut mu0, mut mu1) = running_average_mu(timer_frequency);
        let check_nwork: HighsInt = -11;
        // Stamps for mwz_column_mark: see 2.2 and 2.4.2. A pivot takes at
        // most num_basic + 1 of them
        let mut mark_stamp: HighsInt = 0;
        if self.nwork > 0 {
            self.mwz_column_mark.clear();
            self.mwz_column_mark.resize(num_row as usize, 0);
        }
        loop {
            // while (nwork-- > 0)
            let nwork_before = self.nwork;
            self.nwork -= 1;
            if nwork_before <= 0 {
                break;
            }
            if self.nwork == check_nwork {
                self.report_asm();
            }
            // Determine whether to return due to (expecting to) exceed the
            // time limit
            if check_for_timeout && search_k > 0 && search_k % timer_frequency == 0 {
                // Get the current iteration time, and update the running
                // average (if there has been no data shift on resize)
                let current_time = self.build_timer_read();
                let time_difference = current_time - previous_iteration_time;
                previous_iteration_time = current_time;
                let iteration_time = time_difference / (1.0 * timer_frequency as f64);
                if !resize_data_shift {
                    average_iteration_time = mu1 * average_iteration_time + mu0 * iteration_time;
                    // Determine whether to reduce the timer frequency
                    if timer_frequency > 1 && time_difference > self.time_limit_ / 1e1 {
                        timer_frequency = (1 as HighsInt).max(timer_frequency / 10);
                        (mu0, mu1) = running_average_mu(timer_frequency);
                    }
                }
                // Determine the current rate of change of the number of
                // active nonzeros
                let num_active_nz_change_rate =
                    (self.num_active_nz_ - previous_num_active_nz) as f64 / timer_frequency as f64;
                previous_num_active_nz = self.num_active_nz_;
                average_num_active_nz_change_rate =
                    mu1 * average_num_active_nz_change_rate + mu0 * num_active_nz_change_rate;

                // Get an estimate of the number of iterations left, based on
                // the bound and the average rate of change of the number of
                // active nonzeros (if negative)
                let mut iterations_left = self.kernel_dim - search_k + num_defer_pivot + 1;
                if average_num_active_nz_change_rate < -1.0 {
                    let active_nz_iterations_left =
                        (-self.num_active_nz_ as f64 / average_num_active_nz_change_rate) as HighsInt;
                    iterations_left = active_nz_iterations_left.min(iterations_left);
                }
                let remaining_time_bound = average_iteration_time * iterations_left as f64;
                let total_time_bound = current_time + remaining_time_bound;
                // Update the record of bounds on total time - for logging in
                // presolve
                self.min_time_bound_ = std_min(total_time_bound, self.min_time_bound_);
                self.max_time_bound_ = std_max(total_time_bound, self.max_time_bound_);
                // Bail out if current or expected time exceeds the limit
                if current_time > self.time_limit_ || total_time_bound > self.time_limit_ {
                    return kBuildKernelReturnTimeout;
                }
                // Clear the record of vectors of indices and values having to
                // be moved in order to be resized
                resize_data_shift = false;
            }
            if mark_stamp > kHighsIInf - num_basic - 2 {
                self.mwz_column_mark.clear();
                self.mwz_column_mark.resize(num_row as usize, 0);
                mark_stamp = 0;
            }
            // 1. Search for the pivot
            let mut j_col_pivot: HighsInt = -1;
            let mut i_row_pivot: HighsInt = -1;
            // 1.1. Setup search merits
            let search_limit = self.nwork.min(8);
            let mut search_count: HighsInt = 0;

            let merit_limit = 1.0 * num_basic as f64 * num_row as f64;
            let mut merit_pivot = merit_limit;

            search_k += 1;
            // 1.2. Search for local singletons
            let mut found_pivot = false;
            if !found_pivot && self.col_link_first[1] != -1 {
                // Not yet found a pivot and there is at least one column
                // singleton
                j_col_pivot = self.col_link_first[1];
                i_row_pivot = self.mc_index[self.mc_start[j_col_pivot as usize] as usize];
                found_pivot = true;
            }
            if !found_pivot && self.row_link_first[1] != -1 {
                i_row_pivot = self.row_link_first[1];
                j_col_pivot = self.mr_index[self.mr_start[i_row_pivot as usize] as usize];
                found_pivot = true;
            }
            let singleton_pivot = found_pivot;
            let mut candidate_pivot_value: f64 = 0.0;
            // 1.3. Major search loop
            //
            // Row count can be more than the number of rows if num_basic >
            // num_row
            let max_count = num_row.max(num_basic);
            let mut count: HighsInt = 2;
            while !found_pivot && count <= max_count {
                // Column count cannot exceed the number of rows
                if count <= num_row {
                    // 1.3.1 Search for columns
                    let mut j = self.col_link_first[count as usize];
                    while j != -1 {
                        let ju = j as usize;
                        let min_pivot = self.mc_min_pivot[ju];
                        let start = self.mc_start[ju];
                        let end = start + self.mc_count_a[ju];
                        for k in start as usize..end as usize {
                            if self.mc_value[k].abs() >= min_pivot {
                                let i = self.mc_index[k];
                                let row_count = self.mr_count[i as usize];
                                let merit_local = 1.0 * (count - 1) as f64 * (row_count - 1) as f64;
                                if merit_pivot > merit_local {
                                    candidate_pivot_value = self.mc_value[k].abs();
                                    merit_pivot = merit_local;
                                    j_col_pivot = j;
                                    i_row_pivot = i;
                                    found_pivot = found_pivot || (row_count < count);
                                }
                            }
                        }

                        let sc = search_count;
                        search_count += 1;
                        if sc >= search_limit && merit_pivot < merit_limit {
                            found_pivot = true;
                        }
                        if found_pivot {
                            break;
                        }

                        fake_search += count as f64;
                        j = self.col_link_next[ju];
                    }
                }

                // Row count cannot exceed the number of basic variables
                if count <= num_basic {
                    // 1.3.2 Search for rows
                    let mut i = self.row_link_first[count as usize];
                    while i != -1 {
                        let iu = i as usize;
                        let start = self.mr_start[iu];
                        let end = start + self.mr_count[iu];
                        for k in start as usize..end as usize {
                            let j = self.mr_index[k];
                            let column_count = self.mc_count_a[j as usize];
                            let merit_local = 1.0 * (count - 1) as f64 * (column_count - 1) as f64;
                            if merit_local < merit_pivot {
                                let ifind = find_index(&self.mc_index, self.mc_start[j as usize], self.mc_start[j as usize] + column_count, i) as usize;
                                if self.mc_value[ifind].abs() >= self.mc_min_pivot[j as usize] {
                                    candidate_pivot_value = self.mc_value[ifind].abs();
                                    merit_pivot = merit_local;
                                    j_col_pivot = j;
                                    i_row_pivot = i;
                                    found_pivot = found_pivot || (column_count <= count);
                                }
                            }
                        }
                        let sc = search_count;
                        search_count += 1;
                        if sc >= search_limit && merit_pivot < merit_limit {
                            found_pivot = true;
                        }
                        if found_pivot {
                            break;
                        }
                        i = self.row_link_next[iu];
                    }

                    fake_search += count as f64;
                }
                count += 1;
            }
            // 1.4. If we found nothing: tell singular
            if i_row_pivot < 0 {
                // To detect the absence of a pivot, it should be sufficient
                // that iRowPivot is (still) -1, but add sanity asserts that
                // jColPivot is (still) -1 and foundPivot is false
                debug_assert!(j_col_pivot < 0);
                debug_assert!(!found_pivot);
                self.rank_deficiency = self.nwork + 1;
                self.log_dev_warning(format_args!(
                    "Factorization identifies rank deficiency of {}\n",
                    self.rank_deficiency
                ));
                return self.rank_deficiency;
            }
            // 2. Elimination other elements by the pivot
            let original_pivotal_row_count = self.mr_count[i_row_pivot as usize];
            let original_pivotal_col_count = self.mc_count_a[j_col_pivot as usize];
            // 2.1. Delete the pivot
            //
            // Remove the pivot row index from the pivotal column of the
            // col-wise matrix. Also decreases the column count
            //
            // One active nonzero is lost
            self.num_active_nz_ -= 1;
            let pivot_multiplier = self.col_delete(j_col_pivot, i_row_pivot);
            // Remove the pivot column index from the pivotal row of the
            // row-wise matrix. Also decreases the row count
            self.row_delete(j_col_pivot, i_row_pivot);
            // Remove the pivotal column from the linked list of columns
            // containing it
            self.clink_del(j_col_pivot);
            // Remove the pivotal row from the linked list of rows containing it
            self.rlink_del(i_row_pivot);
            if !singleton_pivot {
                debug_assert!(candidate_pivot_value == pivot_multiplier.abs());
            }
            if pivot_multiplier.abs() < self.pivot_tolerance {
                self.log_dev_warning(format_args!("Defer singular pivot = {:11.4e}\n", pivot_multiplier));
                // Matrix is singular, but defer return since other valid
                // pivots may exist.
                num_defer_pivot += 1;
                debug_assert!(self.mr_count[i_row_pivot as usize] == original_pivotal_row_count - 1);
                if self.mr_count[i_row_pivot as usize] == 0 {
                    // The pivot corresponds to a singleton row. Entry is
                    // zeroed, and do no more since there may be other valid
                    // entries in the pivotal column
                    //
                    // Add the pivotal column to the linked list of columns
                    // with its new count
                    debug_assert!(self.mc_count_a[j_col_pivot as usize] == original_pivotal_col_count - 1);
                    let c = self.mc_count_a[j_col_pivot as usize];
                    self.clink_add(j_col_pivot, c);
                } else {
                    // Otherwise, other entries in the pivotal column will be
                    // smaller than the pivot, so zero the column
                    self.zero_col(j_col_pivot, pivot_multiplier);
                    // Add the pivotal row to the linked list of rows with its
                    // new count
                    debug_assert!(self.mr_count[i_row_pivot as usize] == original_pivotal_row_count - 1);
                    let c = self.mr_count[i_row_pivot as usize];
                    self.rlink_add(i_row_pivot, c);
                }
                // No pivot found, so have to increment nwork
                self.nwork += 1;
                continue;
            }
            self.permute[j_col_pivot as usize] = i_row_pivot;
            debug_assert!(self.mc_var[j_col_pivot as usize] == basic_index[j_col_pivot as usize]);

            let var = basic_index[j_col_pivot as usize];
            self.refactor_info_.pivot_row.push(i_row_pivot);
            self.refactor_info_.pivot_var.push(var);
            self.refactor_info_.pivot_type.push(kPivotMarkowitz);

            // 2.2. Store active pivot column to L
            //
            // The rows of the pivotal column are marked with pivot_stamp,
            // which exceeds every stamp of earlier pivots, so no marks have to
            // be cleared
            mark_stamp += 1;
            let pivot_stamp = mark_stamp;
            let start_a = self.mc_start[j_col_pivot as usize];
            let end_a = start_a + self.mc_count_a[j_col_pivot as usize];
            let mut mwz_column_count: HighsInt = 0;
            for k in start_a as usize..end_a as usize {
                let i_row = self.mc_index[k];
                let value = self.mc_value[k] / pivot_multiplier;
                self.mwz_column_index[mwz_column_count as usize] = i_row;
                mwz_column_count += 1;
                self.mwz_column_array[i_row as usize] = value;
                self.mwz_column_mark[i_row as usize] = pivot_stamp;
                self.l_index.push(i_row);
                self.l_value.push(value);
                self.mr_count_before[i_row as usize] = self.mr_count[i_row as usize];
                self.row_delete(j_col_pivot, i_row);
            }
            // One active entry is lost for each entry in the pivotal column
            self.num_active_nz_ -= end_a - start_a;
            self.l_start.push(self.l_index.len() as HighsInt);
            fake_fill += (2 * self.mc_count_a[j_col_pivot as usize]) as f64;

            // 2.3. Store non active pivot column to U
            let end_n = start_a + self.mc_space[j_col_pivot as usize];
            let start_n = end_n - self.mc_count_n[j_col_pivot as usize];
            for i in start_n as usize..end_n as usize {
                self.u_index.push(self.mc_index[i]);
                self.u_value.push(self.mc_value[i]);
            }
            self.u_pivot_index.push(i_row_pivot);
            self.u_pivot_value.push(pivot_multiplier);
            self.u_start.push(self.u_index.len() as HighsInt);
            fake_fill += (end_n - start_n) as f64;

            // 2.4. Loop over pivot row to eliminate other column
            let row_start = self.mr_start[i_row_pivot as usize];
            let row_end = row_start + self.mr_count[i_row_pivot as usize];
            for row_k in row_start as usize..row_end as usize {
                // 2.4.1. My pointer
                let i_col = self.mr_index[row_k];
                let ic = i_col as usize;
                let my_count = self.mc_count_a[ic];
                let my_start = self.mc_start[ic];
                let my_end = my_start + my_count - 1;
                let my_pivot = self.col_delete(i_col, i_row_pivot);
                self.col_store_n(i_col, i_row_pivot, my_pivot);
                // One active entry is lost for each entry in the pivotal row
                self.num_active_nz_ -= 1;

                // 2.4.2. Elimination on the overlapping part
                //
                // A row of the pivotal column that this column shares is marked
                // with col_stamp, so the rows still marked below col_stamp are
                // fill-in. The largest active value of the column, which
                // colFixMax would find, is accumulated on the way
                mark_stamp += 1;
                let col_stamp = mark_stamp;
                let mut n_fillin = mwz_column_count;
                let mut n_cancel: HighsInt = 0;
                // The maximum is taken separately over the updated and the
                // untouched values, which shortens its chain and is exact
                let mut max_updated: f64 = 0.0;
                let mut max_untouched: f64 = 0.0;
                {
                    let col_index = &self.mc_index[my_start as usize..my_end as usize];
                    let col_value = &mut self.mc_value[my_start as usize..my_end as usize];
                    let col_mark = &mut self.mwz_column_mark[..];
                    let col_array = &self.mwz_column_array[..];
                    for (&i_row, col_v) in col_index.iter().zip(col_value.iter_mut()) {
                        let i_row = i_row as usize;
                        let mut value = *col_v;
                        if col_mark[i_row] >= pivot_stamp {
                            col_mark[i_row] = col_stamp;
                            n_fillin -= 1;
                            value -= my_pivot * col_array[i_row];
                            if value.abs() < kHighsTiny {
                                value = 0.0;
                                n_cancel += 1;
                            }
                            *col_v = value;
                            max_updated = std_max(max_updated, value.abs());
                        } else {
                            max_untouched = std_max(max_untouched, value.abs());
                        }
                    }
                }
                let mut max_value = std_max(max_updated, max_untouched);
                // One active entry is lost for each instance of cancellation
                self.num_active_nz_ -= n_cancel;
                fake_eliminate += mwz_column_count as f64;
                fake_eliminate += (n_fillin * 2) as f64;

                // 2.4.3. Remove cancellation gaps
                if n_cancel > 0 {
                    let mut new_end = my_start as usize;
                    for my_k in my_start as usize..my_end as usize {
                        let i_row = self.mc_index[my_k];
                        let value = self.mc_value[my_k];
                        if value != 0.0 {
                            self.mc_index[new_end] = i_row;
                            self.mc_value[new_end] = value;
                            new_end += 1;
                        } else {
                            self.row_delete(i_col, i_row);
                        }
                    }
                    self.mc_count_a[ic] = new_end as HighsInt - my_start;
                }

                // 2.4.4. Insert fill-in
                if n_fillin > 0 {
                    // 2.4.4.1 Check column size
                    if self.mc_count_a[ic] + self.mc_count_n[ic] + n_fillin > self.mc_space[ic] {
                        // p1&2=active, p3&4=non active, p5=new p1, p7=new p3
                        let p1 = self.mc_start[ic] as usize;
                        let p2 = p1 + self.mc_count_a[ic] as usize;
                        let p3 = p1 + (self.mc_space[ic] - self.mc_count_n[ic]) as usize;
                        let p4 = p1 + self.mc_space[ic] as usize;
                        self.mc_space[ic] += self.mc_space[ic].max(n_fillin);
                        let p5 = self.mc_index.len();
                        self.mc_start[ic] = p5 as HighsInt;
                        let p7 = p5 + (self.mc_space[ic] - self.mc_count_n[ic]) as usize;
                        let new_size = p5 + self.mc_space[ic] as usize;
                        let from_i = self.mc_index.as_ptr();
                        self.mc_index.resize(new_size, 0);
                        if self.mc_index.as_ptr() != from_i {
                            resize_data_shift = true;
                        }
                        let from_d = self.mc_value.as_ptr();
                        self.mc_value.resize(new_size, 0.0);
                        if self.mc_value.as_ptr() != from_d {
                            resize_data_shift = true;
                        }
                        self.mc_index.copy_within(p1..p2, p5);
                        self.mc_value.copy_within(p1..p2, p5);
                        self.mc_index.copy_within(p3..p4, p7);
                        self.mc_value.copy_within(p3..p4, p7);
                    }

                    // 2.4.4.2 Fill into the column copy and the row copy
                    for i in 0..mwz_column_count as usize {
                        let i_row = self.mwz_column_index[i];
                        let ir = i_row as usize;
                        if self.mwz_column_mark[ir] != col_stamp {
                            let value = -my_pivot * self.mwz_column_array[ir];
                            self.col_insert(i_col, i_row, value);
                            max_value = std_max(max_value, value.abs());
                            // One active entry is gained for each instance of
                            // fill-in
                            self.num_active_nz_ += 1;
                            // Expand row space
                            if self.mr_count[ir] == self.mr_space[ir] {
                                let p1 = self.mr_start[ir] as usize;
                                let p2 = p1 + self.mr_count[ir] as usize;
                                let p3 = self.mr_index.len();
                                self.mr_start[ir] = p3 as HighsInt;
                                self.mr_space[ir] *= 2;
                                let from_i = self.mr_index.as_ptr();
                                self.mr_index.resize(p3 + self.mr_space[ir] as usize, 0);
                                if self.mr_index.as_ptr() != from_i {
                                    resize_data_shift = true;
                                }
                                self.mr_index.copy_within(p1..p2, p3);
                            }
                            self.row_insert(i_col, i_row);
                        }
                    }
                }

                // 2.4.5. Fix max value and link list
                self.col_set_min_pivot(i_col, max_value);
                if my_count != self.mc_count_a[ic] {
                    self.clink_del(i_col);
                    let c = self.mc_count_a[ic];
                    self.clink_add(i_col, c);
                }
            }

            // 2.5. Correct row links for the remain active part
            for i in start_a as usize..end_a as usize {
                let i_row = self.mc_index[i];
                if self.mr_count_before[i_row as usize] != self.mr_count[i_row as usize] {
                    self.rlink_del(i_row);
                    let c = self.mr_count[i_row as usize];
                    self.rlink_add(i_row, c);
                }
            }
            // End of loop while(nwork-- > 0)
            // Final execution has nwork = 0
        }
        self.build_synthetic_tick += fake_search * 20.0 + fake_fill * 160.0 + fake_eliminate * 80.0;
        self.rank_deficiency = 0;
        self.rank_deficiency
    }
}

impl HFactor {
    fn build_handle_rank_deficiency(&mut self, basic_index: &[HighsInt]) {
        let log_options = self.log_options();
        debug_report_rank_deficiency(
            0,
            self.highs_debug_level,
            &log_options,
            self.num_row,
            &self.permute,
            &self.iwork,
            basic_index,
            self.rank_deficiency,
            &self.row_with_no_pivot,
            &self.col_with_no_pivot,
        );
        let num_row = self.num_row;
        let num_basic = self.num_basic;
        // iwork can now be used as workspace: use it to accumulate the new
        // basic_index. iwork is set to -1 and basic_index is permuted into
        // it. Indices of iwork corresponding to missing indices in permute
        // remain -1. Hence the -1's become markers for the logicals which
        // will replace singular columns.
        if num_basic < num_row {
            self.rank_deficiency += num_row - num_basic;
        }
        let rank_deficiency = self.rank_deficiency;
        self.row_with_no_pivot.resize(rank_deficiency as usize, 0);
        self.col_with_no_pivot.resize(rank_deficiency as usize, 0);
        let mut lc_rank_deficiency: HighsInt = 0;
        if num_basic < num_row {
            // iwork still has to be used to indicate the rows with no
            // pivots, so resize it
            self.iwork.resize(num_row as usize, 0);
        } else if num_basic > num_row {
            self.iwork.resize(num_basic as usize, 0);
        }
        for i in 0..num_row as usize {
            self.iwork[i] = -1;
        }
        for i in 0..num_basic {
            let perm_i = self.permute[i as usize];
            if perm_i >= 0 {
                self.iwork[perm_i as usize] = basic_index[i as usize];
            } else {
                self.col_with_no_pivot[lc_rank_deficiency as usize] = i;
                lc_rank_deficiency += 1;
            }
        }
        if num_basic < num_row {
            // Resize permute and complete iwork and col_with_no_pivot with
            // fictitious indices and entries of basic_index
            self.permute.resize(num_row as usize, 0);
            for i in num_basic..num_row {
                self.col_with_no_pivot[lc_rank_deficiency as usize] = i;
                lc_rank_deficiency += 1;
                self.permute[i as usize] = -1;
            }
        }
        debug_assert!(lc_rank_deficiency == rank_deficiency);
        lc_rank_deficiency = 0;
        for i in 0..num_row {
            if self.iwork[i as usize] < 0 {
                // Record the rows with no pivots in row_with_no_pivot and
                // indicate them within iwork by storing the negation of one
                // more than their rank deficiency counter
                self.row_with_no_pivot[lc_rank_deficiency as usize] = i;
                self.iwork[i as usize] = -(lc_rank_deficiency + 1);
                lc_rank_deficiency += 1;
            }
        }
        if num_row < num_basic {
            // Record fictitious rows with no pivots for the excess basic
            // variables so that permute will be constructed as a
            // permutation of all entries in basic_index
            for i in num_row..num_basic {
                self.row_with_no_pivot[lc_rank_deficiency as usize] = i;
                self.iwork[i as usize] = -(lc_rank_deficiency + 1);
                lc_rank_deficiency += 1;
            }
        }
        debug_assert!(lc_rank_deficiency == rank_deficiency);
        debug_report_rank_deficiency(
            1,
            self.highs_debug_level,
            &log_options,
            num_row,
            &self.permute,
            &self.iwork,
            basic_index,
            rank_deficiency,
            &self.row_with_no_pivot,
            &self.col_with_no_pivot,
        );
        let row_rank_deficiency = rank_deficiency - (num_basic - num_row).max(0);
        // Complete the permutation using the indices of rows with no pivot,
        // the last max(num_basic-num_row, 0) of which will be fictitious
        for k in 0..rank_deficiency {
            let i_row = self.row_with_no_pivot[k as usize];
            let i_col = self.col_with_no_pivot[k as usize];
            debug_assert!(self.permute[i_col as usize] == -1);
            self.permute[i_col as usize] = i_row;
            if k < row_rank_deficiency {
                // Only correct the factorization for the true rows
                self.l_start.push(self.l_index.len() as HighsInt);
                self.u_pivot_index.push(i_row);
                self.u_pivot_value.push(1.0);
                self.u_start.push(self.u_index.len() as HighsInt);
            }
        }
        debug_report_rank_deficiency(
            2,
            self.highs_debug_level,
            &log_options,
            num_row,
            &self.permute,
            &self.iwork,
            basic_index,
            rank_deficiency,
            &self.row_with_no_pivot,
            &self.col_with_no_pivot,
        );
        debug_report_rank_deficient_asm(
            self.highs_debug_level,
            &log_options,
            num_row,
            &self.mc_start,
            &self.mc_count_a,
            &self.mc_index,
            &self.mc_value,
            &self.iwork,
            rank_deficiency,
            &self.col_with_no_pivot,
            &self.row_with_no_pivot,
        );
    }

    fn build_mark_sing_c(&mut self, basic_index: &mut [HighsInt]) {
        // Singular matrix B: reorder the basic variables so that the
        // singular columns are in the position corresponding to the
        // logical which replaces them
        let log_options = self.log_options();
        debug_report_mark_sing_c(0, self.highs_debug_level, &log_options, self.num_row, &self.iwork, basic_index);

        let num_row = self.num_row;
        let num_basic = self.num_basic;
        let rank_deficiency = self.rank_deficiency;
        let basic_index_rank_deficiency = rank_deficiency - (num_row - num_basic).max(0);
        self.var_with_no_pivot.resize(rank_deficiency as usize, 0);
        for k in 0..rank_deficiency {
            let asm_row = self.row_with_no_pivot[k as usize];
            let asm_col = self.col_with_no_pivot[k as usize];
            debug_assert!((asm_row as usize) < self.iwork.len());
            debug_assert!(
                -self.iwork[asm_row as usize] - 1 >= 0 && -self.iwork[asm_row as usize] - 1 < rank_deficiency
            );
            // Store negation of 1+ASMcol so that removing column 0 can be
            // identified!
            self.iwork[asm_row as usize] = -(asm_col + 1);
            // Only update basic_index for the true entries
            if asm_col < num_basic {
                debug_assert!(k < basic_index_rank_deficiency);
                // Record the variable in basic_index that had no pivot, and
                // replace it with the logical
                self.var_with_no_pivot[k as usize] = basic_index[asm_col as usize];
                let logical = self.num_col + asm_row;
                basic_index[asm_col as usize] = logical;
            } else if num_basic < num_row {
                debug_assert!(asm_col == num_basic + k - basic_index_rank_deficiency);
                // Record an illegal variable when there's no index to displace
                self.var_with_no_pivot[k as usize] = -1;
            }
        }
        debug_report_mark_sing_c(1, self.highs_debug_level, &log_options, self.num_row, &self.iwork, basic_index);
    }

    pub(crate) fn build_unit_rows(&mut self) {
        self.u_unit_rows.clear();
        self.u_unit_end = 0;
        while (self.u_unit_end as usize) < self.u_pivot_index.len()
            && self.u_start[self.u_unit_end as usize] == self.u_last_p[self.u_unit_end as usize]
            && self.u_pivot_value[self.u_unit_end as usize] == 1.0
        {
            let row = self.u_pivot_index[self.u_unit_end as usize];
            self.u_unit_end += 1;
            if row >= 0 {
                self.u_unit_rows.push(row);
            }
        }
    }

    pub(crate) fn void_pivot(&mut self, i: HighsInt) {
        if i < self.u_unit_end {
            // std::lower_bound by pivot position
            let u_pivot_lookup = &self.u_pivot_lookup;
            let pos = self.u_unit_rows.partition_point(|&row| u_pivot_lookup[row as usize] < i);
            debug_assert!(pos < self.u_unit_rows.len() && self.u_unit_rows[pos] == self.u_pivot_index[i as usize]);
            self.u_unit_rows.remove(pos);
        }
        self.u_pivot_index[i as usize] = -1;
    }

    pub(crate) fn build_finish(&mut self, basic_index: &mut [HighsInt]) {
        // Must only be called in the case where there are at least as many
        // basic variables as rows
        debug_assert!(self.num_basic >= self.num_row);
        let num_row = self.num_row as usize;
        // The look up table
        for i in 0..num_row {
            self.u_pivot_lookup[self.u_pivot_index[i] as usize] = i as HighsInt;
        }
        self.l_pivot_index.clone_from(&self.u_pivot_index);
        self.l_pivot_lookup.clone_from(&self.u_pivot_lookup);

        // LR space
        let l_count_x = self.l_index.len();
        self.lr_index.resize(l_count_x, 0);
        self.lr_value.resize(l_count_x, 0.0);

        // LR pointer
        self.iwork.clear();
        self.iwork.resize(num_row, 0);
        for k in 0..l_count_x {
            self.iwork[self.l_pivot_lookup[self.l_index[k] as usize] as usize] += 1;
        }

        self.lr_start.clear();
        self.lr_start.resize(num_row + 1, 0);
        for i in 1..=num_row {
            self.lr_start[i] = self.lr_start[i - 1] + self.iwork[i - 1];
        }

        // LR elements
        self.iwork.clear();
        self.iwork.extend_from_slice(&self.lr_start[0..num_row]);
        for i in 0..num_row {
            let index = self.l_pivot_index[i];
            for k in self.l_start[i] as usize..self.l_start[i + 1] as usize {
                let i_row = self.l_pivot_lookup[self.l_index[k] as usize] as usize;
                let i_put = self.iwork[i_row] as usize;
                self.iwork[i_row] += 1;
                self.lr_index[i_put] = index;
                self.lr_value[i_put] = self.l_value[k];
            }
        }

        // U pointer
        self.u_start.push(0);
        self.u_last_p.clear();
        self.u_last_p.extend_from_slice(&self.u_start[1..num_row + 1]);
        self.u_start.truncate(num_row);
        self.build_unit_rows();

        // UR space
        let u_count_x = self.u_index.len();
        let ur_stuff_size: HighsInt = if self.update_method == kUpdateMethodFt { 5 } else { 0 };
        let ur_count_size = u_count_x + (ur_stuff_size as usize) * num_row;
        self.ur_index.resize(ur_count_size, 0);
        self.ur_value.resize(ur_count_size, 0.0);

        // UR pointer
        //
        // NB ur_lastp just being used as temporary storage here
        self.ur_start.clear();
        self.ur_start.resize(num_row + 1, 0);
        self.ur_lastp.clear();
        self.ur_lastp.resize(num_row, 0);
        self.ur_space.clear();
        self.ur_space.resize(num_row, ur_stuff_size);
        for k in 0..u_count_x {
            self.ur_lastp[self.u_pivot_lookup[self.u_index[k] as usize] as usize] += 1;
        }
        for i in 1..=num_row {
            self.ur_start[i] = self.ur_start[i - 1] + self.ur_lastp[i - 1] + ur_stuff_size;
        }
        self.ur_start.truncate(num_row);

        // UR element
        //
        // NB ur_lastp initialised here!
        self.ur_lastp.clone_from(&self.ur_start);
        for i in 0..num_row {
            let index = self.u_pivot_index[i];
            for k in self.u_start[i] as usize..self.u_last_p[i] as usize {
                let i_row = self.u_pivot_lookup[self.u_index[k] as usize] as usize;
                let i_put = self.ur_lastp[i_row] as usize;
                self.ur_lastp[i_row] += 1;
                self.ur_index[i_put] = index;
                self.ur_value[i_put] = self.u_value[k];
            }
        }

        // Re-factor merit
        self.u_merit_x = (self.num_row as f64 + (l_count_x + u_count_x) as f64 * 1.5) as HighsInt;
        self.u_total_x = u_count_x as HighsInt;
        if self.update_method == kUpdateMethodPf {
            self.u_merit_x = self.num_row + u_count_x as HighsInt * 4;
        }
        if self.update_method == kUpdateMethodMpf {
            self.u_merit_x = self.num_row + u_count_x as HighsInt * 3;
        }

        // Clear update buffer
        self.pf_pivot_value.clear();
        self.pf_pivot_index.clear();
        self.pf_start.clear();
        self.pf_start.push(0);
        self.pf_index.clear();
        self.pf_value.clear();

        if !self.refactor_info_.use_ {
            // Finally, if not calling buildFinish after refactorizing,
            // permute the basic variables
            let num_basic = self.num_basic;
            self.iwork.clear();
            self.iwork.extend_from_slice(&basic_index[..num_basic as usize]);
            for i in 0..num_basic as usize {
                let p = self.permute[i];
                let v = self.iwork[i];
                basic_index[p as usize] = v;
            }
            // If there are more basic variables than rows, basic_index
            // should have been permuted so that its last num_basic-num_row
            // entries are logicals
            for i in self.num_row..num_basic {
                debug_assert!(basic_index[i as usize] >= self.num_col);
            }
            // Add cost of buildFinish to build_synthetic_tick
            self.build_synthetic_tick += (self.num_row * 80) as f64 + ((l_count_x + u_count_x) * 60) as f64;
        }
    }

    pub(crate) fn zero_col(&mut self, j_col: HighsInt, pivot_multiplier: f64) {
        let a_count = self.mc_count_a[j_col as usize];
        let a_start = self.mc_start[j_col as usize];
        let a_end = a_start + a_count;
        for i_el in a_start..a_end {
            let abs_value = self.mc_value[i_el as usize].abs();
            let i_row = self.mc_index[i_el as usize];
            let original_row_count = self.mr_count[i_row as usize];
            // Remove the column index from this row of the row-wise matrix.
            // Also decreases the row count
            self.row_delete(j_col, i_row);
            // Remove this row from the linked list of rows containing it
            self.rlink_del(i_row);
            // Add the this row to the linked list of rows with this reduced
            // count
            debug_assert!(self.mr_count[i_row as usize] == original_row_count - 1);
            let c = self.mr_count[i_row as usize];
            self.rlink_add(i_row, c);
            debug_assert!(abs_value <= pivot_multiplier.abs());
            let _ = (abs_value, original_row_count);
        }
        // Remove the column from the linked list of columns containing it
        self.clink_del(j_col);
        // Zero the counts of the active and inactive sections of the column
        self.mc_count_a[j_col as usize] = 0;
        self.mc_count_n[j_col as usize] = 0;
    }

    pub(crate) fn ftran_l(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        let factor_timer = FactorTimer;
        factor_timer.start(FactorFtranLower, factor_timer_clock_pointer);
        if self.update_method == kUpdateMethodApf {
            factor_timer.start(FactorFtranLowerAPF, factor_timer_clock_pointer);
            rhs.tight();
            rhs.pack();
            self.ftran_apf(rhs);
            factor_timer.stop(FactorFtranLowerAPF, factor_timer_clock_pointer);
            rhs.tight();
        }

        // Determine style of solve
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row;
        let sparse_solve = rhs.count < 0 || current_density > kHyperCancel || expected_density > kHyperFtranL;
        if sparse_solve {
            factor_timer.start(FactorFtranLowerSps, factor_timer_clock_pointer);
            let rhs_index = &mut rhs.index[..];
            let rhs_array = &mut rhs.array[..];
            let l_start = &self.l_start;
            let l_index = &self.l_index;
            let l_value = &self.l_value;
            // Local accumulation of RHS count
            let mut rhs_count: usize = 0;
            // Transform: each pivot with the bounds of its column, without a
            // bounds check per array
            let n = self.num_row as usize;
            for (&pivot_row, bounds) in self.l_pivot_index[..n].iter().zip(l_start[..=n].windows(2)) {
                let pivot_row = pivot_row as usize;
                let pivot_multiplier = rhs_array[pivot_row];
                if pivot_multiplier.abs() > kHighsTiny {
                    rhs_index[rhs_count] = pivot_row as HighsInt;
                    rhs_count += 1;
                    let start = bounds[0] as usize;
                    let end = bounds[1] as usize;
                    let (idx, val) = (&l_index[start..end], &l_value[start..end]);
                    for (&j, &x) in idx.iter().zip(val) {
                        rhs_array[j as usize] -= pivot_multiplier * x;
                    }
                } else {
                    rhs_array[pivot_row] = 0.0;
                }
            }
            // Save the count
            rhs.count = rhs_count as HighsInt;
            factor_timer.stop(FactorFtranLowerSps, factor_timer_clock_pointer);
        } else {
            // Hyper-sparse solve
            factor_timer.start(FactorFtranLowerHyper, factor_timer_clock_pointer);
            solve_hyper(
                self.num_row,
                &self.l_pivot_lookup,
                &self.l_pivot_index,
                None,
                &self.l_start,
                &self.l_start[1..],
                &self.l_index,
                &self.l_value,
                rhs,
            );
            factor_timer.stop(FactorFtranLowerHyper, factor_timer_clock_pointer);
        }
        factor_timer.stop(FactorFtranLower, factor_timer_clock_pointer);
    }

    pub(crate) fn btran_l(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        let factor_timer = FactorTimer;
        factor_timer.start(FactorBtranLower, factor_timer_clock_pointer);

        // Determine style of solve
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row;
        let sparse_solve = rhs.count < 0 || current_density > kHyperCancel || expected_density > kHyperBtranL;
        let num_row = self.num_row;
        if sparse_solve {
            factor_timer.start(FactorBtranLowerSps, factor_timer_clock_pointer);
            let lr_start = &self.lr_start;
            let lr_index = &self.lr_index;
            let lr_value = &self.lr_value;
            // Visit only the pivots the solve can reach if they are few, in
            // the same decreasing order
            let num_reached = if rhs.count < 0 {
                -1
            } else {
                reached_pivots(
                    num_row,
                    &self.l_pivot_lookup,
                    lr_start,
                    &lr_start[1..],
                    lr_index,
                    rhs,
                    (kReachedPivotsLimit * num_row as f64) as HighsInt,
                )
            };
            let (iwork_head, reached) = rhs.iwork.split_at(num_row as usize);
            let _ = iwork_head;
            let rhs_index = &mut rhs.index[..];
            let rhs_array = &mut rhs.array[..];
            // Local accumulation of RHS count
            let mut rhs_count: usize = 0;
            // One bounds check covers a pivot's reads of both arrays
            let n = num_row as usize;
            let (l_pivot_index, lr_start) = (&self.l_pivot_index[..n], &lr_start[..=n]);
            let mut pivot = |i: usize| {
                let pivot_row = l_pivot_index[i] as usize;
                let pivot_multiplier = rhs_array[pivot_row];
                if pivot_multiplier.abs() > kHighsTiny {
                    rhs_index[rhs_count] = pivot_row as HighsInt;
                    rhs_count += 1;
                    rhs_array[pivot_row] = pivot_multiplier;
                    let start = lr_start[i] as usize;
                    let end = lr_start[i + 1] as usize;
                    let (idx, val) = (&lr_index[start..end], &lr_value[start..end]);
                    for (&j, &x) in idx.iter().zip(val) {
                        rhs_array[j as usize] -= pivot_multiplier * x;
                    }
                } else {
                    rhs_array[pivot_row] = 0.0;
                }
            };
            // One loop, so that `pivot` has one call site and is inlined as
            // the C++ lambda is; the order is the C++ one either way
            let reaching = num_reached >= 0;
            let n = if reaching { num_reached as usize } else { num_row as usize };
            for p in (0..n).rev() {
                pivot(if reaching { reached[p] as usize } else { p });
            }
            // Save the count
            rhs.count = rhs_count as HighsInt;
            factor_timer.stop(FactorBtranLowerSps, factor_timer_clock_pointer);
        } else {
            // Hyper-sparse solve
            factor_timer.start(FactorBtranLowerHyper, factor_timer_clock_pointer);
            solve_hyper(
                num_row,
                &self.l_pivot_lookup,
                &self.l_pivot_index,
                None,
                &self.lr_start,
                &self.lr_start[1..],
                &self.lr_index,
                &self.lr_value,
                rhs,
            );
            factor_timer.stop(FactorBtranLowerHyper, factor_timer_clock_pointer);
        }

        if self.update_method == kUpdateMethodApf {
            factor_timer.start(FactorBtranLowerAPF, factor_timer_clock_pointer);
            self.btran_apf(rhs);
            rhs.tight();
            rhs.pack();
            factor_timer.stop(FactorBtranLowerAPF, factor_timer_clock_pointer);
        }
        factor_timer.stop(FactorBtranLower, factor_timer_clock_pointer);
    }

    pub(crate) fn ftran_u(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        debug_assert!(rhs.count >= 0);
        let factor_timer = FactorTimer;
        factor_timer.start(FactorFtranUpper, factor_timer_clock_pointer);
        // The update part
        if self.update_method == kUpdateMethodFt {
            factor_timer.start(FactorFtranUpperFT, factor_timer_clock_pointer);
            self.ftran_ft(rhs);
            rhs.tight();
            rhs.pack();
            factor_timer.stop(FactorFtranUpperFT, factor_timer_clock_pointer);
        } else if self.update_method == kUpdateMethodMpf {
            factor_timer.start(FactorFtranUpperMPF, factor_timer_clock_pointer);
            self.ftran_mpf(rhs);
            rhs.tight();
            rhs.pack();
            factor_timer.stop(FactorFtranUpperMPF, factor_timer_clock_pointer);
        }

        // The regular part
        //
        // Determine style of solve
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row;
        let sparse_solve = rhs.count < 0 || current_density > kHyperCancel || expected_density > kHyperFtranU;
        let num_row = self.num_row;
        if sparse_solve {
            let use_clock = if current_density < 0.1 {
                FactorFtranUpperSps2
            } else if current_density < 0.5 {
                FactorFtranUpperSps1
            } else {
                FactorFtranUpperSps0
            };
            factor_timer.start(use_clock, factor_timer_clock_pointer);
            let mut rhs_synthetic_tick: f64 = 0.0;
            let rhs_index = &mut rhs.index[..];
            let rhs_array = &mut rhs.array[..];
            let u_start = &self.u_start;
            let u_end = &self.u_last_p;
            let u_index = &self.u_index;
            let u_value = &self.u_value;
            // Local accumulation of RHS count
            let mut rhs_count: usize = 0;
            // Transform
            let u_pivot_count = self.u_pivot_index.len() as HighsInt;
            //
            // Whether a pivot value is zero is hard to predict, so it only selects
            // what is stored and counted: the code branches only where there are
            // entries to subtract
            //
            // The per-pivot arrays share one length, so one bounds check covers
            // all four reads of a pivot. An index out of range still panics.
            let n = u_pivot_count as usize;
            let (u_pivot_index, u_pivot_value) = (&self.u_pivot_index[..n], &self.u_pivot_value[..n]);
            let (u_start, u_end) = (&u_start[..n], &u_end[..n]);
            let unit_end = self.u_unit_end as usize;
            // The quotient, or +0 when the value is zero
            let store_empty = |rhs_array: &mut [f64], rhs_index: &mut [HighsInt], rhs_count: &mut usize, row: usize, value: f64, quotient: f64| {
                let nonzero = (value.abs() > kHighsTiny) as u64;
                let bits = quotient.to_bits() & nonzero.wrapping_neg();
                rhs_array[row] = f64::from_bits(bits);
                rhs_index[*rhs_count] = row as HighsInt;
                *rhs_count += nonzero as usize;
            };
            for i_logic in (unit_end..u_pivot_count as usize).rev() {
                let pivot_row = u_pivot_index[i_logic];
                // Skip void
                if pivot_row == -1 {
                    continue;
                }
                // Normal part
                let pivot_row = pivot_row as usize;
                let value = rhs_array[pivot_row];
                let start = u_start[i_logic];
                let end = u_end[i_logic];
                if start < end {
                    if value.abs() > kHighsTiny {
                        let pivot_multiplier = value / u_pivot_value[i_logic];
                        rhs_index[rhs_count] = pivot_row as HighsInt;
                        rhs_count += 1;
                        rhs_array[pivot_row] = pivot_multiplier;
                        if i_logic as HighsInt >= num_row {
                            rhs_synthetic_tick += (end - start) as f64;
                        }
                        let (idx, val) = (&u_index[start as usize..end as usize], &u_value[start as usize..end as usize]);
                        for (&j, &x) in idx.iter().zip(val) {
                            rhs_array[j as usize] -= pivot_multiplier * x;
                        }
                    } else {
                        rhs_array[pivot_row] = 0.0;
                    }
                } else {
                    store_empty(rhs_array, rhs_index, &mut rhs_count, pivot_row, value, value / u_pivot_value[i_logic]);
                }
            }
            // The remaining pivots have no entries to subtract and divide by one.
            for &row in self.u_unit_rows.iter().rev() {
                let row = row as usize;
                let value = rhs_array[row];
                store_empty(rhs_array, rhs_index, &mut rhs_count, row, value, value);
            }
            // Save the count
            rhs.count = rhs_count as HighsInt;
            rhs.synthetic_tick += rhs_synthetic_tick * 15.0 + ((u_pivot_count - num_row) * 10) as f64;
            factor_timer.stop(use_clock, factor_timer_clock_pointer);
        } else {
            let use_clock = if current_density < 5e-6 {
                FactorFtranUpperHyper5
            } else if current_density < 1e-5 {
                FactorFtranUpperHyper4
            } else if current_density < 1e-4 {
                FactorFtranUpperHyper3
            } else if current_density < 1e-3 {
                FactorFtranUpperHyper2
            } else if current_density < 1e-2 {
                FactorFtranUpperHyper1
            } else {
                FactorFtranUpperHyper0
            };
            factor_timer.start(use_clock, factor_timer_clock_pointer);
            solve_hyper(
                num_row,
                &self.u_pivot_lookup,
                &self.u_pivot_index,
                Some(&self.u_pivot_value),
                &self.u_start,
                &self.u_last_p,
                &self.u_index,
                &self.u_value,
                rhs,
            );
            factor_timer.stop(use_clock, factor_timer_clock_pointer);
        }
        if self.update_method == kUpdateMethodPf {
            factor_timer.start(FactorFtranUpperPF, factor_timer_clock_pointer);
            self.ftran_pf(rhs);
            rhs.tight();
            rhs.pack();
            factor_timer.stop(FactorFtranUpperPF, factor_timer_clock_pointer);
        }
        factor_timer.stop(FactorFtranUpper, factor_timer_clock_pointer);
    }

    pub(crate) fn btran_u(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        let factor_timer = FactorTimer;
        factor_timer.start(FactorBtranUpper, factor_timer_clock_pointer);
        if self.update_method == kUpdateMethodPf {
            factor_timer.start(FactorBtranUpperPF, factor_timer_clock_pointer);
            self.btran_pf(rhs);
            factor_timer.stop(FactorBtranUpperPF, factor_timer_clock_pointer);
        }

        // The regular part
        //
        // Determine style of solve
        let current_density = 1.0 * rhs.count as f64 * self.inv_num_row;
        let sparse_solve = rhs.count < 0 || current_density > kHyperCancel || expected_density > kHyperBtranU;
        let num_row = self.num_row;
        if sparse_solve {
            factor_timer.start(FactorBtranUpperSps, factor_timer_clock_pointer);
            let mut rhs_synthetic_tick: f64 = 0.0;
            let ur_start = &self.ur_start;
            let ur_end = &self.ur_lastp;
            let ur_index = &self.ur_index;
            let ur_value = &self.ur_value;
            let u_pivot_count = self.u_pivot_index.len() as HighsInt;
            // Visit only the pivots the solve can reach if they are few
            let num_reached = if rhs.count < 0 {
                -1
            } else {
                reached_pivots(
                    num_row,
                    &self.u_pivot_lookup,
                    ur_start,
                    ur_end,
                    ur_index,
                    rhs,
                    (kReachedPivotsLimit * num_row as f64) as HighsInt,
                )
            };
            let reached = &rhs.iwork[num_row as usize..];
            let rhs_index = &mut rhs.index[..];
            let rhs_array = &mut rhs.array[..];
            let mut rhs_count: usize = 0;
            // The per-pivot arrays share one length, so one bounds check covers
            // all four reads of a pivot. An index out of range still panics.
            let np = u_pivot_count as usize;
            let (u_pivot_index, u_pivot_value) = (&self.u_pivot_index[..np], &self.u_pivot_value[..np]);
            let (ur_start, ur_end) = (&ur_start[..np], &ur_end[..np]);
            let mut pivot = |i_logic: usize| {
                let pivot_row = u_pivot_index[i_logic] as usize;
                let mut pivot_multiplier = rhs_array[pivot_row];
                if pivot_multiplier.abs() > kHighsTiny {
                    pivot_multiplier /= u_pivot_value[i_logic];
                    rhs_index[rhs_count] = pivot_row as HighsInt;
                    rhs_count += 1;
                    rhs_array[pivot_row] = pivot_multiplier;
                    let start = ur_start[i_logic];
                    let end = ur_end[i_logic];
                    if i_logic as HighsInt >= num_row {
                        rhs_synthetic_tick += (end - start) as f64;
                    }
                    let (idx, val) = (&ur_index[start as usize..end as usize], &ur_value[start as usize..end as usize]);
                    for (&j, &x) in idx.iter().zip(val) {
                        rhs_array[j as usize] -= pivot_multiplier * x;
                    }
                } else {
                    rhs_array[pivot_row] = 0.0;
                }
            };
            // One loop, so that `pivot` has one call site and is inlined as
            // the C++ lambda is; the order is the C++ one either way
            let reaching = num_reached >= 0;
            let n = if reaching { num_reached as usize } else { u_pivot_count as usize };
            for p in 0..n {
                let i_logic = if reaching { reached[p] as usize } else { p };
                // Skip void (only the full scan can meet one)
                if !reaching && u_pivot_index[i_logic] == -1 {
                    continue;
                }
                pivot(i_logic);
            }
            // Save the count
            rhs.count = rhs_count as HighsInt;
            rhs.synthetic_tick += rhs_synthetic_tick * 15.0 + ((u_pivot_count - num_row) * 10) as f64;
            factor_timer.stop(FactorBtranUpperSps, factor_timer_clock_pointer);
        } else {
            factor_timer.start(FactorBtranUpperHyper, factor_timer_clock_pointer);
            solve_hyper(
                num_row,
                &self.u_pivot_lookup,
                &self.u_pivot_index,
                Some(&self.u_pivot_value),
                &self.ur_start,
                &self.ur_lastp,
                &self.ur_index,
                &self.ur_value,
                rhs,
            );
            factor_timer.stop(FactorBtranUpperHyper, factor_timer_clock_pointer);
        }

        // The update part
        debug_assert!(rhs.count >= 0);
        if self.update_method == kUpdateMethodFt {
            factor_timer.start(FactorBtranUpperFT, factor_timer_clock_pointer);
            rhs.tight();
            rhs.pack();
            self.btran_ft(rhs);
            rhs.tight();
            factor_timer.stop(FactorBtranUpperFT, factor_timer_clock_pointer);
        }
        if self.update_method == kUpdateMethodMpf {
            factor_timer.start(FactorBtranUpperMPF, factor_timer_clock_pointer);
            rhs.tight();
            rhs.pack();
            self.btran_mpf(rhs);
            rhs.tight();
            factor_timer.stop(FactorBtranUpperMPF, factor_timer_clock_pointer);
        }
        factor_timer.stop(FactorBtranUpper, factor_timer_clock_pointer);
    }

    pub(crate) fn ftran_ft(&self, vector: &mut HVector) {
        debug_assert!(vector.count >= 0);
        let mut rhs_count = vector.count as usize;
        let rhs_index = &mut vector.index;
        let rhs_array = &mut vector.array;
        let pf_pivot_count = self.pf_pivot_index.len();
        let pf_start = &self.pf_start;
        let pf_index = &self.pf_index;
        let pf_value = &self.pf_value;
        for i in 0..pf_pivot_count {
            let i_row = self.pf_pivot_index[i] as usize;
            let value0 = rhs_array[i_row];
            let mut value1 = value0;
            let start = pf_start[i] as usize;
            let end = pf_start[i + 1] as usize;
            for (&j, &x) in pf_index[start..end].iter().zip(&pf_value[start..end]) {
                value1 -= rhs_array[j as usize] * x;
            }
            // This would skip the situation where they are both zeros
            if value0 != 0.0 || value1 != 0.0 {
                if value0 == 0.0 {
                    rhs_index[rhs_count] = i_row as HighsInt;
                    rhs_count += 1;
                }
                rhs_array[i_row] = if value1.abs() < kHighsTiny { kHighsZero } else { value1 };
            }
        }
        // Save count back
        vector.count = rhs_count as HighsInt;
        let pf_end = pf_start[pf_pivot_count];
        vector.synthetic_tick += (pf_pivot_count as HighsInt * 20 + pf_end * 5) as f64;
        if pf_end / (pf_pivot_count as HighsInt + 1) < 5 {
            vector.synthetic_tick += (pf_end * 5) as f64;
        }
    }

    pub(crate) fn btran_ft(&self, vector: &mut HVector) {
        debug_assert!(vector.count >= 0);
        let mut rhs_count = vector.count as usize;
        let rhs_index = &mut vector.index;
        let rhs_array = &mut vector.array;
        let pf_pivot_count = self.pf_pivot_index.len();
        let pf_start = &self.pf_start;
        let pf_index = &self.pf_index;
        let pf_value = &self.pf_value;
        // Apply row ETA backward
        let mut rhs_synthetic_tick: f64 = 0.0;
        for i in (0..pf_pivot_count).rev() {
            let pivot_row = self.pf_pivot_index[i] as usize;
            let pivot_multiplier = rhs_array[pivot_row];
            if pivot_multiplier != 0.0 {
                let start = pf_start[i] as usize;
                let end = pf_start[i + 1] as usize;
                rhs_synthetic_tick += (end - start) as f64;
                for k in start..end {
                    let i_row = pf_index[k] as usize;
                    let value0 = rhs_array[i_row];
                    let value1 = value0 - pivot_multiplier * pf_value[k];
                    if value0 == 0.0 {
                        rhs_index[rhs_count] = i_row as HighsInt;
                        rhs_count += 1;
                    }
                    rhs_array[i_row] = if value1.abs() < kHighsTiny { kHighsZero } else { value1 };
                }
            }
        }
        vector.synthetic_tick += rhs_synthetic_tick * 15.0 + (pf_pivot_count as HighsInt * 10) as f64;
        // Save count back
        vector.count = rhs_count as HighsInt;
    }

    pub(crate) fn ftran_pf(&self, vector: &mut HVector) {
        let pf_pivot_count = self.pf_pivot_index.len();
        let mut rhs_count = vector.count as usize;
        let rhs_index = &mut vector.index;
        let rhs_array = &mut vector.array;

        // Forwardly
        for i in 0..pf_pivot_count {
            let pivot_row = self.pf_pivot_index[i] as usize;
            let mut pivot_multiplier = rhs_array[pivot_row];
            if pivot_multiplier.abs() > kHighsTiny {
                pivot_multiplier /= self.pf_pivot_value[i];
                rhs_array[pivot_row] = pivot_multiplier;
                for k in self.pf_start[i] as usize..self.pf_start[i + 1] as usize {
                    let index = self.pf_index[k] as usize;
                    let value0 = rhs_array[index];
                    let value1 = value0 - pivot_multiplier * self.pf_value[k];
                    if value0 == 0.0 {
                        rhs_index[rhs_count] = index as HighsInt;
                        rhs_count += 1;
                    }
                    rhs_array[index] = if value1.abs() < kHighsTiny { kHighsZero } else { value1 };
                }
            }
        }

        // Save count
        vector.count = rhs_count as HighsInt;
    }

    pub(crate) fn btran_pf(&self, vector: &mut HVector) {
        let pf_pivot_count = self.pf_pivot_index.len();
        let mut rhs_count = vector.count as usize;
        let rhs_index = &mut vector.index;
        let rhs_array = &mut vector.array;

        // Backwardly
        for i in (0..pf_pivot_count).rev() {
            let pivot_row = self.pf_pivot_index[i] as usize;
            let mut pivot_multiplier = rhs_array[pivot_row];
            for k in self.pf_start[i] as usize..self.pf_start[i + 1] as usize {
                pivot_multiplier -= self.pf_value[k] * rhs_array[self.pf_index[k] as usize];
            }
            pivot_multiplier /= self.pf_pivot_value[i];

            if rhs_array[pivot_row] == 0.0 {
                rhs_index[rhs_count] = pivot_row as HighsInt;
                rhs_count += 1;
            }
            rhs_array[pivot_row] = if pivot_multiplier.abs() < kHighsTiny { 1e-100 } else { pivot_multiplier };
        }

        // Save count
        vector.count = rhs_count as HighsInt;
    }

    pub(crate) fn ftran_mpf(&self, vector: &mut HVector) {
        let mut rhs_count = vector.count;
        let pf_start = &self.pf_start;
        // Forwardly
        let pf_pivot_count = self.pf_pivot_value.len();
        for i in 0..pf_pivot_count {
            solve_matrix_t(
                pf_start[i * 2 + 1],
                pf_start[i * 2 + 2],
                pf_start[i * 2],
                pf_start[i * 2 + 1],
                &self.pf_index,
                &self.pf_value,
                self.pf_pivot_value[i],
                &mut rhs_count,
                &mut vector.index,
                &mut vector.array,
            );
        }
        // Remove cancellation
        vector.count = rhs_count;
    }

    pub(crate) fn btran_mpf(&self, vector: &mut HVector) {
        let mut rhs_count = vector.count;
        let pf_start = &self.pf_start;
        // Backwardly
        for i in (0..self.pf_pivot_value.len()).rev() {
            solve_matrix_t(
                pf_start[i * 2],
                pf_start[i * 2 + 1],
                pf_start[i * 2 + 1],
                pf_start[i * 2 + 2],
                &self.pf_index,
                &self.pf_value,
                self.pf_pivot_value[i],
                &mut rhs_count,
                &mut vector.index,
                &mut vector.array,
            );
        }
        // Remove cancellation
        vector.count = rhs_count;
    }

    pub(crate) fn ftran_apf(&self, vector: &mut HVector) {
        let mut rhs_count = vector.count;
        let pf_start = &self.pf_start;
        // Backwardly
        let pf_pivot_count = self.pf_pivot_value.len();
        for i in (0..pf_pivot_count).rev() {
            solve_matrix_t(
                pf_start[i * 2 + 1],
                pf_start[i * 2 + 2],
                pf_start[i * 2],
                pf_start[i * 2 + 1],
                &self.pf_index,
                &self.pf_value,
                self.pf_pivot_value[i],
                &mut rhs_count,
                &mut vector.index,
                &mut vector.array,
            );
        }
        // Remove cancellation
        vector.count = rhs_count;
    }

    pub(crate) fn btran_apf(&self, vector: &mut HVector) {
        let mut rhs_count = vector.count;
        let pf_start = &self.pf_start;
        // Forwardly
        let pf_pivot_count = self.pf_pivot_value.len();
        for i in 0..pf_pivot_count {
            solve_matrix_t(
                pf_start[i * 2],
                pf_start[i * 2 + 1],
                pf_start[i * 2 + 1],
                pf_start[i * 2 + 2],
                &self.pf_index,
                &self.pf_value,
                self.pf_pivot_value[i],
                &mut rhs_count,
                &mut vector.index,
                &mut vector.array,
            );
        }
        vector.count = rhs_count;
    }

    /// Move row i_logic of UR to the end if it has no space left, as in
    /// updateFT and updateCFT
    fn ur_make_space(&mut self, i_logic: usize) {
        if self.ur_space[i_logic] == 0 {
            // Make pointers
            let row_start = self.ur_start[i_logic];
            let row_count = self.ur_lastp[i_logic] - row_start;
            let new_start = self.ur_index.len() as HighsInt;
            let new_space = (row_count as f64 * 1.1 + 5.0) as HighsInt;

            // Check matrix UR
            self.ur_index.resize((new_start + new_space) as usize, 0);
            self.ur_value.resize((new_start + new_space) as usize, 0.0);

            // Move elements
            let i_from = row_start as usize;
            let i_end = (row_start + row_count) as usize;
            let i_to = new_start as usize;
            self.ur_index.copy_within(i_from..i_end, i_to);
            self.ur_value.copy_within(i_from..i_end, i_to);

            // Save new pointers
            self.ur_start[i_logic] = new_start;
            self.ur_lastp[i_logic] = new_start + row_count;
            self.ur_space[i_logic] = new_space - row_count;
        }
    }

    pub(crate) fn update_cft(&mut self, pivots: &[(&HVector, &HVector, HighsInt)]) {
        // In the major update loop, the prefix
        //
        // c(p) = current working pivot
        // p(p) = previous pivot  (0 =< pp < cp)
        let num_update = pivots.len();

        // Pivot related buffers
        let pf_np0 = self.pf_pivot_index.len();
        let mut p_logic = vec![0 as HighsInt; num_update];
        let mut p_value = vec![0.0f64; num_update];
        let mut p_alpha = vec![0.0f64; num_update];
        for (cp, &(aq, _, c_row)) in pivots.iter().enumerate() {
            let i_logic = self.u_pivot_lookup[c_row as usize];
            p_logic[cp] = i_logic;
            p_value[cp] = self.u_pivot_value[i_logic as usize];
            p_alpha[cp] = aq.array[c_row as usize];
        }

        // Temporary U pointers
        let mut t_start = vec![0 as HighsInt; num_update + 1];
        let mut t_pivot = vec![0.0f64; num_update];
        t_start[0] = self.u_index.len() as HighsInt;

        // Logically sorted previous row_ep
        let mut sorted_pp: Vec<(HighsInt, HighsInt)> = Vec::new();

        // Major update loop
        for (cp, &(aq, ep, row)) in pivots.iter().enumerate() {
            // 1. Expand partial FTRAN result to buffer
            self.iwork.clear();
            for i in 0..aq.pack_count as usize {
                let index = aq.pack_index[i];
                let value = aq.pack_value[i];
                self.iwork.push(index);
                self.dwork[index as usize] = value;
            }

            // 2. Update partial FTRAN result by recent FT matrix
            for pp in 0..cp {
                let p_row = pivots[pp].2 as usize;
                let mut value = self.dwork[p_row];
                let pf_pp = pp + pf_np0;
                for i in self.pf_start[pf_pp] as usize..self.pf_start[pf_pp + 1] as usize {
                    value -= self.dwork[self.pf_index[i] as usize] * self.pf_value[i];
                }
                self.iwork.push(p_row as HighsInt); // OK to duplicate
                self.dwork[p_row] = value;
            }

            // 3. Store the partial FTRAN result to matrix U
            let ppaq = self.dwork[row as usize]; // pivot of the partial aq
            self.dwork[row as usize] = 0.0;
            let u_start_x = t_start[cp];
            for n in 0..self.iwork.len() {
                let index = self.iwork[n] as usize;
                let value = self.dwork[index];
                self.dwork[index] = 0.0; // This effectively removes all duplication
                if value.abs() > kHighsTiny {
                    self.u_index.push(index as HighsInt);
                    self.u_value.push(value);
                }
            }
            let u_count_x = self.u_index.len() as HighsInt;
            t_start[cp + 1] = u_count_x;
            t_pivot[cp] = p_value[cp] * p_alpha[cp];

            // 4. Expand partial BTRAN result to buffer
            self.iwork.clear();
            for i in 0..ep.pack_count as usize {
                let index = ep.pack_index[i];
                let value = ep.pack_value[i];
                self.iwork.push(index);
                self.dwork[index as usize] = value;
            }

            // 5. Delete logical later rows (in logical order)
            for isort in 0..cp {
                let pp = sorted_pp[isort].1 as usize;
                let (_, previous_ep, previous_row) = pivots[pp];
                let p_row = previous_row as usize;
                let multiplier = -p_value[pp] * self.dwork[p_row];
                if self.dwork[p_row].abs() > kHighsTiny {
                    for i in 0..previous_ep.pack_count as usize {
                        let index = previous_ep.pack_index[i];
                        let value = previous_ep.pack_value[i];
                        self.iwork.push(index);
                        self.dwork[index as usize] += value * multiplier;
                    }
                }
                self.dwork[p_row] = 0.0; // Force to be 0
            }

            // 6. Update partial BTRAN result by recent U columns
            for pp in 0..cp {
                let kpivot = pivots[pp].2 as usize;
                let mut value = self.dwork[kpivot];
                for k in t_start[pp] as usize..t_start[pp + 1] as usize {
                    value -= self.dwork[self.u_index[k] as usize] * self.u_value[k];
                }
                value /= t_pivot[pp];
                self.iwork.push(kpivot as HighsInt);
                self.dwork[kpivot] = value; // Again OK to duplicate
            }

            // 6.x compute current alpha
            let mut thex = 0.0;
            for k in u_start_x as usize..u_count_x as usize {
                let index = self.u_index[k] as usize;
                let value = self.u_value[k];
                thex += self.dwork[index] * value;
            }
            t_pivot[cp] = ppaq + thex * p_value[cp];

            // 7. Store BTRAN result to FT elimination, update logic helper
            self.dwork[row as usize] = 0.0;
            let pivot_multiplier = -p_value[cp];
            for n in 0..self.iwork.len() {
                let index = self.iwork[n] as usize;
                let value = self.dwork[index];
                self.dwork[index] = 0.0;
                if value.abs() > kHighsTiny {
                    self.pf_index.push(index as HighsInt);
                    self.pf_value.push(value * pivot_multiplier);
                }
            }
            self.pf_pivot_index.push(row);
            self.u_total_x += self.pf_index.len() as HighsInt - *self.pf_start.last().unwrap();
            self.pf_start.push(self.pf_index.len() as HighsInt);

            // 8. Update the sorted ep
            sorted_pp.push((p_logic[cp], cp as HighsInt));
            // pdqsort of distinct pairs: any correct sort gives the same order
            sorted_pp.sort_unstable();
        }

        // Now modify the U matrix
        for cp in 0..num_update {
            // 1. Delete pivotal row from U
            let c_index = pivots[cp].2;
            let c_logic = p_logic[cp] as usize;
            self.u_total_x -= self.ur_lastp[c_logic] - self.ur_start[c_logic];
            for k in self.ur_start[c_logic] as usize..self.ur_lastp[c_logic] as usize {
                // Find the pivotal position
                let i_logic = self.u_pivot_lookup[self.ur_index[k] as usize] as usize;
                let mut i_find = self.u_start[i_logic];
                self.u_last_p[i_logic] -= 1;
                let i_last = self.u_last_p[i_logic];
                while i_find <= i_last {
                    if self.u_index[i_find as usize] == c_index {
                        break;
                    }
                    i_find += 1;
                }
                // Put last to find, and delete last
                self.u_index[i_find as usize] = self.u_index[i_last as usize];
                self.u_value[i_find as usize] = self.u_value[i_last as usize];
            }

            // 2. Delete pivotal column from UR
            self.u_total_x -= self.u_last_p[c_logic] - self.u_start[c_logic];
            for k in self.u_start[c_logic] as usize..self.u_last_p[c_logic] as usize {
                // Find the pivotal position
                let i_logic = self.u_pivot_lookup[self.u_index[k] as usize] as usize;
                let mut i_find = self.ur_start[i_logic];
                self.ur_lastp[i_logic] -= 1;
                let i_last = self.ur_lastp[i_logic];
                while i_find <= i_last {
                    if self.ur_index[i_find as usize] == c_index {
                        break;
                    }
                    i_find += 1;
                }
                // Put last to find, and delete last
                self.ur_space[i_logic] += 1;
                self.ur_index[i_find as usize] = self.ur_index[i_last as usize];
                self.ur_value[i_find as usize] = self.ur_value[i_last as usize];
            }

            // 3. Insert the (stored) partial FTRAN to the row matrix
            let u_start_x = t_start[cp];
            let u_end_x = t_start[cp + 1];
            self.u_total_x += u_end_x - u_start_x;
            // Store column as UR elements
            for k in u_start_x as usize..u_end_x as usize {
                // Which ETA file
                let i_logic = self.u_pivot_lookup[self.u_index[k] as usize] as usize;

                // Move row to the end if necessary
                self.ur_make_space(i_logic);

                // Put into the next available space
                self.ur_space[i_logic] -= 1;
                let i_put = self.ur_lastp[i_logic] as usize;
                self.ur_lastp[i_logic] += 1;
                self.ur_index[i_put] = c_index;
                self.ur_value[i_put] = self.u_value[k];
            }

            // 4. Save pointers
            self.u_start.push(u_start_x);
            self.u_last_p.push(u_end_x);

            let ur_start_c = self.ur_start[c_logic];
            self.ur_start.push(ur_start_c);
            self.ur_lastp.push(ur_start_c);
            let space = self.ur_space[c_logic] + self.ur_lastp[c_logic] - self.ur_start[c_logic];
            self.ur_space.push(space);

            self.void_pivot(c_logic as HighsInt);
            self.u_pivot_lookup[c_index as usize] = self.u_pivot_index.len() as HighsInt;
            self.u_pivot_index.push(c_index);
            self.u_pivot_value.push(t_pivot[cp]);
        }
    }

    pub(crate) fn update_ft(&mut self, aq: &HVector, ep: &HVector, i_row: HighsInt) {
        // Store pivot
        let p_logic = self.u_pivot_lookup[i_row as usize] as usize;
        let pivot = self.u_pivot_value[p_logic];
        let alpha = aq.array[i_row as usize];
        self.void_pivot(p_logic as HighsInt);

        // Delete pivotal row from U
        for k in self.ur_start[p_logic] as usize..self.ur_lastp[p_logic] as usize {
            // Find the pivotal position
            let i_logic = self.u_pivot_lookup[self.ur_index[k] as usize] as usize;
            let mut i_find = self.u_start[i_logic];
            self.u_last_p[i_logic] -= 1;
            let i_last = self.u_last_p[i_logic];
            while i_find <= i_last {
                if self.u_index[i_find as usize] == i_row {
                    break;
                }
                i_find += 1;
            }
            // Put last to find, and delete last
            self.u_index[i_find as usize] = self.u_index[i_last as usize];
            self.u_value[i_find as usize] = self.u_value[i_last as usize];
        }

        // Delete pivotal column from UR
        for k in self.u_start[p_logic] as usize..self.u_last_p[p_logic] as usize {
            // Find the pivotal position
            let i_logic = self.u_pivot_lookup[self.u_index[k] as usize] as usize;
            let mut i_find = self.ur_start[i_logic];
            self.ur_lastp[i_logic] -= 1;
            let i_last = self.ur_lastp[i_logic];
            while i_find <= i_last {
                if self.ur_index[i_find as usize] == i_row {
                    break;
                }
                i_find += 1;
            }
            // Put last to find, and delete last
            self.ur_space[i_logic] += 1;
            self.ur_index[i_find as usize] = self.ur_index[i_last as usize];
            self.ur_value[i_find as usize] = self.ur_value[i_last as usize];
        }

        // Store column to U
        self.u_start.push(self.u_index.len() as HighsInt);
        for i in 0..aq.pack_count as usize {
            if aq.pack_index[i] != i_row {
                self.u_index.push(aq.pack_index[i]);
                self.u_value.push(aq.pack_value[i]);
            }
        }
        self.u_last_p.push(self.u_index.len() as HighsInt);
        let u_start_x = *self.u_start.last().unwrap();
        let u_end_x = *self.u_last_p.last().unwrap();
        self.u_total_x += u_end_x - u_start_x + 1;

        // Store column as UR elements
        for k in u_start_x as usize..u_end_x as usize {
            // Which ETA file
            let i_logic = self.u_pivot_lookup[self.u_index[k] as usize] as usize;

            // Move row to the end if necessary
            self.ur_make_space(i_logic);

            // Put into the next available space
            self.ur_space[i_logic] -= 1;
            let i_put = self.ur_lastp[i_logic] as usize;
            self.ur_lastp[i_logic] += 1;
            self.ur_index[i_put] = i_row;
            self.ur_value[i_put] = self.u_value[k];
        }

        // Store UR pointers
        let ur_start_p = self.ur_start[p_logic];
        self.ur_start.push(ur_start_p);
        self.ur_lastp.push(ur_start_p);
        let space = self.ur_space[p_logic] + self.ur_lastp[p_logic] - self.ur_start[p_logic];
        self.ur_space.push(space);

        // Update pivot count
        self.u_pivot_lookup[i_row as usize] = self.u_pivot_index.len() as HighsInt;
        self.u_pivot_index.push(i_row);
        self.u_pivot_value.push(pivot * alpha);

        // Store row_ep as R matrix
        for i in 0..ep.pack_count as usize {
            if ep.pack_index[i] != i_row {
                self.pf_index.push(ep.pack_index[i]);
                self.pf_value.push(-ep.pack_value[i] * pivot);
            }
        }
        self.u_total_x += self.pf_index.len() as HighsInt - *self.pf_start.last().unwrap();

        // Store R matrix pivot
        self.pf_pivot_index.push(i_row);
        self.pf_start.push(self.pf_index.len() as HighsInt);

        // Update total countX
        self.u_total_x -= self.u_last_p[p_logic] - self.u_start[p_logic];
        self.u_total_x -= self.ur_lastp[p_logic] - self.ur_start[p_logic];
    }

    pub(crate) fn update_pf(&mut self, aq: &HVector, i_row: HighsInt, hint: &mut HighsInt) {
        // Copy the pivotal column
        for i in 0..aq.pack_count as usize {
            let index = aq.pack_index[i];
            let value = aq.pack_value[i];
            if index != i_row {
                self.pf_index.push(index);
                self.pf_value.push(value);
            }
        }

        // Save pivot
        self.pf_pivot_index.push(i_row);
        self.pf_pivot_value.push(aq.array[i_row as usize]);
        self.pf_start.push(self.pf_index.len() as HighsInt);

        // Check refactor
        self.u_total_x += aq.pack_count;
        if self.u_total_x > self.u_merit_x {
            *hint = 1;
        }
    }

    pub(crate) fn update_mpf(&mut self, aq: &HVector, ep: &HVector, i_row: HighsInt, hint: &mut HighsInt) {
        // Store elements
        for i in 0..aq.pack_count as usize {
            self.pf_index.push(aq.pack_index[i]);
            self.pf_value.push(aq.pack_value[i]);
        }
        let p_logic = self.u_pivot_lookup[i_row as usize] as usize;
        let u_start_x = self.u_start[p_logic] as usize;
        let u_end_x = self.u_start[p_logic + 1] as usize;
        for k in u_start_x..u_end_x {
            self.pf_index.push(self.u_index[k]);
            self.pf_value.push(-self.u_value[k]);
        }
        self.pf_index.push(i_row);
        self.pf_value.push(-self.u_pivot_value[p_logic]);
        self.pf_start.push(self.pf_index.len() as HighsInt);

        for i in 0..ep.pack_count as usize {
            self.pf_index.push(ep.pack_index[i]);
            self.pf_value.push(ep.pack_value[i]);
        }
        self.pf_start.push(self.pf_index.len() as HighsInt);

        // Store pivot
        self.pf_pivot_value.push(aq.array[i_row as usize]);

        // Refactor or not
        self.u_total_x += aq.pack_count + ep.pack_count;
        if self.u_total_x > self.u_merit_x {
            *hint = 1;
        }
    }

    fn update_apf(&mut self, aq: &HVector, ep: &HVector, i_row: HighsInt, matrix: FactorMatrix<'_>, variable_out: HighsInt) {
        // Store elements
        for i in 0..aq.pack_count as usize {
            self.pf_index.push(aq.pack_index[i]);
            self.pf_value.push(aq.pack_value[i]);
        }

        if variable_out >= self.num_col {
            self.pf_index.push(variable_out - self.num_col);
            self.pf_value.push(-1.0);
        } else {
            let col = variable_out as usize;
            for k in matrix.start[col] as usize..matrix.start[col + 1] as usize {
                let index = matrix.index[k];
                let value = matrix.value[k];
                self.pf_index.push(index);
                self.pf_value.push(-value);
            }
        }
        self.pf_start.push(self.pf_index.len() as HighsInt);

        for i in 0..ep.pack_count as usize {
            self.pf_index.push(ep.pack_index[i]);
            self.pf_value.push(ep.pack_value[i]);
        }
        self.pf_start.push(self.pf_index.len() as HighsInt);

        // Store pivot
        self.pf_pivot_value.push(aq.array[i_row as usize]);
    }

    pub fn get_invert(&self) -> InvertibleRepresentation {
        InvertibleRepresentation {
            l_pivot_index: self.l_pivot_index.clone(),
            l_pivot_lookup: self.l_pivot_lookup.clone(),
            l_start: self.l_start.clone(),
            l_index: self.l_index.clone(),
            l_value: self.l_value.clone(),
            lr_start: self.lr_start.clone(),
            lr_index: self.lr_index.clone(),
            lr_value: self.lr_value.clone(),
            u_pivot_lookup: self.u_pivot_lookup.clone(),
            u_pivot_index: self.u_pivot_index.clone(),
            u_pivot_value: self.u_pivot_value.clone(),
            u_start: self.u_start.clone(),
            u_last_p: self.u_last_p.clone(),
            u_index: self.u_index.clone(),
            u_value: self.u_value.clone(),
            ur_start: self.ur_start.clone(),
            ur_lastp: self.ur_lastp.clone(),
            ur_space: self.ur_space.clone(),
            ur_index: self.ur_index.clone(),
            ur_value: self.ur_value.clone(),
            pf_start: self.pf_start.clone(),
            pf_index: self.pf_index.clone(),
            pf_value: self.pf_value.clone(),
            pf_pivot_index: self.pf_pivot_index.clone(),
            pf_pivot_value: self.pf_pivot_value.clone(),
        }
    }

    pub fn set_invert(&mut self, invert: &InvertibleRepresentation) {
        self.l_pivot_index.clone_from(&invert.l_pivot_index);
        self.l_pivot_lookup.clone_from(&invert.l_pivot_lookup);
        self.l_start.clone_from(&invert.l_start);
        self.l_index.clone_from(&invert.l_index);
        self.l_value.clone_from(&invert.l_value);
        self.lr_start.clone_from(&invert.lr_start);
        self.lr_index.clone_from(&invert.lr_index);
        self.lr_value.clone_from(&invert.lr_value);

        self.u_pivot_lookup.clone_from(&invert.u_pivot_lookup);
        self.u_pivot_index.clone_from(&invert.u_pivot_index);
        self.u_pivot_value.clone_from(&invert.u_pivot_value);
        self.u_start.clone_from(&invert.u_start);
        self.u_last_p.clone_from(&invert.u_last_p);
        self.u_index.clone_from(&invert.u_index);
        self.u_value.clone_from(&invert.u_value);
        self.build_unit_rows();

        self.ur_start.clone_from(&invert.ur_start);
        self.ur_lastp.clone_from(&invert.ur_lastp);
        self.ur_space.clone_from(&invert.ur_space);
        self.ur_index.clone_from(&invert.ur_index);
        self.ur_value.clone_from(&invert.ur_value);
        self.pf_start.clone_from(&invert.pf_start);
        self.pf_index.clone_from(&invert.pf_index);
        self.pf_value.clone_from(&invert.pf_value);
        self.pf_pivot_index.clone_from(&invert.pf_pivot_index);
        self.pf_pivot_value.clone_from(&invert.pf_pivot_value);
    }
}

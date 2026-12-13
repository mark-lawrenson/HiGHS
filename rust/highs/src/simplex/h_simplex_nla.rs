//! Port of `highs/simplex/HSimplexNla.cpp`, `highs/simplex/HSimplexNla.h`.
//!
//! The C++ holds pointers to the LP, scale, basic index, options, timer and
//! analysis of its HEkk; so does this port (see the SAFETY note on the
//! struct). Its methods are private with HEkk, HEkkPrimal and HEkkDual as
//! friends; here they are pub.
use crate::lp_data::h_const::HighsDebugStatus;
use crate::lp_data::h_struct::HighsScale;
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::simplex::highs_simplex_analysis::HighsSimplexAnalysis;
use crate::simplex::simplex_struct::SimplexBasis;
use crate::util::h_factor::{HFactor, InvertibleRepresentation};
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_timer::HighsTimer;
use crate::util::h_factor_const::kUpdateMethodFt;
use crate::util::highs_utils::analyse_vector_values;

pub const kReportItemLimit: HighsInt = 25;
pub const kDensityForIndexing: f64 = 0.4;

#[derive(Debug, Clone, Default)]
pub struct ProductFormUpdate {
    pub valid_: bool,
    pub num_row_: HighsInt,
    pub update_count_: HighsInt,
    pub pivot_index_: Vec<HighsInt>,
    pub pivot_value_: Vec<f64>,
    pub start_: Vec<HighsInt>,
    pub index_: Vec<HighsInt>,
    pub value_: Vec<f64>,
}

#[derive(Debug, Clone, Default)]
pub struct SimplexIterate {
    pub valid_: bool,
    pub basis_: SimplexBasis,
    pub invert_: InvertibleRepresentation,
    pub dual_edge_weight_: Vec<f64>,
}

#[derive(Debug)]
pub struct HSimplexNla {
    // SAFETY: lp_, scale_, basic_index_, options_, timer_ and analysis_ point
    // into the HEkk (or its Highs) that owns this HSimplexNla, which outlives
    // it and resets them with set_pointers whenever they move.
    pub lp_: *const HighsLp,
    pub scale_: *const HighsScale,
    pub basic_index_: *mut HighsInt,
    pub options_: *const HighsOptions,
    pub timer_: *mut HighsTimer,
    pub analysis_: *mut HighsSimplexAnalysis,

    pub factor_: HFactor,

    pub report_: bool,
    pub build_synthetic_tick_: f64,

    pub update_: ProductFormUpdate,

    // Simplex iterate data
    pub simplex_iterate_: SimplexIterate,
}

// SAFETY: the raw pointers are only dereferenced by the thread that owns
// the HEkk, as in the C++.
unsafe impl Send for HSimplexNla {}
unsafe impl Sync for HSimplexNla {}

impl Default for HSimplexNla {
    fn default() -> Self {
        HSimplexNla {
            lp_: std::ptr::null(),
            scale_: std::ptr::null(),
            basic_index_: std::ptr::null_mut(),
            options_: std::ptr::null(),
            timer_: std::ptr::null_mut(),
            analysis_: std::ptr::null_mut(),
            factor_: HFactor::default(),
            report_: false,
            build_synthetic_tick_: 0.0,
            update_: ProductFormUpdate::default(),
            simplex_iterate_: SimplexIterate::default(),
        }
    }
}

impl HSimplexNla {
    #[allow(clippy::too_many_arguments)]
    pub fn setup(
        &mut self,
        lp: *const HighsLp,
        basic_index: *mut HighsInt,
        options: *const HighsOptions,
        timer: *mut HighsTimer,
        analysis: *mut HighsSimplexAnalysis,
        factor_a_matrix: &HighsSparseMatrix,
        factor_pivot_threshold: f64,
    ) {
        // SAFETY: see the struct
        self.set_lp_and_scale_pointers(lp);
        self.basic_index_ = basic_index;
        self.options_ = options;
        self.timer_ = timer;
        self.analysis_ = analysis;
        self.report_ = false;
        let lp = unsafe { &*self.lp_ };
        let options = unsafe { &*self.options_ };
        self.factor_.setup_general_raw(
            lp.num_col_,
            lp.num_row_,
            lp.num_row_,
            factor_a_matrix.start_.as_ptr(),
            factor_a_matrix.index_.as_ptr(),
            factor_a_matrix.value_.as_ptr(),
            self.basic_index_,
            factor_pivot_threshold,
            options.factor_pivot_tolerance,
            options.highs_debug_level,
            Some(&options.log_options),
            true,
            kUpdateMethodFt,
        );
        debug_assert!(self.debug_check_data("After HSimplexNla::setup") == HighsDebugStatus::kOk);
    }

    pub fn set_lp_and_scale_pointers(&mut self, lp: *const HighsLp) {
        self.lp_ = lp;
        self.scale_ = std::ptr::null();
        // SAFETY: see the struct
        let for_lp = unsafe { &*lp };
        if for_lp.scale_.has_scaling && !for_lp.is_scaled_ {
            self.scale_ = &for_lp.scale_;
        }
    }

    pub fn set_basic_index_pointers(&mut self, basic_index: *mut HighsInt) {
        self.basic_index_ = basic_index;
        self.factor_.basic_index = basic_index;
    }

    /// Null pointers (None) leave the current pointer unchanged
    pub fn set_pointers(
        &mut self,
        for_lp: *const HighsLp,
        factor_a_matrix: Option<&HighsSparseMatrix>,
        basic_index: *mut HighsInt,
        options: *const HighsOptions,
        timer: *mut HighsTimer,
        analysis: *mut HighsSimplexAnalysis,
    ) {
        self.set_lp_and_scale_pointers(for_lp);
        if let Some(factor_a_matrix) = factor_a_matrix {
            self.factor_.setup_matrix(factor_a_matrix);
        }
        if !basic_index.is_null() {
            self.set_basic_index_pointers(basic_index);
        }
        if !options.is_null() {
            self.options_ = options;
        }
        if !timer.is_null() {
            self.timer_ = timer;
        }
        if !analysis.is_null() {
            self.analysis_ = analysis;
        }
    }

    pub fn clear(&mut self) {
        self.lp_ = std::ptr::null();
        self.scale_ = std::ptr::null();
        self.basic_index_ = std::ptr::null_mut();
        self.options_ = std::ptr::null();
        self.timer_ = std::ptr::null_mut();
        self.analysis_ = std::ptr::null_mut();
        self.report_ = false;
        self.build_synthetic_tick_ = 0.0;
    }

    pub fn invert(&mut self) -> HighsInt {
        // SAFETY: analysis_ points into the owning HEkk, apart from factor_
        let analysis = unsafe { &*self.analysis_ };
        let mut factor_timer_clock_pointer: Option<&HighsTimerClock> = None;
        if analysis.analyse_factor_time {
            // The C++ asks for the clock of highs::parallel::thread_num(),
            // which is 0 on the thread that runs the simplex
            factor_timer_clock_pointer = analysis.get_thread_factor_timer_clock_pointer();
        }
        let rank_deficiency = self.factor_.build(factor_timer_clock_pointer);
        // Must not have timed out
        debug_assert!(rank_deficiency >= 0);
        self.build_synthetic_tick_ = self.factor_.build_synthetic_tick;
        rank_deficiency
    }

    pub fn btran(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        self.apply_basis_matrix_col_scale(rhs);
        self.btran_in_scaled_space(rhs, expected_density, factor_timer_clock_pointer);
        self.apply_basis_matrix_row_scale(rhs);
    }

    pub fn ftran(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        self.apply_basis_matrix_row_scale(rhs);
        self.ftran_in_scaled_space(rhs, expected_density, factor_timer_clock_pointer);
        self.apply_basis_matrix_col_scale(rhs);
    }

    pub fn btran_in_scaled_space(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        self.factor_.btran_call(rhs, expected_density, factor_timer_clock_pointer);
    }

    pub fn ftran_in_scaled_space(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        self.factor_.ftran_call(rhs, expected_density, factor_timer_clock_pointer);
    }

    /// One pivot or a PAMI batch in minor iteration order.
    pub fn update(&mut self, pivots: &[(&HVector, &HVector, HighsInt)], hint: &mut HighsInt) {
        let (aq, ep, mut pivot_row) = pivots[0];
        self.report_pack_value("  pack: aq Bf ", aq, false);
        self.report_pack_value("  pack: ep Bf ", ep, false);
        self.factor_.refactor_info_.clear();
        if self.update_.valid_ {
            *hint = self.update_.update(aq, &mut pivot_row);
        } else if pivots.len() > 1 {
            self.factor_.update_cft(pivots);
        } else {
            self.factor_.update(aq, ep, &[pivot_row], hint);
        }
    }

    pub fn put_invert(&mut self) {
        self.simplex_iterate_.valid_ = true;
        self.simplex_iterate_.invert_ = self.factor_.get_invert();
    }
    pub fn get_invert(&mut self) {
        self.factor_.set_invert(&self.simplex_iterate_.invert_);
    }

    pub fn transform_for_update(&self, column: &mut HVector, row_ep: &mut HVector, variable_in: HighsInt, row_out: HighsInt) {
        if self.scale_.is_null() {
            return;
        }
        let aq = column;
        let ep = row_ep;
        self.report_pack_value("pack aq Bf ", aq, false);
        let cq_scale_factor = self.variable_scale_factor(variable_in);
        for ix in 0..aq.pack_count as usize {
            aq.pack_value[ix] *= cq_scale_factor;
        }
        self.report_pack_value("pack aq Af ", aq, false);
        // Now focus on the pivot value, aq.array[row_out]
        let pivot_in_scaled_space = self.pivot_in_scaled_space(aq, variable_in, row_out);
        // First scale by cq
        aq.array[row_out as usize] *= cq_scale_factor;
        // Also have to unscale by cp
        let cp_scale_factor = self.basic_col_scale_factor(row_out);
        aq.array[row_out as usize] /= cp_scale_factor;
        debug_assert!(pivot_in_scaled_space == aq.array[row_out as usize]);
        let _ = pivot_in_scaled_space;
        // Hence packValue needs to be unscaled by cp
        for ix in 0..ep.pack_count as usize {
            ep.pack_value[ix] /= cp_scale_factor;
        }
    }
    pub fn variable_scale_factor(&self, i_var: HighsInt) -> f64 {
        if self.scale_.is_null() {
            return 1.0;
        }
        // SAFETY: see the struct
        let (lp, scale) = unsafe { (&*self.lp_, &*self.scale_) };
        if i_var < lp.num_col_ {
            scale.col[i_var as usize]
        } else {
            1.0 / scale.row[(i_var - lp.num_col_) as usize]
        }
    }
    pub fn basic_col_scale_factor(&self, i_col: HighsInt) -> f64 {
        if self.scale_.is_null() {
            return 1.0;
        }
        self.variable_scale_factor(self.basic_index_at(i_col))
    }
    pub fn pivot_in_scaled_space(&self, aq: &HVector, variable_in: HighsInt, row_out: HighsInt) -> f64 {
        aq.array[row_out as usize] * self.variable_scale_factor(variable_in)
            / self.variable_scale_factor(self.basic_index_at(row_out))
    }
    pub fn set_pivot_threshold(&mut self, new_pivot_threshold: f64) {
        self.factor_.set_pivot_threshold(new_pivot_threshold);
    }

    /// basic_index_[i] in the C++
    pub(crate) fn basic_index_at(&self, i: HighsInt) -> HighsInt {
        // SAFETY: see the struct
        unsafe { *self.basic_index_.add(i as usize) }
    }

    pub fn pass_lp_pointer(&mut self, lp: *const HighsLp) {
        self.lp_ = lp;
    }
    pub fn pass_scale_pointer(&mut self, scale: *const HighsScale) {
        self.scale_ = scale;
    }
    pub fn apply_basis_matrix_col_scale(&self, rhs: &mut HVector) {
        if self.scale_.is_null() {
            return;
        }
        // SAFETY: see the struct
        let (lp, scale) = unsafe { (&*self.lp_, &*self.scale_) };
        let col_scale = &scale.col;
        let row_scale = &scale.row;
        let mut to_entry: HighsInt = 0;
        let use_row_indices = self.sparse_loop_style(rhs.count, lp.num_row_, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_col = if use_row_indices { rhs.index[i_entry as usize] } else { i_entry };
            let i_var = self.basic_index_at(i_col);
            if i_var < lp.num_col_ {
                rhs.array[i_col as usize] *= col_scale[i_var as usize];
            } else {
                rhs.array[i_col as usize] /= row_scale[(i_var - lp.num_col_) as usize];
            }
        }
    }
    pub fn apply_basis_matrix_row_scale(&self, rhs: &mut HVector) {
        if self.scale_.is_null() {
            return;
        }
        // SAFETY: see the struct
        let (lp, scale) = unsafe { (&*self.lp_, &*self.scale_) };
        let row_scale = &scale.row;
        let mut to_entry: HighsInt = 0;
        let use_row_indices = self.sparse_loop_style(rhs.count, lp.num_row_, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_row = if use_row_indices { rhs.index[i_entry as usize] } else { i_entry } as usize;
            rhs.array[i_row] *= row_scale[i_row];
        }
    }
    pub fn unapply_basis_matrix_row_scale(&self, rhs: &mut HVector) {
        if self.scale_.is_null() {
            return;
        }
        // SAFETY: see the struct
        let (lp, scale) = unsafe { (&*self.lp_, &*self.scale_) };
        let row_scale = &scale.row;
        let mut to_entry: HighsInt = 0;
        let use_row_indices = self.sparse_loop_style(rhs.count, lp.num_row_, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_row = if use_row_indices { rhs.index[i_entry as usize] } else { i_entry } as usize;
            rhs.array[i_row] /= row_scale[i_row];
        }
    }
    pub fn row_ep2_norm_in_scaled_space(&self, i_row: HighsInt, row_ep: &HVector) -> f64 {
        if self.scale_.is_null() {
            return row_ep.norm2();
        }
        // SAFETY: see the struct
        let (lp, scale) = unsafe { (&*self.lp_, &*self.scale_) };
        let row_scale = &scale.row;
        // The C++ DSE_check, which is const false, is left out
        //
        // Determine the scaling that was applied to the unit RHS before
        // scaled BTRAN. This must be unapplied to all components of the
        // result.
        let col_scale_value = self.basic_col_scale_factor(i_row);
        // Now compute the 2-norm of row_ep in the scaled space, unapplying
        // the scaling that was applied after BTRAN
        let mut row_ep_2norm = 0.0;
        let mut to_entry: HighsInt = 0;
        let use_row_indices = self.sparse_loop_style(row_ep.count, lp.num_row_, &mut to_entry);
        for i_entry in 0..to_entry {
            let i_row = if use_row_indices { row_ep.index[i_entry as usize] } else { i_entry } as usize;
            let value_in_scaled_space = row_ep.array[i_row] / (row_scale[i_row] * col_scale_value);
            row_ep_2norm += value_in_scaled_space * value_in_scaled_space;
        }
        row_ep_2norm
    }
    pub fn add_cols(&mut self, updated_lp: *const HighsLp) {
        self.set_lp_and_scale_pointers(updated_lp);
    }
    pub fn add_rows(&mut self, updated_lp: *const HighsLp, basic_index: *mut HighsInt, scaled_ar_matrix: &HighsSparseMatrix) {
        self.set_lp_and_scale_pointers(updated_lp);
        self.set_basic_index_pointers(basic_index);
        self.factor_.add_rows(scaled_ar_matrix);
    }
    pub fn sparse_loop_style(&self, count: HighsInt, dim: HighsInt, to_entry: &mut HighsInt) -> bool {
        // Parameter to decide whether to use just the values in a HVector, or
        // use the indices of their nonzeros
        let use_indices = count >= 0 && (count as f64) < kDensityForIndexing * dim as f64;
        if use_indices {
            *to_entry = count;
        } else {
            *to_entry = dim;
        }
        use_indices
    }

    // Reporting: prints only
    pub fn report_vector(&self, message: &str, num_index: HighsInt, vector_value: &[f64], vector_index: &[HighsInt], force: bool) {
        if !self.report_ && !force {
            return;
        }
        debug_assert!(vector_value.len() as HighsInt >= num_index);
        if num_index <= 0 {
            return;
        }
        // SAFETY: see the struct
        let num_row = unsafe { (*self.lp_).num_row_ };
        if num_index > kReportItemLimit {
            analyse_vector_values(None, message, num_row, vector_value, true, "Unknown");
        } else {
            print!("{message}");
            for i_x in 0..num_index as usize {
                if i_x % 5 == 0 {
                    println!();
                }
                print!("[{:4} {}] ", vector_index[i_x], g11_4(vector_value[i_x]));
            }
            println!();
        }
    }
    pub fn report_array(&self, message: &str, vector: &HVector, force: bool) {
        self.report_array_offset(message, 0, vector, force);
    }
    /// The C++ overload of reportArray with an offset
    pub fn report_array_offset(&self, message: &str, offset: HighsInt, vector: &HVector, force: bool) {
        if !self.report_ && !force {
            return;
        }
        // SAFETY: see the struct
        let num_row = unsafe { (*self.lp_).num_row_ };
        if num_row > kReportItemLimit {
            self.report_array_sparse_offset(message, offset, vector, force);
        } else {
            print!("{message}");
            for i_row in 0..num_row {
                if i_row > 0 && i_row % 10 == 0 {
                    print!("\n                                 ");
                }
                print!("{} ", g11_4(vector.array[i_row as usize]));
            }
            println!();
        }
    }
    pub fn report_array_sparse(&self, message: &str, vector: &HVector, force: bool) {
        self.report_array_sparse_offset(message, 0, vector, force);
    }
    /// The C++ overload of reportArraySparse with an offset
    pub fn report_array_sparse_offset(&self, message: &str, offset: HighsInt, vector: &HVector, force: bool) {
        if !self.report_ && !force {
            return;
        }
        // SAFETY: see the struct
        let num_row = unsafe { (*self.lp_).num_row_ };
        if vector.count > kReportItemLimit {
            analyse_vector_values(None, message, num_row, &vector.array, true, "Unknown");
        } else if vector.count < num_row {
            let mut sorted_index = vector.index.clone();
            sorted_index[..vector.count as usize].sort_unstable();
            print!("{message}");
            for en in 0..vector.count as usize {
                let i_row = sorted_index[en];
                if en % 5 == 0 {
                    println!();
                }
                print!("[{:4} ", i_row);
                if offset != 0 {
                    print!("({:4})", offset + i_row);
                }
                print!("{}] ", g11_4(vector.array[i_row as usize]));
            }
        } else {
            if num_row > kReportItemLimit {
                analyse_vector_values(None, message, num_row, &vector.array, true, "Unknown");
                return;
            }
            print!("{message}");
            for i_row in 0..num_row as usize {
                if i_row % 5 == 0 {
                    println!();
                }
                print!("{} ", g11_4(vector.array[i_row]));
            }
        }
        println!();
    }
    pub fn report_pack_value(&self, message: &str, vector: &HVector, force: bool) {
        if !self.report_ && !force {
            return;
        }
        if vector.pack_count > kReportItemLimit {
            analyse_vector_values(None, message, vector.pack_count, &vector.pack_value[..vector.pack_count as usize], true, "Unknown");
            return;
        }
        print!("{message}");
        let mut sorted_index = vector.pack_index.clone();
        sorted_index[..vector.pack_count as usize].sort_unstable();
        for en in 0..vector.pack_count as usize {
            let i_row = sorted_index[en];
            if en % 5 == 0 {
                println!();
            }
            print!("[{:4} {}] ", i_row, g11_4(vector.pack_value[en]));
        }
        println!();
    }
}

/// C's `%11.4g`
pub(crate) fn g11_4(v: f64) -> String {
    format!("{:>11}", crate::io::highs_io::c_format_g(v, 4))
}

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
        todo!()
    }

    pub fn set_lp_and_scale_pointers(&mut self, lp: *const HighsLp) {
        todo!()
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
        todo!()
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
        todo!()
    }

    pub fn btran(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        todo!()
    }

    pub fn ftran(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        todo!()
    }

    pub fn btran_in_scaled_space(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        self.factor_.btran_call(rhs, expected_density, factor_timer_clock_pointer);
    }

    pub fn ftran_in_scaled_space(&self, rhs: &mut HVector, expected_density: f64, factor_timer_clock_pointer: Option<&HighsTimerClock>) {
        self.factor_.ftran_call(rhs, expected_density, factor_timer_clock_pointer);
    }

    /// i_row: the pivotal row, or one per linked update when aq.next is set
    pub fn update(&mut self, aq: &mut HVector, ep: &mut HVector, i_row: &[HighsInt], hint: &mut HighsInt) {
        todo!()
    }

    pub fn put_invert(&mut self) {
        todo!()
    }
    pub fn get_invert(&mut self) {
        todo!()
    }

    pub fn transform_for_update(&self, column: &mut HVector, row_ep: &mut HVector, variable_in: HighsInt, row_out: HighsInt) {
        todo!()
    }
    pub fn variable_scale_factor(&self, i_var: HighsInt) -> f64 {
        todo!()
    }
    pub fn basic_col_scale_factor(&self, i_col: HighsInt) -> f64 {
        todo!()
    }
    pub fn pivot_in_scaled_space(&self, aq: &HVector, variable_in: HighsInt, row_out: HighsInt) -> f64 {
        todo!()
    }
    pub fn set_pivot_threshold(&mut self, new_pivot_threshold: f64) {
        todo!()
    }

    pub fn pass_lp_pointer(&mut self, lp: *const HighsLp) {
        self.lp_ = lp;
    }
    pub fn pass_scale_pointer(&mut self, scale: *const HighsScale) {
        self.scale_ = scale;
    }
    pub fn apply_basis_matrix_col_scale(&self, rhs: &mut HVector) {
        todo!()
    }
    pub fn apply_basis_matrix_row_scale(&self, rhs: &mut HVector) {
        todo!()
    }
    pub fn unapply_basis_matrix_row_scale(&self, rhs: &mut HVector) {
        todo!()
    }
    pub fn row_ep2_norm_in_scaled_space(&self, i_row: HighsInt, row_ep: &HVector) -> f64 {
        todo!()
    }
    pub fn add_cols(&mut self, updated_lp: *const HighsLp) {
        todo!()
    }
    pub fn add_rows(&mut self, updated_lp: *const HighsLp, basic_index: *mut HighsInt, scaled_ar_matrix: &HighsSparseMatrix) {
        todo!()
    }
    pub fn sparse_loop_style(&self, count: HighsInt, dim: HighsInt, to_entry: &mut HighsInt) -> bool {
        todo!()
    }

    // Reporting: prints only
    pub fn report_vector(&self, message: &str, num_index: HighsInt, vector_value: &[f64], vector_index: &[HighsInt], force: bool) {
        todo!()
    }
    pub fn report_array(&self, message: &str, vector: &HVector, force: bool) {
        todo!()
    }
    /// The C++ overload of reportArray with an offset
    pub fn report_array_offset(&self, message: &str, offset: HighsInt, vector: &HVector, force: bool) {
        todo!()
    }
    pub fn report_array_sparse(&self, message: &str, vector: &HVector, force: bool) {
        todo!()
    }
    /// The C++ overload of reportArraySparse with an offset
    pub fn report_array_sparse_offset(&self, message: &str, offset: HighsInt, vector: &HVector, force: bool) {
        todo!()
    }
    pub fn report_pack_value(&self, message: &str, vector: &HVector, force: bool) {
        todo!()
    }
}

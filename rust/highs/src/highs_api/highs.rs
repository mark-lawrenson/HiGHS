//! Port of `highs/Highs.h`: the `Highs` class, its members and the public methods.
//!
//! The methods are defined in Highs.cpp, HighsInterface.cpp, HighsDeprecated.cpp
//! and other files of `lp_data`; until each is ported it is declared here with a
//! `todo!()` body. Overloads follow rust/PORTING.md: `pass_model` takes a HighsLp
//! or a HighsModel; the array overloads of passModel are `pass_model_arrays` (with
//! a Hessian) and `pass_mip`; index-collection overloads end in `_by_range`,
//! `_by_set` and `_by_mask`; `setBasis()` is `set_logical_basis`;
//! `setSolution(num_entries, index, value)` is `set_sparse_solution`; the C
//! callback overload of setCallback is `set_c_callback`. A pointer argument that
//! defaults to nullptr is an `Option`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::io::highs_io::*;
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::*;
use crate::lp_data::highs_callback::*;
use crate::lp_data::highs_callback_struct::*;
use crate::lp_data::highs_iis::HighsIis;
use crate::lp_data::highs_info::*;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::*;
use crate::lp_data::highs_ranging::HighsRanging;
use crate::lp_data::highs_run_data::*;
use crate::io::load_options::*;
use crate::lp_data::highs_status::*;
use crate::model::highs_hessian::HighsHessian;
use crate::model::highs_model::HighsModel;
use crate::presolve::i_crash::ICrashInfo;
use crate::presolve::presolve_component::PresolveComponent;
use crate::simplex::h_ekk::HEkk;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_timer::HighsTimer;

pub use crate::lp_data::highs::{HIGHS_GITHASH, HIGHS_VERSION_MAJOR, HIGHS_VERSION_MINOR, HIGHS_VERSION_PATCH};
use crate::lp_data::highs_lp_utils::{
    append_cols_to_lp_vectors, append_rows_to_lp_vectors, assess_bounds, assess_costs, change_lp_col_bounds, change_lp_costs,
    change_lp_integrality, change_lp_matrix_coeff, change_lp_row_bounds, delete_scale,
    get_sub_vectors, get_sub_vectors_transpose,
};
use crate::model::highs_hessian_utils::complete_hessian;
use crate::simplex::simplex_const::{
    kIllegalMoveValue, kNoRayIndex, kNonbasicFlagFalse, kNonbasicFlagTrue, kNonbasicMoveDn, kNonbasicMoveUp, kNonbasicMoveZe, LpAction,
};
use crate::util::highs_sort::{increasing_set_ok, sort_set_data};
use crate::util::highs_utils::{
    create_by_mask, create_by_range, create_by_set, data_size, double_user_data_not_null, highs_is_infinity, kIndexCollectionCreateIllegalSetDimension,
    kIndexCollectionCreateIllegalSetOrder, kIndexCollectionCreateIllegalSetSize, limits, ok, update_out_in_index, HighsIndexCollection,
};

// deleteBasisEntries, deleteBasisCols and deleteBasisRows (static in
// HighsInterface.cpp) and analyseSetCreateError (static in Highs.cpp): ported
// by mip-cuts in api's file by agreement.

fn delete_basis_entries(
    status: &mut Vec<HighsBasisStatus>,
    deleted_basic: &mut bool,
    deleted_nonbasic: &mut bool,
    index_collection: &HighsIndexCollection,
    entry_dim: HighsInt,
) {
    debug_assert!(ok(index_collection));
    debug_assert!(entry_dim as usize == status.len());
    let mut from_k: HighsInt = 0;
    let mut to_k: HighsInt = 0;
    limits(index_collection, &mut from_k, &mut to_k);
    if from_k > to_k {
        return;
    }

    let mut delete_from_entry: HighsInt = 0;
    let mut delete_to_entry: HighsInt = 0;
    let mut keep_from_entry: HighsInt = 0;
    let mut keep_to_entry: HighsInt = -1;
    let mut current_set_entry: HighsInt = 0;
    let mut new_num_entry: HighsInt = 0;
    *deleted_basic = false;
    *deleted_nonbasic = false;
    for k in from_k..=to_k {
        update_out_in_index(
            index_collection,
            &mut delete_from_entry,
            &mut delete_to_entry,
            &mut keep_from_entry,
            &mut keep_to_entry,
            &mut current_set_entry,
        );
        // Account for the initial entries being kept
        if k == from_k {
            new_num_entry = delete_from_entry;
        }
        // Identify whether a basic or a nonbasic entry has been deleted
        for entry in delete_from_entry..=delete_to_entry {
            if status[entry as usize] == HighsBasisStatus::kBasic {
                *deleted_basic = true;
            } else {
                *deleted_nonbasic = true;
            }
        }
        if delete_to_entry >= entry_dim - 1 {
            break;
        }
        for entry in keep_from_entry..=keep_to_entry {
            status[new_num_entry as usize] = status[entry as usize];
            new_num_entry += 1;
        }
        if keep_to_entry >= entry_dim - 1 {
            break;
        }
    }
    status.truncate(new_num_entry as usize);
}

fn delete_basis_cols(basis: &mut HighsBasis, index_collection: &HighsIndexCollection, original_num_col: HighsInt) {
    let mut deleted_basic = false;
    let mut deleted_nonbasic = false;
    delete_basis_entries(&mut basis.col_status, &mut deleted_basic, &mut deleted_nonbasic, index_collection, original_num_col);
    if deleted_basic {
        basis.valid = false;
    }
}

fn delete_basis_rows(basis: &mut HighsBasis, index_collection: &HighsIndexCollection, original_num_row: HighsInt) {
    let mut deleted_basic = false;
    let mut deleted_nonbasic = false;
    delete_basis_entries(&mut basis.row_status, &mut deleted_basic, &mut deleted_nonbasic, index_collection, original_num_row);
    if deleted_nonbasic {
        basis.valid = false;
    }
}

fn analyse_set_create_error(
    log_options: &HighsLogOptions,
    method: &str,
    create_error: HighsInt,
    ordered: bool,
    num_set_entries: HighsInt,
    set: &[HighsInt],
    dimension: HighsInt,
) -> HighsStatus {
    if create_error == kIndexCollectionCreateIllegalSetSize {
        highs_log_user(log_options, HighsLogType::kError, &format!("Set supplied to Highs::{method} has illegal size of {num_set_entries}\n"));
    } else if create_error == kIndexCollectionCreateIllegalSetOrder {
        if ordered {
            // Creating an index_collection data structure for the set
            // includes a test that the indices increase strictly. If this
            // is not the case then, since an increasing set was created
            // locally, it must contain duplicate entries. return with an
            // error
            highs_log_user(log_options, HighsLogType::kError, &format!("Set supplied to Highs::{method} contains duplicate entries\n"));
        } else {
            highs_log_user(log_options, HighsLogType::kError, &format!("Set supplied to Highs::{method} not ordered\n"));
        }
    } else if create_error < 0 {
        let illegal_set_index = -1 - create_error;
        let illegal_set_entry = set[illegal_set_index as usize];
        highs_log_user(
            log_options,
            HighsLogType::kError,
            &format!("Set supplied to Highs::{method} has entry {illegal_set_index} of {illegal_set_entry} out of range [0, {dimension})\n"),
        );
    }
    debug_assert!(create_error != kIndexCollectionCreateIllegalSetDimension);
    HighsStatus::kError
}

/// The members of the C++ `Highs`. `callback_.highs`, `ekk_instance_.options_` and
/// `.timer_` point into this struct. The C++ constructor sets `callback_(this)`;
/// a Rust constructor returns by value, so the pointers are set where the C++
/// uses them, and a `Highs` must not move while it solves.
pub struct Highs {
    pub solution_: HighsSolution,
    pub basis_: HighsBasis,
    pub icrash_info_: ICrashInfo,

    pub model_: HighsModel,
    pub multi_linear_objective_: Vec<HighsLinearObjective>,

    pub presolved_model_: HighsModel,
    pub timer_: HighsTimer,

    pub callback_: HighsCallback,
    pub options_: HighsOptions,
    pub info_: HighsInfo,
    pub run_data_: HighsRunData,
    pub ranging_: HighsRanging,
    pub iis_: HighsIis,
    pub saved_objective_and_solution_: Vec<HighsObjectiveSolution>,

    pub model_presolve_status_: HighsPresolveStatus,
    pub model_status_: HighsModelStatus,

    pub standard_form_valid_: bool,
    pub standard_form_offset_: f64,
    pub standard_form_cost_: Vec<f64>,
    pub standard_form_rhs_: Vec<f64>,
    pub standard_form_matrix_: HighsSparseMatrix,

    pub ekk_instance_: HEkk,
    pub presolve_log_: HighsPresolveLog,
    /// SAFETY: the user's profiling object, which the user keeps alive while it is set.
    pub profiling_: *mut HighsProfiling,
    pub max_threads_: HighsInt,
    pub optimize_model_running_: bool,
    pub model_mods_applied_: bool,
    pub debug_optimize_call_num_: HighsInt,
    pub presolve_: PresolveComponent,
}

impl Default for Highs {
    fn default() -> Self {
        Self::new()
    }
}

/// The C++ `static std::atomic<bool> header_logged` of `Highs::logHeader`.
static HEADER_LOGGED: AtomicBool = AtomicBool::new(false);

fn status_from_info(status: InfoStatus) -> HighsStatus {
    match status {
        InfoStatus::kOk => HighsStatus::kOk,
        InfoStatus::kUnavailable => HighsStatus::kWarning,
        _ => HighsStatus::kError,
    }
}

impl Highs {
    pub fn new() -> Highs {
        Highs {
            solution_: HighsSolution::default(),
            basis_: HighsBasis::default(),
            icrash_info_: ICrashInfo::default(),
            model_: HighsModel::default(),
            multi_linear_objective_: Vec::new(),
            presolved_model_: HighsModel::default(),
            timer_: HighsTimer::new(),
            callback_: HighsCallback::new(None),
            options_: HighsOptions::new(),
            info_: HighsInfo::new(),
            run_data_: HighsRunData::default(),
            ranging_: HighsRanging::default(),
            iis_: HighsIis::default(),
            saved_objective_and_solution_: Vec::new(),
            model_presolve_status_: HighsPresolveStatus::kNotPresolved,
            model_status_: HighsModelStatus::kNotset,
            standard_form_valid_: false,
            standard_form_offset_: 0.0,
            standard_form_cost_: Vec::new(),
            standard_form_rhs_: Vec::new(),
            standard_form_matrix_: HighsSparseMatrix::default(),
            ekk_instance_: HEkk::default(),
            presolve_log_: HighsPresolveLog::default(),
            profiling_: std::ptr::null_mut(),
            max_threads_: 0,
            optimize_model_running_: false,
            model_mods_applied_: false,
            debug_optimize_call_num_: 0,
            presolve_: PresolveComponent::default(),
        }
    }

    /// The C++ overloads of `setOptionValue` for bool, HighsInt, double,
    /// std::string and const char*.
    pub fn set_option_value(&mut self, option: &str, value: impl Into<OptionValue>) -> HighsStatus {
        let report_log_options = self.options_.log_options.clone();
        if set_local_option_value(&report_log_options, option, &mut self.options_, value) == OptionStatus::kOk {
            return self.option_change_action();
        }
        HighsStatus::kError
    }

    /// The C++ overloads of `getOptionValue` for bool, HighsInt, double and std::string.
    pub fn get_option_value<T: OptionValueOut>(&self, option: &str, value: &mut T) -> HighsStatus {
        if T::get_local_option_value(&self.options_.log_options, option, &self.options_, value) == OptionStatus::kOk {
            return HighsStatus::kOk;
        }
        HighsStatus::kError
    }

    /// Both C++ overloads (`HighsOptionType&` and `HighsOptionType*`).
    pub fn get_option_type(&self, option: &str, type_: &mut HighsOptionType) -> HighsStatus {
        if get_local_option_type(&self.options_.log_options, option, &self.options_, Some(type_)) == OptionStatus::kOk {
            return HighsStatus::kOk;
        }
        HighsStatus::kError
    }

    /// The C++ overloads of `getInfoValue` for HighsInt, int64_t and double.
    pub fn get_info_value<T: InfoValueOut>(&self, info: &str, value: &mut T) -> HighsStatus {
        self.log_header();
        status_from_info(get_local_info_value(&self.options_.log_options, info, self.info_.valid, &self.info_, value))
    }

    /// The C++ overloads of `getRunDataValue` for HighsInt, int64_t and double.
    pub fn get_run_data_value<T: RunDataValueOut>(&self, run_data: &str, value: &mut T) -> HighsStatus {
        self.log_header();
        match get_local_run_data_value(&self.options_.log_options, run_data, self.run_data_.valid, &self.run_data_, value) {
            RunDataStatus::kOk => HighsStatus::kOk,
            RunDataStatus::kUnavailable => HighsStatus::kWarning,
            _ => HighsStatus::kError,
        }
    }

    pub fn log_header(&self) {
        if !self.options_.output_flag {
            return;
        }
        // Mark the header as written before writing it: it goes through the
        // user's logging callback, which may call back into Highs (#3822)
        if HEADER_LOGGED.swap(true, Ordering::SeqCst) {
            return;
        }
        highs_log_header(&self.options_.log_options, self.options_.log_githash);
    }

    pub fn option_change_action(&mut self) -> HighsStatus {
        if self.iis_.valid_ && self.options_.iis_strategy != self.iis_.strategy_ {
            self.iis_.clear();
        }
        HighsStatus::kOk
    }

    /// `passModel(HighsModel)` and `passModel(HighsLp)`.
    pub fn pass_model(&mut self, model: impl Into<HighsModel>) -> HighsStatus {
        let model: HighsModel = model.into();
        self.log_header();
        // Possibly analyse the LP data
        if (kHighsAnalysisLevelModelData & self.options_.highs_analysis_level) != 0 {
            crate::lp_data::highs_lp_utils::analyse_lp(&self.options_.log_options, &model.lp_);
        }
        let mut return_status = HighsStatus::kOk;
        // Clear the incumbent model and any associated data
        self.clear_model();
        let HighsModel { lp_, hessian_ } = model;
        self.model_.lp_ = lp_;
        self.model_.hessian_ = hessian_;
        let log_options = self.options_.log_options.clone();

        let lp = &mut self.model_.lp_;
        if lp.num_col_ == 0 || lp.num_row_ == 0 {
            // Model constraint matrix has either no columns or no
            // rows. This isn't really a problem, so ignore any matrix data
            // and initialise an empty matrix
            highs_log_user(
                &log_options,
                HighsLogType::kInfo,
                "Model has either no columns or no rows, so ignoring user constraint matrix data and initialising empty matrix\n",
            );
            lp.a_matrix_.set_empty_colwise(lp.num_col_);
        } else if !lp.a_matrix_.format_ok() {
            // Check that the matrix format is OK
            self.clear_model();
            return HighsStatus::kError;
        }
        lp.origin_name_ = "User".to_string();
        lp.a_matrix_.name_ = "User matrix".to_string();
        debug_assert!(lp.a_matrix_.format_ok());
        // Dimensions in a_matrix_ may not be set, so take them from lp.
        lp.set_matrix_dimensions();
        // Residual scale factors may be present. ToDo Allow user-defined
        // scale factors to be passed
        debug_assert!(!lp.is_scaled_);
        debug_assert!(!lp.is_moved_);
        lp.reset_scale();
        // Check that the LP array dimensions are valid
        if !lp.legal_dimensions("passModel", &log_options) {
            self.clear_model();
            return HighsStatus::kError;
        }
        // Check that the Hessian format is valid
        if !self.model_.hessian_.format_ok() {
            self.clear_model();
            return HighsStatus::kError;
        }
        // Check validity of the LP, normalising its values
        let call_status = crate::lp_data::highs_lp_utils::assess_lp(&mut self.model_.lp_, &self.options_);
        return_status = interpret_call_status(&log_options, call_status, return_status, "assessLp");
        if return_status == HighsStatus::kError {
            self.clear_model();
            return HighsStatus::kError;
        }
        // Now legality of matrix is established, ensure that it is
        // column-wise
        self.model_.lp_.ensure_colwise();
        // Check that the Hessian dimension is compatible with the LP
        if self.model_.lp_hessian_dimensions_compatible(&log_options) == HighsStatus::kError {
            self.clear_model();
            return HighsStatus::kError;
        }
        // Check validity of any Hessian, normalising its entries
        let call_status =
            crate::model::highs_hessian_utils::assess_hessian(&mut self.model_.hessian_, &self.options_, None);
        return_status = interpret_call_status(&log_options, call_status, return_status, "assessHessian");
        if return_status == HighsStatus::kError {
            self.clear_model();
            return HighsStatus::kError;
        }
        let hessian = &mut self.model_.hessian_;
        if hessian.dim_ != 0 {
            // Clear any zero Hessian
            if hessian.num_nz() == 0 {
                highs_log_user(
                    &log_options,
                    HighsLogType::kInfo,
                    &format!("Hessian has dimension {} but no nonzeros, so is ignored\n", hessian.dim_),
                );
                hessian.clear();
            }
        }
        // Ensure that any non-zero Hessian of dimension less than the
        // number of columns in the model is completed with explicit zero
        // diagonal entries
        if self.model_.hessian_.dim_ != 0 {
            crate::model::highs_hessian_utils::complete_hessian(self.model_.lp_.num_col_, &mut self.model_.hessian_);
        }

        if self.options_.write_matrix_image {
            crate::util::highs_matrix_pic::write_lp_matrix_pic_to_file(&self.options_, "LpMatrix", &self.model_.lp_);
        }
        if self.options_.write_hessian_image {
            crate::util::highs_matrix_pic::write_hessian_pic_to_file(&self.options_, "Hessian", &self.model_.hessian_);
        }
        // Clear solver status, solution, basis and info associated with
        // any previous model; clear any HiGHS model object; create a HiGHS
        // model object for this LP
        let call_status = self.clear_solver();
        return_status = interpret_call_status(&log_options, call_status, return_status, "clearSolver");
        self.return_from_highs(return_status)
    }

    /// `passModel` with arrays and a Hessian (the C API's `Highs_passModel`).
    pub fn pass_model_arrays(
        &mut self,
        num_col: HighsInt,
        num_row: HighsInt,
        num_nz: HighsInt,
        q_num_nz: HighsInt,
        a_format: HighsInt,
        q_format: HighsInt,
        sense: HighsInt,
        offset: f64,
        col_cost: &[f64],
        col_lower: &[f64],
        col_upper: &[f64],
        row_lower: &[f64],
        row_upper: &[f64],
        a_start: &[HighsInt],
        a_index: &[HighsInt],
        a_value: &[f64],
        q_start: &[HighsInt],
        q_index: &[HighsInt],
        q_value: &[f64],
        integrality: Option<&[HighsInt]>,
    ) -> HighsStatus {
        self.log_header();
        for (count, name) in [(num_col, "num_col"), (num_row, "num_row"), (num_nz, "a_num_nz"), (q_num_nz, "q_num_nz")] {
            if count < 0 { return self.negative_argument_error("passModel", name); }
        }
        let (n, m, nz, qnz) = (num_col as usize, num_row as usize, num_nz as usize, q_num_nz as usize);
        let rowwise = nz > 0 && a_format == MatrixFormat::kRowwise as HighsInt;
        let vectors = if rowwise { m } else { n };
        for (len, required, name) in [
            (col_cost.len(), n, "costs"), (col_lower.len(), n, "col_lower"), (col_upper.len(), n, "col_upper"),
            (row_lower.len(), m, "row_lower"), (row_upper.len(), m, "row_upper"),
            (a_start.len(), if nz > 0 { vectors } else { 0 }, "a_start"),
            (a_index.len(), nz, "a_index"), (a_value.len(), nz, "a_value"),
            (q_start.len(), if qnz > 0 { n } else { 0 }, "q_start"),
            (q_index.len(), qnz, "q_index"), (q_value.len(), qnz, "q_value"),
        ] {
            if len < required { return self.null_argument_error("passModel", name); }
        }
        if nz > 0 && !rowwise && a_format != MatrixFormat::kColwise as HighsInt {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "Model has illegal constraint matrix format\n");
            return HighsStatus::kError;
        }
        if qnz > 0 && q_format != HessianFormat::kSquare as HighsInt && q_format != HessianFormat::kTriangular as HighsInt {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "Model has illegal Hessian matrix format\n");
            return HighsStatus::kError;
        }
        let mut model = HighsModel::default();
        let lp = &mut model.lp_;
        lp.num_col_ = num_col;
        lp.num_row_ = num_row;
        lp.col_cost_ = col_cost[..n].to_vec();
        lp.col_lower_ = col_lower[..n].to_vec();
        lp.col_upper_ = col_upper[..n].to_vec();
        lp.row_lower_ = row_lower[..m].to_vec();
        lp.row_upper_ = row_upper[..m].to_vec();
        let a = &mut lp.a_matrix_;
        if nz > 0 {
            if n == 0 || m == 0 { return HighsStatus::kError; }
            a.start_ = a_start[..vectors].to_vec();
            a.index_ = a_index[..nz].to_vec();
            a.value_ = a_value[..nz].to_vec();
        }
        a.start_.resize(vectors + 1, 0);
        a.start_[vectors] = num_nz;
        a.format_ = if rowwise { MatrixFormat::kRowwise } else { MatrixFormat::kColwise };
        lp.sense_ = if sense == ObjSense::kMaximize as HighsInt { ObjSense::kMaximize } else { ObjSense::kMinimize };
        lp.offset_ = offset;
        if let Some(types) = integrality {
            if types.len() < n { return self.null_argument_error("passModel", "integrality"); }
            for (i, &value) in types[..n].iter().enumerate() {
                let Some(kind) = HighsVarType::from_int(value) else {
                    let name = crate::lp_data::highs_lp_utils::highs_var_type_to_string(value);
                    highs_log_user(&self.options_.log_options, HighsLogType::kError,
                        &format!("Model has illegal integer value of {value} (type {name}) for integrality[{i}]\n"));
                    return HighsStatus::kError;
                };
                lp.integrality_.push(kind);
            }
        }
        if qnz > 0 {
            if n == 0 { return HighsStatus::kError; }
            let q = &mut model.hessian_;
            q.dim_ = num_col;
            q.format_ = if q_format == HessianFormat::kSquare as HighsInt { HessianFormat::kSquare } else { HessianFormat::kTriangular };
            q.start_ = q_start[..n].to_vec();
            q.start_.push(q_num_nz);
            q.index_ = q_index[..qnz].to_vec();
            q.value_ = q_value[..qnz].to_vec();
        }
        self.pass_model(model)
    }

    /// `passModel` with arrays and no Hessian (the C API's `Highs_passMip`, and
    /// `Highs_passLp` when integrality is None).
    pub fn pass_mip(
        &mut self,
        num_col: HighsInt,
        num_row: HighsInt,
        num_nz: HighsInt,
        a_format: HighsInt,
        sense: HighsInt,
        offset: f64,
        col_cost: &[f64],
        col_lower: &[f64],
        col_upper: &[f64],
        row_lower: &[f64],
        row_upper: &[f64],
        a_start: &[HighsInt],
        a_index: &[HighsInt],
        a_value: &[f64],
        integrality: Option<&[HighsInt]>,
    ) -> HighsStatus {
        self.log_header();
        self.pass_model_arrays(num_col, num_row, num_nz, 0, a_format, 0, sense, offset,
            col_cost, col_lower, col_upper, row_lower, row_upper, a_start, a_index, a_value,
            &[], &[], &[], integrality)
    }

    pub fn pass_hessian(&mut self, hessian: impl Into<HighsHessian>) -> HighsStatus {
        self.log_header();
        self.model_.hessian_ = hessian.into();
        let log = &self.options_.log_options;
        if self.model_.lp_hessian_dimensions_compatible(log) == HighsStatus::kError {
            self.model_.hessian_.clear();
            return HighsStatus::kError;
        }
        let hessian = &mut self.model_.hessian_;
        let status = interpret_call_status(log, hessian.assess(&self.options_, None), HighsStatus::kOk, "assessHessian");
        if status == HighsStatus::kError {
            hessian.clear();
            return status;
        }
        if hessian.dim_ != 0 && hessian.num_nz() == 0 {
            highs_log_user(log, HighsLogType::kInfo,
                &format!("Hessian has dimension {} but no nonzeros, so is ignored\n", hessian.dim_));
            hessian.clear();
        }
        if hessian.dim_ != 0 {
            crate::model::highs_hessian_utils::complete_hessian(self.model_.lp_.num_col_, hessian);
        }
        let call_status = self.clear_solver();
        self.return_from_highs(interpret_call_status(&self.options_.log_options, call_status, status, "clearSolver"))
    }

    /// `passHessian(dim, num_nz, format, start, index, value)` (the C API's `Highs_passHessian`).
    pub fn pass_hessian_arrays(&mut self, dim: HighsInt, num_nz: HighsInt, format: HighsInt, start: &[HighsInt], index: &[HighsInt], value: &[f64]) -> HighsStatus {
        self.log_header();
        if dim < 0 {
            return self.negative_argument_error("passHessian", "dim");
        }
        if num_nz < 0 {
            return self.negative_argument_error("passHessian", "num_nz");
        }
        let nz = num_nz as usize;
        if start.len() < dim as usize {
            return self.null_argument_error("passHessian", "start");
        }
        if index.len() < nz {
            return self.null_argument_error("passHessian", "index");
        }
        if value.len() < nz {
            return self.null_argument_error("passHessian", "value");
        }
        let mut hessian = HighsHessian::default();
        if format == HessianFormat::kSquare as HighsInt {
            hessian.format_ = HessianFormat::kSquare;
        } else if nz != 0 && format != HessianFormat::kTriangular as HighsInt {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "Model has illegal Hessian matrix format\n");
            return HighsStatus::kError;
        }
        hessian.dim_ = dim;
        if dim > 0 {
            hessian.start_ = start[..dim as usize].to_vec();
            hessian.start_.push(num_nz);
        }
        hessian.index_ = index[..nz].to_vec();
        hessian.value_ = value[..nz].to_vec();
        self.pass_hessian(hessian)
    }

    pub fn pass_hessian_oracle(
        &mut self,
        dim: HighsInt,
        oracle_call: Option<HighsHessianFunctionType>,
        oracle_data: *mut c_void,
        c_oracle_call: Option<HighsCHessianFunctionType>,
    ) -> HighsStatus {
        self.log_header();
        let log = &self.options_.log_options;
        if dim <= 0 {
            highs_log_user(log, HighsLogType::kWarning, &format!("Ignoring Hessian oracle data since dimension is {dim}\n"));
            return HighsStatus::kWarning;
        }
        let num_col = self.model_.lp_.num_col_;
        if dim != num_col {
            highs_log_user(log, HighsLogType::kError,
                &format!("Hessian oracle dimension is {dim}, but must be HighsLp::num_col_ = {num_col}\n"));
            return HighsStatus::kError;
        }
        let mut hessian = HighsHessian::default();
        let oracle = &mut hessian.oracle_;
        oracle.dim_ = dim;
        oracle.call_ = if let Some(call) = c_oracle_call.flatten() {
            Some(std::sync::Arc::new(move |kind, n, i, x, m, j, y, data| {
                // SAFETY: forward the oracle buffers unchanged to the caller's C callback.
                unsafe { call(kind, n, i, x, m, j, y, data) }
            }))
        } else {
            oracle_call
        };
        oracle.data_ = oracle_data;
        if oracle.call_.is_none() || !oracle.is_valid() {
            highs_log_user(log, HighsLogType::kError, "Cannot solve QP when Hessian oracle has no product call\n");
            return HighsStatus::kError;
        }
        self.model_.hessian_ = hessian;
        HighsStatus::kOk
    }

    pub fn set_callback(&mut self, user_callback: HighsCallbackFunctionType, user_callback_data: *mut c_void) -> HighsStatus {
        self.install_callback(Some(std::sync::Arc::new(std::sync::Mutex::new(user_callback))), user_callback_data)
    }

    pub fn set_shared_callback(&mut self, callback: &HighsCallback) -> HighsStatus {
        self.install_callback(callback.user_callback.clone(), callback.user_callback_data)
    }

    fn install_callback(&mut self, callback: Option<SharedCallback>, data: *mut c_void) -> HighsStatus {
        let this = self as *mut Highs;
        self.callback_.highs = this;
        self.callback_.data_in.highs = this;
        self.callback_.data_out.highs = this;
        self.callback_.clear();
        self.callback_.user_callback = callback.clone();
        self.callback_.user_callback_data = data;
        let log = &mut self.options_.log_options;
        log.user_callback = callback.map(|cb| -> crate::io::highs_io::HighsLogUserCallback {
            std::sync::Arc::new(move |log_type, message, data| {
                // A callback can itself issue a diagnostic (e.g. invalid user solution).
                // Never re-enter an FnMut that is still handling that event.
                let mut f = match cb.try_lock() {
                    Ok(f) => f,
                    Err(std::sync::TryLockError::WouldBlock) => return,
                    Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                };
                let out = HighsCallbackOutput { log_type, ..Default::default() };
                f(kCallbackLogging, message, &out, &mut HighsCallbackInput::default(), data);
            })
        });
        log.user_callback_data = data;
        log.user_callback_active = false;
        HighsStatus::kOk
    }

    pub fn set_c_callback(&mut self, c_callback: HighsCCallbackType, user_callback_data: *mut c_void) -> HighsStatus {
        let Some(callback) = c_callback else { return self.install_callback(None, user_callback_data) };
        self.set_callback(Box::new(move |kind, message, out, input, data| {
            let message = std::ffi::CString::new(message.split('\0').next().unwrap()).unwrap();
            let cc_out = out.to_data_out();
            let mut cc_in = input.to_data_in();
            if kind == kCallbackLogging {
                cc_in.cbdata = std::ptr::null_mut();
            }
            // SAFETY: the message and both views borrow live buffers for the duration of the C call.
            unsafe { callback(kind, message.as_ptr(), &cc_out, &mut cc_in, data) };
            if kind != kCallbackLogging {
                input.assign_from_data_in(&cc_in);
            }
        }), user_callback_data)
    }

    /// Deprecated
    pub fn set_log_callback(&mut self, user_log_callback: HighsUserLogCallback, user_log_callback_data: *mut c_void) -> HighsStatus {
        self.deprecation_message("setLogCallback", "setCallback");
        self.options_.log_options.user_log_callback = Some(user_log_callback);
        self.options_.log_options.user_log_callback_data = user_log_callback_data;
        HighsStatus::kOk
    }

    /// Deprecated: `setHighsOptionValue` for every value type.
    pub fn set_highs_option_value(&mut self, option: &str, value: impl Into<OptionValue>) -> HighsStatus {
        self.deprecation_message("setHighsOptionValue", "setOptionValue");
        self.set_option_value(option, value)
    }

    /// Deprecated: `getHighsOptionValue` for every value type.
    pub fn get_highs_option_value<T: OptionValueOut>(&self, option: &str, value: &mut T) -> HighsStatus {
        self.deprecation_message("getHighsOptionValue", "getOptionValue");
        self.get_option_value(option, value)
    }

    /// Deprecated: `getHighsInfoValue` for HighsInt and double.
    pub fn get_highs_info_value<T: InfoValueOut>(&self, info: &str, value: &mut T) -> HighsStatus {
        self.deprecation_message("getHighsInfoValue", "getInfoValue");
        self.get_info_value(info, value)
    }

    pub fn version(&self) -> String {
        highs_version()
    }

    pub fn version_major(&self) -> HighsInt {
        highs_version_major()
    }

    pub fn version_minor(&self) -> HighsInt {
        highs_version_minor()
    }

    pub fn version_patch(&self) -> HighsInt {
        highs_version_patch()
    }

    pub fn githash(&self) -> String {
        highs_githash().to_string()
    }

    pub fn get_third_party_notice(&self) -> String {
        use crate::highs_api::highs_external_api::{HighsExternalApi, highs_extras};
        HighsExternalApi::get_third_party_notice::<highs_extras::all>()
    }

    pub fn clear(&mut self) -> HighsStatus {
        self.reset_options();
        self.clear_model()
    }

    pub fn clear_model(&mut self) -> HighsStatus {
        self.model_.clear();
        self.multi_linear_objective_.clear();
        self.saved_objective_and_solution_.clear();
        self.clear_solver()
    }

    pub fn clear_solver(&mut self) -> HighsStatus {
        self.clear_derived_model_properties();
        self.invalidate_solver_data();
        self.ekk_instance_.clear();
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn clear_solver_dual_data(&mut self) -> HighsStatus {
        self.clear_derived_model_properties();
        self.invalidate_solver_dual_data();
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn clear_derived_model_properties(&mut self) {
        self.clear_presolve();
        self.clear_standard_form_lp();
        self.clear_ray_records();
    }

    pub fn clear_presolve(&mut self) {
        self.model_presolve_status_ = HighsPresolveStatus::kNotPresolved;
        self.presolved_model_.clear();
        self.presolve_.clear();
    }

    pub fn clear_standard_form_lp(&mut self) {
        self.standard_form_valid_ = false;
        self.standard_form_offset_ = 0.0;
        self.standard_form_cost_.clear();
        self.standard_form_rhs_.clear();
        self.standard_form_matrix_.clear();
    }

    pub fn clear_ray_records(&mut self) {
        self.ekk_instance_.clear_ray_records();
    }

    pub fn invalidate_solver_data(&mut self) {
        self.invalidate_solver_dual_data();
        self.invalidate_solution();
        self.invalidate_basis();
        self.invalidate_ekk();
        self.clear_iis();
    }

    pub fn invalidate_solver_dual_data(&mut self) {
        self.invalidate_model_status();
        self.invalidate_ranging();
        self.invalidate_info();
        self.invalidate_run_data();
    }

    pub fn invalidate_model_status_and_info(&mut self) {
        self.invalidate_model_status();
        self.invalidate_ranging();
        self.invalidate_info();
        self.invalidate_run_data();
        self.clear_iis();
    }

    pub fn invalidate_model_status(&mut self) {
        self.model_status_ = HighsModelStatus::kNotset;
    }

    pub fn invalidate_solution(&mut self) {
        self.info_.primal_solution_status = kSolutionStatusNone;
        self.info_.dual_solution_status = kSolutionStatusNone;
        self.info_.num_primal_infeasibilities = kHighsIllegalInfeasibilityCount;
        self.info_.max_primal_infeasibility = kHighsIllegalInfeasibilityMeasure;
        self.info_.sum_primal_infeasibilities = kHighsIllegalInfeasibilityMeasure;
        self.info_.num_dual_infeasibilities = kHighsIllegalInfeasibilityCount;
        self.info_.max_dual_infeasibility = kHighsIllegalInfeasibilityMeasure;
        self.info_.sum_dual_infeasibilities = kHighsIllegalInfeasibilityMeasure;
        self.solution_.invalidate();
    }

    pub fn invalidate_basis(&mut self) {
        self.info_.basis_validity = kBasisValidityInvalid;
        self.basis_.invalidate();
    }

    pub fn invalidate_info(&mut self) {
        self.info_.invalidate();
    }

    pub fn invalidate_run_data(&mut self) {
        self.run_data_.invalidate();
    }

    pub fn invalidate_ranging(&mut self) {
        self.ranging_.invalidate();
    }

    pub fn invalidate_ekk(&mut self) {
        self.ekk_instance_.invalidate();
    }

    pub fn clear_iis(&mut self) {
        self.iis_.clear();
    }

    pub fn force_highs_solution_basis_size(&mut self) {
        let num_col = self.model_.lp_.num_col_ as usize;
        let num_row = self.model_.lp_.num_row_ as usize;
        // Ensure that the HiGHS solution vectors are the right size
        if self.solution_.col_value.len() < num_col || self.solution_.row_value.len() < num_row {
            self.solution_.value_valid = false;
            self.info_.primal_solution_status = kSolutionStatusNone;
        }
        self.solution_.col_value.resize(num_col, 0.0);
        self.solution_.row_value.resize(num_row, 0.0);
        if self.solution_.col_dual.len() < num_col || self.solution_.row_dual.len() < num_row {
            self.solution_.dual_valid = false;
            self.info_.dual_solution_status = kSolutionStatusNone;
        }
        self.solution_.col_dual.resize(num_col, 0.0);
        self.solution_.row_dual.resize(num_row, 0.0);
        // Ensure that the HiGHS basis vectors are the right size,
        // invalidating the basis if they aren't
        if self.basis_.col_status.len() != num_col || self.basis_.row_status.len() != num_row {
            self.basis_.valid = false;
            self.basis_.useful = false;
            self.info_.basis_validity = kBasisValidityInvalid;
        }
        self.basis_.col_status.resize(num_col, HighsBasisStatus::kNonbasic);
        self.basis_.row_status.resize(num_row, HighsBasisStatus::kBasic);
    }

    pub fn release_memory(&mut self) -> HighsStatus {
        self.clear_model();
        self.saved_objective_and_solution_.shrink_to_fit();
        self.solution_.clear();
        self.solution_.col_value.shrink_to_fit();
        self.solution_.col_dual.shrink_to_fit();
        self.solution_.row_value.shrink_to_fit();
        self.solution_.row_dual.shrink_to_fit();
        self.basis_.clear();
        self.basis_.col_status.shrink_to_fit();
        self.basis_.row_status.shrink_to_fit();
        self.ranging_ = HighsRanging::default();
        self.iis_.clear();
        self.standard_form_cost_.shrink_to_fit();
        self.standard_form_rhs_.shrink_to_fit();
        self.timer_.zero_all_clocks();
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn check_hessian_oracle(&self, exit_on_first_error: bool) -> HighsStatus {
        self.log_header();
        self.model_.hessian_.check_oracle(&self.options_.log_options, exit_on_first_error)
    }

    pub fn pass_linear_objectives(&mut self, num_linear_objective: HighsInt, objectives: &[HighsLinearObjective]) -> HighsStatus {
        self.log_header();
        if num_linear_objective < 0 {
            return HighsStatus::kOk;
        }
        let Some(objectives) = objectives.get(..num_linear_objective as usize) else {
            return self.null_argument_error("passLinearObjectives", "linear_objective");
        };
        self.multi_linear_objective_.clear();
        for (i, objective) in objectives.iter().enumerate() {
            if self.add_linear_objective(objective, i as HighsInt) != HighsStatus::kOk {
                return HighsStatus::kError;
            }
        }
        HighsStatus::kOk
    }

    pub fn add_linear_objective(&mut self, linear_objective: &HighsLinearObjective, i_obj: HighsInt) -> HighsStatus {
        self.log_header();
        if self.model_.is_qp() {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "Cannot define additional linear objective for QP\n");
            return HighsStatus::kError;
        }
        let n = linear_objective.coefficients.len();
        if n != self.model_.lp_.num_col_ as usize {
            let label = if i_obj >= 0 { i_obj.to_string() } else { String::new() };
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                &format!("Coefficient vector for linear objective {label} has size {n} != {} = lp.num_col_\n", self.model_.lp_.num_col_));
            return HighsStatus::kError;
        }
        if !self.options_.blend_multi_objectives && self.has_repeated_linear_objective_priorities(Some(linear_objective)) {
            return HighsStatus::kError;
        }
        self.multi_linear_objective_.push(linear_objective.clone());
        HighsStatus::kOk
    }

    fn has_repeated_linear_objective_priorities(&self, additional: Option<&HighsLinearObjective>) -> bool {
        for (i, objective) in self.multi_linear_objective_.iter().enumerate() {
            if self.multi_linear_objective_[i + 1..].iter().chain(additional).any(|other| other.priority == objective.priority) {
                highs_log_user(&self.options_.log_options, HighsLogType::kError,
                    "Repeated priorities for lexicographic optimization is illegal\n");
                return true;
            }
        }
        false
    }

    pub fn get_num_linear_objectives(&self) -> HighsInt {
        self.multi_linear_objective_.len() as HighsInt
    }

    pub fn get_linear_objective(&self, idx: HighsInt) -> &HighsLinearObjective {
        &self.multi_linear_objective_[idx as usize]
    }

    pub fn clear_linear_objectives(&mut self) -> HighsStatus {
        self.log_header();
        self.multi_linear_objective_.clear();
        HighsStatus::kOk
    }

    pub fn pass_col_name(&mut self, col: HighsInt, name: &str) -> HighsStatus {
        self.pass_col_or_row_name(true, col, name)
    }

    pub fn pass_row_name(&mut self, row: HighsInt, name: &str) -> HighsStatus {
        self.pass_col_or_row_name(false, row, name)
    }

    fn pass_col_or_row_name(&mut self, is_col: bool, index: HighsInt, name: &str) -> HighsStatus {
        self.log_header();
        let lp = &mut self.model_.lp_;
        let (kind, short, count, names, hash) = if is_col {
            ("column", "col", lp.num_col_, &mut lp.col_names_, &mut lp.col_hash_)
        } else {
            ("row", "row", lp.num_row_, &mut lp.row_names_, &mut lp.row_hash_)
        };
        let log = &self.options_.log_options;
        if index < 0 || index >= count {
            highs_log_user(log, HighsLogType::kError,
                &format!("Index {index} for {kind} name \"{name}\" is outside the range [0, num_{short} = {count})\n"));
            return HighsStatus::kError;
        }
        if name.is_empty() {
            highs_log_user(log, HighsLogType::kError, &format!("Cannot define empty {kind} names\n"));
            return HighsStatus::kError;
        }
        names.resize(count as usize, String::new());
        if hash.size() == 0 {
            hash.form(names);
        }
        let duplicate = hash.update_finds_duplicate(index, &names[index as usize], name);
        if duplicate {
            highs_log_user(log, HighsLogType::kWarning,
                &format!("Name \"{name}\" passed for {kind} {index} is a duplicate, but accepted\n"));
        }
        names[index as usize] = name.to_owned();
        debug_assert!(hash.ok(names));
        if duplicate { HighsStatus::kWarning } else { HighsStatus::kOk }
    }

    pub fn pass_model_name(&mut self, name: &str) -> HighsStatus {
        self.log_header();
        self.model_.lp_.model_name_ = name.to_owned();
        HighsStatus::kOk
    }

    pub fn read_model(&mut self, filename: &str) -> HighsStatus {
        use crate::io::filereader::{extract_model_name, get_filereader, interpret_filereader_retcode, FilereaderRetcode};
        self.log_header();
        let mut return_status = HighsStatus::kOk;
        let Some(mut reader) = get_filereader(&self.options_.log_options, filename) else {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Model file {} not supported\n", filename),
            );
            return HighsStatus::kError;
        };

        let mut model = HighsModel::default();
        let call_code = reader.read_model_from_file(&self.options_, filename, &mut model);
        drop(reader);
        if call_code != FilereaderRetcode::kOk {
            interpret_filereader_retcode(&self.options_.log_options, filename, call_code);
            let call_status =
                if call_code == FilereaderRetcode::kWarning { HighsStatus::kWarning } else { HighsStatus::kError };
            return_status =
                interpret_call_status(&self.options_.log_options, call_status, return_status, "readModelFromFile");
            if return_status == HighsStatus::kError {
                return return_status;
            }
        }
        model.lp_.model_name_ = extract_model_name(filename);
        // remove_rows_of_count_1 is false in the C++
        let call_status = self.pass_model(model);
        return_status = interpret_call_status(&self.options_.log_options, call_status, return_status, "passModel");
        self.return_from_highs(return_status)
    }

    pub fn read_basis(&mut self, filename: &str) -> HighsStatus {
        // Ported by factor
        self.log_header();
        let mut return_status = HighsStatus::kOk;
        // Try to read basis file into read_basis
        let mut read_basis = self.basis_.clone();
        return_status = interpret_call_status(
            &self.options_.log_options,
            crate::lp_data::highs_lp_utils::read_basis_file(
                &self.options_.log_options,
                &mut self.model_.lp_,
                &mut read_basis,
                filename,
            ),
            return_status,
            "readBasis",
        );
        if return_status != HighsStatus::kOk {
            return return_status;
        }
        // Basis read OK: check whether it's consistent with the LP
        if !crate::lp_data::highs_solution::is_basis_consistent(&self.model_.lp_, &read_basis) {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "readBasis: invalid basis\n");
            return HighsStatus::kError;
        }
        // Update the HiGHS basis and invalidate any simplex basis for the model
        self.basis_ = read_basis;
        self.basis_.valid = true;
        self.basis_.useful = true;
        // Follow implications of a new HiGHS basis
        self.new_highs_basis();
        HighsStatus::kOk
    }

    pub fn matrix_image(&self, matrix_image_filename: &str, hessian_image_filename: &str) -> HighsStatus {
        use crate::util::highs_matrix_pic::{write_hessian_pic_to_file, write_lp_matrix_pic_to_file};
        self.log_header();
        if !matrix_image_filename.is_empty() {
            let status = write_lp_matrix_pic_to_file(&self.options_, matrix_image_filename, &self.model_.lp_);
            if status != HighsStatus::kOk {
                return status;
            }
        }
        if !hessian_image_filename.is_empty() {
            return write_hessian_pic_to_file(&self.options_, hessian_image_filename, &self.model_.hessian_);
        }
        HighsStatus::kOk
    }

    pub fn presolve(&mut self) -> HighsStatus {
        use HighsPresolveStatus::*;
        self.log_header();
        if self.model_.needs_mods(self.options_.infinite_cost) {
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                "Model contains infinite costs or semi-variables, so cannot be presolved independently\n");
            return HighsStatus::kError;
        }
        if self.model_.is_qp() {
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                "Model is a QP, for which no presolve techniques are implemented\n");
            return HighsStatus::kError;
        }
        self.report_model_stats();
        self.clear_presolve();
        if self.model_.is_empty() {
            self.model_presolve_status_ = kNotReduced;
            crate::lp_data::highs_lp_utils::report_presolve_reductions(
                &self.options_.log_options, kNotReduced, &self.model_.lp_, &self.presolve_.data_.reduced_lp_,
            );
        } else {
            let status = self.initialize_multi_threading();
            if status != HighsStatus::kOk {
                return status;
            }
            let already_profiling = !self.profiling_.is_null();
            let mut profiling = HighsProfiling::default();
            if !already_profiling {
                self.initialize_profiling(&mut profiling);
            }
            // Borrow the incumbent separately while run_presolve updates the component.
            let mut lp = std::mem::take(&mut self.model_.lp_);
            self.model_presolve_status_ = self.run_presolve(&mut lp, self.options_.solve_relaxation, true);
            self.model_.lp_ = lp;
            if !already_profiling {
                self.clear_profiling();
            }
        }
        let mut status = HighsStatus::kOk;
        match self.model_presolve_status_ {
            kNotPresolved => {
                debug_assert!(false);
                status = HighsStatus::kError;
            }
            kInfeasible => self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kInfeasible),
            kNotReduced => self.presolved_model_ = self.model_.clone(),
            kUnboundedOrInfeasible => {}
            kReduced | kReducedToEmpty | kTimeout => {
                if self.model_presolve_status_ == kTimeout {
                    status = HighsStatus::kWarning;
                }
                self.presolved_model_.lp_ = self.presolve_.data_.reduced_lp_.clone();
                self.presolved_model_.lp_.set_matrix_dimensions();
                if self.presolved_model_.lp_.sense_ != self.model_.lp_.sense_ {
                    self.presolved_model_.flip_objective_and_sense();
                }
            }
            other => {
                debug_assert!(matches!(other, kOutOfMemory | kException | kMatrixValueError));
                self.set_highs_model_status_and_clear_solution_and_basis(if other == kOutOfMemory {
                    HighsModelStatus::kMemoryLimit
                } else {
                    HighsModelStatus::kPresolveError
                });
                status = HighsStatus::kError;
            }
        }
        highs_log_user(&self.options_.log_options, HighsLogType::kInfo,
            &format!("Presolve status: {}\n", self.presolve_status_to_string(self.model_presolve_status_)));
        self.return_from_highs(status)
    }

    pub fn run(&mut self) -> HighsStatus {
        self.log_header();
        let mut status = HighsStatus::kOk;
        if !self.options_.read_solution_file.is_empty() {
            let f = self.options_.read_solution_file.clone();
            status = self.read_solution(&f, kSolutionStyleRaw);
        }
        if !self.options_.read_basis_file.is_empty() {
            let f = self.options_.read_basis_file.clone();
            status = self.read_basis(&f);
        }
        if !self.options_.write_model_file.is_empty() {
            let f = self.options_.write_model_file.clone();
            status = self.write_model(&f);
        }
        if status != HighsStatus::kOk {
            return status;
        }
        // Report on the incumbent model
        self.report_model_stats();
        // Possibly apply user-defined scaling to the incumbent model and
        // solution
        let mut user_scale_data = HighsUserScaleData::default();
        if self.user_scale(&mut user_scale_data) == HighsStatus::kError {
            return HighsStatus::kError;
        }
        // Ensure that the LP is column-wise
        self.model_.lp_.a_matrix_.ensure_colwise();
        crate::lp_data::highs_solve::assess_excessive_objective_bound_scaling(
            &self.options_,
            &self.model_,
            &mut user_scale_data,
        );
        // Check the model is valid
        status = self.model_.assess(&self.options_);
        if status != HighsStatus::kOk {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Highs::run: model_.assess returns status {}\n", self.highs_status_to_string(status)),
            );
            self.user_unscale(&mut user_scale_data);
            return HighsStatus::kError;
        }
        status = self.optimize_highs();
        // Possibly remove any user scaling from the incumbent model
        let unscale_status = self.user_unscale(&mut user_scale_data);
        if status == HighsStatus::kError {
            return status;
        }
        if unscale_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.run_data_.valid = true;
        if !self.options_.write_iis_model_file.is_empty() {
            let f = self.options_.write_iis_model_file.clone();
            status = self.write_iis_model(&f);
        }
        if !self.options_.solution_file.is_empty() {
            let f = self.options_.solution_file.clone();
            let style = self.options_.write_solution_style;
            status = self.write_solution(&f, style);
        }
        if !self.options_.write_basis_file.is_empty() {
            let f = self.options_.write_basis_file.clone();
            status = self.write_basis(&f);
        }
        status
    }

    pub fn postsolve(&mut self, solution: &HighsSolution) -> HighsStatus {
        self.log_header();
        self.postsolve_with_basis(solution, &HighsBasis::default())
    }

    pub fn postsolve_with_basis(&mut self, solution: &HighsSolution, basis: &HighsBasis) -> HighsStatus {
        use HighsPresolveStatus::*;
        self.log_header();
        if !matches!(self.model_presolve_status_, kNotPresolved | kNotReduced | kReduced | kReducedToEmpty | kTimeout) {
            let status = self.presolve_status_to_string(self.model_presolve_status_);
            highs_log_user(&self.options_.log_options, HighsLogType::kWarning,
                           &format!("Cannot run postsolve with presolve status: {status}\n"));
            return HighsStatus::kWarning;
        }
        let mut profiling = HighsProfiling::default();
        let already_profiling = !self.profiling_.is_null();
        if !already_profiling { self.initialize_single_threaded_profiling(&mut profiling); }
        let status = self.call_run_postsolve(solution, basis);
        if !already_profiling { self.clear_profiling(); }
        self.return_from_highs(status)
    }

    fn call_run_postsolve(&mut self, solution: &HighsSolution, basis: &HighsBasis) -> HighsStatus {
        use crate::lp_data::highs_solution::{compute_objective_value, get_kkt_failures_inner, is_basis_consistent, refine_basis};
        let fail = |h: &mut Self| {
            h.invalidate_info();
            h.invalidate_run_data();
            h.invalidate_solution();
            h.invalidate_basis();
            HighsStatus::kError
        };
        let data = &mut self.presolve_.data_;
        let reduced = &data.reduced_lp_;
        if solution.col_value.len() != reduced.num_col_ as usize {
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                &format!("Primal solution provided to postsolve is of size {} rather than {}\n", solution.col_value.len(), reduced.num_col_));
            return HighsStatus::kError;
        }
        let supplied = !basis.col_status.is_empty() || !basis.row_status.is_empty() || basis.valid;
        if supplied && !is_basis_consistent(reduced, basis) {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "Basis provided to postsolve is incorrect size or inconsistent\n");
            return HighsStatus::kError;
        }
        let recovered = &mut data.recovered_solution_;
        *recovered = solution.clone();
        recovered.row_value = vec![0.0; reduced.num_row_ as usize];
        recovered.value_valid = true;
        let mip = self.model_.is_mip() && !basis.valid;
        if mip {
            recovered.dual_valid = false;
            recovered.col_dual.clear();
            recovered.row_dual.clear();
            data.recovered_basis_.valid = false;
        } else {
            let dual = !solution.col_dual.is_empty() || !solution.row_dual.is_empty() || solution.dual_valid;
            if dual {
                for (name, len, expected) in [("Row", solution.row_dual.len(), reduced.num_row_), ("Column", solution.col_dual.len(), reduced.num_col_)] {
                    if len != expected as usize {
                        highs_log_user(&self.options_.log_options, HighsLogType::kError,
                            &format!("{name} dual solution provided to postsolve is of size {len} rather than {expected}\n"));
                        return HighsStatus::kError;
                    }
                }
            }
            recovered.dual_valid = dual;
            data.recovered_basis_ = basis.clone();
            data.recovered_basis_.valid = supplied;
        }
        let post = self.run_postsolve();
        let mut status = HighsStatus::kOk;
        if post != HighsPostsolveStatus::kSolutionRecovered {
            let message = crate::lp_data::highs_model_utils::util_postsolve_status_to_string(post);
            highs_log_user(&self.options_.log_options, HighsLogType::kError, &format!("Postsolve return status: {message}\n"));
            self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kPostsolveError);
            if !mip { return fail(self); }
        } else if mip {
            self.solution_ = self.presolve_.data_.recovered_solution_.clone();
            self.model_status_ = HighsModelStatus::kUnknown;
            self.invalidate_info();
            let lp = &self.model_.lp_;
            self.info_.objective_function_value = compute_objective_value(lp, &self.solution_);
            get_kkt_failures_inner(&self.options_, false, lp, &lp.col_cost_, &self.solution_, &mut self.info_, true);
            self.info_.max_integrality_violation = 0.0;
            for i in 0..lp.num_col_ as usize {
                if lp.integrality_[i] == HighsVarType::kInteger {
                    let violation = crate::util::highs_utils::fractionality(self.solution_.col_value[i], None);
                    self.info_.max_integrality_violation = violation.max(self.info_.max_integrality_violation);
                }
            }
            highs_log_user(&self.options_.log_options, HighsLogType::kWarning, "Postsolve performed for MIP, but model status cannot be known\n");
        } else {
            highs_log_dev(&self.options_.log_options, HighsLogType::kVerbose, "Postsolve finished\n");
            self.solution_ = self.presolve_.data_.recovered_solution_.clone();
            if !self.solution_.dual_valid {
                self.solution_.col_dual = vec![0.0; self.model_.lp_.num_col_ as usize];
                self.solution_.row_dual = vec![0.0; self.model_.lp_.num_row_ as usize];
            }
            self.basis_ = self.presolve_.data_.recovered_basis_.clone();
            self.basis_.debug_origin_name += ": after postsolve";
            if self.basis_.valid {
                let strategy = std::mem::replace(&mut self.options_.simplex_strategy, crate::simplex::simplex_const::kSimplexStrategyChoose);
                let min = std::mem::replace(&mut self.options_.simplex_min_concurrency, 1);
                let max = std::mem::replace(&mut self.options_.simplex_max_concurrency, 1);
                refine_basis(&self.model_.lp_, &self.solution_, &mut self.basis_);
                self.ekk_instance_.invalidate();
                self.ekk_instance_.lp_name_ = "Postsolve LP".into();
                let mut lp = self.model_.lp_.take_moved();
                self.timer_.start(self.timer_.solve_clock);
                let call = self.call_solve_lp(&mut lp, "Solving the original LP from the solution after postsolve");
                self.timer_.stop(self.timer_.solve_clock);
                self.model_.lp_ = lp;
                status = interpret_call_status(&self.options_.log_options, call, status, "callSolveLp");
                self.options_.simplex_strategy = strategy;
                self.options_.simplex_min_concurrency = min;
                self.options_.simplex_max_concurrency = max;
                let lp = &self.model_.lp_;
                get_kkt_failures_inner(&self.options_, false, lp, &lp.col_cost_, &self.solution_, &mut self.info_, true);
                if status == HighsStatus::kError { return fail(self); }
            } else {
                self.basis_.clear();
                self.model_status_ = if self.model_.lp_.is_mip() { HighsModelStatus::kNotset } else { HighsModelStatus::kUnknown };
                let lp = &raw const self.model_.lp_;
                self.call_lp_kkt_check(lp, "");
                self.info_.valid = true;
                let description = if self.solution_.dual_valid { "and dual solution, but no" } else { "but no dual solution or" };
                highs_log_user(&self.options_.log_options, HighsLogType::kInfo, &format!("\nPure postsolve yields primal {description} basis: model status is {}\n", self.model_status_to_string(self.model_status_)));
            }
        }
        let call = crate::lp_data::highs_model_utils::highs_status_from_highs_model_status(self.model_status_);
        interpret_call_status(&self.options_.log_options, call, status, "highsStatusFromHighsModelStatus")
    }

    pub fn write_solution(&mut self, filename: &str, style: HighsInt) -> HighsStatus {
        self.log_header();
        let mut file = None;
        let mut file_type = HighsFileType::kFull;
        let mut status = self.open_write_file(filename, "writeSolution", &mut file, &mut file_type);
        if status == HighsStatus::kError { return status; }
        let call = crate::lp_data::highs_model_utils::normalise_names(
            &self.options_.log_options, &mut self.model_.lp_, HighsFileType::kMps,
        );
        status = interpret_call_status(&self.options_.log_options, call, status, "normaliseNames");
        if !filename.is_empty() {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo,
                           &format!("Writing the solution to {filename}\n"));
        }
        let mut output = match file.as_mut() {
            Some(f) => HighsOutput::File(f),
            None => HighsOutput::Stdout,
        };
        crate::lp_data::highs_model_utils::write_solution_file(
            &mut output, &self.options_, &self.model_, &self.basis_, &self.solution_, &self.info_, self.model_status_, style,
        );
        if style == kSolutionStyleSparse { return status; }
        if style == kSolutionStyleRaw {
            highs_fprintf_string(Some(&mut output), &self.options_.log_options, "\n# Basis\n");
            crate::lp_data::highs_lp_utils::write_basis_file(&mut output, &self.options_, &self.model_.lp_, &self.basis_);
        }
        if self.options_.ranging == kHighsOnString {
            if self.model_.is_mip() || self.model_.is_qp() {
                highs_log_user(&self.options_.log_options, HighsLogType::kError,
                               "Cannot determine ranging information for MIP or QP\n");
                return HighsStatus::kError;
            }
            let call = self.get_ranging_interface();
            status = interpret_call_status(&self.options_.log_options, call, status, "getRangingInterface");
            if status == HighsStatus::kError { return status; }
            highs_fprintf_string(Some(&mut output), &self.options_.log_options, "\n# Ranging\n");
            let mut stdout = std::io::stdout();
            let writer: &mut dyn std::io::Write = match output {
                HighsOutput::File(f) => f,
                HighsOutput::Stdout => &mut stdout,
            };
            crate::lp_data::highs_ranging::write_ranging_file(
                writer, &self.model_.lp_, self.info_.objective_function_value, &self.basis_, &self.solution_, &self.ranging_, style,
            );
        }
        status
    }

    pub fn read_solution(&mut self, filename: &str, style: HighsInt) -> HighsStatus {
        self.log_header();
        crate::lp_data::highs_lp_utils::read_solution_file(
            filename, &self.options_, &mut self.model_.lp_, &mut self.basis_, &mut self.solution_, style,
        )
    }

    pub fn assess_primal_solution(&mut self, valid: &mut bool, integral: &mut bool, feasible: &mut bool) -> HighsStatus {
        self.log_header();
        let status = crate::lp_data::highs_lp_utils::assess_lp_primal_solution(
            "", &self.options_, &self.model_.lp_, &self.solution_, valid, integral, feasible,
        );
        self.solution_.value_valid = *valid;
        self.info_.primal_solution_status = if !*valid {
            kSolutionStatusNone
        } else if *feasible {
            kSolutionStatusFeasible
        } else {
            kSolutionStatusInfeasible
        };
        status
    }

    pub fn read_options(&mut self, filename: &str) -> HighsStatus {
        if filename.is_empty() {
            highs_log_user(&self.options_.log_options, HighsLogType::kWarning, "Empty file name so not reading options\n");
            return HighsStatus::kWarning;
        }
        let report_log_options = self.options_.log_options.clone();
        match load_options_from_file(&report_log_options, &mut self.options_, filename) {
            HighsLoadOptionsStatus::kError | HighsLoadOptionsStatus::kEmpty => return HighsStatus::kError,
            _ => {}
        }
        self.option_change_action()
    }

    pub fn pass_options(&mut self, options: &HighsOptions) -> HighsStatus {
        let report_log_options = self.options_.log_options.clone();
        if pass_local_options(&report_log_options, options, &mut self.options_) == OptionStatus::kOk {
            return self.option_change_action();
        }
        HighsStatus::kError
    }

    pub fn get_options(&self) -> &HighsOptions {
        &self.options_
    }

    pub fn reset_options(&mut self) -> HighsStatus {
        reset_local_options(&mut self.options_);
        self.option_change_action()
    }

    pub fn write_options(&self, filename: &str, report_only_deviations: bool) -> HighsStatus {
        self.log_header();
        let mut return_status = HighsStatus::kOk;
        let mut file: Option<std::fs::File> = None;
        let mut file_type = HighsFileType::kFull;
        return_status = interpret_call_status(
            &self.options_.log_options,
            self.open_write_file(filename, "writeOptions", &mut file, &mut file_type),
            return_status,
            "openWriteFile",
        );
        if return_status == HighsStatus::kError {
            return return_status;
        }
        if filename.is_empty() {
            file_type = HighsFileType::kMinimal;
        }
        // Report to user that options are being written to a file
        if !filename.is_empty() {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, &format!("Writing the option values to {filename}\n"));
        }
        let mut writer = file.map(std::io::BufWriter::new);
        let mut out = match writer.as_mut() {
            Some(w) => HighsOutput::File(w),
            None => HighsOutput::Stdout,
        };
        return_status = interpret_call_status(
            &self.options_.log_options,
            write_options_to_file(&mut out, &self.options_.log_options, &self.options_, report_only_deviations, file_type),
            return_status,
            "writeOptionsToFile",
        );
        return_status
    }

    pub fn get_num_options(&self) -> HighsInt {
        self.options_.num_user_settable_options_
    }

    pub fn get_option_name(&self, index: HighsInt, name: &mut String) -> HighsStatus {
        let num_option = self.options_.records.len() as HighsInt;
        if index < 0 || index >= num_option {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Index {index} passed to getOptionName is not in the valid range [0, {num_option})\n"),
            );
            return HighsStatus::kError;
        }
        *name = self.options_.records[index as usize].name().to_string();
        HighsStatus::kOk
    }

    pub fn get_bool_option_values(&self, option: &str, current_value: Option<&mut bool>, default_value: Option<&mut bool>) -> HighsStatus {
        if get_local_option_values_bool(&self.options_.log_options, option, &self.options_, current_value, default_value) != OptionStatus::kOk {
            return HighsStatus::kError;
        }
        HighsStatus::kOk
    }

    pub fn get_int_option_values(&self, option: &str, current_value: Option<&mut HighsInt>, min_value: Option<&mut HighsInt>, max_value: Option<&mut HighsInt>, default_value: Option<&mut HighsInt>) -> HighsStatus {
        if get_local_option_values_int(&self.options_.log_options, option, &self.options_, current_value, min_value, max_value, default_value) != OptionStatus::kOk {
            return HighsStatus::kError;
        }
        HighsStatus::kOk
    }

    pub fn get_double_option_values(&self, option: &str, current_value: Option<&mut f64>, min_value: Option<&mut f64>, max_value: Option<&mut f64>, default_value: Option<&mut f64>) -> HighsStatus {
        if get_local_option_values_double(&self.options_.log_options, option, &self.options_, current_value, min_value, max_value, default_value) != OptionStatus::kOk {
            return HighsStatus::kError;
        }
        HighsStatus::kOk
    }

    pub fn get_string_option_values(&self, option: &str, current_value: Option<&mut String>, default_value: Option<&mut String>) -> HighsStatus {
        if get_local_option_values_string(&self.options_.log_options, option, &self.options_, current_value, default_value) != OptionStatus::kOk {
            return HighsStatus::kError;
        }
        HighsStatus::kOk
    }

    pub fn get_run_data(&self) -> &HighsRunData {
        &self.run_data_
    }

    pub fn get_run_data_type(&self, run_data: &str, type_: &mut HighsRunDataType) -> HighsStatus {
        self.log_header();
        if get_local_run_data_type(&self.options_.log_options, run_data, &self.run_data_, type_) == RunDataStatus::kOk {
            return HighsStatus::kOk;
        }
        HighsStatus::kError
    }

    pub fn write_run_data(&self, filename: &str) -> HighsStatus {
        self.log_header();
        let mut return_status = HighsStatus::kOk;
        let mut file: Option<std::fs::File> = None;
        let mut file_type = HighsFileType::kFull;
        return_status = interpret_call_status(
            &self.options_.log_options,
            self.open_write_file(filename, "writeRunData", &mut file, &mut file_type),
            return_status,
            "openWriteFile",
        );
        if return_status == HighsStatus::kError {
            return return_status;
        }
        // Report to user that options are being written to a file
        if !filename.is_empty() {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, &format!("Writing the run_data values to {filename}\n"));
        }
        let status = match file {
            Some(f) => {
                let mut w = std::io::BufWriter::new(f);
                write_run_data_to_file(&mut w, self.run_data_.valid, &self.run_data_, file_type)
            }
            None => write_run_data_to_file(&mut std::io::stdout().lock(), self.run_data_.valid, &self.run_data_, file_type),
        };
        interpret_call_status(&self.options_.log_options, status, return_status, "writeRunDataToFile")
    }

    pub fn get_info(&self) -> &HighsInfo {
        &self.info_
    }

    pub fn get_info_type(&self, info: &str, type_: &mut HighsInfoType) -> HighsStatus {
        self.log_header();
        if get_local_info_type(&self.options_.log_options, info, &self.info_.records, type_) == InfoStatus::kOk {
            return HighsStatus::kOk;
        }
        HighsStatus::kError
    }

    pub fn write_info(&self, filename: &str) -> HighsStatus {
        self.log_header();
        let mut file = None;
        let mut file_type = HighsFileType::kFull;
        let status = interpret_call_status(
            &self.options_.log_options,
            self.open_write_file(filename, "writeInfo", &mut file, &mut file_type),
            HighsStatus::kOk, "openWriteFile",
        );
        if status == HighsStatus::kError {
            return status;
        }
        if !filename.is_empty() {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, &format!("Writing the info values to {filename}\n"));
        }
        let mut stdout = std::io::stdout();
        let out: &mut dyn std::io::Write = match &mut file {
            Some(f) => f,
            None => &mut stdout,
        };
        interpret_call_status(&self.options_.log_options,
            write_info_to_file(out, self.info_.valid, &self.info_, file_type), status, "writeInfoToFile")
    }

    pub fn get_infinity(&self) -> f64 {
        kHighsInf
    }

    pub fn get_sizeof_highs_int(&self) -> HighsInt {
        std::mem::size_of::<HighsInt>() as HighsInt
    }

    pub fn get_run_time(&self) -> f64 {
        self.timer_.read(0)
    }

    pub fn get_standard_form_lp(&mut self, num_col: &mut HighsInt, num_row: &mut HighsInt, num_nz: &mut HighsInt, offset: &mut f64, cost: Option<&mut [f64]>, rhs: Option<&mut [f64]>, start: Option<&mut [HighsInt]>, index: Option<&mut [HighsInt]>, value: Option<&mut [f64]>) -> HighsStatus {
        self.log_header();
        if !self.standard_form_valid_ {
            let status = self.form_standard_form_lp();
            debug_assert_eq!(status, HighsStatus::kOk);
            if status != HighsStatus::kOk { return status; }
        }
        let matrix = &self.standard_form_matrix_;
        let cols = self.standard_form_cost_.len();
        let rows = self.standard_form_rhs_.len();
        *num_col = cols as HighsInt;
        *num_row = rows as HighsInt;
        *num_nz = matrix.start_[cols];
        *offset = self.standard_form_offset_;
        let nnz = *num_nz as usize;
        if let Some(cost) = cost { cost[..cols].copy_from_slice(&self.standard_form_cost_); }
        if let Some(start) = start { start[..=cols].copy_from_slice(&matrix.start_[..=cols]); }
        if let Some(index) = index { index[..nnz].copy_from_slice(&matrix.index_[..nnz]); }
        if let Some(value) = value { value[..nnz].copy_from_slice(&matrix.value_[..nnz]); }
        if let Some(rhs) = rhs { rhs[..rows].copy_from_slice(&self.standard_form_rhs_); }
        HighsStatus::kOk
    }

    fn form_standard_form_lp(&mut self) -> HighsStatus {
        self.clear_standard_form_lp();
        let lp = &mut self.model_.lp_;
        lp.a_matrix_.ensure_rowwise();
        let sense = lp.sense_ as HighsInt as f64;
        self.standard_form_offset_ = sense * lp.offset_;
        let costs = &mut self.standard_form_cost_;
        let rhs = &mut self.standard_form_rhs_;
        let matrix = &mut self.standard_form_matrix_;
        costs.extend(lp.col_cost_[..lp.num_col_ as usize].iter().map(|&c| sense * c));
        matrix.format_ = MatrixFormat::kRowwise;
        matrix.num_col_ = lp.num_col_;
        let width = lp.num_col_.max(2) as usize;
        let mut row = HighsSparseMatrix::default();
        row.ensure_rowwise();
        row.num_row_ = 1;
        row.num_col_ = lp.num_col_;
        row.index_.resize(width, 0);
        row.value_.resize(width, 0.0);
        row.start_.resize(2, 0);
        let (mut free_row, mut lower_row, mut upper_row, mut boxed_row, mut fixed_row) = (0, 0, 0, 0, 0);
        let (mut free_col, mut lower_col, mut upper_col, mut boxed_col, mut fixed_col) = (0, 0, 0, 0, 0);
        // Signed one-based row numbers give the location and sign of each slack.
        let mut slack_ix = Vec::new();
        for i in 0..lp.num_row_ as usize {
            let lower = lp.row_lower_[i];
            let upper = lp.row_upper_[i];
            if lower <= -kHighsInf && upper >= kHighsInf {
                debug_assert!(false, "free row in standard form");
                free_row += 1;
                continue;
            }
            lp.a_matrix_.get_row(i as HighsInt, &mut row.start_[1], &mut row.index_, &mut row.value_);
            if lower == upper {
                fixed_row += 1;
                matrix.add_rows(&row, None);
                rhs.push(upper);
                continue;
            }
            if lower <= -kHighsInf {
                upper_row += 1;
            } else if upper >= kHighsInf {
                lower_row += 1;
            } else {
                boxed_row += 1;
            }
            if lower > -kHighsInf {
                slack_ix.push(-(rhs.len() as HighsInt + 1));
                matrix.add_rows(&row, None);
                rhs.push(lower);
            }
            if upper < kHighsInf {
                slack_ix.push(rhs.len() as HighsInt + 1);
                matrix.add_rows(&row, None);
                rhs.push(upper);
            }
        }
        // Add upper bound equations before shifting the column lower bounds.
        for i in 0..lp.num_col_ as usize {
            if lp.col_lower_[i] > -kHighsInf && lp.col_upper_[i] < kHighsInf {
                costs.push(0.0);
                matrix.num_col_ += 1;
                row.num_col_ += 1;
                row.index_[0] = i as HighsInt;
                row.index_[1] = matrix.num_col_ - 1;
                row.value_[..2].fill(1.0);
                row.start_[1] = 2;
                matrix.add_rows(&row, None);
                rhs.push(lp.col_upper_[i]);
            }
        }
        lp.a_matrix_.ensure_colwise();
        matrix.ensure_colwise();
        for i in 0..lp.num_col_ as usize {
            let cost = sense * lp.col_cost_[i];
            let lower = lp.col_lower_[i];
            let upper = lp.col_upper_[i];
            let entries = matrix.start_[i] as usize..matrix.start_[i + 1] as usize;
            if lower > -kHighsInf {
                if upper >= kHighsInf { lower_col += 1; }
                else if lower == upper { fixed_col += 1; }
                else { boxed_col += 1; }
                if lower != 0.0 {
                    self.standard_form_offset_ += cost * lower;
                    for el in entries {
                        rhs[matrix.index_[el] as usize] -= matrix.value_[el] * lower;
                    }
                }
            } else if upper < kHighsInf {
                upper_col += 1;
                self.standard_form_offset_ += cost * upper;
                costs[i] = -cost;
                for el in entries {
                    rhs[matrix.index_[el] as usize] -= matrix.value_[el] * upper;
                    matrix.value_[el] = -matrix.value_[el];
                }
            } else {
                free_col += 1;
                costs.push(-cost);
                for el in entries {
                    matrix.index_.push(matrix.index_[el]);
                    matrix.value_.push(-matrix.value_[el]);
                }
                matrix.start_.push(matrix.index_.len() as HighsInt);
            }
        }
        for ix in slack_ix {
            costs.push(0.0);
            matrix.index_.push(ix.abs() - 1);
            matrix.value_.push(ix.signum() as f64);
            matrix.start_.push(matrix.index_.len() as HighsInt);
        }
        matrix.num_col_ = costs.len() as HighsInt;
        matrix.num_row_ = rhs.len() as HighsInt;
        self.standard_form_valid_ = true;
        highs_log_user(&self.options_.log_options, HighsLogType::kInfo, &format!(
            "Standard form LP obtained for LP with (free / lower / upper / boxed / fixed) variables ({free_col} / {lower_col} / {upper_col} / {boxed_col} / {fixed_col}) and constraints ({free_row} / {lower_row} / {upper_row} / {boxed_row} / {fixed_row}) \n"));
        HighsStatus::kOk
    }

    pub fn get_presolved_lp(&self) -> &HighsLp {
        &self.presolved_model_.lp_
    }

    pub fn get_presolved_model(&self) -> &HighsModel {
        &self.presolved_model_
    }

    pub fn get_presolve_log(&self) -> &HighsPresolveLog {
        &self.presolve_log_
    }

    pub fn get_presolve_orig_cols_index(&self) -> &[HighsInt] {
        self.presolve_.data_.post_solve_stack.get_orig_col_indices()
    }

    pub fn get_presolve_orig_rows_index(&self) -> &[HighsInt] {
        self.presolve_.data_.post_solve_stack.get_orig_row_indices()
    }

    pub fn get_fixed_lp(&self, lp: &mut HighsLp) -> HighsStatus {
        use HighsVarType::{kInteger, kSemiContinuous, kSemiInteger};
        self.log_header();
        if !self.model_.lp_.is_mip() {
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                "Incumbent model is not a MIP, so cannot form fixed LP\n");
            return HighsStatus::kError;
        }
        if !self.solution_.value_valid {
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                "Incumbent model does not have a valid solution, so cannot form fixed LP\n");
            return HighsStatus::kError;
        }
        *lp = self.model_.lp_.clone();
        lp.integrality_.clear();
        let mut count = 0;
        let mut max_fractional = 0.0_f64;
        for i in 0..lp.num_col_ as usize {
            let value = self.solution_.col_value[i];
            let kind = self.model_.lp_.integrality_[i];
            if matches!(kind, kInteger | kSemiInteger) || (kind == kSemiContinuous && value < lp.col_lower_[i] - value) {
                let fractional = crate::util::highs_utils::fractionality(value, None);
                if fractional > self.options_.mip_feasibility_tolerance {
                    count += 1;
                    max_fractional = max_fractional.max(fractional);
                }
                lp.col_lower_[i] = value;
                lp.col_upper_[i] = value;
            }
        }
        if count > 0 {
            highs_log_user(&self.options_.log_options, HighsLogType::kWarning,
                &format!("Fixed LP has {count} variables fixed at max fractional value of {max_fractional}\n"));
            return HighsStatus::kWarning;
        }
        HighsStatus::kOk
    }

    pub fn get_lp(&self) -> &HighsLp {
        &self.model_.lp_
    }

    pub fn get_model(&self) -> &HighsModel {
        &self.model_
    }

    pub fn get_solution(&self) -> &HighsSolution {
        &self.solution_
    }

    pub fn get_iis_lp(&self) -> &HighsLp {
        &self.iis_.model_.lp_
    }

    pub fn zero_all_clocks(&mut self) {
        self.timer_.zero_all_clocks();
    }

    pub fn get_saved_mip_solutions(&self) -> &[HighsObjectiveSolution] {
        &self.saved_objective_and_solution_
    }

    pub fn get_i_crash_info(&self) -> &ICrashInfo {
        &self.icrash_info_
    }

    pub fn get_basis(&self) -> &HighsBasis {
        &self.basis_
    }

    pub fn get_model_status(&self) -> &HighsModelStatus {
        &self.model_status_
    }

    pub fn get_model_presolve_status(&self) -> &HighsPresolveStatus {
        &self.model_presolve_status_
    }

    pub fn get_dual_ray(&mut self, has_dual_ray: &mut bool, dual_ray_value: Option<&mut [f64]>) -> HighsStatus {
        self.log_header();
        *has_dual_ray = false;
        self.get_dual_ray_interface(has_dual_ray, dual_ray_value)
    }

    pub fn get_dual_ray_sparse(&mut self, has_dual_ray: &mut bool, row_ep_buffer: &mut HVector) -> HighsStatus {
        self.log_header();
        let ekk = &mut self.ekk_instance_;
        *has_dual_ray = ekk.dual_ray_record_.index != kNoRayIndex;
        if *has_dual_ray {
            ekk.set_nla_pointers_for_lp_and_scale(&self.model_.lp_);
            row_ep_buffer.clear();
            row_ep_buffer.count = 1;
            row_ep_buffer.pack_flag = true;
            let row = ekk.dual_ray_record_.index;
            row_ep_buffer.index[0] = row;
            row_ep_buffer.array[row as usize] = ekk.dual_ray_record_.sign as f64;
            ekk.btran(row_ep_buffer, ekk.info_.row_ep_density);
        }
        HighsStatus::kOk
    }

    pub fn get_dual_unboundedness_direction(&mut self, has_dual_unboundedness_direction: &mut bool, dual_unboundedness_direction_value: Option<&mut [f64]>) -> HighsStatus {
        self.log_header();
        let Some(value) = dual_unboundedness_direction_value else {
            return self.get_dual_ray(has_dual_unboundedness_direction, None);
        };
        let mut ray = vec![0.0; self.model_.lp_.num_row_ as usize];
        let status = self.get_dual_ray(has_dual_unboundedness_direction, Some(&mut ray));
        if status != HighsStatus::kOk || !*has_dual_unboundedness_direction {
            return HighsStatus::kError;
        }
        let mut direction = Vec::new();
        self.model_.lp_.a_matrix_.product_transpose_quad(&mut direction, &ray, 0);
        value[..direction.len()].copy_from_slice(&direction);
        HighsStatus::kOk
    }

    pub fn get_primal_ray(&mut self, has_primal_ray: &mut bool, primal_ray_value: Option<&mut [f64]>) -> HighsStatus {
        self.log_header();
        *has_primal_ray = false;
        self.get_primal_ray_interface(has_primal_ray, primal_ray_value)
    }

    pub fn get_ranging(&mut self, ranging: &mut HighsRanging) -> HighsStatus {
        self.log_header();
        let mut profiling = HighsProfiling::default();
        let already_profiling = !self.profiling_.is_null();
        if !already_profiling {
            self.initialize_single_threaded_profiling(&mut profiling);
        }
        let status = self.get_ranging_interface();
        if !already_profiling {
            self.clear_profiling();
        }
        ranging.clone_from(&self.ranging_);
        status
    }

    fn get_ranging_interface(&mut self) -> HighsStatus {
        let mut solver_object = crate::lp_data::highs_lp_solver_object::HighsLpSolverObject::new(
            &mut self.model_.lp_, &mut self.basis_, &mut self.solution_, &mut self.info_,
            &mut self.ekk_instance_, &mut self.callback_, &mut self.options_, &mut self.timer_,
        );
        solver_object.set_profiling(self.profiling_);
        solver_object.model_status_ = self.model_status_;
        crate::lp_data::highs_ranging::get_ranging_data(&mut self.ranging_, &mut solver_object)
    }

    fn solve_ray_lp(&mut self) -> HighsStatus {
        let options = &mut self.options_;
        let relaxation = std::mem::replace(&mut options.solve_relaxation, true);
        let presolve = std::mem::replace(&mut options.presolve, kHighsOffString.into());
        let solver = std::mem::replace(&mut options.solver, kSimplexString.into());
        let allow = std::mem::replace(&mut options.allow_unbounded_or_infeasible, false);
        let status = self.run();
        self.options_.allow_unbounded_or_infeasible = allow;
        self.options_.solver = solver;
        self.options_.presolve = presolve;
        self.options_.solve_relaxation = relaxation;
        status
    }

    fn get_dual_ray_interface(&mut self, has_dual_ray: &mut bool, dual_ray_value: Option<&mut [f64]>) -> HighsStatus {
        let num_row = self.model_.lp_.num_row_ as usize;
        if num_row == 0 {
            return HighsStatus::kOk;
        }
        debug_assert!(!self.model_.lp_.is_moved_);
        *has_dual_ray = self.ekk_instance_.dual_ray_record_.index != kNoRayIndex;
        let Some(value) = dual_ray_value else { return HighsStatus::kOk };
        let mut status = HighsStatus::kOk;
        let solve_feasibility_problem = !*has_dual_ray || !self.ekk_instance_.status_.has_invert;
        if solve_feasibility_problem {
            if self.model_status_ == HighsModelStatus::kOptimal {
                highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Model status is optimal, so no dual ray is available\n");
                return status;
            }
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Solving LP to try to compute dual ray\n");
            let col_cost = self.model_.lp_.col_cost_.clone();
            let hessian = self.model_.is_qp().then(|| self.model_.hessian_.clone());
            let num_col = self.model_.lp_.num_col_;
            // Changing costs clears both rays, but the primal ray still applies to the original LP.
            let primal = self.ekk_instance_.primal_ray_record_.get_ray_record();
            let change = self.change_cols_cost_by_range(0, num_col - 1, &vec![0.0; num_col as usize]);
            debug_assert_eq!(change, HighsStatus::kOk);
            self.ekk_instance_.primal_ray_record_.set_ray_record(&primal);
            if hessian.is_some() {
                self.pass_hessian(HighsHessian::default());
            }
            status = self.solve_ray_lp();
            self.model_.lp_.col_cost_ = col_cost;
            if let Some(hessian) = hessian {
                self.model_.hessian_ = hessian;
            }
            *has_dual_ray = self.ekk_instance_.dual_ray_record_.index != kNoRayIndex;
            debug_assert!(self.ekk_instance_.status_.has_invert);
        }
        let record = &self.ekk_instance_.dual_ray_record_;
        if !*has_dual_ray {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "No dual ray found\n");
            status = HighsStatus::kOk;
        } else if !record.value.is_empty() {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Copying known dual ray\n");
            value[..num_row].copy_from_slice(&record.value[..num_row]);
        } else if self.ekk_instance_.status_.has_invert {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Solving linear system to compute dual ray\n");
            let mut rhs = vec![0.0; num_row];
            rhs[record.index as usize] = record.sign as f64;
            self.basis_solve_interface(&rhs, value, None, None, true);
            self.ekk_instance_.dual_ray_record_.value = value[..num_row].to_vec();
        } else {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "No LP invertible representation to compute dual ray\n");
            status = HighsStatus::kError;
        }
        if solve_feasibility_problem {
            // The relaxation can be feasible even for an infeasible MIP (#2415).
            self.info_.primal_solution_status = kSolutionStatusNone;
            self.info_.dual_solution_status = kSolutionStatusNone;
            self.info_.objective_function_value = 0.0;
            self.info_.invalidate_dual_kkt();
            if *has_dual_ray {
                debug_assert!(self.info_.num_primal_infeasibilities > 0 || self.info_.num_semi_infeasibilities > 0);
                debug_assert_eq!(self.model_status_, HighsModelStatus::kInfeasible);
            } else {
                self.info_.invalidate_primal_kkt();
                self.model_status_ = HighsModelStatus::kNotset;
            }
        }
        status
    }

    fn get_primal_ray_interface(&mut self, has_primal_ray: &mut bool, primal_ray_value: Option<&mut [f64]>) -> HighsStatus {
        let num_row = self.model_.lp_.num_row_ as usize;
        let num_col = self.model_.lp_.num_col_ as usize;
        if num_row == 0 {
            return HighsStatus::kOk;
        }
        if self.model_.is_qp() {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Cannot find primal ray for unbounded QP\n");
            return HighsStatus::kError;
        }
        debug_assert!(!self.model_.lp_.is_moved_);
        *has_primal_ray = self.ekk_instance_.primal_ray_record_.index != kNoRayIndex;
        let Some(value) = primal_ray_value else { return HighsStatus::kOk };
        let mut status = HighsStatus::kOk;
        let solve_unboundedness_problem = !*has_primal_ray || !self.ekk_instance_.status_.has_invert;
        if solve_unboundedness_problem {
            if self.model_status_ == HighsModelStatus::kOptimal {
                highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Model status is optimal, so no primal ray is available\n");
                return status;
            }
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Solving LP to try to compute primal ray\n");
            status = self.solve_ray_lp();
            *has_primal_ray = self.ekk_instance_.primal_ray_record_.index != kNoRayIndex;
            debug_assert!(self.ekk_instance_.status_.has_invert);
        }
        let record = &self.ekk_instance_.primal_ray_record_;
        if !*has_primal_ray {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "No primal ray found\n");
            status = HighsStatus::kOk;
        } else if !record.value.is_empty() {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Copying known primal ray\n");
            value[..num_col].copy_from_slice(&record.value[..num_col]);
            return status;
        } else if self.ekk_instance_.status_.has_invert {
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Solving linear system to compute primal ray\n");
            let col = record.index as usize;
            let sign = record.sign as f64;
            debug_assert_eq!(self.ekk_instance_.basis_.nonbasicFlag_[col], kNonbasicFlagTrue);
            let mut column = vec![0.0; num_row];
            let mut rhs = vec![0.0; num_row];
            self.model_.lp_.ensure_colwise();
            if col < num_col {
                let a = &self.model_.lp_.a_matrix_;
                for el in a.start_[col] as usize..a.start_[col + 1] as usize {
                    rhs[a.index_[el] as usize] = sign * a.value_[el];
                }
            } else {
                rhs[col - num_col] = sign;
            }
            self.basis_solve_interface(&rhs, &mut column, None, None, false);
            value[..num_col].fill(0.0);
            for row in 0..num_row {
                let basic = self.ekk_instance_.basis_.basicIndex_[row] as usize;
                if basic < num_col {
                    value[basic] = column[row];
                }
            }
            if col < num_col {
                value[col] = -sign;
            }
            self.ekk_instance_.primal_ray_record_.value = value[..num_col].to_vec();
        }
        if solve_unboundedness_problem {
            let is_mip = self.model_.is_mip();
            if is_mip {
                self.info_.dual_solution_status = kSolutionStatusNone;
                self.info_.invalidate_dual_kkt();
            }
            if *has_primal_ray {
                debug_assert!(is_mip || self.info_.num_dual_infeasibilities > 0);
                debug_assert_eq!(self.model_status_, HighsModelStatus::kUnbounded);
            }
        }
        status
    }

    pub fn feasibility_relaxation(&mut self, global_lower_penalty: f64, global_upper_penalty: f64, global_rhs_penalty: f64, local_lower_penalty: Option<&[f64]>, local_upper_penalty: Option<&[f64]>, local_rhs_penalty: Option<&[f64]>) -> HighsStatus {
        self.log_header();
        self.elasticity_filter(global_lower_penalty, global_upper_penalty, global_rhs_penalty,
                               local_lower_penalty, local_upper_penalty, local_rhs_penalty, false)
    }

    pub fn get_ill_conditioning(&mut self, ill_conditioning: &mut HighsIllConditioning, constraint: bool, method: HighsInt, ill_conditioning_bound: f64) -> HighsStatus {
        self.log_header();
        if !self.basis_.valid {
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                "Cannot get ill-conditioning without a valid basis\n");
            return HighsStatus::kError;
        }
        self.compute_ill_conditioning(ill_conditioning, constraint, method, ill_conditioning_bound)
    }

    pub fn get_objective_bound_scaling(&mut self, suggested_objective_scale: &mut HighsInt, suggested_bound_scale: &mut HighsInt) -> HighsStatus {
        self.log_header();
        let mut data = HighsUserScaleData::default();
        crate::lp_data::highs_lp_utils::initialise_user_scale_data(&self.options_, &mut data);
        self.model_.lp_.a_matrix_.ensure_colwise();
        crate::lp_data::highs_solve::assess_excessive_objective_bound_scaling(&self.options_, &self.model_, &mut data);
        *suggested_objective_scale = data.suggested_user_objective_scale;
        *suggested_bound_scale = data.suggested_user_bound_scale;
        HighsStatus::kOk
    }

    pub fn get_iis(&mut self, iis: &mut HighsIis) -> HighsStatus {
        self.log_header();
        let status = self.get_iis_interface();
        *iis = self.iis_.clone();
        status
    }

    pub fn get_objective_value(&self) -> f64 {
        self.info_.objective_function_value
    }

    pub fn get_dual_objective_value(&self, dual_objective_value: &mut f64) -> HighsStatus {
        self.log_header();
        if crate::lp_data::highs_solution::compute_dual_objective_value(&self.model_, &self.solution_, dual_objective_value) {
            HighsStatus::kOk
        } else {
            HighsStatus::kError
        }
    }

    pub fn has_invert(&self) -> bool {
        self.ekk_instance_.status_.has_invert
    }

    pub fn get_basic_variables(&mut self, basic_variables: &mut [HighsInt]) -> HighsStatus {
        // Ported by factor. The C++ NULL check of basic_variables has no
        // counterpart for a slice
        self.log_header();
        let mut profiling = HighsProfiling::default();
        let already_profiling = !self.profiling_.is_null();
        if !already_profiling {
            self.initialize_single_threaded_profiling(&mut profiling);
        }
        let status = self.get_basic_variables_interface(basic_variables);
        if !already_profiling {
            self.clear_profiling();
        }
        status
    }

    pub fn get_basis_inverse_row(&mut self, row: HighsInt, row_vector: &mut [f64], row_num_nz: Option<&mut [HighsInt]>, row_indices: Option<&mut [HighsInt]>) -> HighsStatus {
        // Ported by factor
        self.log_header();
        let num_row = self.model_.lp_.num_row_;
        if row < 0 || row >= num_row {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Row index {} out of range [0, {}] in getBasisInverseRow\n", row, num_row - 1),
            );
            return HighsStatus::kError;
        }
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getBasisInverseRow");
        }
        // Compute a row i of the inverse of the basis matrix by solving B^Tx=e_i
        let mut rhs = vec![0.0; num_row as usize];
        rhs[row as usize] = 1.0;
        self.basis_solve_interface(&rhs, row_vector, row_num_nz, row_indices, true);
        HighsStatus::kOk
    }

    pub fn get_basis_inverse_col(&mut self, col: HighsInt, col_vector: &mut [f64], col_num_nz: Option<&mut [HighsInt]>, col_indices: Option<&mut [HighsInt]>) -> HighsStatus {
        // Ported by factor
        self.log_header();
        let num_row = self.model_.lp_.num_row_;
        if col < 0 || col >= num_row {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Column index {} out of range [0, {}] in getBasisInverseCol\n", col, num_row - 1),
            );
            return HighsStatus::kError;
        }
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getBasisInverseCol");
        }
        // Compute a col i of the inverse of the basis matrix by solving Bx=e_i
        let mut rhs = vec![0.0; num_row as usize];
        rhs[col as usize] = 1.0;
        self.basis_solve_interface(&rhs, col_vector, col_num_nz, col_indices, false);
        HighsStatus::kOk
    }

    pub fn get_basis_solve(&mut self, rhs: &[f64], solution_vector: &mut [f64], solution_num_nz: Option<&mut [HighsInt]>, solution_indices: Option<&mut [HighsInt]>) -> HighsStatus {
        // Ported by factor
        self.log_header();
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getBasisSolve");
        }
        let num_row = self.model_.lp_.num_row_ as usize;
        let mut x_rhs = vec![0.0; num_row];
        x_rhs[..num_row].copy_from_slice(&rhs[..num_row]);
        self.basis_solve_interface(&x_rhs, solution_vector, solution_num_nz, solution_indices, false);
        HighsStatus::kOk
    }

    pub fn get_basis_transpose_solve(&mut self, rhs: &[f64], solution_vector: &mut [f64], solution_num_nz: Option<&mut [HighsInt]>, solution_indices: Option<&mut [HighsInt]>) -> HighsStatus {
        // Ported by factor
        self.log_header();
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getBasisTransposeSolve");
        }
        let num_row = self.model_.lp_.num_row_ as usize;
        let mut x_rhs = vec![0.0; num_row];
        x_rhs[..num_row].copy_from_slice(&rhs[..num_row]);
        self.basis_solve_interface(&x_rhs, solution_vector, solution_num_nz, solution_indices, true);
        HighsStatus::kOk
    }

    pub fn get_reduced_row(&mut self, row: HighsInt, row_vector: &mut [f64], row_num_nz: Option<&mut [HighsInt]>, row_indices: Option<&mut [HighsInt]>, pass_basis_inverse_row_vector: Option<&[f64]>) -> HighsStatus {
        // Ported by factor
        self.log_header();
        // Ensure that the LP is column-wise
        self.model_.lp_.ensure_colwise();
        let lp_num_row = self.model_.lp_.num_row_;
        if row < 0 || row >= lp_num_row {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Row index {} out of range [0, {}] in getReducedRow\n", row, lp_num_row - 1),
            );
            return HighsStatus::kError;
        }
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getReducedRow");
        }
        let num_row = lp_num_row as usize;
        let mut basis_inverse_row: Vec<f64> = Vec::new();
        let basis_inverse_row_vector: &[f64] = match pass_basis_inverse_row_vector {
            Some(v) => v,
            None => {
                let mut rhs = vec![0.0; num_row];
                rhs[row as usize] = 1.0;
                basis_inverse_row.resize(num_row, 0.0);
                // Form B^{-T}e_{row}
                self.basis_solve_interface(&rhs, &mut basis_inverse_row, None, None, true);
                &basis_inverse_row
            }
        };
        let lp = &self.model_.lp_;
        let return_indices = row_num_nz.is_some();
        let mut num_nz: HighsInt = 0;
        let mut row_indices = row_indices;
        for col in 0..lp.num_col_ as usize {
            let mut value = 0.0;
            for el in lp.a_matrix_.start_[col] as usize..lp.a_matrix_.start_[col + 1] as usize {
                let row = lp.a_matrix_.index_[el] as usize;
                value += lp.a_matrix_.value_[el] * basis_inverse_row_vector[row];
            }
            row_vector[col] = 0.0;
            if value.abs() > kHighsTiny {
                if return_indices {
                    if let Some(ri) = row_indices.as_deref_mut() {
                        ri[num_nz as usize] = col as HighsInt;
                    }
                    num_nz += 1;
                }
                row_vector[col] = value;
            }
        }
        if let Some(n) = row_num_nz {
            n[0] = num_nz;
        }
        HighsStatus::kOk
    }

    pub fn get_reduced_column(&mut self, col: HighsInt, col_vector: &mut [f64], col_num_nz: Option<&mut [HighsInt]>, col_indices: Option<&mut [HighsInt]>) -> HighsStatus {
        // Ported by factor
        self.log_header();
        // Ensure that the LP is column-wise
        self.model_.lp_.ensure_colwise();
        let lp = &self.model_.lp_;
        if col < 0 || col >= lp.num_col_ {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Column index {} out of range [0, {}] in getReducedColumn\n", col, lp.num_col_ - 1),
            );
            return HighsStatus::kError;
        }
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getReducedColumn");
        }
        let mut rhs = vec![0.0; lp.num_row_ as usize];
        for el in lp.a_matrix_.start_[col as usize] as usize..lp.a_matrix_.start_[col as usize + 1] as usize {
            rhs[lp.a_matrix_.index_[el] as usize] = lp.a_matrix_.value_[el];
        }
        self.basis_solve_interface(&rhs, col_vector, col_num_nz, col_indices, false);
        HighsStatus::kOk
    }

    pub fn get_kappa(&self, kappa: &mut f64, exact: bool, report: bool) -> HighsStatus {
        // Ported by factor
        self.log_header();
        if !self.ekk_instance_.status_.has_invert {
            return self.invert_requirement_error("getKappa");
        }
        *kappa = self.ekk_instance_.compute_basis_condition(&self.model_.lp_, exact, report);
        HighsStatus::kOk
    }

    pub fn get_num_col(&self) -> HighsInt {
        self.model_.lp_.num_col_
    }

    pub fn get_num_row(&self) -> HighsInt {
        self.model_.lp_.num_row_
    }

    pub fn get_num_nz(&self) -> HighsInt {
        self.model_.lp_.num_nz()
    }

    pub fn get_hessian_num_nz(&self) -> HighsInt {
        self.model_.hessian_.num_nz()
    }

    pub fn get_objective_sense(&self, sense: &mut ObjSense) -> HighsStatus {
        *sense = self.model_.lp_.sense_;
        HighsStatus::kOk
    }

    pub fn get_objective_offset(&self, offset: &mut f64) -> HighsStatus {
        *offset = self.model_.lp_.offset_;
        HighsStatus::kOk
    }

    pub fn get_cols_by_range(&self, from_col: HighsInt, to_col: HighsInt, num_col: &mut HighsInt, cost: &mut [f64], lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        self.log_header();
        if from_col > to_col {
            *num_col = 0;
            *num_nz = 0;
            return HighsStatus::kOk;
        }
        let mut ic = HighsIndexCollection::default();
        let dim = self.model_.lp_.num_col_;
        if create_by_range(&mut ic, from_col, to_col, dim) != 0 {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, &format!("Interval [{from_col}, {to_col}] supplied to Highs::getCols is out of range [0, {dim})\n"));
            return HighsStatus::kError;
        }
        self.get_cols_interface(&ic, num_col, cost, lower, upper, num_nz, start, index, value);
        HighsStatus::kOk
    }

    pub fn get_cols_by_set(&self, num_set_entries: HighsInt, set: &[HighsInt], num_col: &mut HighsInt, cost: &mut [f64], lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 { return self.negative_argument_error("getCols", "num_set_entries"); }
        if num_set_entries == 0 {
            *num_col = 0;
            *num_nz = 0;
            return HighsStatus::kOk;
        }
        if set.is_empty() { return self.null_argument_error("getCols", "set"); }
        let mut ic = HighsIndexCollection::default();
        let dim = self.model_.lp_.num_col_;
        let error = create_by_set(&mut ic, num_set_entries, set, dim);
        if error != 0 {
            return analyse_set_create_error(&self.options_.log_options, "getCols", error, false, num_set_entries, set, dim);
        }
        self.get_cols_interface(&ic, num_col, cost, lower, upper, num_nz, start, index, value);
        HighsStatus::kOk
    }

    pub fn get_cols_by_mask(&self, mask: &[HighsInt], num_col: &mut HighsInt, cost: &mut [f64], lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        self.log_header();
        let dim = self.model_.lp_.num_col_;
        if dim != 0 && mask.is_empty() { return self.null_argument_error("getCols", "mask"); }
        let mut ic = HighsIndexCollection::default();
        let error = create_by_mask(&mut ic, mask, dim);
        debug_assert_eq!(error, 0);
        self.get_cols_interface(&ic, num_col, cost, lower, upper, num_nz, start, index, value);
        HighsStatus::kOk
    }

    fn get_cols_interface(&self, ic: &HighsIndexCollection, num_col: &mut HighsInt, cost: &mut [f64], lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) {
        let lp = &self.model_.lp_;
        let get = if lp.a_matrix_.is_colwise() { get_sub_vectors } else { get_sub_vectors_transpose };
        get(ic, lp.num_col_, &lp.col_cost_, &lp.col_lower_, &lp.col_upper_, &lp.a_matrix_, num_col, cost, lower, upper, num_nz, start, index, value);
    }

    pub fn get_col_name(&self, col: HighsInt, name: &mut String) -> HighsStatus {
        self.get_col_or_row_name(&self.model_.lp_, true, col, name)
    }

    pub fn get_col_by_name(&mut self, name: &str, col: &mut HighsInt) -> HighsStatus {
        self.log_header();
        let lp = &mut self.model_.lp_;
        if lp.col_names_.is_empty() {
            return HighsStatus::kError;
        }
        if lp.col_hash_.size() == 0 {
            lp.col_hash_.form(&lp.col_names_);
        }
        crate::lp_data::highs_lp_utils::get_index_from_name(
            &self.options_.log_options, "Highs::getColByName", true, name, &mut lp.col_hash_, col, &lp.col_names_,
        )
    }

    pub fn get_col_integrality(&self, col: HighsInt, integrality: &mut HighsVarType) -> HighsStatus {
        self.log_header();
        let lp = &self.model_.lp_;
        if col < 0 || col >= lp.num_col_ {
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                &format!("Index {col} for column integrality is outside the range [0, num_col = {})\n", lp.num_col_));
            return HighsStatus::kError;
        }
        *integrality = lp.integrality_.get(col as usize).copied().unwrap_or(HighsVarType::kContinuous);
        HighsStatus::kOk
    }

    pub fn get_rows_by_range(&self, from_row: HighsInt, to_row: HighsInt, num_row: &mut HighsInt, lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        self.log_header();
        if from_row > to_row {
            *num_row = 0;
            *num_nz = 0;
            return HighsStatus::kOk;
        }
        let mut ic = HighsIndexCollection::default();
        let dim = self.model_.lp_.num_row_;
        if create_by_range(&mut ic, from_row, to_row, dim) != 0 {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, &format!("Interval [{from_row}, {to_row}] supplied to Highs::getRows is out of range [0, {dim})\n"));
            return HighsStatus::kError;
        }
        self.get_rows_interface(&ic, num_row, lower, upper, num_nz, start, index, value);
        HighsStatus::kOk
    }

    pub fn get_rows_by_set(&self, num_set_entries: HighsInt, set: &[HighsInt], num_row: &mut HighsInt, lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 { return self.negative_argument_error("getRows", "num_set_entries"); }
        if num_set_entries == 0 {
            *num_row = 0;
            *num_nz = 0;
            return HighsStatus::kOk;
        }
        if set.is_empty() { return self.null_argument_error("getRows", "set"); }
        let mut ic = HighsIndexCollection::default();
        let dim = self.model_.lp_.num_row_;
        let error = create_by_set(&mut ic, num_set_entries, set, dim);
        if error != 0 {
            return analyse_set_create_error(&self.options_.log_options, "getRows", error, false, num_set_entries, set, dim);
        }
        self.get_rows_interface(&ic, num_row, lower, upper, num_nz, start, index, value);
        HighsStatus::kOk
    }

    pub fn get_rows_by_mask(&self, mask: &[HighsInt], num_row: &mut HighsInt, lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        self.log_header();
        let dim = self.model_.lp_.num_row_;
        if dim != 0 && mask.is_empty() { return self.null_argument_error("getRows", "mask"); }
        let mut ic = HighsIndexCollection::default();
        let error = create_by_mask(&mut ic, mask, dim);
        debug_assert_eq!(error, 0);
        self.get_rows_interface(&ic, num_row, lower, upper, num_nz, start, index, value);
        HighsStatus::kOk
    }

    fn get_rows_interface(&self, ic: &HighsIndexCollection, num_row: &mut HighsInt, lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) {
        let lp = &self.model_.lp_;
        let get = if lp.a_matrix_.is_colwise() { get_sub_vectors_transpose } else { get_sub_vectors };
        get(ic, lp.num_row_, &[], &lp.row_lower_, &lp.row_upper_, &lp.a_matrix_, num_row, &mut [], lower, upper, num_nz, start, index, value);
    }

    pub fn get_row_name(&self, row: HighsInt, name: &mut String) -> HighsStatus {
        self.get_col_or_row_name(&self.model_.lp_, false, row, name)
    }

    pub fn get_row_by_name(&mut self, name: &str, row: &mut HighsInt) -> HighsStatus {
        self.log_header();
        let lp = &mut self.model_.lp_;
        if lp.row_names_.is_empty() {
            return HighsStatus::kError;
        }
        if lp.row_hash_.size() == 0 {
            lp.row_hash_.form(&lp.row_names_);
        }
        crate::lp_data::highs_lp_utils::get_index_from_name(
            &self.options_.log_options, "Highs::getRowByName", false, name, &mut lp.row_hash_, row, &lp.row_names_,
        )
    }

    pub fn get_coeff(&self, row: HighsInt, col: HighsInt, value: &mut f64) -> HighsStatus {
        self.log_header();
        let lp = &self.model_.lp_;
        for (kind, index, limit) in [("Row", row, lp.num_row_), ("Col", col, lp.num_col_)] {
            if index < 0 || index >= limit {
                highs_log_user(&self.options_.log_options, HighsLogType::kError,
                    &format!("{kind} {index} supplied to Highs::getCoeff is not in the range [0, {limit}]\n"));
                return HighsStatus::kError;
            }
        }
        let a = &lp.a_matrix_;
        let (vector, target) = if a.is_colwise() { (col as usize, row) } else { (row as usize, col) };
        *value = 0.0;
        for el in a.start_[vector] as usize..a.start_[vector + 1] as usize {
            if a.index_[el] == target {
                *value = a.value_[el];
                break;
            }
        }
        HighsStatus::kOk
    }

    pub fn write_model(&mut self, filename: &str) -> HighsStatus {
        self.log_header();
        let status = Self::write_local_model_file(&self.options_, &mut self.model_, filename);
        self.return_from_highs(status)
    }

    pub fn write_presolved_model(&mut self, filename: &str) -> HighsStatus {
        self.log_header();
        let status = Self::write_local_model_file(&self.options_, &mut self.presolved_model_, filename);
        self.return_from_highs(status)
    }

    pub fn write_iis_model(&mut self, filename: &str) -> HighsStatus {
        self.log_header();
        let status = self.get_iis_interface();
        if status == HighsStatus::kError { return status; }
        let status = Self::write_local_model_file(&self.options_, &mut self.iis_.model_, filename);
        self.return_from_highs(status)
    }

    pub fn write_local_model(&mut self, model: &mut HighsModel, filename: &str) -> HighsStatus {
        self.log_header();
        let status = Self::write_local_model_file(&self.options_, model, filename);
        self.return_from_highs(status)
    }

    fn write_local_model_file(options: &HighsOptions, model: &mut HighsModel, filename: &str) -> HighsStatus {
        let log = &options.log_options;
        let lp = &mut model.lp_;
        lp.set_matrix_dimensions();
        let ext = get_filename_ext(filename);
        let file_type = match ext.to_ascii_lowercase().as_str() {
            "mps" => HighsFileType::kMps,
            "lp" => HighsFileType::kLp,
            _ => HighsFileType::kMinimal,
        };
        let status = interpret_call_status(log, crate::lp_data::highs_model_utils::normalise_names(log, lp, file_type),
            HighsStatus::kOk, "normaliseNames");
        debug_assert!(status != HighsStatus::kError);
        lp.ensure_colwise();
        let q = &model.hessian_;
        if !lp.legal_dimensions("writeLocalModel", log)
            || (q.dim_ > 0 && !q.legal_dimensions(log))
            || lp.a_matrix_.assess_start(log) == HighsStatus::kError
            || lp.a_matrix_.assess_index_bounds(log) == HighsStatus::kError
        {
            return HighsStatus::kError;
        }
        if lp.col_hash_.has_duplicate(&lp.col_names_) {
            highs_log_user(log, HighsLogType::kError, "Model has repeated column names\n");
            return HighsStatus::kError;
        }
        if lp.row_hash_.has_duplicate(&lp.row_names_) {
            highs_log_user(log, HighsLogType::kError, "Model has repeated row names\n");
            return HighsStatus::kError;
        }
        if filename.is_empty() {
            crate::lp_data::highs_lp_utils::report_lp(log, lp, HighsLogType::kVerbose);
            if q.dim_ > 0 {
                debug_assert!(q.format_ == HessianFormat::kTriangular);
                highs_log_user(log, HighsLogType::kInfo, "Hessian Index              Value\n");
                for col in 0..q.dim_ as usize {
                    highs_log_user(log, HighsLogType::kInfo, &format!("    {col:8} Start   {:10}\n", q.start_[col]));
                    for el in q.start_[col] as usize..q.start_[col + 1] as usize {
                        highs_log_user(log, HighsLogType::kInfo, &format!("          {:8} {:>12}\n", q.index_[el], c_format_g(q.value_[el], 6)));
                    }
                }
                highs_log_user(log, HighsLogType::kInfo, &format!("             Start   {:10}\n", q.num_nz()));
            } else if q.is_oracle() {
                highs_log_user(log, HighsLogType::kInfo, "Hessian is represented via an oracle\n");
            }
            return status;
        }
        if q.is_oracle() {
            highs_log_user(log, HighsLogType::kError,
                &format!("Cannot write QP to an {ext} file with Hessian represented via an oracle\n"));
            return HighsStatus::kError;
        }
        let Some(mut writer) = crate::io::filereader::get_filereader(log, filename) else {
            highs_log_user(log, HighsLogType::kError, &format!("Model file {filename} not supported\n"));
            return HighsStatus::kError;
        };
        highs_log_user(log, HighsLogType::kInfo, &format!("Writing the model to {filename}\n"));
        interpret_call_status(log, writer.write_model_to_file(options, filename, model), status, "writeModelToFile")
    }

    pub fn write_basis(&mut self, filename: &str) -> HighsStatus {
        // Ported by factor
        self.log_header();
        let mut return_status = HighsStatus::kOk;
        let mut file: Option<std::fs::File> = None;
        let mut file_type = HighsFileType::kFull;
        let call_status = self.open_write_file(filename, "writeBasis", &mut file, &mut file_type);
        return_status = interpret_call_status(&self.options_.log_options, call_status, return_status, "openWriteFile");
        if return_status == HighsStatus::kError {
            return return_status;
        }
        let call_status = crate::lp_data::highs_model_utils::normalise_names(
            &self.options_.log_options,
            &mut self.model_.lp_,
            HighsFileType::kMps,
        );
        return_status = interpret_call_status(&self.options_.log_options, call_status, return_status, "normaliseNames");
        debug_assert!(call_status != HighsStatus::kError);
        // Report to user that basis is being written
        if !filename.is_empty() {
            if !self.basis_.valid {
                highs_log_user(
                    &self.options_.log_options,
                    HighsLogType::kWarning,
                    &format!("No basis to write: generated null basis file {filename}\n"),
                );
                return_status = HighsStatus::kWarning;
            } else {
                highs_log_user(
                    &self.options_.log_options,
                    HighsLogType::kInfo,
                    &format!("Writing the basis to {filename}\n"),
                );
            }
        }
        let mut output = match file.as_mut() {
            Some(f) => HighsOutput::File(f),
            None => HighsOutput::Stdout,
        };
        crate::lp_data::highs_lp_utils::write_basis_file(&mut output, &self.options_, &self.model_.lp_, &self.basis_);
        return_status
    }

    pub fn change_objective_sense(&mut self, sense: ObjSense) -> HighsStatus {
        self.change_objective_sense_raw(sense as HighsInt)
    }

    // C++ allows ObjSense(42); validate before constructing a Rust enum.
    pub fn change_objective_sense_raw(&mut self, raw: HighsInt) -> HighsStatus {
        self.log_header();
        let sense = if raw == ObjSense::kMinimize as HighsInt {
            ObjSense::kMinimize
        } else if raw == ObjSense::kMaximize as HighsInt {
            ObjSense::kMaximize
        } else {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "changeObjectiveSense: sense is not minimize or maximize\n");
            return HighsStatus::kError;
        };
        if (sense == ObjSense::kMinimize) != (self.model_.lp_.sense_ == ObjSense::kMinimize) {
            self.model_.lp_.sense_ = sense;
            // Nontrivial change
            self.clear_derived_model_properties();
            self.invalidate_model_status_solution_and_info();
        }
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn change_objective_offset(&mut self, offset: f64) -> HighsStatus {
        self.log_header();
        // Update the objective value
        self.info_.objective_function_value += offset - self.model_.lp_.offset_;
        self.model_.lp_.offset_ = offset;
        self.presolved_model_.lp_.offset_ += offset;
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn change_col_integrality(&mut self, col: HighsInt, integrality: HighsVarType) -> HighsStatus {
        self.log_header();
        self.change_cols_integrality_by_set(1, &[col], &[integrality])
    }

    pub fn change_cols_integrality_by_range(&mut self, from_col: HighsInt, to_col: HighsInt, integrality: &[HighsVarType]) -> HighsStatus {
        self.log_header();
        if from_col <= to_col && integrality.is_empty() {
            return self.null_argument_error("changeColsIntegrality", "integrality");
        }
        self.clear_presolve();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_range(&mut index_collection, from_col, to_col, self.model_.lp_.num_col_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!(
                    "Interval [{}, {}] supplied to Highs::changeColsIntegrality is out of range [0, {})\n",
                    from_col, to_col, self.model_.lp_.num_col_
                ),
            );
            return HighsStatus::kError;
        }
        let call_status = self.change_integrality_interface(&mut index_collection, integrality);
        let mut return_status = HighsStatus::kOk;
        return_status = interpret_call_status(&self.options_.log_options, call_status, return_status, "changeIntegrality");
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn change_cols_integrality_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt], integrality: &[HighsVarType]) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("changeColsIntegrality", "num_set_entries");
        }
        if num_set_entries == 0 {
            return HighsStatus::kOk;
        }
        if set.is_empty() {
            return self.null_argument_error("changeColsIntegrality", "set");
        }
        if integrality.is_empty() {
            return self.null_argument_error("changeColsIntegrality", "integrality");
        }
        self.clear_presolve();
        // Ensure that the set and data are in ascending order
        let n = num_set_entries as usize;
        let mut local_integrality: Vec<HighsVarType> = integrality[..n].to_vec();
        let mut local_set: Vec<HighsInt> = set[..n].to_vec();
        sort_set_data(num_set_entries, &mut local_set, &[integrality], &mut [&mut local_integrality[..]]);
        let mut index_collection = HighsIndexCollection::default();
        let num_col = self.model_.lp_.num_col_;
        let create_error = create_by_set(&mut index_collection, num_set_entries, &local_set, num_col);
        if create_error != 0 {
            return analyse_set_create_error(&self.options_.log_options, "changeColsIntegrality", create_error, true, num_set_entries, &local_set, num_col);
        }
        let return_status = self.change_integrality_interface(&mut index_collection, &local_integrality);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn change_cols_integrality_by_mask(&mut self, mask: &[HighsInt], integrality: &[HighsVarType]) -> HighsStatus {
        self.log_header();
        let num_col = self.model_.lp_.num_col_;
        if num_col != 0 && mask.is_empty() {
            return self.null_argument_error("changeColsIntegrality", "mask");
        }
        if num_col != 0 && integrality.is_empty() {
            return self.null_argument_error("changeColsIntegrality", "integrality");
        }
        self.clear_presolve();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_mask(&mut index_collection, mask, num_col);
        debug_assert!(create_error == 0);
        let return_status = self.change_integrality_interface(&mut index_collection, integrality);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn clear_integrality(&mut self) -> HighsStatus {
        self.model_.lp_.integrality_.clear();
        HighsStatus::kOk
    }

    pub fn change_col_cost(&mut self, col: HighsInt, cost: f64) -> HighsStatus {
        self.change_cols_cost_by_set(1, &[col], &[cost])
    }

    pub fn change_cols_cost_by_range(&mut self, from_col: HighsInt, to_col: HighsInt, cost: &[f64]) -> HighsStatus {
        self.log_header();
        if from_col <= to_col && cost.is_empty() {
            return self.null_argument_error("changeColsCost", "cost");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_range(&mut index_collection, from_col, to_col, self.model_.lp_.num_col_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Interval [{}, {}] supplied to Highs::changeColsCost is out of range [0, {})\n", from_col, to_col, self.model_.lp_.num_col_),
            );
            return HighsStatus::kError;
        }
        let return_status = self.change_costs_interface(&mut index_collection, cost);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn change_cols_cost_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt], cost: &[f64]) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("changeColsCost", "num_set_entries");
        }
        if num_set_entries == 0 {
            return HighsStatus::kOk;
        }
        if set.is_empty() {
            return self.null_argument_error("changeColsCost", "set");
        }
        if cost.is_empty() {
            return self.null_argument_error("changeColsCost", "cost");
        }
        // Check for NULL data in "set" version of changeColsCost since
        // values are sorted with set
        if double_user_data_not_null(&self.options_.log_options, Some(cost), "column costs") {
            return HighsStatus::kError;
        }
        self.clear_derived_model_properties();
        // Ensure that the set and data are in ascending order
        let n = num_set_entries as usize;
        let mut local_cost: Vec<f64> = cost[..n].to_vec();
        let mut local_set: Vec<HighsInt> = set[..n].to_vec();
        sort_set_data(num_set_entries, &mut local_set, &[cost], &mut [&mut local_cost[..]]);
        let mut index_collection = HighsIndexCollection::default();
        let num_col = self.model_.lp_.num_col_;
        let create_error = create_by_set(&mut index_collection, num_set_entries, &local_set, num_col);
        if create_error != 0 {
            return analyse_set_create_error(&self.options_.log_options, "changeColsCost", create_error, true, num_set_entries, &local_set, num_col);
        }
        let return_status = self.change_costs_interface(&mut index_collection, &local_cost);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn change_cols_cost_by_mask(&mut self, mask: &[HighsInt], cost: &[f64]) -> HighsStatus {
        self.log_header();
        let num_col = self.model_.lp_.num_col_;
        if num_col != 0 && mask.is_empty() {
            return self.null_argument_error("changeColsCost", "mask");
        }
        if num_col != 0 && cost.is_empty() {
            return self.null_argument_error("changeColsCost", "cost");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_mask(&mut index_collection, mask, num_col);
        debug_assert!(create_error == 0);
        let return_status = self.change_costs_interface(&mut index_collection, cost);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn change_col_bounds(&mut self, col: HighsInt, lower: f64, upper: f64) -> HighsStatus {
        self.log_header();
        self.change_cols_bounds_by_set(1, &[col], &[lower], &[upper])
    }

    pub fn change_cols_bounds_by_range(&mut self, from_col: HighsInt, to_col: HighsInt, lower: &[f64], upper: &[f64]) -> HighsStatus {
        self.log_header();
        if from_col <= to_col && lower.is_empty() {
            return self.null_argument_error("changeColsBounds", "lower");
        }
        if from_col <= to_col && upper.is_empty() {
            return self.null_argument_error("changeColsBounds", "upper");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_range(&mut index_collection, from_col, to_col, self.model_.lp_.num_col_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Interval [{}, {}] supplied to Highs::changeColsBounds is out of range [0, {})\n", from_col, to_col, self.model_.lp_.num_col_),
            );
            return HighsStatus::kError;
        }
        let return_status = self.change_col_bounds_interface(&mut index_collection, lower, upper);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn change_cols_bounds_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt], lower: &[f64], upper: &[f64]) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("changeColsBounds", "num_set_entries");
        }
        if num_set_entries == 0 {
            return HighsStatus::kOk;
        }
        if set.is_empty() {
            return self.null_argument_error("changeColsBounds", "set");
        }
        if lower.is_empty() {
            return self.null_argument_error("changeColsBounds", "lower");
        }
        if upper.is_empty() {
            return self.null_argument_error("changeColsBounds", "upper");
        }
        self.clear_derived_model_properties();
        // Ensure that the set and data are in ascending order
        let n = num_set_entries as usize;
        let mut local_lower: Vec<f64> = lower[..n].to_vec();
        let mut local_upper: Vec<f64> = upper[..n].to_vec();
        let mut local_set: Vec<HighsInt> = set[..n].to_vec();
        sort_set_data(num_set_entries, &mut local_set, &[lower, upper], &mut [&mut local_lower[..], &mut local_upper[..]]);
        let mut index_collection = HighsIndexCollection::default();
        let num_col = self.model_.lp_.num_col_;
        let create_error = create_by_set(&mut index_collection, num_set_entries, &local_set, num_col);
        if create_error != 0 {
            return analyse_set_create_error(&self.options_.log_options, "changeColsBounds", create_error, true, num_set_entries, &local_set, num_col);
        }
        let return_status = self.change_col_bounds_interface(&mut index_collection, &local_lower, &local_upper);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn change_cols_bounds_by_mask(&mut self, mask: &[HighsInt], lower: &[f64], upper: &[f64]) -> HighsStatus {
        self.log_header();
        let num_col = self.model_.lp_.num_col_;
        if num_col != 0 && mask.is_empty() {
            return self.null_argument_error("changeColsBounds", "mask");
        }
        if num_col != 0 && lower.is_empty() {
            return self.null_argument_error("changeColsBounds", "lower");
        }
        if num_col != 0 && upper.is_empty() {
            return self.null_argument_error("changeColsBounds", "upper");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_mask(&mut index_collection, mask, num_col);
        debug_assert!(create_error == 0);
        let return_status = self.change_col_bounds_interface(&mut index_collection, lower, upper);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn change_row_bounds(&mut self, row: HighsInt, lower: f64, upper: f64) -> HighsStatus {
        self.log_header();
        self.change_rows_bounds_by_set(1, &[row], &[lower], &[upper])
    }

    pub fn change_rows_bounds_by_range(&mut self, from_row: HighsInt, to_row: HighsInt, lower: &[f64], upper: &[f64]) -> HighsStatus {
        self.log_header();
        if from_row <= to_row && lower.is_empty() {
            return self.null_argument_error("changeRowsBounds", "lower");
        }
        if from_row <= to_row && upper.is_empty() {
            return self.null_argument_error("changeRowsBounds", "upper");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_range(&mut index_collection, from_row, to_row, self.model_.lp_.num_row_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Interval [{}, {}] supplied to Highs::changeRowsBounds is out of range [0, {})\n", from_row, to_row, self.model_.lp_.num_row_),
            );
            return HighsStatus::kError;
        }
        let return_status = self.change_row_bounds_interface(&mut index_collection, lower, upper);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn change_rows_bounds_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt], lower: &[f64], upper: &[f64]) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("changeRowsBounds", "num_set_entries");
        }
        if num_set_entries == 0 {
            return HighsStatus::kOk;
        }
        if set.is_empty() {
            return self.null_argument_error("changeRowsBounds", "set");
        }
        if lower.is_empty() {
            return self.null_argument_error("changeRowsBounds", "lower");
        }
        if upper.is_empty() {
            return self.null_argument_error("changeRowsBounds", "upper");
        }
        self.clear_derived_model_properties();
        // Ensure that the set and data are in ascending order
        let n = num_set_entries as usize;
        let mut local_lower: Vec<f64> = lower[..n].to_vec();
        let mut local_upper: Vec<f64> = upper[..n].to_vec();
        let mut local_set: Vec<HighsInt> = set[..n].to_vec();
        sort_set_data(num_set_entries, &mut local_set, &[lower, upper], &mut [&mut local_lower[..], &mut local_upper[..]]);
        let mut index_collection = HighsIndexCollection::default();
        let num_row = self.model_.lp_.num_row_;
        let create_error = create_by_set(&mut index_collection, num_set_entries, &local_set, num_row);
        if create_error != 0 {
            return analyse_set_create_error(&self.options_.log_options, "changeRowsBounds", create_error, true, num_set_entries, &local_set, num_row);
        }
        let return_status = self.change_row_bounds_interface(&mut index_collection, &local_lower, &local_upper);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn change_rows_bounds_by_mask(&mut self, mask: &[HighsInt], lower: &[f64], upper: &[f64]) -> HighsStatus {
        self.log_header();
        let num_row = self.model_.lp_.num_row_;
        if num_row != 0 && mask.is_empty() {
            return self.null_argument_error("changeRowsBounds", "mask");
        }
        if num_row != 0 && lower.is_empty() {
            return self.null_argument_error("changeRowsBounds", "lower");
        }
        if num_row != 0 && upper.is_empty() {
            return self.null_argument_error("changeRowsBounds", "upper");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_mask(&mut index_collection, mask, num_row);
        debug_assert!(create_error == 0);
        let return_status = self.change_row_bounds_interface(&mut index_collection, lower, upper);
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn change_coeff(&mut self, row: HighsInt, col: HighsInt, value: f64) -> HighsStatus {
        self.log_header();
        if row < 0 || row >= self.model_.lp_.num_row_ {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Row {} supplied to Highs::changeCoeff is not in the range [0, {}]\n", row, self.model_.lp_.num_row_),
            );
            return HighsStatus::kError;
        }
        if col < 0 || col >= self.model_.lp_.num_col_ {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Col {} supplied to Highs::changeCoeff is not in the range [0, {}]\n", col, self.model_.lp_.num_col_),
            );
            return HighsStatus::kError;
        }
        let abs_value = value.abs();
        if abs_value >= self.options_.large_matrix_value {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!(
                    "|Value| of {} supplied to Highs::changeCoeff is greater than {}\n",
                    c_format_g(abs_value, 6),
                    c_format_g(self.options_.large_matrix_value, 6)
                ),
            );
            return HighsStatus::kError;
        }
        let call_status = self.change_coeff_interface(row, col, value);
        self.return_from_highs(call_status)
    }

    pub fn set_matrix_format(&mut self, desired_format: MatrixFormat) -> HighsStatus {
        self.model_.lp_.set_format(desired_format);
        HighsStatus::kOk
    }

    pub fn add_col(&mut self, cost: f64, lower: f64, upper: f64, num_new_nz: HighsInt, indices: &[HighsInt], values: &[f64]) -> HighsStatus {
        self.log_header();
        let starts: HighsInt = 0;
        self.add_cols(1, &[cost], &[lower], &[upper], num_new_nz, &[starts], indices, values)
    }

    pub fn add_cols(&mut self, num_new_col: HighsInt, cost: &[f64], lower: &[f64], upper: &[f64], num_new_nz: HighsInt, starts: &[HighsInt], indices: &[HighsInt], values: &[f64]) -> HighsStatus {
        self.log_header();
        if num_new_col < 0 {
            return self.negative_argument_error("addCols", "num_new_col");
        }
        if num_new_nz < 0 {
            return self.negative_argument_error("addCols", "num_new_nz");
        }
        if num_new_col == 0 {
            return HighsStatus::kOk;
        }
        if cost.is_empty() {
            return self.null_argument_error("addCols", "costs");
        }
        if lower.is_empty() {
            return self.null_argument_error("addCols", "lower_bounds");
        }
        if upper.is_empty() {
            return self.null_argument_error("addCols", "upper_bounds");
        }
        if num_new_nz != 0 {
            if starts.is_empty() {
                return self.null_argument_error("addCols", "starts");
            }
            if indices.is_empty() {
                return self.null_argument_error("addCols", "indices");
            }
            if values.is_empty() {
                return self.null_argument_error("addCols", "values");
            }
        }
        let mut return_status = HighsStatus::kOk;
        self.clear_derived_model_properties();
        let call_status = self.add_cols_interface(num_new_col, cost, lower, upper, num_new_nz, starts, indices, values);
        return_status = interpret_call_status(&self.options_.log_options, call_status, return_status, "addCols");
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    /// `addVar(lower = 0, upper = kHighsInf)`, inline in Highs.h.
    pub fn add_var(&mut self, lower: f64, upper: f64) -> HighsStatus {
        self.add_vars(1, &[lower], &[upper])
    }

    pub fn add_vars(&mut self, num_new_var: HighsInt, lower: &[f64], upper: &[f64]) -> HighsStatus {
        self.log_header();
        let return_status = HighsStatus::kOk;
        // Avoid touching entry [0] of a vector of size 0
        if num_new_var <= 0 {
            return self.return_from_highs(return_status);
        }
        let cost: Vec<f64> = vec![0.0; num_new_var as usize];
        self.add_cols(num_new_var, &cost, lower, upper, 0, &[], &[], &[])
    }

    pub fn add_row(&mut self, lower: f64, upper: f64, num_new_nz: HighsInt, indices: &[HighsInt], values: &[f64]) -> HighsStatus {
        self.log_header();
        let starts: HighsInt = 0;
        self.add_rows(1, &[lower], &[upper], num_new_nz, &[starts], indices, values)
    }

    pub fn add_rows(&mut self, num_new_row: HighsInt, lower: &[f64], upper: &[f64], num_new_nz: HighsInt, starts: &[HighsInt], indices: &[HighsInt], values: &[f64]) -> HighsStatus {
        self.log_header();
        if num_new_row < 0 {
            return self.negative_argument_error("addRows", "num_new_row");
        }
        if num_new_nz < 0 {
            return self.negative_argument_error("addRows", "num_new_nz");
        }
        if num_new_row == 0 {
            return HighsStatus::kOk;
        }
        if lower.is_empty() {
            return self.null_argument_error("addRows", "lower_bounds");
        }
        if upper.is_empty() {
            return self.null_argument_error("addRows", "upper_bounds");
        }
        if num_new_nz != 0 {
            if starts.is_empty() {
                return self.null_argument_error("addRows", "starts");
            }
            if indices.is_empty() {
                return self.null_argument_error("addRows", "indices");
            }
            if values.is_empty() {
                return self.null_argument_error("addRows", "values");
            }
        }
        let mut return_status = HighsStatus::kOk;
        self.clear_derived_model_properties();
        let call_status = self.add_rows_interface(num_new_row, lower, upper, num_new_nz, starts, indices, values);
        return_status = interpret_call_status(&self.options_.log_options, call_status, return_status, "addRows");
        if return_status == HighsStatus::kError {
            return HighsStatus::kError;
        }
        self.return_from_highs(return_status)
    }

    pub fn ensure_colwise(&mut self) -> HighsStatus {
        self.model_.lp_.ensure_colwise();
        HighsStatus::kOk
    }

    pub fn ensure_rowwise(&mut self) -> HighsStatus {
        self.model_.lp_.ensure_rowwise();
        HighsStatus::kOk
    }

    pub fn delete_cols_by_range(&mut self, from_col: HighsInt, to_col: HighsInt) -> HighsStatus {
        self.log_header();
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_range(&mut index_collection, from_col, to_col, self.model_.lp_.num_col_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Interval [{}, {}] supplied to Highs::deleteCols is out of range [0, {})\n", from_col, to_col, self.model_.lp_.num_col_),
            );
            return HighsStatus::kError;
        }
        self.delete_cols_interface(&mut index_collection);
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn delete_cols_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt]) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("deleteCols", "num_set_entries");
        }
        if num_set_entries == 0 {
            return HighsStatus::kOk;
        }
        if set.is_empty() {
            return self.null_argument_error("deleteCols", "set");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let num_col = self.model_.lp_.num_col_;
        let create_error = create_by_set(&mut index_collection, num_set_entries, set, num_col);
        if create_error != 0 {
            return analyse_set_create_error(&self.options_.log_options, "deleteCols", create_error, false, num_set_entries, set, num_col);
        }
        self.delete_cols_interface(&mut index_collection);
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn delete_cols_by_mask(&mut self, mask: &mut [HighsInt]) -> HighsStatus {
        self.log_header();
        if self.model_.lp_.num_col_ != 0 && mask.is_empty() {
            return self.null_argument_error("deleteCols", "mask");
        }
        self.clear_derived_model_properties();
        let original_num_col = self.model_.lp_.num_col_;
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_mask(&mut index_collection, mask, original_num_col);
        debug_assert!(create_error == 0);
        self.delete_cols_interface(&mut index_collection);
        for i_col in 0..original_num_col as usize {
            mask[i_col] = index_collection.mask_[i_col];
        }
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn delete_rows_by_range(&mut self, from_row: HighsInt, to_row: HighsInt) -> HighsStatus {
        self.log_header();
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_range(&mut index_collection, from_row, to_row, self.model_.lp_.num_row_);
        if create_error != 0 {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!("Interval [{}, {}] supplied to Highs::deleteRows is out of range [0, {})\n", from_row, to_row, self.model_.lp_.num_row_),
            );
            return HighsStatus::kError;
        }
        self.delete_rows_interface(&mut index_collection);
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn delete_rows_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt]) -> HighsStatus {
        self.log_header();
        if num_set_entries < 0 {
            return self.negative_argument_error("deleteRows", "num_set_entries");
        }
        if num_set_entries == 0 {
            return HighsStatus::kOk;
        }
        if set.is_empty() {
            return self.null_argument_error("deleteRows", "set");
        }
        self.clear_derived_model_properties();
        let mut index_collection = HighsIndexCollection::default();
        let num_row = self.model_.lp_.num_row_;
        let create_error = create_by_set(&mut index_collection, num_set_entries, set, num_row);
        if create_error != 0 {
            return analyse_set_create_error(&self.options_.log_options, "deleteRows", create_error, false, num_set_entries, set, num_row);
        }
        self.delete_rows_interface(&mut index_collection);
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn delete_rows_by_mask(&mut self, mask: &mut [HighsInt]) -> HighsStatus {
        self.log_header();
        if self.model_.lp_.num_row_ != 0 && mask.is_empty() {
            return self.null_argument_error("deleteRows", "mask");
        }
        self.clear_derived_model_properties();
        let original_num_row = self.model_.lp_.num_row_;
        let mut index_collection = HighsIndexCollection::default();
        let create_error = create_by_mask(&mut index_collection, mask, original_num_row);
        debug_assert!(create_error == 0);
        self.delete_rows_interface(&mut index_collection);
        for i_row in 0..original_num_row as usize {
            mask[i_row] = index_collection.mask_[i_row];
        }
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn delete_vars_by_range(&mut self, from_var: HighsInt, to_var: HighsInt) -> HighsStatus {
        self.delete_cols_by_range(from_var, to_var)
    }

    pub fn delete_vars_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt]) -> HighsStatus {
        self.delete_cols_by_set(num_set_entries, set)
    }

    pub fn delete_vars_by_mask(&mut self, mask: &mut [HighsInt]) -> HighsStatus {
        self.delete_cols_by_mask(mask)
    }

    // The model-change helpers of HighsInterface.cpp: addColsInterface,
    // addRowsInterface, deleteColsInterface, deleteRowsInterface,
    // changeIntegralityInterface, changeCostsInterface, feasibleWrtBounds,
    // changeColBoundsInterface, changeRowBoundsInterface, changeCoeffInterface,
    // setNonbasicStatusInterface, appendNonbasicColsToBasisInterface and
    // appendBasicRowsToBasisInterface. Ported by mip-cuts in api's file by
    // agreement. A NULL pointer of the C++ is an empty slice.

    pub fn add_cols_interface(
        &mut self,
        ext_num_new_col: HighsInt,
        ext_col_cost: &[f64],
        ext_col_lower: &[f64],
        ext_col_upper: &[f64],
        ext_num_new_nz: HighsInt,
        ext_a_start: &[HighsInt],
        ext_a_index: &[HighsInt],
        ext_a_value: &[f64],
    ) -> HighsStatus {
        let mut return_status = HighsStatus::kOk;
        if ext_num_new_col < 0 {
            return HighsStatus::kError;
        }
        if ext_num_new_nz < 0 {
            return HighsStatus::kError;
        }
        if ext_num_new_col == 0 {
            return HighsStatus::kOk;
        }

        // Check that if nonzeros are to be added then the model has a positive
        // number of rows
        if self.model_.lp_.num_row_ <= 0 && ext_num_new_nz > 0 {
            return HighsStatus::kError;
        }

        // Record the new number of columns
        let lp_num_col = self.model_.lp_.num_col_;
        let new_num_col = lp_num_col + ext_num_new_col;

        let mut index_collection = HighsIndexCollection::default();
        index_collection.dimension_ = ext_num_new_col;
        index_collection.is_interval_ = true;
        index_collection.from_ = 0;
        index_collection.to_ = ext_num_new_col - 1;

        // Take a copy of the cost and bounds that can be normalised
        let n = ext_num_new_col as usize;
        let mut local_col_cost: Vec<f64> = ext_col_cost[..n].to_vec();
        let mut local_col_lower: Vec<f64> = ext_col_lower[..n].to_vec();
        let mut local_col_upper: Vec<f64> = ext_col_upper[..n].to_vec();

        let mut local_has_infinite_cost = false;
        let options = &self.options_;
        return_status = interpret_call_status(
            &options.log_options,
            assess_costs(options, lp_num_col, &index_collection, &mut local_col_cost, &mut local_has_infinite_cost, options.infinite_cost),
            return_status,
            "assessCosts",
        );
        if return_status == HighsStatus::kError {
            return return_status;
        }
        // Assess the column bounds
        return_status = interpret_call_status(
            &options.log_options,
            assess_bounds(options, "Col", lp_num_col, &index_collection, &mut local_col_lower, &mut local_col_upper, options.infinite_bound, None, None),
            return_status,
            "assessBounds",
        );
        if return_status == HighsStatus::kError {
            return return_status;
        }
        // Form a column-wise HighsSparseMatrix of the new matrix columns so
        // that is easy to handle and, if there are nonzeros, it can be
        // normalised
        let mut local_a_matrix = HighsSparseMatrix::default();
        local_a_matrix.name_ = "local_a_matrix".to_string();
        local_a_matrix.num_col_ = ext_num_new_col;
        local_a_matrix.num_row_ = self.model_.lp_.num_row_;
        local_a_matrix.format_ = MatrixFormat::kColwise;
        if ext_num_new_nz != 0 {
            let nnz = ext_num_new_nz as usize;
            local_a_matrix.start_ = ext_a_start[..n].to_vec();
            local_a_matrix.start_.resize(n + 1, 0);
            local_a_matrix.start_[n] = ext_num_new_nz;
            local_a_matrix.index_ = ext_a_index[..nnz].to_vec();
            local_a_matrix.value_ = ext_a_value[..nnz].to_vec();
            let sum_duplicates = false;
            // Assess the matrix rows
            return_status = interpret_call_status(
                &options.log_options,
                local_a_matrix.assess_with_log_options(&options.log_options, options.small_matrix_value, options.large_matrix_value, sum_duplicates, None, None),
                return_status,
                "local_a_matrix.assess",
            );
            if return_status == HighsStatus::kError {
                return return_status;
            }
        } else {
            // No nonzeros so, whether the constraint matrix is column-wise or
            // row-wise, adding the empty matrix is trivial. Complete the
            // setup of an empty column-wise HighsSparseMatrix of the new
            // matrix columns
            local_a_matrix.start_ = vec![0; n + 1];
        }
        debug_assert!(return_status != HighsStatus::kError);
        // Now that data for new columns has been assessed and no errors can
        // occur, append the columns to the LP vectors and matrix
        {
            let lp = &mut self.model_.lp_;
            append_cols_to_lp_vectors(lp, ext_num_new_col, &local_col_cost, &local_col_lower, &local_col_upper);
            lp.a_matrix_.add_cols(&local_a_matrix, None);
            if lp.scale_.has_scaling {
                let scale = &mut lp.scale_;
                // Extend the column scaling factors
                scale.col.resize(new_num_col as usize, 0.0);
                for i_col in 0..n {
                    scale.col[lp_num_col as usize + i_col] = 1.0;
                }
                scale.num_col = new_num_col;
                // Apply the existing row scaling to the new columns
                local_a_matrix.apply_row_scale(scale);
                // Consider applying column scaling to the new columns.
                local_a_matrix.consider_col_scaling(self.options_.allowed_matrix_scale_factor, &mut scale.col[lp_num_col as usize..]);
            }
        }
        // Update the basis corresponding to new nonbasic columns
        if self.basis_.useful {
            self.append_nonbasic_cols_to_basis_interface(ext_num_new_col);
        }

        let lp = &mut self.model_.lp_;
        // Possibly add blank column names
        lp.add_col_names("", ext_num_new_col);

        // Increase the number of columns in the LP
        lp.num_col_ += ext_num_new_col;
        debug_assert!(lp.legal_dimensions("addCols", &self.options_.log_options));

        // Interpret possible introduction of infinite costs
        lp.has_infinite_cost_ = lp.has_infinite_cost_ || local_has_infinite_cost;
        debug_assert!(lp.has_infinite_cost_ == lp.has_infinite_cost(self.options_.infinite_cost));

        // Deduce the consequences of adding new columns
        self.invalidate_model_status_solution_and_info();

        // Determine any implications for simplex data
        self.ekk_instance_.add_cols(&self.model_.lp_, &local_a_matrix);

        // Extend any Hessian with zeros on the diagonal
        if self.model_.hessian_.dim_ != 0 {
            complete_hessian(self.model_.lp_.num_col_, &mut self.model_.hessian_);
        }
        return_status
    }

    pub fn add_rows_interface(
        &mut self,
        ext_num_new_row: HighsInt,
        ext_row_lower: &[f64],
        ext_row_upper: &[f64],
        ext_num_new_nz: HighsInt,
        ext_ar_start: &[HighsInt],
        ext_ar_index: &[HighsInt],
        ext_ar_value: &[f64],
    ) -> HighsStatus {
        // addRows is fundamentally different from addCols, since the new
        // matrix data are held row-wise, so we have to insert data into the
        // column-wise matrix of the LP.
        if kExtendInvertWhenAddingRows && self.ekk_instance_.status_.has_nla {
            self.ekk_instance_.debug_nla_check_invert("Start of Highs::addRowsInterface", kHighsDebugLevelExpensive + 1);
        }
        let mut return_status = HighsStatus::kOk;
        if ext_num_new_row < 0 {
            return HighsStatus::kError;
        }
        if ext_num_new_nz < 0 {
            return HighsStatus::kError;
        }
        if ext_num_new_row == 0 {
            return HighsStatus::kOk;
        }

        // Check that if nonzeros are to be added then the model has a positive
        // number of columns
        if self.model_.lp_.num_col_ <= 0 && ext_num_new_nz > 0 {
            return HighsStatus::kError;
        }

        // Record the new number of rows
        let lp_num_row = self.model_.lp_.num_row_;
        let new_num_row = lp_num_row + ext_num_new_row;

        let mut index_collection = HighsIndexCollection::default();
        index_collection.dimension_ = ext_num_new_row;
        index_collection.is_interval_ = true;
        index_collection.from_ = 0;
        index_collection.to_ = ext_num_new_row - 1;
        // Take a copy of the bounds that can be normalised
        let n = ext_num_new_row as usize;
        let mut local_row_lower: Vec<f64> = ext_row_lower[..n].to_vec();
        let mut local_row_upper: Vec<f64> = ext_row_upper[..n].to_vec();

        let options = &self.options_;
        return_status = interpret_call_status(
            &options.log_options,
            assess_bounds(options, "Row", lp_num_row, &index_collection, &mut local_row_lower, &mut local_row_upper, options.infinite_bound, None, None),
            return_status,
            "assessBounds",
        );
        if return_status == HighsStatus::kError {
            return return_status;
        }
        // Form a row-wise HighsSparseMatrix of the new matrix rows so that
        // is easy to handle and, if there are nonzeros, it can be
        // normalised
        let mut local_ar_matrix = HighsSparseMatrix::default();
        local_ar_matrix.name_ = "local_ar_matrix".to_string();
        local_ar_matrix.num_col_ = self.model_.lp_.num_col_;
        local_ar_matrix.num_row_ = ext_num_new_row;
        local_ar_matrix.format_ = MatrixFormat::kRowwise;
        if ext_num_new_nz != 0 {
            let nnz = ext_num_new_nz as usize;
            local_ar_matrix.start_ = ext_ar_start[..n].to_vec();
            local_ar_matrix.start_.resize(n + 1, 0);
            local_ar_matrix.start_[n] = ext_num_new_nz;
            local_ar_matrix.index_ = ext_ar_index[..nnz].to_vec();
            local_ar_matrix.value_ = ext_ar_value[..nnz].to_vec();
            // Assess the matrix columns
            let sum_duplicates = false;
            return_status = interpret_call_status(
                &options.log_options,
                local_ar_matrix.assess_with_log_options(&options.log_options, options.small_matrix_value, options.large_matrix_value, sum_duplicates, None, None),
                return_status,
                "local_ar_matrix.assess",
            );
            if return_status == HighsStatus::kError {
                return return_status;
            }
        } else {
            // No nonzeros so, whether the constraint matrix is row-wise or
            // column-wise, adding the empty matrix is trivial. Complete the
            // setup of an empty row-wise HighsSparseMatrix of the new matrix
            // rows
            local_ar_matrix.start_ = vec![0; n + 1];
        }
        debug_assert!(return_status != HighsStatus::kError);
        // Now that data for new rows has been assessed and no errors can
        // occur, append the rows to the LP vectors and matrix
        {
            let lp = &mut self.model_.lp_;
            append_rows_to_lp_vectors(lp, ext_num_new_row, &local_row_lower, &local_row_upper);
            lp.a_matrix_.add_rows(&local_ar_matrix, None);
            if lp.scale_.has_scaling {
                let scale = &mut lp.scale_;
                // Extend the row scaling factors
                scale.row.resize(new_num_row as usize, 0.0);
                for i_row in 0..n {
                    scale.row[lp_num_row as usize + i_row] = 1.0;
                }
                scale.num_row = new_num_row;
                // Apply the existing column scaling to the new rows
                local_ar_matrix.apply_col_scale(scale);
                // Consider applying row scaling to the new rows.
                local_ar_matrix.consider_row_scaling(self.options_.allowed_matrix_scale_factor, &mut scale.row[lp_num_row as usize..]);
            }
        }
        // Update the basis corresponding to new basic rows
        if self.basis_.useful {
            self.append_basic_rows_to_basis_interface(ext_num_new_row);
        }

        let lp = &mut self.model_.lp_;
        // Possibly add blank row names
        lp.add_row_names("", ext_num_new_row);

        // Increase the number of rows in the LP
        lp.num_row_ += ext_num_new_row;
        debug_assert!(lp.legal_dimensions("addRows", &self.options_.log_options));

        // Deduce the consequences of adding new rows
        self.invalidate_model_status_solution_and_info();
        // Determine any implications for simplex data
        self.ekk_instance_.add_rows(&self.model_.lp_, &local_ar_matrix);

        return_status
    }

    pub fn delete_cols_interface(&mut self, index_collection: &mut HighsIndexCollection) {
        let lp = &mut self.model_.lp_;
        lp.ensure_colwise();

        // Keep a copy of the original number of columns to check whether
        // any columns have been removed, and if there is mask to be updated
        let original_num_col = lp.num_col_;

        lp.delete_cols(index_collection);
        self.model_.hessian_.delete_cols(index_collection);
        let lp = &mut self.model_.lp_;
        // Bail out if no columns were actually deleted
        if lp.num_col_ == original_num_col {
            return;
        }

        debug_assert!(lp.num_col_ < original_num_col);

        // Nontrivial deletion so reset the model_status and update any
        // Highs basis
        self.model_status_ = HighsModelStatus::kNotset;
        if self.basis_.useful {
            debug_assert!(self.basis_.col_status.len() == original_num_col as usize);
            // Have a full set of column basis status values, so maintain
            // them, and only invalidate the basis if a basic column has been
            // deleted
            delete_basis_cols(&mut self.basis_, index_collection, original_num_col);
        } else {
            debug_assert!(!self.basis_.valid);
        }

        if lp.scale_.has_scaling {
            delete_scale(&mut lp.scale_.col, index_collection);
            lp.scale_.col.resize(lp.num_col_ as usize, 0.0);
            lp.scale_.num_col = lp.num_col_;
        }
        // Deduce the consequences of deleting columns
        self.invalidate_model_status_solution_and_info();

        // Determine any implications for simplex data
        self.ekk_instance_.delete_cols(index_collection);

        if index_collection.is_mask_ {
            // Set the mask values to indicate the new index value of the
            // remaining columns
            let mut new_col: HighsInt = 0;
            for col in 0..original_num_col as usize {
                if index_collection.mask_[col] == 0 {
                    index_collection.mask_[col] = new_col;
                    new_col += 1;
                } else {
                    index_collection.mask_[col] = -1;
                }
            }
            debug_assert!(new_col == self.model_.lp_.num_col_);
        }
        debug_assert!(self.model_.lp_.legal_dimensions("deleteCols", &self.options_.log_options));
        self.model_.lp_.col_hash_.name2index.clear();
    }

    pub fn delete_rows_interface(&mut self, index_collection: &mut HighsIndexCollection) {
        let lp = &mut self.model_.lp_;
        lp.ensure_colwise();
        // Keep a copy of the original number of rows to check whether
        // any rows have been removed, and if there is mask to be updated
        let original_num_row = lp.num_row_;

        lp.delete_rows(index_collection);
        // Bail out if no rows were actually deleted
        if lp.num_row_ == original_num_row {
            return;
        }

        debug_assert!(lp.num_row_ < original_num_row);

        // Nontrivial deletion so reset the model_status and update any
        // Highs basis
        self.model_status_ = HighsModelStatus::kNotset;
        if self.basis_.useful {
            debug_assert!(self.basis_.row_status.len() == original_num_row as usize);
            // Have a full set of row basis status values, so maintain them,
            // and only invalidate the basis if a nonbasic row has been
            // deleted
            delete_basis_rows(&mut self.basis_, index_collection, original_num_row);
        } else {
            debug_assert!(!self.basis_.valid);
        }

        if lp.scale_.has_scaling {
            delete_scale(&mut lp.scale_.row, index_collection);
            lp.scale_.row.resize(lp.num_row_ as usize, 0.0);
            lp.scale_.num_row = lp.num_row_;
        }
        // Deduce the consequences of deleting rows
        self.invalidate_model_status_solution_and_info();

        // Determine any implications for simplex data
        self.ekk_instance_.delete_rows(index_collection);
        if index_collection.is_mask_ {
            let mut new_row: HighsInt = 0;
            for row in 0..original_num_row as usize {
                if index_collection.mask_[row] == 0 {
                    index_collection.mask_[row] = new_row;
                    new_row += 1;
                } else {
                    index_collection.mask_[row] = -1;
                }
            }
            debug_assert!(new_row == self.model_.lp_.num_row_);
        }
        debug_assert!(self.model_.lp_.legal_dimensions("deleteRows", &self.options_.log_options));
        self.model_.lp_.row_hash_.name2index.clear();
    }

    pub fn change_integrality_interface(&mut self, index_collection: &mut HighsIndexCollection, integrality: &[HighsVarType]) -> HighsStatus {
        let num_integrality = data_size(index_collection);
        // If a non-positive number of integrality (may) need changing nothing
        // needs to be done
        if num_integrality <= 0 {
            return HighsStatus::kOk;
        }
        if integrality.is_empty() {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "User-supplied column integrality are NULL\n");
            debug_assert!(false);
            return HighsStatus::kError;
        }
        // Take a copy of the integrality that can be normalised
        let local_integrality: Vec<HighsVarType> = integrality[..num_integrality as usize].to_vec();
        // If changing the integrality for a set of columns, verify that the
        // set entries are in ascending order
        if index_collection.is_set_ {
            debug_assert!(increasing_set_ok(&index_collection.set_, 0, index_collection.dimension_, true));
        }
        let return_status = change_lp_integrality(&mut self.model_.lp_, index_collection, &local_integrality, &self.options_);
        debug_assert!(return_status != HighsStatus::kError);
        // Deduce the consequences of new integrality
        self.invalidate_model_status();
        return_status
    }

    pub fn change_costs_interface(&mut self, index_collection: &mut HighsIndexCollection, cost: &[f64]) -> HighsStatus {
        let num_cost = data_size(index_collection);
        // If a non-positive number of costs (may) need changing nothing needs to
        // be done
        if num_cost <= 0 {
            return HighsStatus::kOk;
        }
        if double_user_data_not_null(&self.options_.log_options, if cost.is_empty() { None } else { Some(cost) }, "column costs") {
            return HighsStatus::kError;
        }
        // Take a copy of the cost that can be normalised
        let mut local_col_cost: Vec<f64> = cost[..num_cost as usize].to_vec();
        let mut return_status = HighsStatus::kOk;
        let mut local_has_infinite_cost = false;
        return_status = interpret_call_status(
            &self.options_.log_options,
            assess_costs(&self.options_, 0, index_collection, &mut local_col_cost, &mut local_has_infinite_cost, self.options_.infinite_cost),
            return_status,
            "assessCosts",
        );
        if return_status == HighsStatus::kError {
            return return_status;
        }
        let lp = &mut self.model_.lp_;
        change_lp_costs(lp, index_collection, &local_col_cost, self.options_.infinite_cost);

        // Interpret possible introduction of infinite costs
        lp.has_infinite_cost_ = lp.has_infinite_cost_ || local_has_infinite_cost;
        debug_assert!(lp.has_infinite_cost_ == lp.has_infinite_cost(self.options_.infinite_cost));

        // Deduce the consequences of new costs
        self.invalidate_model_status_solution_and_info();
        // Determine any implications for simplex data
        self.ekk_instance_.update_status(LpAction::kNewCosts);
        HighsStatus::kOk
    }

    /// `feasibleWrtBounds(columns = true)`.
    pub fn feasible_wrt_bounds(&self, columns: bool) -> bool {
        if self.info_.primal_solution_status != kSolutionStatusFeasible {
            return false;
        }
        let lp = &self.model_.lp_;
        let primal_feasibility_tolerance = self.options_.primal_feasibility_tolerance;
        let value = if columns { &self.solution_.col_value } else { &self.solution_.row_value };
        let lower = if columns { &lp.col_lower_ } else { &lp.row_lower_ };
        let upper = if columns { &lp.col_upper_ } else { &lp.row_upper_ };
        let dim = if columns { lp.num_col_ } else { lp.num_row_ };
        for i_x in 0..dim as usize {
            if value[i_x] < lower[i_x] - primal_feasibility_tolerance {
                return false;
            }
            if value[i_x] > upper[i_x] + primal_feasibility_tolerance {
                return false;
            }
        }
        true
    }

    pub fn change_col_bounds_interface(&mut self, index_collection: &mut HighsIndexCollection, col_lower: &[f64], col_upper: &[f64]) -> HighsStatus {
        let num_col_bounds = data_size(index_collection);
        // If a non-positive number of costs (may) need changing nothing needs to
        // be done
        if num_col_bounds <= 0 {
            return HighsStatus::kOk;
        }
        let mut null_data = false;
        let lo = if col_lower.is_empty() { None } else { Some(col_lower) };
        let up = if col_upper.is_empty() { None } else { Some(col_upper) };
        null_data = double_user_data_not_null(&self.options_.log_options, lo, "column lower bounds") || null_data;
        null_data = double_user_data_not_null(&self.options_.log_options, up, "column upper bounds") || null_data;
        if null_data {
            return HighsStatus::kError;
        }
        // Take a copy of the cost that can be normalised
        let n = num_col_bounds as usize;
        let mut local_col_lower: Vec<f64> = col_lower[..n].to_vec();
        let mut local_col_upper: Vec<f64> = col_upper[..n].to_vec();
        // If changing the bounds for a set of columns, ensure that the
        // set and data are in ascending order
        if index_collection.is_set_ {
            let num = index_collection.set_num_entries_;
            sort_set_data(num, &mut index_collection.set_, &[col_lower, col_upper], &mut [&mut local_col_lower[..], &mut local_col_upper[..]]);
        }
        let mut return_status = HighsStatus::kOk;
        return_status = interpret_call_status(
            &self.options_.log_options,
            assess_bounds(&self.options_, "col", 0, index_collection, &mut local_col_lower, &mut local_col_upper, self.options_.infinite_bound, None, None),
            return_status,
            "assessBounds",
        );
        if return_status == HighsStatus::kError {
            return return_status;
        }

        change_lp_col_bounds(&mut self.model_.lp_, index_collection, &local_col_lower, &local_col_upper);
        // Update HiGHS basis status and (any) simplex move status of
        // nonbasic variables whose bounds have changed
        self.set_nonbasic_status_interface(index_collection, true);
        // Deduce the consequences of new col bounds
        if !self.basis_.useful && self.feasible_wrt_bounds(true) {
            // Retain the solution if there's no basis, and the solution is
            // feasible
            self.invalidate_model_status_and_info();
        } else {
            // Invalidate the solution
            self.invalidate_model_status_solution_and_info();
        }
        // Determine any implications for simplex data
        self.ekk_instance_.update_status(LpAction::kNewBounds);
        return_status
    }

    pub fn change_row_bounds_interface(&mut self, index_collection: &mut HighsIndexCollection, lower: &[f64], upper: &[f64]) -> HighsStatus {
        let num_row_bounds = data_size(index_collection);
        // If a non-positive number of costs (may) need changing nothing needs to
        // be done
        if num_row_bounds <= 0 {
            return HighsStatus::kOk;
        }
        let mut null_data = false;
        let lo = if lower.is_empty() { None } else { Some(lower) };
        let up = if upper.is_empty() { None } else { Some(upper) };
        null_data = double_user_data_not_null(&self.options_.log_options, lo, "row lower bounds") || null_data;
        null_data = double_user_data_not_null(&self.options_.log_options, up, "row upper bounds") || null_data;
        if null_data {
            return HighsStatus::kError;
        }
        // Take a copy of the cost that can be normalised
        let n = num_row_bounds as usize;
        let mut local_row_lower: Vec<f64> = lower[..n].to_vec();
        let mut local_row_upper: Vec<f64> = upper[..n].to_vec();
        // If changing the bounds for a set of rows, ensure that the
        // set and data are in ascending order
        if index_collection.is_set_ {
            let num = index_collection.set_num_entries_;
            sort_set_data(num, &mut index_collection.set_, &[lower, upper], &mut [&mut local_row_lower[..], &mut local_row_upper[..]]);
        }
        let mut return_status = HighsStatus::kOk;
        return_status = interpret_call_status(
            &self.options_.log_options,
            assess_bounds(&self.options_, "row", 0, index_collection, &mut local_row_lower, &mut local_row_upper, self.options_.infinite_bound, None, None),
            return_status,
            "assessBounds",
        );
        if return_status == HighsStatus::kError {
            return return_status;
        }

        change_lp_row_bounds(&mut self.model_.lp_, index_collection, &local_row_lower, &local_row_upper);
        // Update HiGHS basis status and (any) simplex move status of
        // nonbasic variables whose bounds have changed
        self.set_nonbasic_status_interface(index_collection, false);
        // Deduce the consequences of new row bounds
        if !self.basis_.useful && self.feasible_wrt_bounds(false) {
            // Retain the solution if there's no basis, and the solution is
            // feasible
            self.invalidate_model_status_and_info();
        } else {
            // Invalidate the solution
            self.invalidate_model_status_solution_and_info();
        }
        // Determine any implications for simplex data
        self.ekk_instance_.update_status(LpAction::kNewBounds);
        return_status
    }

    /// Change a single coefficient in the matrix.
    pub fn change_coeff_interface(&mut self, ext_row: HighsInt, ext_col: HighsInt, ext_new_value: f64) -> HighsStatus {
        let lp = &mut self.model_.lp_;
        // Ensure that the LP is column-wise
        lp.ensure_colwise();
        // Should already have checked that the row and column indices are
        // legal, and that the value is not large
        debug_assert!(0 <= ext_row && ext_row < lp.num_row_);
        debug_assert!(0 <= ext_col && ext_col < lp.num_col_);
        debug_assert!(ext_new_value.abs() < self.options_.large_matrix_value);

        let return_status =
            change_lp_matrix_coeff(&self.options_.log_options, lp, ext_row, ext_col, ext_new_value, self.options_.small_matrix_value);
        debug_assert!(return_status != HighsStatus::kError);
        // Deduce the consequences of a changed element
        //
        // ToDo: Can do something more intelligent if element is in nonbasic
        // column
        //
        // The C++ reads col_status[ext_col] even when the basis has no
        // statuses; an absent status is not basic.
        let basic_column = self.basis_.col_status.get(ext_col as usize) == Some(&HighsBasisStatus::kBasic);
        //
        // For now, treat it as if it's a new row
        self.invalidate_model_status_solution_and_info();

        if basic_column {
            // Basis is retained, but is has to be viewed as alien, since the
            // basis matrix has changed
            self.basis_.was_alien = true;
            self.basis_.alien = true;
        }

        // Determine any implications for simplex data
        self.ekk_instance_.update_status(LpAction::kNewRows);
        return_status
    }

    pub fn set_nonbasic_status_interface(&mut self, index_collection: &HighsIndexCollection, columns: bool) {
        let highs_basis = &mut self.basis_;
        if !highs_basis.valid {
            return;
        }
        let has_simplex_basis = self.ekk_instance_.status_.has_basis;
        let simplex_basis = &mut self.ekk_instance_.basis_;
        let lp = &self.model_.lp_;

        debug_assert!(ok(index_collection));
        let mut from_k: HighsInt = 0;
        let mut to_k: HighsInt = 0;
        limits(index_collection, &mut from_k, &mut to_k);
        let ix_dim = if columns { lp.num_col_ } else { lp.num_row_ };
        // Surely this is checked elsewhere
        debug_assert!(0 <= from_k && to_k < ix_dim);
        debug_assert!(from_k <= to_k);
        let mut set_from_ix: HighsInt = 0;
        let mut set_to_ix: HighsInt = 0;
        let mut ignore_from_ix: HighsInt = 0;
        let mut ignore_to_ix: HighsInt = -1;
        let mut current_set_entry: HighsInt = 0;
        // Given a basic-nonbasic partition, all status settings are defined
        // by the bounds unless boxed, in which case any definitive (ie not
        // just kNonbasic) existing status is retained. Otherwise, set to
        // bound nearer to zero
        for _k in from_k..=to_k {
            update_out_in_index(index_collection, &mut set_from_ix, &mut set_to_ix, &mut ignore_from_ix, &mut ignore_to_ix, &mut current_set_entry);
            debug_assert!(set_to_ix < ix_dim);
            debug_assert!(ignore_to_ix < ix_dim);
            // For columns a move up is from the lower bound; for rows the
            // move of the slack is the reverse.
            let (up, dn) = if columns { (kNonbasicMoveUp, kNonbasicMoveDn) } else { (kNonbasicMoveDn, kNonbasicMoveUp) };
            for i_x in set_from_ix..=set_to_ix {
                let ix = i_x as usize;
                let (cur_status, lower, upper) = if columns {
                    (highs_basis.col_status[ix], lp.col_lower_[ix], lp.col_upper_[ix])
                } else {
                    (highs_basis.row_status[ix], lp.row_lower_[ix], lp.row_upper_[ix])
                };
                if cur_status == HighsBasisStatus::kBasic {
                    continue;
                }
                // Nonbasic column
                let mut status = cur_status;
                let mut move_: i8 = kIllegalMoveValue;
                if lower == upper {
                    if status == HighsBasisStatus::kNonbasic {
                        status = HighsBasisStatus::kLower;
                    }
                    move_ = kNonbasicMoveZe;
                } else if !highs_is_infinity(-lower) {
                    // Finite lower bound so boxed or lower
                    if !highs_is_infinity(upper) {
                        // Finite upper bound so boxed
                        if status == HighsBasisStatus::kNonbasic {
                            // No definitive status, so set to bound nearer to zero
                            if lower.abs() < upper.abs() {
                                status = HighsBasisStatus::kLower;
                                move_ = up;
                            } else {
                                status = HighsBasisStatus::kUpper;
                                move_ = dn;
                            }
                        } else if status == HighsBasisStatus::kLower {
                            move_ = up;
                        } else {
                            move_ = dn;
                        }
                    } else {
                        // Lower (since upper bound is infinite)
                        status = HighsBasisStatus::kLower;
                        move_ = up;
                    }
                } else if !highs_is_infinity(upper) {
                    // Upper
                    status = HighsBasisStatus::kUpper;
                    move_ = dn;
                } else {
                    // FREE
                    status = HighsBasisStatus::kZero;
                    move_ = kNonbasicMoveZe;
                }
                let var = if columns {
                    highs_basis.col_status[ix] = status;
                    ix
                } else {
                    highs_basis.row_status[ix] = status;
                    lp.num_col_ as usize + ix
                };
                if has_simplex_basis {
                    debug_assert!(move_ != kIllegalMoveValue);
                    simplex_basis.nonbasicFlag_[var] = kNonbasicFlagTrue;
                    simplex_basis.nonbasicMove_[var] = move_;
                }
            }
            if ignore_to_ix >= ix_dim - 1 {
                break;
            }
        }
    }

    pub fn append_nonbasic_cols_to_basis_interface(&mut self, ext_num_new_col: HighsInt) {
        if ext_num_new_col == 0 {
            return;
        }
        let highs_basis = &mut self.basis_;
        if !highs_basis.useful {
            return;
        }
        let has_simplex_basis = self.ekk_instance_.status_.has_basis;
        let simplex_basis = &mut self.ekk_instance_.basis_;
        let lp = &self.model_.lp_;

        debug_assert!(highs_basis.col_status.len() == lp.num_col_ as usize);
        debug_assert!(highs_basis.row_status.len() == lp.num_row_ as usize);

        // Add nonbasic structurals
        let new_num_col = lp.num_col_ + ext_num_new_col;
        let new_num_tot = new_num_col + lp.num_row_;
        highs_basis.col_status.resize(new_num_col as usize, HighsBasisStatus::default());
        if has_simplex_basis {
            simplex_basis.nonbasicFlag_.resize(new_num_tot as usize, 0);
            simplex_basis.nonbasicMove_.resize(new_num_tot as usize, 0);
            // Shift the row data in basicIndex, nonbasicFlag and nonbasicMove
            // if necessary
            let mut i_row = lp.num_row_ - 1;
            while i_row >= 0 {
                let r = i_row as usize;
                let i_col = simplex_basis.basicIndex_[r];
                if i_col >= lp.num_col_ {
                    // This basic variable is a row, so shift its index
                    simplex_basis.basicIndex_[r] += ext_num_new_col;
                }
                simplex_basis.nonbasicFlag_[new_num_col as usize + r] = simplex_basis.nonbasicFlag_[lp.num_col_ as usize + r];
                simplex_basis.nonbasicMove_[new_num_col as usize + r] = simplex_basis.nonbasicMove_[lp.num_col_ as usize + r];
                i_row -= 1;
            }
        }
        // Make any new columns nonbasic
        for i_col in lp.num_col_ as usize..new_num_col as usize {
            let lower = lp.col_lower_[i_col];
            let upper = lp.col_upper_[i_col];
            let status;
            let move_: i8;
            if lower == upper {
                // Fixed
                status = HighsBasisStatus::kLower;
                move_ = kNonbasicMoveZe;
            } else if !highs_is_infinity(-lower) {
                // Finite lower bound so boxed or lower
                if !highs_is_infinity(upper) {
                    // Finite upper bound so boxed
                    if lower.abs() < upper.abs() {
                        status = HighsBasisStatus::kLower;
                        move_ = kNonbasicMoveUp;
                    } else {
                        status = HighsBasisStatus::kUpper;
                        move_ = kNonbasicMoveDn;
                    }
                } else {
                    // Lower (since upper bound is infinite)
                    status = HighsBasisStatus::kLower;
                    move_ = kNonbasicMoveUp;
                }
            } else if !highs_is_infinity(upper) {
                // Upper
                status = HighsBasisStatus::kUpper;
                move_ = kNonbasicMoveDn;
            } else {
                // FREE
                status = HighsBasisStatus::kZero;
                move_ = kNonbasicMoveZe;
            }
            highs_basis.col_status[i_col] = status;
            if has_simplex_basis {
                simplex_basis.nonbasicFlag_[i_col] = kNonbasicFlagTrue;
                simplex_basis.nonbasicMove_[i_col] = move_;
            }
        }
    }

    pub fn append_basic_rows_to_basis_interface(&mut self, ext_num_new_row: HighsInt) {
        if ext_num_new_row == 0 {
            return;
        }
        let highs_basis = &mut self.basis_;
        if !highs_basis.useful {
            return;
        }
        let has_simplex_basis = self.ekk_instance_.status_.has_basis;
        let simplex_basis = &mut self.ekk_instance_.basis_;
        let lp = &self.model_.lp_;

        debug_assert!(highs_basis.col_status.len() == lp.num_col_ as usize);
        debug_assert!(highs_basis.row_status.len() == lp.num_row_ as usize);

        // Add basic logicals
        // Add the new rows to the Highs basis
        let new_num_row = lp.num_row_ + ext_num_new_row;
        highs_basis.row_status.resize(new_num_row as usize, HighsBasisStatus::default());
        for i_row in lp.num_row_ as usize..new_num_row as usize {
            highs_basis.row_status[i_row] = HighsBasisStatus::kBasic;
        }
        if has_simplex_basis {
            // Add the new rows to the simplex basis
            let new_num_tot = lp.num_col_ + new_num_row;
            simplex_basis.nonbasicFlag_.resize(new_num_tot as usize, 0);
            simplex_basis.nonbasicMove_.resize(new_num_tot as usize, 0);
            simplex_basis.basicIndex_.resize(new_num_row as usize, 0);
            for i_row in lp.num_row_..new_num_row {
                let v = (lp.num_col_ + i_row) as usize;
                simplex_basis.nonbasicFlag_[v] = kNonbasicFlagFalse;
                simplex_basis.nonbasicMove_[v] = 0;
                simplex_basis.basicIndex_[i_row as usize] = lp.num_col_ + i_row;
            }
        }
    }

    pub fn scale_col(&mut self, col: HighsInt, scale_value: f64) -> HighsStatus {
        self.scale_col_or_row(true, col, scale_value)
    }

    pub fn scale_row(&mut self, row: HighsInt, scale_value: f64) -> HighsStatus {
        self.scale_col_or_row(false, row, scale_value)
    }

    fn scale_col_or_row(&mut self, column: bool, index: HighsInt, scale: f64) -> HighsStatus {
        use crate::lp_data::highs_lp_utils::{apply_scaling_to_lp_col, apply_scaling_to_lp_row};
        use crate::simplex::simplex_const::{LpAction, kNonbasicMoveDn, kNonbasicMoveUp};
        self.log_header();
        self.clear_derived_model_properties();
        let lp = &mut self.model_.lp_;
        lp.ensure_colwise();
        let (status, action, method) = if column {
            (apply_scaling_to_lp_col(lp, index, scale), LpAction::kScaledCol, "scaleCol")
        } else {
            (apply_scaling_to_lp_row(lp, index, scale), LpAction::kScaledRow, "scaleRow")
        };
        if interpret_call_status(&self.options_.log_options, status, HighsStatus::kOk, method) == HighsStatus::kError {
            return HighsStatus::kError;
        }
        if scale < 0.0 {
            if self.basis_.valid {
                let statuses = if column { &mut self.basis_.col_status } else { &mut self.basis_.row_status };
                let status = &mut statuses[index as usize];
                *status = match *status {
                    HighsBasisStatus::kLower => HighsBasisStatus::kUpper,
                    HighsBasisStatus::kUpper => HighsBasisStatus::kLower,
                    other => other,
                };
            }
            let ekk = &mut self.ekk_instance_;
            if ekk.status_.initialised_for_solve && ekk.status_.has_basis {
                let var = if column { index } else { lp.num_col_ + index };
                let movement = &mut ekk.basis_.nonbasicMove_[var as usize];
                if *movement == kNonbasicMoveUp || *movement == kNonbasicMoveDn {
                    *movement = -*movement;
                }
            }
        }
        self.invalidate_model_status_solution_and_info();
        self.ekk_instance_.update_status(action);
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn set_solution(&mut self, solution: &HighsSolution) -> HighsStatus {
        use crate::lp_data::highs_lp_utils::{calculate_col_duals_quad, calculate_row_values_quad_solution};
        self.log_header();
        let (cols, rows) = (self.model_.lp_.num_col_, self.model_.lp_.num_row_);
        let primal = cols > 0 && solution.col_value.len() >= cols as usize;
        let dual = rows > 0 && solution.row_dual.len() >= rows as usize;
        if !primal && !dual {
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                &format!("setSolution: User solution is rejected due to mismatch between size of col_value and row_dual vectors ({}, {}) and number of columns and rows in the model ({cols}, {rows})\n",
                    solution.col_value.len(), solution.row_dual.len()));
            return HighsStatus::kError;
        }
        self.invalidate_solver_data();
        let lp = &mut self.model_.lp_;
        let mut status = HighsStatus::kOk;
        let mut modified = solution.clone();
        if primal {
            status = crate::lp_data::highs_solution::assess_user_col_values(lp, &self.options_, cols, &[], &solution.col_value, true);
            debug_assert!(status != HighsStatus::kError);
            if rows > 0 {
                modified.row_value.resize(rows as usize, 0.0);
                lp.a_matrix_.ensure_colwise();
                status = interpret_call_status(&self.options_.log_options,
                    calculate_row_values_quad_solution(lp, &mut modified, -1), status, "calculateRowValuesQuad");
                if status == HighsStatus::kError {
                    return status;
                }
            }
            self.solution_.col_value = std::mem::take(&mut modified.col_value);
            self.solution_.row_value = std::mem::take(&mut modified.row_value);
            self.solution_.value_valid = true;
        }
        if dual {
            if cols > 0 {
                modified.col_dual.resize(cols as usize, 0.0);
                lp.a_matrix_.ensure_colwise();
                status = interpret_call_status(&self.options_.log_options, calculate_col_duals_quad(lp, &mut modified), status, "calculateColDuals");
                if status == HighsStatus::kError {
                    return status;
                }
            }
            self.solution_.col_dual = modified.col_dual;
            self.solution_.row_dual = modified.row_dual;
            self.solution_.dual_valid = true;
        }
        self.return_from_highs(status)
    }

    pub fn set_sparse_solution(&mut self, num_entries: HighsInt, index: &[HighsInt], value: &[f64]) -> HighsStatus {
        self.log_header();
        let lp = &self.model_.lp_;
        if lp.num_col_ == 0 {
            return HighsStatus::kOk;
        }
        if num_entries < 0 {
            return self.negative_argument_error("setSolution", "num_entries");
        }
        if value.is_empty() && (index.is_empty() || num_entries > 0) {
            return self.null_argument_error("setSolution", "value");
        }
        let status = crate::lp_data::highs_solution::assess_user_col_values(lp, &self.options_, num_entries, index, value, false);
        if status == HighsStatus::kError {
            return status;
        }
        let mut solution = HighsSolution::default();
        solution.col_value.resize(lp.num_col_ as usize, kHighsUndefined);
        for i in 0..num_entries as usize {
            let col = if index.is_empty() { i } else { index[i] as usize };
            solution.col_value[col] = value[i];
        }
        let call_status = self.set_solution(&solution);
        interpret_call_status(&self.options_.log_options, call_status, status, "setSolution")
    }

    pub fn start_callback(&mut self, callback_type: HighsCallbackType) -> HighsStatus {
        self.set_callback_active(callback_type, true)
    }

    pub fn stop_callback(&mut self, callback_type: HighsCallbackType) -> HighsStatus {
        self.log_header();
        self.set_callback_active(callback_type, false)
    }

    fn set_callback_active(&mut self, callback_type: HighsCallbackType, active: bool) -> HighsStatus {
        if !(kCallbackMin..=kCallbackMax).contains(&callback_type) {
            return HighsStatus::kError;
        }
        if self.callback_.user_callback.is_none() {
            let (action, level, status) = if active {
                ("start", HighsLogType::kError, HighsStatus::kError)
            } else {
                ("stop", HighsLogType::kWarning, HighsStatus::kWarning)
            };
            highs_log_user(&self.options_.log_options, level, &format!("Cannot {action} callback when user_callback not defined\n"));
            return status;
        }
        self.callback_.active[callback_type as usize] = active as u8;
        if callback_type == kCallbackLogging {
            self.options_.log_options.user_callback_active = active;
        }
        HighsStatus::kOk
    }

    pub fn set_basis(&mut self, basis: &HighsBasis, origin: &str) -> HighsStatus {
        // Ported by factor
        self.log_header();
        if basis.alien {
            // An alien basis needs to be checked properly, since it may be
            // singular, or even incomplete.
            if self.model_.lp_.num_row_ == 0 {
                // Special case where there are no rows, so no singularity
                // issues. All columns with basic status must be set nonbasic
                for i_col in 0..self.model_.lp_.num_col_ as usize {
                    self.basis_.col_status[i_col] = if basis.col_status[i_col] == HighsBasisStatus::kBasic {
                        HighsBasisStatus::kNonbasic
                    } else {
                        basis.col_status[i_col]
                    };
                }
                self.basis_.alien = false;
            } else {
                // Check whether a new basis can be defined
                if !crate::lp_data::highs_solution::is_basis_right_size(&self.model_.lp_, basis) {
                    highs_log_user(
                        &self.options_.log_options,
                        HighsLogType::kError,
                        &format!(
                            "setBasis: User basis is rejected due to mismatch between size of column and row status vectors ({}, {}) and number of columns and rows in the model ({}, {})\n",
                            self.basis_.col_status.len(),
                            self.basis_.row_status.len(),
                            self.model_.lp_.num_col_,
                            self.model_.lp_.num_row_
                        ),
                    );
                    return HighsStatus::kError;
                }
                let mut modifiable_basis = basis.clone();
                modifiable_basis.was_alien = true;
                // May not have profiling set up - if Highs::setBasis is called
                // before Highs::run, so have to do it here, and has to be
                // single-threaded
                let mut profiling = HighsProfiling::default();
                let already_profiling = !self.profiling_.is_null();
                if !already_profiling {
                    self.initialize_single_threaded_profiling(&mut profiling);
                }
                let mut solver_object = crate::lp_data::highs_lp_solver_object::HighsLpSolverObject::new(
                    &mut self.model_.lp_,
                    &mut modifiable_basis,
                    &mut self.solution_,
                    &mut self.info_,
                    &mut self.ekk_instance_,
                    &mut self.callback_,
                    &mut self.options_,
                    &mut self.timer_,
                );
                solver_object.set_profiling(self.profiling_);
                let return_status =
                    crate::lp_data::highs_solution::form_simplex_lp_basis_and_factor(&mut solver_object, false);
                if !already_profiling {
                    self.clear_profiling();
                }
                if return_status != HighsStatus::kOk {
                    return HighsStatus::kError;
                }
                // Update the HiGHS basis
                self.basis_ = modifiable_basis;
            }
        } else {
            // Check the user-supplied basis
            if !crate::lp_data::highs_solution::is_basis_consistent(&self.model_.lp_, basis) {
                highs_log_user(&self.options_.log_options, HighsLogType::kError, "setBasis: invalid basis\n");
                return HighsStatus::kError;
            }
            // Update the HiGHS basis
            self.basis_ = basis.clone();
        }
        self.basis_.valid = true;
        self.basis_.useful = true;
        if !origin.is_empty() {
            self.basis_.debug_origin_name = origin.to_string();
        }
        debug_assert!(!self.basis_.debug_origin_name.is_empty());
        debug_assert!(!self.basis_.alien);
        if self.basis_.was_alien {
            highs_log_dev(
                &self.options_.log_options,
                HighsLogType::kInfo,
                &format!(
                    "Highs::setBasis Was alien = {:<5}; Id = {:9}; UpdateCount = {:4}; Origin ({})\n",
                    highs_bool_to_string(self.basis_.was_alien, 2),
                    self.basis_.debug_id,
                    self.basis_.debug_update_count,
                    self.basis_.debug_origin_name
                ),
            );
        }
        // Follow implications of a new HiGHS basis
        self.new_highs_basis();
        HighsStatus::kOk
    }

    /// `setBasis()`.
    pub fn set_logical_basis(&mut self) -> HighsStatus {
        self.log_header();
        // Invalidate the basis for HiGHS
        //
        // Don't set to logical basis since that causes presolve to be
        // skipped
        self.invalidate_basis();
        // Follow implications of a new HiGHS basis
        self.new_highs_basis();
        // Can't use returnFromHighs since...
        HighsStatus::kOk
    }

    /// Only the return without sub-solver profiling is ported; the
    /// report (HighsInterface.cpp) is still to do
    pub fn report_profiling(&self) {
        // SAFETY: called while profiling_ points at the caller's profiling
        if !unsafe { (*self.profiling_).sub_solver_ } {
            return;
        }
        // SAFETY: as above
        let profiling = unsafe { &mut *self.profiling_ };
        let num_thread = profiling.num_thread();
        let profiling: &HighsProfiling = profiling;
        let log_options = &self.options_.log_options;
        let info = |s: &str| highs_log_user(log_options, HighsLogType::kInfo, s);
        let k_mip = kSubSolverMip as usize;
        let k_sub_mip = kSubSolverSubMip as usize;
        let from = kFromSubSolver as usize;
        let to = kToSubSolver as usize;
        let record = &profiling.record;
        let submip_record = &profiling.submip_record;
        let mut mip_time = 0.0f64;
        let mut max_sumip_time = 0.0f64;
        for thread_num in 0..num_thread as usize {
            let t = record[thread_num].run_time[k_mip];
            if mip_time < t {
                mip_time = t;
            }
            let t = record[thread_num].run_time[k_sub_mip];
            if max_sumip_time < t {
                max_sumip_time = t;
            }
        }
        let mut used_thread: Vec<usize> = Vec::new();
        for thread_num in 0..num_thread as usize {
            let used = (from..to).any(|ix| record[thread_num].num_call[ix] != 0)
                || (from..to).any(|ix| submip_record[thread_num].num_call[ix] != 0);
            if used {
                used_thread.push(thread_num);
            }
        }
        let num_threads_used = used_thread.len();
        let mut mip_used_sub_solver = vec![false; to];
        let mut submip_used_sub_solver = vec![false; to];
        let to_k = if max_sumip_time > 0.0 { 2 } else { 1 };
        let name = &profiling.name;
        let e = |v: f64| crate::lp_data::highs_solution::fe(v, 11, 4);
        let mut sum_sum_mip_sub_solve_time = 0.0;
        for k in 0..to_k {
            if k == 0 {
                info(&format!("\nMIP sub-solver profiling: number of threads used = {}\n", num_threads_used));
            } else {
                info("\nSub-MIP sub-solver profiling\n");
            }
            for &thread_num in &used_thread {
                let ideal_time = if k == 0 { mip_time } else { record[thread_num].run_time[k_sub_mip] };
                if ideal_time <= 0.0 {
                    continue;
                }
                let rec = if k == 0 { record } else { submip_record };
                let used_sub_solver = if k == 0 { &mut mip_used_sub_solver } else { &mut submip_used_sub_solver };
                let num_call = &rec[thread_num].num_call;
                let run_time = &rec[thread_num].run_time;
                let mut ss = format!(
                    "\nThread {}\nSolver                    Calls    Time       Time/call",
                    thread_num
                );
                ss += if k == 0 { "      MIP%" } else { "  Sub-MIP%" };
                info(&format!("{}\n", ss));
                let mut sum_mip_sub_solve_time = 0.0;
                for ix in from..to {
                    if num_call[ix] == 0 {
                        continue;
                    }
                    used_sub_solver[ix] = true;
                    let mut ss = format!(
                        "{:<21} {:>9} {} {}",
                        name[ix],
                        num_call[ix],
                        e(run_time[ix]),
                        e(run_time[ix] / (1.0 * num_call[ix] as f64))
                    );
                    if ix != k_mip {
                        sum_mip_sub_solve_time += run_time[ix];
                        ss += &format!("     {:5.1}", 1e2 * run_time[ix] / ideal_time);
                    }
                    info(&format!("{}\n", ss));
                }
                sum_sum_mip_sub_solve_time += sum_mip_sub_solve_time;
                if sum_mip_sub_solve_time > 0.0 {
                    info(&format!(
                        "TOTAL                           {}                 {:5.1}\n",
                        e(sum_mip_sub_solve_time),
                        1e2 * sum_mip_sub_solve_time / ideal_time
                    ));
                }
            }
        }
        if mip_time <= 0.0 || sum_sum_mip_sub_solve_time <= 0.0 {
            return;
        }
        let hrule = || info(&format!("====================={}\n", "======".repeat(num_threads_used)));
        info("\nPercent (sub-)MIP time by thread\n");
        for k in 0..to_k {
            let mut ss = if k == 0 {
                "\nMIP sub-solver       ".to_string()
            } else {
                if max_sumip_time <= 0.0 {
                    continue;
                }
                "\nSub-MIP sub-solver   ".to_string()
            };
            for &thread_num in &used_thread {
                ss += &format!("{:6}", thread_num);
            }
            info(&format!("{}\n", ss));
            let used_sub_solver = if k == 0 { &mip_used_sub_solver } else { &submip_used_sub_solver };
            let rec = if k == 0 { record } else { submip_record };
            let mut total_pct = vec![0.0f64; num_threads_used];
            for ix in from + 1..to {
                if !used_sub_solver[ix] {
                    continue;
                }
                let mut ss = format!("{:<21}", name[ix]);
                for (thread_ix, &thread_num) in used_thread.iter().enumerate() {
                    let ideal_time = if k == 0 { mip_time } else { record[thread_num].run_time[k_sub_mip] };
                    let num_call = rec[thread_num].num_call[ix];
                    let run_time = rec[thread_num].run_time[ix];
                    if num_call != 0 && ideal_time > 0.0 {
                        let pct = 1e2 * run_time / ideal_time;
                        total_pct[thread_ix] += pct;
                        ss += &format!(" {:5.1}", pct);
                    } else {
                        ss += "      ";
                    }
                }
                info(&format!("{}\n", ss));
            }
            hrule();
            let mut ss = "Total                ".to_string();
            for &pct in &total_pct {
                if pct != 0.0 {
                    ss += &format!(" {:5.1}", pct);
                } else {
                    ss += "      ";
                }
            }
            info(&format!("{}\n", ss));
            hrule();
        }
    }

    pub fn crossover(&mut self, user_solution: &HighsSolution) -> HighsStatus {
        if self.model_.lp_.is_mip() || self.model_.is_qp() {
            let kind = if self.model_.lp_.is_mip() { "MIP" } else { "QP" };
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                           &format!("Cannot apply crossover to solve {kind}\n"));
            return self.return_from_highs(HighsStatus::kError);
        }
        self.clear_solver();
        self.solution_ = user_solution.clone();
        let status = crate::presolve::i_crash_x::call_crossover(
            &self.options_, &self.model_.lp_, &mut self.basis_, &mut self.solution_,
            &mut self.model_status_, &mut self.info_, &mut self.callback_,
        );
        if status == HighsStatus::kError {
            return status;
        }
        self.info_.objective_function_value = self.model_.lp_.objective_value(&self.solution_.col_value);
        crate::lp_data::highs_solution::get_lp_kkt_failures(
            &self.options_, &self.model_.lp_, &self.solution_, &self.basis_, &mut self.info_, None, false,
        );
        self.return_from_highs(status)
    }

    pub fn open_log_file(&mut self, log_file: &str) -> HighsStatus {
        crate::io::highs_io::highs_open_log_file(&mut self.options_, log_file);
        HighsStatus::kOk
    }

    pub fn close_log_file(&mut self) -> HighsStatus {
        self.options_.log_options.log_stream = None;
        HighsStatus::kOk
    }

    pub fn highs_status_to_string(&self, status: HighsStatus) -> String {
        #[allow(unreachable_patterns)]
        match status {
            HighsStatus::kOk => "Ok",
            HighsStatus::kWarning => "Warning",
            HighsStatus::kError => "Error",
            _ => "Unrecognised Highs status",
        }
        .to_string()
    }

    pub fn presolve_status_to_string(&self, presolve_status: HighsPresolveStatus) -> String {
        #[allow(unreachable_patterns)]
        match presolve_status {
            HighsPresolveStatus::kNotPresolved => "Not presolved",
            HighsPresolveStatus::kNotReduced => "Not reduced",
            HighsPresolveStatus::kInfeasible => "Infeasible",
            HighsPresolveStatus::kUnboundedOrInfeasible => "Unbounded or infeasible",
            HighsPresolveStatus::kReduced => "Reduced",
            HighsPresolveStatus::kReducedToEmpty => "Reduced to empty",
            HighsPresolveStatus::kTimeout => "Timeout",
            HighsPresolveStatus::kOutOfMemory => "Memory allocation error",
            HighsPresolveStatus::kException => "Exception error",
            HighsPresolveStatus::kMatrixValueError => "Matrix value error",
            _ => "Unrecognised presolve status",
        }
        .to_string()
    }

    pub fn model_status_to_string(&self, model_status: HighsModelStatus) -> String {
        crate::lp_data::highs_model_utils::util_model_status_to_string(model_status)
    }

    pub fn solution_status_to_string(&self, solution_status: HighsInt) -> String {
        match solution_status {
            kSolutionStatusNone => "None",
            kSolutionStatusInfeasible => "Infeasible",
            kSolutionStatusFeasible => "Feasible",
            _ => "Unrecognised solution status",
        }.into()
    }

    pub fn basis_status_to_string(&self, basis_status: HighsBasisStatus) -> String {
        crate::lp_data::highs_model_utils::util_basis_status_to_string(basis_status).full_
    }

    pub fn basis_validity_to_string(&self, basis_validity: HighsInt) -> String {
        if basis_validity != 0 { "Valid" } else { "Not valid" }.into()
    }

    pub fn presolve_rule_type_to_string(&self, presolve_rule: HighsInt) -> String {
        crate::lp_data::highs_model_utils::util_presolve_rule_type_to_string(presolve_rule)
    }

    pub fn initialize_multi_threading(&mut self) -> HighsStatus {
        crate::parallel::highs_parallel::initialize_scheduler(self.options_.threads);
        self.max_threads_ = crate::parallel::highs_parallel::num_threads();
        let log_options = &self.options_.log_options;
        // available_core_count() is slow: only call it when it is logged
        if self.options_.output_flag && self.options_.log_dev_level != 0 {
            let available_cores = crate::parallel::highs_task_executor::available_core_count() as i32;
            highs_log_dev(
                log_options,
                HighsLogType::kInfo,
                &format!(
                    "Scheduler initialized: {} threads (physical cores: {})\n",
                    self.max_threads_, available_cores
                ),
            );
            if self.max_threads_ > available_cores {
                highs_log_dev(
                    log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "Thread count ({}) exceeds physical cores ({}); consider reducing threads or calling Highs::resetThreadScheduler()\n",
                        self.max_threads_, available_cores
                    ),
                );
            }
        }
        if self.options_.threads != 0 && self.max_threads_ != self.options_.threads {
            highs_log_user(
                log_options,
                HighsLogType::kError,
                &format!(
                    "Option 'threads' is set to {} but the scheduler has already been initialized to use {} threads. The previous scheduler instance can be destroyed by calling Highs::resetThreadScheduler().\n",
                    self.options_.threads, self.max_threads_
                ),
            );
            return HighsStatus::kError;
        }
        if self.max_threads_ <= 0 {
            highs_log_dev(log_options, HighsLogType::kError, &format!("max_threads() returns {}\n", self.max_threads_));
            debug_assert!(self.max_threads_ > 0);
            return HighsStatus::kError;
        }
        highs_log_dev(log_options, HighsLogType::kDetailed, &format!("Running with {} thread(s)\n", self.max_threads_));
        HighsStatus::kOk
    }

    pub fn reset_thread_scheduler(blocking: bool) {
        crate::parallel::highs_task_executor::HighsTaskExecutor::shutdown(blocking);
    }

    pub fn get_thread_scheduler_num_threads() -> HighsInt {
        use crate::parallel::highs_task_executor::HighsTaskExecutor;
        if !HighsTaskExecutor::is_running() {
            return 0;
        }
        HighsTaskExecutor::get_num_worker_threads()
    }

    pub fn initialize_extras(directory: &str, search_if_empty: bool) -> HighsStatus {
        if crate::highs_api::highs_external_api::HighsExternalApi::try_load(directory, search_if_empty) {
            HighsStatus::kOk
        } else {
            HighsStatus::kError
        }
    }

    pub fn initialize_profiling(&mut self, profiling: *mut HighsProfiling) {
        if profiling.is_null() {
            return;
        }
        debug_assert!(self.profiling_.is_null());
        if !self.profiling_.is_null() {
            return;
        }
        // Only initialize profiling if this->profiling_ is nullptr
        let sub_solver = self.options_.log_dev_level > 0;
        // Cannot perform MIP profiling without sub-solver profiling
        let mip = sub_solver && (kHighsAnalysisLevelMipTime & self.options_.highs_analysis_level) != 0;
        // SAFETY: the caller owns *profiling and keeps it alive while set
        unsafe {
            (*profiling).initialize(&mut self.timer_, sub_solver, mip);
            (*profiling).model_name_ = self.model_.lp_.model_name_.clone();
        }
        self.set_profiling(profiling);
    }

    pub fn initialize_single_threaded_profiling(&mut self, profiling: *mut HighsProfiling) {
        if profiling.is_null() {
            return;
        }
        // SAFETY: as in initialize_profiling
        unsafe {
            (*profiling).multi_threaded = false;
        }
        self.initialize_profiling(profiling);
    }

    pub fn reset_profiling(&mut self) {
        if self.profiling_.is_null() {
            return;
        }
        let profiling = self.profiling_;
        self.clear_profiling();
        self.initialize_profiling(profiling);
    }

    pub fn clear_profiling(&mut self) {
        if self.profiling_.is_null() {
            return;
        }
        // SAFETY: profiling_ is non-null and points at the caller's profiling
        unsafe {
            (*self.profiling_).clear();
        }
        self.profiling_ = std::ptr::null_mut();
    }

    pub fn set_profiling(&mut self, profiling: *mut HighsProfiling) {
        debug_assert!(!profiling.is_null());
        self.profiling_ = profiling;
    }

    pub fn negative_argument_error(&self, method: &str, argument: &str) -> HighsStatus {
        highs_log_user(&self.options_.log_options, HighsLogType::kError, &format!("Highs::{method}: Parameter \"{argument}\" cannot be negative\n"));
        HighsStatus::kError
    }

    pub fn null_argument_error(&self, method: &str, argument: &str) -> HighsStatus {
        highs_log_user(&self.options_.log_options, HighsLogType::kError, &format!("Highs::{method}: Parameter \"{argument}\" cannot be NULL\n"));
        HighsStatus::kError
    }

    /// `openWriteFile` (private in the C++): `file` is None for stdout (an empty filename).
    pub fn open_write_file(&self, filename: &str, method_name: &str, file: &mut Option<std::fs::File>, file_type: &mut HighsFileType) -> HighsStatus {
        *file_type = HighsFileType::kFull;
        if filename.is_empty() {
            // Empty file name: use stdout
            *file = None;
        } else {
            match std::fs::File::create(filename) {
                Ok(f) => *file = Some(f),
                Err(_) => {
                    highs_log_user(
                        &self.options_.log_options,
                        HighsLogType::kError,
                        &format!("Cannot open writable file \"{filename}\" in {method_name}\n"),
                    );
                    return HighsStatus::kError;
                }
            }
            // strrchr(filename, '.') that is not the first character
            if let Some(dot) = filename.rfind('.') {
                if dot != 0 {
                    match &filename[dot + 1..] {
                        "mps" => *file_type = HighsFileType::kMps,
                        "lp" => *file_type = HighsFileType::kLp,
                        "md" => *file_type = HighsFileType::kMd,
                        _ => {}
                    }
                }
            }
        }
        HighsStatus::kOk
    }

    pub fn optimize_highs(&mut self) -> HighsStatus {
        self.log_header();
        if !self.multi_linear_objective_.is_empty() {
            self.multiobjective_solve()
        } else {
            self.optimize_model()
        }
    }

    pub fn optimize_lp(&mut self) -> HighsStatus {
        self.log_header();
        debug_assert!(!self.model_.is_qp());
        debug_assert!(!self.model_.lp_.has_semi_variables());
        debug_assert!(self.multi_linear_objective_.is_empty());
        self.optimize_model_try_catch()
    }

    pub fn optimize_model(&mut self) -> HighsStatus {
        self.log_header();
        let mut status = self.initialize_multi_threading();
        if status != HighsStatus::kOk {
            return status;
        }
        let already_profiling = !self.profiling_.is_null();
        let mut profiling = HighsProfiling::default();
        if !already_profiling {
            self.initialize_profiling(&mut profiling);
        }
        status = self.optimize_model_try_catch();
        if !already_profiling {
            self.report_profiling();
            self.clear_profiling();
        }
        status
    }

    /// Recover from a callback exception without leaving the solve active.
    pub fn optimize_model_try_catch(&mut self) -> HighsStatus {
        self.log_header();
        let mut context = OptimizeModelContext::default();
        // Only a user callback can throw a C++-style exception. Keep solver
        // panics visible when no callback is registered.
        let status = if self.callback_.user_callback.is_some() || self.options_.log_options.user_log_callback.is_some() {
            let saved_solver = self.options_.solver.clone();
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.called_optimize_model(&mut context))) {
                Ok(status) => status,
                Err(_) => {
                    self.optimize_model_running_ = false;
                    for i in 0..self.timer_.num_clock {
                        if self.timer_.running(i) { self.timer_.stop(i); }
                    }
                    self.options_.solver = saved_solver;
                    self.clear_solver();
                    self.model_status_ = HighsModelStatus::kSolveError;
                    let mut status = HighsStatus::kError;
                    self.optimize_model_undo_mods(&mut context, &mut status);
                    status
                }
            }
        } else {
            self.called_optimize_model(&mut context)
        };
        // The C++ undoes context.options_undo when context is destroyed
        if let Some(level) = context.saved_highs_debug_level {
            self.options_.highs_debug_level = level;
        }
        status
    }

    pub fn get_simplex_stats(&self) -> &HighsSimplexStats {
        self.ekk_instance_.get_simplex_stats()
    }

    pub fn report_simplex_stats(&self, file: &mut HighsOutput) {
        match file {
            HighsOutput::Stdout => self.ekk_instance_.report_simplex_stats(&mut std::io::stdout(), ""),
            HighsOutput::File(writer) => self.ekk_instance_.report_simplex_stats(*writer, ""),
        }
    }

    pub fn put_iterate(&mut self) -> HighsStatus {
        // Ported by factor
        // Check that there is a simplex iterate to put
        if !self.ekk_instance_.status_.has_invert {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "putIterate: no simplex iterate to put\n");
            return HighsStatus::kError;
        }
        self.ekk_instance_.put_iterate();
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn get_iterate(&mut self) -> HighsStatus {
        // Ported by factor
        // Check that there is a simplex iterate to get
        if !self.ekk_instance_.status_.initialised_for_new_lp {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "getIterate: no simplex iterate to get\n");
            return HighsStatus::kError;
        }
        let call_status = self.ekk_instance_.get_iterate();
        if call_status != HighsStatus::kOk {
            return call_status;
        }
        // Get the corresponding HiGHS basis
        self.basis_ = self.ekk_instance_.get_highs_basis(&self.model_.lp_);
        // Clear everything else
        self.invalidate_model_status_solution_and_info();
        self.return_from_highs(HighsStatus::kOk)
    }

    pub fn get_dual_edge_weights(&self) -> &[f64] {
        if self.ekk_instance_.status_.has_dual_steepest_edge_weights {
            &self.ekk_instance_.dual_edge_weight_
        } else {
            &[]
        }
    }

    pub fn get_basic_variables_array(&self) -> &[HighsInt] {
        debug_assert!(self.ekk_instance_.status_.has_invert);
        &self.ekk_instance_.basis_.basicIndex_
    }

    // ---- Ported by factor: HighsInterface's getBasicVariablesInterface and
    // basisSolveInterface, Highs::invertRequirementError and newHighsBasis

    pub fn get_basic_variables_interface(&mut self, basic_variables: &mut [HighsInt]) -> HighsStatus {
        let mut return_status = HighsStatus::kOk;
        let num_row = self.model_.lp_.num_row_;
        let num_col = self.model_.lp_.num_col_;
        // For an LP with no rows the solution is vacuous
        if num_row == 0 {
            return return_status;
        }
        if !self.basis_.valid {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                "getBasicVariables called without a HiGHS basis\n",
            );
            return HighsStatus::kError;
        }
        if !self.ekk_instance_.status_.has_invert {
            // The LP has no invert to use, so have to set one up, but only
            // for the current basis, so return_value is the rank deficiency.
            let mut solver_object = crate::lp_data::highs_lp_solver_object::HighsLpSolverObject::new(
                &mut self.model_.lp_,
                &mut self.basis_,
                &mut self.solution_,
                &mut self.info_,
                &mut self.ekk_instance_,
                &mut self.callback_,
                &mut self.options_,
                &mut self.timer_,
            );
            solver_object.set_profiling(self.profiling_);
            let only_from_known_basis = true;
            let call_status =
                crate::lp_data::highs_solution::form_simplex_lp_basis_and_factor(&mut solver_object, only_from_known_basis);
            return_status = interpret_call_status(
                &self.options_.log_options,
                call_status,
                return_status,
                "formSimplexLpBasisAndFactor",
            );
            if return_status != HighsStatus::kOk {
                return return_status;
            }
        }
        debug_assert!(self.ekk_instance_.status_.has_invert);
        for row in 0..num_row as usize {
            let var = self.ekk_instance_.basis_.basicIndex_[row];
            basic_variables[row] = if var < num_col { var } else { -(1 + var - num_col) };
        }
        return_status
    }

    /// Solve (transposed) system involving the basis matrix
    pub fn basis_solve_interface(
        &mut self,
        rhs: &[f64],
        solution_vector: &mut [f64],
        solution_num_nz: Option<&mut [HighsInt]>,
        solution_indices: Option<&mut [HighsInt]>,
        transpose: bool,
    ) -> HighsStatus {
        let num_row = self.model_.lp_.num_row_;
        // For an LP with no rows the solution is vacuous
        if num_row == 0 {
            return HighsStatus::kOk;
        }
        // EKK must have an INVERT, but simplex NLA may need the pointer to
        // its LP to be refreshed so that it can use its scale factors
        debug_assert!(self.ekk_instance_.status_.has_invert);
        // Reset the simplex NLA LP and scale pointers for the unscaled LP
        self.ekk_instance_.set_nla_pointers_for_lp_and_scale(&self.model_.lp_);
        debug_assert!(!self.model_.lp_.is_moved_);
        // Set up solve vector with suitably scaled RHS
        let mut solve_vector = HVector::default();
        solve_vector.setup(num_row);
        solve_vector.clear();
        let mut rhs_num_nz: HighsInt = 0;
        for i_row in 0..num_row as usize {
            if rhs[i_row] != 0.0 {
                solve_vector.index[rhs_num_nz as usize] = i_row as HighsInt;
                rhs_num_nz += 1;
                solve_vector.array[i_row] = rhs[i_row];
            }
        }
        solve_vector.count = rhs_num_nz;
        let expected_density = 1.0;
        if transpose {
            self.ekk_instance_.btran(&mut solve_vector, expected_density);
        } else {
            self.ekk_instance_.ftran(&mut solve_vector, expected_density);
        }
        let n = num_row as usize;
        // Extract the solution
        match solution_indices {
            None => {
                // Nonzeros in the solution not required
                if solve_vector.count > num_row {
                    solution_vector[..n].copy_from_slice(&solve_vector.array[..n]);
                } else {
                    for v in solution_vector[..n].iter_mut() {
                        *v = 0.0;
                    }
                    for i_x in 0..solve_vector.count as usize {
                        let i_row = solve_vector.index[i_x] as usize;
                        solution_vector[i_row] = solve_vector.array[i_row];
                    }
                }
            }
            Some(solution_indices) => {
                // Nonzeros in the solution are required
                if solve_vector.count > num_row {
                    // Solution nonzeros not known. The C++ here sets the
                    // solution_num_nz pointer to NULL and dereferences it;
                    // this port counts the nonzeros as was intended
                    let mut num_nz: HighsInt = 0;
                    for i_row in 0..n {
                        solution_vector[i_row] = 0.0;
                        if solve_vector.array[i_row] != 0.0 {
                            solution_vector[i_row] = solve_vector.array[i_row];
                            solution_indices[num_nz as usize] = i_row as HighsInt;
                            num_nz += 1;
                        }
                    }
                    if let Some(nz) = solution_num_nz {
                        nz[0] = num_nz;
                    }
                } else {
                    for v in solution_vector[..n].iter_mut() {
                        *v = 0.0;
                    }
                    for i_x in 0..solve_vector.count as usize {
                        let i_row = solve_vector.index[i_x];
                        solution_vector[i_row as usize] = solve_vector.array[i_row as usize];
                        solution_indices[i_x] = i_row;
                    }
                    if let Some(nz) = solution_num_nz {
                        nz[0] = solve_vector.count;
                    }
                }
            }
        }
        HighsStatus::kOk
    }

    pub fn invert_requirement_error(&self, method_name: &str) -> HighsStatus {
        debug_assert!(!self.ekk_instance_.status_.has_invert);
        highs_log_user(
            &self.options_.log_options,
            HighsLogType::kError,
            &format!("No invertible representation for {method_name}\n"),
        );
        HighsStatus::kError
    }

    /// Actions to take if there is a new Highs basis
    pub fn new_highs_basis(&mut self) {
        // Clear any simplex basis
        self.ekk_instance_.update_status(crate::simplex::simplex_const::LpAction::kNewBasis);
    }

    // ---- Declared by factor for put_iterate/get_iterate; api's to port

    pub fn return_from_highs(&mut self, highs_return_status: HighsStatus) -> HighsStatus {
        // Method to call before returning from Highs
        let mut return_status = highs_return_status;
        self.force_highs_solution_basis_size();
        let consistent = crate::lp_data::highs_solution_debug::debug_highs_basis_consistent(
            &self.options_,
            &self.model_.lp_,
            &self.basis_,
        ) != HighsDebugStatus::kLogicalError;
        if !consistent {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                "returnFromHighs: Supposed to be a HiGHS basis, but not consistent\n",
            );
            debug_assert!(consistent);
            return_status = HighsStatus::kError;
        }
        // Check that any retained Ekk data - basis and NLA - are OK
        let retained_ekk_data_ok =
            self.ekk_instance_.debug_retained_data_ok(&self.model_.lp_) != HighsDebugStatus::kLogicalError;
        if !retained_ekk_data_ok {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "returnFromHighs: Retained Ekk data not OK\n");
            debug_assert!(retained_ekk_data_ok);
            return_status = HighsStatus::kError;
        }
        // Check that returnFromHighs doesn't leave the timer running
        if self.timer_.running(0) {
            self.timer_.stop(0);
        }
        let dimensions_ok = self.model_.lp_.legal_dimensions("returnFromHighs", &self.options_.log_options);
        if !dimensions_ok {
            highs_log_dev(&self.options_.log_options, HighsLogType::kError, "LP Dimension error in returnFromHighs()\n");
            return_status = HighsStatus::kError;
        }
        debug_assert!(dimensions_ok);
        if self.ekk_instance_.status_.has_nla {
            let lp_factor_row_compatible = self.ekk_instance_.lp_factor_row_compatible_with(self.model_.lp_.num_row_);
            if !lp_factor_row_compatible {
                highs_log_dev(
                    &self.options_.log_options,
                    HighsLogType::kWarning,
                    "Highs::returnFromHighs(): LP and HFactor have inconsistent numbers of rows\n",
                );
                debug_assert!(lp_factor_row_compatible);
                self.ekk_instance_.clear();
            }
        }
        return_status
    }

    pub fn invalidate_model_status_solution_and_info(&mut self) {
        self.invalidate_model_status_and_info();
        self.invalidate_solution();
    }

    pub fn get_basis_inverse_row_sparse(&mut self, row: HighsInt, row_ep_buffer: &mut HVector) -> HighsStatus {
        // Ported by factor
        self.log_header();
        self.ekk_instance_.set_nla_pointers_for_lp_and_scale(&self.model_.lp_);
        row_ep_buffer.clear();
        row_ep_buffer.count = 1;
        row_ep_buffer.index[0] = row;
        row_ep_buffer.array[row as usize] = 1.0;
        row_ep_buffer.pack_flag = true;
        let row_ep_density = self.ekk_instance_.info_.row_ep_density;
        self.ekk_instance_.btran(row_ep_buffer, row_ep_density);
        HighsStatus::kOk
    }

    pub fn get_primal_phase1_dual(&self) -> &[f64] {
        &self.ekk_instance_.primal_phase1_dual_
    }

    pub fn get_col_or_row_name(&self, lp: &HighsLp, is_col: bool, index: HighsInt, name: &mut String) -> HighsStatus {
        self.log_header();
        let (kind, short, count, names) = if is_col {
            ("column", "col", lp.num_col_, &lp.col_names_)
        } else {
            ("row", "row", lp.num_row_, &lp.row_names_)
        };
        for (suffix, limit) in [("", count), ("_name", names.len() as HighsInt)] {
            if index < 0 || index >= limit {
                highs_log_user(&self.options_.log_options, HighsLogType::kError,
                    &format!("Index {index} for {kind} name is outside the range [0, num_{short}{suffix} = {limit})\n"));
                return HighsStatus::kError;
            }
        }
        name.clone_from(&names[index as usize]);
        HighsStatus::kOk
    }

    pub fn define_clock(&mut self, name: &str) -> HighsInt {
        self.timer_.clock_def(name)
    }

    pub fn write_all_clocks(&mut self) {
        self.timer_.write_all_clocks();
    }

    pub fn clear_model_names(&mut self) -> HighsStatus {
        self.model_.lp_.col_names_.clear();
        self.model_.lp_.row_names_.clear();
        HighsStatus::kOk
    }

    pub fn compilation_date(&self) -> String {
        highs_compilation_date().to_string()
    }

    pub fn get_num_cols(&self) -> HighsInt {
        self.deprecation_message("getNumCols", "getNumCol");
        self.get_num_col()
    }

    pub fn get_num_rows(&self) -> HighsInt {
        self.deprecation_message("getNumRows", "getNumRow");
        self.get_num_row()
    }

    pub fn get_num_entries(&mut self) -> HighsInt {
        self.deprecation_message("getNumEntries", "getNumNz");
        self.get_num_nz()
    }

    pub fn read_highs_options(&mut self, filename: &str) -> HighsStatus {
        self.deprecation_message("readHighsOptions", "readOptions");
        self.read_options(filename)
    }

    pub fn pass_highs_options(&mut self, options: &HighsOptions) -> HighsStatus {
        self.deprecation_message("passHighsOptions", "passOptions");
        self.pass_options(options)
    }

    pub fn get_highs_option_type(&mut self, option: &str, type_: &mut HighsOptionType) -> HighsStatus {
        self.deprecation_message("getHighsOptionType", "getOptionType");
        self.get_option_type(option, type_)
    }

    pub fn get_highs_options(&self) -> &HighsOptions {
        self.deprecation_message("getHighsOptions", "getOptions");
        self.get_options()
    }

    pub fn reset_highs_options(&mut self) -> HighsStatus {
        self.deprecation_message("resetHighsOptions", "resetOptions");
        self.reset_options()
    }

    pub fn write_highs_options(&mut self, filename: &str, report_only_deviations: bool) -> HighsStatus {
        self.deprecation_message("writeHighsOptions", "writeOptions");
        self.write_options(filename, report_only_deviations)
    }

    pub fn get_simplex_iteration_count(&mut self) -> HighsInt {
        self.deprecation_message("getSimplexIterationCount", "None");
        self.info_.simplex_iteration_count
    }

    pub fn set_highs_logfile(&mut self, _logfile: &mut HighsOutput) -> HighsStatus {
        self.deprecation_message("setHighsLogfile", "None");
        self.options_.output_flag = false;
        HighsStatus::kOk
    }

    pub fn set_highs_output(&mut self, _output: &mut HighsOutput) -> HighsStatus {
        self.deprecation_message("setHighsOutput", "None");
        self.options_.output_flag = false;
        HighsStatus::kOk
    }

    pub fn get_highs_info(&self) -> &HighsInfo {
        self.deprecation_message("getHighsInfo", "getInfo");
        self.get_info()
    }

    pub fn write_highs_info(&mut self, filename: &str) -> HighsStatus {
        self.deprecation_message("writeHighsInfo", "writeInfo");
        self.write_info(filename)
    }

    pub fn get_highs_infinity(&mut self) -> f64 {
        self.deprecation_message("getHighsInfinity", "getInfinity");
        self.get_infinity()
    }

    pub fn get_highs_run_time(&mut self) -> f64 {
        self.deprecation_message("getHighsRunTime", "getRunTime");
        self.get_run_time()
    }

    pub fn get_model_status_scaled(&self, _scaled_model: bool) -> &HighsModelStatus {
        self.deprecation_message("getModelStatus(const bool scaled_model)", "getModelStatus()");
        &self.model_status_
    }

    pub fn deprecation_message(&self, method_name: &str, alt_method_name: &str) {
        let message = if alt_method_name == "None" {
            format!("Method {method_name} is deprecated: no alternative method\n")
        } else {
            format!("Method {method_name} is deprecated: alternative method is {alt_method_name}\n")
        };
        highs_log_user(&self.options_.log_options, HighsLogType::kWarning, &message);
    }

    pub fn get_hot_start(&self) -> &HotStart {
        &self.ekk_instance_.hot_start_
    }

    pub fn set_hot_start(&mut self, _hot_start: &HotStart) -> HighsStatus {
        self.deprecation_message("setHotStart", "None");
        HighsStatus::kError
    }

    pub fn freeze_basis(&mut self, _frozen_basis_id: &mut HighsInt) -> HighsStatus {
        self.deprecation_message("freezeBasis", "None");
        HighsStatus::kError
    }

    pub fn unfreeze_basis(&mut self, _frozen_basis_id: HighsInt) -> HighsStatus {
        self.deprecation_message("unfreezeBasis", "None");
        HighsStatus::kError
    }

    pub fn frozen_basis_all_data_clear(&mut self) -> HighsStatus {
        self.deprecation_message("frozenBasisAllDataClear", "None");
        HighsStatus::kError
    }

    pub fn reset_global_scheduler(blocking: bool) {
        // Deprecated in favour of resetThreadScheduler()
        Self::reset_thread_scheduler(blocking);
    }
}

pub fn highs_version() -> String {
    format!("{}.{}.{}", HIGHS_VERSION_MAJOR, HIGHS_VERSION_MINOR, HIGHS_VERSION_PATCH)
}
pub fn highs_version_major() -> HighsInt {
    HIGHS_VERSION_MAJOR
}
pub fn highs_version_minor() -> HighsInt {
    HIGHS_VERSION_MINOR
}
pub fn highs_version_patch() -> HighsInt {
    HIGHS_VERSION_PATCH
}
pub fn highs_githash() -> &'static str {
    HIGHS_GITHASH
}
pub fn highs_compilation_date() -> &'static str {
    "deprecated"
}

// ---- optimizeModel and its phases (Highs.cpp 41-80, 1436-2500, 4296-4460, 4694-4760, 5063-5380) ----

/// State shared by the phases of optimizeModelLp
#[derive(Clone, Debug)]
pub struct LpState {
    pub possibly_use_log_dev_level_2: bool,
    pub use_log_dev_level: HighsInt,
    pub use_output_flag: bool,
    pub solver_will_use_basis: bool,
    pub may_require_basis_postsolve: bool,
    pub no_incumbent_lp_solution_or_basis: bool,
    /// Pivot threshold resulting from solving the presolved LP with
    /// simplex: illegal value unless updated
    pub factor_pivot_threshold: f64,
    pub presolved_lp_pdlp_iteration_count: HighsInt,
    pub postsolve_recovered_basis: bool,
    pub initial_time: f64,
    pub presolve_time: f64,
    pub solve_presolved_lp_time: f64,
    pub postsolve_time: f64,
    pub solve_original_lp_time: f64,
    pub postsolve_iteration_count: HighsInt,
}

impl Default for LpState {
    fn default() -> Self {
        LpState {
            possibly_use_log_dev_level_2: false,
            use_log_dev_level: 0,
            use_output_flag: false,
            solver_will_use_basis: false,
            may_require_basis_postsolve: false,
            no_incumbent_lp_solution_or_basis: false,
            factor_pivot_threshold: -1.0,
            presolved_lp_pdlp_iteration_count: 0,
            postsolve_recovered_basis: false,
            initial_time: -1.0,
            presolve_time: -1.0,
            solve_presolved_lp_time: -1.0,
            postsolve_time: -1.0,
            solve_original_lp_time: -1.0,
            postsolve_iteration_count: -1,
        }
    }
}

/// State shared by the phases of calledOptimizeModel. The C++ records
/// option changes that last to the end of the optimization in a
/// HighsUndoStack; the only one is highs_debug_level, saved here and
/// restored by `optimize_model_try_catch` as the C++ destructor does.
#[derive(Clone, Debug)]
pub struct OptimizeModelContext {
    pub min_highs_debug_level: HighsInt,
    pub undo_mods: bool,
    pub status: HighsStatus,
    pub saved_highs_debug_level: Option<HighsInt>,
    pub lp_state: LpState,
}

impl Default for OptimizeModelContext {
    fn default() -> Self {
        OptimizeModelContext {
            min_highs_debug_level: kHighsDebugLevelMin,
            undo_mods: false,
            status: HighsStatus::kOk,
            saved_highs_debug_level: None,
            lp_state: LpState::default(),
        }
    }
}

impl Highs {
    pub fn exact_resize_model(&mut self) {
        self.model_.lp_.exact_resize();
        self.model_.hessian_.exact_resize();
    }

    pub fn set_highs_model_status_and_clear_solution_and_basis(&mut self, model_status: HighsModelStatus) {
        self.model_status_ = model_status;
        self.invalidate_solution();
        self.invalidate_basis();
        self.info_.valid = true;
    }

    /// Checks the options, calls presolve and postsolve if needed. LP
    /// solvers are called with call_solve_lp
    pub fn called_optimize_model(&mut self, context: &mut OptimizeModelContext) -> HighsStatus {
        self.log_header();
        if self.optimize_model_pre_checks(context) {
            return context.status;
        }
        if self.optimize_model_apply_mods(context) {
            return context.status;
        }
        if self.optimize_model_complete_solution(context) {
            return context.status;
        }
        self.optimize_model_running_ = true;
        if !self.optimize_model_prepare(context) {
            if self.model_.is_qp() {
                self.optimize_model_qp(context);
            } else if self.model_.is_mip() {
                self.optimize_model_mip(context);
            } else {
                self.optimize_model_lp(context);
            }
        }
        self.return_from_optimize_model(context)
    }

    pub fn optimize_model_pre_checks(&mut self, context: &mut OptimizeModelContext) -> bool {
        if self.optimize_model_running_ {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                "Highs::optimizeModel() called while it is running\n",
            );
            context.status = HighsStatus::kError;
            return true;
        }
        context.min_highs_debug_level = kHighsDebugLevelMin;
        if self.options_.highs_debug_level < context.min_highs_debug_level {
            context.saved_highs_debug_level = Some(self.options_.highs_debug_level);
            self.options_.highs_debug_level = context.min_highs_debug_level;
        }
        self.model_.lp_.clear_all_name_hash();
        if !self.options_.use_warm_start {
            self.clear_solver();
        }
        if self.ekk_instance_.status_.has_nla {
            debug_assert!(self.ekk_instance_.lp_factor_row_compatible_with(self.model_.lp_.num_row_));
        }
        self.exact_resize_model();
        debug_assert!(self.model_.clone().assess(&self.options_) == HighsStatus::kOk);
        context.status = HighsStatus::kOk;
        false
    }

    pub fn optimize_model_apply_mods(&mut self, context: &mut OptimizeModelContext) -> bool {
        context.undo_mods = false;
        if self.model_mods_applied_ {
            debug_assert!(!self.model_.lp_.has_infinite_cost_);
            context.status = HighsStatus::kOk;
            return false;
        }
        self.model_.lp_.mods_.clear();
        if self.model_.lp_.has_infinite_cost_ {
            debug_assert!(self.model_.lp_.has_infinite_cost(self.options_.infinite_cost));
            let inf_cost_status = self.handle_inf_cost();
            if inf_cost_status != HighsStatus::kOk {
                debug_assert!(inf_cost_status == HighsStatus::kError);
                return self.return_from_optimize_model_before_running(context, HighsModelStatus::kUnknown);
            }
            debug_assert!(!self.model_.lp_.has_infinite_cost_);
            self.model_mods_applied_ = true;
            context.undo_mods = true;
        } else {
            debug_assert!(!self.model_.lp_.has_infinite_cost(self.options_.infinite_cost));
        }
        let mut made_semi_variable_mods = false;
        if self.options_.solve_relaxation {
            crate::lp_data::highs_lp_utils::relax_semi_variables(&mut self.model_.lp_, &mut made_semi_variable_mods);
        } else {
            let call_status = crate::lp_data::highs_lp_utils::assess_semi_variables(
                &mut self.model_.lp_,
                &self.options_,
                &mut made_semi_variable_mods,
            );
            if call_status == HighsStatus::kError {
                debug_assert!(!made_semi_variable_mods);
                return self.return_from_optimize_model_before_running(context, HighsModelStatus::kSolveError);
            }
        }
        if made_semi_variable_mods {
            self.model_mods_applied_ = true;
            context.undo_mods = true;
        }
        context.status = HighsStatus::kOk;
        false
    }

    pub fn optimize_model_complete_solution(&mut self, context: &mut OptimizeModelContext) -> bool {
        if !self.model_.is_mip() || !self.solution_.value_valid {
            return false;
        }
        self.model_status_ = HighsModelStatus::kNotset;
        if self.complete_solution_from_discrete_assignment() != HighsStatus::kOk {
            let model_status = if self.model_status_ == HighsModelStatus::kNotset {
                HighsModelStatus::kSolveError
            } else {
                self.model_status_
            };
            return self.return_from_optimize_model_before_running(context, model_status);
        }
        false
    }

    pub fn return_from_optimize_model_before_running(
        &mut self,
        context: &mut OptimizeModelContext,
        model_status: HighsModelStatus,
    ) -> bool {
        self.model_status_ = model_status;
        self.invalidate_info();
        self.invalidate_run_data();
        self.invalidate_solution();
        self.invalidate_basis();
        let mut undo_status = HighsStatus::kOk;
        self.optimize_model_undo_mods(context, &mut undo_status);
        context.status = HighsStatus::kError;
        true
    }

    pub fn optimize_model_undo_mods(&mut self, context: &mut OptimizeModelContext, return_status: &mut HighsStatus) {
        if !context.undo_mods {
            return;
        }
        self.restore_inf_cost(return_status);
        self.model_.lp_.unapply_mods();
        self.model_mods_applied_ = false;
        context.undo_mods = false;
    }

    pub fn optimize_model_prepare(&mut self, context: &mut OptimizeModelContext) -> bool {
        self.model_status_ = HighsModelStatus::kNotset;
        self.invalidate_info();
        self.invalidate_run_data();
        self.zero_iteration_counts();
        self.timer_.start(0);
        if self.model_.lp_.num_col_ == 0 {
            self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kModelEmpty);
            context.status = HighsStatus::kOk;
            return true;
        }
        if self.processed_bounds_finds_infeasibility() {
            self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kInfeasible);
            context.status = HighsStatus::kOk;
            return true;
        }
        self.model_.lp_.ensure_colwise();
        if self.options_.highs_debug_level > context.min_highs_debug_level {
            let call_status = self.model_.lp_.assess(&self.options_);
            debug_assert!(call_status == HighsStatus::kOk);
            if interpret_call_status(&self.options_.log_options, call_status, context.status, "assessLp")
                == HighsStatus::kError
            {
                context.status = HighsStatus::kError;
                return true;
            }
            if check_options(&self.options_.log_options, &self.options_) != OptionStatus::kOk {
                context.status = HighsStatus::kError;
                return true;
            }
        }
        if !self.model_.lp_.model_name_.is_empty() {
            highs_log_dev(
                &self.options_.log_options,
                HighsLogType::kVerbose,
                &format!("Solving model: {}\n", self.model_.lp_.model_name_),
            );
        }
        context.status = HighsStatus::kOk;
        false
    }

    pub fn optimize_model_qp(&mut self, context: &mut OptimizeModelContext) {
        if self.model_.is_mip() && !self.options_.solve_relaxation {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "Cannot solve MIQP problems with HiGHS\n");
            context.status = HighsStatus::kError;
            return;
        }
        let sense = self.model_.lp_.sense_;
        if !crate::model::highs_hessian_utils::ok_hessian_diagonal(&self.options_, &mut self.model_.hessian_, sense) {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                "Cannot solve non-convex QP problems with HiGHS\n",
            );
            context.status = HighsStatus::kError;
            return;
        }
        if !solver_valid_for_qp(&self.options_.solver) {
            warn_solver_invalid(&self.options_, "QP");
        }
        let call_status = self.call_solve_qp("Solve incumbent QP");
        context.status = interpret_call_status(&self.options_.log_options, call_status, context.status, "callSolveQp");
    }

    pub fn optimize_model_mip(&mut self, context: &mut OptimizeModelContext) {
        if self.options_.solve_relaxation {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kInfo,
                "Solving LP relaxation since solve_relaxation is true\n",
            );
            self.optimize_model_lp(context);
            return;
        }
        if !solver_valid_for_mip(&self.options_.solver) {
            warn_solver_invalid(&self.options_, "MIP");
        }
        let call_status = self.call_solve_mip("Solve incumbent MIP");
        context.status = interpret_call_status(&self.options_.log_options, call_status, context.status, "callSolveMip");
    }

    pub fn optimize_model_lp(&mut self, context: &mut OptimizeModelContext) {
        if self.lp_setup(context) {
            return;
        }
        let incumbent_lp: *mut HighsLp = &mut self.model_.lp_;
        let mut lp_solve_msg = String::new();
        if !self.lp_use_presolve(context, &mut lp_solve_msg) {
            if self.basis_.useful {
                crate::lp_data::highs_solution::refine_basis(&self.model_.lp_, &self.solution_, &mut self.basis_);
            }
            let msg = lp_solve_msg.clone();
            if self.lp_solve_original(context, incumbent_lp, &msg, &msg) {
                return;
            }
        } else {
            let mut lp = incumbent_lp;
            if self.lp_presolve(context, &mut lp) {
                return;
            }
            let presolve_status = self.model_presolve_status_;
            if self.lp_solve_reduced(context, presolve_status, lp) {
                return;
            }
            if self.lp_postsolve(context, presolve_status) {
                return;
            }
            if self.lp_cleanup_original(context) {
                return;
            }
        }
        self.lp_finish(context, incumbent_lp);
    }

    pub fn lp_setup(&mut self, context: &mut OptimizeModelContext) -> bool {
        let lp_state = &mut context.lp_state;
        lp_state.possibly_use_log_dev_level_2 = false;
        lp_state.use_log_dev_level = self.options_.log_dev_level;
        lp_state.use_output_flag = self.options_.output_flag;
        // The C++ has a debugging check that can only be entered when
        // possibly_use_log_dev_level_2 is true, which it never is here
        if !solver_valid_for_lp(&self.options_.solver) {
            warn_solver_invalid(&self.options_, "LP");
        }
        lp_state.initial_time = self.timer_.read(0);
        lp_state.may_require_basis_postsolve = may_require_basis_postsolve(&self.options_);
        if self.options_.icrash {
            let icrash_status = self.lp_i_crash();
            if icrash_status != HighsStatus::kOk {
                context.status = icrash_status;
                return true;
            }
        }
        let lp_state = &mut context.lp_state;
        lp_state.solver_will_use_basis =
            self.options_.solver == kSimplexString || self.options_.solver == kHighsChooseString;
        if lp_state.solver_will_use_basis {
            if !self.basis_.valid && self.solution_.value_valid {
                let call_status = self.basis_for_solution();
                context.status =
                    interpret_call_status(&self.options_.log_options, call_status, context.status, "basisForSolution");
                if context.status == HighsStatus::kError {
                    return true;
                }
                debug_assert!(self.basis_.valid);
            }
        } else {
            self.basis_.clear();
        }
        false
    }

    pub fn lp_i_crash(&mut self) -> HighsStatus {
        use crate::presolve::i_crash::{ICrashOptions, call_i_crash, parse_i_crash_strategy};
        let Some(strategy) = parse_i_crash_strategy(&self.options_.icrash_strategy) else {
            highs_log_user(&self.options_.log_options, HighsLogType::kError, "ICrash error: unknown strategy.\n");
            return HighsStatus::kError;
        };
        let options = ICrashOptions {
            dualize: self.options_.icrash_dualize,
            strategy,
            starting_weight: self.options_.icrash_starting_weight,
            iterations: self.options_.icrash_iterations,
            approximate_minimization_iterations: self.options_.icrash_approx_iter,
            exact: self.options_.icrash_exact,
            breakpoints: self.options_.icrash_breakpoints,
            log_options: self.options_.log_options.clone(),
        };
        let status = call_i_crash(&self.model_.lp_, &options, &mut self.icrash_info_);
        if status != HighsStatus::kOk {
            return status;
        }
        self.solution_.col_value.clone_from(&self.icrash_info_.x_values);
        let crossover = crate::presolve::i_crash_x::call_crossover(
            &self.options_, &self.model_.lp_, &mut self.basis_, &mut self.solution_,
            &mut self.model_status_, &mut self.info_, &mut self.callback_,
        );
        highs_log_user(&self.options_.log_options, HighsLogType::kInfo,
            &format!("Crossover following iCrash has return status of {}, and problem status is {}\n",
                self.highs_status_to_string(crossover), self.model_status_to_string(self.model_status_)));
        // Primal simplex cleans up imprecise duals reported as a crossover warning.
        if crossover == HighsStatus::kError {
            return crossover;
        }
        debug_assert_eq!(self.options_.simplex_strategy, crate::simplex::simplex_const::kSimplexStrategyPrimal);
        HighsStatus::kOk
    }

    pub fn lp_use_presolve(&self, context: &OptimizeModelContext, lp_solve_msg: &mut String) -> bool {
        let lp = &self.model_.lp_;
        let unconstrained_lp = lp.num_nz() == 0;
        debug_assert!(lp.num_row_ != 0 || unconstrained_lp);
        let has_basis = self.basis_.useful;
        if has_basis {
            debug_assert!(self.basis_.col_status.len() == lp.num_col_ as usize);
            debug_assert!(self.basis_.row_status.len() == lp.num_row_ as usize);
        }
        if self.basis_.valid {
            debug_assert!(self.basis_.useful);
        }
        let without_presolve = self.options_.presolve == kHighsOffString;
        if !((has_basis && context.lp_state.solver_will_use_basis) || without_presolve || unconstrained_lp) {
            return true;
        }
        *lp_solve_msg = if unconstrained_lp {
            "Solving unconstrained LP"
        } else if has_basis {
            if without_presolve {
                "Solving LP with useful basis"
            } else {
                "Solving LP with useful basis so presolve not used"
            }
        } else {
            debug_assert!(without_presolve);
            "Solving LP without presolve or useful basis"
        }
        .to_string();
        false
    }

    pub fn lp_solve_original(
        &mut self,
        context: &mut OptimizeModelContext,
        lp: *mut HighsLp,
        lp_name: &str,
        message: &str,
    ) -> bool {
        self.ekk_instance_.lp_name_ = lp_name.to_string();
        let mut time = context.lp_state.solve_original_lp_time;
        let call_status = self.lp_timed_solve(context, lp, message, &mut time);
        context.lp_state.solve_original_lp_time = time;
        self.run_data_.solve_time = time;
        context.status = interpret_call_status(&self.options_.log_options, call_status, context.status, "callSolveLp");
        context.status == HighsStatus::kError
    }

    /// `lpPresolve(context, presolve_, lp)`: always presolve_, so `lp` is
    /// the incumbent LP on entry and may point at the reduced LP on return
    pub fn lp_presolve(&mut self, context: &mut OptimizeModelContext, lp: &mut *mut HighsLp) -> bool {
        let from_presolve_time = self.timer_.read(self.timer_.presolve_clock);
        context.lp_state.presolve_time = -from_presolve_time;
        self.timer_.start(self.timer_.presolve_clock);
        let force_lp_presolve = true;
        let presolve_status = self.run_presolve(*lp, force_lp_presolve, false);
        self.model_presolve_status_ = presolve_status;
        self.timer_.stop(self.timer_.presolve_clock);
        let to_presolve_time = self.timer_.read(self.timer_.presolve_clock);
        context.lp_state.presolve_time += to_presolve_time;
        self.presolve_.info_.presolve_time = context.lp_state.presolve_time;
        self.run_data_.presolve_time = context.lp_state.presolve_time;

        // Log the presolve reductions
        // SAFETY: *lp is the incumbent LP, not presolve_'s reduced LP
        crate::lp_data::highs_lp_utils::report_presolve_reductions(
            &self.options_.log_options,
            presolve_status,
            unsafe { &**lp },
            &self.presolve_.data_.reduced_lp_,
        );
        let reduced_lp = &self.presolve_.data_.reduced_lp_;
        self.run_data_.presolved_model_num_col = reduced_lp.num_col_;
        self.run_data_.presolved_model_num_row = reduced_lp.num_row_;
        self.run_data_.presolved_model_num_nz = reduced_lp.a_matrix_.num_nz();

        if self.lp_handle_presolve_status(context, presolve_status) {
            return true;
        }
        if presolve_status == HighsPresolveStatus::kReduced {
            if self.lp_prepare_reduced_lp(context) {
                return true;
            }
            *lp = &mut self.presolve_.data_.reduced_lp_;
        }
        if presolve_status == HighsPresolveStatus::kReducedToEmpty {
            self.lp_set_reduced_to_empty_solution();
        }
        false
    }

    pub fn lp_handle_presolve_status(
        &mut self,
        context: &mut OptimizeModelContext,
        presolve_status: HighsPresolveStatus,
    ) -> bool {
        match presolve_status {
            HighsPresolveStatus::kNotPresolved
            | HighsPresolveStatus::kNotReduced
            | HighsPresolveStatus::kReduced
            | HighsPresolveStatus::kReducedToEmpty => false,
            HighsPresolveStatus::kInfeasible => {
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kInfeasible);
                highs_log_user(
                    &self.options_.log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "Problem status detected on presolve: {}\n",
                        self.model_status_to_string(self.model_status_)
                    ),
                );
                true
            }
            HighsPresolveStatus::kUnboundedOrInfeasible => {
                highs_log_user(
                    &self.options_.log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "Problem status detected on presolve: {}\n",
                        self.model_status_to_string(HighsModelStatus::kUnboundedOrInfeasible)
                    ),
                );
                if self.options_.allow_unbounded_or_infeasible {
                    self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kUnboundedOrInfeasible);
                    return true;
                }
                self.lp_resolve_unbounded_or_infeasible(context);
                true
            }
            HighsPresolveStatus::kTimeout => {
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kTimeLimit);
                highs_log_dev(&self.options_.log_options, HighsLogType::kWarning, "Presolve reached timeout\n");
                context.status = HighsStatus::kWarning;
                true
            }
            HighsPresolveStatus::kOutOfMemory => {
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kMemoryLimit);
                context.status = HighsStatus::kError;
                true
            }
            HighsPresolveStatus::kException => {
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kSolveError);
                context.status = HighsStatus::kError;
                true
            }
            HighsPresolveStatus::kMatrixValueError => {
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kPresolveError);
                context.status = HighsStatus::kError;
                true
            }
            _ => {
                debug_assert!(presolve_status == HighsPresolveStatus::kNullError);
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kPresolveError);
                highs_log_dev(
                    &self.options_.log_options,
                    HighsLogType::kError,
                    &format!("Presolve returned status {}\n", self.presolve_status_to_string(presolve_status)),
                );
                context.status = HighsStatus::kError;
                true
            }
        }
    }

    pub fn lp_resolve_unbounded_or_infeasible(&mut self, context: &mut OptimizeModelContext) {
        // Use primal simplex on the original LP
        let saved_solver = std::mem::replace(&mut self.options_.solver, "simplex".to_string());
        let saved_simplex_strategy = std::mem::replace(&mut self.options_.simplex_strategy, crate::simplex::simplex_const::kSimplexStrategyPrimal);
        let lp: *mut HighsLp = &mut self.model_.lp_;
        let mut time = context.lp_state.solve_original_lp_time;
        self.lp_timed_solve(
            context,
            lp,
            "Solving the original LP with primal simplex to determine infeasible or unbounded",
            &mut time,
        );
        context.lp_state.solve_original_lp_time = time;
        // Recover the options, most recent first
        self.options_.simplex_strategy = saved_simplex_strategy;
        self.options_.solver = saved_solver;
        debug_assert!(matches!(
            self.model_status_,
            HighsModelStatus::kInfeasible
                | HighsModelStatus::kUnbounded
                | HighsModelStatus::kTimeLimit
                | HighsModelStatus::kIterationLimit
                | HighsModelStatus::kInterrupt
        ));
        let resolved =
            self.model_status_ == HighsModelStatus::kInfeasible || self.model_status_ == HighsModelStatus::kUnbounded;
        if resolved {
            self.info_.valid = true;
        } else {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kInfo,
                &format!(
                    "Unable to resolve whether LP is unbounded or infeasible: primal simplex yields model status of {}\n",
                    self.model_status_to_string(self.model_status_)
                ),
            );
            self.model_status_ = HighsModelStatus::kUnboundedOrInfeasible;
            self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kUnboundedOrInfeasible);
        }
    }

    /// `lpPrepareReducedLp(context, reduced_lp)`: always presolve_'s reduced LP
    pub fn lp_prepare_reduced_lp(&mut self, context: &mut OptimizeModelContext) -> bool {
        let lp = &mut self.presolve_.data_.reduced_lp_;
        lp.origin_name_ = "Reduced LP".to_string();
        lp.set_matrix_dimensions();
        if kAllowDeveloperAssert {
            debug_assert!(crate::lp_data::highs_lp_utils::assess_lp(lp, &self.options_) == HighsStatus::kOk);
        } else {
            lp.a_matrix_.assess_extreme_values("of presolved problem ", &self.options_);
        }
        let call_status = crate::lp_data::highs_lp_utils::clean_bounds(&self.options_, lp);
        if interpret_call_status(&self.options_.log_options, call_status, context.status, "cleanBounds")
            == HighsStatus::kError
        {
            context.status = HighsStatus::kError;
            return true;
        }
        false
    }

    pub fn lp_set_reduced_to_empty_solution(&mut self) {
        self.solution_.clear();
        self.basis_.clear();
        self.basis_.debug_origin_name = "Presolve to empty".to_string();
        self.basis_.valid = true;
        self.basis_.alien = false;
        self.basis_.useful = true;
        self.basis_.was_alien = false;
        self.solution_.value_valid = true;
        self.solution_.dual_valid = true;
        self.model_status_ = HighsModelStatus::kOptimal;
    }

    pub fn lp_solve_reduced(
        &mut self,
        context: &mut OptimizeModelContext,
        presolve_status: HighsPresolveStatus,
        lp: *mut HighsLp,
    ) -> bool {
        match presolve_status {
            HighsPresolveStatus::kNotPresolved => {
                return self.lp_solve_original(context, lp, "Original LP", "Not presolved: solving the LP");
            }
            HighsPresolveStatus::kNotReduced => {
                return self.lp_solve_original(
                    context,
                    lp,
                    "Unreduced LP",
                    "Problem not reduced by presolve: solving the LP",
                );
            }
            HighsPresolveStatus::kReduced => {
                self.ekk_instance_.clear();
                self.ekk_instance_.lp_name_ = "Presolved LP".to_string();
                // Don't try dual cut-off when solving the presolved LP
                let saved_objective_bound = std::mem::replace(&mut self.options_.objective_bound, kHighsInf);
                let mut time = context.lp_state.solve_presolved_lp_time;
                let call_status = self.lp_timed_solve(context, lp, "Solving the presolved LP", &mut time);
                context.lp_state.solve_presolved_lp_time = time;
                self.run_data_.solve_time = time;
                if self.ekk_instance_.status_.initialised_for_solve {
                    context.lp_state.factor_pivot_threshold = self.ekk_instance_.info_.factor_pivot_threshold;
                }
                self.options_.objective_bound = saved_objective_bound;
                context.status =
                    interpret_call_status(&self.options_.log_options, call_status, context.status, "callSolveLp");
                if context.status == HighsStatus::kError {
                    return true;
                }
                context.lp_state.no_incumbent_lp_solution_or_basis = matches!(
                    self.model_status_,
                    HighsModelStatus::kInfeasible
                        | HighsModelStatus::kUnbounded
                        | HighsModelStatus::kUnboundedOrInfeasible
                        | HighsModelStatus::kTimeLimit
                        | HighsModelStatus::kIterationLimit
                        | HighsModelStatus::kInterrupt
                );
                if context.lp_state.no_incumbent_lp_solution_or_basis {
                    self.ekk_instance_.clear();
                    self.set_highs_model_status_and_clear_solution_and_basis(self.model_status_);
                }
            }
            HighsPresolveStatus::kReducedToEmpty => {
                self.run_data_.solve_time = 0.0;
            }
            _ => {}
        }
        false
    }

    pub fn lp_timed_solve(
        &mut self,
        context: &mut OptimizeModelContext,
        lp: *mut HighsLp,
        description: &str,
        time: &mut f64,
    ) -> HighsStatus {
        let lp_state = &context.lp_state;
        *time = -self.timer_.read(self.timer_.solve_clock);
        let mut saved = None;
        if lp_state.possibly_use_log_dev_level_2 {
            saved = Some((self.options_.log_dev_level, self.options_.output_flag));
            self.options_.log_dev_level = lp_state.use_log_dev_level;
            self.options_.output_flag = lp_state.use_output_flag;
        }
        self.timer_.start(self.timer_.solve_clock);
        // SAFETY: lp points at model_.lp_ or presolve_'s reduced LP
        let call_status = self.call_solve_lp(unsafe { &mut *lp }, description);
        self.timer_.stop(self.timer_.solve_clock);
        if let Some((log_dev_level, output_flag)) = saved {
            self.options_.output_flag = output_flag;
            self.options_.log_dev_level = log_dev_level;
        }
        *time += self.timer_.read(self.timer_.solve_clock);
        call_status
    }

    /// `lpPostsolve(context, presolve_, presolve_status, incumbent_lp)`
    pub fn lp_postsolve(&mut self, context: &mut OptimizeModelContext, presolve_status: HighsPresolveStatus) -> bool {
        debug_assert!(matches!(
            presolve_status,
            HighsPresolveStatus::kNotPresolved
                | HighsPresolveStatus::kNotReduced
                | HighsPresolveStatus::kReduced
                | HighsPresolveStatus::kReducedToEmpty
        ));
        if !context.lp_state.may_require_basis_postsolve {
            self.invalidate_basis();
        }
        let have_optimal_reduced_solution = presolve_status == HighsPresolveStatus::kReducedToEmpty
            || (presolve_status == HighsPresolveStatus::kReduced && self.model_status_ == HighsModelStatus::kOptimal);
        let have_unknown_reduced_solution =
            presolve_status == HighsPresolveStatus::kReduced && self.model_status_ == HighsModelStatus::kUnknown;
        context.lp_state.presolved_lp_pdlp_iteration_count = self.info_.pdlp_iteration_count;
        if have_optimal_reduced_solution || have_unknown_reduced_solution {
            if have_unknown_reduced_solution {
                highs_log_user(
                    &self.options_.log_options,
                    HighsLogType::kWarning,
                    "Running postsolve on non-optimal solution of reduced LP\n\n",
                );
            }
            self.presolve_.data_.recovered_solution_ = self.solution_.clone();
            self.presolve_.data_.recovered_basis_ = self.basis_.clone();

            if presolve_status == HighsPresolveStatus::kReduced {
                let reduced_lp: *const HighsLp = &self.presolve_.data_.reduced_lp_;
                self.call_lp_kkt_check(reduced_lp, "Before postsolve");
            }
            context.lp_state.postsolve_time = -self.timer_.read(self.timer_.postsolve_clock);
            self.timer_.start(self.timer_.postsolve_clock);
            let postsolve_status = self.run_postsolve();
            self.timer_.stop(self.timer_.postsolve_clock);
            context.lp_state.postsolve_time += self.timer_.read(self.timer_.postsolve_clock);
            self.presolve_.info_.postsolve_time = context.lp_state.postsolve_time;
            self.run_data_.postsolve_time = context.lp_state.postsolve_time;

            if postsolve_status == HighsPostsolveStatus::kSolutionRecovered {
                if presolve_status == HighsPresolveStatus::kReduced
                    || presolve_status == HighsPresolveStatus::kReducedToEmpty
                {
                    highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Performed postsolve\n");
                }
                self.solution_.clear();
                self.solution_ = self.presolve_.data_.recovered_solution_.clone();
                self.solution_.value_valid = true;
                if !self.basis_.valid {
                    self.solution_.dual_valid = true;
                    self.invalidate_basis();
                } else {
                    self.solution_.dual_valid = true;
                    self.basis_.valid = true;
                    self.basis_.useful = true;
                    self.basis_.col_status = self.presolve_.data_.recovered_basis_.col_status.clone();
                    self.basis_.row_status = self.presolve_.data_.recovered_basis_.row_status.clone();
                    self.basis_.debug_origin_name += ": after postsolve";
                    context.lp_state.postsolve_recovered_basis = true;
                }
            } else {
                self.ekk_instance_.clear();
                highs_log_user(
                    &self.options_.log_options,
                    HighsLogType::kError,
                    &format!(
                        "Postsolve return status: {}\n",
                        crate::lp_data::highs_model_utils::util_postsolve_status_to_string(postsolve_status)
                    ),
                );
                self.set_highs_model_status_and_clear_solution_and_basis(HighsModelStatus::kPostsolveError);
                context.status = HighsStatus::kError;
                return true;
            }
        } else {
            self.run_data_.postsolve_time = 0.0;
        }
        false
    }

    /// `lpCleanupOriginal(context, incumbent_lp)`. The PDLP clean-up is
    /// switched off in the C++ (consider_pdlp_cleanup = false), so it is
    /// not ported
    pub fn lp_cleanup_original(&mut self, context: &mut OptimizeModelContext) -> bool {
        if context.lp_state.postsolve_recovered_basis {
            // KKT check on what's returned from postsolve
            if crate::lp_data::highs_solution_debug::debug_highs_solution(
                "After returning from postsolve",
                &self.options_,
                &self.model_.lp_,
                &self.model_.hessian_,
                &self.solution_,
                &self.basis_,
                HighsModelStatus::kNotset,
                &self.info_,
                false,
            ) == HighsDebugStatus::kLogicalError
            {
                context.status = HighsStatus::kError;
                return true;
            }
            // Force the use of simplex to clean up
            let saved_solver = std::mem::replace(&mut self.options_.solver, kSimplexString.to_string());
            let saved_simplex_strategy = std::mem::replace(&mut self.options_.simplex_strategy, crate::simplex::simplex_const::kSimplexStrategyChoose);
            let saved_min_concurrency = std::mem::replace(&mut self.options_.simplex_min_concurrency, 1);
            let saved_max_concurrency = std::mem::replace(&mut self.options_.simplex_max_concurrency, 1);
            let saved_factor_pivot_threshold = if context.lp_state.factor_pivot_threshold > 0.0 {
                Some(std::mem::replace(
                    &mut self.options_.factor_pivot_threshold,
                    context.lp_state.factor_pivot_threshold,
                ))
            } else {
                None
            };
            crate::lp_data::highs_solution::refine_basis(&self.model_.lp_, &self.solution_, &mut self.basis_);
            self.ekk_instance_.invalidate();
            self.ekk_instance_.lp_name_ = "Postsolve LP".to_string();
            context.lp_state.postsolve_iteration_count = -self.info_.simplex_iteration_count;
            let incumbent_lp: *mut HighsLp = &mut self.model_.lp_;
            let mut time = context.lp_state.solve_original_lp_time;
            let call_status = self.lp_timed_solve(
                context,
                incumbent_lp,
                "Solving the original LP from the solution after postsolve",
                &mut time,
            );
            context.lp_state.solve_original_lp_time = time;
            self.run_data_.postsolve_time += time;
            context.lp_state.postsolve_iteration_count += self.info_.simplex_iteration_count;
            context.status = HighsStatus::kOk;
            context.status =
                interpret_call_status(&self.options_.log_options, call_status, context.status, "callSolveLp");
            // Recover the options, most recent first
            if let Some(v) = saved_factor_pivot_threshold {
                self.options_.factor_pivot_threshold = v;
            }
            self.options_.simplex_max_concurrency = saved_max_concurrency;
            self.options_.simplex_min_concurrency = saved_min_concurrency;
            self.options_.simplex_strategy = saved_simplex_strategy;
            self.options_.solver = saved_solver;
            if context.status == HighsStatus::kError {
                return true;
            }
            self.run_data_.num_simplex_iterations_after_postsolve = context.lp_state.postsolve_iteration_count;
            if context.lp_state.postsolve_iteration_count > 0 {
                highs_log_user(
                    &self.options_.log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "Required {} simplex iterations after postsolve\n",
                        context.lp_state.postsolve_iteration_count
                    ),
                );
            }
        }
        false
    }

    pub fn lp_finish(&mut self, context: &mut OptimizeModelContext, lp: *const HighsLp) {
        if !context.lp_state.no_incumbent_lp_solution_or_basis {
            self.call_lp_kkt_check(lp, "");
            self.info_.valid = true;
        }
        self.lp_report_times(&context.lp_state);
        context.status = crate::lp_data::highs_model_utils::highs_status_from_highs_model_status(self.model_status_);
    }

    pub fn lp_report_times(&self, lp_state: &LpState) {
        use crate::lp_data::highs_solution::fg;
        let solve_time = self.timer_.read(0) - lp_state.initial_time;
        let log_options = &self.options_.log_options;
        let dev = |s: String| highs_log_dev(log_options, HighsLogType::kInfo, &s);
        let f82 = |v: f64| format!("{:8.2}", v);
        if lp_state.postsolve_iteration_count < 0 {
            dev("Postsolve  : \n".to_string());
        } else {
            dev(format!("Postsolve  : {}\n", lp_state.postsolve_iteration_count));
        }
        if solve_time > 0.0 {
            dev(format!("Time           : {}\n", f82(solve_time)));
        }
        if lp_state.presolve_time > 0.0 {
            dev(format!("Time Pre       : {}\n", f82(lp_state.presolve_time)));
        }
        if lp_state.solve_presolved_lp_time > 0.0 {
            dev(format!("Time PreLP     : {}\n", f82(lp_state.solve_presolved_lp_time)));
        }
        if lp_state.solve_original_lp_time > 0.0 {
            dev(format!("Time OriginalLP: {}\n", f82(lp_state.solve_original_lp_time)));
        }
        if solve_time > 0.0 {
            dev(format!("For LP {:>16}", self.model_.lp_.model_name_));
            let mut sum_time = 0.0;
            let mut part = |t: f64, name: &str| {
                if t > 0.0 {
                    sum_time += t;
                    let pct = ((100.0 * t) / solve_time) as HighsInt;
                    dev(format!("    : {} {} ({:>3}%)", name, f82(t), pct));
                }
            };
            part(lp_state.presolve_time, "Presolve");
            part(lp_state.solve_presolved_lp_time, "Solve presolved LP");
            part(lp_state.postsolve_time, "Postsolve");
            part(lp_state.solve_original_lp_time, "Solve original LP");
            dev("\n".to_string());
            let rlv_time_difference = (sum_time - solve_time).abs() / solve_time;
            if rlv_time_difference > 0.1 {
                dev(format!(
                    "Strange: Solve time = {}; Sum times = {}: relative difference = {}\n",
                    c_format_g(solve_time, 6),
                    c_format_g(sum_time, 6),
                    c_format_g(rlv_time_difference, 6)
                ));
            }
        }
        let _ = fg;
    }

    /// `runPresolve(presolve_, lp, force_lp_presolve, force_presolve)`
    pub fn run_presolve(&mut self, lp: *mut HighsLp, force_lp_presolve: bool, force_presolve: bool) -> HighsPresolveStatus {
        // SAFETY: lp is not presolve_'s reduced LP (asserted below)
        let lp = unsafe { &mut *lp };
        debug_assert!(!std::ptr::eq(lp, &self.presolve_.data_.reduced_lp_));
        self.presolve_.clear();
        if self.options_.presolve == kHighsOffString && !force_presolve {
            return HighsPresolveStatus::kNotPresolved;
        }
        if lp.is_empty() {
            debug_assert!(false);
            return HighsPresolveStatus::kNotReduced;
        }
        lp.ensure_colwise();
        if lp.is_empty() {
            return HighsPresolveStatus::kNullError;
        }
        if !self.timer_.running(0) {
            self.timer_.start(0);
        }
        let start_presolve = self.timer_.read(0);
        if self.options_.time_limit > 0.0 && self.options_.time_limit < kHighsInf {
            let left = self.options_.time_limit - start_presolve;
            if left <= 0.0 {
                highs_log_dev(
                    &self.options_.log_options,
                    HighsLogType::kError,
                    "Time limit reached while reading in matrix\n",
                );
                return HighsPresolveStatus::kTimeout;
            }
            highs_log_dev(
                &self.options_.log_options,
                HighsLogType::kVerbose,
                &format!(
                    "Time limit set: reading matrix took {}, presolve time left: {}\n",
                    c_format_g(start_presolve, 2),
                    c_format_g(left, 2)
                ),
            );
        }
        let presolve_return_status;
        if lp.is_mip() && !force_lp_presolve {
            // Use presolve for MIP
            //
            // Presolved model is extracted now since it's part of solver,
            // which is lost on return. (Ported by mip-cuts in api's file by
            // agreement.)
            let mut solver = crate::mip::highs_mip_solver::HighsMipSolver::new(
                &mut self.callback_,
                &self.options_,
                lp,
                &self.solution_,
                false,
                0,
            );
            solver.set_profiling(self.profiling_);
            // Start the MIP solver's timer so that timeout in presolve can be
            // identified
            solver.timer_.start(0);
            // Only place that HighsMipSolver::runMipPresolve is called
            solver.run_mip_presolve(self.options_.presolve_reduction_limit);
            presolve_return_status = solver.get_presolve_status();
            // Assign values to data members of presolve
            self.presolve_.data_.reduced_lp_ = solver.get_presolved_model().clone();
            self.presolve_.data_.post_solve_stack = solver.get_postsolve_stack();
            self.presolve_.presolve_status_ = presolve_return_status;
        } else {
            self.presolve_.init(lp, &mut self.timer_, false);
            self.presolve_.options_ = &self.options_;
            if self.options_.time_limit > 0.0 && self.options_.time_limit < kHighsInf {
                let current = self.timer_.read(0);
                let time_init = current - start_presolve;
                let left = self.options_.time_limit - time_init;
                if left <= 0.0 {
                    highs_log_dev(
                        &self.options_.log_options,
                        HighsLogType::kError,
                        "Time limit reached while copying matrix into presolve.\n",
                    );
                    return HighsPresolveStatus::kTimeout;
                }
                highs_log_dev(
                    &self.options_.log_options,
                    HighsLogType::kVerbose,
                    &format!(
                        "Time limit set: copying matrix took {}, presolve time left: {}\n",
                        c_format_g(time_init, 2),
                        c_format_g(left, 2)
                    ),
                );
            }
            presolve_return_status = self.presolve_.run();
            crate::lp_data::highs_lp_utils::report_presolve_reductions(
                &self.options_.log_options,
                presolve_return_status,
                lp,
                &self.presolve_.data_.reduced_lp_,
            );
        }
        highs_log_dev(
            &self.options_.log_options,
            HighsLogType::kVerbose,
            &format!("presolve_.run() returns status: {}\n", self.presolve_status_to_string(presolve_return_status)),
        );
        debug_assert!(presolve_return_status == self.presolve_.presolve_status_);
        self.presolve_log_ = self.presolve_.data_.presolve_log_.clone();
        match self.presolve_.presolve_status_ {
            HighsPresolveStatus::kReduced => {
                let reduced_lp = &mut self.presolve_.data_.reduced_lp_;
                self.presolve_.info_.n_cols_removed = lp.num_col_ - reduced_lp.num_col_;
                self.presolve_.info_.n_rows_removed = lp.num_row_ - reduced_lp.num_row_;
                self.presolve_.info_.n_nnz_removed = lp.num_nz() - reduced_lp.num_nz();
                reduced_lp.clear_scale();
                debug_assert!(reduced_lp.legal_dimensions("RunPresolve: reduced_lp", &self.options_.log_options));
            }
            HighsPresolveStatus::kReducedToEmpty => {
                self.presolve_.info_.n_cols_removed = lp.num_col_;
                self.presolve_.info_.n_rows_removed = lp.num_row_;
                self.presolve_.info_.n_nnz_removed = lp.num_nz();
            }
            _ => {}
        }
        if !lp.is_mip() {
            self.presolve_.data_.reduced_lp_.integrality_.clear();
        }
        presolve_return_status
    }

    /// `runPostsolve(presolve_, model_.lp_)`
    pub fn run_postsolve(&mut self) -> HighsPostsolveStatus {
        let presolve = &mut self.presolve_;
        let lp = &self.model_.lp_;
        let have_primal_solution = presolve.data_.recovered_solution_.value_valid;
        if !have_primal_solution {
            return HighsPostsolveStatus::kNoPrimalSolutionError;
        }
        let have_dual_solution = presolve.data_.recovered_solution_.dual_valid;
        let report_3040_col: HighsInt = -578;
        let have_basis = presolve.data_.recovered_basis_.valid;
        presolve.data_.post_solve_stack.undo(
            &self.options_,
            &mut presolve.data_.recovered_solution_,
            &mut presolve.data_.recovered_basis_,
            0,
            report_3040_col,
            false,
        );
        if have_basis && !crate::lp_data::highs_solution::is_basis_consistent(lp, &presolve.data_.recovered_basis_) {
            highs_log_user(
                &self.options_.log_options,
                HighsLogType::kError,
                "Highs::runPostsolve: Error in basis after postsolve\n",
            );
            return HighsPostsolveStatus::kBasisError;
        }
        debug_assert!(lp.a_matrix_.is_colwise());
        crate::lp_data::highs_lp_utils::calculate_row_values_quad_solution(lp, &mut presolve.data_.recovered_solution_, -1);
        if have_dual_solution && lp.sense_ == ObjSense::kMaximize {
            for i_col in 0..lp.num_col_ as usize {
                presolve.data_.recovered_solution_.col_dual[i_col] *= -1.0;
            }
            for i_row in 0..lp.num_row_ as usize {
                presolve.data_.recovered_solution_.row_dual[i_row] *= -1.0;
            }
        }
        let postsolve_status = HighsPostsolveStatus::kSolutionRecovered;
        presolve.postsolve_status_ = postsolve_status;
        postsolve_status
    }

    pub fn call_solve_lp(&mut self, lp: &mut HighsLp, message: &str) -> HighsStatus {
        debug_assert!(lp.a_matrix_.is_colwise());
        // The C++ constructor sets callback_(this); a Rust Highs may have
        // moved since it was built
        let this: *mut Highs = self;
        self.callback_.highs = this;
        self.callback_.data_out.highs = this;
        self.callback_.data_in.highs = this;
        let mut solver_object = crate::lp_data::highs_lp_solver_object::HighsLpSolverObject::new(
            lp,
            &mut self.basis_,
            &mut self.solution_,
            &mut self.info_,
            &mut self.ekk_instance_,
            &mut self.callback_,
            &mut self.options_,
            &mut self.timer_,
        );
        solver_object.set_profiling(self.profiling_);
        let return_status = crate::lp_data::highs_solve::solve_lp(&mut solver_object, message);
        self.model_status_ = solver_object.model_status_;
        return_status
    }

    /// `callSolveMip(model_.lp_, message)`
    pub fn call_solve_mip(&mut self, message: &str) -> HighsStatus {
        // Need to call invalidateSolverData(), so save any valid
        // previous solution
        let mut previous_solution = HighsSolution::default();
        if self.solution_.value_valid {
            previous_solution.value_valid = true;
            previous_solution.col_value = std::mem::take(&mut self.solution_.col_value);
            previous_solution.row_value = std::mem::take(&mut self.solution_.row_value);
        }
        self.invalidate_solver_data();
        if previous_solution.value_valid {
            self.solution_.value_valid = true;
            self.solution_.col_value = std::mem::take(&mut previous_solution.col_value);
            self.solution_.row_value = std::mem::take(&mut previous_solution.row_value);
        }
        debug_assert!(self.model_.lp_.a_matrix_.is_colwise());
        let this: *mut Highs = self;
        self.callback_.highs = this;
        self.callback_.data_out.highs = this;
        self.callback_.data_in.highs = this;
        let mut solver_object = crate::lp_data::highs_mip_solver_object::HighsMipSolverObject::new(
            &mut self.model_.lp_,
            &mut self.solution_,
            &mut self.saved_objective_and_solution_,
            &mut self.info_,
            &mut self.callback_,
            &mut self.options_,
            &mut self.timer_,
        );
        solver_object.set_profiling(self.profiling_);
        let return_status = crate::lp_data::highs_solve::solve_mip(&mut solver_object, message);
        self.model_status_ = solver_object.model_status_;
        return_status
    }

    pub fn call_solve_qp(&mut self, message: &str) -> HighsStatus {
        debug_assert!(self.model_.lp_.a_matrix_.is_colwise());
        let mut solver_object = crate::lp_data::highs_qp_solver_object::HighsQpSolverObject::new(
            &mut self.model_, &mut self.basis_, &mut self.solution_, &mut self.info_,
            &mut self.callback_, &mut self.options_, &mut self.timer_,
        );
        solver_object.set_profiling(self.profiling_);
        let status = crate::lp_data::highs_solve::solve_qp(&mut solver_object, message);
        self.model_status_ = solver_object.model_status_;
        status
    }

    pub fn complete_solution_from_discrete_assignment(&mut self) -> HighsStatus {
        use crate::lp_data::highs_lp_utils::{assess_col_primal_solution, assess_lp_primal_solution};
        debug_assert!(self.model_.is_mip() && self.solution_.value_valid);
        let lp = &mut self.model_.lp_;
        if !self.solution_.has_undefined() {
            let (mut valid, mut integral, mut feasible) = (false, false, false);
            let status = assess_lp_primal_solution(
                "", &self.options_, lp, &self.solution_, &mut valid, &mut integral, &mut feasible,
            );
            if status == HighsStatus::kError { return status; }
            debug_assert!(valid);
            if feasible { return HighsStatus::kOk; }
        }
        let lower = lp.col_lower_.clone();
        let upper = lp.col_upper_.clone();
        let integrality = lp.integrality_.clone();
        let (mut fixed, mut unfixed) = (0, 0);
        for i in 0..lp.num_col_ as usize {
            let primal = self.solution_.col_value[i];
            self.solution_.col_value[i] = lower[i];
            if integrality[i] == HighsVarType::kContinuous { continue; }
            if primal == kHighsUndefined {
                unfixed += 1;
                continue;
            }
            let (mut bound, mut integer) = (0.0, 0.0);
            assess_col_primal_solution(true, &self.options_, primal, lower[i], upper[i], integrality[i], &mut bound, &mut integer);
            let tol = self.options_.mip_feasibility_tolerance;
            if integer > tol || bound > tol {
                unfixed += 1;
            } else {
                fixed += 1;
                lp.col_lower_[i] = primal;
                lp.col_upper_[i] = primal;
                lp.integrality_[i] = HighsVarType::kContinuous;
            }
        }
        debug_assert!(!self.solution_.has_undefined());
        let discrete = fixed + unfixed;
        let continuous = lp.num_col_ - discrete;
        let call_run = unfixed != 0 || continuous != 0;
        let log = &self.options_.log_options;
        if !call_run {
            highs_log_user(log, HighsLogType::kInfo, "No continuous variables, so user-supplied values of discrete variables cannot yield feasible solution\n");
        } else if unfixed == 0 {
            lp.integrality_.clear();
            highs_log_user(log, HighsLogType::kInfo, "Attempting to find feasible solution by solving LP for user-supplied values of discrete variables\n");
        } else if 10 * fixed < discrete {
            highs_log_user(log, HighsLogType::kWarning, &format!("User-supplied values fix only {fixed} / {discrete} discrete variables, so attempt to complete a feasible solution may be expensive\n"));
        } else {
            highs_log_user(log, HighsLogType::kInfo, &format!("Attempting to find feasible solution by solving MIP for user-supplied values of {fixed} / {discrete} discrete variables\n"));
        }
        self.solution_.clear();
        let mut status = HighsStatus::kOk;
        if call_run {
            let max_nodes = self.options_.mip_max_nodes;
            self.options_.mip_max_nodes = self.options_.mip_max_start_nodes;
            self.basis_.clear();
            status = self.optimize_model();
            if !self.profiling_.is_null() { self.reset_profiling(); }
            self.options_.mip_max_nodes = max_nodes;
        }
        self.model_.lp_.col_lower_ = lower;
        self.model_.lp_.col_upper_ = upper;
        self.model_.lp_.integrality_ = integrality;
        if status == HighsStatus::kError {
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                           "Highs::optimizeModel() error trying to find feasible solution\n");
            return status;
        }
        HighsStatus::kOk
    }

    pub fn multiobjective_solve(&mut self) -> HighsStatus {
        use HighsStatus::{kError, kOk, kWarning};
        let count = self.multi_linear_objective_.len();
        debug_assert!(count > 0);
        let n = self.model_.lp_.num_col_ as usize;
        for (i, objective) in self.multi_linear_objective_.iter().enumerate() {
            if objective.coefficients.len() != n {
                highs_log_user(&self.options_.log_options, HighsLogType::kError,
                    &format!("Multiple linear objective coefficient vector {i} has size incompatible with model\n"));
                return kError;
            }
        }
        let mode = if self.options_.blend_multi_objectives {
            "blending objectives by weight"
        } else {
            "using lexicographic optimization by priority"
        };
        highs_log_user(&self.options_.log_options, HighsLogType::kInfo,
            &format!("Solving with {count} multiple linear objectives, {mode}\n"));
        self.clear_solver_dual_data();
        if self.options_.blend_multi_objectives {
            let lp = &mut self.model_.lp_;
            lp.offset_ = 0.0;
            lp.col_cost_ = vec![0.0; n];
            for objective in &self.multi_linear_objective_ {
                lp.offset_ += objective.weight * objective.offset;
                for (cost, &coefficient) in lp.col_cost_.iter_mut().zip(&objective.coefficients) {
                    *cost += objective.weight * coefficient;
                }
            }
            lp.sense_ = ObjSense::kMinimize;
            lp.has_infinite_cost_ = lp.has_infinite_cost(self.options_.infinite_cost);
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, "Solving with blended objective\n");
            return self.optimize_model();
        }
        if self.model_.is_qp() && count > 1 {
            highs_log_user(&self.options_.log_options, HighsLogType::kError,
                "Cannot perform non-trivial lexicographic optimization for QP\n");
            return kError;
        }
        if self.has_repeated_linear_objective_priorities(None) {
            return kError;
        }
        let mut order: Vec<_> = self.multi_linear_objective_.iter().enumerate().map(|(i, o)| (o.priority, i)).collect();
        crate::util::std_algo::sort_by(&mut order, |a, b| a.0 > b.0);
        let original_rows = self.model_.lp_.num_row_;
        let mut index = Vec::with_capacity(n);
        let mut value = Vec::with_capacity(n);
        let mut solution = HighsSolution::default();
        for (position, (priority, i)) in order.into_iter().enumerate() {
            let objective = &self.multi_linear_objective_[i];
            let lp = &mut self.model_.lp_;
            lp.offset_ = objective.offset;
            lp.col_cost_.clone_from(&objective.coefficients);
            lp.has_infinite_cost_ = lp.has_infinite_cost(self.options_.infinite_cost);
            lp.sense_ = if objective.weight > 0.0 { ObjSense::kMinimize } else { ObjSense::kMaximize };
            if lp.is_mip() && solution.value_valid {
                if self.set_solution(&solution) == kError {
                    highs_log_user(&self.options_.log_options, HighsLogType::kError,
                        "Failure to use one MIP to provide an integer feasible solution of the next\n");
                    return self.return_from_lexicographic_optimization(kError, original_rows);
                }
                let (mut valid, mut integral, mut feasible) = (false, false, false);
                self.assess_primal_solution(&mut valid, &mut integral, &mut feasible);
                if !valid || !integral || !feasible {
                    highs_log_user(&self.options_.log_options, HighsLogType::kWarning,
                        &format!("Failure to use one MIP to provide an integer feasible solution of the next: status is valid = {valid}, integral = {integral}, feasible = {feasible}\n"));
                }
            }
            highs_log_user(&self.options_.log_options, HighsLogType::kInfo, &format!("Solving with objective {i}\n"));
            if self.optimize_model() == kError {
                return self.return_from_lexicographic_optimization(kError, original_rows);
            }
            if self.model_status_ != HighsModelStatus::kOptimal {
                highs_log_user(&self.options_.log_options, HighsLogType::kWarning,
                    &format!("After priority {priority} solve, model status is {}\n", self.model_status_to_string(self.model_status_)));
                return self.return_from_lexicographic_optimization(kWarning, original_rows);
            }
            if position + 1 == count {
                break;
            }
            let lp = &self.model_.lp_;
            if lp.is_mip() {
                solution.col_value.clone_from(&self.solution_.col_value);
                solution.value_valid = true;
            }
            index.clear();
            value.clear();
            for (j, &cost) in lp.col_cost_.iter().enumerate() {
                if cost != 0.0 {
                    index.push(j as HighsInt);
                    value.push(cost);
                }
            }
            let objective = self.info_.objective_function_value;
            let abs = self.multi_linear_objective_[i].abs_tolerance;
            let rel = self.multi_linear_objective_[i].rel_tolerance;
            let (mut lower, mut upper) = (-kHighsInf, kHighsInf);
            if lp.sense_ == ObjSense::kMinimize {
                if abs >= 0.0 {
                    upper = objective + abs;
                }
                if rel >= 0.0 {
                    upper = (objective * if objective >= 0.0 { 1.0 + rel } else { 1.0 - rel }).min(upper);
                }
                upper -= lp.offset_;
            } else {
                if abs >= 0.0 {
                    lower = objective - abs;
                }
                if rel >= 0.0 {
                    lower = (objective * if objective >= 0.0 { 1.0 - rel } else { 1.0 + rel }).max(lower);
                }
                lower -= lp.offset_;
            }
            if lower == -kHighsInf && upper == kHighsInf {
                highs_log_user(&self.options_.log_options, HighsLogType::kWarning,
                    &format!("After priority {priority} solve, no objective constraint due to absolute tolerance being {abs} < 0, and relative tolerance being {rel} < 0\n"));
            }
            let status = self.add_row(lower, upper, index.len() as HighsInt, &index, &value);
            debug_assert_eq!(status, kOk);
        }
        self.return_from_lexicographic_optimization(kOk, original_rows)
    }

    fn return_from_lexicographic_optimization(&mut self, status: HighsStatus, original_rows: HighsInt) -> HighsStatus {
        if self.multi_linear_objective_.len() > 1 {
            // Row deletion invalidates solver data. Keep the last primal result but no dual certificate.
            let model_status = self.model_status_;
            let info = self.info_.clone();
            self.delete_rows_by_range(original_rows, self.model_.lp_.num_row_ - 1);
            self.model_status_ = model_status;
            self.info_ = info;
            self.info_.objective_function_value = 0.0;
            self.info_.basis_validity = kBasisValidityInvalid;
            self.info_.invalidate_dual_kkt();
            self.solution_.value_valid = true;
            self.model_.lp_.col_cost_.fill(0.0);
            self.model_.lp_.has_infinite_cost_ = false;
        }
        status
    }

    pub fn return_from_optimize_model(&mut self, context: &mut OptimizeModelContext) -> HighsStatus {
        use crate::lp_data::highs_solution_debug::*;
        let run_return_status = context.status;
        let mut return_status =
            crate::lp_data::highs_model_utils::highs_status_from_highs_model_status(self.model_status_);
        if return_status != run_return_status {
            highs_log_dev(
                &self.options_.log_options,
                HighsLogType::kError,
                &format!(
                    "Highs::returnFromOptimizeModel: run_return_status = {} != {} = return_status = highsStatusFromHighsModelStatus(model_status_ = {})\n",
                    run_return_status as i32,
                    return_status as i32,
                    self.model_status_to_string(self.model_status_)
                ),
            );
        }
        debug_assert!(return_status == run_return_status);
        match self.model_status_ {
            HighsModelStatus::kNotset
            | HighsModelStatus::kLoadError
            | HighsModelStatus::kModelError
            | HighsModelStatus::kPresolveError
            | HighsModelStatus::kSolveError
            | HighsModelStatus::kPostsolveError
            | HighsModelStatus::kMemoryLimit
            | HighsModelStatus::kModelEmpty => {
                self.invalidate_info();
                self.invalidate_run_data();
                self.invalidate_solution();
                self.invalidate_basis();
            }
            HighsModelStatus::kUnboundedOrInfeasible => {
                if !(self.options_.allow_unbounded_or_infeasible
                    || (use_ipm(&self.options_.solver) && self.options_.run_crossover == kHighsOnString)
                    || self.options_.solver == kPdlpString
                    || self.model_.is_mip())
                {
                    highs_log_user(
                        &self.options_.log_options,
                        HighsLogType::kError,
                        "returnFromHighs: HighsModelStatus::kUnboundedOrInfeasible is not permitted\n",
                    );
                    debug_assert!(self.options_.allow_unbounded_or_infeasible);
                    return_status = HighsStatus::kError;
                }
            }
            _ => {}
        }
        let have_primal_solution = self.solution_.value_valid;
        let have_dual_solution = self.solution_.dual_valid;
        debug_assert!(have_primal_solution || !have_dual_solution);
        let have_basis = self.basis_.valid;
        if have_primal_solution
            && debug_primal_solution_right_size(&self.options_, &self.model_.lp_, &self.solution_)
                == HighsDebugStatus::kLogicalError
        {
            return_status = HighsStatus::kError;
        }
        if have_dual_solution
            && debug_dual_solution_right_size(&self.options_, &self.model_.lp_, &self.solution_)
                == HighsDebugStatus::kLogicalError
        {
            return_status = HighsStatus::kError;
        }
        if have_basis
            && debug_basis_right_size(&self.options_, &self.model_.lp_, &self.basis_) == HighsDebugStatus::kLogicalError
        {
            return_status = HighsStatus::kError;
        }
        if have_primal_solution
            && debug_highs_solution(
                "Return from optimizeModel()",
                &self.options_,
                &self.model_.lp_,
                &self.model_.hessian_,
                &self.solution_,
                &self.basis_,
                self.model_status_,
                &self.info_,
                true,
            ) == HighsDebugStatus::kLogicalError
        {
            return_status = HighsStatus::kError;
        }
        if crate::lp_data::highs_info_debug::debug_info(
            &self.options_,
            &self.model_.lp_,
            &self.basis_,
            &self.solution_,
            &self.info_,
            self.model_status_,
        ) == HighsDebugStatus::kLogicalError
        {
            return_status = HighsStatus::kError;
        }
        self.optimize_model_running_ = false;
        self.optimize_model_undo_mods(context, &mut return_status);
        let solved_as_mip = self.model_.is_mip() && !self.options_.solve_relaxation;
        if !solved_as_mip {
            self.report_solved_lp_qp_stats();
        }
        self.return_from_highs(return_status)
    }

    pub fn report_solved_lp_qp_stats(&self) {
        if !self.options_.output_flag {
            return;
        }
        let log_options = &self.options_.log_options;
        let info = |s: String| highs_log_user(log_options, HighsLogType::kInfo, &s);
        if !self.model_.lp_.model_name_.is_empty() {
            info(format!("Model name          : {}\n", self.model_.lp_.model_name_));
        }
        info(format!("Model status        : {}\n", self.model_status_to_string(self.model_status_)));
        let e = |v: f64| crate::lp_data::highs_solution::fe(v, 17, 10);
        if self.info_.valid {
            if self.info_.simplex_iteration_count != 0 {
                info(format!("Simplex   iterations: {}\n", self.info_.simplex_iteration_count));
            }
            if self.info_.ipm_iteration_count != 0 {
                info(format!("IPM       iterations: {}\n", self.info_.ipm_iteration_count));
            }
            if self.info_.crossover_iteration_count != 0 {
                info(format!("Crossover iterations: {}\n", self.info_.crossover_iteration_count));
            }
            if self.info_.pdlp_iteration_count != 0 {
                info(format!("PDLP      iterations: {}\n", self.info_.pdlp_iteration_count));
            }
            if self.info_.qp_iteration_count != 0 {
                info(format!("QP ASM    iterations: {}\n", self.info_.qp_iteration_count));
            }
            info(format!("Objective value     : {}\n", e(self.info_.objective_function_value)));
        }
        if self.solution_.dual_valid && self.info_.primal_dual_objective_error < kHighsInf {
            info(format!("P-D objective error : {}\n", e(self.info_.primal_dual_objective_error)));
        }
        if !self.options_.timeless_log {
            let run_time = self.timer_.read(0);
            info(format!("HiGHS run time      : {:13.2}\n", run_time));
        }
    }
}

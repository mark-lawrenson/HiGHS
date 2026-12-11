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
        // iis_.valid_ / iis_.strategy_ / iis_.clear() once api-checks pushes HighsIis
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
        todo!()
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
        todo!()
    }

    pub fn pass_hessian(&mut self, hessian: impl Into<HighsHessian>) -> HighsStatus {
        todo!()
    }

    /// `passHessian(dim, num_nz, format, start, index, value)` (the C API's `Highs_passHessian`).
    pub fn pass_hessian_arrays(&mut self, dim: HighsInt, num_nz: HighsInt, format: HighsInt, start: &[HighsInt], index: &[HighsInt], value: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn pass_hessian_oracle(
        &mut self,
        dim: HighsInt,
        oracle_call: Option<HighsHessianFunctionType>,
        oracle_data: *mut c_void,
        c_oracle_call: Option<HighsCHessianFunctionType>,
    ) -> HighsStatus {
        todo!()
    }

    pub fn set_callback(&mut self, user_callback: HighsCallbackFunctionType, user_callback_data: *mut c_void) -> HighsStatus {
        todo!()
    }

    pub fn set_c_callback(&mut self, c_callback: HighsCCallbackType, user_callback_data: *mut c_void) -> HighsStatus {
        todo!()
    }

    /// Deprecated
    pub fn set_log_callback(&mut self, user_log_callback: HighsUserLogCallback, user_log_callback_data: *mut c_void) -> HighsStatus {
        todo!()
    }

    /// Deprecated: `setHighsOptionValue` for every value type.
    pub fn set_highs_option_value(&mut self, option: &str, value: impl Into<OptionValue>) -> HighsStatus {
        todo!()
    }

    /// Deprecated: `getHighsOptionValue` for every value type.
    pub fn get_highs_option_value<T: OptionValueOut>(&self, option: &str, value: &mut T) -> HighsStatus {
        todo!()
    }

    /// Deprecated: `getHighsInfoValue` for HighsInt and double.
    pub fn get_highs_info_value<T: InfoValueOut>(&self, info: &str, value: &mut T) -> HighsStatus {
        todo!()
    }

    pub fn version(&self) -> String {
        todo!()
    }

    pub fn version_major(&self) -> HighsInt {
        todo!()
    }

    pub fn version_minor(&self) -> HighsInt {
        todo!()
    }

    pub fn version_patch(&self) -> HighsInt {
        todo!()
    }

    pub fn githash(&self) -> String {
        todo!()
    }

    pub fn get_third_party_notice(&self) -> String {
        todo!()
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
        todo!()
    }

    pub fn check_hessian_oracle(&self, exit_on_first_error: bool) -> HighsStatus {
        todo!()
    }

    pub fn pass_linear_objectives(&mut self, num_linear_objective: HighsInt, linear_objective: &HighsLinearObjective) -> HighsStatus {
        todo!()
    }

    pub fn add_linear_objective(&mut self, linear_objective: &HighsLinearObjective, i_obj: HighsInt) -> HighsStatus {
        todo!()
    }

    pub fn get_num_linear_objectives(&self) -> HighsInt {
        todo!()
    }

    pub fn get_linear_objective(&self, idx: HighsInt) -> &HighsLinearObjective {
        todo!()
    }

    pub fn clear_linear_objectives(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn pass_col_name(&mut self, col: HighsInt, name: &str) -> HighsStatus {
        todo!()
    }

    pub fn pass_row_name(&mut self, row: HighsInt, name: &str) -> HighsStatus {
        todo!()
    }

    pub fn pass_model_name(&mut self, name: &str) -> HighsStatus {
        todo!()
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
        todo!()
    }

    pub fn presolve(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn run(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn postsolve(&mut self, solution: &HighsSolution) -> HighsStatus {
        todo!()
    }

    pub fn postsolve_with_basis(&mut self, solution: &HighsSolution, basis: &HighsBasis) -> HighsStatus {
        todo!()
    }

    pub fn write_solution(&mut self, filename: &str, style: HighsInt) -> HighsStatus {
        todo!()
    }

    pub fn read_solution(&mut self, filename: &str, style: HighsInt) -> HighsStatus {
        todo!()
    }

    pub fn assess_primal_solution(&mut self, valid: &mut bool, integral: &mut bool, feasible: &mut bool) -> HighsStatus {
        todo!()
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
        todo!()
    }

    pub fn get_infinity(&self) -> f64 {
        kHighsInf
    }

    pub fn get_sizeof_highs_int(&self) -> HighsInt {
        todo!()
    }

    pub fn get_run_time(&self) -> f64 {
        todo!()
    }

    pub fn get_standard_form_lp(&mut self, num_col: &mut HighsInt, num_row: &mut HighsInt, num_nz: &mut HighsInt, offset: &mut f64, cost: Option<&mut [f64]>, rhs: Option<&mut [f64]>, start: Option<&mut [HighsInt]>, index: Option<&mut [HighsInt]>, value: Option<&mut [f64]>) -> HighsStatus {
        todo!()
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
        todo!()
    }

    pub fn get_presolve_orig_rows_index(&self) -> &[HighsInt] {
        todo!()
    }

    pub fn get_fixed_lp(&self, lp: &mut HighsLp) -> HighsStatus {
        todo!()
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
        todo!()
    }

    pub fn zero_all_clocks(&mut self) {
        todo!()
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
        todo!()
    }

    pub fn get_dual_ray_sparse(&mut self, has_dual_ray: &mut bool, row_ep_buffer: &mut HVector) -> HighsStatus {
        todo!()
    }

    pub fn get_dual_unboundedness_direction(&mut self, has_dual_unboundedness_direction: &mut bool, dual_unboundedness_direction_value: Option<&mut [f64]>) -> HighsStatus {
        todo!()
    }

    pub fn get_primal_ray(&mut self, has_primal_ray: &mut bool, primal_ray_value: Option<&mut [f64]>) -> HighsStatus {
        todo!()
    }

    pub fn get_ranging(&mut self, ranging: &mut HighsRanging) -> HighsStatus {
        todo!()
    }

    pub fn feasibility_relaxation(&mut self, global_lower_penalty: f64, global_upper_penalty: f64, global_rhs_penalty: f64, local_lower_penalty: Option<&[f64]>, local_upper_penalty: Option<&[f64]>, local_rhs_penalty: Option<&[f64]>) -> HighsStatus {
        todo!()
    }

    pub fn get_ill_conditioning(&mut self, ill_conditioning: &mut HighsIllConditioning, constraint: bool, method: HighsInt, ill_conditioning_bound: f64) -> HighsStatus {
        todo!()
    }

    pub fn get_objective_bound_scaling(&mut self, suggested_objective_scale: &mut HighsInt, suggested_bound_scale: &mut HighsInt) -> HighsStatus {
        todo!()
    }

    pub fn get_iis(&mut self, iis: &mut HighsIis) -> HighsStatus {
        todo!()
    }

    pub fn get_objective_value(&self) -> f64 {
        self.info_.objective_function_value
    }

    pub fn get_dual_objective_value(&self, dual_objective_value: &mut f64) -> HighsStatus {
        todo!()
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
        todo!()
    }

    pub fn get_hessian_num_nz(&self) -> HighsInt {
        todo!()
    }

    pub fn get_objective_sense(&self, sense: &mut ObjSense) -> HighsStatus {
        todo!()
    }

    pub fn get_objective_offset(&self, offset: &mut f64) -> HighsStatus {
        todo!()
    }

    pub fn get_cols_by_range(&self, from_col: HighsInt, to_col: HighsInt, num_col: &mut HighsInt, cost: &mut [f64], lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        todo!()
    }

    pub fn get_cols_by_set(&self, num_set_entries: HighsInt, set: &[HighsInt], num_col: &mut HighsInt, cost: &mut [f64], lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        todo!()
    }

    pub fn get_cols_by_mask(&self, mask: &[HighsInt], num_col: &mut HighsInt, cost: &mut [f64], lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        todo!()
    }

    pub fn get_col_name(&self, col: HighsInt, name: &mut String) -> HighsStatus {
        todo!()
    }

    pub fn get_col_by_name(&mut self, name: &str, col: &mut HighsInt) -> HighsStatus {
        todo!()
    }

    pub fn get_col_integrality(&self, col: HighsInt, integrality: &mut HighsVarType) -> HighsStatus {
        todo!()
    }

    pub fn get_rows_by_range(&self, from_row: HighsInt, to_row: HighsInt, num_row: &mut HighsInt, lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        todo!()
    }

    pub fn get_rows_by_set(&self, num_set_entries: HighsInt, set: &[HighsInt], num_row: &mut HighsInt, lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        todo!()
    }

    pub fn get_rows_by_mask(&self, mask: &[HighsInt], num_row: &mut HighsInt, lower: &mut [f64], upper: &mut [f64], num_nz: &mut HighsInt, start: &mut [HighsInt], index: &mut [HighsInt], value: &mut [f64]) -> HighsStatus {
        todo!()
    }

    pub fn get_row_name(&self, row: HighsInt, name: &mut String) -> HighsStatus {
        todo!()
    }

    pub fn get_row_by_name(&mut self, name: &str, row: &mut HighsInt) -> HighsStatus {
        todo!()
    }

    pub fn get_coeff(&self, row: HighsInt, col: HighsInt, value: &mut f64) -> HighsStatus {
        todo!()
    }

    pub fn write_model(&mut self, filename: &str) -> HighsStatus {
        todo!()
    }

    pub fn write_presolved_model(&mut self, filename: &str) -> HighsStatus {
        todo!()
    }

    pub fn write_iis_model(&mut self, filename: &str) -> HighsStatus {
        todo!()
    }

    pub fn write_local_model(&mut self, model: &mut HighsModel, filename: &str) -> HighsStatus {
        todo!()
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
        todo!()
    }

    pub fn change_objective_offset(&mut self, offset: f64) -> HighsStatus {
        todo!()
    }

    pub fn change_col_integrality(&mut self, col: HighsInt, integrality: HighsVarType) -> HighsStatus {
        todo!()
    }

    pub fn change_cols_integrality_by_range(&mut self, from_col: HighsInt, to_col: HighsInt, integrality: &[HighsVarType]) -> HighsStatus {
        todo!()
    }

    pub fn change_cols_integrality_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt], integrality: &[HighsVarType]) -> HighsStatus {
        todo!()
    }

    pub fn change_cols_integrality_by_mask(&mut self, mask: &[HighsInt], integrality: &[HighsVarType]) -> HighsStatus {
        todo!()
    }

    pub fn clear_integrality(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn change_col_cost(&mut self, col: HighsInt, cost: f64) -> HighsStatus {
        todo!()
    }

    pub fn change_cols_cost_by_range(&mut self, from_col: HighsInt, to_col: HighsInt, cost: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn change_cols_cost_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt], cost: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn change_cols_cost_by_mask(&mut self, mask: &[HighsInt], cost: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn change_col_bounds(&mut self, col: HighsInt, lower: f64, upper: f64) -> HighsStatus {
        todo!()
    }

    pub fn change_cols_bounds_by_range(&mut self, from_col: HighsInt, to_col: HighsInt, lower: &[f64], upper: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn change_cols_bounds_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt], lower: &[f64], upper: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn change_cols_bounds_by_mask(&mut self, mask: &[HighsInt], lower: &[f64], upper: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn change_row_bounds(&mut self, row: HighsInt, lower: f64, upper: f64) -> HighsStatus {
        todo!()
    }

    pub fn change_rows_bounds_by_range(&mut self, from_row: HighsInt, to_row: HighsInt, lower: &[f64], upper: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn change_rows_bounds_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt], lower: &[f64], upper: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn change_rows_bounds_by_mask(&mut self, mask: &[HighsInt], lower: &[f64], upper: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn change_coeff(&mut self, row: HighsInt, col: HighsInt, value: f64) -> HighsStatus {
        todo!()
    }

    pub fn set_matrix_format(&mut self, desired_format: MatrixFormat) -> HighsStatus {
        todo!()
    }

    pub fn add_col(&mut self, cost: f64, lower: f64, upper: f64, num_new_nz: HighsInt, indices: &[HighsInt], values: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn add_cols(&mut self, num_new_col: HighsInt, cost: &[f64], lower: &[f64], upper: &[f64], num_new_nz: HighsInt, starts: &[HighsInt], indices: &[HighsInt], values: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn add_var(&mut self, lower: f64, upper: f64) -> HighsStatus {
        todo!()
    }

    pub fn add_vars(&mut self, num_new_var: HighsInt, lower: &[f64], upper: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn add_row(&mut self, lower: f64, upper: f64, num_new_nz: HighsInt, indices: &[HighsInt], values: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn add_rows(&mut self, num_new_row: HighsInt, lower: &[f64], upper: &[f64], num_new_nz: HighsInt, starts: &[HighsInt], indices: &[HighsInt], values: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn ensure_colwise(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn ensure_rowwise(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn delete_cols_by_range(&mut self, from_col: HighsInt, to_col: HighsInt) -> HighsStatus {
        todo!()
    }

    pub fn delete_cols_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt]) -> HighsStatus {
        todo!()
    }

    pub fn delete_cols_by_mask(&mut self, mask: &mut [HighsInt]) -> HighsStatus {
        todo!()
    }

    pub fn delete_vars_by_range(&mut self, from_var: HighsInt, to_var: HighsInt) -> HighsStatus {
        todo!()
    }

    pub fn delete_vars_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt]) -> HighsStatus {
        todo!()
    }

    pub fn delete_vars_by_mask(&mut self, mask: &mut [HighsInt]) -> HighsStatus {
        todo!()
    }

    pub fn delete_rows_by_range(&mut self, from_row: HighsInt, to_row: HighsInt) -> HighsStatus {
        todo!()
    }

    pub fn delete_rows_by_set(&mut self, num_set_entries: HighsInt, set: &[HighsInt]) -> HighsStatus {
        todo!()
    }

    pub fn delete_rows_by_mask(&mut self, mask: &mut [HighsInt]) -> HighsStatus {
        todo!()
    }

    pub fn scale_col(&mut self, col: HighsInt, scale_value: f64) -> HighsStatus {
        todo!()
    }

    pub fn scale_row(&mut self, row: HighsInt, scale_value: f64) -> HighsStatus {
        todo!()
    }

    pub fn set_solution(&mut self, solution: &HighsSolution) -> HighsStatus {
        todo!()
    }

    pub fn set_sparse_solution(&mut self, num_entries: HighsInt, index: &[HighsInt], value: &[f64]) -> HighsStatus {
        todo!()
    }

    pub fn start_callback(&mut self, callback_type: HighsCallbackType) -> HighsStatus {
        todo!()
    }

    pub fn stop_callback(&mut self, callback_type: HighsCallbackType) -> HighsStatus {
        todo!()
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

    pub fn set_logical_basis(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn report_profiling(&self) {
        todo!()
    }

    pub fn crossover(&mut self, user_solution: &HighsSolution) -> HighsStatus {
        todo!()
    }

    pub fn open_log_file(&mut self, log_file: &str) -> HighsStatus {
        todo!()
    }

    pub fn close_log_file(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn highs_status_to_string(&self, status: HighsStatus) -> String {
        todo!()
    }

    pub fn presolve_status_to_string(&self, presolve_status: HighsPresolveStatus) -> String {
        todo!()
    }

    pub fn model_status_to_string(&self, model_status: HighsModelStatus) -> String {
        todo!()
    }

    pub fn solution_status_to_string(&self, solution_status: HighsInt) -> String {
        todo!()
    }

    pub fn basis_status_to_string(&self, basis_status: HighsBasisStatus) -> String {
        todo!()
    }

    pub fn basis_validity_to_string(&self, basis_validity: HighsInt) -> String {
        todo!()
    }

    pub fn presolve_rule_type_to_string(&self, presolve_rule: HighsInt) -> String {
        todo!()
    }

    pub fn initialize_multi_threading(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn reset_thread_scheduler(blocking: bool) {
        todo!()
    }

    pub fn get_thread_scheduler_num_threads() -> HighsInt {
        todo!()
    }

    pub fn initialize_extras(directory: &str, search_if_empty: bool) -> HighsStatus {
        todo!()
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
        todo!()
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
        todo!()
    }

    pub fn optimize_lp(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn optimize_model(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn optimize_model_try_catch(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn get_simplex_stats(&self) -> &HighsSimplexStats {
        todo!()
    }

    pub fn report_simplex_stats(&self, file: &mut HighsOutput) {
        todo!()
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
        todo!()
    }

    pub fn get_basic_variables_array(&self) -> &[HighsInt] {
        todo!()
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
        todo!()
    }

    pub fn get_col_or_row_name(&self, lp: &HighsLp, is_col: bool, index: HighsInt, name: &mut String) -> HighsStatus {
        todo!()
    }

    pub fn define_clock(&mut self, name: &str) -> HighsInt {
        todo!()
    }

    pub fn write_all_clocks(&mut self) {
        todo!()
    }

    pub fn clear_model_names(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn compilation_date(&self) -> String {
        todo!()
    }

    pub fn get_num_cols(&self) -> HighsInt {
        todo!()
    }

    pub fn get_num_rows(&self) -> HighsInt {
        todo!()
    }

    pub fn get_num_entries(&mut self) -> HighsInt {
        todo!()
    }

    pub fn read_highs_options(&mut self, filename: &str) -> HighsStatus {
        todo!()
    }

    pub fn pass_highs_options(&mut self, options: &HighsOptions) -> HighsStatus {
        todo!()
    }

    pub fn get_highs_option_type(&mut self, option: &str, type_: &mut HighsOptionType) -> HighsStatus {
        todo!()
    }

    pub fn get_highs_options(&self) -> &HighsOptions {
        todo!()
    }

    pub fn reset_highs_options(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn write_highs_options(&mut self, filename: &str, report_only_deviations: bool) -> HighsStatus {
        todo!()
    }

    pub fn get_simplex_iteration_count(&mut self) -> HighsInt {
        todo!()
    }

    pub fn set_highs_logfile(&mut self, logfile: &mut HighsOutput) -> HighsStatus {
        todo!()
    }

    pub fn set_highs_output(&mut self, output: &mut HighsOutput) -> HighsStatus {
        todo!()
    }

    pub fn get_highs_info(&self) -> &HighsInfo {
        todo!()
    }

    pub fn write_highs_info(&mut self, filename: &str) -> HighsStatus {
        todo!()
    }

    pub fn get_highs_infinity(&mut self) -> f64 {
        todo!()
    }

    pub fn get_highs_run_time(&mut self) -> f64 {
        todo!()
    }

    pub fn get_model_status_scaled(&self, scaled_model: bool) -> &HighsModelStatus {
        todo!()
    }

    pub fn deprecation_message(&self, method_name: &str, alt_method_name: &str) {
        todo!()
    }

    pub fn get_hot_start(&self) -> &HotStart {
        todo!()
    }

    pub fn set_hot_start(&mut self, hot_start: &HotStart) -> HighsStatus {
        todo!()
    }

    pub fn freeze_basis(&mut self, frozen_basis_id: &mut HighsInt) -> HighsStatus {
        todo!()
    }

    pub fn unfreeze_basis(&mut self, frozen_basis_id: HighsInt) -> HighsStatus {
        todo!()
    }

    pub fn frozen_basis_all_data_clear(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn reset_global_scheduler(blocking: bool) {
        todo!()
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
    todo!()
}

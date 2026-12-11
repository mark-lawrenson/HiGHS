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
        todo!()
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
        todo!()
    }

    pub fn clear_model(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn clear_solver(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn clear_solver_dual_data(&mut self) -> HighsStatus {
        todo!()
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
        todo!()
    }

    pub fn read_basis(&mut self, filename: &str) -> HighsStatus {
        todo!()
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
        todo!()
    }

    pub fn get_basic_variables(&mut self, basic_variables: &mut [HighsInt]) -> HighsStatus {
        todo!()
    }

    pub fn get_basis_inverse_row(&mut self, row: HighsInt, row_vector: &mut [f64], row_num_nz: Option<&mut [HighsInt]>, row_indices: Option<&mut [HighsInt]>) -> HighsStatus {
        todo!()
    }

    pub fn get_basis_inverse_col(&mut self, col: HighsInt, col_vector: &mut [f64], col_num_nz: Option<&mut [HighsInt]>, col_indices: Option<&mut [HighsInt]>) -> HighsStatus {
        todo!()
    }

    pub fn get_basis_solve(&mut self, rhs: &[f64], solution_vector: &mut [f64], solution_num_nz: Option<&mut [HighsInt]>, solution_indices: Option<&mut [HighsInt]>) -> HighsStatus {
        todo!()
    }

    pub fn get_basis_transpose_solve(&mut self, rhs: &[f64], solution_vector: &mut [f64], solution_num_nz: Option<&mut [HighsInt]>, solution_indices: Option<&mut [HighsInt]>) -> HighsStatus {
        todo!()
    }

    pub fn get_reduced_row(&mut self, row: HighsInt, row_vector: &mut [f64], row_num_nz: Option<&mut [HighsInt]>, row_indices: Option<&mut [HighsInt]>, pass_basis_inverse_row_vector: Option<&[f64]>) -> HighsStatus {
        todo!()
    }

    pub fn get_reduced_column(&mut self, col: HighsInt, col_vector: &mut [f64], col_num_nz: Option<&mut [HighsInt]>, col_indices: Option<&mut [HighsInt]>) -> HighsStatus {
        todo!()
    }

    pub fn get_kappa(&self, kappa: &mut f64, exact: bool, report: bool) -> HighsStatus {
        todo!()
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
        todo!()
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
        todo!()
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
        todo!()
    }

    pub fn initialize_single_threaded_profiling(&mut self, profiling: *mut HighsProfiling) {
        todo!()
    }

    pub fn reset_profiling(&mut self) {
        todo!()
    }

    pub fn clear_profiling(&mut self) {
        todo!()
    }

    pub fn set_profiling(&mut self, profiling: *mut HighsProfiling) {
        todo!()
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
        todo!()
    }

    pub fn get_iterate(&mut self) -> HighsStatus {
        todo!()
    }

    pub fn get_dual_edge_weights(&self) -> &[f64] {
        todo!()
    }

    pub fn get_basic_variables_array(&self) -> &[HighsInt] {
        todo!()
    }

    pub fn get_basis_inverse_row_sparse(&mut self, row: HighsInt, row_ep_buffer: &mut HVector) -> HighsStatus {
        todo!()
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

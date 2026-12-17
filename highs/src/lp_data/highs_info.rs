//! Port of `highs/lp_data/HighsInfo.h`, `highs/lp_data/HighsInfo.cpp`.
//!
//! As with the options, each record holds accessors of its field of `HighsInfo`
//! where the C++ holds a pointer, and the records are shared between copies.

use std::sync::Arc;

use crate::io::highs_io::*;
use crate::lp_data::h_const::*;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InfoStatus {
    kOk = 0,
    kUnknownInfo,
    kIllegalValue,
    kUnavailable,
}

pub type InfoGet<T> = fn(&HighsInfo) -> &T;
pub type InfoGetMut<T> = fn(&mut HighsInfo) -> &mut T;

macro_rules! info_record {
    ($name:ident, $t:ty, $type_:expr) => {
        #[derive(Clone, Debug)]
        pub struct $name {
            pub type_: HighsInfoType,
            pub name: String,
            pub description: String,
            pub advanced: bool,
            pub value: InfoGet<$t>,
            pub value_mut: InfoGetMut<$t>,
            pub default_value: $t,
        }
        impl $name {
            pub fn new(name: &str, description: &str, advanced: bool, value: InfoGet<$t>, value_mut: InfoGetMut<$t>, default_value: $t) -> Self {
                $name { type_: $type_, name: name.to_string(), description: description.to_string(), advanced, value, value_mut, default_value }
            }
        }
    };
}
info_record!(InfoRecordInt64, i64, HighsInfoType::kInt64);
info_record!(InfoRecordInt, HighsInt, HighsInfoType::kInt);
info_record!(InfoRecordDouble, f64, HighsInfoType::kDouble);

/// The C++ class hierarchy under `InfoRecord`.
#[derive(Clone, Debug)]
pub enum InfoRecord {
    Int64(InfoRecordInt64),
    Int(InfoRecordInt),
    Double(InfoRecordDouble),
}

impl InfoRecord {
    pub fn type_(&self) -> HighsInfoType {
        match self {
            InfoRecord::Int64(_) => HighsInfoType::kInt64,
            InfoRecord::Int(_) => HighsInfoType::kInt,
            InfoRecord::Double(_) => HighsInfoType::kDouble,
        }
    }
    pub fn name(&self) -> &str {
        match self {
            InfoRecord::Int64(r) => &r.name,
            InfoRecord::Int(r) => &r.name,
            InfoRecord::Double(r) => &r.name,
        }
    }
}

/// The fields of `HighsInfoStruct`, in its order.
#[derive(Clone, Debug)]
pub struct HighsInfo {
    pub valid: bool,
    pub mip_node_count: i64,
    pub simplex_iteration_count: HighsInt,
    pub ipm_iteration_count: HighsInt,
    pub crossover_iteration_count: HighsInt,
    pub pdlp_iteration_count: HighsInt,
    pub qp_iteration_count: HighsInt,
    pub primal_solution_status: HighsInt,
    pub dual_solution_status: HighsInt,
    pub basis_validity: HighsInt,
    pub centring_status: HighsInt,
    pub objective_function_value: f64,
    pub mip_dual_bound: f64,
    pub mip_gap: f64,
    pub max_integrality_violation: f64,
    pub num_primal_infeasibilities: HighsInt,
    pub max_primal_infeasibility: f64,
    pub sum_primal_infeasibilities: f64,
    pub num_dual_infeasibilities: HighsInt,
    pub max_dual_infeasibility: f64,
    pub sum_dual_infeasibilities: f64,
    pub num_semi_infeasibilities: HighsInt,
    pub max_semi_infeasibility: f64,
    pub sum_semi_infeasibilities: f64,
    pub num_relative_primal_infeasibilities: HighsInt,
    pub max_relative_primal_infeasibility: f64,
    pub num_relative_dual_infeasibilities: HighsInt,
    pub max_relative_dual_infeasibility: f64,
    pub num_primal_residual_errors: HighsInt,
    pub max_primal_residual_error: f64,
    pub num_dual_residual_errors: HighsInt,
    pub max_dual_residual_error: f64,
    pub num_relative_primal_residual_errors: HighsInt,
    pub max_relative_primal_residual_error: f64,
    pub num_relative_dual_residual_errors: HighsInt,
    pub max_relative_dual_residual_error: f64,
    pub num_complementarity_violations: HighsInt,
    pub max_complementarity_violation: f64,
    pub primal_dual_objective_error: f64,
    pub primal_dual_integral: f64,
    pub active_cost_norm: f64,
    pub active_bound_norm: f64,
    pub records: Arc<Vec<InfoRecord>>,
}

impl HighsInfo {
    fn struct_default() -> HighsInfo {
        HighsInfo {
            valid: false,
            mip_node_count: 0,
            simplex_iteration_count: 0,
            ipm_iteration_count: 0,
            crossover_iteration_count: 0,
            pdlp_iteration_count: 0,
            qp_iteration_count: 0,
            primal_solution_status: 0,
            dual_solution_status: 0,
            basis_validity: 0,
            centring_status: 0,
            objective_function_value: 0.0,
            mip_dual_bound: 0.0,
            mip_gap: 0.0,
            max_integrality_violation: 0.0,
            num_primal_infeasibilities: 0,
            max_primal_infeasibility: 0.0,
            sum_primal_infeasibilities: 0.0,
            num_dual_infeasibilities: 0,
            max_dual_infeasibility: 0.0,
            sum_dual_infeasibilities: 0.0,
            num_semi_infeasibilities: 0,
            max_semi_infeasibility: 0.0,
            sum_semi_infeasibilities: 0.0,
            num_relative_primal_infeasibilities: 0,
            max_relative_primal_infeasibility: 0.0,
            num_relative_dual_infeasibilities: 0,
            max_relative_dual_infeasibility: 0.0,
            num_primal_residual_errors: 0,
            max_primal_residual_error: 0.0,
            num_dual_residual_errors: 0,
            max_dual_residual_error: 0.0,
            num_relative_primal_residual_errors: 0,
            max_relative_primal_residual_error: 0.0,
            num_relative_dual_residual_errors: 0,
            max_relative_dual_residual_error: 0.0,
            num_complementarity_violations: 0,
            max_complementarity_violation: 0.0,
            primal_dual_objective_error: 0.0,
            primal_dual_integral: 0.0,
            active_cost_norm: 0.0,
            active_bound_norm: 0.0,
            records: Arc::new(Vec::new()),
        }
    }
}

/// The C++ `initRecords`: one record per info value, in the C++ order.
pub fn init_records() -> Vec<InfoRecord> {
    let mut records: Vec<InfoRecord> = Vec::new();
    records.push(InfoRecord::Int(InfoRecordInt::new("simplex_iteration_count", "Iteration count for simplex solver", false, |o| &o.simplex_iteration_count, |o| &mut o.simplex_iteration_count, (0) as HighsInt)));
    records.push(InfoRecord::Int(InfoRecordInt::new("ipm_iteration_count", "Iteration count for IPM solver", false, |o| &o.ipm_iteration_count, |o| &mut o.ipm_iteration_count, (0) as HighsInt)));
    records.push(InfoRecord::Int(InfoRecordInt::new("crossover_iteration_count", "Iteration count for crossover", false, |o| &o.crossover_iteration_count, |o| &mut o.crossover_iteration_count, (0) as HighsInt)));
    records.push(InfoRecord::Int(InfoRecordInt::new("pdlp_iteration_count", "Iteration count for PDLP solver", false, |o| &o.pdlp_iteration_count, |o| &mut o.pdlp_iteration_count, (0) as HighsInt)));
    records.push(InfoRecord::Int(InfoRecordInt::new("qp_iteration_count", "Iteration count for QP solver", false, |o| &o.qp_iteration_count, |o| &mut o.qp_iteration_count, (0) as HighsInt)));
    records.push(InfoRecord::Int(InfoRecordInt::new("primal_solution_status", "Model primal solution status: 0 => No solution; 1 => Infeasible point; 2 => Feasible point", false, |o| &o.primal_solution_status, |o| &mut o.primal_solution_status, (kSolutionStatusNone) as HighsInt)));
    records.push(InfoRecord::Int(InfoRecordInt::new("dual_solution_status", "Model dual solution status: 0 => No solution; 1 => Infeasible point; 2 => Feasible point", false, |o| &o.dual_solution_status, |o| &mut o.dual_solution_status, (kSolutionStatusNone) as HighsInt)));
    records.push(InfoRecord::Int(InfoRecordInt::new("basis_validity", "Model basis validity: 0 => Invalid; 1 => Valid", false, |o| &o.basis_validity, |o| &mut o.basis_validity, (kBasisValidityInvalid) as HighsInt)));
    records.push(InfoRecord::Int(InfoRecordInt::new("centring_status", "IPM centring status: 0 => None; 1 => Failed; 2 => Success", false, |o| &o.centring_status, |o| &mut o.centring_status, (kCentringStatusNone) as HighsInt)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("objective_function_value", "Objective function value", false, |o| &o.objective_function_value, |o| &mut o.objective_function_value, (0) as f64)));
    records.push(InfoRecord::Int64(InfoRecordInt64::new("mip_node_count", "MIP solver node count", false, |o| &o.mip_node_count, |o| &mut o.mip_node_count, (0) as i64)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("mip_dual_bound", "MIP solver dual bound", false, |o| &o.mip_dual_bound, |o| &mut o.mip_dual_bound, (0) as f64)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("mip_gap", "MIP solver gap (%)", false, |o| &o.mip_gap, |o| &mut o.mip_gap, (0) as f64)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("max_integrality_violation", "Max integrality violation", false, |o| &o.max_integrality_violation, |o| &mut o.max_integrality_violation, (0) as f64)));
    records.push(InfoRecord::Int(InfoRecordInt::new("num_primal_infeasibilities", "Number of primal infeasibilities", false, |o| &o.num_primal_infeasibilities, |o| &mut o.num_primal_infeasibilities, (-1) as HighsInt)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("max_primal_infeasibility", "Maximum primal infeasibility", false, |o| &o.max_primal_infeasibility, |o| &mut o.max_primal_infeasibility, (0) as f64)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("sum_primal_infeasibilities", "Sum of primal infeasibilities", false, |o| &o.sum_primal_infeasibilities, |o| &mut o.sum_primal_infeasibilities, (0) as f64)));
    records.push(InfoRecord::Int(InfoRecordInt::new("num_semi_infeasibilities", "Number of semi infeasibilities", false, |o| &o.num_semi_infeasibilities, |o| &mut o.num_semi_infeasibilities, (-1) as HighsInt)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("max_semi_infeasibility", "Maximum semi infeasibility", false, |o| &o.max_semi_infeasibility, |o| &mut o.max_semi_infeasibility, (0) as f64)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("sum_semi_infeasibilities", "Sum of semi infeasibilities", false, |o| &o.sum_semi_infeasibilities, |o| &mut o.sum_semi_infeasibilities, (0) as f64)));
    records.push(InfoRecord::Int(InfoRecordInt::new("num_dual_infeasibilities", "Number of dual infeasibilities", false, |o| &o.num_dual_infeasibilities, |o| &mut o.num_dual_infeasibilities, (-1) as HighsInt)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("max_dual_infeasibility", "Maximum dual infeasibility", false, |o| &o.max_dual_infeasibility, |o| &mut o.max_dual_infeasibility, (0) as f64)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("sum_dual_infeasibilities", "Sum of dual infeasibilities", false, |o| &o.sum_dual_infeasibilities, |o| &mut o.sum_dual_infeasibilities, (0) as f64)));
    records.push(InfoRecord::Int(InfoRecordInt::new("num_relative_primal_infeasibilities", "Number of relative primal infeasibilities", false, |o| &o.num_relative_primal_infeasibilities, |o| &mut o.num_relative_primal_infeasibilities, (-1) as HighsInt)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("max_relative_primal_infeasibility", "Maximum relative primal infeasibility", false, |o| &o.max_relative_primal_infeasibility, |o| &mut o.max_relative_primal_infeasibility, (0) as f64)));
    records.push(InfoRecord::Int(InfoRecordInt::new("num_relative_dual_infeasibilities", "Number of relative dual infeasibilities", false, |o| &o.num_relative_dual_infeasibilities, |o| &mut o.num_relative_dual_infeasibilities, (-1) as HighsInt)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("max_relative_dual_infeasibility", "Maximum relative dual infeasibility", false, |o| &o.max_relative_dual_infeasibility, |o| &mut o.max_relative_dual_infeasibility, (0) as f64)));
    records.push(InfoRecord::Int(InfoRecordInt::new("num_primal_residual_errors", "Number of primal residual errors", false, |o| &o.num_primal_residual_errors, |o| &mut o.num_primal_residual_errors, (-1) as HighsInt)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("max_primal_residual_error", "Maximum primal residual error", false, |o| &o.max_primal_residual_error, |o| &mut o.max_primal_residual_error, (0) as f64)));
    records.push(InfoRecord::Int(InfoRecordInt::new("num_dual_residual_errors", "Number of dual residual errors", false, |o| &o.num_dual_residual_errors, |o| &mut o.num_dual_residual_errors, (-1) as HighsInt)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("max_dual_residual_error", "Maximum dual residual error", false, |o| &o.max_dual_residual_error, |o| &mut o.max_dual_residual_error, (0) as f64)));
    records.push(InfoRecord::Int(InfoRecordInt::new("num_relative_primal_residual_errors", "Number of relative primal residual errors", false, |o| &o.num_relative_primal_residual_errors, |o| &mut o.num_relative_primal_residual_errors, (-1) as HighsInt)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("max_relative_primal_residual_error", "Maximum relative primal residual error", false, |o| &o.max_relative_primal_residual_error, |o| &mut o.max_relative_primal_residual_error, (0) as f64)));
    records.push(InfoRecord::Int(InfoRecordInt::new("num_relative_dual_residual_errors", "Number of relative dual residual errors", false, |o| &o.num_relative_dual_residual_errors, |o| &mut o.num_relative_dual_residual_errors, (-1) as HighsInt)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("max_relative_dual_residual_error", "Maximum relative dual residual error", false, |o| &o.max_relative_dual_residual_error, |o| &mut o.max_relative_dual_residual_error, (0) as f64)));
    records.push(InfoRecord::Int(InfoRecordInt::new("num_complementarity_violations", "Number of complementarity violations", false, |o| &o.num_complementarity_violations, |o| &mut o.num_complementarity_violations, (-1) as HighsInt)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("max_complementarity_violation", "Max complementarity violation", false, |o| &o.max_complementarity_violation, |o| &mut o.max_complementarity_violation, (0) as f64)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("primal_dual_objective_error", "Primal-dual objective error", false, |o| &o.primal_dual_objective_error, |o| &mut o.primal_dual_objective_error, (0) as f64)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("primal_dual_integral", "Primal-dual integral", false, |o| &o.primal_dual_integral, |o| &mut o.primal_dual_integral, (0) as f64)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("active_cost_norm", "Active cost norm", false, |o| &o.active_cost_norm, |o| &mut o.active_cost_norm, (0) as f64)));
    records.push(InfoRecord::Double(InfoRecordDouble::new("active_bound_norm", "Active bound norm", false, |o| &o.active_bound_norm, |o| &mut o.active_bound_norm, (0) as f64)));
    records
}

impl Default for HighsInfo {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for HighsInfo {
    fn eq(&self, other: &HighsInfo) -> bool {
        self.equal(other)
    }
}

impl HighsInfo {
    /// `HighsInfo()`: each record sets its value to its default; `valid` is false.
    pub fn new() -> HighsInfo {
        let mut info = HighsInfo::struct_default();
        let records = shared_records();
        for r in records.iter() {
            match r {
                InfoRecord::Int64(r) => *(r.value_mut)(&mut info) = r.default_value,
                InfoRecord::Int(r) => *(r.value_mut)(&mut info) = r.default_value,
                InfoRecord::Double(r) => *(r.value_mut)(&mut info) = r.default_value,
            }
        }
        info.records = records;
        info
    }

    pub fn invalidate(&mut self) {
        self.valid = false;
        self.mip_node_count = -1;
        self.simplex_iteration_count = -1;
        self.ipm_iteration_count = -1;
        self.crossover_iteration_count = -1;
        self.pdlp_iteration_count = -1;
        self.qp_iteration_count = -1;
        self.basis_validity = kBasisValidityInvalid;
        self.centring_status = kCentringStatusNone;
        self.objective_function_value = 0.0;
        self.mip_dual_bound = 0.0;
        self.mip_gap = kHighsInf;
        self.max_integrality_violation = kHighsIllegalInfeasibilityMeasure;
        self.invalidate_kkt();
        self.primal_dual_integral = -kHighsInf;
    }

    pub fn invalidate_kkt(&mut self) {
        self.invalidate_primal_kkt();
        self.invalidate_dual_kkt();
    }

    pub(crate) fn objective_gap_failed(&self) -> bool {
        // Without duals the gap is also infinite, but no check was attempted.
        self.num_complementarity_violations != kHighsIllegalComplementarityCount
            && !self.primal_dual_objective_error.is_finite()
    }

    pub fn invalidate_primal_kkt(&mut self) {
        self.primal_solution_status = kSolutionStatusNone;
        self.num_primal_infeasibilities = kHighsIllegalInfeasibilityCount;
        self.max_primal_infeasibility = kHighsIllegalInfeasibilityMeasure;
        self.sum_primal_infeasibilities = kHighsIllegalInfeasibilityMeasure;
        self.num_semi_infeasibilities = kHighsIllegalInfeasibilityCount;
        self.max_semi_infeasibility = kHighsIllegalInfeasibilityMeasure;
        self.sum_semi_infeasibilities = kHighsIllegalInfeasibilityMeasure;
        self.num_relative_primal_infeasibilities = kHighsIllegalInfeasibilityCount;
        self.max_relative_primal_infeasibility = kHighsIllegalInfeasibilityMeasure;
        self.num_primal_residual_errors = kHighsIllegalResidualCount;
        self.max_primal_residual_error = kHighsIllegalResidualMeasure;
        self.num_relative_primal_residual_errors = kHighsIllegalResidualCount;
        self.max_relative_primal_residual_error = kHighsIllegalResidualMeasure;
        self.num_complementarity_violations = kHighsIllegalComplementarityCount;
        self.max_complementarity_violation = kHighsIllegalComplementarityViolation;
        self.primal_dual_objective_error = kHighsIllegalComplementarityViolation;
        self.active_bound_norm = kHighsIllegalDoubleMeasure;
    }

    pub fn invalidate_dual_kkt(&mut self) {
        self.dual_solution_status = kSolutionStatusNone;
        self.num_dual_infeasibilities = kHighsIllegalInfeasibilityCount;
        self.max_dual_infeasibility = kHighsIllegalInfeasibilityMeasure;
        self.sum_dual_infeasibilities = kHighsIllegalInfeasibilityMeasure;
        self.num_relative_dual_infeasibilities = kHighsIllegalInfeasibilityCount;
        self.max_relative_dual_infeasibility = kHighsIllegalInfeasibilityMeasure;
        self.num_dual_residual_errors = kHighsIllegalResidualCount;
        self.max_dual_residual_error = kHighsIllegalResidualMeasure;
        self.num_relative_dual_residual_errors = kHighsIllegalResidualCount;
        self.max_relative_dual_residual_error = kHighsIllegalResidualMeasure;
        self.num_complementarity_violations = kHighsIllegalComplementarityCount;
        self.max_complementarity_violation = kHighsIllegalComplementarityViolation;
        self.primal_dual_objective_error = kHighsIllegalComplementarityViolation;
        self.active_cost_norm = kHighsIllegalDoubleMeasure;
    }

    /// `HighsInfo::equal`: `valid` and every record's value, compared with `!=`
    /// as the C++ does (so a NaN is never equal).
    pub fn equal(&self, info_: &HighsInfo) -> bool {
        if info_.valid != self.valid {
            return false;
        }
        for r in self.records.iter() {
            let same = match r {
                InfoRecord::Int64(r) => (r.value)(info_) == (r.value)(self),
                InfoRecord::Int(r) => (r.value)(info_) == (r.value)(self),
                InfoRecord::Double(r) => (r.value)(info_) == (r.value)(self),
            };
            if !same {
                return false;
            }
        }
        true
    }
}

fn shared_records() -> Arc<Vec<InfoRecord>> {
    static RECORDS: std::sync::OnceLock<Arc<Vec<InfoRecord>>> = std::sync::OnceLock::new();
    RECORDS.get_or_init(|| Arc::new(init_records())).clone()
}

fn info_entry_type_to_string(type_: HighsInfoType) -> &'static str {
    match type_ {
        HighsInfoType::kInt64 => "int64_t",
        HighsInfoType::kInt => "HighsInt",
        _ => "double",
    }
}

pub fn get_info_index(report_log_options: &HighsLogOptions, name: &str, info_records: &[InfoRecord], index: &mut HighsInt) -> InfoStatus {
    match info_records.iter().position(|r| r.name() == name) {
        Some(i) => {
            *index = i as HighsInt;
            InfoStatus::kOk
        }
        None => {
            *index = info_records.len() as HighsInt;
            highs_log_user(report_log_options, HighsLogType::kError, &format!("getInfoIndex: Info \"{name}\" is unknown\n"));
            InfoStatus::kUnknownInfo
        }
    }
}

pub fn check_info(report_log_options: &HighsLogOptions, info: &HighsInfo) -> InfoStatus {
    let mut error_found = false;
    let recs = &info.records;
    let addr = |r: &InfoRecord| -> *const u8 {
        match r {
            InfoRecord::Int64(r) => (r.value)(info) as *const i64 as *const u8,
            InfoRecord::Int(r) => (r.value)(info) as *const HighsInt as *const u8,
            InfoRecord::Double(r) => (r.value)(info) as *const f64 as *const u8,
        }
    };
    for index in 0..recs.len() {
        let name = recs[index].name();
        for check_index in 0..recs.len() {
            if check_index == index {
                continue;
            }
            let check_name = recs[check_index].name();
            if check_name == name {
                highs_log_user(
                    report_log_options,
                    HighsLogType::kError,
                    &format!("checkInfo: Info {index} (\"{name}\") has the same name as info {check_index} \"{check_name}\"\n"),
                );
                error_found = true;
            }
        }
        for check_index in 0..recs.len() {
            if check_index == index || recs[check_index].type_() != recs[index].type_() {
                continue;
            }
            if addr(&recs[check_index]) == addr(&recs[index]) {
                highs_log_user(
                    report_log_options,
                    HighsLogType::kError,
                    &format!(
                        "checkInfo: Info {index} (\"{name}\") has the same value pointer as info {check_index} (\"{}\")\n",
                        recs[check_index].name()
                    ),
                );
                error_found = true;
            }
        }
    }
    if error_found {
        return InfoStatus::kIllegalValue;
    }
    highs_log_user(report_log_options, HighsLogType::kInfo, "checkInfo: Info are OK\n");
    InfoStatus::kOk
}

/// The types `getInfoValue` can read a value into: the C++ overloads for int64_t,
/// HighsInt and double. As in the C++ (without HIGHSINT64), reading an int64_t
/// info value such as `mip_node_count` into a HighsInt is an error.
pub trait InfoValueOut: Sized {
    fn get_local_info_value(report_log_options: &HighsLogOptions, name: &str, valid: bool, info: &HighsInfo, value: &mut Self) -> InfoStatus;
}

fn info_record_of<'a>(report_log_options: &HighsLogOptions, name: &str, valid: bool, info: &'a HighsInfo, want: HighsInfoType, want_name: &str) -> Result<&'a InfoRecord, InfoStatus> {
    let mut index: HighsInt = 0;
    let status = get_info_index(report_log_options, name, &info.records, &mut index);
    if status != InfoStatus::kOk {
        return Err(status);
    }
    if !valid {
        return Err(InfoStatus::kUnavailable);
    }
    let r = &info.records[index as usize];
    if r.type_() != want {
        highs_log_user(
            report_log_options,
            HighsLogType::kError,
            &format!("getInfoValue: Info \"{}\" requires value of type {}, not {}\n", name, info_entry_type_to_string(r.type_()), want_name),
        );
        return Err(InfoStatus::kIllegalValue);
    }
    Ok(r)
}

#[cfg(not(feature = "highsint64"))]
impl InfoValueOut for i64 {
    fn get_local_info_value(lo: &HighsLogOptions, name: &str, valid: bool, info: &HighsInfo, value: &mut Self) -> InfoStatus {
        match info_record_of(lo, name, valid, info, HighsInfoType::kInt64, "int64_t") {
            Ok(InfoRecord::Int64(r)) => {
                *value = *(r.value)(info);
                InfoStatus::kOk
            }
            Ok(_) => unreachable!(),
            Err(s) => s,
        }
    }
}

/// With HIGHSINT64 the HighsInt overload is the int64_t one, and it reads
/// info values of type kInt and kInt64 (HighsInfo.cpp `#ifdef HIGHSINT64`).
#[cfg(feature = "highsint64")]
impl InfoValueOut for HighsInt {
    fn get_local_info_value(lo: &HighsLogOptions, name: &str, valid: bool, info: &HighsInfo, value: &mut Self) -> InfoStatus {
        let mut index: HighsInt = 0;
        let status = get_info_index(lo, name, &info.records, &mut index);
        if status != InfoStatus::kOk {
            return status;
        }
        if !valid {
            return InfoStatus::kUnavailable;
        }
        match &info.records[index as usize] {
            InfoRecord::Int(r) => {
                *value = *(r.value)(info);
                InfoStatus::kOk
            }
            InfoRecord::Int64(r) => {
                *value = *(r.value)(info);
                InfoStatus::kOk
            }
            r => {
                highs_log_user(
                    lo,
                    HighsLogType::kError,
                    &format!("getInfoValue: Info \"{}\" requires value of type {}, not {}\n", name, info_entry_type_to_string(r.type_()), "HighsInt or int64_t"),
                );
                InfoStatus::kIllegalValue
            }
        }
    }
}

#[cfg(not(feature = "highsint64"))]
impl InfoValueOut for HighsInt {
    fn get_local_info_value(lo: &HighsLogOptions, name: &str, valid: bool, info: &HighsInfo, value: &mut Self) -> InfoStatus {
        match info_record_of(lo, name, valid, info, HighsInfoType::kInt, "HighsInt") {
            Ok(InfoRecord::Int(r)) => {
                *value = *(r.value)(info);
                InfoStatus::kOk
            }
            Ok(_) => unreachable!(),
            Err(s) => s,
        }
    }
}

impl InfoValueOut for f64 {
    fn get_local_info_value(lo: &HighsLogOptions, name: &str, valid: bool, info: &HighsInfo, value: &mut Self) -> InfoStatus {
        match info_record_of(lo, name, valid, info, HighsInfoType::kDouble, "double") {
            Ok(InfoRecord::Double(r)) => {
                if name == "primal_dual_objective_error" && info.objective_gap_failed() {
                    *value = kHighsInf;
                    return InfoStatus::kUnavailable;
                }
                *value = *(r.value)(info);
                InfoStatus::kOk
            }
            Ok(_) => unreachable!(),
            Err(s) => s,
        }
    }
}

pub fn get_local_info_value<T: InfoValueOut>(report_log_options: &HighsLogOptions, name: &str, valid: bool, info: &HighsInfo, value: &mut T) -> InfoStatus {
    T::get_local_info_value(report_log_options, name, valid, info, value)
}

pub fn get_local_info_type(report_log_options: &HighsLogOptions, name: &str, info_records: &[InfoRecord], type_: &mut HighsInfoType) -> InfoStatus {
    let mut index: HighsInt = 0;
    let status = get_info_index(report_log_options, name, info_records, &mut index);
    if status != InfoStatus::kOk {
        return status;
    }
    *type_ = info_records[index as usize].type_();
    InfoStatus::kOk
}

pub fn write_info_to_file(file: &mut dyn std::io::Write, valid: bool, info: &HighsInfo, file_type: HighsFileType) -> HighsStatus {
    let documentation_file = file_type == HighsFileType::kMd;
    if !documentation_file && !valid {
        return HighsStatus::kWarning;
    }
    report_info(file, info, file_type);
    HighsStatus::kOk
}

pub fn report_info(file: &mut dyn std::io::Write, info: &HighsInfo, file_type: HighsFileType) {
    for r in info.records.iter() {
        let (name, description, type_name, md_type, value) = match r {
            InfoRecord::Int64(r) => (&r.name, &r.description, "int64_t", "long integer", (r.value)(info).to_string()),
            InfoRecord::Int(r) => (&r.name, &r.description, "HighsInt", "integer", (r.value)(info).to_string()),
            InfoRecord::Double(r) => (&r.name, &r.description, "double", "double", c_format_g(*(r.value)(info), 6)),
        };
        let s = if file_type == HighsFileType::kMd {
            format!("## {}\n- {}\n- Type: {}\n\n", highs_insert_md_escapes(name), highs_insert_md_escapes(description), md_type)
        } else if file_type == HighsFileType::kFull {
            format!("\n# {}\n# [type: {}]\n{} = {}\n", description, type_name, name, value)
        } else {
            format!("{:<30} = {}\n", name, value)
        };
        let _ = file.write_all(s.as_bytes());
    }
}

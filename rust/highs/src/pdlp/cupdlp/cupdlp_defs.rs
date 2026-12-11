//! Port of `highs/pdlp/cupdlp/cupdlp_defs.h`, CPU build (`CUPDLP_CPU`).
//!
//! The C structs hold malloc'd arrays; here they hold `Vec`s, and the
//! pointers to sub-structs of `CUPDLPwork` are `Box`es it owns.

use super::glbopts::*;

pub const PDHG_USE_TIMERS: bool = true;
pub const USE_MY_BLAS: bool = true;
pub const USE_KERNELS: bool = true;

pub const PDHG_STEPSIZE_REDUCTION_EXP: f64 = 0.3;
pub const PDHG_STEPSIZE_GROWTH_EXP: f64 = 0.6;
pub const PDHG_DISPLAY_TERMINATION_CHECK: bool = true;
pub const PDHG_PROJECT_INITIAL_X: bool = false;

pub const CUPDLP_DEBUG_INTERVAL: cupdlp_int = 40;
pub const CUPDLP_RELEASE_INTERVAL: cupdlp_int = 40;
pub const CUPDLP_DUMP_ITERATES_STATS: bool = true;
pub const CUPDLP_DUMP_LINESEARCH_STATS: bool = true;
pub const CUPDLP_INEXACT_EPS: f64 = 1e-4;

pub const PDLP_DEBUG_LOG: bool = false;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum termination_code {
    OPTIMAL = 0,
    INFEASIBLE,
    UNBOUNDED,
    INFEASIBLE_OR_UNBOUNDED,
    #[default]
    TIMELIMIT_OR_ITERLIMIT,
    FEASIBLE,
}
pub use termination_code::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum termination_iterate {
    #[default]
    LAST_ITERATE = 0,
    AVERAGE_ITERATE,
}
pub use termination_iterate::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum pdhg_linesearch {
    #[default]
    PDHG_FIXED_LINESEARCH = 0,
    PDHG_MALITSKY_POCK_LINESEARCH,
    PDHG_ADAPTIVE_LINESEARCH,
}
pub use pdhg_linesearch::*;

impl pdhg_linesearch {
    /// The C assigns an int to this enum.
    pub fn from_int(i: cupdlp_int) -> Self {
        match i {
            0 => PDHG_FIXED_LINESEARCH,
            1 => PDHG_MALITSKY_POCK_LINESEARCH,
            _ => PDHG_ADAPTIVE_LINESEARCH,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum pdhg_restart {
    #[default]
    PDHG_WITHOUT_RESTART = 0,
    PDHG_GPU_RESTART,
    PDHG_CPU_RESTART,
}
pub use pdhg_restart::*;

impl pdhg_restart {
    /// The C assigns an int to this enum.
    pub fn from_int(i: cupdlp_int) -> Self {
        match i {
            0 => PDHG_WITHOUT_RESTART,
            1 => PDHG_GPU_RESTART,
            _ => PDHG_CPU_RESTART,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum CUPDLP_DEVICE {
    #[default]
    CPU = 0,
    SINGLE_GPU,
    MULTI_GPU,
}
pub use CUPDLP_DEVICE::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum CUPDLP_MATRIX_FORMAT {
    #[default]
    DENSE = 0,
    CSR,
    CSC,
    CSR_CSC,
}
pub use CUPDLP_MATRIX_FORMAT::*;

// CUPDLP_INT_USER_PARAM_INDEX
pub const N_ITER_LIM: usize = 0;
pub const IF_SCALING: usize = 1;
pub const I_SCALING_METHOD: usize = 2;
pub const E_LINE_SEARCH_METHOD: usize = 3;
pub const E_RESTART_METHOD: usize = 4;
pub const IF_RUIZ_SCALING: usize = 5;
pub const IF_L2_SCALING: usize = 6;
pub const IF_PC_SCALING: usize = 7;
pub const N_LOG_LEVEL: usize = 8;
pub const N_LOG_INTERVAL: usize = 9;
pub const IF_PRESOLVE: usize = 10;
pub const I_INF_NORM_ABS_LOCAL_TERMINATION: usize = 11;
pub const N_INT_USER_PARAM: usize = 12;

// CUPDLP_FLOAT_USER_PARAM_INDEX
pub const D_SCALING_LIMIT: usize = 0;
pub const D_PRIMAL_TOL: usize = 1;
pub const D_DUAL_TOL: usize = 2;
pub const D_GAP_TOL: usize = 3;
pub const D_FEAS_TOL: usize = 4;
pub const D_TIME_LIM: usize = 5;
pub const N_FLOAT_USER_PARAM: usize = 6;

/// `CUPDLP_CUDA_DENSE_VEC`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPvec {
    pub len: cupdlp_int,
    pub data: Vec<cupdlp_float>,
}

/// `CUPDLP_DENSE_MATRIX`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPdense {
    pub n_rows: cupdlp_int,
    pub n_cols: cupdlp_int,
    pub data: Vec<cupdlp_float>,
}

/// `CUPDLP_CSR_MATRIX`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPcsr {
    pub n_rows: cupdlp_int,
    pub n_cols: cupdlp_int,
    pub n_mat_elem: cupdlp_int,
    pub row_mat_beg: Vec<cupdlp_int>,
    pub row_mat_idx: Vec<cupdlp_int>,
    pub row_mat_elem: Vec<cupdlp_float>,
}

/// `CUPDLP_CSC_MATRIX`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPcsc {
    pub n_rows: cupdlp_int,
    pub n_cols: cupdlp_int,
    pub n_mat_elem: cupdlp_int,
    pub col_mat_beg: Vec<cupdlp_int>,
    pub col_mat_idx: Vec<cupdlp_int>,
    pub col_mat_elem: Vec<cupdlp_float>,
    /// Used to avoid implementing NormInf on cuda
    pub mat_elem_norm_inf: cupdlp_float,
}

/// `CUPDLP_DATA`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPdata {
    pub n_rows: cupdlp_int,
    pub n_cols: cupdlp_int,
    pub matrix_format: CUPDLP_MATRIX_FORMAT,
    pub dense_matrix: Option<Box<CUPDLPdense>>,
    pub csr_matrix: Option<Box<CUPDLPcsr>>,
    pub csc_matrix: Option<Box<CUPDLPcsc>>,
    pub device: CUPDLP_DEVICE,
}

/// `CUPDLP_SETTINGS`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPsettings {
    // scaling
    pub if_scaling: cupdlp_int,
    pub i_scaling_method: cupdlp_int,
    pub d_scaling_limit: cupdlp_float,
    // termination criteria
    pub d_primal_tol: cupdlp_float,
    pub d_dual_tol: cupdlp_float,
    pub d_gap_tol: cupdlp_float,
    // max iter and time
    pub n_iter_lim: cupdlp_int,
    pub d_time_lim: cupdlp_float,
    // Logging
    pub n_log_level: cupdlp_int,
    pub n_log_interval: cupdlp_int,
    // restart
    pub e_restart_method: pdhg_restart,
}

/// `CUPDLP_PROBLEM`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPproblem {
    /// Copy of LP problem with permuted columns.
    pub data: Option<Box<CUPDLPdata>>,
    pub lower: Vec<cupdlp_float>,
    pub upper: Vec<cupdlp_float>,
    /// cost for minimization
    pub cost: Vec<cupdlp_float>,
    pub rhs: Vec<cupdlp_float>,
    pub d_max_cost: cupdlp_float,
    pub d_max_rhs: cupdlp_float,
    pub d_max_row_bound: cupdlp_float,
    pub n_rows: cupdlp_int,
    pub n_cols: cupdlp_int,
    pub n_eqs: cupdlp_int,
    pub has_lower: Vec<cupdlp_float>,
    pub has_upper: Vec<cupdlp_float>,
    /// true objVal = c'x * sig + offset, sig = 1 (min) or -1 (max)
    pub offset: cupdlp_float,
    /// sig = 1 (min) or -1 (max)
    pub sense_origin: cupdlp_float,
}

impl CUPDLPproblem {
    /// `problem->data`, which is set whenever the problem is used.
    #[inline]
    pub fn data(&self) -> &CUPDLPdata {
        self.data.as_deref().unwrap()
    }
}

impl CUPDLPdata {
    #[inline]
    pub fn csc(&self) -> &CUPDLPcsc {
        self.csc_matrix.as_deref().unwrap()
    }
    #[inline]
    pub fn csr(&self) -> &CUPDLPcsr {
        self.csr_matrix.as_deref().unwrap()
    }
}

/// `CUPDLP_RES_OBJ`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPresobj {
    // residuals and objectives
    pub d_feas_tol: cupdlp_float,
    pub d_primal_obj: cupdlp_float,
    pub d_dual_obj: cupdlp_float,
    pub d_duality_gap: cupdlp_float,
    pub d_complementarity: cupdlp_float,
    pub d_primal_feas: cupdlp_float,
    pub d_dual_feas: cupdlp_float,
    pub d_rel_obj_gap: cupdlp_float,
    pub primal_residual: Vec<cupdlp_float>,
    pub dual_residual: Vec<cupdlp_float>,
    pub d_slack_pos: Vec<cupdlp_float>,
    pub d_slack_neg: Vec<cupdlp_float>,
    pub d_slack_pos_average: Vec<cupdlp_float>,
    pub d_slack_neg_average: Vec<cupdlp_float>,
    pub d_lower_filtered: Vec<cupdlp_float>,
    pub d_upper_filtered: Vec<cupdlp_float>,

    // for infeasibility detection
    pub primal_code: termination_code,
    pub dual_code: termination_code,
    pub term_infeas_iterate: termination_iterate,

    pub d_primal_infeas_obj: cupdlp_float,
    pub d_dual_infeas_obj: cupdlp_float,
    pub d_primal_infeas_res: cupdlp_float,
    pub d_dual_infeas_res: cupdlp_float,

    pub d_primal_infeas_obj_average: cupdlp_float,
    pub d_dual_infeas_obj_average: cupdlp_float,
    pub d_primal_infeas_res_average: cupdlp_float,
    pub d_dual_infeas_res_average: cupdlp_float,

    // buffers
    /// x / norm(x)
    pub primal_infeas_ray: Vec<cupdlp_float>,
    /// [Ax, min(Gx, 0)]
    pub primal_infeas_constr: Vec<cupdlp_float>,
    /// primal bound violation
    pub primal_infeas_bound: Vec<cupdlp_float>,
    /// y / norm(y, lbd)
    pub dual_infeas_ray: Vec<cupdlp_float>,
    /// lbd^+ / norm(y, lbd)
    pub dual_infeas_lb_ray: Vec<cupdlp_float>,
    /// lbd^- / norm(y, lbd)
    pub dual_infeas_ub_ray: Vec<cupdlp_float>,
    /// ATy1 + GTy2 + lambda
    pub dual_infeas_constr: Vec<cupdlp_float>,

    pub d_primal_obj_average: cupdlp_float,
    pub d_dual_obj_average: cupdlp_float,
    pub d_duality_gap_average: cupdlp_float,
    pub d_complementarity_average: cupdlp_float,
    pub d_primal_feas_average: cupdlp_float,
    pub d_dual_feas_average: cupdlp_float,
    pub d_rel_obj_gap_average: cupdlp_float,
    pub primal_residual_average: Vec<cupdlp_float>,
    pub dual_residual_average: Vec<cupdlp_float>,

    pub d_primal_feas_last_restart: cupdlp_float,
    pub d_dual_feas_last_restart: cupdlp_float,
    pub d_duality_gap_last_restart: cupdlp_float,

    pub d_primal_feas_last_candidate: cupdlp_float,
    pub d_dual_feas_last_candidate: cupdlp_float,
    pub d_duality_gap_last_candidate: cupdlp_float,

    pub term_code: termination_code,
    pub term_iterate: termination_iterate,
}

/// `CUPDLP_ITERATES`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPiterates {
    pub n_rows: cupdlp_int,
    pub n_cols: cupdlp_int,

    pub i_last_restart_iter: cupdlp_int,
    pub d_last_restart_duality_gap: cupdlp_float,
    pub d_last_restart_beta: cupdlp_float,
    pub x_sum: Vec<cupdlp_float>,
    pub y_sum: Vec<cupdlp_float>,

    pub x_last_restart: Vec<cupdlp_float>,
    pub y_last_restart: Vec<cupdlp_float>,

    /// in iteration k, x^k stored in x[k % 2], x^{k+1} created in x[k + 1 % 2]
    pub x: [CUPDLPvec; 2],
    pub y: [CUPDLPvec; 2],
    pub ax: [CUPDLPvec; 2],
    pub aty: [CUPDLPvec; 2],
    pub x_average: CUPDLPvec,
    pub y_average: CUPDLPvec,
    pub ax_average: CUPDLPvec,
    pub aty_average: CUPDLPvec,
}

/// `CUPDLP_STEPSIZE`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPstepsize {
    /// 0 = FixedStep
    pub e_line_search_method: pdhg_linesearch,
    pub d_primal_step: cupdlp_float,
    pub d_dual_step: cupdlp_float,
    pub d_sum_primal_step: cupdlp_float,
    pub d_sum_dual_step: cupdlp_float,
    /// Stepsize ratio, \beta = dBeta = dDualStep / dPrimalStep; in the paper,
    /// primal weight is the \omega: \omega = \sqrt\beta
    pub d_beta: cupdlp_float,
    /// Used in Malitsky-Pock stepsize
    pub d_theta: cupdlp_float,
    pub n_step_size_iter: cupdlp_int,
}

/// `CUPDLP_SCALING`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPscaling {
    pub if_scaled: cupdlp_int,
    pub row_scale: Vec<cupdlp_float>,
    pub col_scale: Vec<cupdlp_float>,

    pub if_ruiz_scaling: cupdlp_int,
    pub if_l2_scaling: cupdlp_int,
    pub if_pc_scaling: cupdlp_int,
    pub ruiz_times: cupdlp_int,
    pub ruiz_norm: cupdlp_float,
    pub pc_alpha: cupdlp_float,

    /// original 2 norm
    pub d_norm_cost: cupdlp_float,
    pub d_norm_rhs: cupdlp_float,
}

/// `CUPDLP_TIMERS`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPtimers {
    pub n_iter: cupdlp_int,
    pub d_solving_time: cupdlp_float,
    pub d_solving_beg: cupdlp_float,
    pub d_scaling_time: cupdlp_float,
    pub d_presolve_time: cupdlp_float,
    pub d_aty_time: cupdlp_float,
    pub d_ax_time: cupdlp_float,
    pub d_compute_residuals_time: cupdlp_float,
    pub d_update_iterate_time: cupdlp_float,
    pub n_aty_calls: cupdlp_int,
    pub n_ax_calls: cupdlp_int,
    pub n_compute_residuals_calls: cupdlp_int,
    pub n_update_iterate_calls: cupdlp_int,
}

/// `DebugPdlpData`
#[derive(Clone, Debug, Default)]
pub struct DebugPdlpData {
    pub ax_norm: f64,
    pub aty_norm: f64,
    pub ax_average_norm: f64,
    pub aty_average_norm: f64,
    pub x_average_norm: f64,
}

/// `CUPDLP_WORK`
#[derive(Clone, Debug, Default)]
pub struct CUPDLPwork {
    pub problem: Box<CUPDLPproblem>,
    pub settings: Box<CUPDLPsettings>,
    pub resobj: Box<CUPDLPresobj>,
    pub iterates: Box<CUPDLPiterates>,
    pub stepsize: Box<CUPDLPstepsize>,
    pub scaling: Box<CUPDLPscaling>,
    pub timers: Box<CUPDLPtimers>,
    pub buffer: CUPDLPvec,
    pub buffer2: Vec<cupdlp_float>,
    pub buffer3: Vec<cupdlp_float>,

    pub row_scale: Vec<cupdlp_float>,
    pub col_scale: Vec<cupdlp_float>,
}

//! Port of `highs/ipm/IpxWrapper.cpp`, `highs/ipm/IpxWrapper.h`.

pub fn solve_lp_ipx(
    s: &mut crate::lp_data::highs_lp_solver_object::HighsLpSolverObject,
) -> crate::lp_data::highs_status::HighsStatus {
    use super::ipx::{ipx_internal::Parameters, ipx_status::*, lp_solver::LpSolver};
    use crate::io::highs_io::{highs_log_user, kHighsLogDevLevelInfo, kHighsLogDevLevelVerbose};
    use crate::lp_data::{h_const::*, highs_solution::*, highs_status::HighsStatus::*};
    let options = s.options();
    let lp = s.lp();
    let basis = s.basis();
    let solution = s.solution();
    basis.valid = false;
    solution.value_valid = false;
    solution.dual_valid = false;
    reset_model_status_and_highs_info(s);
    let info = s.highs_info();
    let mut lps = LpSolver::new();
    lps.set_timer_offset(s.timer().read(0));
    let mut p = Parameters::default();
    p.display = (options.output_flag && options.log_to_console) as i32;
    p.debug = match options.log_dev_level {
        kHighsLogDevLevelInfo => 2,
        kHighsLogDevLevelVerbose => 4,
        _ => 0,
    };
    p.highs_logging = true;
    p.timeless_log = options.timeless_log;
    p.log_options = &options.log_options;
    p.dualize = match options.ipx_dualize_strategy {
        kIpxDualizeStrategyOn => 1,
        kIpxDualizeStrategyOff => 0,
        kIpxDualizeStrategyFilippo => -2,
        _ => -1,
    };
    p.ipm_feasibility_tol = options
        .primal_feasibility_tolerance
        .min(options.dual_feasibility_tolerance);
    p.ipm_optimality_tol = options.ipm_optimality_tolerance;
    p.start_crossover_tol = options.start_crossover_tolerance;
    if options.kkt_tolerance != kDefaultKktTolerance {
        p.ipm_feasibility_tol = options.kkt_tolerance;
        p.ipm_optimality_tol = 0.1 * options.kkt_tolerance;
        p.start_crossover_tol = 0.1 * options.kkt_tolerance;
    }
    p.analyse_basis_data = options.highs_analysis_level & kHighsAnalysisLevelNlaData != 0;
    p.time_limit = options.time_limit;
    p.ipm_maxiter = options.ipm_iteration_limit - info.ipm_iteration_count;
    p.run_crossover = if options.run_centring || options.run_crossover == kHighsOffString {
        0
    } else if options.run_crossover == kHighsOnString {
        1
    } else {
        -1
    };
    if p.run_crossover == 0 {
        p.start_crossover_tol = -1.;
    }
    p.run_centring = options.run_centring as i32;
    p.max_centring_steps = options.max_centring_steps;
    p.centring_ratio_tolerance = options.centring_ratio_tolerance;
    lps.set_parameters(p);
    lps.set_callback(s.callback_);
    let (mut n, mut m, mut offset) = (0, 0, 0.);
    let (mut obj, mut lb, mut ub, mut ap, mut ai, mut ax, mut rhs, mut types) = (
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
    );
    fill_in_ipx_data(
        lp,
        &mut n,
        &mut m,
        &mut offset,
        &mut obj,
        &mut lb,
        &mut ub,
        &mut ap,
        &mut ai,
        &mut ax,
        &mut rhs,
        &mut types,
    );
    highs_log_user(
        &options.log_options,
        HighsLogType::kInfo,
        &format!(
            "IPX model has {m} rows, {n} columns and {} nonzeros\n",
            ap[n as usize]
        ),
    );
    if lps.load_model(n, offset, &obj, &lb, &ub, m, &ap, &ai, &ax, &rhs, &types) != 0 {
        s.model_status_ = HighsModelStatus::kSolveError;
        return kError;
    }
    let status = lps.solve();
    let i = lps.get_info();
    info.ipm_iteration_count += i.iter;
    info.crossover_iteration_count += i.updates_crossover;
    info.centring_status = if i.centring_tried == 0 {
        kCentringStatusNone
    } else if i.centring_success != 0 {
        kCentringStatusSuccess
    } else {
        kCentringStatusFailed
    };
    if !matches!(status, IPX_STATUS_solved | IPX_STATUS_stopped)
        || [i.status_ipm, i.status_crossover]
            .iter()
            .any(|&v| !(IPX_STATUS_not_run..=IPX_STATUS_no_progress).contains(&v))
    {
        s.model_status_ = HighsModelStatus::kSolveError;
        return kError;
    }
    let nonvertex = |solution: &mut crate::lp_data::h_struct::HighsSolution| {
        let (mut x, mut xl, mut xu, mut zl, mut zu) = (
            vec![0.; n as usize],
            vec![0.; n as usize],
            vec![0.; n as usize],
            vec![0.; n as usize],
            vec![0.; n as usize],
        );
        let (mut slack, mut y) = (vec![0.; m as usize], vec![0.; m as usize]);
        lps.get_interior_solution(
            &mut x, &mut xl, &mut xu, &mut slack, &mut y, &mut zl, &mut zu,
        );
        ipx_solution_to_highs_solution(
            options, lp, &rhs, &types, n, m, &x, &slack, &y, &zl, &zu, solution,
        );
    };
    if status == IPX_STATUS_stopped {
        nonvertex(solution);
        s.model_status_ = match i.status_crossover {
            IPX_STATUS_time_limit => HighsModelStatus::kTimeLimit,
            IPX_STATUS_not_run | IPX_STATUS_user_interrupt => match i.status_ipm {
                IPX_STATUS_user_interrupt => HighsModelStatus::kInterrupt,
                IPX_STATUS_time_limit => HighsModelStatus::kTimeLimit,
                IPX_STATUS_iter_limit => HighsModelStatus::kIterationLimit,
                IPX_STATUS_no_progress | IPX_STATUS_not_run => HighsModelStatus::kUnknown,
                _ => return kError,
            },
            _ => return kError,
        };
        return kWarning;
    }
    if matches!(
        i.status_ipm,
        IPX_STATUS_primal_infeas | IPX_STATUS_dual_infeas
    ) {
        s.model_status_ = if i.status_ipm == IPX_STATUS_primal_infeas {
            HighsModelStatus::kInfeasible
        } else {
            HighsModelStatus::kUnboundedOrInfeasible
        };
        nonvertex(solution);
        return kOk;
    }
    if !matches!(i.status_ipm, IPX_STATUS_optimal | IPX_STATUS_imprecise)
        || !matches!(
            i.status_crossover,
            IPX_STATUS_not_run | IPX_STATUS_optimal | IPX_STATUS_imprecise
        )
    {
        return kError;
    }
    if i.status_crossover != IPX_STATUS_not_run {
        let Some(basic) = get_ipx_basic_solution(&lps, n, m) else {
            return kError;
        };
        if ipx_basic_solution_to_highs_basic_solution(
            &options.log_options,
            lp,
            &rhs,
            &types,
            &basic,
            basis,
            solution,
        ) != kOk
        {
            return kError;
        }
    } else {
        nonvertex(solution);
    }
    info.basis_validity = if basis.valid {
        kBasisValidityValid
    } else {
        kBasisValidityInvalid
    };
    if i.status_ipm == IPX_STATUS_imprecise || i.status_crossover == IPX_STATUS_imprecise {
        s.model_status_ = HighsModelStatus::kUnknown;
        kWarning
    } else {
        s.model_status_ = HighsModelStatus::kOptimal;
        kOk
    }
}

pub(crate) fn get_ipx_basic_solution(
    lps: &super::ipx::lp_solver::LpSolver,
    n: i32,
    m: i32,
) -> Option<super::ipx_solution::IpxSolution> {
    let mut sol = super::ipx_solution::IpxSolution {
        num_col: n,
        num_row: m,
        ipx_col_value: vec![0.; n as usize],
        ipx_row_value: vec![0.; m as usize],
        ipx_col_dual: vec![0.; n as usize],
        ipx_row_dual: vec![0.; m as usize],
        ipx_col_status: vec![0; n as usize],
        ipx_row_status: vec![0; m as usize],
    };
    let err = lps.get_basic_solution(
        &mut sol.ipx_col_value,
        &mut sol.ipx_row_value,
        &mut sol.ipx_row_dual,
        &mut sol.ipx_col_dual,
        &mut sol.ipx_row_status,
        &mut sol.ipx_col_status,
    );
    (err == 0).then_some(sol)
}

pub fn fill_in_ipx_data(
    lp: &crate::lp_data::highs_lp::HighsLp,
    num_col: &mut i32,
    num_row: &mut i32,
    offset: &mut f64,
    obj: &mut Vec<f64>,
    col_lb: &mut Vec<f64>,
    col_ub: &mut Vec<f64>,
    ap: &mut Vec<i32>,
    ai: &mut Vec<i32>,
    ax: &mut Vec<f64>,
    rhs: &mut Vec<f64>,
    constraint_type: &mut Vec<u8>,
) {
    use crate::lp_data::h_const::kHighsInf;
    *num_row = 0;
    let mut map = vec![-1; lp.num_row_ as usize];
    let mut bounded = vec![];
    for row in 0..map.len() {
        let (l, u) = (lp.row_lower_[row], lp.row_upper_[row]);
        if l <= -kHighsInf && u >= kHighsInf {
            continue;
        }
        if l < u && l > -kHighsInf && u < kHighsInf {
            bounded.push(row);
        }
        map[row] = *num_row;
        *num_row += 1;
    }
    fill_in_rhs_and_constraints(lp, rhs, constraint_type);
    *num_col = lp.num_col_ + bounded.len() as i32;
    let a = &lp.a_matrix_;
    ap.resize(*num_col as usize + 1, 0);
    ap[0] = 0;
    ai.reserve(a.index_.len() + bounded.len());
    ax.reserve(a.index_.len() + bounded.len());
    for col in 0..lp.num_col_ as usize {
        ap[col + 1] = ap[col];
        for k in a.start_[col] as usize..a.start_[col + 1] as usize {
            let row = map[a.index_[k] as usize];
            if row >= 0 {
                ap[col + 1] += 1;
                ai.push(row);
                ax.push(a.value_[k]);
            }
        }
    }
    col_lb.resize(*num_col as usize, 0.);
    col_ub.resize(*num_col as usize, 0.);
    let sense = lp.sense_ as i32 as f64;
    *offset = sense * lp.offset_;
    obj.resize(*num_col as usize, 0.);
    for col in 0..lp.num_col_ as usize {
        col_lb[col] = if lp.col_lower_[col] <= -kHighsInf {
            f64::NEG_INFINITY
        } else {
            lp.col_lower_[col]
        };
        col_ub[col] = if lp.col_upper_[col] >= kHighsInf {
            f64::INFINITY
        } else {
            lp.col_upper_[col]
        };
        obj[col] = sense * lp.col_cost_[col];
    }
    // Replace a ranged row by a'x - s = 0, with the row bounds on s.
    for (k, row) in bounded.into_iter().enumerate() {
        let col = lp.num_col_ as usize + k;
        ap[col + 1] = ap[col] + 1;
        ai.push(map[row]);
        ax.push(-1.);
        col_lb[col] = lp.row_lower_[row];
        col_ub[col] = lp.row_upper_[row];
    }
}

pub fn fill_in_rhs_and_constraints(
    lp: &crate::lp_data::highs_lp::HighsLp,
    rhs: &mut Vec<f64>,
    constraint_type: &mut Vec<u8>,
) {
    use crate::lp_data::h_const::kHighsInf;
    rhs.reserve(lp.num_row_ as usize);
    constraint_type.reserve(lp.num_row_ as usize);
    for row in 0..lp.num_row_ as usize {
        let (l, u) = (lp.row_lower_[row], lp.row_upper_[row]);
        let (b, t) = if l > -kHighsInf && u >= kHighsInf {
            (l, b'>')
        } else if l <= -kHighsInf && u < kHighsInf {
            (u, b'<')
        } else if l == u {
            (u, b'=')
        } else if l > -kHighsInf && u < kHighsInf {
            (0., b'=')
        } else {
            continue;
        };
        rhs.push(b);
        constraint_type.push(t);
    }
}

// HiPO entry points and helpers.
pub(crate) use hipo::get_hipo_non_vertex_solution;
pub use hipo::{solve_lp_hipo, solve_qp_hipo};
mod hipo {
    use crate::io::highs_io::{c_format_g, highs_log_user};
    use crate::ipm::{
        hipo::ipm::{control::Control, info::Info, model::Model, solver::Solver, status::*},
        ipx::ipx_status::*,
        ipx_solution::IpxSolution,
    };
    use crate::lp_data::{
        h_const::*,
        h_struct::{HighsBasis, HighsSolution},
        highs_callback::HighsCallback,
        highs_info::HighsInfo,
        highs_lp::HighsLp,
        highs_lp_solver_object::HighsLpSolverObject,
        highs_options::HighsOptions,
        highs_qp_solver_object::HighsQpSolverObject,
        highs_solution::{
            ipx_basic_solution_to_highs_basic_solution, ipx_solution_to_highs_solution,
            reset_model_status_and_highs_info_parts,
        },
        highs_status::HighsStatus,
    };
    use crate::model::highs_hessian::HighsHessian;
    use crate::util::highs_timer::HighsTimer;

    pub fn solve_lp_hipo(s: &mut HighsLpSolverObject) -> HighsStatus {
        // SAFETY: Highs owns the distinct solver-object members for this solve.
        unsafe {
            solve_hipo(
                &*s.options_,
                &*s.timer_,
                &*s.lp_,
                &HighsHessian::default(),
                &mut *s.basis_,
                &mut *s.solution_,
                &mut s.model_status_,
                &mut *s.highs_info_,
                &mut *s.callback_,
            )
        }
    }
    pub fn solve_qp_hipo(s: &mut HighsQpSolverObject) -> HighsStatus {
        // SAFETY: Highs owns the distinct solver-object members for this solve.
        unsafe {
            let model = &*s.model_;
            solve_hipo(
                &*s.options_,
                &*s.timer_,
                &model.lp_,
                &model.hessian_,
                &mut *s.basis_,
                &mut *s.solution_,
                &mut s.model_status_,
                &mut *s.highs_info_,
                &mut *s.callback_,
            )
        }
    }
    fn solve_hipo(
        options: &HighsOptions,
        timer: &HighsTimer,
        lp: &HighsLp,
        q: &HighsHessian,
        basis: &mut HighsBasis,
        solution: &mut HighsSolution,
        status: &mut HighsModelStatus,
        info: &mut HighsInfo,
        callback: &mut HighsCallback,
    ) -> HighsStatus {
        use HighsStatus::*;
        basis.valid = false;
        solution.invalidate();
        reset_model_status_and_highs_info_parts(status, info);
        let mut model = Model::default();
        if model.init(lp, q) != 0 {
            *status = HighsModelStatus::kSolveError;
            return kError;
        }
        let control = Control {
            timer_: Some(timer),
            callback_: Some(callback),
            time_limit: Some(options.time_limit),
        };
        let mut hipo = Solver::new(lp, options, model, control);
        hipo.ipx_lps_.set_timer_offset(timer.read(0));
        hipo.solve();
        let h = &hipo.info_;
        if h.error == kErrorPredictedOutOfMemory {
            let source = if q.empty() { "HiPO(LP)" } else { "HiPO(QP)" };
            highs_log_user(
                &options.log_options,
                HighsLogType::kWarning,
                &format!("Exception {} in {source}\n", error_string(h.error)),
            );
            *status = HighsModelStatus::kMemoryLimit;
            return kError;
        }
        let solve_status = h.status;
        let cross = h.ipx_info.status_crossover;
        info.ipm_iteration_count += h.ipm_iter + h.ipx_info.iter;
        info.crossover_iteration_count += h.ipx_info.updates_crossover;
        if report_hipo_status(options, solve_status) == kError
            || report_hipo_crossover_status(options, cross, !q.empty()) == kError
        {
            *status = HighsModelStatus::kSolveError;
            return kError;
        }
        if solve_status > kStatusTypeStopped && solve_status < kStatusTypeFailed {
            get_hipo_non_vertex_solution(options, &hipo, solution);
            if !matches!(
                cross,
                IPX_STATUS_not_run | IPX_STATUS_time_limit | IPX_STATUS_user_interrupt
            ) {
                return kError;
            }
            *status = if cross == IPX_STATUS_time_limit {
                HighsModelStatus::kTimeLimit
            } else {
                match solve_status {
                    kStatusUserInterrupt => HighsModelStatus::kInterrupt,
                    kStatusTimeLimit => HighsModelStatus::kTimeLimit,
                    kStatusMaxIter => HighsModelStatus::kIterationLimit,
                    kStatusNoProgress => {
                        report_hipo_no_progress(options, h);
                        HighsModelStatus::kUnknown
                    }
                    _ => return kError,
                }
            };
            return kWarning;
        }
        if matches!(
            solve_status,
            kStatusPrimalInfeasible | kStatusDualInfeasible
        ) {
            *status = if solve_status == kStatusPrimalInfeasible {
                HighsModelStatus::kInfeasible
            } else {
                HighsModelStatus::kUnboundedOrInfeasible
            };
            get_hipo_non_vertex_solution(options, &hipo, solution);
            return kOk;
        }
        if !matches!(solve_status, kStatusOptimal | kStatusImprecise) {
            return kError;
        }
        let imprecise = solve_status == kStatusImprecise || cross == IPX_STATUS_imprecise;
        if cross != IPX_STATUS_not_run {
            let m = &hipo.model_;
            let (nr, nc) = (m.m_orig_ as usize, m.n_orig_ as usize);
            let mut p = IpxSolution {
                num_col: m.n_orig_,
                num_row: m.m_orig_,
                ipx_col_value: vec![0.; nc],
                ipx_row_value: vec![0.; nr],
                ipx_col_dual: vec![0.; nc],
                ipx_row_dual: vec![0.; nr],
                ipx_col_status: vec![0; nc],
                ipx_row_status: vec![0; nr],
            };
            if hipo.ipx_lps_.get_basic_solution(
                &mut p.ipx_col_value,
                &mut p.ipx_row_value,
                &mut p.ipx_row_dual,
                &mut p.ipx_col_dual,
                &mut p.ipx_row_status,
                &mut p.ipx_col_status,
            ) != 0
            {
                return kError;
            }
            if ipx_basic_solution_to_highs_basic_solution(
                &options.log_options,
                lp,
                &m.rhs_orig_,
                &m.constraints_orig_,
                &p,
                basis,
                solution,
            ) != kOk
            {
                return kError;
            }
        } else {
            get_hipo_non_vertex_solution(options, &hipo, solution);
        }
        info.basis_validity = if basis.valid {
            kBasisValidityValid
        } else {
            kBasisValidityInvalid
        };
        if imprecise {
            *status = HighsModelStatus::kUnknown;
            kWarning
        } else {
            *status = HighsModelStatus::kOptimal;
            kOk
        }
    }
    pub(crate) fn get_hipo_non_vertex_solution(
        options: &HighsOptions,
        hipo: &Solver,
        solution: &mut HighsSolution,
    ) {
        let m = &hipo.model_;
        let p = hipo.get_interior_solution();
        ipx_solution_to_highs_solution(
            options,
            hipo.lp,
            &m.rhs_orig_,
            &m.constraints_orig_,
            m.n_orig_,
            m.m_orig_,
            &p.x,
            &p.slack,
            &p.y,
            &p.zl,
            &p.zu,
            solution,
        );
    }
    fn report_hipo_status(o: &HighsOptions, s: Status) -> HighsStatus {
        if s >= kStatusTypeSolved {
            highs_log_user(&o.log_options, HighsLogType::kInfo, "Hipo: Solved\n");
            return HighsStatus::kOk;
        }
        let stopped = s > kStatusTypeStopped && s < kStatusTypeFailed;
        highs_log_user(
            &o.log_options,
            if stopped {
                HighsLogType::kWarning
            } else {
                HighsLogType::kError
            },
            &format!("Hipo: {}\n", status_string(s)),
        );
        if stopped {
            HighsStatus::kWarning
        } else {
            HighsStatus::kError
        }
    }
    fn report_hipo_crossover_status(o: &HighsOptions, s: i32, qp: bool) -> HighsStatus {
        use HighsStatus::*;
        let (result, message) = match s {
            _ if qp && o.run_crossover == kHighsOnString => (kWarning, "not available for QP"),
            IPX_STATUS_not_run if o.run_crossover != kHighsOnString => return kOk,
            IPX_STATUS_not_run => (kWarning, "not run"),
            IPX_STATUS_optimal => (kOk, "optimal"),
            IPX_STATUS_imprecise => (kWarning, "imprecise"),
            IPX_STATUS_primal_infeas => (kWarning, "primal infeasible"),
            IPX_STATUS_dual_infeas => (kWarning, "dual infeasible"),
            IPX_STATUS_user_interrupt => (kOk, "user interrupt"),
            IPX_STATUS_time_limit => (kWarning, "reached time limit"),
            IPX_STATUS_iter_limit => (kWarning, "reached iteration limit"),
            IPX_STATUS_no_progress => (kWarning, "no progress"),
            IPX_STATUS_failed => (kError, "failed"),
            IPX_STATUS_debug => (kError, "debug"),
            _ => (kError, "unrecognised status"),
        };
        let level = if result == kError {
            HighsLogType::kError
        } else if s == IPX_STATUS_optimal {
            HighsLogType::kInfo
        } else {
            HighsLogType::kWarning
        };
        highs_log_user(
            &o.log_options,
            level,
            &format!("Hipo: Crossover {message}\n"),
        );
        result
    }
    fn report_hipo_no_progress(o: &HighsOptions, h: &Info) {
        for (label, value) in [
            ("primal objective value      ", h.p_obj),
            ("max absolute primal residual", h.p_res_abs),
            ("max absolute   dual residual", h.d_res_abs),
        ] {
            highs_log_user(
                &o.log_options,
                HighsLogType::kWarning,
                &format!("No progress: {label} = {:>11}\n", c_format_g(value, 4)),
            );
        }
    }
}

//! Port of `highs/ipm/IpxWrapper.cpp`, `highs/ipm/IpxWrapper.h`.

// Signatures added by api (HighsSolve's solveLp dispatches to them); ipx ports the bodies.
pub fn solve_lp_ipx(
    solver_object: &mut crate::lp_data::highs_lp_solver_object::HighsLpSolverObject,
) -> crate::lp_data::highs_status::HighsStatus {
    todo!()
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

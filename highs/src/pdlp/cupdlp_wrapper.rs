//! Port of `highs/pdlp/CupdlpWrapper.cpp`, `highs/pdlp/CupdlpWrapper.h`.

use super::cupdlp::{
    cupdlp_defs::*, cupdlp_scaling::*, cupdlp_solver::lp_solve_pdhg, cupdlp_utils::pdhg_alloc,
    glbopts::{cupdlp_int, RETCODE_OK},
};
use crate::lp_data::{
    h_const::*, highs_lp::HighsLp, highs_lp_solver_object::HighsLpSolverObject,
    highs_solution::reset_model_status_and_highs_info, highs_status::HighsStatus,
};
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

const EQ: i32 = 0;
const LEQ: i32 = 1;
const GEQ: i32 = 2;
const BOUND: i32 = 3;

fn formulate_lp_highs(lp: &HighsLp) -> (CUPDLPproblem, CUPDLPcsc, Vec<i32>, Vec<i32>) {
    let n = lp.num_col_ as usize;
    let m = lp.num_row_ as usize;
    let sense = lp.sense_ as i32 as f64;
    let mut p = CUPDLPproblem {
        n_rows: lp.num_row_ as cupdlp_int,
        n_cols: lp.num_col_ as cupdlp_int,
        offset: lp.offset_,
        sense_origin: sense,
        lower: lp.col_lower_[..n].to_vec(),
        upper: lp.col_upper_[..n].to_vec(),
        cost: lp.col_cost_[..n].iter().map(|c| c * sense).collect(),
        ..Default::default()
    };
    let mut kind = vec![EQ; m];
    let mut idx = vec![0; m];
    for i in 0..m {
        let (l, u) = (lp.row_lower_[i], lp.row_upper_[i]);
        kind[i] = match (l > -1e20, u < 1e20) {
            (true, true) if l == u => EQ,
            (true, false) => GEQ,
            (false, true) => LEQ,
            _ => {
                p.lower.push(l);
                p.upper.push(u);
                p.cost.push(0.);
                p.n_cols += 1;
                BOUND
            }
        };
        if matches!(kind[i], EQ | BOUND) {
            idx[i] = p.n_eqs;
            p.n_eqs += 1;
            p.rhs.push(if kind[i] == EQ { l } else { 0. });
        }
    }
    for j in 0..p.n_cols as usize {
        if p.lower[j] < -1e20 {
            p.lower[j] = f64::NEG_INFINITY;
        }
        if p.upper[j] > 1e20 {
            p.upper[j] = f64::INFINITY;
        }
    }
    for i in 0..m {
        if matches!(kind[i], LEQ | GEQ) {
            idx[i] = p.rhs.len() as i32;
            p.rhs.push(if kind[i] == LEQ {
                -lp.row_upper_[i]
            } else {
                lp.row_lower_[i]
            });
        }
    }
    let a = &lp.a_matrix_;
    let mut c = CUPDLPcsc {
        n_rows: p.n_rows,
        n_cols: p.n_cols,
        col_mat_beg: a.start_[..=n].iter().map(|&v| v as cupdlp_int).collect(),
        ..Default::default()
    };
    for j in 0..n {
        for equality in [true, false] {
            for k in a.start_[j] as usize..a.start_[j + 1] as usize {
                let i = a.index_[k] as usize;
                if matches!(kind[i], EQ | BOUND) == equality {
                    c.col_mat_idx.push(idx[i]);
                    c.col_mat_elem.push(if kind[i] == LEQ {
                        -a.value_[k]
                    } else {
                        a.value_[k]
                    });
                }
            }
        }
    }
    for i in 0..m {
        if kind[i] == BOUND {
            c.col_mat_idx.push(idx[i]);
            c.col_mat_elem.push(-1.);
            c.col_mat_beg.push(c.col_mat_idx.len() as i32);
        }
    }
    c.n_mat_elem = c.col_mat_idx.len() as i32;
    (p, c, idx, kind)
}

fn problem_alloc(p: &mut CUPDLPproblem, mut c: CUPDLPcsc) {
    let mut a = HighsSparseMatrix {
        num_col_: p.n_cols as HighsInt,
        num_row_: p.n_rows as HighsInt,
        start_: c.col_mat_beg.iter().map(|&v| v as HighsInt).collect(),
        index_: c.col_mat_idx.iter().map(|&v| v as HighsInt).collect(),
        value_: c.col_mat_elem.clone(),
        ..Default::default()
    };
    a.ensure_rowwise();
    let csr = CUPDLPcsr {
        n_rows: p.n_rows,
        n_cols: p.n_cols,
        n_mat_elem: c.n_mat_elem,
        // HighsInt may be 64-bit, cuPDLP-C indices are int
        row_mat_beg: a.start_.iter().map(|&v| v as cupdlp_int).collect(),
        row_mat_idx: a.index_.iter().map(|&v| v as cupdlp_int).collect(),
        row_mat_elem: a.value_,
    };
    c.mat_elem_norm_inf = c.col_mat_elem.iter().fold(0f64, |s, v| v.abs().max(s));
    p.data = Some(Box::new(CUPDLPdata {
        n_rows: p.n_rows,
        n_cols: p.n_cols,
        matrix_format: CSR_CSC,
        csr_matrix: Some(Box::new(csr)),
        csc_matrix: Some(Box::new(c)),
        ..Default::default()
    }));
    p.has_lower = p
        .lower
        .iter()
        .map(|&l| f64::from(l > f64::NEG_INFINITY))
        .collect();
    p.has_upper = p
        .upper
        .iter()
        .map(|&u| f64::from(u < f64::INFINITY))
        .collect();
}

pub fn solve_lp_cupdlp(s: &mut HighsLpSolverObject) -> HighsStatus {
    reset_model_status_and_highs_info(s);
    let o = &*s.options_;
    let lp = &*s.lp_;
    let mut ints = [0; N_INT_USER_PARAM];
    let mut set_i = [false; N_INT_USER_PARAM];
    for i in [
        N_ITER_LIM,
        N_LOG_LEVEL,
        IF_SCALING,
        E_LINE_SEARCH_METHOD,
        E_RESTART_METHOD,
    ] {
        set_i[i] = true;
    }
    // With 64-bit HighsInt the default pdlp_iteration_limit is kHighsIInf, which
    // would overflow cupdlp_int, so clamp as the C++ does.
    ints[N_ITER_LIM] = (if o.pdlp_iteration_limit > kHighsIInf32 as HighsInt {
        kHighsIInf32 as HighsInt
    } else {
        o.pdlp_iteration_limit
    }) as cupdlp_int;
    let log = if o.output_flag {
        1 + i32::from(o.log_dev_level != 0)
    } else {
        0
    };
    ints[N_LOG_LEVEL] = log;
    ints[IF_SCALING] = i32::from(o.pdlp_features_off & kPdlpScalingOff == 0);
    ints[E_LINE_SEARCH_METHOD] = if o.pdlp_features_off & kPdlpAdaptiveStepSizeOff == 0 {
        PDHG_ADAPTIVE_LINESEARCH
    } else {
        PDHG_FIXED_LINESEARCH
    } as i32;
    ints[E_RESTART_METHOD] =
        i32::from(o.pdlp_features_off & kPdlpRestartOff == 0 && o.pdlp_cupdlpc_restart_method != 0);
    let mut floats = [0.; N_FLOAT_USER_PARAM];
    let mut set_f = [false; N_FLOAT_USER_PARAM];
    for (i, tol) in [
        (D_PRIMAL_TOL, o.primal_feasibility_tolerance),
        (D_DUAL_TOL, o.dual_feasibility_tolerance),
        (D_GAP_TOL, o.pdlp_optimality_tolerance),
    ] {
        set_f[i] = true;
        floats[i] = if o.kkt_tolerance != kDefaultKktTolerance {
            o.kkt_tolerance
        } else {
            tol
        };
    }
    set_f[D_TIME_LIM] = true;
    floats[D_TIME_LIM] = if o.time_limit < kHighsInf {
        (o.time_limit - s.timer_.read(0)).max(0.)
    } else {
        o.time_limit
    };
    let (mut p, mut c, idx, kind) = formulate_lp_highs(lp);
    let mut w = CUPDLPwork::default();
    init_scaling(log, &mut w.scaling, p.n_cols, p.n_rows, &p.cost, &p.rhs);
    pdhg_scale_data(
        log,
        &mut c,
        ints[IF_SCALING],
        &mut w.scaling,
        &mut p.cost,
        &mut p.lower,
        &mut p.upper,
        &mut p.rhs,
    );
    problem_alloc(&mut p, c);
    *w.problem = p;
    pdhg_alloc(&mut w);
    w.row_scale.clone_from(&w.scaling.row_scale);
    w.col_scale.clone_from(&w.scaling.col_scale);
    let sol = &mut *s.solution_;
    let n = lp.num_col_ as usize;
    let m = lp.num_row_ as usize;
    sol.col_value.resize(n, 0.);
    sol.col_dual.resize(n, 0.);
    sol.row_value.resize(m, 0.);
    sol.row_dual.resize(m, 0.);
    let (mut primal, mut dual, mut status, mut iter) =
        (sol.value_valid as i32, sol.dual_valid as i32, 0, 0);
    let ret = lp_solve_pdhg(
        &mut w,
        &set_i,
        &ints,
        &set_f,
        &floats,
        lp.num_col_ as cupdlp_int,
        &mut sol.col_value,
        &mut sol.col_dual,
        &mut sol.row_value,
        &mut sol.row_dual,
        &mut primal,
        &mut dual,
        &idx,
        &kind,
        &mut status,
        &mut iter,
    );
    sol.value_valid = primal != 0;
    sol.dual_valid = dual != 0;
    s.basis_.valid = false;
    s.highs_info_.pdlp_iteration_count = iter as HighsInt;
    use HighsModelStatus::*;
    if ret != RETCODE_OK {
        s.model_status_ = kSolveError;
        return HighsStatus::kError;
    }
    s.model_status_ = match status {
        x if x == OPTIMAL as i32 => kOptimal,
        x if x == INFEASIBLE as i32 => kInfeasible,
        x if x == UNBOUNDED as i32 => kUnbounded,
        x if x == INFEASIBLE_OR_UNBOUNDED as i32 => kUnboundedOrInfeasible,
        x if x == TIMELIMIT_OR_ITERLIMIT as i32 => {
            if iter >= ints[N_ITER_LIM] - 1 {
                kIterationLimit
            } else {
                kTimeLimit
            }
        }
        _ => kUnknown,
    };
    HighsStatus::kOk
}

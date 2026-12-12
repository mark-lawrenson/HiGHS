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
pub fn solve_lp_hipo(
    solver_object: &mut crate::lp_data::highs_lp_solver_object::HighsLpSolverObject,
) -> crate::lp_data::highs_status::HighsStatus {
    todo!()
}

pub fn solve_qp_hipo(
    solver_object: &mut crate::lp_data::highs_qp_solver_object::HighsQpSolverObject,
) -> crate::lp_data::highs_status::HighsStatus {
    todo!()
}

//! Port of `highs/ipm/ipx/starting_basis.cc`, `highs/ipm/ipx/starting_basis.h`.

use super::{
    basis::{Basis, NONBASIC_FIXED},
    ipx_internal::*,
    iterate::Iterate,
    sparse_matrix::scatter_column,
    timer::Timer,
};

pub fn starting_basis(pt: &mut Iterate, basis: &mut Basis, info: &mut Info) {
    let timer = Timer::default();
    info.errflag = 0;
    let model = basis.model();
    let (n, m) = (model.cols(), model.rows());
    let scale: Vector = (0..n + m)
        .map(|j| {
            if model.lb()[j as usize] == model.ub()[j as usize] {
                0.
            } else {
                pt.scaling_factor(j)
            }
        })
        .collect();
    basis.construct_basis_from_weights(&scale, info);
    if info.errflag != 0 {
        return;
    }
    for j in 0..n + m {
        if scale[j as usize] == 0. || scale[j as usize].is_infinite() {
            if basis.is_basic(j) {
                basis.free_basic_variable(j);
            } else {
                basis.fix_nonbasic_variable(j);
            }
        }
    }
    let model = basis.model();
    let (lb, ub) = (model.lb(), model.ub());
    for j in 0..n + m {
        if lb[j as usize] == ub[j as usize] && basis.status_of(j) == NONBASIC_FIXED {
            pt.make_fixed_at(j, lb[j as usize]);
        }
    }
    let mut dx = vec![0.; (n + m) as usize];
    let mut dy = vec![0.; m as usize];
    let mut cols = vec![];
    let mut rows = vec![];
    if info.dependent_cols > 0 {
        let mut basic = vec![0.; m as usize];
        for j in 0..n {
            let k = j as usize;
            if lb[k].is_infinite() && ub[k].is_infinite() && basis.is_nonbasic(j) {
                dx[k] = -pt.x()[k];
                scatter_column(model.ai(), j, pt.x()[k], &mut basic);
                cols.push(j);
            }
        }
        basis.solve_dense_inplace(&mut basic, b'N');
        for p in 0..m {
            dx[basis.at(p) as usize] = basic[p as usize];
        }
    }
    if info.dependent_rows > 0 {
        for p in 0..m {
            let j = basis.at(p);
            if j >= n && lb[j as usize] == ub[j as usize] {
                dy[p as usize] = -pt.y()[(j - n) as usize];
                rows.push(j - n);
            }
        }
        basis.solve_dense_inplace(&mut dy, b'T');
        for &i in &rows {
            dy[i as usize] = -pt.y()[i as usize];
        }
    }
    pt.update(1., Some(&dx), None, None, 1., Some(&dy), None, None);
    for j in cols {
        pt.make_fixed_at(j, 0.);
    }
    for i in rows {
        pt.make_implied_eq(n + i);
    }
    info.time_starting_basis += timer.elapsed();
}

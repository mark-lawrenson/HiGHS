//! Port of `highs/ipm/ipx/crossover.cc`, `highs/ipm/ipx/crossover.h`.

use super::{
    basis::{Basis, copy_basic},
    control::Control,
    indexed_vector::{IndexedVector, for_each_nonzero},
    ipx_internal::*,
    ipx_status::*,
    timer::Timer,
    utils::sortperm,
};

const kPivotZeroTol: f64 = 1e-5;

#[derive(Default)]
pub struct Crossover {
    pub primal_pushes_: Int,
    pub dual_pushes_: Int,
    pub primal_pivots_: Int,
    pub dual_pivots_: Int,
    pub time_primal_: f64,
    pub time_dual_: f64,
}

impl Crossover {
    pub fn push_all(
        &mut self,
        c: &Control,
        basis: &mut Basis,
        x: &mut [f64],
        y: &mut [f64],
        z: &mut [f64],
        weights: Option<&[f64]>,
        info: &mut Info,
    ) {
        let perm = sortperm(x.len() as Int, weights, false);
        let dual: Vec<_> = perm
            .iter()
            .copied()
            .filter(|&j| basis.is_basic(j) && z[j as usize] != 0.)
            .collect();
        let model = basis.model();
        let signs: Vec<_> = (0..x.len())
            .map(|j| (x[j] != model.ub()[j]) as i32 | 2 * ((x[j] != model.lb()[j]) as i32))
            .collect();
        self.push_dual(c, basis, y, z, &dual, &signs, info);
        if info.status_crossover != IPX_STATUS_optimal {
            return;
        }
        let model = basis.model();
        let primal: Vec<_> = perm
            .into_iter()
            .rev()
            .filter(|&j| {
                basis.is_nonbasic(j)
                    && superbasic(
                        x[j as usize],
                        model.lb()[j as usize],
                        model.ub()[j as usize],
                    )
            })
            .collect();
        self.push_primal(c, basis, x, &primal, None, info);
    }
    pub fn push_primal(
        &mut self,
        c: &Control,
        basis: &mut Basis,
        x: &mut [f64],
        vars: &[Int],
        fixed: Option<&[bool]>,
        info: &mut Info,
    ) {
        let timer = Timer::default();
        let model = basis.model();
        let mut f = IndexedVector::new(model.rows());
        let tol = if model.dualized() {
            c.dfeasibility_tol()
        } else {
            c.pfeasibility_tol()
        };
        self.primal_pushes_ = 0;
        self.primal_pivots_ = 0;
        assert!(vars.iter().all(|&j| basis.is_nonbasic(j)));
        let (lb, ub) = (model.lb(), model.ub());
        for j in 0..x.len() {
            assert!(x[j] >= lb[j] && x[j] <= ub[j]);
            assert!(!fixed.is_some_and(|a| a[j]) || x[j] == lb[j] || x[j] == ub[j]);
        }
        let mut xb = copy_basic(x, basis);
        let mut lo = copy_basic(lb, basis);
        let mut hi = copy_basic(ub, basis);
        if let Some(fixed) = fixed {
            for (p, &j) in basis.basis_.iter().enumerate() {
                if fixed[j as usize] {
                    lo[p] = xb[p];
                    hi[p] = xb[p];
                }
            }
        }
        c.reset_print_interval();
        let mut next = 0;
        while next < vars.len() {
            info.errflag = c.interrupt_check(-1);
            if info.errflag != 0 {
                break;
            }
            let jn = vars[next];
            let j = jn as usize;
            let (l, u) = (basis.model().lb()[j], basis.model().ub()[j]);
            if !superbasic(x[j], l, u) {
                next += 1;
                continue;
            }
            let target = if l.is_finite() && (!u.is_finite() || x[j] - l <= u - x[j]) {
                l
            } else if u.is_finite() {
                u
            } else {
                0.
            };
            let mut step = x[j] - target;
            basis.solve_for_update_into(jn, &mut f);
            let (block, lower) = primal_ratio_test(&xb, &f, &lo, &hi, step, tol);
            let p = block as usize;
            let mut jb = -1;
            if block >= 0 {
                jb = basis.at(block);
                let mut exchanged = false;
                info.errflag = basis.exchange_if_stable(jb, jn, f[block], -1, &mut exchanged);
                if info.errflag != 0 {
                    break;
                }
                if !exchanged {
                    continue;
                }
                self.primal_pivots_ += 1;
                step = ((if lower { lo[p] } else { hi[p] }) - xb[p]) / f[block];
            }
            if step != 0. {
                for_each_nonzero(&f, |i, v| {
                    let i = i as usize;
                    xb[i] = (xb[i] + step * v).max(lo[i]).min(hi[i]);
                });
                x[j] -= step;
            }
            if block >= 0 {
                x[jb as usize] = if lower { lo[p] } else { hi[p] };
                xb[p] = x[j];
                lo[p] = l;
                hi[p] = u;
            } else {
                x[j] = target;
            }
            self.primal_pushes_ += 1;
            next += 1;
        }
        for (p, &j) in basis.basis_.iter().enumerate() {
            x[j as usize] = xb[p];
        }
        finish_push(info);
        self.time_primal_ = timer.elapsed();
    }
    pub fn push_dual(
        &mut self,
        c: &Control,
        basis: &mut Basis,
        y: &mut [f64],
        z: &mut [f64],
        vars: &[Int],
        sign: &[i32],
        info: &mut Info,
    ) {
        let timer = Timer::default();
        let model = basis.model();
        let mut bt = IndexedVector::new(model.rows());
        let mut row = IndexedVector::new(model.rows() + model.cols());
        let tol = if model.dualized() {
            c.pfeasibility_tol()
        } else {
            c.dfeasibility_tol()
        };
        self.dual_pushes_ = 0;
        self.dual_pivots_ = 0;
        assert!(vars.iter().all(|&j| basis.is_basic(j)));
        for j in 0..z.len() {
            assert!((sign[j] & 1 == 0 || z[j] >= 0.) && (sign[j] & 2 == 0 || z[j] <= 0.));
        }
        c.reset_print_interval();
        let mut next = 0;
        while next < vars.len() {
            info.errflag = c.interrupt_check(-1);
            if info.errflag != 0 {
                break;
            }
            let jb = vars[next];
            let mut step = z[jb as usize];
            if step == 0. {
                next += 1;
                continue;
            }
            basis.tableau_row(jb, &mut bt, &mut row, false);
            let jn = dual_ratio_test(z, &row, sign, step, tol);
            if jn >= 0 {
                let mut exchanged = false;
                info.errflag = basis.exchange_if_stable(jb, jn, row[jn], 1, &mut exchanged);
                if info.errflag != 0 {
                    break;
                }
                if !exchanged {
                    continue;
                }
                self.dual_pivots_ += 1;
                step = z[jn as usize] / row[jn];
            }
            if step != 0. {
                for_each_nonzero(&bt, |i, v| y[i as usize] += step * v);
                for_each_nonzero(&row, |j, v| {
                    let j = j as usize;
                    z[j] -= step * v;
                    if sign[j] & 1 != 0 {
                        z[j] = z[j].max(0.);
                    }
                    if sign[j] & 2 != 0 {
                        z[j] = z[j].min(0.);
                    }
                });
                z[jb as usize] -= step;
            }
            if jn >= 0 {
                z[jn as usize] = 0.;
            }
            next += 1;
            self.dual_pushes_ += 1;
        }
        finish_push(info);
        self.time_dual_ = timer.elapsed();
    }
}
fn superbasic(x: f64, l: f64, u: f64) -> bool {
    x != l && x != u && !(l.is_infinite() && u.is_infinite() && x == 0.)
}
fn finish_push(info: &mut Info) {
    match info.errflag {
        IPX_ERROR_user_interrupt => {
            info.errflag = 0;
            info.status_ipm = IPX_STATUS_user_interrupt;
        }
        IPX_ERROR_time_interrupt => {
            info.errflag = 0;
            info.status_crossover = IPX_STATUS_time_limit;
        }
        0 => info.status_crossover = IPX_STATUS_optimal,
        _ => info.status_crossover = IPX_STATUS_failed,
    }
}
fn primal_ratio_test(
    x: &[f64],
    f: &IndexedVector,
    l: &[f64],
    u: &[f64],
    mut step: f64,
    tol: f64,
) -> (Int, bool) {
    let mut block = -1;
    let mut lower = true;
    for_each_nonzero(f, |p, v| {
        let i = p as usize;
        if v.abs() > kPivotZeroTol {
            if x[i] + step * v < l[i] - tol {
                step = (l[i] - x[i] - tol) / v;
                block = p;
            }
            if x[i] + step * v > u[i] + tol {
                step = (u[i] - x[i] + tol) / v;
                block = p;
            }
        }
    });
    if block < 0 {
        return (block, lower);
    }
    block = -1;
    let mut largest = kPivotZeroTol;
    for_each_nonzero(f, |p, v| {
        let i = p as usize;
        if v.abs() > largest && step * v != 0. {
            let bound = if step * v < 0. { l[i] } else { u[i] };
            if ((bound - x[i]) / v).abs() <= step.abs() {
                block = p;
                lower = step * v < 0.;
                largest = v.abs();
            }
        }
    });
    debug_assert!(block >= 0);
    (block, lower)
}
fn dual_ratio_test(z: &[f64], row: &IndexedVector, sign: &[i32], mut step: f64, tol: f64) -> Int {
    let mut block = -1;
    for_each_nonzero(row, |j, v| {
        let i = j as usize;
        if v.abs() > kPivotZeroTol {
            if sign[i] & 1 != 0 && z[i] - step * v < -tol {
                step = (z[i] + tol) / v;
                block = j;
            }
            if sign[i] & 2 != 0 && z[i] - step * v > tol {
                step = (z[i] - tol) / v;
                block = j;
            }
        }
    });
    if block < 0 {
        return block;
    }
    block = -1;
    let mut largest = kPivotZeroTol;
    for_each_nonzero(row, |j, v| {
        let i = j as usize;
        if v.abs() > largest
            && (z[i] / v).abs() <= step.abs()
            && ((sign[i] & 1 != 0 && step * v > 0.) || (sign[i] & 2 != 0 && step * v < 0.))
        {
            block = j;
            largest = v.abs();
        }
    });
    debug_assert!(block >= 0);
    block
}

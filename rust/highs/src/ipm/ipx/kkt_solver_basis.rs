//! Port of `highs/ipm/ipx/kkt_solver_basis.cc`, `highs/ipm/ipx/kkt_solver_basis.h`.

use super::{
    basis::*,
    conjugate_residuals::ConjugateResiduals,
    control::Control,
    indexed_vector::*,
    ipx_internal::*,
    ipx_status::*,
    iterate::Iterate,
    kkt_solver::KKTSolver,
    maxvolume::Maxvolume,
    sparse_matrix::{dot_column, scatter_column},
    splitted_normal_matrix::SplittedNormalMatrix,
};

pub struct KKTSolverBasis<'a> {
    control: &'a Control,
    basis: &'a mut Basis,
    normal: SplittedNormalMatrix,
    scale: Vector,
    pub maxiter_: Int,
    pub iter_: Int,
    pub basis_changes_: Int,
}
impl<'a> KKTSolverBasis<'a> {
    pub fn new(control: &'a Control, basis: &'a mut Basis) -> Self {
        let size = (basis.model().rows() + basis.model().cols()) as usize;
        Self {
            control,
            basis,
            normal: SplittedNormalMatrix::default(),
            scale: vec![0.; size],
            maxiter_: -1,
            iter_: 0,
            basis_changes_: 0,
        }
    }
    fn drop_primal(&mut self, pt: &mut Iterate, info: &mut Info) {
        let basis = &mut self.basis;
        let m = basis.model().rows();
        let mut candidates = vec![];
        for &jb in &basis.basis_ {
            if basis.status_of(jb) != BASIC {
                continue;
            }
            let j = jb as usize;
            let (x, z) = if pt.xl()[j] <= pt.xu()[j] {
                (pt.xl()[j], pt.zl()[j])
            } else {
                (pt.xu()[j], pt.zu()[j])
            };
            if x < 0.01 * z && x <= self.control.ipm_drop_primal() {
                candidates.push(jb);
            }
        }
        if candidates.is_empty() {
            return;
        }
        let mut bt = IndexedVector::new(m);
        let mut row = IndexedVector::new(self.scale.len() as Int);
        let mut inv: Vector = basis
            .basis_
            .iter()
            .map(|&j| 1. / self.scale[j as usize])
            .collect();
        while let Some(&jb) = candidates.last() {
            let p = basis.position_of(jb) as usize;
            basis.tableau_row(jb, &mut bt, &mut row, true);
            let jn = search_pivot(&row, &self.scale, inv[p]);
            if jn >= 0 {
                let mut changed = false;
                info.errflag = basis.exchange_if_stable(jb, jn, row[jn], 1, &mut changed);
                if info.errflag != 0 {
                    return;
                }
                if !changed {
                    continue;
                }
                inv[p] = 1. / self.scale[jn as usize];
                info.updates_ipm += 1;
                self.basis_changes_ += 1;
            } else {
                let j = jb as usize;
                if pt.zl()[j] / pt.xl()[j] > pt.zu()[j] / pt.xu()[j] {
                    pt.make_implied_lb(jb);
                } else {
                    pt.make_implied_ub(jb);
                }
                basis.free_basic_variable(jb);
                inv[p] = 0.;
                self.scale[j] = f64::INFINITY;
                info.primal_dropped += 1;
            }
            candidates.pop();
        }
    }
    fn drop_dual(&mut self, pt: &mut Iterate, info: &mut Info) {
        let basis = &mut self.basis;
        let mut candidates = vec![];
        for j in 0..self.scale.len() {
            if basis.status_of(j as Int) != NONBASIC {
                continue;
            }
            let (x, z) = if pt.zl()[j] >= pt.zu()[j] {
                (pt.xl()[j], pt.zl()[j])
            } else {
                (pt.xu()[j], pt.zu()[j])
            };
            if z < 0.01 * x && z <= self.control.ipm_drop_dual() {
                candidates.push(j as Int);
            }
        }
        if candidates.is_empty() {
            return;
        }
        let mut f = IndexedVector::new(basis.model().rows());
        let mut inv: Vector = basis
            .basis_
            .iter()
            .map(|&j| 1. / self.scale[j as usize])
            .collect();
        while let Some(&jn) = candidates.last() {
            basis.solve_for_update_into(jn, &mut f);
            let p = search_pivot(&f, &inv, self.scale[jn as usize]);
            if p >= 0 {
                let mut changed = false;
                info.errflag = basis.exchange_if_stable(basis.at(p), jn, f[p], -1, &mut changed);
                if info.errflag != 0 {
                    return;
                }
                if !changed {
                    continue;
                }
                inv[p as usize] = 1. / self.scale[jn as usize];
                info.updates_ipm += 1;
                self.basis_changes_ += 1;
            } else {
                pt.make_fixed(jn);
                basis.fix_nonbasic_variable(jn);
                self.scale[jn as usize] = 0.;
                info.dual_dropped += 1;
            }
            candidates.pop();
        }
    }
}
fn search_pivot(row: &IndexedVector, d: &[f64], s: f64) -> Int {
    let (mut pos, mut best) = (-1, 2.);
    for_each_nonzero(row, |j, x| {
        if x.abs() > 1e-7 {
            let v = x.abs() * d[j as usize] * s;
            if v > best {
                pos = j;
                best = v;
            }
        }
    });
    pos
}
impl KKTSolver for KKTSolverBasis<'_> {
    fn _factorize(&mut self, pt: Option<&mut Iterate>, info: &mut Info) {
        let pt = pt.unwrap();
        info.errflag = 0;
        self.iter_ = 0;
        self.basis_changes_ = 0;
        for (j, d) in self.scale.iter_mut().enumerate() {
            *d = pt.scaling_factor(j as Int);
        }
        if pt.pobjective() >= pt.dobjective() {
            self.drop_primal(pt, info);
            if info.errflag != 0 {
                return;
            }
            self.drop_dual(pt, info);
            if info.errflag != 0 {
                return;
            }
        }
        let mut vol = Maxvolume::default();
        info.errflag = vol.run(self.control, &self.scale, self.basis);
        info.updates_ipm += vol.updates;
        info.time_maxvol += vol.time;
        self.basis_changes_ += vol.updates;
        if info.errflag != 0 {
            return;
        }
        if !self.basis.factorization_is_fresh() {
            info.errflag = self.basis.factorize(true);
            if info.errflag != 0 {
                return;
            }
        }
        self.normal.prepare(self.basis, &self.scale);
    }
    fn _solve(
        &mut self,
        a: &[f64],
        b: &[f64],
        tol: f64,
        x: &mut [f64],
        y: &mut [f64],
        info: &mut Info,
    ) {
        let basis = &self.basis;
        let ai = basis.model().ai();
        let m = b.len();
        let d = &self.scale;
        let mut rhs = vec![0.; m];
        let mut work = vec![0.; m];
        info.errflag = 0;
        let mut free = false;
        for (p, &j) in basis.basis_.iter().enumerate() {
            if basis.status_of(j) == BASIC_FREE {
                work[p] = a[j as usize];
                free = true;
            }
        }
        if free {
            basis.solve_dense_inplace(&mut work, b'T');
        }
        for j in 0..d.len() {
            if basis.status_of(j as Int) == NONBASIC {
                let d2 = d[j] * d[j];
                let alpha = if free {
                    (a[j] - dot_column(ai, j as Int, &work)) * d2
                } else {
                    d2 * a[j]
                };
                scatter_column(ai, j as Int, alpha, &mut rhs);
            }
        }
        basis.solve_dense_inplace(&mut rhs, b'N');
        basis.solve_dense(b, &mut work, b'N');
        for (p, &jb) in basis.basis_.iter().enumerate() {
            let j = jb as usize;
            rhs[p] = if basis.status_of(jb) == BASIC {
                (rhs[p] - work[p]) / d[j] + a[j] * d[j]
            } else {
                0.
            };
        }
        let normal = &mut self.normal;
        for k in 0..m {
            work[k] = rhs[normal.colperm[k] as usize];
        }
        normal.reset_time();
        let mut lhs = rhs;
        let mut cr = ConjugateResiduals::new(self.control);
        loop {
            lhs.fill(0.);
            cr.solve(normal, &work, tol, None, self.maxiter_, &mut lhs);
            info.kktiter2 += cr.iter();
            info.time_cr2 += cr.time();
            self.iter_ += cr.iter();
            if normal.precise
                || !matches!(
                    cr.errflag(),
                    IPX_ERROR_cr_matrix_not_posdef | IPX_ERROR_cr_iter_limit
                )
            {
                break;
            }
            normal.precise = true;
        }
        info.errflag = cr.errflag();
        info.time_cr2_NNt += normal.time_nnt;
        info.time_cr2_B += normal.time_b;
        info.time_cr2_Bt += normal.time_bt;
        for k in 0..m {
            y[normal.colperm[k] as usize] = lhs[k];
        }
        for (p, &jb) in basis.basis_.iter().enumerate() {
            let j = jb as usize;
            if basis.status_of(jb) == BASIC {
                y[p] /= d[j];
            } else {
                y[p] = a[j];
            }
        }
        basis.solve_dense_inplace(y, b'T');
        work.copy_from_slice(b);
        for j in 0..d.len() {
            x[j] = 0.;
            if basis.status_of(j as Int) == NONBASIC {
                x[j] = (a[j] - dot_column(ai, j as Int, y)) * (d[j] * d[j]);
                scatter_column(ai, j as Int, -x[j], &mut work);
            }
        }
        basis.solve_dense_inplace(&mut work, b'N');
        for (p, &j) in basis.basis_.iter().enumerate() {
            x[j as usize] = work[p];
        }
    }
}

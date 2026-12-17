//! Port of `highs/ipm/ipx/maxvolume.cc`, `highs/ipm/ipx/maxvolume.h`.

use super::{
    basis::*, control::Control, indexed_vector::*, ipx_internal::*, sparse_matrix::dot_column,
    timer::Timer, utils::sortperm,
};

#[derive(Default)]
pub struct Maxvolume {
    pub updates: Int,
    pub skipped: Int,
    pub passes: Int,
    pub slices: Int,
    pub volinc: f64,
    pub time: f64,
    pub tblnnz: Int,
    pub tblmax: f64,
    pub frobnorm_squared: f64,
}

fn find_largest(weights: &[f64]) -> Vec<Int> {
    let (mut first, mut second) = (0, 0);
    let (mut a, mut b) = (0., 0.);
    for (j, w) in weights.iter().enumerate() {
        let w = w.abs();
        if w > a {
            b = a;
            a = w;
            second = first;
            first = j as Int;
        } else if w > b {
            b = w;
            second = j as Int;
        }
    }
    vec![second, first]
}

impl Maxvolume {
    pub fn run(&mut self, c: &Control, scale: &[f64], basis: &mut Basis) -> Int {
        let t = Timer::default();
        *self = Self::default();
        let mut inv: Vector = basis
            .basis_
            .iter()
            .map(|&j| {
                if basis.status_of(j) == BASIC {
                    1. / scale[j as usize]
                } else {
                    0.
                }
            })
            .collect();
        let err = if c.update_heuristic() == 0 {
            self.run_sequential(c, scale, basis, &mut inv)
        } else {
            self.run_heuristic(c, scale, basis, &mut inv)
        };
        self.time = t.elapsed();
        err
    }
    fn run_sequential(
        &mut self,
        c: &Control,
        scale: &[f64],
        basis: &mut Basis,
        inv: &mut [f64],
    ) -> Int {
        let mut f = IndexedVector::new(basis.model().rows());
        let mut err = 0;
        while self.passes < c.maxpasses() || c.maxpasses() < 0 {
            self.tblnnz = 0;
            self.tblmax = 0.;
            self.frobnorm_squared = 0.;
            let before = self.updates;
            let mut candidates = sortperm(scale.len() as Int, Some(scale), false);
            while let Some(&j) = candidates.last() {
                let d = scale[j as usize];
                if d == 0. {
                    break;
                }
                if basis.status_of(j) != NONBASIC {
                    candidates.pop();
                    continue;
                }
                err = c.interrupt_check(-1);
                if err != 0 {
                    break;
                }
                basis.solve_for_update_into(j, &mut f);
                let (mut pos, mut vmax) = (-1, 0.);
                for_each_nonzero(&f, |p, x| {
                    let v = x.abs() * inv[p as usize] * d;
                    if v > vmax {
                        vmax = v;
                        pos = p;
                    }
                    self.tblnnz += (v != 0.) as Int;
                    self.frobnorm_squared += v * v;
                });
                self.tblmax = self.tblmax.max(vmax);
                if vmax <= c.volume_tol().max(1.) {
                    self.skipped += 1;
                    candidates.pop();
                    continue;
                }
                let mut changed = false;
                err = basis.exchange_if_stable(basis.at(pos), j, f[pos], -1, &mut changed);
                if err != 0 {
                    break;
                }
                if !changed {
                    continue;
                }
                inv[pos as usize] = 1. / d;
                self.updates += 1;
                self.volinc += vmax.log2();
                candidates.pop();
            }
            self.passes += 1;
            if self.updates == before || err != 0 {
                break;
            }
        }
        err
    }
    fn run_heuristic(
        &mut self,
        c: &Control,
        scale: &[f64],
        basis: &mut Basis,
        inv: &mut [f64],
    ) -> Int {
        let m = basis.model().rows();
        let size = scale.len();
        self.slices = (5 + (m / c.rows_per_slice()).max(0)).min(m);
        self.passes = -1;
        let mut d: Vector = (0..size)
            .map(|j| {
                if basis.status_of(j as Int) == NONBASIC {
                    scale[j]
                } else {
                    0.
                }
            })
            .collect();
        let perm = sortperm(m, Some(inv), false);
        let mut used = vec![false; m as usize];
        let mut work = vec![0.; m as usize];
        let mut w = vec![0.; size];
        let mut lhs = IndexedVector::new(m);
        let mut row = IndexedVector::new(size as Int);
        for s in 0..self.slices {
            for (i, &p) in perm.iter().enumerate() {
                used[p as usize] = i as Int % self.slices == s;
            }
            for p in 0..work.len() {
                work[p] = if used[p] { inv[p] } else { 0. };
            }
            basis.solve_dense_inplace(&mut work, b'T');
            for j in 0..size {
                w[j] = if d[j] != 0. {
                    dot_column(basis.model().ai(), j as Int, &work) * d[j]
                } else {
                    0.
                };
            }
            let mut candidates = vec![];
            let mut skipped = 0;
            loop {
                if candidates.is_empty() {
                    candidates = find_largest(&w);
                }
                let jn = *candidates.last().unwrap();
                let j = jn as usize;
                if w[j] == 0. {
                    break;
                }
                let err = c.interrupt_check(-1);
                if err != 0 {
                    return err;
                }
                basis.solve_for_update_into(jn, &mut lhs);
                let (mut pos, mut vmax) = (0, 0.);
                for_each_nonzero_mut(&mut lhs, |p, x| {
                    let scaled = *x * d[j] * inv[p as usize];
                    if scaled.abs() > vmax && x.abs() > 1e-7 {
                        vmax = scaled.abs();
                        pos = p;
                    }
                    *x = scaled;
                });
                let vmax = lhs[pos].abs();
                if vmax <= c.volume_tol().max(1.) {
                    w[j] = 0.;
                    d[j] = 0.;
                    candidates.pop();
                    skipped += 1;
                    if skipped > c.maxskip_updates() && c.maxskip_updates() >= 0 {
                        break;
                    }
                    continue;
                }
                let mut recomputed = 0.;
                for_each_nonzero(&lhs, |p, x| {
                    if used[p as usize] {
                        recomputed += x;
                    }
                });
                let jb = basis.at(pos);
                basis.tableau_row(jb, &mut lhs, &mut row, true);
                let pivot = row[jn];
                let mut changed = false;
                let err = basis.exchange_if_stable(jb, jn, pivot, 0, &mut changed);
                if err != 0 {
                    return err;
                }
                if !changed {
                    continue;
                }
                self.updates += 1;
                self.volinc += vmax.log2();
                let p = pos as usize;
                let dn = d[j];
                let dbinv = inv[p];
                d[jb as usize] = 1. / dbinv;
                inv[p] = 1. / dn;
                d[j] = 0.;
                let indicator = if used[p] { 1. } else { 0. };
                let alpha = (indicator - recomputed) / (dn * pivot);
                for_each_nonzero(&row, |k, x| w[k as usize] += alpha * x * d[k as usize]);
                w[jb as usize] = indicator + alpha / dbinv;
                w[j] = 0.;
                candidates.clear();
            }
            self.skipped += skipped;
        }
        0
    }
}

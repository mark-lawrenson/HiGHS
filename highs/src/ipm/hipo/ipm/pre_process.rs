//! Port of `highs/ipm/hipo/ipm/PreProcess.cpp`, `highs/ipm/hipo/ipm/PreProcess.h`.
use super::super::auxiliary::int_config::Int;
use super::{model::Model, parameters::*};
use crate::model::highs_hessian_utils::complete_hessian;
use crate::util::highs_utils::{HighsIndexCollection, create_by_set};
use std::collections::BTreeMap;
use std::f64::INFINITY as INF;

#[derive(Default, Clone)]
pub struct PreprocessorPoint {
    pub x: Vec<f64>,
    pub xl: Vec<f64>,
    pub xu: Vec<f64>,
    pub slack: Vec<f64>,
    pub y: Vec<f64>,
    pub zl: Vec<f64>,
    pub zu: Vec<f64>,
}
#[derive(Default)]
pub struct FixedVarsData {
    pub c: f64,
    pub a: Vec<(Int, f64)>,
    pub q: Vec<(Int, f64)>,
}

// The action stack always has the same five entries, in this order.
#[derive(Default)]
pub struct Preprocessor {
    pub fixed_at: Vec<f64>,
    pub data: BTreeMap<Int, FixedVarsData>,
    pub rows_shift: Vec<Int>,
    pub b_pre: Vec<f64>,
    pub n_pre_slacks: Int,
}

fn round_to_power_of_2(d: f64) -> f64 {
    // The scaling limits guarantee a positive normal double. Round the
    // exponent up only if the mantissa has nonzero fraction bits.
    let mask = (1u64 << 52) - 1;
    f64::from_bits((d.to_bits() + mask) & !mask)
}

impl Preprocessor {
    pub fn apply(model: &mut Model) -> Self {
        let mut p = Self::default();
        p.fixed_vars(model);
        p.empty_rows(model);
        Self::scaling(model);
        p.formulation(model);
        model.free_variables_.clear();
        for i in 0..model.n_ as usize {
            if !model.has_lb(i) && !model.has_ub(i) && model.lower_[i] != model.upper_[i] {
                model.free_variables_.push(i as Int);
                model.lower_[i] = -kFreeVarsInitialBound;
                model.upper_[i] = kFreeVarsInitialBound;
            }
        }
        p
    }
    fn fixed_vars(&mut self, model: &mut Model) {
        let n = model.n_ as usize;
        let qp = model.qp();
        let Model {
            a_: a,
            q_: q,
            b_: b,
            c_: c,
            lower_: lower,
            upper_: upper,
            offset_: offset,
            ..
        } = model;
        let mut fixed_vars = 0;
        for j in 0..n {
            if lower[j] == upper[j] {
                fixed_vars += 1;
            }
            self.data.entry(j as Int).or_default().c = c[j];
        }
        if fixed_vars == 0 || fixed_vars == model.n_ {
            return;
        }
        self.fixed_at = vec![INF; n];
        let mut remove = vec![];
        for j in 0..n {
            if lower[j] != upper[j] {
                continue;
            }
            let xcol = lower[j];
            self.fixed_at[j] = xcol;
            remove.push(j as Int);
            let dataj = self.data.get_mut(&(j as Int)).unwrap();
            *offset += dataj.c * xcol;
            if qp {
                *offset += 0.5 * q.diag(j as Int) * xcol * xcol;
            }
            for el in a.start_[j] as usize..a.start_[j + 1] as usize {
                let row = a.index_[el];
                let val = a.value_[el];
                b[row as usize] -= val * xcol;
                dataj.a.push((row, val));
            }
            if qp {
                for col in 0..j {
                    for el in q.start_[col] as usize..q.start_[col + 1] as usize {
                        if q.index_[el] == j as Int {
                            c[col] += q.value_[el] * xcol;
                            dataj.q.push((col as Int, q.value_[el]));
                        }
                    }
                }
                for el in q.start_[j] as usize..q.start_[j + 1] as usize {
                    let row = q.index_[el];
                    c[row as usize] += q.value_[el] * xcol;
                    dataj.q.push((row, q.value_[el]));
                }
            }
        }
        let mut collection = HighsIndexCollection::default();
        create_by_set(&mut collection, fixed_vars, &remove, model.n_);
        a.delete_cols(&collection);
        if qp {
            q.delete_cols(&collection);
        }
        let mut to = 0;
        for i in 0..n {
            if self.fixed_at[i].is_finite() {
                continue;
            }
            c[to] = c[i];
            lower[to] = lower[i];
            upper[to] = upper[i];
            to += 1;
        }
        model.n_ -= fixed_vars;
        debug_assert_eq!(a.num_col_, model.n_);
        debug_assert!(!qp || q.dim_ == model.n_);
        c.truncate(to);
        lower.truncate(to);
        upper.truncate(to);
    }
    fn empty_rows(&mut self, model: &mut Model) {
        let a = &mut model.a_;
        let m = model.m_ as usize;
        self.b_pre = model.b_.clone();
        let mut entries = vec![0; m];
        for &row in &a.index_ {
            entries[row as usize] += 1;
        }
        // An empty row states 0 <= b, 0 >= b or 0 = b. Removing it is only
        // right when that holds, so record by how much it fails.
        let empty = entries.iter().filter(|&&v| v == 0).count();
        model.empty_row_violation_ = 0.0;
        for i in 0..m {
            if entries[i] > 0 {
                continue;
            }
            let violation = match model.constraints_[i] {
                b'<' => -model.b_[i],
                b'>' => model.b_[i],
                _ => model.b_[i].abs(),
            };
            model.empty_row_violation_ = model.empty_row_violation_.max(violation);
        }
        if empty == 0 {
            return;
        }
        self.rows_shift = vec![0; m];
        for i in 0..m {
            if entries[i] == 0 {
                for s in &mut self.rows_shift[i + 1..] {
                    *s += 1;
                }
                self.rows_shift[i] = -1;
            }
        }
        for row in &mut a.index_ {
            *row -= self.rows_shift[*row as usize];
        }
        a.num_row_ -= empty as Int;
        for i in 0..m {
            if self.rows_shift[i] == -1 {
                continue;
            }
            let pos = i - self.rows_shift[i] as usize;
            model.b_[pos] = model.b_[i];
            model.constraints_[pos] = model.constraints_[i];
        }
        model.b_.truncate(m - empty);
        model.constraints_.truncate(m - empty);
        model.m_ = a.num_row_;
    }
    fn scaling(model: &mut Model) {
        let (n, m) = (model.n_ as usize, model.m_ as usize);
        let qp = model.qp();
        let Model {
            a_: a,
            q_: q,
            b_: b,
            c_: c,
            lower_: lower,
            upper_: upper,
            colscale_: cs,
            rowscale_: rs,
            ..
        } = model;
        *cs = vec![1.; n];
        *rs = vec![1.; m];
        for _ in 0..10 {
            for rows in [true, false] {
                let mut norm = vec![0_f64; if rows { m } else { n }];
                for col in 0..n {
                    for el in a.start_[col] as usize..a.start_[col + 1] as usize {
                        let row = a.index_[el] as usize;
                        let value = a.value_[el] * cs[col] * rs[row];
                        let i = if rows { row } else { col };
                        norm[i] = norm[i].max(value.abs());
                    }
                }
                if rows {
                    for i in 0..m {
                        if norm[i] > 0. {
                            rs[i] *= 1. / norm[i].sqrt();
                        }
                        rs[i] = rs[i].clamp(kScalingSmallCoeff, kScalingLargeCoeff);
                    }
                } else {
                    for i in 0..n {
                        let mut coeff = 1. / norm[i].sqrt();
                        if qp {
                            let qii = q.diag(i as Int) * cs[i] * cs[i];
                            coeff = (coeff * 1. / qii.abs().sqrt()).sqrt();
                        }
                        if lower[i].is_finite() && upper[i].is_finite() {
                            let diff = (upper[i] / cs[i] - lower[i] / cs[i]).abs();
                            if diff / coeff < kScalingSmallBoundDiff {
                                coeff = (coeff * diff / kScalingSmallBoundDiff).sqrt();
                            }
                        }
                        if coeff.is_finite() {
                            cs[i] *= coeff;
                        }
                        cs[i] = cs[i].clamp(kScalingSmallCoeff, kScalingLargeCoeff);
                    }
                }
            }
        }
        if cs.iter().chain(rs.iter()).any(|v| !v.is_finite()) {
            cs.clear();
            rs.clear();
            return;
        }
        for v in cs.iter_mut().chain(rs.iter_mut()) {
            *v = round_to_power_of_2(v.clamp(kScalingSmallCoeff, kScalingLargeCoeff));
        }
        for i in 0..n {
            c[i] *= cs[i];
            lower[i] /= cs[i];
            upper[i] /= cs[i];
        }
        for i in 0..m {
            b[i] *= rs[i];
        }
        for col in 0..n {
            for el in a.start_[col] as usize..a.start_[col + 1] as usize {
                a.value_[el] *= rs[a.index_[el] as usize];
                a.value_[el] *= cs[col];
            }
        }
        if qp {
            for col in 0..q.dim_ as usize {
                for el in q.start_[col] as usize..q.start_[col + 1] as usize {
                    q.value_[el] *= cs[q.index_[el] as usize];
                    q.value_[el] *= cs[col];
                }
            }
        }
    }
    fn formulation(&mut self, model: &mut Model) {
        self.n_pre_slacks = model.n_;
        for i in 0..model.m_ as usize {
            let kind = model.constraints_[i];
            if kind == b'=' {
                continue;
            }
            model.n_ += 1;
            let (l, u) = if kind == b'>' { (-INF, 0.) } else { (0., INF) };
            model.lower_.push(l);
            model.upper_.push(u);
            model.c_.push(0.);
            model.a_.add_vec(1, &[i as Int], &[1.], 1.);
            if model.scaled() {
                model.colscale_.push(1.);
            }
        }
        if model.qp() {
            complete_hessian(model.n_, &mut model.q_);
        }
    }

    pub fn undo(&self, model: &Model, it: &PreprocessorPoint) -> PreprocessorPoint {
        let n = self.n_pre_slacks as usize;
        let m = model.m_ as usize;
        let mut p = PreprocessorPoint {
            x: it.x[..n].to_vec(),
            xl: it.xl[..n].to_vec(),
            xu: it.xu[..n].to_vec(),
            zl: it.zl[..n].to_vec(),
            zu: it.zu[..n].to_vec(),
            y: vec![0.; m],
            slack: vec![0.; m],
        };
        let reset_bounds = |p: &mut PreprocessorPoint| {
            for i in 0..n {
                if !model.has_lb(i) {
                    p.xl[i] = INF;
                    p.zl[i] = 0.;
                }
                if !model.has_ub(i) {
                    p.xu[i] = INF;
                    p.zu[i] = 0.;
                }
            }
            for &i in &model.free_variables_ {
                let i = i as usize;
                p.xl[i] = INF;
                p.zl[i] = 0.;
                p.xu[i] = INF;
                p.zu[i] = 0.;
            }
        };
        reset_bounds(&mut p);
        let mut pos = n;
        for i in 0..m {
            match model.constraints_[i] {
                b'=' => p.y[i] = it.y[i],
                b'>' => {
                    p.y[i] = it.zu[pos];
                    p.slack[i] = -it.xu[pos];
                    pos += 1;
                }
                b'<' => {
                    p.y[i] = -it.zl[pos];
                    p.slack[i] = it.xl[pos];
                    pos += 1;
                }
                _ => unreachable!(),
            }
        }
        if model.scaled() {
            for i in 0..n {
                let s = model.colscale_[i];
                p.x[i] *= s;
                p.xl[i] *= s;
                p.xu[i] *= s;
                p.zl[i] /= s;
                p.zu[i] /= s;
            }
            for i in 0..m {
                p.y[i] *= model.rowscale_[i];
                p.slack[i] /= model.rowscale_[i];
            }
            reset_bounds(&mut p);
        }
        if !self.rows_shift.is_empty() {
            let mut y = vec![0.; self.rows_shift.len()];
            let mut slack = self.b_pre.clone();
            let mut pos = 0;
            for (i, &shift) in self.rows_shift.iter().enumerate() {
                if shift == -1 {
                    continue;
                }
                y[i] = p.y[pos];
                slack[i] = p.slack[pos];
                pos += 1;
            }
            p.y = y;
            p.slack = slack;
        }
        if !self.fixed_at.is_empty() {
            for v in [&mut p.x, &mut p.xl, &mut p.xu, &mut p.zl, &mut p.zu] {
                let mut expanded = vec![0.; self.fixed_at.len()];
                let mut pos = 0;
                for (j, &x) in self.fixed_at.iter().enumerate() {
                    if !x.is_finite() {
                        expanded[j] = v[pos];
                        pos += 1;
                    }
                }
                *v = expanded;
            }
            for (j, &x) in self.fixed_at.iter().enumerate() {
                if x.is_finite() {
                    p.x[j] = x;
                }
            }
            for (j, &x) in self.fixed_at.iter().enumerate() {
                if !x.is_finite() {
                    continue;
                }
                let data = &self.data[&(j as Int)];
                let mut z = data.c;
                for &(row, val) in &data.a {
                    z -= val * p.y[row as usize];
                }
                if model.qp() {
                    for &(row, val) in &data.q {
                        z += val * p.x[row as usize];
                    }
                }
                if z >= 0. {
                    p.zl[j] = z;
                } else {
                    p.zu[j] = -z;
                }
            }
        }
        p
    }
}

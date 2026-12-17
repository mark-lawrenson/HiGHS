//! Port of `highs/qpsolver/quass.cpp`, `highs/qpsolver/quass.hpp`.
use crate::util::highs_int::HighsInt;
use super::{
    a_asm::QpHotstartInformation,
    basis::Basis,
    factor::CholeskyFactor,
    gradient::Gradient,
    instance::Instance,
    qpconst::{
        BasisStatus,
        QpModelStatus::{self, *},
    },
    qpvector::QpVector,
    ratiotest::ratiotest,
};
use crate::{
    lp_data::{h_const::*, highs_callback::HighsCallback},
    util::highs_timer::HighsTimer,
};

pub struct Quass {
    pub x: QpVector,
    pub rows: QpVector,
    pub dual: Vec<f64>,
    pub status: Vec<BasisStatus>,
    pub iterations: HighsInt,
    pub phase1: HighsInt,
}
impl Quass {
    pub fn new(n: HighsInt, m: HighsInt) -> Self {
        Self {
            x: QpVector::new(n),
            rows: QpVector::new(m),
            dual: vec![0.; (m + n) as usize],
            status: vec![BasisStatus::kInactive; (m + n) as usize],
            iterations: 0,
            phase1: 0,
        }
    }

    pub fn interrupt(&self, inst: &Instance, cb: &mut HighsCallback) -> bool {
        if cb.active[kCallbackQpInterrupt as usize] == 0 {
            return false;
        }
        cb.clear_highs_callback_output();
        cb.data_out.qpasm_iteration_count = self.iterations;
        cb.data_out.objective_function_value = inst.objval(&self.x);
        cb.callback_action(kCallbackQpInterrupt, "QP: interrupt")
    }

    pub fn solve(
        &mut self,
        inst: &mut Instance,
        start: QpHotstartInformation,
        timer: &HighsTimer,
        cb: &mut HighsCallback,
    ) -> Result<QpModelStatus, QpModelStatus> {
        let lp = inst.lp;
        let n = lp.num_col_;
        let m = lp.num_row_;
        let o = inst.options;
        let mut b = Basis::new(inst, &start);
        self.x = start.primal;
        inst.a.mat_vec(&self.x, &mut self.rows);
        let mut factor = CholeskyFactor::default();
        let mut grad = Gradient::recompute(inst, &self.x);
        let mut atfsep = b.inactive.is_empty();
        let mut qp = QpVector::new(n);
        let status = loop {
            if self.iterations >= o.qp_iteration_limit {
                break kIterationLimit;
            }
            if timer.read(0) >= o.time_limit {
                break kTimeLimit;
            }
            if self.interrupt(inst, cb) {
                return Ok(kInterrupt);
            }
            if b.inactive.len() as HighsInt > o.qp_nullspace_limit {
                return Err(kLargeNullspace);
            }
            if b.reinvert {
                b.rebuild();
                factor.recompute(inst, &b)?;
                grad = Gradient::recompute(inst, &self.x);
            }
            if grad.updates >= 100 {
                grad = Gradient::recompute(inst, &self.x);
            }
            let g = &grad.value;
            let mut p;
            let mut expansion = None;
            if atfsep {
                let id = b.price(inst, &b.ftran(g));
                if id < 0 {
                    break kOptimal;
                }
                self.iterations += 1;
                let yp = b.btran(&QpVector::unit(n, b.pos[id as usize]));
                let mut gyp = QpVector::new(n);
                inst.q.mat_vec(&yp, &mut gyp);
                let mut l = QpVector::new(0);
                if !b.inactive.is_empty() {
                    l = b.ztprod(&gyp);
                    factor.solve_l(inst, &b, &mut l)?;
                    let mut v = l.clone();
                    factor.solve_lt(&mut v);
                    v.resparsify();
                    p = b.zprod(&v);
                    if g.dot(&yp) < 0. {
                        p.saxpy2(-1., 1., &yp);
                    } else {
                        p.saxpy2(1., -1., &yp);
                    }
                } else {
                    p = yp.mul(-g.dot(&yp));
                }
                b.deactivate(id);
                expansion = Some((yp, gyp, l));
            } else {
                let mut g2 = b.ztprod(g).neg();
                g2.sanitize(1e-14);
                factor.solve(inst, &b, &mut g2)?;
                g2.sanitize(1e-14);
                p = b.zprod(&g2);
            }
            let mut rowmove = inst.a.mat_vec_new(&p);
            for &id in &b.active {
                if id >= m {
                    p.value[(id - m) as usize] = 0.;
                } else {
                    rowmove.value[id as usize] = 0.;
                }
            }
            inst.q.mat_vec(&p, &mut qp);
            let mut max_step = 1.;
            let mut zero = false;
            if let Some((yp, gyp, l)) = expansion {
                let curvature = p.dot(&qp);
                if curvature.abs() > 1e-7 {
                    let numerator = -p.dot(g);
                    max_step = if numerator < 0. {
                        0.
                    } else {
                        numerator / curvature
                    };
                    factor.expand(&yp, &gyp, &l, curvature)?;
                } else {
                    zero = true;
                    max_step = kHighsInf;
                }
            }
            if p.norm2() < 1e-11 || max_step == 0. {
                atfsep = true;
                continue;
            }
            self.iterations += 1;
            let (alpha, id, bound) = ratiotest(lp, &self.x, &self.rows, &p, &rowmove, max_step);
            if id >= 0 {
                let (d, pivot, aq) = if let Some(i) = b.inactive.iter().position(|&v| v == id) {
                    (QpVector::unit(b.inactive.len() as HighsInt, i as HighsInt), i, None)
                } else {
                    let (d, aq) = b.ztprod_packed(&b.atran.extractcol_new(id));
                    let mut pos = 0;
                    for &j in &d.index[..d.num_nz as usize] {
                        if d.value[j as usize].abs() > d.value[pos].abs() {
                            pos = j as usize;
                        }
                    }
                    if d.value[pos].abs() < 1e-12 {
                        return Err(kUndetermined);
                    }
                    (d, pos, Some(aq))
                };
                let drop = b.inactive[pivot];
                if zero {
                    factor.uptodate = false;
                } else {
                    factor.reduce(&d, pivot, aq.is_none());
                }
                if !b.activate(id, bound, drop, aq) {
                    return Err(kUndetermined);
                }
                if !b.inactive.is_empty() {
                    atfsep = false;
                }
            } else {
                if alpha == kHighsInf {
                    return Ok(kUnbounded);
                }
                atfsep = false;
            }
            self.x.saxpy(alpha, &p);
            self.rows.saxpy(alpha, &rowmove);
            grad.update(&qp, alpha);
        };
        if grad.updates >= 100 {
            grad = Gradient::recompute(inst, &self.x);
        }
        let lambda = b.ftran(&grad.value);
        for &id in &b.active {
            self.dual[id as usize] = lambda.value[b.pos[id as usize] as usize];
        }
        if b.inactive.is_empty() {
            self.x = b.recomputex(inst);
        }
        self.status = b.status;
        Ok(status)
    }
}

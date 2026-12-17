//! Port of `highs/qpsolver/pricing.hpp`.
use crate::util::highs_int::HighsInt;
use super::{basis::Basis, instance::Instance, qpconst::BasisStatus::*, qpvector::QpVector};
impl Basis {
    pub fn price(&self, inst: &Instance, lambda: &QpVector) -> HighsInt {
        let mut best = 0.;
        let mut id = -1;
        for &con in &self.active {
            if inst.is_equality(con) {
                continue;
            }
            let j = self.pos[con as usize] as usize;
            let v = lambda.value[j];
            let score = if self.strategy == 0 {
                v.abs()
            } else {
                v * v / self.weights[j]
            };
            if score > best
                && v.abs() > inst.options.dual_feasibility_tolerance
                && ((self.status[con as usize] == kActiveAtLower && v < 0.)
                    || (self.status[con as usize] == kActiveAtUpper && v > 0.))
            {
                best = score;
                id = con;
            }
        }
        id
    }
    pub fn update_weights(&mut self, aq: &QpVector, ep: &QpVector, p: usize) {
        let t = aq.value[p];
        match self.strategy {
            0 => (),
            2 => {
                let delta = self.ftran(aq);
                let wp = ep.dot(ep);
                for i in 0..self.weights.len() {
                    if i != p {
                        let v = aq.value[i];
                        self.weights[i] = self.weights[i] - 2. * (v / t) * delta.value[i]
                            + (v * v) / (t * t) * wp;
                    }
                }
                self.weights[p] = wp / (t * t);
            }
            _ => {
                let wp = self.weights[p];
                for (i, w) in self.weights.iter_mut().enumerate() {
                    if i == p {
                        *w = wp / (t * t);
                    } else {
                        *w += aq.value[i] * aq.value[i] / (t * t) * wp * wp;
                    }
                    if *w > 1e7 {
                        *w = 1.;
                    }
                }
            }
        }
    }
}

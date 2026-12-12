//! Port of `highs/presolve/HPresolveStrengthenIneq.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;

impl HPresolve {
    pub(super) fn strengthen_inequalities(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let mut terms = Vec::new();
        let mut costs = Vec::new();
        let mut upper = Vec::new();
        let mut indices = Vec::new();
        let mut cover = Vec::new();
        let mut coefs = Vec::new();
        let tol = self.primal_feastol;
        // SAFETY: the caller retains immutable options throughout presolve.
        let small = unsafe { (*self.options).small_matrix_value };
        for r in 0..self.rowsize.len() {
            let lp = self.model();
            let (lower, upper_side) = (lp.row_lower_[r], lp.row_upper_[r]);
            let limit = 1000.max((lp.num_col_ - self.num_deleted_cols) / 20);
            if self.rowsize[r] <= 1 || self.rowsize[r] > limit || (lower != -kHighsInf && upper_side != kHighsInf) {
                continue;
            }
            let (scale, side) = if lower != -kHighsInf {
                (-1., lower)
            } else {
                (1., upper_side)
            };
            let mut violation = HighsCDouble::from(-scale * side);
            let mut continuous = HighsCDouble::from(0.);
            let mut negligible = HighsCDouble::from(0.);
            terms.clear();
            costs.clear();
            upper.clear();
            indices.clear();
            let mut skip = false;
            for nz in self.get_row_vector(r) {
                let c = nz.index() as usize;
                let (lo, hi) = (lp.col_lower_[c], lp.col_upper_[c]);
                if lo == -kHighsInf || hi == kHighsInf {
                    skip = true;
                    break;
                }
                let weight = nz.value() * scale;
                let ub = HighsCDouble::from(hi) - HighsCDouble::from(lo);
                violation += HighsCDouble::from(if weight > 0. { hi } else { lo }) * weight;
                let contribution = weight.abs() * ub;
                if lp.integrality_[c] == HighsVarType::kContinuous {
                    continuous += contribution;
                } else if contribution <= tol {
                    negligible += contribution;
                } else {
                    indices.push(costs.len());
                    terms.push((c, weight > 0.));
                    costs.push(HighsCDouble::from(weight.abs()));
                    upper.push(ub);
                }
            }
            if r % 100 == 0 || 10 * self.rowsize[r] > limit {
                checked!(self.check_time_limit());
            }
            if skip {
                continue;
            }
            if violation <= tol {
                checked!(self.row_presolve(stack, r));
                continue;
            }

            let small_val = (100. * tol).max(tol * violation.to_f64());
            while violation - continuous - negligible > small_val && !indices.is_empty() {
                pdqsort_by(&mut indices, |&i, &j| (costs[i], i) > (costs[j], j));
                let mut lambda = violation - continuous - negligible;
                cover.clear();
                for &i in indices.iter().rev() {
                    let delta = upper[i] * costs[i];
                    if upper[i] <= 1000. && costs[i] > small_val && lambda - delta <= small_val {
                        cover.push(i);
                    } else {
                        lambda -= delta;
                    }
                }
                if cover.is_empty() || lambda <= small_val {
                    break;
                }
                let mut alpha = costs[cover[0]];
                for &i in &cover[1..] {
                    if if costs[i] <= 1e-3 || alpha <= 1e-3 {
                        costs[i] > alpha
                    } else {
                        costs[i] < alpha
                    } {
                        alpha = costs[i];
                    }
                }
                let rhs = (lambda / alpha - tol).ceil().max(HighsCDouble::from(1.));
                let mut slack = -rhs;
                let mut step = HighsCDouble::from(kHighsInf);
                coefs.clear();
                for &i in &cover {
                    let coef = (costs[i].min(lambda) / alpha - small).ceil().to_f64();
                    coefs.push(coef);
                    slack += upper[i] * coef;
                    step = step.min(costs[i] / coef);
                }
                step = step.min(violation / rhs);
                violation -= step * rhs;
                for (&i, &coef) in cover.iter().zip(&coefs) {
                    costs[i] -= step * coef;
                    if costs[i] * upper[i] <= tol {
                        if costs[i] > 0. {
                            negligible += costs[i] * upper[i];
                        }
                        costs[i] = HighsCDouble::from(0.);
                    }
                }
                indices.retain(|&i| costs[i] > 0.);
                if step * slack <= tol {
                    negligible += step * slack;
                } else {
                    indices.push(costs.len());
                    costs.push(step);
                    upper.push(slack);
                }
            }
            // Slack terms participate in later covers but have no entry in the original matrix.
            let threshold = (violation + tol).to_f64();
            indices.retain(|&i| i < terms.len() && costs[i].abs() > threshold);
            if indices.is_empty() {
                continue;
            }
            let mut rhs = HighsCDouble::from(side);
            for &i in &indices {
                let (c, complement) = terms[i];
                let delta = scale * (costs[i] - violation);
                if complement {
                    rhs -= delta * self.model().col_upper_[c];
                    self.add_to_matrix(r as HighsInt, c as HighsInt, (-delta).to_f64());
                } else {
                    rhs += delta * self.model().col_lower_[c];
                    self.add_to_matrix(r as HighsInt, c as HighsInt, delta.to_f64());
                }
            }
            let new_side = rhs.to_f64();
            if scale * new_side > scale * side {
                self.reset_bounds_from_row(r);
            }
            // SAFETY: the active MIP owns the LP and implication table during this pass.
            unsafe {
                let lp = &mut *self.model;
                if scale < 0. {
                    lp.row_lower_[r] = new_side;
                } else {
                    lp.row_upper_[r] = new_side;
                }
                (*self.mipsolver).mipdata_mut().implications.row_modified(r as HighsInt);
            }
        }
        Result::kOk
    }
}

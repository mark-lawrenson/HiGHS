//! Port of `highs/presolve/HPresolveStrengthenIneq.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;

impl HPresolve<'_> {
    /// `changeRowLower(row, lower)` then `changeRowUpper(row, upper)`.
    fn change_mip_sides(&mut self, r: usize, lower: f64, upper: f64) {
        self.change_row_lower(r, lower, false);
        self.change_row_upper(r, upper, false);
    }

    fn round_integer_row(&mut self, r: usize, positions: &[usize]) -> Result {
        let lp = self.model();
        let (lower, upper) = (lp.row_lower_[r], lp.row_upper_[r]);
        let small = self.options.small_matrix_value;
        let tol = self.primal_feastol;
        let mut vals = positions.iter().map(|&p| self.a_value[p]).collect::<Vec<_>>();
        let scale = HighsIntegers::integral_scale(
            &vals,
            if lower == -kHighsInf { tol } else { small },
            if upper == kHighsInf { tol } else { small },
        );
        if scale == 0. {
            if lower == -kHighsInf || upper == kHighsInf {
                self.round_shifted_row(r, positions, &vals, small);
            }
            return Result::kOk;
        }
        let mut lhs = HighsCDouble::from(lower);
        let mut rhs = HighsCDouble::from(upper);
        if lower.is_finite() {
            lhs *= scale;
        }
        if upper.is_finite() {
            rhs *= scale;
        }
        let (mut min_l, mut min_u, mut max) = (0f64, 0f64, 0f64);
        for (&p, v) in positions.iter().zip(&mut vals) {
            let scaled = HighsCDouble::from(*v) * scale;
            let rounded = (scaled + 0.5).floor();
            let delta = rounded - scaled;
            *v = rounded.to_f64();
            max = max.max(v.abs());
            let ub = lp.col_upper_[self.a_col[p] as usize];
            if delta < -small {
                if lower.is_finite() {
                    if ub == kHighsInf {
                        return Result::kOk;
                    }
                    lhs += ub * delta;
                }
                min_u = min_u.max(-delta.to_f64());
            } else if delta > small {
                if upper.is_finite() {
                    if ub == kHighsInf {
                        return Result::kOk;
                    }
                    rhs += ub * delta;
                }
                min_l = min_l.max(delta.to_f64());
            }
        }
        let lo = if lower.is_finite() { (lhs - tol).ceil() } else { lhs };
        let hi = if upper.is_finite() { (rhs + tol).floor() } else { rhs };
        if lower.is_finite() && upper.is_finite() && hi < lo - 0.5 {
            return Result::kPrimalInfeasible;
        }
        let l = lower.is_finite() && lo - lhs >= min_l - small;
        let u = upper.is_finite() && rhs - hi >= min_u - small;
        if !(l && u || l && upper == kHighsInf || u && lower == -kHighsInf) {
            return Result::kOk;
        }
        let large = max > 1000. && scale > 100.;
        if large && l && u {
            let (lo, hi) = (lo / scale, hi / scale);
            self.change_mip_sides(
                r,
                if lo > lower + tol { lo.to_f64() } else { lower },
                if hi < upper - tol { hi.to_f64() } else { upper },
            );
            return Result::kOk;
        }
        if large && !(u && rhs - hi < min_u - tol || l && lo - lhs < min_l - tol) {
            return Result::kOk;
        }
        let scalar = if large { scale } else { 1. };
        self.change_mip_sides(
            r,
            if lower.is_finite() {
                (lo / scalar).to_f64()
            } else {
                lower
            },
            if upper.is_finite() {
                (hi / scalar).to_f64()
            } else {
                upper
            },
        );
        for (&p, v) in positions.iter().zip(vals) {
            let delta = (HighsCDouble::from(v) / scalar - self.a_value[p]).to_f64();
            if !large || delta.abs() > small {
                self.add_to_matrix(r as HighsInt, self.a_col[p], delta);
            }
        }
        Result::kOk
    }

    fn round_shifted_row(&mut self, r: usize, positions: &[usize], vals: &[f64], small: f64) {
        let lp = self.model();
        let (lower, upper) = (lp.row_lower_[r], lp.row_upper_[r]);
        let dir = if upper.is_finite() { -1. } else { 1. };
        let mut rhs = HighsCDouble::from(if dir < 0. { -upper } else { lower });
        let (mut min, mut max) = (kHighsInf, 0f64);
        let mut shifts = Vec::new();
        for (&p, &a) in positions.iter().zip(vals) {
            let c = self.a_col[p] as usize;
            let bound = if dir * a < 0. {
                lp.col_upper_[c]
            } else {
                lp.col_lower_[c]
            };
            if !bound.is_finite() {
                return;
            }
            min = min.min(a.abs());
            max = max.max(a.abs());
            shifts.push(bound);
            rhs -= dir * a * HighsCDouble::from(bound);
        }
        let mut scales = vec![1.];
        if max / min <= 1e5 {
            for t in 1..=5 {
                let t = t as f64;
                scales.extend([t / max, t / min, (2. * t - 1.) / (2. * min)]);
            }
        }
        scales.sort_by(f64::total_cmp);
        scales.dedup();
        let mut rounded = vec![0.; vals.len()];
        'scales: for scale in scales {
            let scale = HighsCDouble::from(scale);
            let mut side = (rhs * scale - self.primal_feastol).ceil();
            if side <= self.primal_feastol {
                continue;
            }
            let ratio = rhs / side;
            let mut accept = false;
            for (v, &a) in rounded.iter_mut().zip(vals) {
                *v = (a.abs() * scale - kHighsTiny).ceil().to_f64();
                let threshold = (*v * ratio).to_f64();
                if a.abs() < threshold - small {
                    continue 'scales;
                }
                accept |= a.abs() > threshold + small;
            }
            if !accept {
                continue;
            }
            for i in 0..vals.len() {
                if dir * vals[i] < 0. {
                    rounded[i] = -rounded[i];
                }
                side += rounded[i] * HighsCDouble::from(shifts[i]);
                rounded[i] *= dir;
            }
            let side = (side * dir).to_f64();
            if dir < 0. {
                self.change_mip_sides(r, lower, side);
            } else {
                self.change_mip_sides(r, side, upper);
            }
            for (i, &p) in positions.iter().enumerate() {
                let delta = (HighsCDouble::from(rounded[i]) - vals[i]).to_f64();
                if delta.abs() > small {
                    self.add_to_matrix(r as HighsInt, self.a_col[p], delta);
                }
            }
            break;
        }
    }

    pub(super) fn tighten_mip_row(&mut self, stack: &mut HighsPostsolveStack, r: usize) -> Result {
        let row = r as HighsInt;
        let positions = self.get_row_positions(r);
        let integers = positions
            .iter()
            .filter(|&&p| self.model().integrality_[self.a_col[p] as usize] != HighsVarType::kContinuous)
            .count();
        if integers == 0 {
            return Result::kOk;
        }
        if integers == positions.len() {
            checked!(self.round_integer_row(r, &positions));
        }
        let (lower, upper) = (self.model().row_lower_[r], self.model().row_upper_[r]);
        let lo = self.implied_row_bounds.get_sum_lower(row, 0.);
        let hi = self.implied_row_bounds.get_sum_upper(row, 0.);
        if lo >= lower - self.primal_feastol && hi <= upper + self.primal_feastol {
            let on = self.start_rule(kPresolveRuleRedundantRow as HighsInt);
            stack.redundant_row(row);
            self.remove_row(r);
            self.stop_rule(kPresolveRuleRedundantRow as HighsInt, on);
            return self.check_limits(stack);
        }
        // Strengthening the coefficient of an integer column is valid only at
        // integral bounds of the column: it uses that a column below its upper
        // bound is at least one below it. An implied bound of an integer column
        // that is within the feasibility tolerance of its column bound is not
        // rounded into the column bound, so round it here, both in the bound on
        // the activity of the row and where the side of the row is shifted.
        let impl_bounds = |s: &Self, col: HighsInt| {
            let (lower, upper) = (
                s.implied_row_bounds.get_impl_var_lower(row, s.var_bounds(col)),
                s.implied_row_bounds.get_impl_var_upper(row, s.var_bounds(col)),
            );
            if s.model().integrality_[col as usize] == HighsVarType::kContinuous {
                return (lower, upper, lower, upper);
            }
            (lower, upper, (lower - s.primal_feastol).ceil(), (upper + s.primal_feastol).floor())
        };
        // the bound on the activity of the row (dir = 1: upper, -1: lower)
        // from the rounded bounds of its integer columns
        let activity_bound = |s: &Self, dir: f64, sum: f64| {
            let mut bound = HighsCDouble::from(sum);
            for &p in &positions {
                let val = s.a_value[p];
                let (lower, upper, int_lower, int_upper) = impl_bounds(s, s.a_col[p]);
                let delta = if dir * val > 0. { int_upper - upper } else { int_lower - lower };
                if delta != 0. {
                    bound += HighsCDouble::from(val) * delta;
                }
            }
            bound
        };
        let (dir, mut rhs, max) = if lower == -kHighsInf && hi.is_finite() {
            (1., HighsCDouble::from(upper), activity_bound(self, 1., hi) - upper)
        } else if upper == kHighsInf && lo.is_finite() {
            (-1., HighsCDouble::from(lower), lower - activity_bound(self, -1., lo))
        } else {
            return Result::kOk;
        };
        for &p in &positions {
            let col = self.a_col[p];
            let v = dir * self.a_value[p];
            if self.model().integrality_[col as usize] == HighsVarType::kContinuous {
                continue;
            }
            let (_, _, int_lower, int_upper) = impl_bounds(self, col);
            let (delta, bound) = if v > max + self.primal_feastol {
                (dir * (max - v), int_upper)
            } else if v < -max - self.primal_feastol {
                (-dir * (max + v), int_lower)
            } else {
                continue;
            };
            self.add_to_matrix(row, col, delta.to_f64());
            rhs += delta * bound;
        }
        if dir > 0. {
            self.change_mip_sides(r, lower, rhs.to_f64());
        } else {
            self.change_mip_sides(r, rhs.to_f64(), upper);
        }
        Result::kOk
    }

    pub(super) fn strengthen_inequalities(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let mut terms = Vec::new();
        let mut costs = Vec::new();
        let mut upper = Vec::new();
        let mut indices = Vec::new();
        let mut cover = Vec::new();
        let mut coefs = Vec::new();
        let tol = self.primal_feastol;
        let small = self.options.small_matrix_value;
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
            if scale < 0. {
                self.change_row_lower(r, new_side, false);
            } else {
                self.change_row_upper(r, new_side, false);
            }
        }
        Result::kOk
    }
}

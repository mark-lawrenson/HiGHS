//! Port of `highs/presolve/HPresolveDualFixing.cpp`.
use super::h_presolve::{HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;

impl HPresolve {
    pub(super) fn dual_fixing(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let on = self.start_rule(kPresolveRuleDualFixing);
        let result = self.dual_fixing_locks(stack, c);
        self.stop_rule(kPresolveRuleDualFixing, on);
        result
    }

    fn dual_fixing_locks(&mut self, stack: &mut HighsPostsolveStack, c: usize) -> Result {
        let lp = self.model();
        let (lb, ub, cost) = (lp.col_lower_[c], lp.col_upper_[c], lp.col_cost_[c]);
        if lb == ub {
            return Result::kOk;
        }
        let mut down = (cost < 0.) as usize;
        let mut up = (cost > 0.) as usize;
        let (mut down_row, mut up_row) = (-1, -1);
        for nz in self.get_column_vector(c) {
            let r = nz.index() as usize;
            let lhs = lp.row_lower_[r] != -kHighsInf;
            let rhs = lp.row_upper_[r] != kHighsInf;
            if if nz.value() > 0. { lhs } else { rhs } {
                down += 1;
                down_row = nz.index();
            }
            if if nz.value() > 0. { rhs } else { lhs } {
                up += 1;
                up_row = nz.index();
            }
            if up > 1 && down > 1 {
                break;
            }
        }
        // SAFETY: the options supplied to set_input outlive the presolve loop.
        let tol = unsafe { (*self.options).dual_feasibility_tolerance };
        if down == 0 || up == 0 {
            if down == 0 {
                if cost > tol || lb > -kHighsInf {
                    return self.fix_col_to_bound(stack, c, true);
                }
            } else if cost < -tol || ub < kHighsInf {
                return self.fix_col_to_bound(stack, c, false);
            }
            return Result::kOk;
        }
        for (locks, row) in [(down, down_row), (up, up_row)] {
            if locks != 1 || row < 0 {
                continue;
            }
            let r = row as usize;
            if self.model().row_lower_[r] != self.model().row_upper_[r] {
                continue;
            }
            if !self.single_equation_checked[r] {
                let result = self.handle_single_equation(stack, r);
                self.single_equation_checked[r] = true;
                self.num_single_equation_checked += 1;
                if result != Result::kOk || self.col_deleted[c] {
                    return result;
                }
            }
            break;
        }
        for dir in [1., -1.] {
            if dir * cost < 0. {
                continue;
            }
            let current = if dir > 0. { ub } else { lb };
            let mut bound = self.worst_case_bound(c, dir);
            if bound != -kHighsInf
                && (bound >= dir * current - self.primal_feastol || bound.abs() > self.primal_feastol / kHighsTiny)
            {
                continue;
            }
            let other = if dir > 0. { lb } else { -ub };
            bound = bound.max(other);
            if bound < dir * current - self.primal_feastol {
                if bound == other {
                    return self.fix_col_to_bound(stack, c, dir > 0.);
                }
                if self.model().integrality_[c] != HighsVarType::kContinuous {
                    return self.change_col_bound(c, dir * bound, dir < 0.);
                }
            }
            break;
        }
        Result::kOk
    }

    fn worst_case_bound(&self, c: usize, dir: f64) -> f64 {
        let lp = self.model();
        let mut bound = -kHighsInf;
        for nz in self.get_column_vector(c) {
            let (row, val) = (nz.index(), nz.value());
            let lhs = dir * val > 0.;
            let side = if lhs {
                lp.row_lower_[row as usize]
            } else {
                lp.row_upper_[row as usize]
            };
            if side.abs() == kHighsInf {
                continue;
            }
            let residual = if lhs {
                self.implied_row_bounds
                    .get_residual_sum_lower(row, c as HighsInt, val, -1, -kHighsInf, 0.)
            } else {
                self.implied_row_bounds
                    .get_residual_sum_upper(row, c as HighsInt, val, -1, -kHighsInf, 0.)
            };
            if residual.abs() == kHighsInf {
                return kHighsInf;
            }
            let mut b = dir * ((HighsCDouble::from(side) - HighsCDouble::from(residual)) / val).to_f64();
            if lp.integrality_[c] != HighsVarType::kContinuous {
                b = (b - self.primal_feastol / val.abs().max(1.)).ceil();
            }
            bound = bound.max(b);
        }
        bound
    }

    fn handle_single_equation(&mut self, stack: &mut HighsPostsolveStack, r: usize) -> Result {
        let lp = self.model();
        let check_column = |c: usize, d: f64| {
            if d * lp.col_cost_[c] < 0. {
                return false;
            }
            for nz in self.get_column_vector(c) {
                let i = nz.index() as usize;
                if i == r {
                    continue;
                }
                let (lo, hi) = (lp.row_lower_[i], lp.row_upper_[i]);
                if self.implied_row_bounds.get_sum_lower(nz.index(), 0.) >= lo - self.primal_feastol
                    && self.implied_row_bounds.get_sum_upper(nz.index(), 0.) <= hi + self.primal_feastol
                {
                    continue;
                }
                if lo != -kHighsInf && hi != kHighsInf {
                    return false;
                }
                let sign = if lo == -kHighsInf && hi != kHighsInf { 1. } else { -1. };
                if d * sign * nz.value() < 0. {
                    return false;
                }
            }
            true
        };
        let mut entries = Vec::with_capacity(self.rowsize[r] as usize);
        for nz in self.get_row_vector(r) {
            let (c, v) = (nz.index() as usize, nz.value());
            let mark = if check_column(c, v.signum()) {
                1.
            } else if check_column(c, -v.signum()) {
                -1.
            } else {
                0.
            };
            entries.push((c, v, mark));
        }
        'direction: for d in [1., -1.] {
            if !entries.iter().any(|&(_, _, m)| d * m < 0.) {
                continue;
            }
            let mut activity = [HighsCDouble::from(0.); 2];
            for &(c, v, m) in &entries {
                let sc = d * m > 0. && lp.integrality_[c] == HighsVarType::kContinuous;
                let bound = if (d * v > 0.) != sc {
                    lp.col_upper_[c]
                } else {
                    lp.col_lower_[c]
                };
                if bound.abs() == kHighsInf {
                    continue 'direction;
                }
                activity[sc as usize] += HighsCDouble::from(v) * bound;
            }
            if d * (activity[0] + activity[1]) > d * lp.row_lower_[r] + self.primal_feastol {
                continue;
            }
            for &(c, v, m) in &entries {
                if d * m >= 0. {
                    continue;
                }
                let result = self.fix_col_to_bound(stack, c, d * v < 0.);
                if result != Result::kOk {
                    return result;
                }
            }
            return Result::kOk;
        }
        Result::kOk
    }
}

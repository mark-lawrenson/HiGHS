//! Port of `highs/presolve/HPresolveSparsify.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::{HighsPostsolveStack, Nonzero};
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_splay::highs_splay;
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq)]
struct Scale(f64);

impl Eq for Scale {}
impl Ord for Scale {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&other.0).unwrap()
    }
}
impl PartialOrd for Scale {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl HPresolve {
    pub(super) fn find_nonzero(&mut self, r: usize, col: HighsInt) -> Option<usize> {
        if self.rowroot[r] == -1 {
            return None;
        }
        let root = highs_splay(&col, self.rowroot[r], &mut self.ar_left, &mut self.ar_right, |i| {
            self.a_col[i as usize]
        });
        self.rowroot[r] = root;
        (self.a_col[root as usize] == col).then_some(root as usize)
    }

    pub(super) fn sparsify(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let on = self.start_rule(kPresolveRuleSparsify);
        checked!(self.remove_row_singletons(stack));
        checked!(self.remove_doubleton_equations(stack));
        let equations: Vec<_> = self.equations.iter().map(|&(_, r)| r).collect();
        let min_value = self.primal_feastol.sqrt();
        // SAFETY: the caller keeps options alive throughout presolve.
        let small = unsafe { (*self.options).small_matrix_value };
        let mut targets = Vec::new();
        let mut scales = BTreeMap::<Scale, HighsInt>::new();
        for eq in equations {
            if self.row_deleted[eq] {
                continue;
            }
            let positions = self.get_row_positions(eq);
            let mut sparse = [(HighsInt::MAX, -1); 2];
            let mut continuous = true;
            for &p in &positions {
                let col = self.a_col[p];
                continuous &= self.model().integrality_[col as usize] != HighsVarType::kInteger;
                let len = self.colsize[col as usize];
                if len < sparse[0].0 {
                    sparse[1] = sparse[0];
                    sparse[0] = (len, col);
                } else if len < sparse[1].0 {
                    sparse[1] = (len, col);
                }
            }
            targets.clear();
            let first = sparse[0].1 as usize;
            for (pass, (_, pivot)) in sparse.into_iter().enumerate() {
                if pass == 1
                    && self.model().integrality_[first] == HighsVarType::kInteger
                    && self.model().col_upper_[first] - self.model().col_lower_[first] >= 1.5
                {
                    break;
                }
                let mut pos = self.colhead[pivot as usize];
                'candidate: while pos != -1 {
                    let i = pos as usize;
                    pos = self.a_next[i];
                    let r = self.a_row[i] as usize;
                    if r == eq {
                        continue;
                    }
                    let max_misses = if continuous
                        && !self.mipsolver.is_null()
                        && self
                            .get_row_positions(r)
                            .iter()
                            .any(|&p| self.model().integrality_[self.a_col[p] as usize] == HighsVarType::kInteger)
                    {
                        0
                    } else {
                        1
                    };
                    if pass == 1 && (max_misses == 0 || self.find_nonzero(r, sparse[0].1).is_some()) {
                        continue;
                    }
                    scales.clear();
                    let mut misses = 0;
                    for &p in &positions {
                        let col = self.a_col[p];
                        let cand = if col == pivot {
                            self.a_value[i]
                        } else if let Some(q) = self.find_nonzero(r, col) {
                            self.a_value[q]
                        } else {
                            let c = col as usize;
                            misses += 1;
                            if pass == 1
                                || misses > max_misses
                                || (self.model().integrality_[c] == HighsVarType::kInteger
                                    && self.model().col_upper_[c] - self.model().col_lower_[c] > 1.5)
                            {
                                continue 'candidate;
                            }
                            continue;
                        };
                        let val = self.a_value[p];
                        let scale = -cand / val;
                        if scale.abs() > 1e3 {
                            continue;
                        }
                        let tol = min_value / val.abs();
                        if let Some((&Scale(other), n)) = scales.range_mut(Scale(scale - tol)..).next() {
                            if (other - scale).abs() <= tol {
                                // Reject a nearby scale if it would leave a small but nonzero entry.
                                if *n != -1 {
                                    *n = if (other * val + cand).abs() <= small {
                                        *n + 1
                                    } else {
                                        -1
                                    };
                                }
                                continue;
                            }
                        }
                        scales.entry(Scale(scale)).or_insert(1);
                    }
                    let (mut best, mut count) = (0.0_f64, 0);
                    for (&Scale(scale), &n) in &scales {
                        if n > misses && (n > count || (n == count && scale.abs() < best.abs())) {
                            best = scale;
                            count = n;
                        }
                    }
                    if count > misses {
                        targets.push(Nonzero {
                            index: r as HighsInt,
                            value: best,
                        });
                    }
                }
            }
            if targets.is_empty() {
                continue;
            }
            stack.equality_row_additions(
                eq as HighsInt,
                positions.iter().map(|&p| (self.a_col[p], self.a_value[p])),
                &targets,
            );
            let rhs = self.model().row_lower_[eq];
            for target in &targets {
                let r = target.index as usize;
                let equation = self.equations.remove(&(self.rowsize[r], r));
                let delta = HighsCDouble::from(target.value) * rhs;
                // SAFETY: the LP is external and no matrix edit changes its row bound vectors.
                let lp = unsafe { &mut *self.model };
                if lp.row_lower_[r] != -kHighsInf {
                    lp.row_lower_[r] = (lp.row_lower_[r] + delta).to_f64();
                }
                if lp.row_upper_[r] != kHighsInf {
                    lp.row_upper_[r] = (lp.row_upper_[r] + delta).to_f64();
                }
                for &p in &positions {
                    self.add_to_matrix(target.index, self.a_col[p], target.value * self.a_value[p]);
                }
                if equation {
                    self.equations.insert((self.rowsize[r], r));
                }
            }
            checked!(self.check_limits(stack));
            checked!(self.remove_row_singletons(stack));
            checked!(self.remove_doubleton_equations(stack));
        }
        self.stop_rule(kPresolveRuleSparsify, on);
        Result::kOk
    }
}

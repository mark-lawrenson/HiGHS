//! Port of `highs/presolve/HPresolveEnumeration.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::ext::pdqsort::pdqsort::{pdqsort, pdqsort_by};
use crate::lp_data::h_const::{kHighsIInf, kHighsInf};
use crate::mip::highs_clique_table::CliqueVar;
use crate::mip::highs_domain::{HighsDomain, Reason};
use crate::mip::highs_domain_change::HighsBoundType::{kLower, kUpper};
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_random::HighsRandom;

const MAX_SIZE: usize = 8;
const MAX_ROWS: usize = 400;

#[derive(Clone)]
struct Candidate {
    key: (f64, f64, HighsInt, HighsInt),
    signature: u64,
    coincidences: usize,
    vars: Vec<HighsInt>,
}

impl HPresolve<'_> {
    pub(super) fn enumerate_solutions(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        let mut first = false;
        checked!(self.prepare_probing(stack, &mut first));
        let data = self.input.solver().mipdata();
        let domain = data.get_domain();
        let binary_row = |cols: &[HighsInt], dom: &HighsDomain| {
            let mut vars = Vec::with_capacity(MAX_SIZE);
            for &col in cols {
                if dom.is_fixed(col) {
                    continue;
                }
                if !dom.is_binary(col) || vars.len() >= MAX_SIZE {
                    return None;
                }
                vars.push(col);
            }
            pdqsort(&mut vars);
            (!vars.is_empty()).then_some(vars)
        };
        let mut random = HighsRandom::new(self.options.random_seed as HighsUInt);
        let mut rows = Vec::new();
        for row in 0..self.model().num_row_ {
            if domain.is_redundant_row(row) {
                continue;
            }
            let (cols, _) = data.get_row(row);
            let Some(vars) = binary_row(cols, domain) else {
                continue;
            };
            let (mut a, mut b) = (0, 0);
            let mut signature = 0u64;
            for &col in &vars {
                let score = self.compute_probing_score(col);
                a += score.0;
                b += score.1;
                signature |= 1u64 << (HighsHashHelpers::hash(&col) >> 58);
            }
            let n = vars.len() as f64;
            rows.push(Candidate {
                key: (-(a as f64) / n, -(b as f64) / n, random.integer(), row),
                signature,
                coincidences: vars.len() - signature.count_ones() as usize,
                vars,
            });
        }
        pdqsort_by(&mut rows, |a, b| a.key < b.key);
        let mut accepted = 0;
        for i in 0..rows.len().saturating_sub(1) {
            let (head, tail) = rows.split_at_mut(i + 1);
            let row = &head[i];
            if row.key.3 < 0 {
                continue;
            }
            accepted += 1;
            if accepted >= MAX_ROWS {
                break;
            }
            let mut active = 0;
            for other in tail {
                if other.key.3 < 0 {
                    continue;
                }
                active += 1;
                let n = row.vars.len().min(other.vars.len());
                let common = (row.signature & other.signature).count_ones() as usize;
                if common + row.coincidences.min(other.coincidences) < (51 * n).div_ceil(100) {
                    continue;
                }
                let overlap = row.vars.iter().filter(|v| other.vars.contains(v)).count();
                if 100 * overlap / n > 50 {
                    other.key.3 = -1;
                    active -= 1;
                }
            }
            if active <= 1 {
                break;
            }
        }
        rows.retain(|r| r.key.3 >= 0);
        rows.truncate(MAX_ROWS);

        let (table, mut data) = self.input.solver_mut().mipdata_mut().clique_extraction();
        let state = data.implications.state(data.updates.upper_limit, data.updates.parallel);
        let domain = data.domain;
        let mut lower = domain.col_lower_.clone();
        let mut upper = domain.col_upper_.clone();
        let mut worst = vec![(kHighsInf, -kHighsInf); lower.len()];
        let mut changed = Vec::new();
        let mut solutions = [[false; 1 << MAX_SIZE]; MAX_SIZE];
        let mut branches = Vec::with_capacity(MAX_SIZE);
        let mut fails = 0;
        for candidate in rows {
            let row = candidate.key.3;
            if domain.is_redundant_row(row) {
                continue;
            }
            let r = row as usize;
            let cols = &data.ar_index_[data.ar_start_[r] as usize..data.ar_start_[r + 1] as usize];
            let Some(vars) = binary_row(cols, domain) else {
                continue;
            };
            let (mut min_active, mut max_active) = (vars.len(), 0);
            let mut count = 0;
            'search: loop {
                if !domain.infeasible() {
                    if let Some(&col) = vars.iter().find(|&&j| !domain.is_fixed(j)) {
                        branches.push((domain.get_domain_change_stack().len(), domain.get_changed_cols().len()));
                        domain.change_bound_col(state.with_cliques(table), kUpper, col, 0., Reason::branching());
                        continue;
                    }
                    domain.propagate(state.with_cliques(table));
                    if !domain.infeasible() {
                        if count == 0 {
                            changed.extend_from_slice(domain.get_changed_cols());
                        }
                        let mut i = 0;
                        while i < changed.len() {
                            let col = changed[i];
                            let c = col as usize;
                            let (lo, hi) = &mut worst[c];
                            if count == 0 || domain.is_changed_col(col) {
                                *lo = lo.min(domain.col_lower_[c]);
                                *hi = hi.max(domain.col_upper_[c]);
                                if count == 0 || *lo > lower[c] || *hi < upper[c] {
                                    i += 1;
                                    continue;
                                }
                            }
                            worst[c] = (kHighsInf, -kHighsInf);
                            changed.swap_remove(i);
                        }
                        let mut active = 0;
                        for (i, &col) in vars.iter().enumerate() {
                            solutions[i][count] = domain.col_lower_[col as usize] != 0.;
                            active += solutions[i][count] as usize;
                        }
                        min_active = min_active.min(active);
                        max_active = max_active.max(active);
                        count += 1;
                    }
                }
                while let Some(&(pos, len)) = branches.last() {
                    let chg = domain.get_domain_change_stack()[pos];
                    domain.backtrack(data.updates.upper_limit);
                    domain.clear_changed_cols_from(len);
                    if chg.boundtype == kUpper {
                        domain.change_bound_col(state.with_cliques(table), kLower, chg.column, 1., Reason::branching());
                        continue 'search;
                    }
                    branches.pop();
                }
                break;
            }
            if count == 0 {
                return Result::kPrimalInfeasible;
            }
            let old = (
                domain.get_changed_cols().len(),
                table.num_cliques(),
                table.get_substitutions().len(),
            );
            if max_active == 1 || min_active == vars.len() - 1 {
                let mut clique = vars
                    .iter()
                    .map(|&j| CliqueVar::new(j, (max_active == 1) as HighsInt))
                    .collect::<Vec<_>>();
                table.add_clique(&mut data.updates, state, domain, &mut clique, min_active == max_active, kHighsIInf);
                if domain.infeasible() {
                    return Result::kPrimalInfeasible;
                }
            }
            for col in changed.drain(..) {
                let c = col as usize;
                let (lo, hi) = worst[c];
                if lo > domain.col_lower_[c] {
                    domain.change_bound_col(state.with_cliques(table), kLower, col, lo, Reason::unspecified());
                    if domain.infeasible() {
                        return Result::kPrimalInfeasible;
                    }
                }
                if hi < domain.col_upper_[c] {
                    domain.change_bound_col(state.with_cliques(table), kUpper, col, hi, Reason::unspecified());
                    if domain.infeasible() {
                        return Result::kPrimalInfeasible;
                    }
                }
                worst[c] = (kHighsInf, -kHighsInf);
            }
            for (i, &col) in vars.iter().enumerate() {
                for j in i + 1..vars.len() {
                    let same = solutions[i][..count] == solutions[j][..count];
                    if !same && (0..count).any(|s| solutions[i][s] == solutions[j][s]) {
                        continue;
                    }
                    let mut clique = [CliqueVar::new(col, 0), CliqueVar::new(vars[j], same as HighsInt)];
                    table.add_clique(&mut data.updates, state, domain, &mut clique, true, kHighsIInf);
                    if domain.infeasible() {
                        return Result::kPrimalInfeasible;
                    }
                }
            }
            let n = domain.get_changed_cols().len();
            for &col in domain.get_changed_cols() {
                let c = col as usize;
                lower[c] = domain.col_lower_[c];
                upper[c] = domain.col_upper_[c];
            }
            domain.clear_changed_cols();
            if old != (n, table.num_cliques(), table.get_substitutions().len()) {
                fails = 0;
            } else {
                fails += 1;
                if fails > 6 {
                    break;
                }
            }
        }
        checked!(self.finalise_probing(stack, first, &mut 0, &mut 0));
        self.check_limits(stack)
    }
}

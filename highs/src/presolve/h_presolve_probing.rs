//! Port of `highs/presolve/HPresolveProbing.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::ext::pdqsort::pdqsort::{pdqsort, pdqsort_by};
use crate::mip::highs_clique_table::CliqueVar;
use crate::util::highs_c_double::HighsCDouble;
use crate::lp_data::h_const::*;
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_random::HighsRandom;

impl HPresolve<'_> {
    pub(super) fn compute_probing_score(&self, col: HighsInt) -> (i64, HighsInt) {
        let table = &self.input.solver().mipdata().cliquetable;
        let up = table.get_num_implications_val(col, true);
        let down = table.get_num_implications_val(col, false);
        (
            (i64::from(up) * i64::from(down)).min(5000) / (1 + i64::from(self.num_probes[col as usize])),
            (up + down).min(100),
        )
    }

    pub(super) fn run_probing(&mut self, stack: &mut HighsPostsolveStack, enumerate: bool) -> Result {
        self.input.solver_mut().mipdata_mut().cliquetable.set_in_presolve_probing_flag(true);
        let result = if enumerate {
            self.enumerate_solutions(stack)
        } else {
            self.probe_binaries(stack)
        };
        self.input.solver_mut().mipdata_mut().cliquetable.set_in_presolve_probing_flag(false);
        result
    }

    fn probe_binaries(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        self.probing_early_abort = false;
        let old = self.num_probed;
        let mut first = false;
        checked!(self.prepare_probing(stack, &mut first));
        let options = self.options;
        let mip = self.input.solver();
        let submip = mip.solver.submip;
        let data = mip.mipdata();
        let domain = data.get_domain();
        let table = &data.cliquetable;
        let impls = &data.implications;
        let mut binaries = Vec::new();
        if !table.is_full() {
            let mut random = HighsRandom::new(options.random_seed as HighsUInt);
            for col in 0..self.model().num_col_ {
                if domain.is_binary(col) {
                    let (a, b) = self.compute_probing_score(col);
                    binaries.push((-a, -b, random.integer(), col));
                }
            }
        }
        if binaries.is_empty() {
            return self.check_limits(stack);
        }
        pdqsort(&mut binaries);
        let mut changed = 0;
        let mut count_fixed = |domain: &crate::mip::highs_domain::HighsDomain| {
            let cols = domain.get_changed_cols();
            let fixed = cols[changed..].iter().filter(|&&c| domain.is_fixed(c)).count();
            changed = cols.len();
            fixed as HighsInt
        };
        self.probing_num_del_col += count_fixed(domain);
        let start = self.probing_num_del_col;
        let cliques = table.num_cliques();
        let implications = impls.get_num_implications();
        let mut deleted = (impls.substitutions.len() + table.get_substitutions().len()) as HighsInt;
        let nz = (self.a_value.len() - self.freeslots.len()) as i64;
        let mut budget = table.num_neighbourhood_queries + (10 * nz).max(if submip { 0 } else { 100000 });
        let mut fail = 0;
        // collect up to 10 lifting opportunities per row
        let max_num_lift_opps = 100000usize.max(10 * self.model().num_row_ as usize);
        let lifting_level = self.input.solver().solver.options().mip_lifting_for_probing;
        // only search for lifting opportunities if at least 2 percent of the
        // variables in the problem are continuous
        if lifting_level != -1 && self.model_has_percentage_cont_vars(2) {
            let opps = std::sync::Arc::clone(&self.lifting_opportunities);
            opps.lock().unwrap().num = 0;
            self.input.solver_mut().mipdata_mut().implications.store_lifting_opportunity =
                Some(Box::new(move |row: HighsInt, col: HighsInt, val: HighsInt, coef: f64| {
                    if coef == 0.0 {
                        return;
                    }
                    let mut opps = opps.lock().unwrap();
                    let inserted = opps.rows.entry(row).or_default().insert_or_get((col, val), coef).1;
                    debug_assert!(inserted);
                    opps.num += 1;
                }));
        }
        let dual = self.allow_rule_[kPresolveRuleDualFixProbing as usize] && !submip;
        if dual {
            let domain = self.input.solver_mut().mipdata_mut().get_domain_mut();
            domain.recompute_locks();
        }
        for (_, _, _, col) in binaries {
            let data = self.input.solver().mipdata();
            let table = &data.cliquetable;
            if table.get_substitution(col).is_some() || !data.get_domain().is_binary(col) {
                continue;
            }
            if self.probing_time_limit_reached() {
                return Result::kStopped;
            }
            let tight = self.num_probed - old >= 2500;
            let size = (self.model().num_row_ + self.model().num_col_) / 20;
            self.probing_early_abort = deleted > if tight { size.min(1000) } else { size.max(1000) };
            let limit = (2 * nz).max(1000000);
            if self.probing_early_abort
                || table.is_full()
                || i64::from(table.num_cliques() - cliques) > limit
                || i64::from(data.implications.get_num_implications() - implications) > limit
                || table.num_neighbourhood_queries > budget
                || self.probing_contingent < self.num_probed
            {
                break;
            }
            let mut changes = 0;
            let before = table.num_cliques();
            let data = self.input.solver_mut().mipdata_mut();
            data.get_domain_mut().set_dual_fix_probing_active(dual);
            let probed = data.run_probing(col, &mut changes);
            let domain = &mut data.domains[0];
            domain.set_dual_fix_probing_active(false);
            if !probed {
                continue;
            }
            self.probing_contingent += i64::from(changes);
            let table = &data.cliquetable;
            let added = i64::from((table.num_cliques() - before).max(0));
            self.probing_num_del_col += count_fixed(domain);
            let new_deleted = self.probing_num_del_col - start
                + (data.implications.substitutions.len() + table.get_substitutions().len()) as HighsInt;
            if new_deleted > deleted {
                self.probing_contingent += i64::from(deleted);
                if !submip {
                    budget += 100 * i64::from(new_deleted + start) + 1000 * added;
                }
                deleted = new_deleted;
                fail = 0;
            } else if submip || added == 0 {
                budget -= if tight { 250 } else { 100 } * fail;
                fail += 1;
            } else {
                budget += 1000 * added;
                fail = 0;
            }
            self.num_probed += 1;
            self.num_probes[col as usize] = self.num_probes[col as usize].wrapping_add(1);
            // Stop collecting lifting opportunities if maximum is reached
            if self.lifting_opportunities.lock().unwrap().num >= max_num_lift_opps {
                data.implications.store_lifting_opportunity = None;
            }
            if data.domains[0].infeasible() {
                return Result::kPrimalInfeasible;
            }
        }
        let mut substituted = 0;
        let mut lifted = 0;
        checked!(self.finalise_probing(stack, first, &mut substituted, &mut lifted));
        self.probing_num_del_col += substituted;
        // lifting for probing
        if lifting_level != -1 {
            // only perform lifting if probing did not modify the problem so far
            if self.num_deleted_rows == 0 && self.num_deleted_cols == 0 && lifted == 0 {
                checked!(self.lifting_for_probing(stack));
            }
            // clear lifting opportunities
            self.lifting_opportunities.lock().unwrap().rows.clear();
            self.input.solver_mut().mipdata_mut().implications.store_lifting_opportunity = None;
        }
        self.check_limits(stack)
    }

    /// `modelHasPercentageContVars` of `runProbing`.
    fn model_has_percentage_cont_vars(&self, percentage: usize) -> bool {
        let (mut num_cols, mut num_cont_cols) = (0usize, 0usize);
        for col in 0..self.colsize.len() {
            if self.col_deleted[col] {
                continue;
            }
            num_cols += 1;
            if self.model().integrality_[col] == HighsVarType::kContinuous {
                num_cont_cols += 1;
            }
        }
        100 * num_cont_cols >= percentage * num_cols
    }

    /// `liftingForProbing`: lifting for probing as described by Achterberg
    /// et al. (2019) Presolve Reductions in Mixed Integer Programming.
    fn lifting_for_probing(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        type LiftingVar = (CliqueVar, f64);
        let mut liftingtable: Vec<(HighsInt, Vec<LiftingVar>, f64, HighsInt)> = Vec::new();
        let opportunities = std::mem::take(&mut self.lifting_opportunities.lock().unwrap().rows);
        liftingtable.reserve(opportunities.len());
        // remember overall best score
        let mut bestscoretotal = -kHighsInf;
        // is lifting allowed to add non-zeros?
        let fillallowed = self.input.solver().solver.options().mip_lifting_for_probing > 0;
        // clique variables ordered by (col, val) with (coefficient, position)
        let mut coefficients: std::collections::BTreeMap<(HighsInt, HighsInt), (f64, HighsInt)> =
            std::collections::BTreeMap::new();
        for (&row, htree) in &opportunities {
            let r = row as usize;
            if self.row_deleted[r] {
                continue;
            }
            // do not add non-zeros to dense rows
            let dense = self.rowsize[r] > 1000.max((self.model().num_col_ - self.num_deleted_cols) / 20);
            let mut isredundant = false;
            let mut entries = Vec::new();
            htree.for_each(|&(col, val), &coef| entries.push((col, val, coef)));
            for (col, val, coef) in entries {
                let pos = self.find_nonzero(r, col).map_or(-1, |p| p as HighsInt);
                isredundant = isredundant || htree.contains(&(col, 1 - val));
                if !dense
                    && (fillallowed || pos != -1)
                    && !self.col_deleted[col as usize]
                    && !self.input.solver().mipdata().get_domain().is_fixed(col)
                {
                    coefficients.insert((col, val), (coef, pos));
                }
            }
            // remove redundant rows
            if isredundant {
                stack.redundant_row(row);
                self.remove_row(r);
                coefficients.clear();
                checked!(self.check_limits(stack));
                continue;
            }
            // skip rows with empty coefficient map
            if coefficients.is_empty() {
                continue;
            }
            let mut bestclique: Vec<LiftingVar> = Vec::new();
            let mut bestscore = -kHighsInf;
            let mut bestnfill: HighsInt = 0;
            let compute_coeff_diff = |a_value: &[f64], newvalue: f64, nzpos: HighsInt| {
                (newvalue - if nzpos == -1 { 0.0 } else { a_value[nzpos as usize] }).abs()
            };
            let mut candidates: Vec<CliqueVar> = Vec::with_capacity(coefficients.len());
            for (&(col, val), &(coef, pos)) in &coefficients {
                let var = CliqueVar::new(col, val);
                candidates.push(var);
                // initialize best clique
                let score = compute_coeff_diff(&self.a_value, coef, pos);
                if score > bestscore {
                    bestscore = score;
                    bestnfill = if pos == -1 { 1 } else { 0 };
                    bestclique = vec![(var, coef)];
                }
            }
            if candidates.len() > 1 {
                // compute cliques
                let feastol = self.primal_feastol;
                let cliques = self
                    .input
                    .solver_mut()
                    .mipdata_mut()
                    .cliquetable
                    .compute_maximal_cliques(&candidates, feastol);
                // identify clique with highest score
                for clique in &cliques {
                    let mut score = HighsCDouble::from(0.0);
                    let mut nfill: HighsInt = 0;
                    for v in clique {
                        let (coef, pos) = coefficients[&(v.col(), v.val())];
                        score += compute_coeff_diff(&self.a_value, coef, pos);
                        if pos == -1 {
                            nfill += 1;
                        }
                    }
                    if score > bestscore {
                        bestscore = score.to_f64();
                        bestnfill = nfill;
                        bestclique.clear();
                        bestclique.reserve(clique.len());
                        for v in clique {
                            bestclique.push((*v, coefficients[&(v.col(), v.val())].0));
                        }
                    }
                }
            }
            // store best clique
            liftingtable.push((row, bestclique, bestscore, bestnfill));
            // std::max(bestscoretotal, bestscore)
            if bestscoretotal < bestscore {
                bestscoretotal = bestscore;
            }
            coefficients.clear();
        }
        // lambda for computing score
        let compute_overall_score = |score: f64, numelms: HighsInt, numfillin: HighsInt| {
            let weight = 0.5;
            weight * (score / bestscoretotal) + (1. - weight) * (numelms - numfillin) as f64 / numelms as f64
        };
        // sort according to score
        pdqsort_by(&mut liftingtable, |opp1, opp2| {
            let score1 = compute_overall_score(opp1.2, opp1.1.len() as HighsInt, opp1.3);
            let score2 = compute_overall_score(opp2.2, opp2.1.len() as HighsInt, opp2.3);
            if score1 == score2 { opp1.0 < opp2.0 } else { score1 > score2 }
        });
        // perform actual lifting
        let mut nfill = 0usize;
        let maxnfill = (10 * liftingtable.len()).max((self.a_value.len() - self.freeslots.len()) / 100);
        for (row, bestclique, _, newfill) in &liftingtable {
            // check against max. fill-in
            let newfill = *newfill as usize;
            if nfill + newfill > maxnfill {
                break;
            }
            nfill += newfill;
            // update matrix
            let mut update = HighsCDouble::from(0.0);
            for &(cliquevar, coeff) in bestclique {
                self.add_to_matrix(*row, cliquevar.col(), coeff);
                if cliquevar.val() == 0 {
                    update += coeff;
                }
            }
            // update left-hand / right-hand sides
            self.add_to_row_lower(*row as usize, update);
            self.add_to_row_upper(*row as usize, update);
        }
        Result::kOk
    }
}

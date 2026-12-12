//! Port of `highs/presolve/HPresolveProbingUtil.cpp`.
use super::h_presolve::{checked, HPresolve, Result};
use super::highs_postsolve_stack::{HighsPostsolveStack, RowType};
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;

impl HPresolve {
    pub(super) fn prepare_probing(&mut self, stack: &mut HighsPostsolveStack, first: &mut bool) -> Result {
        // SAFETY: the solver and its MIP data stay in place across shrink. Obtain
        // the replacement domain only after rebuilding the matrix.
        let solver = unsafe { &mut *self.mipsolver };
        *first = !solver.mipdata_mut().cliques_extracted;
        if *first {
            checked!(self.normalise_clique_rows(stack));
        }
        self.shrink_problem(stack);
        self.to_csc();
        if !self.ok_setup_presolve_data_structures() {
            return Result::kOutOfMemory;
        }
        let data = unsafe { &mut *solver.mipdata_ };
        data.cliquetable
            .set_max_entries((self.a_value.len() - self.freeslots.len()) as HighsInt);
        let huge = self.primal_feastol / kHighsTiny;
        for c in 0..self.colsize.len() {
            if self.impl_col_lower[c].abs() <= huge && self.impl_col_lower[c] > self.model().col_lower_[c] {
                checked!(self.change_col_bound(c, self.impl_col_lower[c], true));
            }
            if self.impl_col_upper[c].abs() <= huge && self.impl_col_upper[c] < self.model().col_upper_[c] {
                checked!(self.change_col_bound(c, self.impl_col_upper[c], false));
            }
        }
        data.setup_domain_propagation();
        let domain = &mut data.domains[0];
        domain.propagate();
        if domain.infeasible() {
            return Result::kPrimalInfeasible;
        }
        if *first {
            data.cliques_extracted = true;
            data.cliquetable.extract_cliques(solver, true);
            if domain.infeasible() {
                return Result::kPrimalInfeasible;
            }
            if data.upper_limit != kHighsInf {
                let limit = data.upper_limit;
                data.upper_limit -= self.model().offset_;
                data.cliquetable.extract_obj_cliques(solver);
                data.upper_limit = limit;
                if domain.infeasible() {
                    return Result::kPrimalInfeasible;
                }
            }
            domain.propagate();
            if domain.infeasible() {
                return Result::kPrimalInfeasible;
            }
        }
        data.cliquetable.cleanup_fixed(domain);
        if domain.infeasible() {
            return Result::kPrimalInfeasible;
        }
        Result::kOk
    }

    pub(super) fn finalise_probing(
        &mut self,
        stack: &mut HighsPostsolveStack,
        first: bool,
        substituted: &mut HighsInt,
        lifted: &mut HighsInt,
    ) -> Result {
        // SAFETY: the solver owns the domain and table until the next shrink.
        let solver = unsafe { &mut *self.mipsolver };
        let data = unsafe { &mut *solver.mipdata_ };
        let domain = &mut data.domains[0];
        let table = &mut data.cliquetable;
        table.cleanup_fixed(domain);
        if domain.infeasible() {
            return Result::kPrimalInfeasible;
        }
        if !first {
            table.extract_cliques(solver, false);
        }
        table.run_clique_merging(domain);
        if domain.infeasible() {
            return Result::kPrimalInfeasible;
        }
        for row in table.get_deleted_rows().drain(..) {
            if !self.row_deleted[row as usize] {
                self.remove_row(row as usize);
            }
        }
        for (row, var) in table.get_clique_extensions().drain(..) {
            let r = row as usize;
            if self.row_deleted[r] {
                continue;
            }
            *lifted += 1;
            debug_assert!(!self.col_deleted[var.col() as usize]);
            if var.val() == 0 {
                // SAFETY: only the row sides change; triplets live in HPresolve.
                let lp = unsafe { &mut *self.model };
                if lp.row_lower_[r] != -kHighsInf {
                    lp.row_lower_[r] -= 1.;
                }
                if lp.row_upper_[r] != kHighsInf {
                    lp.row_upper_[r] -= 1.;
                }
            }
            self.add_to_matrix(row, var.col(), if var.val() == 0 { -1. } else { 1. });
        }
        let before = self.num_deleted_cols;
        checked!(self.apply_conflict_graph_substitutions(stack, true));
        *substituted += self.num_deleted_cols - before;
        // Finish every fixing before checking limits: removed rows rely on them.
        for c in 0..self.colsize.len() {
            if self.col_deleted[c] {
                continue;
            }
            if self.model().col_lower_[c] < domain.col_lower_[c] {
                checked!(self.change_col_bound(c, domain.col_lower_[c], true));
            }
            if self.model().col_upper_[c] > domain.col_upper_[c] {
                checked!(self.change_col_bound(c, domain.col_upper_[c], false));
            }
            if domain.is_fixed(c as HighsInt) {
                let val = self.model().col_lower_[c];
                stack.removed_fixed_col(c as HighsInt, val, 0., []);
                checked!(self.remove_fixed_col(c, val));
            }
        }
        self.aggregate_var_bounds();
        self.check_limits(stack)
    }

    pub(super) fn apply_conflict_graph_substitutions(
        &mut self,
        stack: &mut HighsPostsolveStack,
        with_domain: bool,
    ) -> Result {
        // SAFETY: solver data outlives presolve. Copy substitutions before editing
        // columns since a substitution can itself update the clique table.
        let data = unsafe { &mut *(*self.mipsolver).mipdata_ };
        if with_domain {
            data.cliquetable.fix_substituted_cols(&mut data.domains[0]);
            if data.domains[0].infeasible() {
                return Result::kPrimalInfeasible;
            }
        }
        let mut apply = |col: HighsInt, stay: HighsInt, offset: f64, scale: f64| {
            let c = col as usize;
            if self.col_deleted[c] || self.col_deleted[stay as usize] || with_domain && data.domains[0].is_fixed(col) {
                return Result::kOk;
            }
            let lp = self.model();
            stack.doubleton_equation(
                -1,
                col,
                stay,
                1.,
                -scale,
                offset,
                lp.col_lower_[c],
                lp.col_upper_[c],
                0.,
                false,
                false,
                RowType::kEq,
                [],
            );
            self.substitute(c, stay as usize, offset, scale, None)
        };
        for s in std::mem::take(&mut data.implications.substitutions) {
            checked!(apply(s.substcol, s.staycol, s.offset, s.scale));
        }
        for s in data.cliquetable.get_substitutions().clone() {
            let (offset, scale) = if s.replace.val() == 0 { (1., -1.) } else { (0., 1.) };
            checked!(apply(s.substcol, s.replace.col(), offset, scale));
        }
        data.cliquetable.clear_substitutions();
        Result::kOk
    }

    pub fn normalise_clique_rows(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        // SAFETY: options are held by the MIP solver throughout probing.
        let small = unsafe { (*self.options).small_matrix_value };
        let mut coefs = Vec::new();
        let mut perm = Vec::new();
        'rows: for r in 0..self.rowsize.len() {
            if self.row_deleted[r] || self.rowsize[r] <= 1 {
                continue;
            }
            let row = r as HighsInt;
            let lp = self.model();
            let mut lhs = lp.row_lower_[r];
            let mut rhs = lp.row_upper_[r];
            if self.implied_row_bounds.get_sum_lower(row, 0.) >= lhs - self.primal_feastol {
                lhs = -kHighsInf;
            }
            if self.implied_row_bounds.get_sum_upper(row, 0.) <= rhs + self.primal_feastol {
                rhs = kHighsInf;
            }
            if lhs == -kHighsInf && rhs == kHighsInf {
                continue;
            }
            let positions = self.get_row_positions(r);
            coefs.clear();
            let (mut min, mut max) = (kHighsInf, -kHighsInf);
            let mut complements = 0;
            for &p in &positions {
                let c = self.a_col[p] as usize;
                if lp.integrality_[c] != HighsVarType::kInteger || lp.col_lower_[c] != 0. || lp.col_upper_[c] != 1. {
                    continue 'rows;
                }
                let v = self.a_value[p];
                min = min.min(v.abs());
                max = max.max(v.abs());
                coefs.push(v);
                if v < 0. {
                    complements += 1;
                }
            }
            if min == 1. && max == 1. && lp.row_upper_[r] == 1. - complements as f64 {
                continue;
            }
            if HighsCDouble::from(max) / HighsCDouble::from(min) > 1e5 {
                continue;
            }
            let mut scale = HighsIntegers::integral_scale(&coefs, small, small);
            if scale == 0. || scale > 1e3 {
                continue;
            }
            if rhs == kHighsInf {
                scale = -scale;
                std::mem::swap(&mut lhs, &mut rhs);
            }
            let mut update = HighsCDouble::from(0.);
            for coef in &mut coefs {
                *coef *= scale;
                if *coef < 0. {
                    update += HighsCDouble::from(*coef);
                }
            }
            if lhs.is_finite() {
                lhs = (lhs * scale - update - self.primal_feastol).ceil().to_f64();
            } else {
                lhs = -kHighsInf;
            }
            rhs = (rhs * scale - update + self.primal_feastol).floor().to_f64();
            let equation = lhs == rhs;
            if lhs > -kHighsInf && !equation {
                continue;
            }
            perm.clear();
            perm.extend(0..positions.len());
            pdqsort_by(&mut perm, |&a, &b| coefs[a].abs() > coefs[b].abs());
            let mut start = 0;
            for &j in &perm {
                if coefs[j].abs() <= rhs + self.primal_feastol {
                    break;
                }
                let result = self.fix_col_to_bound(stack, self.a_col[positions[j]] as usize, coefs[j] > 0.);
                if result != Result::kOk {
                    return result;
                }
                start += 1;
            }
            let n = perm.len();
            if n - start < 2 || coefs[perm[n - 2]].abs() + coefs[perm[n - 1]].abs() <= rhs + self.primal_feastol {
                continue;
            }
            if equation && (coefs[perm[start]].abs() != coefs[perm[n - 1]].abs() || coefs[perm[start]].abs() != rhs) {
                continue;
            }
            self.scale_stored_row(r, self.get_row_positions(r), scale, true);
            complements = 0;
            for &j in &perm[start..] {
                let p = positions[j];
                let delta = coefs[j].signum() - self.a_value[p];
                if delta != 0. {
                    self.add_to_matrix(row, self.a_col[p], delta);
                }
                if coefs[j] < 0. {
                    complements += 1;
                }
            }
            // SAFETY: the solver owns the model and no row sides are borrowed here.
            let lp = unsafe { &mut *self.model };
            lp.row_upper_[r] = 1. - complements as f64;
            if equation {
                lp.row_lower_[r] = lp.row_upper_[r];
            }
        }
        Result::kOk
    }
}

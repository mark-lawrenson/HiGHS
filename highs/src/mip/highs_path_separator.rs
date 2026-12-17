//! Port of `highs/mip/HighsPathSeparator.cpp`, `highs/mip/HighsPathSeparator.h`.
#![forbid(unsafe_code)]

use crate::lp_data::h_const::{kHighsInf, kHighsTiny};
use crate::mip::highs_cut_generation::HighsCutGeneration;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_separator::{kPathAggrSepaString, HighsSeparator, Separator, SeparatorDomain};
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_random::HighsRandom;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum RowType {
    #[default]
    kUnusuable,
    kGeq,
    kEq,
    kLeq,
}

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

const maxPathLen: usize = 6;

/// The C++ lambda `isRowInCurrentPath`.
fn is_row_in_current_path(current_path: &[HighsInt; maxPathLen], curr_path_len: usize, row: HighsInt) -> bool {
    current_path[..curr_path_len].iter().any(|&r| r == row)
}

/// The C++ lambda `skipCol`.
fn skip_col(
    col: HighsInt,
    col_arcs: &[(HighsInt, HighsInt)],
    arc_rows: &[(HighsInt, f64)],
    other_col_arcs: &[(HighsInt, HighsInt)],
    other_arc_rows: &[(HighsInt, f64)],
    current_path: &[HighsInt; maxPathLen],
    curr_path_len: usize,
    start_row: HighsInt,
    try_negated_scale: &mut bool,
) -> bool {
    let c = col as usize;
    let len = curr_path_len as HighsInt;
    if curr_path_len == 1 && !*try_negated_scale {
        if col_arcs[c].1 - col_arcs[c].0 <= len {
            for k in col_arcs[c].0..col_arcs[c].1 {
                if arc_rows[k as usize].0 != start_row {
                    *try_negated_scale = true;
                    break;
                }
            }
        } else {
            *try_negated_scale = true;
        }
    }

    if other_col_arcs[c].0 == other_col_arcs[c].1 {
        return true;
    }
    if other_col_arcs[c].1 - other_col_arcs[c].0 <= len {
        for k in other_col_arcs[c].0..other_col_arcs[c].1 {
            if !is_row_in_current_path(current_path, curr_path_len, other_arc_rows[k as usize].0) {
                return false;
            }
        }
        return true;
    }
    false
}

/// The C++ lambda `findRow`: returns (row, weight).
fn find_row(
    randgen: &mut HighsRandom,
    best_arc_col: HighsInt,
    val: f64,
    col_arcs: &[(HighsInt, HighsInt)],
    arc_rows: &[(HighsInt, f64)],
    current_path: &[HighsInt; maxPathLen],
    curr_path_len: usize,
    min_weight: f64,
    max_weight: f64,
) -> Option<(HighsInt, f64)> {
    let check_weight = |w: f64| {
        let w = w.abs();
        w <= max_weight && w >= min_weight
    };
    let (first, second) = col_arcs[best_arc_col as usize];
    let arc_row = randgen.integer_min_sup(first, second);
    let try_row = |k: HighsInt| -> Option<(HighsInt, f64)> {
        let r = arc_rows[k as usize].0;
        let w = -val / arc_rows[k as usize].1;
        if !is_row_in_current_path(current_path, curr_path_len, r) && check_weight(w) {
            Some((r, w))
        } else {
            None
        }
    };
    if let Some(x) = try_row(arc_row) {
        return Some(x);
    }
    for next_row in arc_row + 1..second {
        if let Some(x) = try_row(next_row) {
            return Some(x);
        }
    }
    for next_row in first..arc_row {
        if let Some(x) = try_row(next_row) {
            return Some(x);
        }
    }
    None
}

pub struct HighsPathSeparator {
    base: HighsSeparator,
    randgen: HighsRandom,
}

impl HighsPathSeparator {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsPathSeparator {
        HighsPathSeparator {
            base: HighsSeparator::new(mipsolver, kPathAggrSepaString),
            randgen: HighsRandom::new(mipsolver.options().random_seed as HighsUInt),
        }
    }
}

impl Separator for HighsPathSeparator {
    fn base(&self) -> &HighsSeparator {
        &self.base
    }
    fn base_mut(&mut self) -> &mut HighsSeparator {
        &mut self.base
    }

    fn separate_lp_solution(
        &mut self,
        lp_relaxation: &mut HighsLpRelaxation,
        lp_aggregator: &mut HighsLpAggregator,
        trans_lp: &mut HighsTransformedLp,
        domain: &mut SeparatorDomain<'_, '_>,
        cutpool: &mut HighsCutPool,
    ) {
        let lp_relaxation: &HighsLpRelaxation = lp_relaxation;
        let mip = domain.solver;
        let mipdata = mip.plan();
        let feastol = mip.progress().feastol;
        let epsilon = mip.progress().epsilon;
        let lp = lp_relaxation.get_lp();
        let lp_solution = lp_relaxation.get_solution();
        let num_row = lp.num_row_ as usize;
        let num_col = lp.num_col_ as usize;

        let mut rowtype: Vec<RowType> = vec![RowType::kUnusuable; num_row];
        for i in 0..num_row {
            if lp.row_lower_[i] == lp.row_upper_[i] {
                rowtype[i] = RowType::kEq;
                continue;
            }

            let mut lowerslack = kHighsInf;
            let mut upperslack = kHighsInf;

            if lp.row_lower_[i] != -kHighsInf {
                lowerslack = lp_solution.row_value[i] - lp.row_lower_[i];
            }

            if lp.row_upper_[i] != kHighsInf {
                upperslack = lp.row_upper_[i] - lp_solution.row_value[i];
            }

            if lowerslack > feastol && upperslack > feastol {
                rowtype[i] = RowType::kUnusuable;
            } else if lowerslack < upperslack {
                rowtype[i] = RowType::kGeq;
            } else {
                rowtype[i] = RowType::kLeq;
            }
        }

        let a = &lp.a_matrix_;
        let mut num_continuous: Vec<HighsInt> = vec![0; num_row];

        let mut max_aggr_row_size: usize = 0;
        for &col in mipdata.continuous_cols {
            if trans_lp.bound_distance(col) == 0.0 {
                continue;
            }
            let c = col as usize;

            max_aggr_row_size += (a.start_[c + 1] - a.start_[c]) as usize;
            for i in a.start_[c]..a.start_[c + 1] {
                num_continuous[a.index_[i as usize] as usize] += 1;
            }
        }

        let mut col_substitutions: Vec<(HighsInt, f64)> = vec![(-1, 0.0); num_col];

        // identify equality rows where only a single continuous variable with
        // nonzero transformed solution value is present. Mark those columns and
        // remember the rows so that we can always substitute such columns away
        // using this equation and block the equation from being used as a
        // start row
        for i in 0..num_row {
            if rowtype[i] != RowType::kEq || num_continuous[i] != 1 {
                continue;
            }

            let (rowinds, rowvals) = lp_relaxation.get_row(mip, cutpool, i as HighsInt);

            // find continuous variable
            let mut col: HighsInt = -1;
            let mut val = 0.0;
            for j in 0..rowinds.len() {
                if mip.is_col_integral(rowinds[j]) {
                    continue;
                }
                if trans_lp.bound_distance(rowinds[j]) == 0.0 {
                    continue;
                }
                col = rowinds[j];
                val = rowvals[j];
                break;
            }

            debug_assert!(col != -1);
            debug_assert!(mip.is_col_continuous(col));
            debug_assert!(trans_lp.bound_distance(col) > 0.0);

            if col_substitutions[col as usize].0 != -1 {
                continue;
            }

            col_substitutions[col as usize] = (i as HighsInt, val);
            rowtype[i] = RowType::kUnusuable;
        }

        // for each continuous variable with nonzero transformed solution value
        // remember the <= and == rows where it is present with a positive
        // coefficient in its set of in-arc rows. Treat >= rows as <= rows with
        // reversed sign. (See the C++ for why only one sign is stored.)
        let mut in_arc_rows: Vec<(HighsInt, f64)> = Vec::with_capacity(max_aggr_row_size);
        let mut col_in_arcs: Vec<(HighsInt, HighsInt)> = vec![(0, 0); num_col];

        let mut out_arc_rows: Vec<(HighsInt, f64)> = Vec::with_capacity(max_aggr_row_size);
        let mut col_out_arcs: Vec<(HighsInt, HighsInt)> = vec![(0, 0); num_col];

        for &col in mipdata.continuous_cols {
            if trans_lp.bound_distance(col) == 0.0 {
                continue;
            }
            let c = col as usize;
            if col_substitutions[c].0 != -1 {
                continue;
            }

            col_in_arcs[c].0 = in_arc_rows.len() as HighsInt;
            col_out_arcs[c].0 = out_arc_rows.len() as HighsInt;
            for i in a.start_[c] as usize..a.start_[c + 1] as usize {
                let r = a.index_[i];
                let v = a.value_[i];
                match rowtype[r as usize] {
                    RowType::kUnusuable => continue,
                    RowType::kLeq => {
                        if v < 0. {
                            in_arc_rows.push((r, v));
                        } else {
                            out_arc_rows.push((r, v));
                        }
                    }
                    RowType::kGeq => {
                        if v > 0. {
                            in_arc_rows.push((r, v));
                        } else {
                            out_arc_rows.push((r, v));
                        }
                    }
                    RowType::kEq => {
                        in_arc_rows.push((r, v));
                        out_arc_rows.push((r, v));
                    }
                }
            }

            col_in_arcs[c].1 = in_arc_rows.len() as HighsInt;
            col_out_arcs[c].1 = out_arc_rows.len() as HighsInt;
        }

        let mut cut_gen = HighsCutGeneration::new(domain.solver, lp_relaxation, cutpool);
        let mut base_row_inds: Vec<HighsInt> = Vec::new();
        let mut base_row_vals: Vec<f64> = Vec::new();
        let mut current_path: [HighsInt; maxPathLen] = [0; maxPathLen];
        let mut aggregated_path: Vec<(Vec<HighsInt>, Vec<f64>)> = Vec::new();
        let mut scales: [f64; 2] = [0.0; 2];
        let randgen = &mut self.randgen;
        for i in 0..num_row {
            match rowtype[i] {
                RowType::kUnusuable => continue,
                RowType::kEq => {
                    if lp_solution.row_dual[i] <= epsilon {
                        scales = [1.0, -1.0];
                    } else {
                        scales = [-1.0, 1.0];
                    }
                }
                RowType::kLeq => scales = [1.0, -1.0],
                RowType::kGeq => scales = [-1.0, 1.0],
            }
            let start_row = i as HighsInt;

            let mut success = false;

            for s in 0..2 {
                debug_assert!(lp_aggregator.is_empty());
                lp_aggregator.add_row(mip, cut_gen.cutpool(), lp_relaxation, start_row, scales[s]);

                current_path[0] = start_row;
                let mut curr_path_len: usize = 1;

                let mut try_negated_scale = false;
                let max_weight = 1. / feastol;
                let min_weight = feastol;

                aggregated_path.clear();

                while curr_path_len != maxPathLen {
                    lp_aggregator.get_current_aggregation(domain.solver, domain.global, lp_relaxation, &mut base_row_inds, &mut base_row_vals, false);
                    let base_row_len = base_row_inds.len();
                    let mut added_substitution_rows = false;

                    let mut best_out_arc_col: HighsInt = -1;
                    let mut out_arc_col_val = 0.0;
                    let mut out_arc_col_bound_dist = 0.0;

                    let mut best_in_arc_col: HighsInt = -1;
                    let mut in_arc_col_val = 0.0;
                    let mut in_arc_col_bound_dist = 0.0;

                    for j in 0..base_row_len {
                        let col = base_row_inds[j];
                        if col >= lp.num_col_
                            || trans_lp.bound_distance(col) == 0.0
                            || lp_relaxation.is_col_integral(mip, cut_gen.cutpool(), col)
                        {
                            continue;
                        }

                        if col_substitutions[col as usize].0 != -1 {
                            added_substitution_rows = true;
                            lp_aggregator.add_row(
                                mip, cut_gen.cutpool(), lp_relaxation,
                                col_substitutions[col as usize].0,
                                -base_row_vals[j] / col_substitutions[col as usize].1,
                            );
                            continue;
                        }

                        if added_substitution_rows {
                            continue;
                        }

                        if base_row_vals[j] < 0. {
                            if skip_col(
                                col,
                                &col_out_arcs,
                                &out_arc_rows,
                                &col_in_arcs,
                                &in_arc_rows,
                                &current_path,
                                curr_path_len,
                                start_row,
                                &mut try_negated_scale,
                            ) {
                                continue;
                            }

                            if best_out_arc_col == -1 || trans_lp.bound_distance(col) > out_arc_col_bound_dist {
                                best_out_arc_col = col;
                                out_arc_col_val = base_row_vals[j];
                                out_arc_col_bound_dist = trans_lp.bound_distance(col);
                            }
                        } else {
                            if skip_col(
                                col,
                                &col_in_arcs,
                                &in_arc_rows,
                                &col_out_arcs,
                                &out_arc_rows,
                                &current_path,
                                curr_path_len,
                                start_row,
                                &mut try_negated_scale,
                            ) {
                                continue;
                            }

                            if best_in_arc_col == -1 || trans_lp.bound_distance(col) > in_arc_col_bound_dist {
                                best_in_arc_col = col;
                                in_arc_col_val = base_row_vals[j];
                                in_arc_col_bound_dist = trans_lp.bound_distance(col);
                            }
                        }
                    }

                    if added_substitution_rows {
                        continue;
                    }

                    // generate cut
                    let mut rhs = 0.;
                    success = cut_gen.generate_cut(trans_lp, domain, &mut base_row_inds, &mut base_row_vals, &mut rhs, false);

                    lp_aggregator.get_current_aggregation(domain.solver, domain.global, lp_relaxation, &mut base_row_inds, &mut base_row_vals, true);
                    if !aggregated_path.is_empty() || best_out_arc_col != -1 || best_in_arc_col != -1 {
                        aggregated_path.push((base_row_inds.clone(), base_row_vals.clone()));
                    }

                    // generate reverse cut
                    rhs = 0.;
                    success |= cut_gen.generate_cut(trans_lp, domain, &mut base_row_inds, &mut base_row_vals, &mut rhs, false);

                    if success || (best_out_arc_col == -1 && best_in_arc_col == -1) {
                        break;
                    }

                    // we prefer to use an out edge if the bound distances are
                    // equal in feasibility tolerance otherwise we choose an
                    // inArc. This tie breaking is arbitrary, but we should
                    // direct the substitution to prefer one direction to
                    // increase diversity.
                    let found;
                    if best_in_arc_col == -1
                        || (best_out_arc_col != -1 && out_arc_col_bound_dist >= in_arc_col_bound_dist - feastol)
                    {
                        let first = find_row(
                            randgen, best_out_arc_col, out_arc_col_val, &col_in_arcs, &in_arc_rows,
                            &current_path, curr_path_len, min_weight, max_weight,
                        );
                        if first.is_some() {
                            found = first;
                        } else if best_in_arc_col == -1 {
                            break;
                        } else {
                            match find_row(
                                randgen, best_in_arc_col, in_arc_col_val, &col_out_arcs, &out_arc_rows,
                                &current_path, curr_path_len, min_weight, max_weight,
                            ) {
                                Some(x) => found = Some(x),
                                None => break,
                            }
                        }
                    } else {
                        match find_row(
                            randgen, best_in_arc_col, in_arc_col_val, &col_out_arcs, &out_arc_rows,
                            &current_path, curr_path_len, min_weight, max_weight,
                        ) {
                            Some(x) => found = Some(x),
                            None => break,
                        }
                    }
                    let (row, weight) = found.unwrap();

                    current_path[curr_path_len] = row;
                    lp_aggregator.add_row(mip, cut_gen.cutpool(), lp_relaxation, row, weight);
                    curr_path_len += 1;
                }

                // if the path has length at least 2 try to separate a path
                // mixing cut
                let mut path_len = aggregated_path.len();
                if path_len > 1 {
                    // generate path mixing cut
                    let mut index_pos: HighsHashTable<HighsInt, HighsInt> = HighsHashTable::default();

                    let cap = num_col + num_row;
                    let mut inds: Vec<HighsInt> = Vec::with_capacity(cap);
                    let mut solval: Vec<f64> = Vec::with_capacity(cap);
                    let mut upper: Vec<f64> = Vec::with_capacity(cap);
                    let mut is_integral: Vec<bool> = Vec::with_capacity(cap);

                    let mut rhs: Vec<f64> = vec![0.0; path_len];
                    let mut tmp_upper: Vec<f64> = Vec::new();
                    let mut tmp_solval: Vec<f64> = Vec::new();

                    let mut delta = 1.0;

                    trans_lp.init_multi_row_transform();

                    for k in 0..path_len {
                        let mut integral_positive = false;

                        let (ref mut pinds, ref mut pvals) = aggregated_path[k];
                        if !trans_lp.transform(
                            mip, cut_gen.cutpool(), lp_relaxation, domain.global,
                            pvals, &mut tmp_upper, &mut tmp_solval, pinds, &mut rhs[k], &mut integral_positive,
                            false, true,
                        ) {
                            path_len = k;
                            break;
                        }

                        if k == 0 {
                            if rhs[k] > kHighsTiny {
                                path_len = k;
                                break;
                            }
                            if rhs[k] >= -feastol {
                                rhs[k] = 0.;
                            }
                        } else if rhs[k] >= rhs[k - 1] - feastol {
                            path_len = k;
                            break;
                        }

                        delta = max_f(rhs[k].abs(), delta);

                        let (ref pinds, ref pvals) = aggregated_path[k];
                        for j in 0..pinds.len() {
                            let index = pinds[j];
                            let pos = *index_pos.index_mut(&index);
                            if pos == 0 {
                                inds.push(index);
                                solval.push(tmp_solval[j]);
                                upper.push(tmp_upper[j]);
                                is_integral.push(lp_relaxation.is_col_integral(mip, cut_gen.cutpool(), index));
                                if *is_integral.last().unwrap() {
                                    delta = max_f(pvals[j].abs(), delta);
                                }
                                *index_pos.index_mut(&index) = inds.len() as HighsInt;
                            } else {
                                let p = pos as usize - 1;
                                debug_assert!(inds[p] == index);
                                debug_assert!(solval[p] == tmp_solval[j]);
                                debug_assert!(upper[p] == tmp_upper[j]);
                                if is_integral[p] {
                                    delta = max_f(pvals[j].abs(), delta);
                                }
                            }
                        }
                    }

                    if path_len > 1 {
                        delta = (delta + 1.0).log2().ceil().exp2();

                        let mut num_inds = inds.len();

                        let mut cut_rhs = HighsCDouble::from(0.0);
                        let mut cut_vals: Vec<f64> = vec![0.0; num_inds];
                        let mut max_frac: Vec<f64> = vec![0.0; num_inds];
                        let mut down_sum: Vec<HighsCDouble> = vec![HighsCDouble::from(0.0); num_inds];
                        let mut f_sum: Vec<HighsCDouble> = vec![HighsCDouble::from(0.0); num_inds];

                        let mut f_last = 0.0;
                        let mut scale = -1.0 / delta;

                        for k in 0..path_len {
                            let f = rhs[k] * scale;
                            let f_diff = HighsCDouble::from(f) - f_last;
                            cut_rhs += f_diff;
                            let (ref pinds, ref pvals) = aggregated_path[k];
                            for j in 0..pinds.len() {
                                let ii = *index_pos.index_mut(&pinds[j]) - 1;
                                debug_assert!(ii >= 0);
                                let ii = ii as usize;

                                let gj = pvals[j] * scale;

                                if !is_integral[ii] {
                                    cut_vals[ii] = max_f(cut_vals[ii], gj);
                                } else {
                                    let gjdown = gj.floor();
                                    let hj = gj - gjdown;
                                    max_frac[ii] = max_f(max_frac[ii], hj);
                                    down_sum[ii] += f_diff * gjdown;
                                    f_sum[ii] += f_diff;

                                    if f_sum[ii] < max_frac[ii] {
                                        cut_vals[ii] = f64::from(down_sum[ii] + f_sum[ii]);
                                    } else {
                                        cut_vals[ii] = f64::from(down_sum[ii] + max_frac[ii]);
                                    }
                                }
                            }

                            if k > 0 {
                                let mut viol = f64::from(cut_rhs);
                                for j in 0..num_inds {
                                    viol -= solval[j] * cut_vals[j];
                                }

                                viol *= delta;

                                if viol > 10. * feastol {
                                    scale = -delta;
                                    let mut rhs = f64::from(cut_rhs) * scale;
                                    for j in 0..num_inds {
                                        cut_vals[j] *= scale;
                                    }

                                    let mut j = num_inds as HighsInt - 1;
                                    while j >= 0 {
                                        let ju = j as usize;
                                        if cut_vals[ju].abs() <= epsilon {
                                            num_inds -= 1;
                                            cut_vals.swap(ju, num_inds);
                                            inds.swap(ju, num_inds);
                                        }
                                        j -= 1;
                                    }

                                    cut_vals.truncate(num_inds);
                                    inds.truncate(num_inds);

                                    if trans_lp.untransform(mip, cut_gen.cutpool(), lp_relaxation, domain.global, &mut cut_vals, &mut inds, &mut rhs, false) {
                                        success |= cut_gen.finalize_and_add_cut(
                                            domain,
                                            &mut inds,
                                            &mut cut_vals,
                                            &mut rhs,
                                        );
                                    }

                                    break;
                                }
                            }
                            f_last = f;
                        }
                    }
                }

                lp_aggregator.clear();

                if !try_negated_scale {
                    break;
                }
            }
        }
    }
}

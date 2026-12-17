//! Port of `highs/mip/HighsModkSeparator.cpp`, `highs/mip/HighsModkSeparator.h`.
#![forbid(unsafe_code)]

use crate::ext::pdqsort::pdqsort::pdqsort;
use crate::mip::highs_cut_generation::HighsCutGeneration;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_g_fk_solve::{HighsGFkSolve, SolutionEntry};
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_separator::{kModKSepaString, HighsSeparator, Separator, SeparatorDomain};
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_integers::HighsIntegers;

fn separate_mod_k_cuts<const K: u32>(
    int_system_value: &[i64],
    int_system_index: &[HighsInt],
    int_system_start: &[HighsInt],
    cut_gen: &mut HighsCutGeneration<'_>,
    num_col: HighsInt,
    mut found_mod_k_cut: impl FnMut(&mut HighsCutGeneration<'_>, u32, &[SolutionEntry]),
) -> bool {
    let mut gfk_solve = HighsGFkSolve::default();
    let num_cuts = cut_gen.num_cuts();

    gfk_solve.from_csc::<K, 1, i64>(int_system_value, int_system_index, int_system_start, num_col + 1);
    gfk_solve.set_rhs::<K, 1, i32>(num_col, 1, 0);
    // Equal weights represent different cuts for different moduli.
    let mut used_weights: HighsHashTable<Vec<SolutionEntry>> = HighsHashTable::default();
    gfk_solve.solve::<K, 1>(|weights, _| {
        if weights.is_empty() {
            return;
        }
        pdqsort(weights.as_mut_slice());
        if used_weights.insert_key(weights.clone()) {
            found_mod_k_cut(cut_gen, K, weights);
        }
    });

    cut_gen.num_cuts() != num_cuts
}

pub struct HighsModkSeparator {
    base: HighsSeparator,
}

impl HighsModkSeparator {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsModkSeparator {
        HighsModkSeparator { base: HighsSeparator::new(mipsolver, kModKSepaString) }
    }
}

impl Separator for HighsModkSeparator {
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
        let mipsolver = domain.solver;
        let mipdata = mipsolver.plan();
        let feastol = mipsolver.progress().feastol;
        let epsilon = mipsolver.progress().epsilon;
        let lp = lp_relaxation.get_lp();
        let num_row = lp.num_row_ as usize;
        let num_col = lp.num_col_;

        let mut skip_row: Vec<bool> = vec![false; num_row];

        // mark all rows that have continuous variables with a nonzero solution
        // value in the transformed LP to be skipped
        for &col in mipdata.continuous_cols {
            if trans_lp.bound_distance(col) == 0. {
                continue;
            }

            let start = lp.a_matrix_.start_[col as usize] as usize;
            let end = lp.a_matrix_.start_[col as usize + 1] as usize;

            for i in start..end {
                skip_row[lp.a_matrix_.index_[i] as usize] = true;
            }
        }

        let mut cut_gen = HighsCutGeneration::new(domain.solver, lp_relaxation, cutpool);

        let mut integral_scales: Vec<(HighsInt, f64)> = Vec::new();
        let mut int_system_value: Vec<i64> = Vec::new();
        let mut int_system_index: Vec<HighsInt> = Vec::new();
        let mut int_system_start: Vec<HighsInt> = Vec::new();

        int_system_value.reserve(lp.a_matrix_.value_.len() + num_row);
        int_system_index.reserve(int_system_value.capacity());
        int_system_start.reserve(num_row + 1);
        int_system_start.push(0);

        let mut inds: Vec<HighsInt> = Vec::with_capacity(num_col as usize);
        let mut vals: Vec<f64> = Vec::with_capacity(num_col as usize);
        let mut scale_vals: Vec<f64> = Vec::with_capacity(num_col as usize);

        let mut upper: Vec<f64> = Vec::new();
        let mut solval: Vec<f64> = Vec::new();
        let mut rhs: f64;

        let lp_solution = lp_relaxation.get_solution();
        let mut num_nonzero_rhs: HighsInt = 0;
        let max_int_row_len = (1000.0 + 0.1 * num_col as f64) as HighsInt;

        for row in 0..num_row {
            if skip_row[row] {
                continue;
            }

            let leq_row;
            if lp.row_upper_[row] - lp_solution.row_value[row] <= feastol {
                leq_row = true;
            } else if lp_solution.row_value[row] - lp.row_lower_[row] <= feastol {
                leq_row = false;
            } else {
                continue;
            }

            let (rowinds, rowvals) = lp_relaxation.get_row(mipsolver, cut_gen.cutpool(), row as HighsInt);

            inds.clear();
            inds.extend_from_slice(rowinds);
            vals.clear();
            if leq_row {
                rhs = lp.row_upper_[row];
                vals.extend_from_slice(rowvals);
            } else {
                rhs = -lp.row_lower_[row];
                vals.extend(rowvals.iter().map(|&x| -x));
            }

            let mut integral_positive = false;
            if !trans_lp.transform(mipsolver, cut_gen.cutpool(), lp_relaxation, domain.global, &mut vals, &mut upper, &mut solval, &mut inds, &mut rhs, &mut integral_positive, true, false) {
                continue;
            }

            let rowlen = inds.len();
            if rowlen as HighsInt > max_int_row_len {
                let mut int_row_len: HighsInt = 0;
                for i in 0..rowlen {
                    if solval[i] <= feastol {
                        continue;
                    }
                    if mipsolver.is_col_continuous(inds[i]) {
                        continue;
                    }
                    int_row_len += 1;
                }

                // skip row if either too long or 0 = 0 row
                if int_row_len > max_int_row_len || (int_row_len == 0 && rhs.abs() <= epsilon) {
                    continue;
                }
            }

            let intscale: f64;
            let intrhs: i64;

            if !lp_relaxation.is_row_integral(mipsolver, cut_gen.cutpool(), row as HighsInt) {
                scale_vals.clear();
                for i in 0..rowlen {
                    if mipsolver.is_col_continuous(inds[i]) {
                        continue;
                    }
                    if solval[i] > feastol {
                        scale_vals.push(vals[i]);
                    }
                }

                if rhs.abs() > epsilon {
                    scale_vals.push(-rhs);
                }
                if scale_vals.is_empty() {
                    continue;
                }

                intscale = HighsIntegers::integral_scale(&scale_vals, feastol, epsilon);
                if intscale == 0.0 || intscale > 1e6 {
                    continue;
                }

                intrhs = HighsIntegers::nearest_integer(intscale * rhs);

                for i in 0..rowlen {
                    if mipsolver.is_col_continuous(inds[i]) {
                        continue;
                    }
                    if solval[i] > feastol {
                        int_system_index.push(inds[i]);
                        int_system_value.push(HighsIntegers::nearest_integer(intscale * vals[i]));
                    }
                }
            } else {
                intscale = 1.0;
                intrhs = HighsIntegers::nearest_integer(rhs);

                for i in 0..rowlen {
                    if solval[i] > feastol {
                        int_system_index.push(inds[i]);
                        int_system_value.push(HighsIntegers::nearest_integer(vals[i]));
                    }
                }
            }

            num_nonzero_rhs += (intrhs != 0) as HighsInt;

            int_system_index.push(num_col);
            int_system_value.push(intrhs);
            int_system_start.push(int_system_value.len() as HighsInt);
            integral_scales.push((row as HighsInt, intscale));
        }

        if integral_scales.is_empty() || num_nonzero_rhs == 0 {
            return;
        }

        let mut found_cut = |cut_gen: &mut HighsCutGeneration<'_>, k: u32, weights: &[SolutionEntry]| {
            debug_assert!(lp_aggregator.is_empty());
            for w in weights.iter() {
                let weight = integral_scales[w.index as usize].1
                    * ((w.weight.wrapping_mul((k - 1) as HighsUInt) % k as HighsUInt) as f64 / k as f64);
                let row = integral_scales[w.index as usize].0;
                lp_aggregator.add_row(mipsolver, cut_gen.cutpool(), lp_relaxation, row, weight);
            }

            lp_aggregator.get_current_aggregation(domain.solver, domain.global, lp_relaxation, &mut inds, &mut vals, false);

            let mut rhs = 0.0;
            cut_gen.generate_cut(trans_lp, domain, &mut inds, &mut vals, &mut rhs, true);

            if k != 2 {
                lp_aggregator.clear();
                for w in weights.iter() {
                    let weight = integral_scales[w.index as usize].1 * (w.weight as f64 / k as f64);
                    let row = integral_scales[w.index as usize].0;
                    lp_aggregator.add_row(mipsolver, cut_gen.cutpool(), lp_relaxation, row, weight);
                }
            }

            lp_aggregator.get_current_aggregation(domain.solver, domain.global, lp_relaxation, &mut inds, &mut vals, true);

            rhs = 0.0;
            cut_gen.generate_cut(trans_lp, domain, &mut inds, &mut vals, &mut rhs, true);

            lp_aggregator.clear();
        };

        let (v, ix, st) = (&int_system_value, &int_system_index, &int_system_start);
        let _ = separate_mod_k_cuts::<2>(v, ix, st, &mut cut_gen, num_col, &mut found_cut)
            || separate_mod_k_cuts::<3>(v, ix, st, &mut cut_gen, num_col, &mut found_cut)
            || separate_mod_k_cuts::<5>(v, ix, st, &mut cut_gen, num_col, &mut found_cut)
            || separate_mod_k_cuts::<7>(v, ix, st, &mut cut_gen, num_col, &mut found_cut);
    }
}

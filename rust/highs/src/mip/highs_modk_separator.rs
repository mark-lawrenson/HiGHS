//! Port of `highs/mip/HighsModkSeparator.cpp`, `highs/mip/HighsModkSeparator.h`.

use crate::ext::pdqsort::pdqsort::pdqsort;
use crate::mip::highs_cut_generation::HighsCutGeneration;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_g_fk_solve::{HighsGFkSolve, SolutionEntry};
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_separator::{kModKSepaString, HighsSeparator, Separator};
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_int::HighsInt;
use crate::util::highs_integers::HighsIntegers;

fn separate_mod_k_cuts<const K: u32>(
    int_system_value: &[i64],
    int_system_index: &[HighsInt],
    int_system_start: &[HighsInt],
    cutpool: *const HighsCutPool,
    num_col: HighsInt,
    found_mod_k_cut: impl FnMut(&mut Vec<SolutionEntry>, i32),
) -> bool {
    let mut gfk_solve = HighsGFkSolve::default();

    // SAFETY: the pool outlives the call; the cut generation adds to it
    // through its own pointer while this one only reads the count.
    let num_cuts = unsafe { (*cutpool).get_num_cuts() };

    gfk_solve.from_csc::<K, 1, i64>(int_system_value, int_system_index, int_system_start, num_col + 1);
    gfk_solve.set_rhs::<K, 1, i32>(num_col, 1, 0);
    gfk_solve.solve::<K, 1>(found_mod_k_cut);

    unsafe { (*cutpool).get_num_cuts() != num_cuts }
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
        cutpool: &mut HighsCutPool,
    ) {
        let lp_relaxation: &HighsLpRelaxation = lp_relaxation;
        let mipsolver = lp_relaxation.get_mip_solver();
        let mipdata = mipsolver.mipdata();
        let feastol = mipdata.feastol;
        let epsilon = mipdata.epsilon;
        let lp = lp_relaxation.get_lp();
        let num_row = lp.num_row_ as usize;
        let num_col = lp.num_col_;

        let mut skip_row: Vec<bool> = vec![false; num_row];

        // mark all rows that have continuous variables with a nonzero solution
        // value in the transformed LP to be skipped
        for &col in &mipdata.continuous_cols {
            if trans_lp.bound_distance(col) == 0. {
                continue;
            }

            let start = lp.a_matrix_.start_[col as usize] as usize;
            let end = lp.a_matrix_.start_[col as usize + 1] as usize;

            for i in start..end {
                skip_row[lp.a_matrix_.index_[i] as usize] = true;
            }
        }

        let cutpool_ptr: *mut HighsCutPool = cutpool;
        // SAFETY: see separate_mod_k_cuts.
        let mut cut_gen = HighsCutGeneration::new(lp_relaxation, unsafe { &mut *cutpool_ptr });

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

            let (rowinds, rowvals) = lp_relaxation.get_row(row as HighsInt);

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
            if !trans_lp.transform(&mut vals, &mut upper, &mut solval, &mut inds, &mut rhs, &mut integral_positive, true, false) {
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

            if !lp_relaxation.is_row_integral(row as HighsInt) {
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

        let mut used_weights: HighsHashTable<Vec<SolutionEntry>> = HighsHashTable::default();
        let mut found_cut = |used_weights: &mut HighsHashTable<Vec<SolutionEntry>>,
                             k: u32,
                             weights: &mut Vec<SolutionEntry>,
                             _rhs_index: i32| {
            // cuts which come from a single row can already be found with the
            // aggregation heuristic
            if weights.is_empty() {
                return;
            }

            pdqsort(weights.as_mut_slice());
            if !used_weights.insert_key(weights.clone()) {
                return;
            }

            debug_assert!(lp_aggregator.is_empty());
            for w in weights.iter() {
                let weight = integral_scales[w.index as usize].1
                    * ((w.weight.wrapping_mul(k - 1) % k) as f64 / k as f64);
                let row = integral_scales[w.index as usize].0;
                lp_aggregator.add_row(row, weight);
            }

            lp_aggregator.get_current_aggregation(&mut inds, &mut vals, false);

            let mut rhs = 0.0;
            cut_gen.generate_cut(trans_lp, &mut inds, &mut vals, &mut rhs, true);

            if k != 2 {
                lp_aggregator.clear();
                for w in weights.iter() {
                    let weight = integral_scales[w.index as usize].1 * (w.weight as f64 / k as f64);
                    let row = integral_scales[w.index as usize].0;
                    lp_aggregator.add_row(row, weight);
                }
            }

            lp_aggregator.get_current_aggregation(&mut inds, &mut vals, true);

            rhs = 0.0;
            cut_gen.generate_cut(trans_lp, &mut inds, &mut vals, &mut rhs, true);

            lp_aggregator.clear();
        };

        let (v, ix, st) = (&int_system_value, &int_system_index, &int_system_start);
        let uw = &mut used_weights;
        if separate_mod_k_cuts::<2>(v, ix, st, cutpool_ptr, num_col, |w, r| found_cut(uw, 2, w, r)) {
            return;
        }

        uw.clear();
        if separate_mod_k_cuts::<3>(v, ix, st, cutpool_ptr, num_col, |w, r| found_cut(uw, 3, w, r)) {
            return;
        }

        uw.clear();
        if separate_mod_k_cuts::<5>(v, ix, st, cutpool_ptr, num_col, |w, r| found_cut(uw, 5, w, r)) {
            return;
        }

        uw.clear();
        if separate_mod_k_cuts::<7>(v, ix, st, cutpool_ptr, num_col, |w, r| found_cut(uw, 7, w, r)) {
            return;
        }
    }
}

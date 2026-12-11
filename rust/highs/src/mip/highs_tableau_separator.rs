//! Port of `highs/mip/HighsTableauSeparator.cpp`, `highs/mip/HighsTableauSeparator.h`.

use crate::ext::pdqsort::pdqsort::{pdqsort_branchless_by, pdqsort_by};
use crate::lp_data::h_const::kHighsInf;
use crate::lp_data::highs_status::HighsStatus;
use crate::mip::highs_cut_generation::HighsCutGeneration;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_separator::{kTableauSepaString, HighsSeparator, Separator};
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::HighsInt;
use crate::util::h_vector::HVector;
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_utils::fractionality;

#[derive(Clone, Debug, Default)]
struct FractionalInteger {
    fractionality: f64,
    row_ep_norm2: f64,
    score: f64,
    basis_index: HighsInt,
    row_ep: Vec<(HighsInt, f64)>,
}

impl FractionalInteger {
    fn new(basis_index: HighsInt, fractionality: f64) -> FractionalInteger {
        FractionalInteger { fractionality, row_ep_norm2: 0.0, score: -1.0, basis_index, row_ep: Vec::new() }
    }
}

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::pair<double, u64>` compared with `>`.
#[inline]
fn pair_greater(a: (f64, u64), b: (f64, u64)) -> bool {
    b.0 < a.0 || (!(a.0 < b.0) && b.1 < a.1)
}

pub struct HighsTableauSeparator {
    base: HighsSeparator,
    num_tries: i64,
}

impl HighsTableauSeparator {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsTableauSeparator {
        HighsTableauSeparator {
            base: HighsSeparator::new(mipsolver, kTableauSepaString),
            num_tries: 0,
        }
    }
}

impl Separator for HighsTableauSeparator {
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
        let lp_relaxation_ptr: *mut HighsLpRelaxation = lp_relaxation;
        if !lp_relaxation.get_lp_solver().has_invert() {
            return;
        }

        // SAFETY: the solver outlives its LP relaxation.
        let mip: &HighsMipSolver = unsafe { &*(lp_relaxation.get_mip_solver() as *const HighsMipSolver) };
        if cutpool.get_num_available_cuts() > mip.options().mip_pool_soft_limit {
            return;
        }
        let mipdata = mip.mipdata();
        let feastol = mipdata.feastol;

        let num_row = lp_relaxation.num_rows();
        let num_col = lp_relaxation.num_cols();

        let cutpool_ptr: *mut HighsCutPool = cutpool;
        // SAFETY: the cut generation keeps pointers to the relaxation and the
        // pool, which outlive it, as the C++ keeps references.
        let mut cut_gen = HighsCutGeneration::new(unsafe { &*lp_relaxation_ptr }, unsafe { &mut *cutpool_ptr });

        let mut base_row_inds: Vec<HighsInt> = Vec::new();
        let mut base_row_vals: Vec<f64> = Vec::new();

        let mut fractional_basisvars: Vec<FractionalInteger> = Vec::with_capacity(num_row as usize);
        {
            let lp_solution = lp_relaxation.get_solution();
            let basisinds = lp_relaxation.get_lp_solver().get_basic_variables_array();
            for i in 0..num_row {
                let my_fractionality;
                let bi = basisinds[i as usize];
                if bi >= num_col {
                    let row = bi - num_col;

                    if !lp_relaxation.is_row_integral(row) {
                        continue;
                    }

                    my_fractionality = fractionality(lp_solution.row_value[row as usize], None);
                } else {
                    let col = bi;
                    if mip.is_col_continuous(col) {
                        continue;
                    }

                    my_fractionality = fractionality(lp_solution.col_value[col as usize], None);
                }

                if my_fractionality < 1000. * feastol {
                    continue;
                }

                fractional_basisvars.push(FractionalInteger::new(i, my_fractionality));
            }
        }

        if fractional_basisvars.is_empty() {
            return;
        }
        let mut max_tries: i64 = 5000
            + self.get_num_calls() as i64 * 50
            + (mipdata.total_lp_iterations - mipdata.heuristic_lp_iterations) / 10;
        if self.num_tries >= max_tries {
            return;
        }

        max_tries -= self.num_tries;

        max_tries = std::cmp::min(
            max_tries,
            200 + (0.1 * std::cmp::min(num_row, mipdata.integral_cols.len() as HighsInt) as f64) as i64,
        );

        if fractional_basisvars.len() as i64 > max_tries {
            let num_tries = self.num_tries;
            let edge_wt = lp_relaxation.get_lp_solver().get_dual_edge_weights();
            // an empty slice is the C++ null pointer
            if !edge_wt.is_empty() {
                pdqsort_by(&mut fractional_basisvars, |f1, f2| {
                    let score1 = f1.fractionality * (1.0 - f1.fractionality) / edge_wt[f1.basis_index as usize];
                    let score2 = f2.fractionality * (1.0 - f2.fractionality) / edge_wt[f2.basis_index as usize];
                    pair_greater(
                        (score1, HighsHashHelpers::hash(&(num_tries + f1.basis_index as i64))),
                        (score2, HighsHashHelpers::hash(&(num_tries + f2.basis_index as i64))),
                    )
                });
            } else {
                pdqsort_by(&mut fractional_basisvars, |f1, f2| {
                    pair_greater(
                        (f1.fractionality, HighsHashHelpers::hash(&(num_tries + f1.basis_index as i64))),
                        (f2.fractionality, HighsHashHelpers::hash(&(num_tries + f2.basis_index as i64))),
                    )
                });
            }

            fractional_basisvars.truncate(max_tries as usize);
        }

        let mut row_ep_buffer = HVector::default();
        row_ep_buffer.setup(num_row);

        self.num_tries += fractional_basisvars.len() as i64;

        for fracvar in fractional_basisvars.iter_mut() {
            if lp_relaxation.get_lp_solver_mut().get_basis_inverse_row_sparse(fracvar.basis_index, &mut row_ep_buffer)
                != HighsStatus::kOk
            {
                continue;
            }

            // handled by other separator
            if row_ep_buffer.count == 1 {
                continue;
            }

            fracvar.row_ep_norm2 = 0.0;
            let mut min_weight = kHighsInf;
            let mut max_weight = 0.0;
            fracvar.row_ep.reserve(row_ep_buffer.count as usize);
            for j in 0..row_ep_buffer.count as usize {
                let row = row_ep_buffer.index[j];
                let weight = row_ep_buffer.array[row as usize];
                let max_abs_row_val = lp_relaxation.get_max_abs_row_val(row);

                let scaled_weight = max_abs_row_val * weight.abs();
                if scaled_weight <= feastol {
                    continue;
                }

                min_weight = min_f(min_weight, scaled_weight);
                max_weight = max_f(max_weight, scaled_weight);
                fracvar.row_ep_norm2 += scaled_weight * scaled_weight;
                fracvar.row_ep.push((row, weight));
            }

            if fracvar.row_ep.len() <= 1 {
                continue;
            }

            if max_weight / min_weight <= 1e4 {
                fracvar.score = fracvar.fractionality * (1.0 - fracvar.fractionality) / fracvar.row_ep_norm2;
            }
        }

        // std::remove_if keeps the order of the others
        fractional_basisvars.retain(|f| !(f.score <= feastol));

        if fractional_basisvars.is_empty() {
            return;
        }

        // operator< is score > other.score
        pdqsort_branchless_by(&mut fractional_basisvars, |a, b| a.score > b.score);
        let mut best_score = -1.0;

        let cutpool_count = || unsafe { (*cutpool_ptr).get_num_cuts() };
        let num_cuts = cutpool_count();
        let best_score_fac = [0.0025, 0.01];

        for fracvar in &fractional_basisvars {
            if cutpool_count() - num_cuts >= 1000 {
                break;
            }

            if fracvar.score < best_score_fac[(cutpool_count() - num_cuts >= 50) as usize] * best_score {
                break;
            }

            debug_assert!(lp_aggregator.is_empty());
            for row_weight in &fracvar.row_ep {
                lp_aggregator.add_row(row_weight.0, row_weight.1);
            }

            lp_aggregator.get_current_aggregation(&mut base_row_inds, &mut base_row_vals, false);

            // size_t arithmetic: the difference wraps when negative
            if 10usize.wrapping_mul(base_row_inds.len().wrapping_sub(fracvar.row_ep.len()))
                > 10000 + mip.num_col() as usize
            {
                lp_aggregator.clear();
                continue;
            }

            let len = base_row_inds.len();
            if len > fracvar.row_ep.len() {
                let mut max_abs_val = 0.0;
                let mut min_abs_val = kHighsInf;
                for i in 0..len {
                    if base_row_inds[i] < mip.num_col() {
                        max_abs_val = max_f(base_row_vals[i].abs(), max_abs_val);
                        min_abs_val = min_f(base_row_vals[i].abs(), min_abs_val);
                    }
                }
                if max_abs_val / min_abs_val > 1e6 {
                    lp_aggregator.clear();
                    continue;
                }
            }

            mipdata.debug_solution.check_row_aggregation(
                unsafe { (*lp_relaxation_ptr).get_lp_solver().get_lp() },
                &base_row_inds,
                &base_row_vals,
            );

            let mut rhs = 0.;
            cut_gen.generate_cut(trans_lp, &mut base_row_inds, &mut base_row_vals, &mut rhs, false);
            if trans_lp.get_globaldom().infeasible() {
                break;
            }

            lp_aggregator.get_current_aggregation(&mut base_row_inds, &mut base_row_vals, true);
            rhs = 0.;
            cut_gen.generate_cut(trans_lp, &mut base_row_inds, &mut base_row_vals, &mut rhs, false);
            if trans_lp.get_globaldom().infeasible() {
                break;
            }

            lp_aggregator.clear();
            if best_score == -1.0 && cutpool_count() != num_cuts {
                best_score = fracvar.score;
            }
        }
    }
}

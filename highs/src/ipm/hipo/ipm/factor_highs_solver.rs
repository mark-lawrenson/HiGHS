//! Port of `highs/ipm/hipo/ipm/FactorHighsSolver.cpp`, `highs/ipm/hipo/ipm/FactorHighsSolver.h`.
use super::super::{
    auxiliary::{
        auxiliary::{Clock, full_from_lower},
        int_config::*,
    },
    factorhighs::{factor_highs::FHsolver, symbolic::Symbolic},
};
use super::{
    control::Control, info::*, kkt_matrix::KktMatrix, model::Model, options::Options,
    parameters::*, status::*,
};
use crate::lp_data::{
    h_const::{hipo::ParallelTechnique::*, kHighsChooseString, kHighsIInf},
    highs_options::*,
};
use crate::parallel::highs_parallel::num_threads;
use crate::util::highs_available_memory::{available_memory_bytes, available_memory_bytes_set_for_testing};

#[derive(Default)]
pub struct FactorHighsSolver {
    pub fh_: FHsolver,
    pub ordering_as_: String,
    pub ordering_ne_: String,
}
impl FactorHighsSolver {
    pub fn new(options: &Options) -> Self {
        let mut solver = Self::default();
        solver.fh_.set_block_size(options.block_size);
        solver.fh_.set_logger(None, false);
        solver
    }
    pub fn with_control<T>(&mut self, control: &Control, f: impl FnOnce(&mut Self) -> T) -> T {
        // A running clock retains its start time when cloned. Worker tasks
        // need only that clock, never the mutable user callback in Control.
        if let (Some(timer), Some(limit)) = (control.timer_, control.time_limit.filter(|&t| t >= 0.)) {
            let timer = timer.clone();
            self.fh_.set_stop_callback(Some(std::sync::Arc::new(move || (timer.read(0) > limit) as i32)));
        }
        let result = f(self);
        self.fh_.set_stop_callback(None);
        result
    }
    pub fn setup(
        &mut self,
        kkt: &mut KktMatrix,
        model: &Model,
        options: &mut Options,
        info: &mut Info,
    ) -> Int {
        if !kkt.s.empty() {
            return kOk;
        }
        let clock = Clock::new();
        options.choose_parallel(kAnalyse, true);
        options.choose_parallel(kOrderNE, true);
        // Both calls in setParallelBeforeSymbolic name kOrderNE.
        options.choose_parallel(kOrderNE, true);
        let a = &model.a_;
        let dense = a.num_nz() as f64 / a.num_col_ as f64 > kParallelNEnzPerColThresh as f64
            || a.num_nz() as f64 / a.num_row_ as f64 > kParallelNEnzPerRowThresh as f64;
        let large = a.num_row_ > kParallelNEsizeThresh || a.num_col_ > kParallelNEsizeThresh;
        options.choose_parallel(kNEStruct, dense && large);
        options.choose_parallel(kNEValues, large);
        if options.nla == kHipoNormalEqString && model.non_separable_qp() {
            options.nla = kHighsChooseString.into();
        }
        let status = self.set_nla(kkt, model, options, info);
        if status != 0 {
            return status;
        }
        let s = &kkt.s;
        let speedup = s.flops() / s.critops();
        let size = s.size() as f64 / s.sn() as f64;
        let mut tree = s.sn() > kParallelMinNumberSn
            && s.flops() > kParallelLargeFlopsThresh
            && (size > kParallelLargeSnThresh
                || (speedup > kParallelLargeSpeedupThresh && size > kParallelSmallSnThresh));
        if s.storage() / 1024. / 1024. / 1024. > kParallelLargeStorageGB
            || s.depth() as f64 > kParallelMaxTreeDepth
        {
            tree = false;
        }
        options.choose_parallel(kTree, tree);
        options.choose_parallel(kNode, true);
        let large = s.size() as f64 > kParallelSolveMinSize;
        options.choose_parallel(
            kForwardSolve,
            large && s.solve_tree_speedup() > kParallelForwardMinSpeedup,
        );
        options.choose_parallel(
            kBackwardSolve,
            large && s.solve_tree_speedup() > kParallelBackwardMinSpeedup,
        );
        options.choose_parallel(kDiagonalSolve, large);
        self.fh_
            .set_parallel(options.get_parallel(kTree), options.get_parallel(kNode));
        self.fh_.set_parallel_solve(
            options.get_parallel(kForwardSolve),
            options.get_parallel(kBackwardSolve),
            options.get_parallel(kDiagonalSolve),
        );
        info.times[kAnalyseTime] += clock.stop();
        kOk
    }
    pub fn check_memory(&self, kkt: &KktMatrix, options: &Options) -> Int {
        let margin = if options.get_parallel(kTree) {
            kMemoryMarginParallelTree
        } else {
            kMemoryMarginSerial
        };
        let required = margin * kkt.s.storage();
        if required < kMemoryCheckMinBytes && !available_memory_bytes_set_for_testing() {
            return kOk;
        }
        let available = available_memory_bytes();
        if available >= 0. && required > available && options.stop_if_no_memory {
            return kErrorPredictedOutOfMemory;
        }
        kOk
    }
    fn analyse(
        &mut self,
        ne: bool,
        kkt: &mut KktMatrix,
        model: &Model,
        options: &Options,
        info: &mut Info,
        s: &mut Symbolic,
        amd_only: bool,
    ) -> Int {
        let status = if ne {
            if kkt.ne_ready { kOk } else { kkt.build_ne_structure(model, info) }
        } else if kkt.as_ready {
            kOk
        } else {
            kkt.build_as_structure(model, info)
        };
        if status != 0 {
            return status;
        }
        let mut signs = if ne {
            vec![]
        } else {
            vec![-1; model.n_ as usize]
        };
        signs.extend(std::iter::repeat_n(1, model.m_ as usize));
        let clock = Clock::new();
        let status = self.choose_ordering(ne, kkt, &signs, options, s, amd_only);
        info.times[if ne { kAnalyseTime_NE } else { kAnalyseTime_AS }] += clock.stop();
        status
    }
    fn set_nla(
        &mut self,
        kkt: &mut KktMatrix,
        model: &Model,
        options: &mut Options,
        info: &mut Info,
    ) -> Int {
        let mut aug = Symbolic::default();
        let mut normal = Symbolic::default();
        if options.nla != kHighsChooseString {
            let ne = options.nla == kHipoNormalEqString;
            let mut s = Symbolic::default();
            let status = self.analyse(ne, kkt, model, options, info, &mut s, false);
            kkt.s = s.into();
            return status;
        }
        let possible = !model.non_separable_qp();
        let skip_as =
            possible && model.as_nz_ as f64 > model.ne_nz_ub_ as f64 * kSkipSystemNzBoundsRatio;
        let skip_ne = model.ne_nz_lb_ as f64 > model.as_nz_ as f64 * kSkipSystemNzBoundsRatio;
        let limit_from = |aug: &Symbolic| ((aug.nz() as f64 * kSystemSymbNzMult) as i64).min(kHighsIInf as i64);

        // Whether normal holds the choice among all orderings
        let mut finished_ne = false;
        // A structure of NE that stopped at a limit stops at any lower limit too
        let mut staged_ne_status = kOk;
        let mut staged_ne_limit: i64 = 0;

        // With one thread, compare the systems with amd first. Metis can make
        // AS up to kStagedOrderingMargin times cheaper, so pay for it only
        // when NE wins by more than that and fits in memory. Otherwise the
        // full selection below decides, and reuses these analyses.
        let clear_ne_winner = |normal: &Symbolic, aug: &Symbolic| {
            let effort = |s: &Symbolic| s.flops() + s.spops() * kSystemSpopsWeight;
            let avg = |s: &Symbolic| s.size() as f64 / s.sn() as f64;
            let ratio_ops = effort(normal) / effort(aug);
            let ratio_sn = avg(aug) / avg(normal);
            let margin = kStagedOrderingMargin;
            if ratio_ops * margin >= 1. / kSystemRatioOpsThresh
                && (ratio_ops * margin > kSystemRatioOpsThresh || ratio_sn * margin > kSystemRatioSnThresh)
            {
                return false;
            }
            let required = kMemoryMarginSerial * normal.storage();
            if normal.storage() > kParallelLargeStorageGB * 1024. * 1024. * 1024. {
                return false;
            }
            if required < kMemoryCheckMinBytes && !available_memory_bytes_set_for_testing() {
                return true;
            }
            let available = available_memory_bytes();
            available < 0. || required <= available
        };

        if possible
            && !skip_as
            && !skip_ne
            && options.ordering == kHighsChooseString
            && num_threads() == 1
            && kkt.build_as_structure(model, info) == 0
            && self.analyse(false, kkt, model, options, info, &mut aug, true) == 0
        {
            kkt.ne_nz_limit = limit_from(&aug);
            staged_ne_status = kkt.build_ne_structure(model, info);
            if staged_ne_status != 0 {
                staged_ne_limit = kkt.ne_nz_limit;
            } else if self.analyse(true, kkt, model, options, info, &mut normal, true) == 0
                && clear_ne_winner(&normal, &aug)
            {
                finished_ne = self.analyse(true, kkt, model, options, info, &mut normal, false) == 0;
                if finished_ne && clear_ne_winner(&normal, &aug) {
                    options.nla = kHipoNormalEqString.into();
                    kkt.s = normal.into();
                    kkt.free_as_memory();
                    return kOk;
                }
            }
            // The full selection starts without a limit, as it would have
            kkt.ne_nz_limit = kHighsIInf as i64;
        }

        let mut sa = kErrorAnalyse;
        let mut sn = kErrorAnalyse;
        if !skip_as {
            sa = self.analyse(false, kkt, model, options, info, &mut aug, false);
            if sa == 0 {
                kkt.ne_nz_limit = limit_from(&aug);
            }
        }
        if possible && (!skip_ne || sa != 0) {
            sn = if !kkt.ne_ready && staged_ne_status != 0 && kkt.ne_nz_limit <= staged_ne_limit {
                staged_ne_status
            } else if finished_ne {
                // A finished NE still stops at the limit, as analysing it would
                if *kkt.ptr_ne.last().unwrap() as i64 >= kkt.ne_nz_limit {
                    kErrorAnalyse
                } else {
                    kOk
                }
            } else {
                self.analyse(true, kkt, model, options, info, &mut normal, false)
            };
        }
        if skip_as && sn != 0 {
            sa = self.analyse(false, kkt, model, options, info, &mut aug, false);
        }
        let use_as = if sn != 0 && sa != 0 {
            return if sn == kErrorOverflow && sa == kErrorOverflow {
                kErrorOverflow
            } else {
                kErrorAnalyse
            };
        } else if sn != 0 {
            true
        } else if sa != 0 {
            false
        } else {
            let effort = |s: &Symbolic| s.flops() + s.spops() * kSystemSpopsWeight;
            let avg = |s: &Symbolic| s.size() as f64 / s.sn() as f64;
            let ratio_ops = effort(&normal) / effort(&aug);
            let ratio_sn = avg(&aug) / avg(&normal);
            ratio_ops > kSystemRatioOpsThresh
                || (ratio_sn > kSystemRatioSnThresh && ratio_ops > 1. / kSystemRatioOpsThresh)
        };
        if use_as {
            options.nla = kHipoAugmentedString.into();
            kkt.s = aug.into();
            kkt.free_ne_memory();
        } else {
            options.nla = kHipoNormalEqString.into();
            kkt.s = normal.into();
            kkt.free_as_memory();
        }
        kOk
    }
    fn choose_ordering(
        &mut self,
        ne: bool,
        kkt: &KktMatrix,
        signs: &[Int],
        options: &Options,
        s: &mut Symbolic,
        amd_only: bool,
    ) -> Int {
        let (ptr, rows) = if ne {
            (&kkt.ptr_ne, &kkt.rows_ne)
        } else {
            (&kkt.ptr_as, &kkt.rows_as)
        };
        if ne && *ptr.last().unwrap() as i64 >= kkt.ne_nz_limit {
            return kErrorAnalyse;
        }
        let n = ptr.len() as Int - 1;
        let nz = rows.len() as Int;
        let (mut fp, mut fr) = (vec![], vec![]);
        full_from_lower(n, nz, ptr, rows, &mut fp, &mut fr);
        // If amd_only, run amd alone. A later call with the result in s runs
        // the other orderings and chooses among all of them.
        let orderings = if options.ordering != kHighsChooseString {
            vec![options.ordering.as_str()]
        } else if amd_only {
            vec![kHipoAmdString]
        } else {
            vec![kHipoAmdString, kHipoMetisString]
        };
        let first = usize::from(!s.empty() && orderings.len() > 1);
        let mut success = vec![];
        let mut best = f64::INFINITY;
        if first == 1 {
            let sym = std::mem::take(s);
            best = best.min(sym.flops());
            success.push((orderings[0], sym));
        }
        for &order in &orderings[first..] {
            let mut perm = vec![0; n as usize];
            if n > 0 {
                let status = match order {
                    kHipoAmdString => self.fh_.reorder_amd(n, nz, &fr, &fp, &mut perm, true),
                    kHipoMetisString => self.fh_.reorder_metis(
                        n,
                        nz,
                        &fr,
                        &fp,
                        &mut perm,
                        true,
                        options.random_seed,
                    ),
                    kHipoRcmString => self.fh_.reorder_rcm(n, nz, &fr, &fp, &mut perm, true),
                    _ => unreachable!(),
                };
                if status != 0 {
                    continue;
                }
            }
            let mut sym = Symbolic::default();
            if self.fh_.analyse(&mut sym, n, nz, rows, ptr, signs, &perm) != 0 {
                continue;
            }
            best = best.min(sym.flops());
            success.push((order, sym));
        }
        if success.is_empty() {
            return kErrorAnalyse;
        }
        let mut best_size = 0.;
        let mut chosen = 0;
        for (i, (_, sym)) in success.iter().enumerate() {
            if sym.flops() <= kOrderingFlopsThresh * best {
                let size = sym.size() as f64 / sym.sn() as f64;
                if size > best_size {
                    best_size = size;
                    chosen = i;
                }
            }
        }
        let (order, sym) = success.swap_remove(chosen);
        *s = sym;
        if ne {
            self.ordering_ne_ = order.into();
        } else {
            self.ordering_as_ = order.into();
        }
        kOk
    }
}

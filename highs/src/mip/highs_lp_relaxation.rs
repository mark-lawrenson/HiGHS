//! Port of `mip/HighsLpRelaxation.h` and `mip/HighsLpRelaxation.cpp`.
#![forbid(unsafe_code)]
use crate::highs_api::highs::Highs;
use crate::lp_data::h_const::{kHighsIInf, kHighsInf};
use crate::lp_data::h_struct::{HighsBasis, HighsProfiling, HighsSolution};
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::{HighsCutPool, HighsCutSet};
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_mip_worker::{ActiveWorker, MipView};
use crate::mip::highs_separator::CutView;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;
use crate::util::highs_sparse_vector_sum::HighsSparseVectorSum;
use crate::io::highs_io::{c_format_g, highs_log_dev, highs_log_user};
use crate::lp_data::h_const::{
    kBasisValidityInvalid, kChooseRecord, kHighsChooseString, kHighsOffString, kHighsOnString, kHighsTiny,
    kSolutionStatusFeasible, kSubSolverSubMip, HighsBasisStatus, HighsLogType, HighsModelStatus, MatrixFormat,
};
use crate::lp_data::highs_options::{HighsOptions, kHipoString, kIpxString, kSimplexString, use_ipm};
use crate::mip::highs_domain::Reason;
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::mip::highs_mip_solver_data::{CutCliques, SearchInputs, kSolutionSourceSolveLp, kSolutionSourceUnbounded};
use crate::simplex::simplex_const::{kSimplexStrategyDual, kSimplexStrategyPrimal};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_solver_select::use_solver_selection;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_utils::{fractionality, term_is_zero};
use std::sync::Arc;

/// Cap on IPM iterations in MIP LP solves. Of 1309 IPM solves on the
/// benchmark sets, 3 needed more than this
const kMipIpmIterationLimit: HighsInt = 200;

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

/// Only the solve that produced a proof may publish it. The LP keeps its
/// buffers for subsequent conflict analysis, even across unrelated solves.
#[must_use]
pub(super) struct LpResult<'a> {
    pub status: Status,
    pub proof: Option<(&'a [HighsInt], &'a [f64], f64)>,
    pub candidate: Option<(Vec<f64>, f64, i32)>,
}

impl LpResult<'_> {
    pub(super) fn finish_worker(self, worker: &mut ActiveWorker<'_>) -> Status {
        if let Some((sol, obj, source)) = &self.candidate {
            worker.publish(sol, *obj, *source, true);
        }
        self.finish(worker.global, worker.context.cliques.as_mut())
    }

    pub(super) fn finish(self, global: &mut HighsDomain, cliques: Option<&mut CutCliques<'_>>) -> Status {
        if let (Some((inds, vals, rhs)), Some(serial)) = (self.proof, cliques) {
            serial.extract(global, inds, vals, rhs);
        }
        self.status
    }
}

/// `HighsLpRelaxation::Playground`: solves the LP from a stored iterate and
/// restores that iterate (and resolves) when dropped.
pub struct Playground<'a, 'w> {
    pub(super) lp: &'a mut HighsLpRelaxation,
    pub(super) worker: &'a mut ActiveWorker<'w>,
    iterate_stored: bool,
}

impl Playground<'_, '_> {
    pub fn solve_lp(&mut self, localdom: &mut HighsDomain) -> Status {
        let lp = &mut *self.lp;
        if self.iterate_stored {
            lp.flush_domain(localdom, false);
            lp.get_lp_solver_mut().get_iterate();
        } else {
            debug_assert!(lp.get_lp_solver().get_info().valid);
            lp.get_lp_solver_mut().put_iterate();
            lp.flush_domain(localdom, false);
            self.iterate_stored = true;
        }

        self.run(false)
    }

    fn run(&mut self, resolve_on_error: bool) -> Status {
        let inputs = self.worker.context.inputs();
        let ms = self.worker.context.view(&inputs);
        let status = self.lp.run(ms, self.worker.cutpool, resolve_on_error, self.worker.global, self.worker.get_upper_limit());
        self.lp.result(ms, status).finish_worker(self.worker)
    }
}

impl Drop for Playground<'_, '_> {
    fn drop(&mut self) {
        if self.iterate_stored {
            self.lp.get_lp_solver_mut().get_iterate();
            // Probing a branch is optional, restoring the node LP is not.
            if self.run(true) == Status::kError {
                self.lp.status = Status::kError;
            }
        }
    }
}

/// `HighsLpRelaxation::Status`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Status {
    #[default]
    kNotSet,
    kOptimal,
    kInfeasible,
    kUnscaledDualFeasible,
    kUnscaledPrimalFeasible,
    kUnscaledInfeasible,
    kUnbounded,
    kError,
}

/// `HighsLpRelaxation::LpRow::Origin` (an unscoped enum).
pub const kModel: HighsInt = 0;
pub const kCutPool: HighsInt = 1;

/// `HighsLpRelaxation::LpRow`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LpRow {
    pub origin: HighsInt,
    pub index: HighsInt,
    pub age: HighsInt,
    pub cutpoolindex: HighsInt,
}

/// At the root, substitutions change the same bounds used for dual proofs.
/// A node changes only its local bounds. Heuristic LPs have no changes to flush.
pub(super) enum LpDomain<'a> {
    Root(&'a mut HighsDomain),
    Local { changes: Option<&'a mut HighsDomain>, global: &'a HighsDomain },
}

impl LpDomain<'_> {
    fn global(&self) -> &HighsDomain {
        match self { Self::Root(root) => root, Self::Local { global, .. } => global }
    }

    fn changes(&mut self) -> Option<&mut HighsDomain> {
        match self { Self::Root(root) => Some(root), Self::Local { changes, .. } => changes.as_deref_mut() }
    }
}

/// Parallel LPs can contain both private cuts and rows copied from the master.
pub(super) struct LpCutPools<'a> {
    pub local: &'a mut HighsCutPool,
    pub global: Option<&'a HighsCutPool>,
}

impl LpCutPools<'_> {
    fn removed(&mut self, row: LpRow) {
        if let Some(global) = self.global {
            let pool = if row.cutpoolindex == global.index_ { global } else { &*self.local };
            debug_assert_eq!(pool.index_, row.cutpoolindex);
            pool.release_lp_cut(row.index);
        } else {
            debug_assert_eq!(self.local.index_, row.cutpoolindex);
            self.local.lp_cut_removed(row.index);
        }
    }
}

#[test]
fn worker_releases_same_numbered_cuts_to_their_own_pools() {
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::mip::highs_debug_sol::HighsDebugSol;
    use crate::mip::highs_mip_solver_data::HighsMipSolverData;
    use crate::mip::highs_mip_worker::ParallelSearch;
    use std::sync::atomic::Ordering;

    let mut highs = Highs::new();
    let mut callback = HighsCallback::new(&mut highs);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.col_cost_ = vec![0.; 2];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![4.; 2];
    lp.a_matrix_.start_ = vec![0; 3];
    lp.set_matrix_dimensions();
    let solution = HighsSolution::default();
    let solver = HighsMipSolver::new(&mut callback, highs.get_options(), &lp, &solution, false, 0);
    let data = HighsMipSolverData::new(&solver);
    let domain = HighsDomain::new(&solver);
    let mut global = HighsCutPool::new(2, 10, 100, 0);
    let mut local = HighsCutPool::new(2, 10, 100, 2);
    let debug = HighsDebugSol::new();
    global.insert_cut(&lp, &debug, None, &mut [0], &mut [1.], 1., false, false, false);
    local.insert_cut(&lp, &debug, Some(&global), &mut [1], &mut [1.], 2., false, false, false);
    let mut cuts = HighsCutSet::default();
    local.separate(&[3., 3.], &domain, &mut cuts, 1e-6);
    global.separate_global(&[3., 3.], &domain, &mut cuts, 1e-6, &local);
    assert_eq!(cuts.cutindices, [0, 0]);
    assert_eq!(cuts.cutpools, [2, 0]);
    assert_eq!(cuts.upper_, [2., 1.]);
    assert_eq!(global.best_observed_score, 0.);
    assert_eq!(global.ages_, [5]);
    let search = ParallelSearch {
        inputs: data.search_inputs(), domain: &domain, cuts: &global, conflicts: data.get_conflict_pool(),
        options: solver.options(), model: &lp, original: &lp, timer: &solver.timer_, submip: false,
        submip_level: 0, worker_count: 2, terminator: &solver.terminator_, termination_status: &solver.termination_status_,
    };
    let profile = Default::default();
    let view = MipView::Parallel(&search, &profile);
    assert_eq!(LpRow::cut(0, 0).get(view.into(), &local).0, [0]);
    assert_eq!(LpRow::cut(0, 2).get(view.into(), &local).0, [1]);
    assert_eq!(LpRow::cut(0, 0).get(MipView::Serial(&solver, &data.search_inputs()).into(), &global).0, [0]);

    // A term of half the drop tolerance matters at the master upper bound
    // of four. At the tightened serial bound of one only the slack remains.
    let mut live = HighsDomain::new(&solver);
    live.col_upper_[0] = 1.;
    let mut relaxation = HighsLpRelaxation::new(solver.options());
    relaxation.load_model(view, &live).unwrap();
    relaxation.add_cuts(&mut cuts);
    let aggregate = |ms, pool: &HighsCutPool| {
        let mut sum = crate::mip::highs_lp_aggregator::HighsLpAggregator::new(&relaxation);
        sum.add_row(ms, pool, &relaxation, 1, solver.options().small_matrix_value / 2.);
        let (mut inds, mut vals) = (Vec::new(), Vec::new());
        sum.get_current_aggregation(ms, &live, &relaxation, &mut inds, &mut vals, false);
        inds
    };
    assert_eq!(aggregate(view.into(), &local), [0, 3]);
    assert_eq!(aggregate(MipView::Serial(&solver, &data.search_inputs()).into(), &global), [3]);
    global.perform_aging();
    let mut pools = LpCutPools { local: &mut local, global: Some(&global) };
    pools.removed(LpRow::cut(0, 0));
    assert_eq!(global.num_lps_[0].load(Ordering::Relaxed), 0);
    assert_eq!(pools.local.num_lps_[0].load(Ordering::Relaxed), 1);
    pools.removed(LpRow::cut(0, 2));
    assert_eq!(local.ages_, [-1]);
    assert_eq!(global.ages_, [-1]);
    local.perform_aging();
    global.perform_aging();
    assert_eq!(local.ages_, [1]);
    assert_eq!(global.ages_, [1]);
}

impl LpRow {
    pub fn cut(index: HighsInt, cutpoolindex: HighsInt) -> LpRow {
        LpRow { origin: kCutPool, index, age: 0, cutpoolindex }
    }
    pub fn model(index: HighsInt) -> LpRow {
        LpRow { origin: kModel, index, age: 0, cutpoolindex: -1 }
    }
    // Copied rows retain their original pool even when the worker has a cut
    // with the same index. In serial work the local pool is already slot zero.
    fn pool<'a>(&self, ms: CutView<'a>, local: &'a HighsCutPool) -> &'a HighsCutPool {
        if self.cutpoolindex == local.index_ {
            local
        } else {
            assert_eq!(self.cutpoolindex, 0);
            ms.parallel_master_cuts().expect("only parallel LPs copy master cuts")
        }
    }

    fn get<'a>(&self, ms: CutView<'a>, local: &'a HighsCutPool) -> (&'a [HighsInt], &'a [f64]) {
        match self.origin {
            kCutPool => self.pool(ms, local).get_cut(self.index),
            _ => ms.plan().get_row(self.index),
        }
    }
    fn is_integral(&self, ms: CutView<'_>, local: &HighsCutPool) -> bool {
        match self.origin {
            kCutPool => self.pool(ms, local).cut_is_integral(self.index),
            _ => ms.plan().rowintegral[self.index as usize] != 0,
        }
    }
    fn get_max_abs_val(&self, ms: CutView<'_>, local: &HighsCutPool) -> f64 {
        match self.origin {
            kCutPool => self.pool(ms, local).get_max_abs_cut_coef(self.index),
            _ => ms.plan().max_abs_row_coef[self.index as usize],
        }
    }
}

pub(crate) struct DualProofTargets<'a> {
    pub local: &'a mut HighsDomain,
    pub global: &'a mut HighsDomain,
    pub conflicts: &'a mut HighsConflictPool,
    pub pseudocost: &'a mut HighsPseudocost,
}

pub struct HighsLpRelaxation {
    pub lpsolver: Highs,
    pub lprows: Vec<LpRow>,
    pub fractionalints: Vec<(HighsInt, f64)>,
    pub dualproofvals: Vec<f64>,
    pub dualproofinds: Vec<HighsInt>,
    pub dualproofbuffer: Vec<f64>,
    pub col_lb_buffer: Vec<f64>,
    pub col_ub_buffer: Vec<f64>,
    pub row_ep: HVector,
    pub row_ap: HighsSparseVectorSum,
    pub dualproofrhs: f64,
    pub hasdualproof: bool,
    pub objective: f64,
    pub basischeckpoint: Option<Arc<HighsBasis>>,
    pub currentbasisstored: bool,
    pub numlpiters: i64,
    pub last_age_call: i64,
    pub avg_solve_iters: f64,
    pub num_solved: i64,
    pub epochs: usize,
    pub max_num_fractional: HighsInt,
    pub status: Status,
    pub adjust_sym_branching_col: bool,
    pub solved_first_lp: bool,
    pub retrying_after_error: bool,
}

impl HighsLpRelaxation {
    pub fn new(options: &HighsOptions) -> Self {
        let mut lpsolver = Highs::new();
        lpsolver.set_option_value("output_flag", false);
        lpsolver.set_option_value("random_seed", options.random_seed);
        // Set primal feasibility tolerance for LP solves according to
        // mip_feasibility_tolerance, and smaller tolerance for dual
        // feasibility
        lpsolver.set_option_value("primal_feasibility_tolerance", options.get_mip_primal_feasibility_tolerance());
        lpsolver.set_option_value("dual_feasibility_tolerance", options.get_mip_dual_feasibility_tolerance());
        let mut row_ep = HVector::default();
        row_ep.size = 0;
        HighsLpRelaxation {
            lpsolver,
            lprows: Vec::new(),
            fractionalints: Vec::new(),
            dualproofvals: Vec::new(),
            dualproofinds: Vec::new(),
            dualproofbuffer: Vec::new(),
            col_lb_buffer: Vec::new(),
            col_ub_buffer: Vec::new(),
            row_ep,
            row_ap: HighsSparseVectorSum::default(),
            // left uninitialised by the C++ constructor
            dualproofrhs: 0.0,
            hasdualproof: false,
            objective: -kHighsInf,
            basischeckpoint: None,
            currentbasisstored: false,
            numlpiters: 0,
            last_age_call: 0,
            avg_solve_iters: 0.0,
            num_solved: 0,
            epochs: 0,
            max_num_fractional: 0,
            status: Status::kNotSet,
            adjust_sym_branching_col: true,
            solved_first_lp: true,
            retrying_after_error: false,
        }
    }

    /// `playground()`.
    pub(super) fn playground<'a, 'w>(&'a mut self, worker: &'a mut ActiveWorker<'w>) -> Playground<'a, 'w> {
        Playground { lp: self, worker, iterate_stored: false }
    }


    /// The C++ copy constructor.
    pub fn clone_from_other(other: &HighsLpRelaxation) -> Result<Self, HighsModelStatus> {
        let mut lpsolver = Highs::new();
        lpsolver.set_option_value("output_flag", false);
        lpsolver.pass_options(other.lpsolver.get_options());
        Self::pass_relaxation(&mut lpsolver, other.lpsolver.get_lp().clone())?;
        lpsolver.set_basis(other.lpsolver.get_basis(), "");
        let num_col = other.num_cols() as usize;
        let mut row_ep = HVector::default();
        row_ep.size = 0;
        Ok(HighsLpRelaxation {
            lpsolver,
            lprows: other.lprows.clone(),
            fractionalints: other.fractionalints.clone(),
            dualproofvals: Vec::new(),
            dualproofinds: Vec::new(),
            dualproofbuffer: Vec::new(),
            col_lb_buffer: vec![0.0; num_col],
            col_ub_buffer: vec![0.0; num_col],
            row_ep,
            row_ap: HighsSparseVectorSum::default(),
            // left uninitialised by the C++ copy constructor
            dualproofrhs: 0.0,
            hasdualproof: false,
            objective: -kHighsInf,
            basischeckpoint: other.basischeckpoint.clone(),
            currentbasisstored: other.currentbasisstored,
            numlpiters: 0,
            last_age_call: 0,
            avg_solve_iters: 0.0,
            num_solved: 0,
            epochs: 0,
            max_num_fractional: 0,
            status: Status::kNotSet,
            adjust_sym_branching_col: other.adjust_sym_branching_col,
            solved_first_lp: true,
            retrying_after_error: false,
        })
    }


    fn store_dual_inf_proof(&mut self, ms: MipView<'_>, local: &HighsCutPool, globaldomain: &HighsDomain) {
        debug_assert!(*self.lpsolver.get_model_status() == HighsModelStatus::kInfeasible);
        self.hasdualproof = false;
        if self.lpsolver.get_info().basis_validity == kBasisValidityInvalid {
            return;
        }
        let num_row = self.lpsolver.get_num_row();
        let num_col = self.lpsolver.get_num_col();

        if self.row_ep.size < num_row {
            self.row_ep.setup(num_row);

            if (self.row_ap.values.len() as HighsInt) < num_col {
                self.row_ap.set_dimension(num_col);
                self.dualproofvals.reserve(num_col as usize);
                self.dualproofinds.reserve(num_col as usize);
            }
        }

        self.lpsolver.get_dual_ray_sparse(&mut self.hasdualproof, &mut self.row_ep);

        if !self.hasdualproof {
            highs_log_dev(&ms.options().log_options, HighsLogType::kVerbose, "no dual ray stored\n");
            return;
        }

        self.dualproofinds.clear();
        self.dualproofvals.clear();
        self.dualproofrhs = kHighsInf;
        let mipdata = ms.mipdata();

        let mut upper = HighsCDouble::from(0.0);
        self.row_ap.clear();

        for i in 0..self.row_ep.count as usize {
            let i_row = self.row_ep.index[i];
            let r = i_row as usize;
            let weight = -self.row_ep.array[r];
            let lp = self.lpsolver.get_lp();
            if weight.abs() * self.lprows[r].get_max_abs_val(ms.into(), local) <= mipdata.progress.epsilon {
                continue;
            } else if weight > 0.0 {
                if lp.row_upper_[r] == kHighsInf {
                    continue;
                }
                upper += HighsCDouble::from(weight) * lp.row_upper_[r];
            } else {
                if lp.row_lower_[r] == -kHighsInf {
                    continue;
                }
                upper += HighsCDouble::from(weight) * lp.row_lower_[r];
            }

            let (inds, vals) = self.lprows[r].get(ms.into(), local);
            for j in 0..inds.len() {
                self.row_ap.add(inds[j], HighsCDouble::from(weight) * vals[j]);
            }
        }


        let nonzeros: Vec<HighsInt> = self.row_ap.get_nonzeros().to_vec();
        for i in nonzeros {
            let iu = i as usize;
            let exact_val = self.row_ap.get_value_cdouble(i);
            let val = exact_val.to_f64();

            if term_is_zero(val, globaldomain.col_lower_[iu], globaldomain.col_upper_[iu], mipdata.progress.epsilon) {
                continue;
            }

            let mut remove_value = val.abs() <= mipdata.progress.feastol;

            let lp = self.lpsolver.get_lp();
            if !remove_value
                && (globaldomain.col_lower_[iu] == globaldomain.col_upper_[iu] || ms.is_col_continuous(i))
            {
                // remove continuous entries and globally fixed entries
                // whenever the local LP's bound is not tighter than the
                // global bound
                if val > 0.0 {
                    remove_value = lp.col_lower_[iu] - globaldomain.col_lower_[iu] <= mipdata.progress.feastol;
                } else {
                    remove_value = globaldomain.col_upper_[iu] - lp.col_upper_[iu] <= mipdata.progress.feastol;
                }
            }

            if remove_value {
                if val < 0.0 {
                    if globaldomain.col_upper_[iu] == kHighsInf {
                        self.hasdualproof = false;
                        return;
                    }
                    upper -= exact_val * globaldomain.col_upper_[iu];
                } else {
                    if globaldomain.col_lower_[iu] == -kHighsInf {
                        self.hasdualproof = false;
                        return;
                    }
                    upper -= exact_val * globaldomain.col_lower_[iu];
                }

                continue;
            }

            self.dualproofvals.push(val);
            self.dualproofinds.push(i);
        }

        self.dualproofrhs = upper.to_f64();
        globaldomain.tighten_coefficients(&mut self.dualproofinds, &mut self.dualproofvals, &mut self.dualproofrhs);

        mipdata.debug_solution.check_cut(&self.dualproofinds, &self.dualproofvals, self.dualproofrhs);
    }
    fn store_dual_ub_proof(&mut self, ms: MipView<'_>, globaldom: &HighsDomain, upper_limit: f64) {
        debug_assert!(*self.lpsolver.get_model_status() == HighsModelStatus::kObjectiveBound);

        self.dualproofinds.clear();
        self.dualproofvals.clear();

        if self.lpsolver.get_solution().dual_valid {
            let mut inds = std::mem::take(&mut self.dualproofinds);
            let mut vals = std::mem::take(&mut self.dualproofvals);
            let mut rhs = self.dualproofrhs;
            self.hasdualproof = self.compute_dual_proof(ms, globaldom, upper_limit, &mut inds, &mut vals, &mut rhs);
            self.dualproofinds = inds;
            self.dualproofvals = vals;
            self.dualproofrhs = rhs;
        } else {
            self.hasdualproof = false;
        }

        if !self.hasdualproof {
            self.dualproofrhs = kHighsInf;
        }
    }
    fn check_dual_proof(&self, ms: MipView<'_>) -> bool {
        if !self.hasdualproof {
            return true;
        }
        if self.dualproofrhs == kHighsInf {
            return false;
        }

        let mut viol = HighsCDouble::from(-self.dualproofrhs);

        let lp = self.lpsolver.get_lp();

        for i in 0..self.dualproofinds.len() {
            let col = self.dualproofinds[i] as usize;
            if self.dualproofvals[i] > 0.0 {
                if lp.col_lower_[col] == -kHighsInf {
                    return false;
                }
                viol += self.dualproofvals[i] * lp.col_lower_[col];
            } else {
                debug_assert!(self.dualproofvals[i] < 0.0);
                if lp.col_upper_[col] == kHighsInf {
                    return false;
                }
                viol += self.dualproofvals[i] * lp.col_upper_[col];
            }
        }

        viol > ms.mipdata().progress.feastol
    }

    pub fn get_cut_pool(&self, ms: &HighsMipSolver, num_col: &mut HighsInt, num_cut: &mut HighsInt, cut_lower: &mut Vec<f64>, cut_upper: &mut Vec<f64>, cut_matrix: &mut HighsSparseMatrix) {
        let lp = self.lpsolver.get_lp();
        *num_col = lp.num_col_;
        let num_lp_row = lp.num_row_;
        let num_model_row = ms.num_row();
        *num_cut = num_lp_row - num_model_row;
        let nc = *num_cut as usize;
        cut_lower.resize(nc, 0.0);
        cut_upper.resize(nc, 0.0);
        // Get a map from row index to cut row index
        let mut cut_row_index: Vec<HighsInt> = vec![-1; num_lp_row as usize];
        let mut cut_num: usize = 0;
        for i_row in 0..lp.num_row_ as usize {
            if self.lprows[i_row].origin != kCutPool {
                continue;
            }
            cut_row_index[i_row] = cut_num as HighsInt;
            cut_lower[cut_num] = lp.row_lower_[i_row];
            cut_upper[cut_num] = lp.row_upper_[i_row];
            cut_num += 1;
        }
        debug_assert!(cut_num == nc);

        cut_matrix.num_col_ = lp.num_col_;
        cut_matrix.num_row_ = *num_cut;
        cut_matrix.format_ = MatrixFormat::kRowwise;

        let a = &lp.a_matrix_;
        let mut cut_matrix_length: Vec<HighsInt> = vec![0; nc];
        for i_col in 0..lp.num_col_ as usize {
            for i_el in a.start_[i_col] as usize..a.start_[i_col + 1] as usize {
                let i_cut = cut_row_index[a.index_[i_el] as usize];
                if i_cut >= 0 {
                    cut_matrix_length[i_cut as usize] += 1;
                }
            }
        }
        cut_matrix.start_.resize(nc + 1, 0);
        cut_matrix.start_[0] = 0;
        let mut num_cut_nz: HighsInt = 0;
        for i_cut in 0..nc {
            let length = cut_matrix_length[i_cut];
            cut_matrix_length[i_cut] = cut_matrix.start_[i_cut];
            num_cut_nz += length;
            cut_matrix.start_[i_cut + 1] = num_cut_nz;
        }
        cut_matrix.index_.resize(num_cut_nz as usize, 0);
        cut_matrix.value_.resize(num_cut_nz as usize, 0.0);
        for i_col in 0..lp.num_col_ as usize {
            for i_el in a.start_[i_col] as usize..a.start_[i_col + 1] as usize {
                let i_cut = cut_row_index[a.index_[i_el] as usize];
                if i_cut >= 0 {
                    let pos = cut_matrix_length[i_cut as usize] as usize;
                    cut_matrix.index_[pos] = i_col as HighsInt;
                    cut_matrix.value_[pos] = a.value_[i_el];
                    cut_matrix_length[i_cut as usize] += 1;
                }
            }
        }
    }

    fn pass_relaxation(solver: &mut Highs, model: HighsLp) -> Result<(), HighsModelStatus> {
        // A rejected model leaves an empty solver. Running it can succeed,
        // but that success says nothing about the requested relaxation.
        if solver.pass_model(model) == HighsStatus::kError || solver.get_lp().num_col_ == 0 {
            return Err(HighsModelStatus::kSolveError);
        }
        Ok(())
    }

    pub(super) fn load_model(&mut self, ms: MipView<'_>, globaldom: &HighsDomain) -> Result<(), HighsModelStatus> {
        let mut lpmodel: HighsLp = ms.model().clone();
        lpmodel.col_lower_ = globaldom.col_lower_.clone();
        lpmodel.col_upper_ = globaldom.col_upper_.clone();
        lpmodel.offset_ = 0.0;
        self.lprows.clear();
        self.lprows.reserve(lpmodel.num_row_ as usize);
        for i in 0..lpmodel.num_row_ {
            self.lprows.push(LpRow::model(i));
        }
        lpmodel.integrality_.clear();
        let num_col = lpmodel.num_col_ as usize;
        self.lpsolver.clear_solver();
        self.lpsolver.clear_model();
        Self::pass_relaxation(&mut self.lpsolver, lpmodel)?;
        self.col_lb_buffer.resize(num_col, 0.0);
        self.col_ub_buffer.resize(num_col, 0.0);
        Ok(())
    }

    /// Only a required solve stops the MIP. Optional probes may simply fail.
    pub(super) fn failure_status(&self) -> HighsModelStatus {
        use HighsModelStatus::*;
        match *self.lpsolver.get_model_status() {
            // The LP's time limit is what remains of the MIP's, and an
            // interrupt is the user's. As in C++, an LP that stops at its own
            // iteration or memory limit is an LP error the search goes on from.
            limit @ (kTimeLimit | kInterrupt | kHighsInterrupt) => limit,
            _ => kSolveError,
        }
    }

    /// `getRow(row, len, inds, vals)`.
    pub(super) fn get_row<'a>(&self, ms: CutView<'a>, local: &'a HighsCutPool, row: HighsInt) -> (&'a [HighsInt], &'a [f64]) {
        debug_assert!((row as usize) < self.lprows.len());
        self.lprows[row as usize].get(ms, local)
    }

    pub(super) fn is_row_integral(&self, ms: CutView<'_>, local: &HighsCutPool, row: HighsInt) -> bool {
        debug_assert!((row as usize) < self.lprows.len());
        self.lprows[row as usize].is_integral(ms, local)
    }

    pub fn set_adjust_symmetric_branching_col(&mut self, adjust_sym_branching_col: bool) {
        self.adjust_sym_branching_col = adjust_sym_branching_col;
    }

    pub fn reset_to_global_domain(&mut self, globaldom: &HighsDomain) {
        self.lpsolver.change_cols_bounds_by_range(
            0,
            self.num_cols() - 1,
            &globaldom.col_lower_,
            &globaldom.col_upper_,
        );
    }

    pub(super) fn compute_basic_degenerate_duals(
        &mut self, ms: MipView<'_>, local: &HighsCutPool,
        threshold: f64,
        mut proof: Option<DualProofTargets<'_>>,
    ) {
        if !self.lpsolver.has_invert() {
            return;
        }
        let mipdata = ms.mipdata();

        let mut k: HighsInt = 0;
        for &col in mipdata.integral_cols {
            let c = col as usize;
            let lp = self.lpsolver.get_lp();
            if self.lpsolver.get_basis().col_status[c] != HighsBasisStatus::kBasic {
                continue;
            }
            let lb = lp.col_lower_[c];
            let ub = lp.col_upper_[c];
            if ub - lb < mipdata.progress.feastol {
                continue;
            }

            // const_cast of the solution in the C++
            let solution = &mut self.lpsolver.solution_;
            if solution.col_value[c] - lb < ub - solution.col_value[c] {
                if solution.col_value[c] > lb + mipdata.progress.feastol {
                    continue;
                }

                solution.col_dual[c] = 1.0;
                k += 1;
            } else {
                if solution.col_value[c] < ub - mipdata.progress.feastol {
                    continue;
                }

                solution.col_dual[c] = -1.0;
                k += 1;
            }
        }

        if k == 0 {
            return;
        }

        let num_row = self.lpsolver.get_lp().num_row_;
        let num_col = self.lpsolver.get_lp().num_col_;

        if self.row_ep.size < num_row {
            self.row_ep.setup(num_row);

            if (self.row_ap.values.len() as HighsInt) < num_col {
                self.row_ap.set_dimension(num_col);
                self.dualproofvals.reserve(num_col as usize);
                self.dualproofinds.reserve(num_col as usize);
            }
        }

        // The basic index does not change while the rows of the inverse are
        // computed below.
        let basic_index: Vec<HighsInt> = self.lpsolver.get_basic_variables_array().to_vec();

        let mut row: usize = 0;
        while k > 0 {
            let var = basic_index[row];
            row += 1;
            if var >= num_col {
                continue;
            }
            let v = var as usize;
            if self.lpsolver.solution_.col_dual[v].abs() != 1.0 {
                continue;
            }

            k -= 1;
            self.lpsolver.get_basis_inverse_row_sparse((row - 1) as HighsInt, &mut self.row_ep);

            let sign = self.lpsolver.solution_.col_dual[v];
            self.lpsolver.solution_.col_dual[v] = 0.0;
            let mut degenerate_col_dual = kHighsInf;
            {
                let lp = self.lpsolver.get_lp();
                let solution = self.lpsolver.get_solution();
                for i in 0..self.row_ep.count as usize {
                    let r = self.row_ep.index[i] as usize;
                    let lb = lp.row_lower_[r];
                    let ub = lp.row_upper_[r];
                    if lb == ub {
                        continue;
                    }
                    let dual = solution.row_dual[r];

                    let val = -sign * self.row_ep.array[r];
                    if val > 0.0 {
                        if solution.row_value[r] - lb > mipdata.progress.feastol {
                            degenerate_col_dual = min_f(degenerate_col_dual, -dual / val);
                            if degenerate_col_dual < threshold {
                                break;
                            }
                        }
                    } else {
                        if ub - solution.row_value[r] > mipdata.progress.feastol {
                            degenerate_col_dual = min_f(degenerate_col_dual, -dual / val);
                            if degenerate_col_dual < threshold {
                                break;
                            }
                        }
                    }
                }
            }

            if degenerate_col_dual < threshold {
                continue;
            }

            self.row_ap.clear();
            for i in 0..self.row_ep.count as usize {
                let i_row = self.row_ep.index[i] as usize;

                let (inds, vals) = self.lprows[i_row].get(ms.into(), local);
                for j in 0..inds.len() {
                    self.row_ap.add(inds[j], self.row_ep.array[i_row] * vals[j]);
                }
            }

            let eps = mipdata.progress.epsilon;
            self.row_ap.cleanup(|_, val| val.abs() <= eps);

            {
                let lp = self.lpsolver.get_lp();
                let solution = self.lpsolver.get_solution();
                for &i_col in &self.row_ap.nonzeroinds {
                    if i_col == var {
                        continue;
                    }
                    let c = i_col as usize;

                    let lb = lp.col_lower_[c];
                    let ub = lp.col_upper_[c];
                    if lb == ub {
                        continue;
                    }
                    let dual = solution.col_dual[c];

                    let val = sign * self.row_ap.get_value(i_col);
                    if val > mipdata.progress.epsilon {
                        if solution.col_value[c] - lb > mipdata.progress.feastol {
                            degenerate_col_dual = min_f(degenerate_col_dual, -dual / val);
                            if degenerate_col_dual < threshold {
                                break;
                            }
                        }
                    } else if val < -mipdata.progress.epsilon {
                        if ub - solution.col_value[c] > mipdata.progress.feastol {
                            degenerate_col_dual = min_f(degenerate_col_dual, -dual / val);
                            if degenerate_col_dual < threshold {
                                break;
                            }
                        }
                    }
                }
            }

            if degenerate_col_dual < threshold {
                continue;
            }

            if degenerate_col_dual == kHighsInf && let Some(targets) = &mut proof {
                let lp = self.lpsolver.get_lp();
                let solution = self.lpsolver.get_solution();
                let mut rhs = HighsCDouble::from(0.0);
                for i in 0..self.row_ep.count as usize {
                    let r = self.row_ep.index[i] as usize;
                    let lb = lp.row_lower_[r];
                    let ub = lp.row_upper_[r];

                    let val = sign * self.row_ep.array[r];
                    if ub == lb || val > mipdata.progress.epsilon {
                        rhs += val * ub;
                    } else if val < -mipdata.progress.epsilon {
                        rhs += val * lb;
                    } else {
                        rhs += val * solution.row_value[r];
                    }
                }

                let nnz = self.row_ap.nonzeroinds.len();
                self.dualproofvals.resize(nnz, 0.0);
                for i in 0..nnz {
                    self.dualproofvals[i] = sign * self.row_ap.get_value(self.row_ap.nonzeroinds[i]);
                }

                let domchg = if sign == 1.0 {
                    HighsDomainChange::new(lp.col_lower_[v], var, HighsBoundType::kUpper)
                } else {
                    HighsDomainChange::new(lp.col_upper_[v], var, HighsBoundType::kLower)
                };

                targets.local.conflict_analyze_reconvergence(
                    mipdata.conflict_inputs(),
                    &domchg,
                    &self.row_ap.nonzeroinds,
                    &self.dualproofvals,
                    rhs.to_f64(),
                    targets.conflicts,
                    targets.global,
                    targets.pseudocost,
                );

                continue;
            }

            self.lpsolver.solution_.col_dual[v] = sign * degenerate_col_dual;
        }
    }

    pub fn get_avg_solve_iters(&self) -> f64 {
        self.avg_solve_iters
    }

    pub(super) fn get_row_len(&self, ms: CutView<'_>, local: &HighsCutPool, row: HighsInt) -> HighsInt {
        self.get_row(ms, local, row).0.len() as HighsInt
    }

    pub(super) fn get_max_abs_row_val(&self, ms: CutView<'_>, local: &HighsCutPool, row: HighsInt) -> f64 {
        self.lprows[row as usize].get_max_abs_val(ms, local)
    }

    pub fn get_lp(&self) -> &HighsLp {
        self.lpsolver.get_lp()
    }

    pub fn get_solution(&self) -> &HighsSolution {
        self.lpsolver.get_solution()
    }

    pub fn slack_upper(&self, row: HighsInt, globaldom: &HighsDomain) -> f64 {
        let rowupper = self.row_upper(row);
        let lprow = &self.lprows[row as usize];
        match lprow.origin {
            kCutPool => rowupper,
            _ => {
                if rowupper != kHighsInf {
                    return rowupper;
                }
                globaldom.get_max_activity(lprow.index)
            }
        }
    }

    pub(super) fn slack_lower(&self, ms: CutView<'_>, local: &HighsCutPool, row: HighsInt, globaldom: &HighsDomain) -> f64 {
        let lprow = &self.lprows[row as usize];
        match lprow.origin {
            kCutPool => globaldom
                .get_min_cut_activity(lprow.pool(ms, local), lprow.index),
            _ => {
                let rowlower = self.row_lower(row);
                if rowlower != -kHighsInf {
                    return rowlower;
                }
                globaldom.get_min_activity(lprow.index)
            }
        }
    }

    pub fn row_lower(&self, row: HighsInt) -> f64 {
        self.get_lp().row_lower_[row as usize]
    }

    pub fn row_upper(&self, row: HighsInt) -> f64 {
        self.get_lp().row_upper_[row as usize]
    }

    pub(super) fn col_lower(&self, ms: CutView<'_>, local: &HighsCutPool, col: HighsInt, globaldom: &HighsDomain) -> f64 {
        let num_col = self.get_lp().num_col_;
        if col < num_col { self.get_lp().col_lower_[col as usize] } else { self.slack_lower(ms, local, col - num_col, globaldom) }
    }

    pub fn col_upper(&self, col: HighsInt, globaldom: &HighsDomain) -> f64 {
        let num_col = self.get_lp().num_col_;
        if col < num_col { self.get_lp().col_upper_[col as usize] } else { self.slack_upper(col - num_col, globaldom) }
    }

    pub(super) fn is_col_integral(&self, ms: CutView<'_>, local: &HighsCutPool, col: HighsInt) -> bool {
        let num_col = self.get_lp().num_col_;
        if col < num_col { ms.is_col_integral(col) } else { self.is_row_integral(ms, local, col - num_col) }
    }

    pub fn solution_value(&self, col: HighsInt) -> f64 {
        let num_col = self.get_lp().num_col_;
        if col < num_col { self.get_solution().col_value[col as usize] } else { self.get_solution().row_value[(col - num_col) as usize] }
    }

    pub fn get_status(&self) -> Status {
        self.status
    }

    pub fn get_solver_info(&self) -> &HighsInfo {
        self.lpsolver.get_info()
    }

    pub fn get_num_lp_iterations(&self) -> i64 {
        self.numlpiters
    }

    pub fn integer_feasible(&self) -> bool {
        (self.status == Status::kOptimal || self.status == Status::kUnscaledPrimalFeasible)
            && self.fractionalints.is_empty()
    }

    pub(super) fn compute_best_estimate(&self, ms: MipView<'_>, ps: &HighsPseudocost) -> f64 {
        let mut estimate = HighsCDouble::from(self.objective);

        if !self.fractionalints.is_empty() {
            // because the pseudocost may be zero, we add an offset to the
            // pseudocost so that we always have some part of the estimate
            // depending on the fractionality.

            let mipdata = ms.mipdata();
            let mut increase = HighsCDouble::from(0.0);
            let offset =
                mipdata.progress.feastol * max_f(self.objective.abs(), 1.0) / mipdata.integral_cols.len() as f64;

            for f in &self.fractionalints {
                increase += min_f(
                    ps.get_pseudocost_up_offset(f.0, f.1, offset),
                    ps.get_pseudocost_down_offset(f.0, f.1, offset),
                );
            }

            estimate += increase.to_f64();
        }

        estimate.to_f64()
    }

    pub fn compute_lp_degneracy(&self, localdomain: &HighsDomain) -> f64 {
        if !self.lpsolver.get_solution().dual_valid || !self.lpsolver.get_basis().valid {
            return 1.0;
        }

        let dual_feas_tol = self.lpsolver.get_info().max_dual_infeasibility;

        let basis = self.lpsolver.get_basis();
        let sol = self.lpsolver.get_solution();
        let lp = self.lpsolver.get_lp();

        let mut num_fixed_rows: HighsInt = 0;
        let mut num_inequalities: HighsInt = 0;
        let mut num_basic_equalities: HighsInt = 0;

        for i in 0..self.num_rows() as usize {
            if lp.row_lower_[i] != lp.row_upper_[i] {
                num_inequalities += 1;

                if basis.row_status[i] != HighsBasisStatus::kBasic {
                    if sol.row_dual[i].abs() > dual_feas_tol {
                        num_fixed_rows += 1;
                    }
                }
            } else {
                num_basic_equalities += (basis.row_status[i] == HighsBasisStatus::kBasic) as HighsInt;
            }
        }

        let mut num_already_fixed_cols: HighsInt = 0;
        let mut num_fixed_cols: HighsInt = 0;
        for i in 0..self.num_cols() as usize {
            if basis.col_status[i] != HighsBasisStatus::kBasic {
                if sol.col_dual[i].abs() > dual_feas_tol {
                    num_fixed_cols += 1;
                } else if localdomain.col_lower_[i] == localdomain.col_upper_[i] {
                    num_already_fixed_cols += 1;
                }
            }
        }

        let num_rows = self.num_rows();
        let num_cols = self.num_cols();
        let base = num_cols - num_already_fixed_cols + num_inequalities + num_basic_equalities - num_rows;

        let degenerate_column_share =
            if base > 0 { 1.0 - (num_fixed_cols + num_fixed_rows) as f64 / base as f64 } else { 0.0 };

        let var_cons_ratio = if num_rows > 0 {
            (num_cols + num_inequalities + num_basic_equalities
                - num_fixed_cols
                - num_fixed_rows
                - num_already_fixed_cols) as f64
                / num_rows as f64
        } else {
            1.0
        };
        let fac1 =
            if degenerate_column_share < 0.8 { 1.0 } else { 10.0f64.powf(10.0 * (degenerate_column_share - 0.7)) };
        let fac2 = if var_cons_ratio < 2.0 { 1.0 } else { 10.0 * var_cons_ratio };

        fac1 * fac2
    }

    pub fn scaled_optimal(status: Status) -> bool {
        matches!(
            status,
            Status::kOptimal | Status::kUnscaledDualFeasible | Status::kUnscaledPrimalFeasible | Status::kUnscaledInfeasible
        )
    }

    pub fn unscaled_primal_feasible(status: Status) -> bool {
        matches!(status, Status::kOptimal | Status::kUnscaledPrimalFeasible)
    }

    pub fn unscaled_dual_feasible(status: Status) -> bool {
        matches!(status, Status::kOptimal | Status::kUnscaledDualFeasible)
    }

    pub fn recover_basis(&mut self) {
        if let Some(basis) = &self.basischeckpoint {
            let basis = Arc::clone(basis);
            self.lpsolver.set_basis(&basis, "HighsLpRelaxation::recoverBasis");
            self.currentbasisstored = true;
        }
    }

    /// `setObjectiveLimit(objlim = kHighsInf)`.
    pub(super) fn set_objective_limit(&mut self, ms: MipView<'_>, objlim: f64) {
        let mipdata = ms.mipdata();
        let offset = if mipdata.progress.objective_function.is_integral() {
            0.5 / mipdata.progress.objective_function.integral_scale()
        } else {
            max_f(1000.0 * mipdata.progress.feastol, objlim.abs() * kHighsTiny)
        };

        self.lpsolver.set_option_value("objective_bound", objlim + offset);
    }

    pub fn store_basis(&mut self) {
        if !self.currentbasisstored && self.lpsolver.get_basis().valid {
            self.basischeckpoint = Some(Arc::new(self.lpsolver.get_basis().clone()));
            self.currentbasisstored = true;
        }
    }

    pub fn get_stored_basis(&self) -> Option<Arc<HighsBasis>> {
        self.basischeckpoint.clone()
    }

    pub fn set_stored_basis(&mut self, basis: Option<Arc<HighsBasis>>) {
        self.basischeckpoint = basis;
        self.currentbasisstored = false;
    }



    pub fn num_rows(&self) -> HighsInt {
        self.lpsolver.get_num_row()
    }

    pub fn num_cols(&self) -> HighsInt {
        self.lpsolver.get_num_col()
    }

    pub fn num_nonzeros(&self) -> HighsInt {
        self.lpsolver.get_num_nz()
    }

    pub fn add_cuts(&mut self, cutset: &mut HighsCutSet) {
        let numcuts = cutset.num_cuts();
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lprows.len() as HighsInt);
        if numcuts > 0 {
            self.status = Status::kNotSet;
            self.currentbasisstored = false;
            self.basischeckpoint = None;

            self.lprows.reserve(numcuts as usize);
            for i in 0..numcuts as usize {
                self.lprows.push(LpRow::cut(cutset.cutindices[i], cutset.cutpools[i]));
            }

            let success = self.lpsolver.add_rows(
                numcuts,
                &cutset.lower_,
                &cutset.upper_,
                cutset.ar_value_.len() as HighsInt,
                &cutset.ar_start_,
                &cutset.ar_index_,
                &cutset.ar_value_,
            ) == HighsStatus::kOk;
            debug_assert!(success);
            let _ = success;
            debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
            cutset.clear();
        }
    }

    /// `performAging(deleteRows = false)`.
    pub(super) fn perform_aging(&mut self, ms: MipView<'_>, mut pools: Option<LpCutPools<'_>>) {
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
        let delete_rows = pools.is_some();
        let mut agelimit: HighsInt;

        if self.lpsolver.get_info().basis_validity == kBasisValidityInvalid
            || self.lpsolver.get_info().max_dual_infeasibility > ms.mipdata().progress.feastol
            || !self.lpsolver.get_solution().dual_valid
        {
            return;
        }

        if delete_rows {
            agelimit = ms.options().mip_lp_age_limit;

            self.epochs += 1;
            if self.epochs % std::cmp::max(agelimit >> 1, 2 as HighsInt) as usize != 0 {
                agelimit = kHighsIInf;
            } else if (self.epochs as HighsInt) < agelimit {
                agelimit = self.epochs as HighsInt;
            }
        } else {
            if self.last_age_call == self.numlpiters {
                return;
            }
            agelimit = kHighsIInf;
        }

        self.last_age_call = self.numlpiters;

        let nlprows = self.num_rows();
        let nummodelrows = ms.num_row();
        let mut deletemask: Vec<HighsInt> = Vec::new();

        let dual_feasibility_tolerance = self.lpsolver.get_options().dual_feasibility_tolerance;
        let mut ndelcuts: HighsInt = 0;
        for i in nummodelrows..nlprows {
            let iu = i as usize;
            debug_assert!(self.lprows[iu].origin == kCutPool);
            if self.lpsolver.get_basis().row_status[iu] == HighsBasisStatus::kBasic {
                self.lprows[iu].age += (delete_rows || self.lprows[iu].age != 0) as HighsInt;
                if self.lprows[iu].age > agelimit {
                    if ndelcuts == 0 {
                        deletemask.resize(nlprows as usize, 0);
                    }
                    ndelcuts += 1;
                    deletemask[iu] = 1;
                    pools.as_mut().expect("only deletion passes expire rows").removed(self.lprows[iu]);
                }
            } else if self.lpsolver.get_solution().row_dual[iu].abs() > dual_feasibility_tolerance {
                self.lprows[iu].age = 0;
            }
        }

        self.remove_cuts_masked(ms, ndelcuts, &mut deletemask);
    }

    pub(super) fn reset_ages(&mut self, ms: MipView<'_>) {
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);

        if self.lpsolver.get_info().basis_validity == kBasisValidityInvalid
            || self.lpsolver.get_info().max_dual_infeasibility > ms.mipdata().progress.feastol
            || !self.lpsolver.get_solution().dual_valid
        {
            return;
        }

        let nlprows = self.num_rows();
        let nummodelrows = ms.num_row();
        let dual_feasibility_tolerance = self.lpsolver.get_options().dual_feasibility_tolerance;

        for i in nummodelrows..nlprows {
            let iu = i as usize;
            debug_assert!(self.lprows[iu].origin == kCutPool);
            if self.lpsolver.get_basis().row_status[iu] != HighsBasisStatus::kBasic
                && self.lpsolver.get_solution().row_dual[iu].abs() > dual_feasibility_tolerance
            {
                self.lprows[iu].age = 0;
            }
        }
    }

    pub fn notify_cut_pools_lp_copied(&mut self, ms: &HighsMipSolver, n: HighsInt) {
        for (pool, cut) in self.copied_cuts(ms.num_row()) {
            ms.mipdata().cutpools[pool].increase_num_lps(cut, n);
        }
    }

    pub(super) fn copied_cuts(&self, modelrows: HighsInt) -> impl Iterator<Item = (usize, HighsInt)> {
        (modelrows..self.num_rows()).filter_map(|i| {
            let row = &self.lprows[i as usize];
            (row.origin == kCutPool).then_some((row.cutpoolindex as usize, row.index))
        })
    }

    /// `removeObsoleteRows(notifyPool = true)`.
    pub(super) fn remove_obsolete_rows(&mut self, ms: MipView<'_>, mut pool: Option<&mut HighsCutPool>) {
        let nlprows = self.num_rows();
        let nummodelrows = ms.num_row();
        let mut deletemask: Vec<HighsInt> = Vec::new();

        let mut ndelcuts: HighsInt = 0;
        for i in nummodelrows..nlprows {
            let iu = i as usize;
            debug_assert!(self.lprows[iu].origin == kCutPool);
            if self.lpsolver.get_basis().row_status[iu] == HighsBasisStatus::kBasic {
                if ndelcuts == 0 {
                    deletemask.resize(nlprows as usize, 0);
                }
                ndelcuts += 1;
                deletemask[iu] = 1;
                if let Some(pool) = pool.as_deref_mut() {
                    debug_assert_eq!(pool.index_, self.lprows[iu].cutpoolindex);
                    pool.lp_cut_removed(self.lprows[iu].index);
                }
            }
        }

        self.remove_cuts_masked(ms, ndelcuts, &mut deletemask);
    }

    pub fn remove_worker_specific_rows(&mut self, ms: &HighsMipSolver) {
        self.remove_worker_rows(ms, || ms.mipdata().search_inputs());
    }

    pub(super) fn remove_worker_rows<'a>(&mut self, ms: &HighsMipSolver, inputs: impl FnOnce() -> SearchInputs<'a>) {
        let nlprows = self.num_rows();
        let nummodelrows = ms.num_row();
        let mut deletemask: Vec<HighsInt> = Vec::new();

        let mut ndelcuts: HighsInt = 0;
        for i in nummodelrows..nlprows {
            let iu = i as usize;
            debug_assert!(self.lprows[iu].origin == kCutPool);
            if self.lprows[iu].cutpoolindex > 0 {
                if ndelcuts == 0 {
                    deletemask.resize(nlprows as usize, 0);
                }
                ndelcuts += 1;
                deletemask[iu] = 1;
            }
        }

        if ndelcuts > 0 {
            let inputs = inputs();
            let mut root_basis = inputs.firstrootbasis.clone();
            root_basis.row_status.resize(self.num_rows() as usize, HighsBasisStatus::kBasic);
            self.get_lp_solver_mut().set_basis(&root_basis, "");
            self.remove_cuts_masked(MipView::Serial(ms, &inputs), ndelcuts, &mut deletemask);
        }
    }

    /// `removeCuts(ndelcuts, deletemask)`.
    pub(super) fn remove_cuts_masked(&mut self, ms: MipView<'_>, ndelcuts: HighsInt, deletemask: &mut Vec<HighsInt>) {
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
        if ndelcuts > 0 {
            let mut basis = self.lpsolver.get_basis().clone();
            let nlprows = self.lpsolver.get_num_row();
            self.lpsolver.delete_rows_by_mask(deletemask);
            for i in ms.num_row()..nlprows {
                let iu = i as usize;
                if deletemask[iu] >= 0 {
                    let d = deletemask[iu] as usize;
                    self.lprows[d] = self.lprows[iu];
                    basis.row_status[d] = basis.row_status[iu];
                }
            }

            debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);

            let newlen = basis.row_status.len() - ndelcuts as usize;
            basis.row_status.truncate(newlen);
            let newlen = self.lprows.len() - ndelcuts as usize;
            self.lprows.truncate(newlen);

            debug_assert!(self.lpsolver.get_lp().num_row_ == self.lprows.len() as HighsInt);
            basis.debug_origin_name = "HighsLpRelaxation::removeCuts".to_string();
            self.lpsolver.set_basis(&basis, "");
            let mut profile = ms.profiling();
            profile.solve_call("LP0", ms.submip());
            // C++ removeCuts only re-runs the LP. A failed run leaves a cached
            // solution that predates the row deletion; any other status, such
            // as a cutoff at the objective bound, is a valid result.
            if self.lpsolver.optimize_lp_with_profile(&mut profile) == HighsStatus::kError {
                self.status = Status::kError;
            }
        }
    }

    /// `removeCuts()`.
    pub(super) fn remove_cuts(&mut self, ms: MipView<'_>, mut pools: LpCutPools<'_>) {
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
        let nlprows = self.lpsolver.get_num_row();
        let modelrows = ms.num_row();

        self.lpsolver.delete_rows_by_range(modelrows, nlprows - 1);
        for i in modelrows..nlprows {
            let iu = i as usize;
            if self.lprows[iu].origin == kCutPool {
                pools.removed(self.lprows[iu]);
            }
        }
        self.lprows.truncate(modelrows as usize);
        debug_assert!(self.lpsolver.get_lp().num_row_ == self.lpsolver.get_lp().row_lower_.len() as HighsInt);
    }

    /// `flushDomain(domain, continuous = false)`.
    pub fn flush_domain(&mut self, domain: &mut HighsDomain, continuous: bool) {

        if !domain.get_changed_cols().is_empty() {
            self.currentbasisstored = false;
            if !continuous {
                domain.remove_continuous_changed_cols();
            }
            let num_chg_cols = domain.get_changed_cols().len();
            if num_chg_cols == 0 {
                return;
            }
            let chg_cols = domain.get_changed_cols();
            for i in 0..num_chg_cols {
                let col = chg_cols[i] as usize;
                self.col_lb_buffer[i] = domain.col_lower_[col];
                self.col_ub_buffer[i] = domain.col_upper_[col];
            }

            self.lpsolver.change_cols_bounds_by_set(
                num_chg_cols as HighsInt,
                chg_cols,
                &self.col_lb_buffer,
                &self.col_ub_buffer,
            );

            domain.clear_changed_cols();
        }
    }

    /// `getDualProof(inds, vals, rhs, len)`: (inds, vals, rhs).
    pub fn get_dual_proof(&self) -> (&[HighsInt], &[f64], f64) {
        (&self.dualproofinds, &self.dualproofvals, self.dualproofrhs)
    }

    /// The caller decides whether the proof should update the clique table.
    pub(super) fn compute_dual_proof(
        &self, ms: MipView<'_>,
        globaldomain: &HighsDomain,
        upperbound: f64,
        inds: &mut Vec<HighsInt>,
        vals: &mut Vec<f64>,
        rhs: &mut f64,
    ) -> bool {
        let mipdata = ms.mipdata();
        let mut row_dual: Vec<f64> = self.lpsolver.get_solution().row_dual.clone();

        let lp = self.lpsolver.get_lp();

        debug_assert!(upperbound.is_finite());
        let mut upper = HighsCDouble::from(upperbound);

        for i in 0..lp.num_row_ as usize {
            // @FlipRowDual row_dual[i] < 0 became row_dual[i] > 0
            if row_dual[i] > 0.0 {
                if lp.row_lower_[i] != -kHighsInf {
                    // @FlipRowDual += became -=
                    upper -= HighsCDouble::from(row_dual[i]) * lp.row_lower_[i];
                } else {
                    row_dual[i] = 0.0;
                }
                // @FlipRowDual row_dual[i] > 0 became row_dual[i] < 0
            } else if row_dual[i] < 0.0 {
                if lp.row_upper_[i] != kHighsInf {
                    // @FlipRowDual += became -=
                    upper -= HighsCDouble::from(row_dual[i]) * lp.row_upper_[i];
                } else {
                    row_dual[i] = 0.0;
                }
            }
        }

        inds.clear();
        vals.clear();
        inds.reserve(lp.num_col_ as usize);
        vals.reserve(lp.num_col_ as usize);
        let a = &lp.a_matrix_;
        for i in 0..lp.num_col_ as usize {
            let start = a.start_[i] as usize;
            let end = a.start_[i + 1] as usize;

            let mut exact_val = HighsCDouble::from(lp.col_cost_[i]);

            for j in start..end {
                if row_dual[a.index_[j] as usize] == 0.0 {
                    continue;
                }
                // @FlipRowDual += became -=
                exact_val -= HighsCDouble::from(a.value_[j]) * row_dual[a.index_[j] as usize];
            }

            let val = exact_val.to_f64();

            if term_is_zero(val, globaldomain.col_lower_[i], globaldomain.col_upper_[i], mipdata.progress.epsilon) {
                continue;
            }

            let mut remove_value = val.abs() <= mipdata.progress.feastol;

            if !remove_value
                && (globaldomain.col_lower_[i] == globaldomain.col_upper_[i] || ms.is_col_continuous(i as HighsInt))
            {
                let col_value = self.lpsolver.get_solution().col_value[i];
                if val > 0.0 {
                    remove_value = col_value - globaldomain.col_lower_[i] <= mipdata.progress.feastol;
                } else {
                    remove_value = globaldomain.col_upper_[i] - col_value <= mipdata.progress.feastol;
                }
            }

            if remove_value {
                if val < 0.0 {
                    if globaldomain.col_upper_[i] == kHighsInf {
                        return false;
                    }
                    upper -= exact_val * globaldomain.col_upper_[i];
                } else {
                    if globaldomain.col_lower_[i] == -kHighsInf {
                        return false;
                    }

                    upper -= exact_val * globaldomain.col_lower_[i];
                }

                continue;
            }

            vals.push(val);
            inds.push(i as HighsInt);
        }

        *rhs = upper.to_f64();
        debug_assert!(rhs.is_finite());
        globaldomain.tighten_coefficients(inds, vals, rhs);

        mipdata.debug_solution.check_cut(inds, vals, *rhs);

        true
    }

    pub fn compute_dual_inf_proof(&self, globaldomain: &HighsDomain, inds: &mut Vec<HighsInt>, vals: &mut Vec<f64>, rhs: &mut f64) -> bool {
        if !self.hasdualproof {
            return false;
        }

        debug_assert!(self.dualproofrhs.is_finite());

        inds.clone_from(&self.dualproofinds);
        vals.clone_from(&self.dualproofvals);
        *rhs = self.dualproofrhs;
        true
    }

    fn result(&self, ms: MipView<'_>, status: Status) -> LpResult<'_> {
        let proof = (status == Status::kInfeasible && self.hasdualproof).then(|| self.get_dual_proof());
        let candidate = if status == Status::kUnbounded && self.lpsolver.get_info().primal_solution_status == kSolutionStatusFeasible {
            let sol = &self.lpsolver.get_solution().col_value;
            ms.mipdata().feasible_objective(ms, sol).map(|obj| (sol.clone(), obj, kSolutionSourceUnbounded))
        } else { None };
        LpResult { status, proof, candidate }
    }
    pub(super) fn resolve_worker_lp(&mut self, worker: &ActiveWorker<'_>, changes: Option<&mut HighsDomain>) -> LpResult<'_> {
        let domain = LpDomain::Local { changes, global: worker.global };
        let inputs = worker.context.inputs();
        self.resolve_lp(worker.context.view(&inputs), worker.cutpool, domain, worker.get_upper_limit())
    }

    /// `resolveLp(domain = nullptr)`.
    pub(super) fn resolve_lp(&mut self, ms: MipView<'_>, local: &HighsCutPool, mut domain: LpDomain<'_>, upper_limit: f64) -> LpResult<'_> {
        let mipdata = ms.mipdata();
        let continuous = matches!(domain, LpDomain::Root(_));
        self.fractionalints.clear();
        let mut rounded = None;

        // `do { ... } while (solveagain)`: `continue` solves again.
        loop {
            if let Some(d) = domain.changes() {
                self.flush_domain(d, continuous);
            }
            self.status = self.run(ms, local, true, domain.global(), upper_limit);

            match self.status {
                Status::kUnscaledInfeasible
                | Status::kUnscaledDualFeasible
                | Status::kUnscaledPrimalFeasible
                | Status::kOptimal => {
                    let mut fracints: HighsHashTable<HighsInt, (f64, i32)> =
                        HighsHashTable::with_capacity(self.max_num_fractional as u64);

                    let mut objsum = HighsCDouble::from(0.0);
                    let mut roundable = true;

                    for &i in mipdata.integral_cols {
                        let iu = i as usize;
                        let sol = self.lpsolver.get_solution();
                        let lp = self.lpsolver.get_lp();
                        // for the fractionality we assume that LP bounds are
                        // not violated bounds that are violated by the
                        // unscaled LP are indicated by the return status
                        // already
                        let mut val = max_f(min_f(sol.col_value[iu], lp.col_upper_[iu]), lp.col_lower_[iu]);

                        if fractionality(val, None) > mipdata.progress.feastol {
                            let mut col = i;
                            roundable = roundable
                                && (mipdata.uplocks[col as usize] == 0 || mipdata.downlocks[col as usize] == 0);

                            let mut subst = mipdata.cliquetable.get_substitution(col);
                            while let Some(sb) = subst {
                                let rcol = sb.replace.col() as usize;
                                if lp.col_lower_[rcol] == lp.col_upper_[rcol] {
                                    if let Some(d) = domain.changes() {
                                        d.fix_col(mipdata.propagation(), col, sb.replace.weight(&lp.col_lower_), Reason::unspecified());
                                        if d.infeasible() {
                                            self.objective = kHighsInf;
                                            self.status = Status::kInfeasible;
                                            return LpResult { status: self.status, proof: None, candidate: None };
                                        }
                                    } else {
                                        break;
                                    }
                                }

                                // Spot cases where a global domain change
                                // during the search has led to a clique and
                                // the local domain has branched into a state
                                // where the clique subst. would be invalid
                                // for the local domain.
                                // TODO: Turn into assert when search becomes
                                // parallel
                                if let Some(d) = domain.changes() {
                                    let replace_val = if sb.replace.val() == 0 { 1.0 - val } else { val };
                                    let replace_lb = d.col_lower_[rcol];
                                    let replace_ub = d.col_upper_[rcol];
                                    let feastol = mipdata.progress.feastol;
                                    if (replace_val < replace_lb - feastol) || (replace_val > replace_ub + feastol) {
                                        break;
                                    }
                                }

                                col = sb.replace.col();
                                if sb.replace.val() == 0 {
                                    val = 1.0 - val;
                                }

                                subst = mipdata.cliquetable.get_substitution(col);
                            }

                            if self.adjust_sym_branching_col {
                                col = mipdata.symmetries.get_branching_column(&lp.col_lower_, &lp.col_upper_, col);
                            }

                            let pair = fracints.index_mut(&col);
                            pair.0 += val;
                            pair.1 += 1;
                        } else {
                            if self.lpsolver.get_basis().col_status[iu] == HighsBasisStatus::kBasic {
                                continue;
                            }

                            let globaldom = domain.global();
                            let glb = globaldom.col_lower_[iu];
                            let gub = globaldom.col_upper_[iu];

                            if min_f(gub - sol.col_value[iu], sol.col_value[iu] - glb) <= mipdata.progress.feastol {
                                continue;
                            }

                            let matrix = &lp.a_matrix_;
                            let model_a = &ms.model().a_matrix_;
                            let col_start =
                                matrix.start_[iu] + (model_a.start_[iu + 1] - model_a.start_[iu]);
                            let col_end = matrix.start_[iu + 1];

                            // skip further checks if the column has no
                            // entry in any cut
                            if col_start == col_end {
                                continue;
                            }

                            for j in col_start as usize..col_end as usize {
                                let row = matrix.index_[j] as usize;
                                debug_assert!(row as HighsInt >= ms.num_row());

                                // age is already zero, so irrelevant whether
                                // we reset it
                                if self.lprows[row].age == 0 {
                                    continue;
                                }

                                // check that row has no slack in the current
                                // solution
                                if sol.row_value[row] < lp.row_upper_[row] - mipdata.progress.feastol {
                                    continue;
                                }

                                self.lprows[row].age = 0;
                            }
                        }
                    }

                    self.max_num_fractional = std::cmp::max(fracints.size() as HighsInt, self.max_num_fractional);

                    if let Some(d) = domain.changes() {
                        if !d.get_changed_cols().is_empty() {
                            // printf("resolving due to fixings of substituted columns\n");
                            continue;
                        }
                    }

                    for it in fracints.iter() {
                        self.fractionalints.push((*it.key(), it.value().0 / it.value().1 as f64));
                    }

                    if roundable && !self.fractionalints.is_empty() {
                        let lp = self.lpsolver.get_lp();
                        let mut roundsol: Vec<f64> = self.lpsolver.get_solution().col_value.clone();

                        for fracint in &self.fractionalints {
                            // get column index
                            let col = fracint.0 as usize;
                            // round based on locks and sign of objective
                            // coefficient
                            if mipdata.uplocks[col] == 0
                                && (ms.col_cost(fracint.0) < 0.0 || mipdata.downlocks[col] != 0)
                            {
                                // round up
                                roundsol[col] = min_f(
                                    (fracint.1 - mipdata.progress.feastol).ceil(),
                                    if lp.col_upper_[col] == kHighsInf {
                                        kHighsInf
                                    } else {
                                        (lp.col_upper_[col] + mipdata.progress.feastol).floor()
                                    },
                                );
                            } else {
                                // round down
                                roundsol[col] = max_f(
                                    (fracint.1 + mipdata.progress.feastol).floor(),
                                    if lp.col_lower_[col] == -kHighsInf {
                                        -kHighsInf
                                    } else {
                                        (lp.col_lower_[col] - mipdata.progress.feastol).ceil()
                                    },
                                );
                            }
                        }

                        let cliquesubst = mipdata.cliquetable.get_substitutions();
                        for k in (0..cliquesubst.len()).rev() {
                            let sc = cliquesubst[k].substcol as usize;
                            let rc = cliquesubst[k].replace.col() as usize;
                            if cliquesubst[k].replace.val() == 0 {
                                roundsol[sc] = 1.0 - roundsol[rc];
                            } else {
                                roundsol[sc] = roundsol[rc];
                            }
                        }

                        for i in 0..ms.num_col() {
                            objsum += HighsCDouble::from(roundsol[i as usize]) * ms.col_cost(i);
                        }

                        rounded = Some((roundsol, objsum.to_f64(), kSolutionSourceSolveLp));
                        objsum = HighsCDouble::from(0.0);
                    }

                    {
                        let sol = self.lpsolver.get_solution();
                        for i in 0..ms.num_col() {
                            objsum += HighsCDouble::from(sol.col_value[i as usize]) * ms.col_cost(i);
                        }
                    }

                    if self.fractionalints.is_empty() && !Self::unscaled_primal_feasible(self.status) {
                        let lp = self.lpsolver.get_lp();
                        let mut fix_sol: Vec<f64> = self.lpsolver.get_solution().col_value.clone();
                        for i in 0..ms.num_col() as usize {
                            if fix_sol[i] < lp.col_lower_[i] {
                                fix_sol[i] = lp.col_lower_[i];
                            } else if fix_sol[i] > lp.col_upper_[i] {
                                fix_sol[i] = lp.col_upper_[i];
                            } else if ms.is_col_integral(i as HighsInt) {
                                fix_sol[i] = fix_sol[i].round();
                            }
                        }

                        if mipdata.feasible_objective(ms, &fix_sol).is_some() {
                            // const_cast of the solution in the C++
                            self.lpsolver.solution_.col_value = fix_sol;
                            if Self::unscaled_dual_feasible(self.status) {
                                self.status = Status::kOptimal;
                            } else {
                                self.status = Status::kUnscaledPrimalFeasible;
                            }
                        }
                    }

                    self.objective = objsum.to_f64();
                }
                Status::kInfeasible => {
                    self.objective = kHighsInf;
                }
                _ => {}
            }
            break;
        }

        if self.status == Status::kError {
            return LpResult { status: self.status, proof: None, candidate: None };
        }
        let mut result = self.result(ms, self.status);
        result.candidate = rounded.or(result.candidate);
        result
    }

    /// `run(resolve_on_error = true)`.
    fn run(&mut self, ms: MipView<'_>, local: &HighsCutPool, resolve_on_error: bool, global: &HighsDomain, upper_limit: f64) -> Status {
        self.run_with_profile(ms, local, resolve_on_error, &mut ms.profiling(), global, upper_limit)
    }

    fn run_with_profile(&mut self, ms: MipView<'_>, local: &HighsCutPool, resolve_on_error: bool, profiling: &mut HighsProfiling, global: &HighsDomain, upper_limit: f64) -> Status {
        let options = ms.options();
        let this_time_limit = max_f(self.lpsolver.get_run_time() + options.time_limit - ms.timer().read(0), 0.0);
        self.lpsolver.set_option_value("time_limit", this_time_limit);
        // lpsolver.setOptionValue("output_flag", true);
        let valid_basis = self.lpsolver.get_basis().valid;

        if profiling.mip_ && !ms.submip() && !self.solved_first_lp {
            highs_log_user(
                &options.log_options,
                HighsLogType::kInfo,
                &format!(
                    "MIP-Timing: {:>11} - start first LP solve (with{} basis)\n",
                    c_format_g(ms.timer().read(0), 2),
                    if valid_basis { "" } else { "out" }
                ),
            );
        }
        // Determine the solver: simplex if there is a basis, otherwise
        // mip_lp_solver, or solver selection if that is "choose"
        let mut solver = String::new();
        self.lpsolver.get_option_value("solver", &mut solver);
        // Options that selection changes, which other solves of lpsolver,
        // such as after removing cuts, must see unchanged
        let ipm_iteration_limit = self.lpsolver.get_options().ipm_iteration_limit;
        let solver_select_strategy = self.lpsolver.get_options().solver_select_strategy;
        let solver_select_require_basis = self.lpsolver.get_options().solver_select_require_basis;
        let use_solver: String;
        if valid_basis {
            use_solver = kSimplexString.to_string();
        } else {
            let mip_lp_solver = options.mip_lp_solver.clone();
            if use_ipm(&mip_lp_solver) {
                let use_hipo = mip_lp_solver == kHipoString;
                use_solver = if use_hipo { kHipoString } else { kIpxString }.to_string();
            } else if mip_lp_solver == kHighsChooseString
                && !self.retrying_after_error
                && use_solver_selection(options.solver_select_strategy)
                && self.lpsolver.get_options().simplex_strategy != kSimplexStrategyPrimal
            {
                // Defer the choice of simplex, IPX or HiPO to solveLp, so
                // that it is made using the LP after any presolve by
                // lpsolver. The MIP solver requires a basis. Primal simplex
                // is only set when the MIP solver must have it
                use_solver = kHighsChooseString.to_string();
                self.lpsolver.set_option_value("solver_select_strategy", options.solver_select_strategy);
                self.lpsolver.set_option_value("solver_select_require_basis", true);
                // LPs with a simplex iteration limit, such as those in
                // heuristics, have a budget that selected IPM must also
                // respect
                let limit = if self.lpsolver.get_options().simplex_iteration_limit < kHighsIInf {
                    kMipIpmIterationLimit
                } else {
                    kHighsIInf
                };
                self.lpsolver.set_option_value("ipm_iteration_limit", limit);
            } else {
                use_solver = kSimplexString.to_string();
            }
        }
        let mut callstatus = HighsStatus::kOk;
        // Now allowing the use of IPM at the root node
        self.lpsolver.set_option_value("solver", use_solver.as_str());
        let use_choose = use_solver == kHighsChooseString;
        // Selection falls back to simplex itself if IPM fails, in solveLp
        let use_ipm_solver = use_ipm(&use_solver);
        let mut use_simplex = !use_ipm_solver;
        if use_ipm_solver {
            debug_assert!(!valid_basis);
            const IPM_LOGGING: bool = false;
            if IPM_LOGGING {
                let mut presolve = String::new();
                self.lpsolver.get_option_value("presolve", &mut presolve);
                print!(
                    "HighsLpRelaxation::run Solving the root node with IPM, using presolve = {}\n",
                    presolve
                );
                let mut output_flag = false;
                self.lpsolver.get_option_value("output_flag", &mut output_flag);
                debug_assert!(!output_flag);
                self.lpsolver.set_option_value("output_flag", !ms.submip());
            }
            const DUMP_IPM_LP: bool = false;
            if DUMP_IPM_LP && !ms.submip() {
                let file_name = format!("{}_root.mps", ms.model().model_name_);
                print!("HighsMipSolverData::run Calling lpsolver.writeModel({})\n", file_name);
                self.lpsolver.write_model(&file_name);
                std::process::exit(1);
            }
            profiling.solve_call("LP1", ms.submip());
            callstatus = self.lpsolver.optimize_lp_with_profile(profiling);
            if IPM_LOGGING {
                self.lpsolver.set_option_value("output_flag", false);
            }
            if callstatus == HighsStatus::kError {
                crate::highs_log_dev!(
                    &options.log_options,
                    HighsLogType::kInfo,
                    "HighsLpRelaxation::run Solver \"{}\" has failed: status = {}, so use simplex\n",
                    use_solver,
                    self.lpsolver.model_status_to_string(*self.lpsolver.get_model_status()),
                );
                self.lpsolver.set_option_value("solver", kSimplexString);
                use_simplex = true;
            }
        }
        if use_simplex {
            let profiling_submip = profiling.is_sub_mip();
            profiling.set_sub_mip(ms.submip());
            if profiling.running(kSubSolverSubMip as HighsInt, kChooseRecord as HighsInt) {
                let thread = profiling.my_thread();
                print!(
                    "HighsLpRelaxation::run Sub-MIP sub-solver clock running on thread {:2} and this is {}MIP\n",
                    thread as i32,
                    if ms.submip() { "sub-" } else { "" }
                );
            }
            profiling.set_sub_mip(profiling_submip);
            profiling.solve_call("LP2", ms.submip());
            callstatus = self.lpsolver.optimize_lp_with_profile(profiling);
        }
        if use_choose {
            let info = self.lpsolver.get_info();
            crate::highs_log_dev!(
                &options.log_options,
                HighsLogType::kInfo,
                "HighsLpRelaxation::run Solver selection: {} IPM and {} simplex iterations\n",
                info.ipm_iteration_count as i32, info.simplex_iteration_count as i32,
            );
        }
        // Revert the value of lpsolver.options_.solver
        self.lpsolver.set_option_value("solver", solver.as_str());
        if use_choose {
            self.lpsolver.set_option_value("solver_select_strategy", solver_select_strategy);
            self.lpsolver.set_option_value("solver_select_require_basis", solver_select_require_basis);
            self.lpsolver.set_option_value("ipm_iteration_limit", ipm_iteration_limit);
        }
        if profiling.mip_ && !ms.submip() && !self.solved_first_lp {
            highs_log_user(
                &options.log_options,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {:>11} - finish first LP solve\n", c_format_g(ms.timer().read(0), 2)),
            );
        }
        self.solved_first_lp = true;
        let mut itercount: HighsInt = -1;
        if use_simplex {
            let info = self.lpsolver.get_info();
            itercount = std::cmp::max(0 as HighsInt, info.simplex_iteration_count);
            // Iteration limits are multiples of the root LP's count, so must
            // not be left at zero if selection chose IPM
            if use_choose {
                itercount += std::cmp::max(0 as HighsInt, info.ipm_iteration_count)
                    + std::cmp::max(0 as HighsInt, info.crossover_iteration_count);
            }
            self.numlpiters += itercount as i64;
        }

        if callstatus == HighsStatus::kError {
            self.lpsolver.clear_solver();

            if resolve_on_error {
                // still an error: now try to solve with presolve from scratch
                self.lpsolver.set_option_value("simplex_strategy", kSimplexStrategyDual);
                self.lpsolver.set_option_value("presolve", kHighsOnString);
                self.retrying_after_error = true;
                let retval = self.run_with_profile(ms, local, false, profiling, global, upper_limit);
                self.retrying_after_error = false;
                self.lpsolver.set_option_value("presolve", kHighsOffString);

                return retval;
            }

            self.recover_basis();

            return Status::kError;
        }

        let model_status = *self.lpsolver.get_model_status();
        let feastol = ms.mipdata().progress.feastol;
        match model_status {
            HighsModelStatus::kObjectiveBound => {
                self.num_solved += 1;
                if itercount >= 0 {
                    self.avg_solve_iters +=
                        (itercount as f64 - self.avg_solve_iters) / self.num_solved as f64;
                }

                self.store_dual_ub_proof(ms, global, upper_limit);
                Status::kInfeasible
            }
            HighsModelStatus::kInfeasible => {
                self.num_solved += 1;
                if itercount >= 0 {
                    self.avg_solve_iters +=
                        (itercount as f64 - self.avg_solve_iters) / self.num_solved as f64;
                }

                self.store_dual_inf_proof(ms, local, global);
                // `if (true || checkDualProof()) return Status::kInfeasible;`
                Status::kInfeasible
            }
            HighsModelStatus::kUnbounded => {
                let info = self.lpsolver.get_info();
                // If unboundedness is detected in the presolved LP, then
                // postsolve cannot be run, so there is no basis. Returning
                // Status::kError as a result yielded #1962, where the root
                // node is unbounded.
                if info.basis_validity == kBasisValidityInvalid {
                    highs_log_user(
                        &options.log_options,
                        HighsLogType::kWarning,
                        "HighsLpRelaxation::run LP is unbounded with no basis, but not returning Status::kError\n",
                    );
                }
                Status::kUnbounded
            }
            HighsModelStatus::kUnknown | HighsModelStatus::kOptimal => {
                let info = self.lpsolver.get_info();
                if model_status == HighsModelStatus::kUnknown && info.basis_validity == kBasisValidityInvalid {
                    return Status::kError;
                }
                // fall through
                debug_assert!(info.max_primal_infeasibility >= 0.0);
                debug_assert!(info.max_dual_infeasibility >= 0.0);
                let max_primal_infeasibility = info.max_primal_infeasibility;
                let max_dual_infeasibility = info.max_dual_infeasibility;
                self.num_solved += 1;
                if itercount >= 0 {
                    self.avg_solve_iters +=
                        (itercount as f64 - self.avg_solve_iters) / self.num_solved as f64;
                }
                if max_primal_infeasibility <= feastol && max_dual_infeasibility <= feastol {
                    return Status::kOptimal;
                }

                if max_primal_infeasibility <= feastol {
                    return Status::kUnscaledPrimalFeasible;
                }

                if max_dual_infeasibility <= feastol {
                    return Status::kUnscaledDualFeasible;
                }

                if model_status == HighsModelStatus::kOptimal {
                    return Status::kUnscaledInfeasible;
                }

                Status::kError
            }
            HighsModelStatus::kIterationLimit => {
                if !ms.submip() && resolve_on_error {
                    // Highs instantiation
                    let mut ipm = Highs::new();
                    ipm.set_option_value("output_flag", false);
                    // check if only root presolve is allowed
                    let use_presolve = !options.mip_root_presolve_only;
                    let presolve = if use_presolve { kHighsChooseString } else { kHighsOffString };
                    ipm.set_option_value("presolve", presolve);
                    // Determine the solver
                    let mip_ipm_solver = options.mip_ipm_solver.clone();
                    // Currently use HiPO by default and take action on
                    // failure here. Later pass mip_ipm_solver and take
                    // action on failure in solveLp
                    let use_hipo = mip_ipm_solver == kHipoString;
                    // Later still, pass mip_ipm_solver and take action on
                    // failure in solveLp
                    let ipm_solver = if use_hipo { kHipoString } else { kIpxString };
                    ipm.set_option_value("solver", ipm_solver);
                    ipm.set_option_value("ipm_iteration_limit", kMipIpmIterationLimit);
                    if Self::pass_relaxation(&mut ipm, self.lpsolver.get_lp().clone()).is_err() {
                        return Status::kError;
                    }
                    // todo @ Julian : If you remove this you can see the
                    // looping on istanbul-no-cutoff
                    ipm.set_option_value("simplex_iteration_limit", self.lpsolver.get_info().simplex_iteration_count);
                    const IPM_LOGGING: bool = false;
                    if IPM_LOGGING {
                        let mut presolve = String::new();
                        ipm.get_option_value("presolve", &mut presolve);
                        print!(
                            "HighsLpRelaxation::run After lpsolver reached iteration limit, solving with IPM, using presolve = {}\n",
                            presolve
                        );
                        let mut output_flag = false;
                        ipm.get_option_value("output_flag", &mut output_flag);
                        debug_assert!(!output_flag);
                        ipm.set_option_value("output_flag", !ms.submip());
                    }
                    profiling.solve_call("LP3", ms.submip());
                    ipm.optimize_lp_with_profile(profiling);
                    if IPM_LOGGING {
                        ipm.set_option_value("output_flag", false);
                    }
                    if use_hipo && !ipm.get_basis().valid {
                        // HiPO has failed to get a solution, so try IPX
                        crate::highs_log_dev!(
                            &options.log_options,
                            HighsLogType::kInfo,
                            "HighsLpRelaxation::run HiPO has failed to get a valid basis: status = {} Try IPX\n",
                            ipm.model_status_to_string(*ipm.get_model_status()),
                        );
                        ipm.set_option_value("solver", kIpxString);
                        profiling.solve_call("LP4", ms.submip());
                        ipm.optimize_lp_with_profile(profiling);
                    }
                    self.lpsolver.set_basis(ipm.get_basis(), "HighsLpRelaxation::run IPM basis");
                    return self.run_with_profile(ms, local, false, profiling, global, upper_limit);
                }

                // printf("error: lpsolver reached iteration limit\n");
                Status::kError
            }
            HighsModelStatus::kTimeLimit => Status::kError,
            _ => {
                highs_log_user(
                    &options.log_options,
                    HighsLogType::kWarning,
                    &format!(
                        "LP solved to unexpected status: {}\n",
                        self.lpsolver.model_status_to_string(model_status)
                    ),
                );
                Status::kError
            }
        }
    }

    pub fn get_lp_solver(&self) -> &Highs {
        &self.lpsolver
    }

    pub fn get_lp_solver_mut(&mut self) -> &mut Highs {
        &mut self.lpsolver
    }

    pub fn get_fractional_integers(&self) -> &Vec<(HighsInt, f64)> {
        &self.fractionalints
    }

    pub fn get_fractional_integers_mut(&mut self) -> &mut Vec<(HighsInt, f64)> {
        &mut self.fractionalints
    }

    pub fn get_objective(&self) -> f64 {
        self.objective
    }

    /// `setIterationLimit(limit = kHighsIInf)`.
    pub fn set_iteration_limit(&mut self, limit: HighsInt) {
        self.lpsolver.set_option_value("simplex_iteration_limit", limit);
    }

    pub fn set_solved_first_lp(&mut self, solved_first_lp: bool) {
        self.solved_first_lp = solved_first_lp;
    }
}

#[test]
fn only_a_fresh_serial_proof_publishes_a_clique() {
    use crate::lp_data::h_const::HighsVarType;
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::mip::highs_mip_solver_data::HighsMipSolverData;

    let mut highs = Highs::new();
    let mut callback = HighsCallback::new(&mut highs);
    let mut model = HighsLp::default();
    model.num_col_ = 2;
    model.col_cost_ = vec![1.0, 1.0];
    model.col_lower_ = vec![0.0; 2];
    model.col_upper_ = vec![1.0; 2];
    model.integrality_ = vec![HighsVarType::kInteger; 2];
    model.a_matrix_.num_col_ = 2;
    model.a_matrix_.start_ = vec![0; 3];
    let solution = HighsSolution::default();
    let solver = HighsMipSolver::new(&mut callback, highs.get_options(), &model, &solution, false, 0);
    let mut data = HighsMipSolverData::new(&solver);
    let worker = super::highs_mip_worker::HighsMipWorker::new(&solver, data.get_domain(), &data.progress, data.propagation());
    data.workers.push(worker);
    let (mut round, worker, _) = super::highs_separation::SeparationRound::serial(&solver, &mut data, false);
    let (lp, mut active) = round.search(super::highs_separation::RoundSolver::Serial(&solver), worker);
    let inputs = active.context.inputs();
    let view = active.context.view(&inputs);
    lp.lpsolver.pass_model(model.clone());
    let (mut inds, mut vals, mut rhs) = (Vec::new(), Vec::new(), 0.0);
    lp.hasdualproof = lp.compute_dual_proof(view, active.global, 1.0, &mut inds, &mut vals, &mut rhs);
    (lp.dualproofinds, lp.dualproofvals, lp.dualproofrhs) = (inds, vals, rhs);
    assert!(lp.hasdualproof);
    assert!(lp.result(view, Status::kOptimal).proof.is_none());
    lp.result(view, Status::kInfeasible).finish(active.global, None);
    assert_eq!(active.mipdata().cliquetable.get_num_entries(), 0);
    lp.result(view, Status::kInfeasible).finish_worker(&mut active);
    assert_eq!(active.mipdata().cliquetable.get_num_entries(), 2);
    assert_eq!(data.cliquetable.get_num_entries(), 2);
}

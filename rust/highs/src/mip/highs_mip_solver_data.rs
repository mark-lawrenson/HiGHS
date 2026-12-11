//! Port of `mip/HighsMipSolverData.h` and `mip/HighsMipSolverData.cpp`.
//!
//! The C++ `std::deque`s of LP relaxations, cut pools, conflict pools,
//! domains, pseudocosts and workers are `Vec<Box<_>>`: other objects keep
//! pointers into them (a domain's propagation objects into the pools, a
//! worker into all of them), so an element must not move when one is added.
use crate::lp_data::h_const::{kHighsInf, HighsModelStatus, HighsPresolveStatus};
use crate::lp_data::h_struct::HighsBasis;
use crate::lp_data::highs_callback::ExternalMipSolutionQueryOrigin;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::h_struct::HighsSolution;
use crate::mip::highs_clique_table::HighsCliqueTable;
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_debug_sol::HighsDebugSol;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_implications::HighsImplications;
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, Status as LpStatus};
use crate::mip::highs_mip_solver::{HighsMipSolver, MipViolation};
use crate::mip::highs_mip_worker::HighsMipWorker;
use crate::mip::highs_node_queue::HighsNodeQueue;
use crate::mip::highs_objective_function::HighsObjectiveFunction;
use crate::mip::highs_primal_heuristics::HighsPrimalHeuristics;
use crate::mip::highs_pseudocost::HighsPseudocost;
use crate::mip::highs_redcost_fixing::HighsRedcostFixing;
use crate::mip::highs_separation::HighsSeparation;
use crate::parallel::highs_parallel::TaskGroup;
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::presolve::highs_symmetry::{HighsSymmetries, HighsSymmetryDetection, StabilizerOrbits};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use std::sync::Arc;
use crate::util::highs_utils::{fractionality, highs_sparse_transpose};
use crate::highs_api::highs::Highs;
use crate::io::highs_io::{highs_log_dev, highs_log_user};
use crate::lp_data::h_const::{kCentringStatusSuccess, kHighsOffString, kSubSolverHipoAc, kSubSolverIpxAc, HighsLogType};
use crate::lp_data::highs_options::{kHipoString, kIpxString};
use crate::mip::highs_domain::Reason;
use crate::mip::highs_domain_change::HighsBoundType;
use crate::pdlp::cupdlp::cupdlp_utils::fmt_g;
use crate::presolve::highs_symmetry::StabilizerOrbitWorkspace;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

#[derive(Clone, Copy, Debug, Default)]
pub struct HighsPrimaDualIntegral {
    pub value: f64,
    pub prev_lb: f64,
    pub prev_ub: f64,
    pub prev_gap: f64,
    pub prev_time: f64,
}

impl HighsPrimaDualIntegral {
    pub fn initialise(&mut self) {
        self.value = -kHighsInf;
    }
}

/// `enum MipSolutionSource : int`.
pub type MipSolutionSource = i32;
pub const kSolutionSourceNone: i32 = -1;
pub const kSolutionSourceMin: i32 = kSolutionSourceNone;
pub const kSolutionSourceBranching: i32 = 0; // B
pub const kSolutionSourceCentralRounding: i32 = 1; // C
pub const kSolutionSourceFeasibilityPump: i32 = 2; // F
pub const kSolutionSourceHeuristic: i32 = 3; // H
pub const kSolutionSourceShifting: i32 = 4; // I
pub const kSolutionSourceFeasibilityJump: i32 = 5; // J
pub const kSolutionSourceSubMip: i32 = 6; // L
pub const kSolutionSourceEmptyMip: i32 = 7; // P
pub const kSolutionSourceRandomizedRounding: i32 = 8; // R
pub const kSolutionSourceSolveLp: i32 = 9; // S
pub const kSolutionSourceEvaluateNode: i32 = 10; // T
pub const kSolutionSourceUnbounded: i32 = 11; // U
pub const kSolutionSourceUserSolution: i32 = 12; // X
pub const kSolutionSourceHighsSolution: i32 = 13; // Y
pub const kSolutionSourceZiRound: i32 = 14; // Z
pub const kSolutionSourceTrivialL: i32 = 15; // l
pub const kSolutionSourceTrivialP: i32 = 16; // p
pub const kSolutionSourceTrivialU: i32 = 17; // u
pub const kSolutionSourceTrivialZ: i32 = 18; // z
pub const kSolutionSourceCleanup: i32 = 19;
pub const kSolutionSourceCount: i32 = 20;

/// `HighsMipSolverData::SymmetryDetectionData`.
#[derive(Default)]
pub struct SymmetryDetectionData {
    pub sym_detection: HighsSymmetryDetection,
    pub symmetries: HighsSymmetries,
    pub detection_time: f64,
}

pub struct HighsMipSolverData {
    // SAFETY: the solver owns this data (`mipdata_`) and does not move while
    // it is set.
    pub mipsolver: *mut HighsMipSolver,

    pub lps: Vec<Box<HighsLpRelaxation>>,
    pub cutpools: Vec<Box<HighsCutPool>>,
    pub conflictpools: Vec<Box<HighsConflictPool>>,
    pub domains: Vec<Box<HighsDomain>>,
    pub pseudocosts: Vec<Box<HighsPseudocost>>,
    pub workers: Vec<Box<HighsMipWorker>>,
    pub parallel_lock: bool,
    pub worker_lp_iterations_stop: AtomicI64,
    // Set when the search finds a node whose integer columns are all fixed
    // and whose LP is unbounded at a feasible point: the MIP is unbounded
    pub unbounded_node_found: AtomicBool,

    pub heuristics: HighsPrimalHeuristics,
    pub cliquetable: HighsCliqueTable,
    pub implications: HighsImplications,
    pub redcostfixing: HighsRedcostFixing,
    pub objective_function: HighsObjectiveFunction,
    pub post_solve_stack: HighsPostsolveStack,
    pub presolve_status: HighsPresolveStatus,
    pub presolved_model: HighsLp,
    pub cliques_extracted: bool,
    pub row_matrix_set: bool,
    pub analytic_center_computed: bool,
    pub analytic_center_status: HighsModelStatus,
    pub detect_symmetries: bool,
    pub num_restarts: HighsInt,
    pub num_restarts_root: HighsInt,
    pub num_clique_entries_after_presolve: HighsInt,
    pub num_clique_entries_after_first_presolve: HighsInt,

    pub ar_start_: Vec<HighsInt>,
    pub ar_index_: Vec<HighsInt>,
    pub ar_value_: Vec<f64>,
    pub max_abs_row_coef: Vec<f64>,
    pub rowintegral: Vec<u8>,
    pub uplocks: Vec<HighsInt>,
    pub downlocks: Vec<HighsInt>,
    pub integer_cols: Vec<HighsInt>,
    pub implint_cols: Vec<HighsInt>,
    pub integral_cols: Vec<HighsInt>,
    pub continuous_cols: Vec<HighsInt>,

    pub symmetries: HighsSymmetries,
    pub global_orbits: Option<Arc<StabilizerOrbits>>,

    pub feastol: f64,
    pub epsilon: f64,
    pub heuristic_effort: f64,
    pub dispfreq: i64,
    pub analytic_center: Vec<f64>,
    pub firstlpsol: Vec<f64>,
    pub rootlpsol: Vec<f64>,
    pub firstlpsolobj: f64,
    pub firstrootbasis: HighsBasis,
    pub rootlpsolobj: f64,
    pub numintegercols: HighsInt,
    pub max_tree_size_log2: HighsInt,

    pub pruned_treeweight: HighsCDouble,
    pub avgrootlpiters: f64,
    pub disptime: f64,
    pub last_disptime: f64,
    pub firstrootlpiters: i64,
    pub num_nodes: i64,
    pub num_leaves: i64,
    pub num_leaves_before_run: i64,
    pub num_nodes_before_run: i64,
    pub total_repair_lp: i64,
    pub total_repair_lp_feasible: i64,
    pub total_repair_lp_iterations: i64,
    pub total_lp_iterations: i64,
    pub heuristic_lp_iterations: i64,
    pub sepa_lp_iterations: i64,
    pub sb_lp_iterations: i64,
    pub total_lp_iterations_before_run: i64,
    pub heuristic_lp_iterations_before_run: i64,
    pub sepa_lp_iterations_before_run: i64,
    pub sb_lp_iterations_before_run: i64,
    pub num_disp_lines: i64,

    pub num_improving_sols: HighsInt,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub upper_limit: f64,
    pub optimality_limit: f64,
    pub incumbent: Vec<f64>,

    pub nodequeue: HighsNodeQueue,

    pub primal_dual_integral: HighsPrimaDualIntegral,

    pub debug_solution: HighsDebugSol,
}

impl HighsMipSolverData {
    /// `HighsMipSolverData(HighsMipSolver& mipsolver)`: boxed, because the
    /// domains and pools it creates point back at it.
    pub fn new(mipsolver: *mut HighsMipSolver) -> Box<Self> {
        // SAFETY: see the field `mipsolver`.
        let ms = unsafe { &*mipsolver };
        let mut d = Box::new(HighsMipSolverData {
            mipsolver,
            lps: Vec::new(),
            cutpools: Vec::new(),
            conflictpools: Vec::new(),
            domains: Vec::new(),
            pseudocosts: vec![Box::new(HighsPseudocost::default())],
            workers: Vec::new(),
            parallel_lock: false,
            worker_lp_iterations_stop: AtomicI64::new(0),
            unbounded_node_found: AtomicBool::new(false),
            heuristics: HighsPrimalHeuristics::new(ms),
            cliquetable: HighsCliqueTable::new(ms.num_col()),
            implications: HighsImplications::new(ms),
            redcostfixing: HighsRedcostFixing::default(),
            objective_function: HighsObjectiveFunction::new(ms),
            post_solve_stack: HighsPostsolveStack::default(),
            presolve_status: HighsPresolveStatus::kNotSet,
            presolved_model: HighsLp::default(),
            cliques_extracted: false,
            row_matrix_set: false,
            analytic_center_computed: false,
            analytic_center_status: HighsModelStatus::kNotset,
            detect_symmetries: false,
            num_restarts: 0,
            num_restarts_root: 0,
            num_clique_entries_after_presolve: 0,
            num_clique_entries_after_first_presolve: 0,
            ar_start_: Vec::new(),
            ar_index_: Vec::new(),
            ar_value_: Vec::new(),
            max_abs_row_coef: Vec::new(),
            rowintegral: Vec::new(),
            uplocks: Vec::new(),
            downlocks: Vec::new(),
            integer_cols: Vec::new(),
            implint_cols: Vec::new(),
            integral_cols: Vec::new(),
            continuous_cols: Vec::new(),
            symmetries: HighsSymmetries::default(),
            global_orbits: None,
            feastol: 0.0,
            epsilon: 0.0,
            heuristic_effort: 0.0,
            dispfreq: 0,
            analytic_center: Vec::new(),
            firstlpsol: Vec::new(),
            rootlpsol: Vec::new(),
            firstlpsolobj: -kHighsInf,
            firstrootbasis: HighsBasis::default(),
            rootlpsolobj: -kHighsInf,
            numintegercols: 0,
            max_tree_size_log2: 0,
            pruned_treeweight: HighsCDouble::from(0.0),
            avgrootlpiters: 0.0,
            disptime: 0.0,
            last_disptime: 0.0,
            firstrootlpiters: 0,
            num_nodes: 0,
            num_leaves: 0,
            num_leaves_before_run: 0,
            num_nodes_before_run: 0,
            total_repair_lp: 0,
            total_repair_lp_feasible: 0,
            total_repair_lp_iterations: 0,
            total_lp_iterations: 0,
            heuristic_lp_iterations: 0,
            sepa_lp_iterations: 0,
            sb_lp_iterations: 0,
            total_lp_iterations_before_run: 0,
            heuristic_lp_iterations_before_run: 0,
            sepa_lp_iterations_before_run: 0,
            sb_lp_iterations_before_run: 0,
            num_disp_lines: 0,
            num_improving_sols: 0,
            lower_bound: -kHighsInf,
            upper_bound: kHighsInf,
            upper_limit: kHighsInf,
            optimality_limit: kHighsInf,
            incumbent: Vec::new(),
            nodequeue: HighsNodeQueue::default(),
            primal_dual_integral: HighsPrimaDualIntegral::default(),
            debug_solution: HighsDebugSol::new(),
        });
        d.lps.push(Box::new(HighsLpRelaxation::new(ms)));
        d.domains.push(HighsDomain::new(mipsolver));
        let opts = ms.options();
        d.conflictpools.push(Box::new(HighsConflictPool::new(5 * opts.mip_pool_age_limit, opts.mip_pool_soft_limit)));
        d.cutpools.push(Box::new(HighsCutPool::new(ms.num_col(), opts.mip_pool_age_limit, opts.mip_pool_soft_limit, 0)));
        {
            let dd = &mut *d;
            let cutpool: &mut HighsCutPool = &mut dd.cutpools[0];
            dd.domains[0].add_cutpool(cutpool);
            let conflictpool: &mut HighsConflictPool = &mut dd.conflictpools[0];
            dd.domains[0].add_conflict_pool(conflictpool);
        }
        d.cliquetable.set_allow_parallel(!ms.submip);
        d.worker_lp_iterations_stop.store(i64::MAX, Ordering::Relaxed);
        d.unbounded_node_found.store(false, Ordering::Relaxed);
        d
    }

    #[inline]
    pub fn mipsolver(&self) -> &HighsMipSolver {
        // SAFETY: see the field.
        unsafe { &*self.mipsolver }
    }

    pub fn solution_row_feasible(&self, solution: &[f64]) -> bool {
        let ms = self.mipsolver();
        for i in 0..ms.num_row() {
            let mut c_double_rowactivity = HighsCDouble::from(0.0);

            let start = self.ar_start_[i as usize];
            let end = self.ar_start_[i as usize + 1];

            for j in start..end {
                c_double_rowactivity += HighsCDouble::from(solution[self.ar_index_[j as usize] as usize]) * self.ar_value_[j as usize];
            }

            let rowactivity = f64::from(c_double_rowactivity);
            if rowactivity > ms.row_upper(i) + self.feastol {
                return false;
            }
            if rowactivity < ms.row_lower(i) - self.feastol {
                return false;
            }
        }
        true
    }
    pub fn trivial_heuristics(&mut self) -> HighsModelStatus {
        if !self.continuous_cols.is_empty() {
            return HighsModelStatus::kNotset;
        }
        const NUM_TRY_HEURISTIC: HighsInt = 4;
        let heuristic_source = [kSolutionSourceTrivialZ, kSolutionSourceTrivialL, kSolutionSourceTrivialU, kSolutionSourceTrivialP];

        // SAFETY: see the field `mipsolver`.
        let ms = unsafe { &*self.mipsolver };
        let model = ms.model();
        let mut col_lower = model.col_lower_.clone();
        let mut col_upper = model.col_upper_.clone();
        let row_lower = &model.row_lower_;
        let row_upper = &model.row_upper_;
        let matrix = &model.a_matrix_;
        // Determine the following properties, according to which some
        // trivial heuristics are duplicated or fail immediately
        let mut all_integer_lower_non_positive = true;
        let mut all_integer_lower_zero = true;
        let mut all_integer_lower_finite = true;
        let mut all_integer_upper_finite = true;
        for integer_col in 0..self.numintegercols as usize {
            let i_col = self.integer_cols[integer_col] as usize;
            // Round bounds in to nearest integer
            col_lower[i_col] = col_lower[i_col].ceil();
            col_upper[i_col] = col_upper[i_col].floor();
            let legal_bounds = col_lower[i_col] <= col_upper[i_col]
                && col_lower[i_col] < kHighsInf
                && col_upper[i_col] > -kHighsInf
                && !col_lower[i_col].is_nan()
                && !col_upper[i_col].is_nan();
            if !legal_bounds {
                debug_assert!(legal_bounds);
                highs_log_user(
                    &ms.options().log_options,
                    HighsLogType::kInfo,
                    &format!(
                        "HighsMipSolverData::trivialHeuristics() has detected infeasible/illegal bounds [{}, {}] for column {}: MIP is infeasible\n",
                        fmt_g(col_lower[i_col], 0, 6),
                        fmt_g(col_upper[i_col], 0, 6),
                        i_col
                    ),
                );
                return HighsModelStatus::kInfeasible;
            }
            // If bounds are inconsistent then MIP is infeasible
            if col_lower[i_col] > col_upper[i_col] {
                return HighsModelStatus::kInfeasible;
            }

            if col_lower[i_col] > 0.0 {
                all_integer_lower_non_positive = false;
            }
            if col_lower[i_col] != 0.0 {
                all_integer_lower_zero = false;
            }
            if col_lower[i_col] <= -kHighsInf {
                all_integer_lower_finite = false;
            }
            if col_upper[i_col] >= kHighsInf {
                all_integer_upper_finite = false;
            }
            // Only continue if one of the properties still holds
            if !(all_integer_lower_non_positive || all_integer_lower_zero || all_integer_upper_finite) {
                break;
            }
        }
        let all_integer_boxed = all_integer_lower_finite && all_integer_upper_finite;
        let feasibility_tolerance = ms.options().mip_feasibility_tolerance;
        // Loop through the trivial heuristics
        let ncol = ms.num_col() as usize;
        let mut solution = vec![0.0; ncol];
        for try_heuristic in 0..NUM_TRY_HEURISTIC {
            if try_heuristic == 0 {
                // First heuristic is to see whether all-zero for integer
                // variables is feasible
                //
                // If there is a positive lower bound then the heuristic fails
                if !all_integer_lower_non_positive {
                    continue;
                }
                // Determine whether a zero row activity is feasible
                let mut heuristic_failed = false;
                for i_row in 0..ms.num_row() as usize {
                    if row_lower[i_row] > feasibility_tolerance || row_upper[i_row] < -feasibility_tolerance {
                        heuristic_failed = true;
                        break;
                    }
                }
                if heuristic_failed {
                    continue;
                }
                solution = vec![0.0; ncol];
            } else if try_heuristic == 1 {
                // Second heuristic is to see whether all-lower for integer
                // variables (if distinct from all-zero) is feasible
                if all_integer_lower_zero {
                    continue;
                }
                // Trivially feasible for columns
                if !self.solution_row_feasible(&col_lower) {
                    continue;
                }
                solution = col_lower.clone();
            } else if try_heuristic == 2 {
                // Third heuristic is to see whether all-upper for integer
                // variables is feasible
                //
                // If there is an infinite upper bound then the heuristic fails
                if !all_integer_upper_finite {
                    continue;
                }
                // Trivially feasible for columns
                if !self.solution_row_feasible(&col_upper) {
                    continue;
                }
                solution = col_upper.clone();
            } else if try_heuristic == 3 {
                // Fourth heuristic is to see whether the "lock point" is feasible
                if !all_integer_boxed {
                    continue;
                }
                for integer_col in 0..self.numintegercols as usize {
                    let i_col = self.integer_cols[integer_col] as usize;
                    let mut num_positive_values: HighsInt = 0;
                    let mut num_negative_values: HighsInt = 0;
                    for i_el in matrix.start_[i_col]..matrix.start_[i_col + 1] {
                        if matrix.value_[i_el as usize] > 0.0 {
                            num_positive_values += 1;
                        } else {
                            num_negative_values += 1;
                        }
                    }
                    solution[i_col] = if num_positive_values > num_negative_values { col_lower[i_col] } else { col_upper[i_col] };
                }
                // Trivially feasible for columns
                if !self.solution_row_feasible(&solution) {
                    continue;
                }
            }

            let mut cdouble_obj = HighsCDouble::from(0.0);
            for i_col in 0..ms.num_col() {
                cdouble_obj += HighsCDouble::from(ms.col_cost(i_col)) * solution[i_col as usize];
            }
            let obj = f64::from(cdouble_obj);
            let sol = solution.clone();
            self.add_incumbent(&sol, obj, heuristic_source[try_heuristic as usize], true, false);
        }
        HighsModelStatus::kNotset
    }

    pub fn start_analytic_center_computation(&mut self, task_group: &TaskGroup) {
        let this = SendPtr(self as *mut HighsMipSolverData);
        task_group.spawn(move || {
            let this = this;
            // SAFETY: the task group's sync ends this task before the data is
            // used again (finishAnalyticCenterComputation).
            let md = unsafe { &mut *this.0 };
            let ms = unsafe { &*md.mipsolver };
            // first check if the analytic centre computation should be
            // cancelled, e.g. due to early return in the root node evaluation
            //
            // Highs instantiation
            let mut ipm = Highs::new();
            ipm.set_profiling(ms.profiling_);
            ipm.set_option_value("output_flag", false);
            // Don't use presolve - because this can lead to postsolve putting
            // integer variables onto bounds. This is not just a "less good"
            // AC. It can have implications leading to erroneous fixing of
            // variables and a suboptimal solution declared as optimal.
            ipm.set_option_value("presolve", kHighsOffString);
            // HiPO does not have centring yet, so use IPX
            let use_hipo = false;
            let ipm_solver = if use_hipo { kHipoString } else { kIpxString };
            ipm.set_option_value("solver", ipm_solver);
            ipm.set_option_value("ipm_iteration_limit", 200 as HighsInt);
            ipm.set_option_value("run_crossover", kHighsOffString);
            ipm.set_option_value("run_centring", true);
            let mut lpmodel = ms.model().clone();
            lpmodel.col_cost_ = vec![0.0; lpmodel.num_col_ as usize];
            lpmodel.integrality_.clear();
            ipm.pass_model(lpmodel);
            let profiling_clock = if use_hipo { kSubSolverHipoAc } else { kSubSolverIpxAc };
            if let Some(p) = ms.profiling() {
                p.start(profiling_clock, false);
            }
            ipm.optimize_lp();
            if let Some(p) = ms.profiling() {
                p.stop(profiling_clock);
            }
            if ipm.get_solution().col_value.len() as HighsInt != ms.num_col() {
                return;
            }
            md.analytic_center_status = *ipm.get_model_status();
            // The model status only indicates that the LP is solved, which is
            // true for any feasible point since the costs are zero. Fixing
            // variables in finishAnalyticCenterComputation requires the point to
            // be centred, so only accept an optimal status if centring succeeded
            if ipm.get_info().centring_status != kCentringStatusSuccess {
                md.analytic_center_status = HighsModelStatus::kUnknown;
            }
            md.analytic_center = ipm.get_solution().col_value.clone();
        });
    }
    pub fn finish_analytic_center_computation(&mut self, task_group: &TaskGroup) {
        // SAFETY: see the field `mipsolver`.
        let ms = unsafe { &*self.mipsolver };
        let profiling_mip = ms.profiling().map_or(false, |p| p.mip_);
        if profiling_mip {
            highs_log_user(
                &ms.options().log_options,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {} - starting  analytic centre synch\n", fmt_g(ms.timer_.read(0), 11, 2)),
            );
        }
        task_group.sync();
        if profiling_mip {
            highs_log_user(
                &ms.options().log_options,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {} - completed analytic centre synch\n", fmt_g(ms.timer_.read(0), 11, 2)),
            );
        }
        self.analytic_center_computed = true;
        // Disable fixings if presolve=off as it possible to produce valid
        // analytic centers close to a bound when adding sets of equalities and
        // redundant constraints
        if self.analytic_center_status == HighsModelStatus::kOptimal && ms.options().presolve != kHighsOffString {
            let model = ms.model();
            let mut nfixed: HighsInt = 0;
            let mut nintfixed: HighsInt = 0;
            for i in 0..ms.num_col() {
                let iu = i as usize;
                let dom = &mut self.domains[0];
                let bound_range = dom.col_upper_[iu] - dom.col_lower_[iu];
                if bound_range == 0.0 {
                    continue;
                }

                let tolerance = (self.feastol / 10.0) * dmin(bound_range, 1.0);

                if self.analytic_center[iu] <= model.col_lower_[iu] + tolerance {
                    dom.change_bound_col(HighsBoundType::kUpper, i, model.col_lower_[iu], Reason::unspecified());
                    if dom.infeasible() {
                        return;
                    }
                    nfixed += 1;
                    if ms.is_col_integer(i) {
                        nintfixed += 1;
                    }
                } else if self.analytic_center[iu] >= model.col_upper_[iu] - tolerance {
                    dom.change_bound_col(HighsBoundType::kLower, i, model.col_upper_[iu], Reason::unspecified());
                    if dom.infeasible() {
                        return;
                    }
                    nfixed += 1;
                    if ms.is_col_integer(i) {
                        nintfixed += 1;
                    }
                }
            }
            if nfixed > 0 {
                highs_log_dev(
                    &ms.options().log_options,
                    HighsLogType::kInfo,
                    &format!("Fixing {} columns ({} integers) sitting at bound at analytic center\n", nfixed, nintfixed),
                );
            }
            self.domains[0].propagate();
            if self.domains[0].infeasible() {
                return;
            }
        }
    }

    pub fn start_symmetry_detection(&mut self, task_group: &TaskGroup, sym_data: &mut Option<Box<SymmetryDetectionData>>) {
        // SAFETY: see the field `mipsolver`.
        let ms = unsafe { &*self.mipsolver };
        let mut data = Box::new(SymmetryDetectionData::default());
        data.sym_detection.load_model_as_graph(&self.presolved_model, ms.options().small_matrix_value);
        self.detect_symmetries = data.sym_detection.initialize_detection();

        if self.detect_symmetries {
            let p = SendPtr(&mut *data as *mut SymmetryDetectionData);
            let msp = SendPtr(self.mipsolver);
            *sym_data = Some(data);
            task_group.spawn(move || {
                let (p, msp) = (p, msp);
                // SAFETY: the box is kept in sym_data until finishSymmetryDetection
                // syncs the task group.
                let d = unsafe { &mut *p.0 };
                let ms = unsafe { &*msp.0 };
                let start_time = ms.timer_.get_wall_time();
                d.sym_detection.run(&mut d.symmetries, Some(&ms.timer_), ms.options().time_limit);
                d.detection_time = ms.timer_.get_wall_time() - start_time;
            });
        } else {
            *sym_data = None;
        }
    }
    pub fn finish_symmetry_detection(&mut self, task_group: &TaskGroup, sym_data: &mut Option<Box<SymmetryDetectionData>>) {
        task_group.sync();

        // SAFETY: see the field `mipsolver`.
        let ms = unsafe { &*self.mipsolver };
        let data = sym_data.as_mut().expect("symmetry detection data");
        self.symmetries = std::mem::take(&mut data.symmetries);
        let symmetry_time = if ms.options().timeless_log { String::new() } else { format!(" {:.1}s", data.detection_time) };
        let log = &ms.options().log_options;
        highs_log_user(log, HighsLogType::kInfo, &format!("\nSymmetry detection completed in{}\n", symmetry_time));

        if self.symmetries.num_generators == 0 {
            self.detect_symmetries = false;
            highs_log_user(log, HighsLogType::kInfo, "No symmetry present\n\n");
        } else if self.symmetries.orbitopes.is_empty() {
            highs_log_user(log, HighsLogType::kInfo, &format!("Found {} generator(s)\n\n", self.symmetries.num_generators));
        } else if self.symmetries.num_perms != 0 {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!(
                    "Found {} generator(s) and {} full orbitope(s) acting on {} columns\n\n",
                    self.symmetries.num_perms,
                    self.symmetries.orbitopes.len(),
                    self.symmetries.column_to_orbitope.size()
                ),
            );
        } else {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!(
                    "Found {} full orbitope(s) acting on {} columns\n\n",
                    self.symmetries.orbitopes.len(),
                    self.symmetries.column_to_orbitope.size()
                ),
            );
        }
        *sym_data = None;

        for orbitope in self.symmetries.orbitopes.iter_mut() {
            orbitope.determine_orbitope_type(&mut self.cliquetable);
        }

        if self.symmetries.num_perms != 0 {
            let mut workspace = StabilizerOrbitWorkspace::default();
            self.global_orbits = Some(self.symmetries.compute_stabilizer_orbits(&self.domains[0], &mut workspace));
        }
    }

    /// `updatePrimalDualIntegral(..., check_bound_change = true, check_prev_data = true)`.
    pub fn update_primal_dual_integral(
        &mut self,
        from_lower_bound: f64,
        to_lower_bound: f64,
        from_upper_bound: f64,
        to_upper_bound: f64,
        check_bound_change: bool,
        check_prev_data: bool,
    ) {
        todo!("HighsMipSolverData::updatePrimalDualIntegral")
    }
    pub fn limits_to_gap(&self, use_lower_bound: f64, use_upper_bound: f64, lb: &mut f64, ub: &mut f64) -> f64 {
        let offset = self.mipsolver().model().offset_;
        *lb = use_lower_bound + offset;
        if lb.abs() <= self.epsilon {
            *lb = 0.0;
        }
        *ub = kHighsInf;
        let mut gap = kHighsInf;
        if use_upper_bound != kHighsInf {
            *ub = use_upper_bound + offset;
            if ub.abs() <= self.epsilon {
                *ub = 0.0;
            }
            *lb = dmin(*ub, *lb);
            if *ub == 0.0 {
                gap = if *lb == 0.0 { 0.0 } else { kHighsInf };
            } else {
                gap = (*ub - *lb) / ub.abs();
            }
        }
        gap
    }

    pub fn compute_new_upper_limit(&self, ub: f64, mip_abs_gap: f64, mip_rel_gap: f64) -> f64 {
        let mut new_upper_limit;
        let offset = self.mipsolver().model().offset_;
        let of = &self.objective_function;
        // With an integral objective, every solution of the current model has an
        // objective that is a multiple of 1/integralScale(), and the limits below
        // are the multiples under ub. They assume ub is such a multiple, as it is
        // for an incumbent found in this model. An incumbent carried over a
        // restart need not be: presolve can move part of its objective into the
        // offset, and then rounding ub down to a multiple cuts off solutions
        // better than it (fix ba29f93).
        if of.is_integral() && fractionality(of.integral_scale() * ub, None) <= self.feastol * of.integral_scale() {
            new_upper_limit = (of.integral_scale() * ub - 0.5).floor() / of.integral_scale();

            if mip_rel_gap != 0.0 {
                new_upper_limit = dmin(
                    new_upper_limit,
                    ub - (mip_rel_gap * (ub + offset).abs() * of.integral_scale() - self.epsilon).ceil() / of.integral_scale(),
                );
            }

            if mip_abs_gap != 0.0 {
                new_upper_limit =
                    dmin(new_upper_limit, ub - (mip_abs_gap * of.integral_scale() - self.epsilon).ceil() / of.integral_scale());
            }

            // add feasibility tolerance so that the next best integer feasible
            // solution is definitely included in the remaining search
            new_upper_limit += self.feastol;
        } else {
            new_upper_limit = dmin(ub - self.feastol, ub.next_down());

            if mip_rel_gap != 0.0 {
                new_upper_limit = dmin(new_upper_limit, ub - mip_rel_gap * (ub + offset).abs());
            }

            if mip_abs_gap != 0.0 {
                new_upper_limit = dmin(new_upper_limit, ub - mip_abs_gap);
            }
        }

        new_upper_limit
    }
    pub fn more_heuristics_allowed(&self) -> bool {
        todo!("HighsMipSolverData::moreHeuristicsAllowed")
    }
    pub fn remove_fixed_indices(&mut self) {
        todo!("HighsMipSolverData::removeFixedIndices")
    }
    pub fn init(&mut self) {
        todo!("HighsMipSolverData::init")
    }
    pub fn basis_transfer(&mut self) {
        todo!("HighsMipSolverData::basisTransfer")
    }
    pub fn check_obj_integrality(&mut self) {
        todo!("HighsMipSolverData::checkObjIntegrality")
    }
    pub fn run_mip_presolve(&mut self, presolve_reduction_limit: HighsInt) {
        todo!("HighsMipSolverData::runMipPresolve")
    }
    pub fn setup_domain_propagation(&mut self) {
        // SAFETY: see the field `mipsolver`.
        let ms = unsafe { &*self.mipsolver };
        let model = ms.model();
        highs_sparse_transpose(
            model.num_row_,
            model.num_col_,
            &model.a_matrix_.start_,
            &model.a_matrix_.index_,
            &model.a_matrix_.value_,
            &mut self.ar_start_,
            &mut self.ar_index_,
            &mut self.ar_value_,
        );

        *self.pseudocosts[0] = *crate::mip::highs_mip_solver::new_pseudocost(ms);

        // compute the maximal absolute coefficients to filter propagation
        let nrow = ms.num_row();
        self.max_abs_row_coef.resize(nrow as usize, 0.0);
        for i in 0..nrow as usize {
            let mut maxabsval = 0.0f64;

            let start = self.ar_start_[i];
            let end = self.ar_start_[i + 1];
            for j in start..end {
                let a = self.ar_value_[j as usize].abs();
                if maxabsval < a {
                    maxabsval = a;
                }
            }

            self.max_abs_row_coef[i] = maxabsval;
        }

        let fresh = HighsDomain::new(self.mipsolver);
        self.domains[0].assign_from(&fresh);
        self.domains[0].compute_row_activities();
    }
    pub fn save_report_mip_solution(&mut self, new_upper_limit: f64) {
        todo!("HighsMipSolverData::saveReportMipSolution")
    }
    /// `checkAddSolution(from_cleanup_solve = false)`.
    pub fn check_add_solution(&mut self, from_cleanup_solve: bool) {
        todo!("HighsMipSolverData::checkAddSolution")
    }
    pub fn run_setup(&mut self) {
        todo!("HighsMipSolverData::runSetup")
    }
    pub fn feasible_in_original_space(
        &mut self,
        reduced_col_value: &[f64],
        transformed_solobj: &mut f64,
        original_space_solution: &mut HighsSolution,
        mipsolver_objective_value: &mut f64,
        violation: &mut MipViolation,
    ) -> bool {
        todo!("HighsMipSolverData::feasibleInOriginalSpace")
    }
    /// `transformNewIntegerFeasibleSolution(sol, possibly_store_as_new_incumbent = true)`.
    pub fn transform_new_integer_feasible_solution(&mut self, sol: &[f64], possibly_store_as_new_incumbent: bool) -> f64 {
        todo!("HighsMipSolverData::transformNewIntegerFeasibleSolution")
    }
    pub fn percentage_inactive_integers(&self) -> f64 {
        todo!("HighsMipSolverData::percentageInactiveIntegers")
    }
    pub fn perform_restart(&mut self) {
        todo!("HighsMipSolverData::performRestart")
    }
    pub fn check_solution(&self, solution: &[f64]) -> bool {
        let ms = self.mipsolver();
        let model = ms.model();
        for i in 0..ms.num_col() {
            let iu = i as usize;
            if solution[iu] < model.col_lower_[iu] - self.feastol {
                return false;
            }
            if solution[iu] > model.col_upper_[iu] + self.feastol {
                return false;
            }
            if ms.is_col_integer(i) && fractionality(solution[iu], None) > self.feastol {
                return false;
            }
        }

        for i in 0..ms.num_row() {
            let mut rowactivity = 0.0;

            let start = self.ar_start_[i as usize];
            let end = self.ar_start_[i as usize + 1];

            for j in start..end {
                rowactivity += solution[self.ar_index_[j as usize] as usize] * self.ar_value_[j as usize];
            }

            if rowactivity > ms.row_upper(i) + self.feastol {
                return false;
            }
            if rowactivity < ms.row_lower(i) - self.feastol {
                return false;
            }
        }

        true
    }
    pub fn get_infeasible_rows(&self, solution: &[f64]) -> Vec<(HighsInt, HighsInt, f64)> {
        let ms = self.mipsolver();
        let mut infeasible_rows = Vec::new();
        for i in 0..ms.num_row() {
            let start = self.ar_start_[i as usize];
            let end = self.ar_start_[i as usize + 1];

            let mut row_activity_quad = HighsCDouble::from(0.0);
            for j in start..end {
                row_activity_quad += HighsCDouble::from(solution[self.ar_index_[j as usize] as usize]) * self.ar_value_[j as usize];
            }

            let row_activity = f64::from(row_activity_quad);
            if row_activity > ms.row_upper(i) + self.feastol {
                let difference = (row_activity - ms.row_upper(i)).abs();
                infeasible_rows.push((i, 1, difference));
            }
            if row_activity < ms.row_lower(i) - self.feastol {
                let difference = (ms.row_lower(i) - row_activity).abs();
                infeasible_rows.push((i, -1, difference));
            }
        }
        infeasible_rows
    }
    pub fn try_solution(&mut self, solution: &[f64], solution_source: i32) -> bool {
        // SAFETY: see the field `mipsolver`.
        let ms = unsafe { &*self.mipsolver };
        if solution.len() as HighsInt != ms.num_col() {
            return false;
        }

        let mut obj = HighsCDouble::from(0.0);
        let model = ms.model();

        for i in 0..ms.num_col() {
            let iu = i as usize;
            if solution[iu] < model.col_lower_[iu] - self.feastol {
                return false;
            }
            if solution[iu] > model.col_upper_[iu] + self.feastol {
                return false;
            }
            if ms.is_col_integer(i) && fractionality(solution[iu], None) > self.feastol {
                return false;
            }

            obj += HighsCDouble::from(ms.col_cost(i)) * solution[iu];
        }

        for i in 0..ms.num_row() {
            let mut rowactivity = 0.0;

            let start = self.ar_start_[i as usize];
            let end = self.ar_start_[i as usize + 1];

            for j in start..end {
                rowactivity += solution[self.ar_index_[j as usize] as usize] * self.ar_value_[j as usize];
            }

            if rowactivity > ms.row_upper(i) + self.feastol {
                return false;
            }
            if rowactivity < ms.row_lower(i) - self.feastol {
                return false;
            }
        }

        self.add_incumbent(solution, f64::from(obj), solution_source, true, false)
    }
    pub fn root_separation_round(&mut self, worker: &mut HighsMipWorker, sepa: &mut HighsSeparation, ncuts: &mut HighsInt, status: &mut LpStatus) -> bool {
        todo!("HighsMipSolverData::rootSeparationRound")
    }
    pub fn evaluate_root_lp(&mut self, worker: &mut HighsMipWorker) -> LpStatus {
        todo!("HighsMipSolverData::evaluateRootLp")
    }
    pub fn evaluate_root_node(&mut self, worker: &mut HighsMipWorker) {
        todo!("HighsMipSolverData::evaluateRootNode")
    }

    /// `addIncumbent(sol, solobj, solution_source, print_display_line = true, is_user_solution = false)`.
    pub fn add_incumbent(&mut self, sol: &[f64], solobj: f64, solution_source: i32, print_display_line: bool, is_user_solution: bool) -> bool {
        todo!("HighsMipSolverData::addIncumbent")
    }

    pub fn get_solution(&self) -> &Vec<f64> {
        todo!("HighsMipSolverData::getSolution")
    }

    pub fn solution_source_to_string(&self, solution_source: i32, code: bool) -> String {
        let (c, name) = match solution_source {
            kSolutionSourceNone => (" ", "None"),
            kSolutionSourceBranching => ("B", "Branching"),
            kSolutionSourceCentralRounding => ("C", "Central rounding"),
            kSolutionSourceFeasibilityPump => ("F", "Feasibility pump"),
            kSolutionSourceHeuristic => ("H", "Heuristic"),
            kSolutionSourceShifting => ("I", "Shifting"),
            kSolutionSourceFeasibilityJump => ("J", "Feasibility jump"),
            kSolutionSourceSubMip => ("L", "Sub-MIP"),
            kSolutionSourceEmptyMip => ("P", "Empty MIP"),
            kSolutionSourceRandomizedRounding => ("R", "Randomized rounding"),
            kSolutionSourceSolveLp => ("S", "Solve LP"),
            kSolutionSourceEvaluateNode => ("T", "Evaluate node"),
            kSolutionSourceUnbounded => ("U", "Unbounded"),
            kSolutionSourceUserSolution => ("X", "User solution"),
            kSolutionSourceHighsSolution => ("Y", "HiGHS solution"),
            kSolutionSourceZiRound => ("Z", "ZI Round"),
            kSolutionSourceTrivialZ => ("z", "Trivial zero"),
            kSolutionSourceTrivialL => ("l", "Trivial lower"),
            kSolutionSourceTrivialU => ("u", "Trivial upper"),
            kSolutionSourceTrivialP => ("p", "Trivial point"),
            kSolutionSourceCleanup => (" ", ""),
            _ => {
                println!("HighsMipSolverData::solutionSourceToString: Unknown source = {}", solution_source);
                debug_assert!(false);
                ("*", "None")
            }
        };
        if code { c.to_string() } else { name.to_string() }
    }
    pub fn print_solution_source_key(&self) {
        todo!("HighsMipSolverData::printSolutionSourceKey")
    }
    /// `printDisplayLine(solution_source = kSolutionSourceNone)`.
    pub fn print_display_line(&mut self, solution_source: i32) {
        todo!("HighsMipSolverData::printDisplayLine")
    }

    /// `getRow(row, rowlen, rowinds, rowvals)`: the indices and values.
    pub fn get_row(&self, row: HighsInt) -> (&[HighsInt], &[f64]) {
        let start = self.ar_start_[row as usize] as usize;
        let end = self.ar_start_[row as usize + 1] as usize;
        (&self.ar_index_[start..end], &self.ar_value_[start..end])
    }

    /// `checkLimits(nodeOffset = 0)`.
    pub fn check_limits(&self, node_offset: i64) -> bool {
        todo!("HighsMipSolverData::checkLimits")
    }
    pub fn limits_to_bounds(&self, dual_bound: &mut f64, primal_bound: &mut f64, mip_rel_gap: &mut f64) {
        todo!("HighsMipSolverData::limitsToBounds")
    }
    /// `updateLowerBound(new_lower_bound, check_bound_change = true, check_prev_data = true)`.
    pub fn update_lower_bound(&mut self, new_lower_bound: f64, check_bound_change: bool, check_prev_data: bool) {
        todo!("HighsMipSolverData::updateLowerBound")
    }
    pub fn set_callback_data_out(&self, mipsolver_objective_value: f64) {
        todo!("HighsMipSolverData::setCallbackDataOut")
    }
    /// `interruptFromCallbackWithData(callback_type, mipsolver_objective_value, message = "")`.
    pub fn interrupt_from_callback_with_data(&self, callback_type: i32, mipsolver_objective_value: f64, message: &str) -> bool {
        todo!("HighsMipSolverData::interruptFromCallbackWithData")
    }
    pub fn query_external_solution(&mut self, mipsolver_objective_value: f64, external_solution_query_origin: ExternalMipSolutionQueryOrigin) {
        todo!("HighsMipSolverData::queryExternalSolution")
    }

    pub fn terminator_concurrency(&self) -> HighsInt {
        todo!("HighsMipSolverData::terminatorConcurrency")
    }
    pub fn terminator_active(&self) -> bool {
        self.terminator_concurrency() > 0
    }
    pub fn terminator_my_instance(&self) -> HighsInt {
        todo!("HighsMipSolverData::terminatorMyInstance")
    }
    pub fn terminator_terminate(&mut self) {
        todo!("HighsMipSolverData::terminatorTerminate")
    }
    pub fn terminator_terminated(&self) -> bool {
        todo!("HighsMipSolverData::terminatorTerminated")
    }
    pub fn terminator_report(&self) {
        todo!("HighsMipSolverData::terminatorReport")
    }

    pub fn parallel_lock_active(&self) -> bool {
        self.parallel_lock && self.has_multiple_workers()
    }

    pub fn update_worker_early_termination(&self, worker: &mut HighsMipWorker) {
        let candidate = worker.search().lpiterations;
        // fetch_min is the C++ compare_exchange loop: store the smaller value
        self.worker_lp_iterations_stop.fetch_min(candidate, Ordering::Relaxed);
        worker.early_termination = true;
    }

    pub fn has_multiple_workers(&self) -> bool {
        self.workers.len() > 1
    }

    pub fn get_domain(&self) -> &HighsDomain {
        &self.domains[0]
    }
    pub fn get_domain_mut(&mut self) -> &mut HighsDomain {
        &mut self.domains[0]
    }
    pub fn get_conflict_pool(&self) -> &HighsConflictPool {
        &self.conflictpools[0]
    }
    pub fn get_conflict_pool_mut(&mut self) -> &mut HighsConflictPool {
        &mut self.conflictpools[0]
    }
    pub fn get_cut_pool(&self) -> &HighsCutPool {
        &self.cutpools[0]
    }
    pub fn get_cut_pool_mut(&mut self) -> &mut HighsCutPool {
        &mut self.cutpools[0]
    }
    pub fn get_lp(&self) -> &HighsLpRelaxation {
        &self.lps[0]
    }
    pub fn get_lp_mut(&mut self) -> &mut HighsLpRelaxation {
        &mut self.lps[0]
    }
    pub fn get_pseudo_cost(&self) -> &HighsPseudocost {
        &self.pseudocosts[0]
    }
    pub fn get_pseudo_cost_mut(&mut self) -> &mut HighsPseudocost {
        &mut self.pseudocosts[0]
    }

    pub fn report_original_presolved_col(&mut self, original_col: HighsInt, presolved_solution: &[f64]) {
        todo!("HighsMipSolverData::reportOriginalPresolvedCol")
    }
}

/// A pointer a spawned task may carry: the C++ lambdas of the analytic
/// centre and symmetry detection capture `this` and `symData`, and the task
/// group's `sync` ends them before either is touched again.
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
fn dmin(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

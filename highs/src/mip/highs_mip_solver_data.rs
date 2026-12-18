//! Port of `mip/HighsMipSolverData.h` and `mip/HighsMipSolverData.cpp`.
#![forbid(unsafe_code)]
use crate::lp_data::h_const::{kHighsInf, HighsModelStatus, HighsPresolveStatus};
use crate::lp_data::h_struct::{HighsBasis, HighsProfiling};
use crate::lp_data::highs_callback::{ExternalMipSolutionQueryOrigin, HighsCallback, HighsCallbackOutput};
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::h_struct::HighsSolution;
use crate::mip::highs_clique_table::{CliqueUpdates, HighsCliqueTable};
use crate::mip::highs_conflict_pool::HighsConflictPool;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_debug_sol::HighsDebugSol;
use crate::mip::highs_domain::{ConflictInputs, HighsDomain, ImplicationState, Propagation};
use crate::mip::highs_implications::HighsImplications;
use crate::mip::highs_lp_relaxation::{HighsLpRelaxation, LpDomain, Status as LpStatus};
use crate::mip::highs_mip_solver::{HighsMipSolver, MipViolation, OriginalSolution};
use crate::mip::highs_mip_worker::{ActiveWorker, HighsMipWorker, MipView, WorkerContext};
use crate::mip::highs_node_queue::HighsNodeQueue;
use crate::mip::highs_objective_function::HighsObjectiveFunction;
use crate::mip::highs_primal_heuristics::HighsPrimalHeuristics;
use crate::mip::highs_pseudocost::{HighsPseudocost, HighsPseudocostInitialization};
use crate::lp_data::h_const::{kCallbackMipImprovingSolution, kCallbackMipLogging, kCallbackMipUserSolution, HighsBasisStatus};
use crate::lp_data::h_struct::HighsObjectiveSolution;
use crate::lp_data::h_const::kCallbackMipInterrupt;
use crate::mip::highs_redcost_fixing::HighsRedcostFixing;
use crate::mip::highs_separation::{HighsSeparation, RoundSolver, SeparationRound};
use crate::parallel::highs_parallel::TaskGroup;
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::presolve::highs_symmetry::{HighsSymmetries, HighsSymmetryDetection, StabilizerOrbits};
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use std::sync::{Arc, mpsc};
use crate::util::highs_utils::{fractionality, highs_sparse_transpose};
use crate::highs_api::highs::Highs;
use crate::io::highs_io::{highs_double_to_string, highs_fprintf_string, highs_log_dev, highs_log_user, HighsOutput};
use crate::lp_data::h_const::kHighsSolutionValueToStringTolerance;
use crate::lp_data::highs_model_utils::write_primal_solution;
use crate::lp_data::h_const::{kCentringStatusSuccess, kHighsOffString, kSubSolverHipoAc, kSubSolverIpxAc, HighsLogType};
use crate::lp_data::highs_options::{HighsOptions, kHipoString, kIpxString};
use crate::mip::highs_domain::Reason;
use crate::mip::highs_domain_change::HighsBoundType;
use crate::pdlp::cupdlp::cupdlp_utils::fmt_g;
use crate::presolve::highs_symmetry::StabilizerOrbitWorkspace;
use crate::lp_data::h_const::{kCallbackMipSolution, kHighsIInf, ObjSense};
use crate::io::highs_io::highs_int_to_plural;
use crate::parallel::highs_parallel::num_threads;
use crate::parallel::highs_task_executor::available_core_count;
use crate::lp_data::h_const::{kHighsChooseString, kSolutionStatusFeasible, HighsVarType};
use crate::lp_data::highs_options::kSimplexString;
use crate::lp_data::highs_lp_utils::{calculate_row_values_quad, calculate_row_values_quad_solution};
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

struct AnalyticCenter {
    status: HighsModelStatus,
    point: Vec<f64>,
    thread: usize,
    profile: HighsProfiling,
}

pub struct MipProgress {
    pub objective_function: HighsObjectiveFunction,
    pub post_solve_stack: HighsPostsolveStack,
    pub feastol: f64,
    pub epsilon: f64,
    pub disptime: f64,
    pub last_disptime: f64,
    pub num_nodes: i64,
    pub num_leaves: i64,
    pub num_leaves_before_run: i64,
    pub total_repair_lp: i64,
    pub total_repair_lp_feasible: i64,
    pub total_repair_lp_iterations: i64,
    pub total_lp_iterations: i64,
    pub num_disp_lines: i64,
    pub num_improving_sols: HighsInt,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub upper_limit: f64,
    pub optimality_limit: f64,
    pub incumbent: Vec<f64>,
    pub primal_dual_integral: HighsPrimaDualIntegral,
}
pub struct HighsMipSolverData {
    pub progress: MipProgress,

    // Rust drops fields in declaration order, C++ in reverse. Both the
    // workers' search domains and the global domains unregister from both
    // pools on drop, so the pools must follow them here.
    pub workers: Vec<Box<HighsMipWorker>>,
    pub pseudocosts: Vec<Box<HighsPseudocost>>,
    pub domains: Vec<Box<HighsDomain>>,
    pub conflictpools: Vec<Box<HighsConflictPool>>,
    pub cutpools: Vec<Box<HighsCutPool>>,
    pub lps: Vec<Box<HighsLpRelaxation>>,
    pub parallel_lock: bool,
    pub worker_lp_iterations_stop: AtomicI64,
    // Set when the search finds a node whose integer columns are all fixed
    // and whose LP is unbounded at a feasible point: the MIP is unbounded
    pub unbounded_node_found: AtomicBool,

    pub heuristics: HighsPrimalHeuristics,
    pub cliquetable: HighsCliqueTable,
    pub implications: HighsImplications,
    pub redcostfixing: HighsRedcostFixing,
    pub presolve_status: HighsPresolveStatus,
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
    pub firstrootlpiters: i64,
    pub num_nodes_before_run: i64,
    pub heuristic_lp_iterations: i64,
    pub sepa_lp_iterations: i64,
    pub sb_lp_iterations: i64,
    pub total_lp_iterations_before_run: i64,
    pub heuristic_lp_iterations_before_run: i64,
    pub sepa_lp_iterations_before_run: i64,
    pub sb_lp_iterations_before_run: i64,


    pub nodequeue: HighsNodeQueue,


    pub debug_solution: HighsDebugSol,
}

/// A node search may read the master plan, but never another worker's state.
#[derive(Clone, Copy)]
pub(super) struct SearchPlan<'a> {
    pub symmetries: &'a HighsSymmetries,
    pub global_orbits: &'a Option<Arc<StabilizerOrbits>>,
    pub detect_symmetries: bool,
    pub debug_solution: &'a HighsDebugSol,
    pub integral_cols: &'a [HighsInt],
    pub rootlpsol: &'a [f64],
    pub firstlpsol: &'a [f64],
    pub analytic_center: &'a [f64],
    pub avgrootlpiters: &'a f64,
    pub num_restarts: HighsInt,
    pub worker_lp_iterations_stop: &'a AtomicI64,
    pub unbounded_node_found: &'a AtomicBool,
    pub ar_start_: &'a [HighsInt],
    pub ar_index_: &'a [HighsInt],
    pub ar_value_: &'a [f64],
    pub rowintegral: &'a [u8],
    pub max_abs_row_coef: &'a [f64],
    pub uplocks: &'a [HighsInt],
    pub downlocks: &'a [HighsInt],
    pub continuous_cols: &'a [HighsInt],
    pub integer_cols: &'a [HighsInt],
    pub num_clique_entries_after_presolve: HighsInt,
    pub firstrootbasis: &'a HighsBasis,
    pub firstrootlpiters: i64,
}

/// Reborrow the changing parts of a serial search between updates.
#[derive(Clone, Copy)]
pub(super) struct SearchInputs<'a> {
    pub plan: SearchPlan<'a>,
    pub progress: &'a MipProgress,
    pub nodequeue: &'a HighsNodeQueue,
    pub cliquetable: &'a HighsCliqueTable,
    pub implications: &'a HighsImplications,
    pub heuristic_lp_iterations: i64,
    pub sb_lp_iterations: i64,
    pub parallel: bool,
}

impl<'a> std::ops::Deref for SearchInputs<'a> {
    type Target = SearchPlan<'a>;
    fn deref(&self) -> &Self::Target { &self.plan }
}

// A method taking &self would also borrow workers, domains, pools and LPs
// for the entire batch. Project the same fields at both borrow sites.
macro_rules! search_plan {
    ($md:ident) => {
        $crate::mip::highs_mip_solver_data::SearchPlan {
            symmetries: &$md.symmetries,
            global_orbits: &$md.global_orbits, detect_symmetries: $md.detect_symmetries,
            debug_solution: &$md.debug_solution, integral_cols: &$md.integral_cols,
            rootlpsol: &$md.rootlpsol, num_restarts: $md.num_restarts,
            firstlpsol: &$md.firstlpsol, analytic_center: &$md.analytic_center, avgrootlpiters: &$md.avgrootlpiters,
            worker_lp_iterations_stop: &$md.worker_lp_iterations_stop, unbounded_node_found: &$md.unbounded_node_found,
            ar_start_: &$md.ar_start_, ar_index_: &$md.ar_index_, ar_value_: &$md.ar_value_,
            rowintegral: &$md.rowintegral, max_abs_row_coef: &$md.max_abs_row_coef,
            uplocks: &$md.uplocks, downlocks: &$md.downlocks, continuous_cols: &$md.continuous_cols,
            integer_cols: &$md.integer_cols, num_clique_entries_after_presolve: $md.num_clique_entries_after_presolve,
            firstrootbasis: &$md.firstrootbasis, firstrootlpiters: $md.firstrootlpiters,
        }
    };
}
pub(super) use search_plan;

macro_rules! search_inputs {
    ($md:ident, $parallel:expr) => {
        $crate::mip::highs_mip_solver_data::SearchInputs {
            plan: $crate::mip::highs_mip_solver_data::search_plan!($md),
            progress: &$md.progress, nodequeue: &$md.nodequeue,
            cliquetable: &$md.cliquetable, implications: &$md.implications,
            heuristic_lp_iterations: $md.heuristic_lp_iterations, sb_lp_iterations: $md.sb_lp_iterations,
            parallel: $parallel,
        }
    };
}
pub(super) use search_inputs;

impl<'a> SearchPlan<'a> {
    pub fn get_row(&self, row: HighsInt) -> (&'a [HighsInt], &'a [f64]) {
        let start = self.ar_start_[row as usize] as usize;
        let end = self.ar_start_[row as usize + 1] as usize;
        (&self.ar_index_[start..end], &self.ar_value_[start..end])
    }
}

impl<'a> SearchInputs<'a> {
    pub fn propagation(&self) -> Propagation<'a> {
        self.implications.state(self.progress.upper_limit, self.parallel).with_cliques(self.cliquetable)
    }

    pub fn conflict_inputs(&self) -> ConflictInputs<'a> {
        ConflictInputs { propagation: self.propagation(), nodequeue: self.nodequeue, num_integral: self.integral_cols.len() }
    }
}

/// Only a serial search can propagate cliques from a conflict immediately.
pub(super) struct CutCliques<'a> {
    pub(super) entries_after_presolve: &'a HighsInt,
    pub(super) progress: &'a mut MipProgress,
    pub(super) others: &'a mut [Box<HighsMipWorker>],
    pub(super) redcost: &'a mut HighsRedcostFixing,
    pub(super) integral_cols: &'a [HighsInt],
    pub(super) rows: HighsInt,
    pub(super) table: &'a mut HighsCliqueTable,
    pub(super) implications: &'a mut HighsImplications,
    pub(super) updates: CliqueUpdates<'a>,
}

impl CutCliques<'_> {
    pub(super) fn publish(&mut self, ms: &HighsMipSolver, global: &mut HighsDomain, mut active: Option<&mut HighsMipWorker>, cuts: HighsInt, conflicts: HighsInt, sol: &[f64], mut solobj: f64, solution_source: i32, print_display_line: bool, is_user_solution: bool) -> bool {
        let submip = ms.submip;
        let (abs_gap, rel_gap) = (ms.options().mip_abs_gap, ms.options().mip_rel_gap);
        let execute_mip_solution_callback = !is_user_solution && !ms.submip && ms.callback.callback_active(kCallbackMipSolution);
        // Determine whether the potential new incumbent should be
        // transformed
        //
        // Happens if solobj improves on the upper bound or the MIP solution
        // callback is active
        let possibly_store_as_new_incumbent = solobj < self.progress.upper_bound;
        let get_transformed_solution = possibly_store_as_new_incumbent || execute_mip_solution_callback;
        // Get the objective used by the MIP solver in the reduced space and
        // solution if required
        let mipsolver_reduced_objective_value = if get_transformed_solution {
            self.progress.transform_new_integer_feasible_solution(ms, sol, possibly_store_as_new_incumbent)
        } else {
            0.0
        };
        if possibly_store_as_new_incumbent {
            solobj = mipsolver_reduced_objective_value;
            if solobj >= self.progress.upper_bound {
                return false;
            }

            let prev_upper_bound = self.progress.upper_bound;

            self.progress.upper_bound = solobj;
            for worker in active.as_deref_mut().into_iter().chain(self.others.iter_mut().map(Box::as_mut)) {
                worker.upper_bound = solobj;
            }

            let bound_change = self.progress.upper_bound != prev_upper_bound;
            if !submip && bound_change {
                self.progress.update_primal_dual_integral(ms, self.progress.lower_bound, self.progress.lower_bound, prev_upper_bound, self.progress.upper_bound, true, true);
            }

            // Assigning new incumbent
            self.progress.incumbent = sol.to_vec();
            let new_upper_limit = self.progress.compute_new_upper_limit(ms, solobj, 0.0, 0.0);

            if !is_user_solution && !submip {
                self.progress.save_report_mip_solution(ms, new_upper_limit);
            }
            if new_upper_limit < self.progress.upper_limit {
                self.progress.num_improving_sols += 1;
                self.progress.upper_limit = new_upper_limit;
                self.progress.optimality_limit = self.progress.compute_new_upper_limit(ms, solobj, abs_gap, rel_gap);
                self.updates.nodequeue.set_optimality_limit(self.progress.optimality_limit);
                let (ul, ol) = (self.progress.upper_limit, self.progress.optimality_limit);
                for worker in active.as_deref_mut().into_iter().chain(self.others.iter_mut().map(Box::as_mut)) {
                    worker.upper_limit = ul;
                    worker.optimality_limit = ol;
                }
                self.updates.upper_limit = ul;
                self.propagate_incumbent(global);
                if print_display_line || !global.infeasible() {
                    self.progress.print_display_line(ms, self.updates.nodequeue, *self.updates.pruned_treeweight, self.rows, cuts, conflicts, solution_source);
                }
            }
        } else if self.progress.incumbent.is_empty() {
            // Assigning new incumbent
            self.progress.incumbent = sol.to_vec();
        }

        true
    }
    fn propagate_incumbent(&mut self, domain: &mut HighsDomain) {
        let lower_bound = self.progress.lower_bound;
        let binaries = self.progress.objective_function.get_num_binaries_in_objective();
        let feastol = self.progress.feastol;
        let integral_cols = self.integral_cols;
        let redcost = &mut self.redcost;
        let updates = &mut self.updates;
        updates.debug_solution.new_incumbent_found();
        let ctx = self.implications.state(updates.upper_limit, false).with_cliques(self.table);
        domain.propagate(ctx);
        if !domain.infeasible() {
            redcost.propagate_root_redcost(domain, ctx, integral_cols, lower_bound);
        }
        if !domain.infeasible() {
            self.table.extract_obj_cliques(updates, self.implications, domain, binaries, feastol);
        }
        if domain.infeasible() {
            *updates.pruned_treeweight = HighsCDouble::from(1.0);
            updates.nodequeue.clear();
        } else {
            *updates.pruned_treeweight += updates.nodequeue.perform_bounding(updates.upper_limit);
        }
    }

    pub(super) fn extract(&mut self, domain: &mut HighsDomain, inds: &[HighsInt], vals: &[f64], rhs: f64) {
        self.updates.upper_limit = self.progress.upper_limit;
        self.table.extract_cliques_from_cut(
            &mut self.updates, self.implications, domain, self.progress.feastol, *self.entries_after_presolve, inds, vals, rhs,
        );
    }
}

impl HighsMipSolverData {
    pub(super) fn global_and_cliques(&mut self) -> (&mut HighsDomain, CutCliques<'_>) {
        debug_assert!(!self.parallel_lock_active());
        let updates = CliqueUpdates {
            parallel: false,
            upper_limit: self.progress.upper_limit,
            debug_solution: &self.debug_solution,
            nodequeue: &mut self.nodequeue,
            pruned_treeweight: &mut self.pruned_treeweight,
        };
        let serial = CutCliques {
            entries_after_presolve: &self.num_clique_entries_after_presolve, progress: &mut self.progress,
            others: &mut self.workers, redcost: &mut self.redcostfixing, integral_cols: &self.integral_cols,
            rows: self.lps[0].num_rows(), table: &mut self.cliquetable, implications: &mut self.implications, updates,
        };
        (&mut self.domains[0], serial)
    }

    fn root_heuristics<'a>(&'a mut self, solver: &'a HighsMipSolver)
        -> (&'a mut HighsPrimalHeuristics, &'a HighsLpRelaxation, ActiveWorker<'a>) {
        debug_assert!(!self.parallel_lock_active());
        let updates = CliqueUpdates {
            parallel: false,
            upper_limit: self.progress.upper_limit,
            debug_solution: &self.debug_solution,
            nodequeue: &mut self.nodequeue,
            pruned_treeweight: &mut self.pruned_treeweight,
        };
        let (master, others) = self.workers.split_first_mut().unwrap();
        let cliques = CutCliques {
            entries_after_presolve: &self.num_clique_entries_after_presolve, progress: &mut self.progress,
            others, redcost: &mut self.redcostfixing, integral_cols: &self.integral_cols,
            rows: self.lps[0].num_rows(), table: &mut self.cliquetable, implications: &mut self.implications, updates,
        };
        let worker = ActiveWorker {
            context: WorkerContext {
                solver: RoundSolver::Serial(solver), cliques: Some(cliques), plan: Some(search_plan!(self)),
                heur_iters: self.heuristic_lp_iterations, sb_iters: self.sb_lp_iterations,
            },
            state: master, global: &mut self.domains[0], cutpool: &mut self.cutpools[0],
            conflicts: &mut self.conflictpools[0], pc: &mut self.pseudocosts[0],
        };
        (&mut self.heuristics, &self.lps[0], worker)
    }

    pub fn new(ms: &HighsMipSolver) -> Box<Self> {
        let mut d = Box::new(HighsMipSolverData {
            progress: MipProgress {
                objective_function: HighsObjectiveFunction::new(ms),
                post_solve_stack: HighsPostsolveStack::default(),
                feastol: 0.0,
                epsilon: 0.0,
                disptime: 0.0,
                last_disptime: 0.0,
                num_nodes: 0,
                num_leaves: 0,
                num_leaves_before_run: 0,
                total_repair_lp: 0,
                total_repair_lp_feasible: 0,
                total_repair_lp_iterations: 0,
                total_lp_iterations: 0,
                num_disp_lines: 0,
                num_improving_sols: 0,
                lower_bound: -kHighsInf,
                upper_bound: kHighsInf,
                upper_limit: kHighsInf,
                optimality_limit: kHighsInf,
                incumbent: Vec::new(),
                primal_dual_integral: HighsPrimaDualIntegral::default(),
            },
            workers: Vec::new(),
            pseudocosts: vec![Box::new(HighsPseudocost::default())],
            domains: Vec::new(),
            conflictpools: Vec::new(),
            cutpools: Vec::new(),
            lps: Vec::new(),
            parallel_lock: false,
            worker_lp_iterations_stop: AtomicI64::new(0),
            unbounded_node_found: AtomicBool::new(false),
            heuristics: HighsPrimalHeuristics::new(ms),
            cliquetable: HighsCliqueTable::new(ms.num_col()),
            implications: HighsImplications::new(ms),
            redcostfixing: HighsRedcostFixing::default(),
            presolve_status: HighsPresolveStatus::kNotSet,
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
            firstrootlpiters: 0,
            num_nodes_before_run: 0,
            heuristic_lp_iterations: 0,
            sepa_lp_iterations: 0,
            sb_lp_iterations: 0,
            total_lp_iterations_before_run: 0,
            heuristic_lp_iterations_before_run: 0,
            sepa_lp_iterations_before_run: 0,
            sb_lp_iterations_before_run: 0,
            nodequeue: HighsNodeQueue::default(),
            debug_solution: HighsDebugSol::new(),
        });
        d.lps.push(Box::new(HighsLpRelaxation::new(ms.options())));
        d.domains.push(HighsDomain::new(ms));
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

    fn solution_row_feasible(&self, model: &HighsLp, solution: &[f64]) -> bool {
        for i in 0..model.num_row_ {
            let mut c_double_rowactivity = HighsCDouble::from(0.0);

            let start = self.ar_start_[i as usize];
            let end = self.ar_start_[i as usize + 1];

            for j in start..end {
                c_double_rowactivity += HighsCDouble::from(solution[self.ar_index_[j as usize] as usize]) * self.ar_value_[j as usize];
            }

            let rowactivity = f64::from(c_double_rowactivity);
            if rowactivity > model.row_upper_[i as usize] + self.progress.feastol {
                return false;
            }
            if rowactivity < model.row_lower_[i as usize] - self.progress.feastol {
                return false;
            }
        }
        true
    }
    pub fn trivial_heuristics(&mut self, ms: &HighsMipSolver) -> HighsModelStatus {
        if !self.continuous_cols.is_empty() {
            return HighsModelStatus::kNotset;
        }
        const NUM_TRY_HEURISTIC: HighsInt = 4;
        let heuristic_source = [kSolutionSourceTrivialZ, kSolutionSourceTrivialL, kSolutionSourceTrivialU, kSolutionSourceTrivialP];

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
                if !self.solution_row_feasible(model, &col_lower) {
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
                if !self.solution_row_feasible(model, &col_upper) {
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
                if !self.solution_row_feasible(model, &solution) {
                    continue;
                }
            }

            let mut cdouble_obj = HighsCDouble::from(0.0);
            for i_col in 0..ms.num_col() {
                cdouble_obj += HighsCDouble::from(ms.col_cost(i_col)) * solution[i_col as usize];
            }
            let obj = f64::from(cdouble_obj);
            let sol = solution.clone();
            self.add_incumbent(ms, &sol, obj, heuristic_source[try_heuristic as usize], true, false);
        }
        HighsModelStatus::kNotset
    }

    fn start_analytic_center_computation(&self, ms: &HighsMipSolver, task_group: &TaskGroup<'static>) -> mpsc::Receiver<AnalyticCenter> {
        let mut lpmodel = ms.model().clone();
        let mut profile = ms.profiling().expect("MIP profile").for_worker(ms.submip);
        let timer = ms.timer_.clone();
        let time_limit = ms.options().time_limit;
        let (send, result) = mpsc::channel();
        task_group.spawn(move || {
            let thread = crate::parallel::highs_parallel::thread_num() as usize;
            let mut ipm = Highs::new();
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
            lpmodel.col_cost_ = vec![0.0; lpmodel.num_col_ as usize];
            lpmodel.integrality_.clear();
            ipm.pass_model(lpmodel);
            let profiling_clock = if use_hipo { kSubSolverHipoAc } else { kSubSolverIpxAc };
            // The task may start long after it was spawned, so give the IPM
            // only the time the MIP has left when it does
            ipm.set_option_value("time_limit", (ipm.get_run_time() + time_limit - timer.read(0)).max(0.0));
            profile.start(profiling_clock as HighsInt, false);
            ipm.optimize_lp_with_profile(&mut profile);
            profile.stop(profiling_clock as HighsInt);
            // The model status only indicates that the LP is solved, which is
            // true for any feasible point since the costs are zero. Fixing
            // variables in finishAnalyticCenterComputation requires the point to
            // be centred, so only accept an optimal status if centring succeeded
            let status = if ipm.get_info().centring_status == kCentringStatusSuccess {
                *ipm.get_model_status()
            } else {
                HighsModelStatus::kUnknown
            };
            // A point the time limit cut short, in the IPM or in its centring,
            // is no analytic centre, so none is stored
            let point = if timer.read(0) >= time_limit { Vec::new() } else { ipm.get_solution().col_value.clone() };
            drop(ipm);
            let _ = send.send(AnalyticCenter { status, point, thread, profile });
        });
        result
    }

    fn finish_analytic_center_computation(&mut self, ms: &HighsMipSolver, task_group: &TaskGroup<'static>, result: mpsc::Receiver<AnalyticCenter>) {
        let profiling_mip = ms.profiling().map_or(false, |p| p.mip_);
        if profiling_mip {
            highs_log_user(
                &ms.options().log_options,
                HighsLogType::kInfo,
                &format!("MIP-Timing: {} - starting  analytic centre synch\n", fmt_g(ms.timer_.read(0), 11, 2)),
            );
        }
        task_group.sync();
        let mut centre = result.recv().expect("analytic centre task completed");
        ms.profiling().expect("MIP profile").merge_worker(&mut centre.profile, centre.thread);
        if centre.point.len() == ms.num_col() as usize {
            self.analytic_center_status = centre.status;
            self.analytic_center = centre.point;
        }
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
            let ctx = self.implications.state(self.progress.upper_limit, self.parallel_lock_active()).with_cliques(&self.cliquetable);
            for i in 0..ms.num_col() {
                let iu = i as usize;
                let dom = &mut self.domains[0];
                let bound_range = dom.col_upper_[iu] - dom.col_lower_[iu];
                if bound_range == 0.0 {
                    continue;
                }

                let tolerance = (self.progress.feastol / 10.0) * dmin(bound_range, 1.0);

                if self.analytic_center[iu] <= model.col_lower_[iu] + tolerance {
                    dom.change_bound_col(ctx, HighsBoundType::kUpper, i, model.col_lower_[iu], Reason::unspecified());
                    if dom.infeasible() {
                        return;
                    }
                    nfixed += 1;
                    if ms.is_col_integer(i) {
                        nintfixed += 1;
                    }
                } else if self.analytic_center[iu] >= model.col_upper_[iu] - tolerance {
                    dom.change_bound_col(ctx, HighsBoundType::kLower, i, model.col_upper_[iu], Reason::unspecified());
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
                crate::highs_log_dev!(
                    &ms.options().log_options,
                    HighsLogType::kInfo,
                    "Fixing {} columns ({} integers) sitting at bound at analytic center\n", nfixed, nintfixed,
                );
            }
            self.domains[0].propagate(ctx);
            if self.domains[0].infeasible() {
                return;
            }
        }
    }

    fn start_symmetry_detection(&mut self, ms: &HighsMipSolver, task_group: &TaskGroup<'static>) -> Option<mpsc::Receiver<(HighsSymmetries, f64)>> {
        if !self.detect_symmetries {
            return None;
        }
        let mut detection = HighsSymmetryDetection::default();
        detection.load_model_as_graph(ms.model(), ms.options().small_matrix_value);
        self.detect_symmetries = detection.initialize_detection();
        if !self.detect_symmetries {
            return None;
        }
        let timer = ms.timer_.clone();
        let limit = ms.options().time_limit;
        let (send, result) = mpsc::channel();
        task_group.spawn(move || {
            let mut symmetries = HighsSymmetries::default();
            let start = timer.get_wall_time();
            detection.run(&mut symmetries, Some(&timer), limit);
            // A restart or an early return can discard this root's result.
            let _ = send.send((symmetries, timer.get_wall_time() - start));
        });
        Some(result)
    }

    fn finish_symmetry_detection(&mut self, options: &HighsOptions, task_group: &TaskGroup<'static>, result: mpsc::Receiver<(HighsSymmetries, f64)>) {
        task_group.sync();

        let (symmetries, elapsed) = result.recv().expect("symmetry detection completed");
        self.symmetries = symmetries;
        let symmetry_time = if options.timeless_log { String::new() } else { format!(" {elapsed:.1}s") };
        let log = &options.log_options;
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
        for orbitope in self.symmetries.orbitopes.iter_mut() {
            orbitope.determine_orbitope_type(&mut self.cliquetable);
        }

        if self.symmetries.num_perms != 0 {
            let mut workspace = StabilizerOrbitWorkspace::default();
            self.global_orbits = Some(self.symmetries.compute_stabilizer_orbits(&self.domains[0], &mut workspace));
        }
    }

}

impl MipProgress {
    pub fn update_primal_dual_integral(
        &mut self, ms: &HighsMipSolver,
        from_lower_bound: f64,
        to_lower_bound: f64,
        from_upper_bound: f64,
        to_upper_bound: f64,
        check_bound_change: bool,
        check_prev_data: bool,
    ) {
        // Parameters to updatePrimalDualIntegral are lower and upper bounds
        // before/after a change
        let mut from_lb = 0.0;
        let mut from_ub = 0.0;
        let from_gap = self.limits_to_gap(ms, from_lower_bound, from_upper_bound, &mut from_lb, &mut from_ub);
        let mut to_lb = 0.0;
        let mut to_ub = 0.0;
        let to_gap = self.limits_to_gap(ms, to_lower_bound, to_upper_bound, &mut to_lb, &mut to_ub);

        let lb_difference = poss_inf_rel_diff(from_lb, to_lb, to_lb);
        let ub_difference = poss_inf_rel_diff(from_ub, to_ub, to_ub);
        let bound_change_tolerance = 0.0;
        let bound_change = lb_difference > bound_change_tolerance || ub_difference > bound_change_tolerance;

        if check_bound_change {
            if !bound_change && from_lower_bound == to_lower_bound && from_upper_bound == to_upper_bound {
                debug_assert!(bound_change);
            }
        } else if bound_change && (from_lower_bound != to_lower_bound || from_upper_bound != to_upper_bound) {
            debug_assert!(!bound_change);
        }
        let time = ms.timer_.read(0);
        let pdi = &mut self.primal_dual_integral;
        if pdi.value <= -kHighsInf {
            // First call, so zero the P-D integral and no housekeeping to test
            pdi.value = 0.0;
            pdi.prev_gap = 1.0;
        } else if check_prev_data {
            // updatePrimalDualIntegral has been called previously, so can test
            // housekeeping, except after restart
            debug_assert!(poss_inf_rel_diff(from_lb, pdi.prev_lb, pdi.prev_lb) < 1e-12);
            debug_assert!(poss_inf_rel_diff(from_ub, pdi.prev_ub, pdi.prev_ub) < 1e-12);
            debug_assert!(poss_inf_rel_diff(from_gap, pdi.prev_gap, 1.0) < 1e-12);
        }
        // Update the P-D integral using the gap capped at 1, so an infinite gap
        // (no incumbent, no lower bound, or gap bigger than 1) contributes 1
        let time_diff = time - pdi.prev_time;
        debug_assert!(time_diff >= 0.0);
        pdi.value += time_diff * dmin(pdi.prev_gap, 1.0);
        pdi.prev_time = time;
        pdi.prev_lb = to_lb;
        pdi.prev_ub = to_ub;
        pdi.prev_gap = to_gap;
    }
    pub fn limits_to_gap(&self, ms: &HighsMipSolver, use_lower_bound: f64, use_upper_bound: f64, lb: &mut f64, ub: &mut f64) -> f64 {
        let offset = ms.model().offset_;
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

    pub fn compute_new_upper_limit(&self, ms: &HighsMipSolver, ub: f64, mip_abs_gap: f64, mip_rel_gap: f64) -> f64 {
        self.upper_limit_with_offset(ms.model().offset_, ub, mip_abs_gap, mip_rel_gap)
    }

    pub(super) fn upper_limit_with_offset(&self, offset: f64, ub: f64, mip_abs_gap: f64, mip_rel_gap: f64) -> f64 {
        let mut new_upper_limit;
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
}

/// Fixed for a search run. Serial dives compare against live counters after
/// each plunge, while parallel workers share the decision made at dispatch.
pub(super) struct HeuristicBudget {
    effort: f64,
    nodes_before_run: i64,
    total_before_run: i64,
    heur_before_run: i64,
    sb_before_run: i64,
}

impl HeuristicBudget {
    pub(super) fn allows(&self, submip: bool, progress: &MipProgress, weight: HighsCDouble, heur: i64, sb: i64) -> bool {
        let total = progress.total_lp_iterations;
        let ptw = f64::from(weight);
        // Sub-MIPs usually truncate the search, so don't extrapolate its cost.
        if submip {
            return (heur as f64) < total as f64 * self.effort;
        } else if weight < 1e-3
            && progress.num_leaves - progress.num_leaves_before_run < 10
            && progress.num_nodes - self.nodes_before_run < 1000
        {
            return (heur as f64) < total as f64 * self.effort + 10000.0;
        } else if heur < 100000 + ((total - heur - sb) >> 1) {
            // compute the node LP iterations in the current run as only those
            // should be used when estimating the total required LP iterations to
            // complete the search
            let heur_iters_curr_run = heur - self.heur_before_run;
            let sb_iters_curr_run = sb - self.sb_before_run;
            let node_iters_curr_run = total - self.total_before_run - heur_iters_curr_run - sb_iters_curr_run;
            // now estimate the total fraction of LP iterations that we have spent
            // on heuristics by assuming the node iterations of the current run
            // will grow proportional to the pruned weight of the current tree and
            // the iterations spent for anything else are just added as an offset
            let total_heuristic_effort_estim = heur as f64
                / ((total - node_iters_curr_run) as f64 + node_iters_curr_run as f64 / dmax(0.01, ptw));
            // since heuristics help most in the beginning of the search, we want
            // to spent the time we have for heuristics in the first 80% of the
            // tree exploration. Additionally we want to spent the proportional
            // effort of heuristics that is allowed in the first 30% of tree
            // exploration as fast as possible, which is why we have the
            // max(0.3/0.8,...).
            return total_heuristic_effort_estim < dmax(0.3 / 0.8, dmin(ptw, 0.8) / 0.8) * self.effort;
        }

        false
    }
}

impl HighsMipSolverData {
    pub(super) fn heuristic_budget(&self) -> HeuristicBudget {
        HeuristicBudget {
            effort: self.heuristic_effort,
            nodes_before_run: self.num_nodes_before_run,
            total_before_run: self.total_lp_iterations_before_run,
            heur_before_run: self.heuristic_lp_iterations_before_run,
            sb_before_run: self.sb_lp_iterations_before_run,
        }
    }

    pub fn more_heuristics_allowed(&self, submip: bool) -> bool {
        self.heuristic_budget().allows(submip, &self.progress, self.pruned_treeweight,
            self.heuristic_lp_iterations, self.sb_lp_iterations)
    }

    pub fn remove_fixed_indices(&mut self) {
        let dom = &self.domains[0];
        self.integral_cols.retain(|&col| !dom.is_fixed(col));
        self.integer_cols.retain(|&col| !dom.is_fixed(col));
        self.implint_cols.retain(|&col| !dom.is_fixed(col));
        self.continuous_cols.retain(|&col| !dom.is_fixed(col));
    }
    pub fn init_with_tables(&mut self, ms: &HighsMipSolver, cliques: Option<&HighsCliqueTable>, implications: Option<&HighsImplications>) {
        self.progress.post_solve_stack.initialize_index_maps(ms.num_row(), ms.num_col());
        let opts = ms.options();
        self.progress.feastol = opts.mip_feasibility_tolerance;
        self.progress.epsilon = opts.small_matrix_value;
        if let Some(init) = cliques {
            self.cliquetable.build_from(ms.orig_model(), init);
        }
        self.cliquetable.set_min_entries_for_parallelism(if num_threads() > 1 {
            opts.mip_min_cliquetable_entries_for_parallelism
        } else {
            kHighsIInf
        });
        if let Some(init) = implications {
            self.implications.build_from(&self.domains[0], init);
        }
        self.heuristic_effort = opts.mip_heuristic_effort;
        self.detect_symmetries = opts.mip_detect_symmetry;

        self.firstlpsolobj = -kHighsInf;
        self.rootlpsolobj = -kHighsInf;
        self.analytic_center_computed = false;
        self.analytic_center_status = HighsModelStatus::kNotset;
        self.max_tree_size_log2 = 0;
        self.num_restarts = 0;
        self.num_restarts_root = 0;
        self.progress.num_improving_sols = 0;
        self.pruned_treeweight = HighsCDouble::from(0.0);
        self.avgrootlpiters = 0.0;
        self.progress.num_nodes = 0;
        self.num_nodes_before_run = 0;
        self.progress.num_leaves = 0;
        self.progress.num_leaves_before_run = 0;
        self.progress.total_repair_lp = 0;
        self.progress.total_repair_lp_feasible = 0;
        self.progress.total_repair_lp_iterations = 0;
        self.progress.total_lp_iterations = 0;
        self.heuristic_lp_iterations = 0;
        self.sepa_lp_iterations = 0;
        self.sb_lp_iterations = 0;
        self.total_lp_iterations_before_run = 0;
        self.heuristic_lp_iterations_before_run = 0;
        self.sepa_lp_iterations_before_run = 0;
        self.sb_lp_iterations_before_run = 0;
        self.progress.num_disp_lines = 0;
        self.num_clique_entries_after_presolve = 0;
        self.num_clique_entries_after_first_presolve = 0;
        self.cliques_extracted = false;
        self.row_matrix_set = false;
        self.progress.lower_bound = -kHighsInf;
        self.progress.upper_bound = kHighsInf;
        self.progress.upper_limit = opts.objective_bound;
        self.progress.optimality_limit = opts.objective_bound;
        self.worker_lp_iterations_stop.store(i64::MAX, Ordering::Relaxed);
        self.unbounded_node_found.store(false, Ordering::Relaxed);
        self.progress.primal_dual_integral.initialise();
        // The P-D integral is measured from the start of the MIP solver
        self.progress.primal_dual_integral.prev_time = ms.timer_.read(0);

        self.dispfreq = if opts.mip_report_level == 0 {
            0
        } else if opts.mip_report_level == 1 {
            2000
        } else {
            100
        };
    }
    fn basis_transfer(&mut self, model: &HighsLp, basis: Option<&HighsBasis>) {
        if let Some(rootbasis) = basis {
            let num_row = model.num_row_ as usize;
            let num_col = model.num_col_ as usize;
            self.firstrootbasis.col_status = vec![HighsBasisStatus::kNonbasic; num_col];
            self.firstrootbasis.row_status = vec![HighsBasisStatus::kNonbasic; num_row];
            self.firstrootbasis.valid = true;
            self.firstrootbasis.alien = true;
            self.firstrootbasis.useful = true;

            for i in self.progress.post_solve_stack.get_orig_rows() {
                let status = rootbasis.row_status[self.progress.post_solve_stack.get_orig_row_index(i) as usize];
                self.firstrootbasis.row_status[i as usize] = status;
            }

            for i in self.progress.post_solve_stack.get_orig_cols() {
                let status = rootbasis.col_status[self.progress.post_solve_stack.get_orig_col_index(i) as usize];
                self.firstrootbasis.col_status[i as usize] = status;
            }
        }
    }
    fn check_obj_integrality(&mut self, log: &crate::io::highs_io::HighsLogOptions) {
        self.progress.objective_function.check_integrality(self.progress.epsilon);
        if self.progress.objective_function.is_integral() && self.num_restarts == 0 {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("Objective function is integral with scale {}\n", fmt_g(self.progress.objective_function.integral_scale(), 0, 6)),
            );
        }
    }
    pub(super) fn setup_propagation_rows(&mut self, model: &HighsLp) {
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

        // compute the maximal absolute coefficients to filter propagation
        let nrow = model.num_row_;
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
    }
}

impl MipProgress {
    pub fn save_report_mip_solution(&mut self, ms: &HighsMipSolver, new_upper_limit: f64) {
        let non_improving = new_upper_limit >= self.upper_limit;
        if ms.submip {
            return;
        }
        if non_improving {
            return;
        }

        if let Some(mut cb) = ms.callback.event(kCallbackMipImprovingSolution) {
            cb.data_out.mip_solution = ms.original_solution.read().unwrap().values.clone();
            let interrupt =
                self.interrupt_from_callback_with_data(ms, &mut cb, kCallbackMipImprovingSolution, ms.solution_objective(), "Improving solution");
            debug_assert!(!interrupt);
        }

        if ms.options().mip_improving_solution_save {
            let mut record = HighsObjectiveSolution::default();
            record.objective = ms.solution_objective();
            record.col_value = ms.original_solution.read().unwrap().values.clone();
            ms.saved_objective_and_solution_.write().unwrap().push(record);
        }
        if let Some(mut file) = ms.improving_solution_file_.as_ref() {
            let lp = ms.orig_model();
            let options = ms.options();
            let mut output = HighsOutput::File(&mut file);
            let mut print = |s: &str| highs_fprintf_string(Some(&mut output), &options.log_options, s);
            let objective = highs_double_to_string(lp.objective_value(&ms.original_solution.read().unwrap().values), kHighsSolutionValueToStringTolerance);
            print(&format!("Objective {objective}\n"));
            write_primal_solution(print, lp, &ms.original_solution.read().unwrap().values, options.mip_improving_solution_report_sparse, false);
        }
    }
}

impl HighsMipSolverData {
    pub fn check_add_solution(&mut self, ms: &HighsMipSolver, from_cleanup_solve: bool) {
        // Run when (re-)starting the MIP solver, or in cleanupSolve
        //
        // The call in cleanupSolve is for cases such as #3118(a) when the
        // MIP is found infeasible in presolve, but a start solution is
        // feasible within the tolerances. Hence the solution in the reduced
        // space cannot be expected to be feasible. Indeed, in #3118 the MIP
        // after presolve is trivially infeasible.
        if ms.solution_objective() == kHighsInf {
            return;
        }
        // Assigning new incumbent
        self.progress.incumbent = self.progress.post_solve_stack.get_reduced_primal_solution(&ms.original_solution.read().unwrap().values);
        let reduced = self.progress.post_solve_stack.num_reductions() > 0;
        // Determine the corresponding objective used by the MIP solver in
        // the reduced space - being the objective for the reduced problem
        // scaled by the sense (since the MIP solver only minimizes) less
        // the offset for the reduced problem - which can be deduced from
        // the objective for the problem in the original space
        let mut solobj = ms.solution_objective() * (ms.orig_model().sense_ as i32 as f64) - ms.model().offset_;
        let tol = ms.options().mip_feasibility_tolerance;
        let saved_solution_feasible = ms.original_solution.read().unwrap().feasible(tol);
        if self.num_restarts == 0 && !from_cleanup_solve {
            let log = ms.options().log_options.clone();
            let compare_solution_and_objective = |s0: &[f64], v0: f64, s1: &[f64], v1: f64| {
                let num_col = s0.len();
                let num_col1 = s1.len();
                if num_col1 != num_col {
                    println!("\nERROR: compareSolutionAndObjective: s0 and s1 have sizes {} and {}", num_col, num_col1);
                    debug_assert!(num_col1 == num_col);
                }
                let mut num_differences: HighsInt = 0;
                let mut max_difference = 0.0;
                let mut sum_differences = 0.0;
                const MAX_LOGGED_DIFFERENCES: HighsInt = 3;
                let mut logged_header = false;

                let log_header = |logged_header: &mut bool| {
                    highs_log_user(
                        &log,
                        HighsLogType::kInfo,
                        "MIP start solution and its postsolved reduced space image differ\n   Col   start solution   postsolved image       |diff|\n",
                    );
                    *logged_header = true;
                };

                let abs_difference = (v0 - v1).abs();
                let rel_difference = abs_difference / (1.0 + 0.5 * (v0.abs() + v1.abs()));
                if rel_difference > 1e-6 {
                    log_header(&mut logged_header);
                    highs_log_user(
                        &log,
                        HighsLogType::kInfo,
                        &format!("   Obj     {}       {}     {}\n", fmt_g(v0, 12, 6), fmt_g(v1, 12, 6), fmt_g(abs_difference, 8, 2)),
                    );
                }
                for i_col in 0..num_col {
                    let abs_difference = (s0[i_col] - s1[i_col]).abs();
                    let rel_difference = abs_difference / (1.0 + 0.5 * (s0[i_col].abs() + s1[i_col].abs()));
                    if rel_difference > 1e-6 {
                        num_differences += 1;
                        max_difference = dmax(abs_difference, max_difference);
                        sum_differences += abs_difference;
                        if !logged_header {
                            log_header(&mut logged_header);
                        }
                        if num_differences <= MAX_LOGGED_DIFFERENCES {
                            highs_log_user(
                                &log,
                                HighsLogType::kInfo,
                                &format!(
                                    "   {:>3}     {}       {}     {}\n",
                                    i_col,
                                    fmt_g(s0[i_col], 12, 6),
                                    fmt_g(s1[i_col], 12, 6),
                                    fmt_g(abs_difference, 8, 2)
                                ),
                            );
                        }
                    }
                }
                let num_unlogged_differences = num_differences - MAX_LOGGED_DIFFERENCES;
                if num_unlogged_differences > 0 {
                    highs_log_user(
                        &log,
                        HighsLogType::kInfo,
                        &format!(
                            "   Further {} unlogged difference{}\n",
                            num_unlogged_differences,
                            highs_int_to_plural(num_unlogged_differences, false)
                        ),
                    );
                }
                highs_log_user(
                    &log,
                    HighsLogType::kInfo,
                    &format!(
                        "   Num / max / sum differences of {} / {} / {}\n",
                        num_differences,
                        fmt_g(max_difference, 0, 4),
                        fmt_g(sum_differences, 0, 4)
                    ),
                );
            };

            if !saved_solution_feasible {
                // The current MIP solution should be feasible in the original
                // space, since it's already been tested
                let (objective, violation) = {
                    let original = ms.original_solution.read().unwrap();
                    (original.objective, original.violation)
                };
                highs_log_user(
                    &log,
                    HighsLogType::kError,
                    &format!(
                        "MIP start solution is not feasible: objective value is {} with violations: variable bound = {}; constraint bound = {}; integrality = {}\n",
                        fmt_g(objective, 0, 6),
                        fmt_g(violation.bound_violation, 0, 4),
                        fmt_g(violation.row_violation, 0, 4),
                        fmt_g(violation.integrality_violation, 0, 4)
                    ),
                );
                // Reset the solution objecive and clear the saved solution
                *ms.original_solution.write().unwrap() = OriginalSolution { objective: kHighsInf, ..Default::default() };
                // The following values should not yet have been changed from
                // their values corresponding to no start solution
                debug_assert!(self.progress.lower_bound == -kHighsInf);
                debug_assert!(self.progress.upper_bound == kHighsInf);
                debug_assert!(self.progress.upper_limit == kHighsInf);
                debug_assert!(self.progress.optimality_limit == kHighsInf);
                return;
            }
            let incumbent = self.progress.incumbent.clone();
            let reduced_solution_feasible = self.feasible_objective(ms, &incumbent).is_some();
            if reduced_solution_feasible {
                // Since the supplied solution (mipsolver.solution_) may not
                // correspond to postsolve applied to incumbent (#3510),
                // determine the solution in the original space that is
                // postsolve applied to incumbent - checking its feasibility
                // (and possibly solving a "repair LP" to try to achieve
                // feasibility, as in transformNewIntegerFeasibleSolution)
                let mut mipsolver_reduced_objective_value = 0.0;
                let mut original_space_objective_value = 0.0;
                let mut original_space_solution = HighsSolution::default();
                let mut original_space_violation = MipViolation::default();
                if self.progress.feasible_in_original_space(ms,
                    &incumbent,
                    &mut mipsolver_reduced_objective_value,
                    &mut original_space_solution,
                    &mut original_space_objective_value,
                    &mut original_space_violation,
                ) {
                    // The solution in the original space is feasible so, if it's
                    // an improvement on the start solution (as it may well be
                    // since some column values in the start solution that
                    // contradict presolve fixings will have been ``corrected'')
                    // it and its objective value replace the solution objecive
                    // and saved solution, as required to fix #3634
                    //
                    // Record the previous saved objective to check for changes
                    let previous_mipsolver_solution_objective = ms.solution_objective();
                    let new_solution_better = if ms.model().sense_ == ObjSense::kMinimize {
                        original_space_objective_value < ms.solution_objective()
                    } else {
                        original_space_objective_value > ms.solution_objective()
                    };
                    if new_solution_better {
                        // This should only happen if the problem is reduced by
                        // presolve
                        debug_assert!(reduced);
                        // Update the saved objective and solution
                        let previous = ms.original_solution.read().unwrap();
                        compare_solution_and_objective(
                            &previous.values,
                            previous.objective,
                            &original_space_solution.col_value,
                            original_space_objective_value,
                        );
                        drop(previous);
                        *ms.original_solution.write().unwrap() = OriginalSolution {
                            values: original_space_solution.col_value.clone(), objective: original_space_objective_value, violation: original_space_violation,
                        };
                        // The objective used by the MIP solver in the reduced
                        // space may have changed
                        solobj = mipsolver_reduced_objective_value;
                        highs_log_user(
                            &log,
                            HighsLogType::kInfo,
                            &format!(
                                "MIP start solution is has objective value {} in the original space, but {} in the reduced space\n",
                                fmt_g(previous_mipsolver_solution_objective, 0, 6),
                                fmt_g(ms.solution_objective(), 0, 6)
                            ),
                        );
                    }
                }
            }
        }
        if !saved_solution_feasible {
            return;
        }
        if solobj < self.progress.upper_bound {
            let prev_upper_bound = self.progress.upper_bound;

            self.progress.upper_bound = solobj;

            let bound_change = self.progress.upper_bound != prev_upper_bound;
            if !ms.submip && bound_change {
                self.progress.update_primal_dual_integral(ms, self.progress.lower_bound, self.progress.lower_bound, prev_upper_bound, self.progress.upper_bound, true, true);
            }

            let new_upper_limit = self.progress.compute_new_upper_limit(ms, solobj, 0.0, 0.0);

            self.progress.save_report_mip_solution(ms, new_upper_limit);
            if new_upper_limit < self.progress.upper_limit {
                self.progress.upper_limit = new_upper_limit;
                self.progress.optimality_limit = self.progress.compute_new_upper_limit(ms, solobj, ms.options().mip_abs_gap, ms.options().mip_rel_gap);
                self.nodequeue.set_optimality_limit(self.progress.optimality_limit);
            }
        }
        if !ms.submip {
            if let Some(mut cb) = ms.callback.event(kCallbackMipSolution) {
                cb.data_out.mip_solution = ms.original_solution.read().unwrap().values.clone();
                let interrupt = self.progress.interrupt_from_callback_with_data(ms, &mut cb, kCallbackMipSolution, ms.solution_objective(), "Feasible solution");
                debug_assert!(!interrupt);
            }
        }
    }
    pub(super) fn run_setup(&mut self, ms: &mut HighsMipSolver, root_basis: Option<&HighsBasis>) {
        let model = ms.model();

        // Indicate that the first LP has not been solved
        self.lps[0].set_solved_first_lp(false);

        self.progress.last_disptime = -kHighsInf;
        self.progress.disptime = 0.0;

        // Transform the reference of the objective limit and lower/upper
        // bounds from the original model to the current model, undoing the
        // transformation done before restart so that the offset change due
        // to presolve is incorporated. Bound changes are transitory, so no
        // real gap change, and no update to P-D integral is necessary
        self.progress.upper_limit -= model.offset_;
        self.progress.optimality_limit -= model.offset_;

        self.progress.lower_bound -= model.offset_;
        self.progress.upper_bound -= model.offset_;

        // If there is a start solution, checkAddSolution() determines
        // whether it yields an incumbent, requiring a check that it
        // corresponds to a feasible solution in the reduced space. This
        // requires a call to checkSolution, which generally uses the
        // row-wise copy of the matrix (why?) so set it up here, rather than
        // before (re-)initializing number of uplocks and downlocks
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
        self.row_matrix_set = true;
        self.check_add_solution(ms, false);

        if ms.num_col() == 0 {
            self.add_incumbent(ms, &[], 0.0, kSolutionSourceEmptyMip, true, false);
        }

        self.redcostfixing = HighsRedcostFixing::default();
        *self.pseudocosts[0] = *crate::mip::highs_mip_solver::new_pseudocost(ms, &self.progress.post_solve_stack);
        self.nodequeue.set_num_col(ms.num_col());
        self.nodequeue.set_optimality_limit(self.progress.optimality_limit);

        self.continuous_cols.clear();
        self.integer_cols.clear();
        self.implint_cols.clear();
        self.integral_cols.clear();

        // (re-)initialize number of uplocks and downlocks
        let ncol = model.num_col_ as usize;
        self.uplocks = vec![0; ncol];
        self.downlocks = vec![0; ncol];
        for i in 0..ncol {
            let start = model.a_matrix_.start_[i];
            let end = model.a_matrix_.start_[i + 1];
            for j in start..end {
                let j = j as usize;
                let row = model.a_matrix_.index_[j] as usize;
                if model.row_lower_[row] != -kHighsInf {
                    if model.a_matrix_.value_[j] < 0.0 {
                        self.uplocks[i] += 1;
                    } else {
                        self.downlocks[i] += 1;
                    }
                }
                if model.row_upper_[row] != kHighsInf {
                    if model.a_matrix_.value_[j] < 0.0 {
                        self.downlocks[i] += 1;
                    } else {
                        self.uplocks[i] += 1;
                    }
                }
            }
        }

        self.rowintegral.resize(ms.num_row() as usize, 0);

        // compute the maximal absolute coefficients to filter propagation
        self.max_abs_row_coef.resize(ms.num_row() as usize, 0.0);
        for i in 0..ms.num_row() as usize {
            let mut maxabsval = 0.0f64;

            let start = self.ar_start_[i];
            let end = self.ar_start_[i + 1];
            let mut integral = true;
            for j in start..end {
                let j = j as usize;
                integral = integral
                    && ms.is_col_integral(self.ar_index_[j])
                    && fractionality(self.ar_value_[j], None) <= self.progress.epsilon;

                let a = self.ar_value_[j].abs();
                if maxabsval < a {
                    maxabsval = a;
                }
            }

            if integral {
                let model = ms.model_mut();
                if model.row_lower_[i] != -kHighsInf {
                    model.row_lower_[i] = (model.row_lower_[i] - self.progress.feastol).ceil();
                }

                if model.row_upper_[i] != kHighsInf {
                    model.row_upper_[i] = (model.row_upper_[i] + self.progress.feastol).floor();
                }
            }

            self.rowintegral[i] = integral as u8;
            self.max_abs_row_coef[i] = maxabsval;
        }

        // compute row activities and propagate all rows once
        let model = ms.model();
        self.progress.objective_function.setup_clique_partition(&model.col_cost_, &mut self.cliquetable);
        self.domains[0].setup_propagation(ms, &self.ar_start_, &self.ar_index_, &self.ar_value_, Some(&self.progress.objective_function));
        self.propagate_global();
        if self.domains[0].infeasible() {
            ms.modelstatus_.set(HighsModelStatus::kInfeasible);

            self.progress.update_lower_bound(ms, kHighsInf, true, true);

            self.pruned_treeweight = HighsCDouble::from(1.0);
            return;
        }

        if model.num_col_ == 0 {
            ms.modelstatus_.set(HighsModelStatus::kOptimal);
            return;
        }

        if self.check_limits(ms, 0) {
            return;
        }
        // extract cliques if they have not been extracted before

        let changed = self.domains[0].get_changed_cols().clone();
        for col in changed {
            self.cleanup_varbounds(col);
        }
        self.domains[0].clear_changed_cols();

        self.lps[0].get_lp_solver_mut().set_option_value("presolve", kHighsOffString);

        self.check_obj_integrality(&ms.options().log_options);
        self.rootlpsol.clear();
        self.firstlpsol.clear();
        let mut num_binary: HighsInt = 0;
        let mut num_domain_fixed: HighsInt = 0;
        self.max_tree_size_log2 = 0;
        for i in 0..ms.num_col() {
            let iu = i as usize;
            match ms.variable_type(i) {
                HighsVarType::kContinuous => {
                    if self.domains[0].is_fixed(i) {
                        num_domain_fixed += 1;
                        continue;
                    }
                    self.continuous_cols.push(i);
                }
                HighsVarType::kImplicitInteger => {
                    if self.domains[0].is_fixed(i) {
                        num_domain_fixed += 1;
                        continue;
                    }
                    self.implint_cols.push(i);
                    self.integral_cols.push(i);
                }
                HighsVarType::kInteger => {
                    if self.domains[0].is_fixed(i) {
                        num_domain_fixed += 1;
                        if fractionality(self.domains[0].col_lower_[iu], None) > self.progress.feastol {
                            // integer variable is fixed to a fractional value ->
                            // infeasible
                            ms.modelstatus_.set(HighsModelStatus::kInfeasible);

                            self.progress.update_lower_bound(ms, kHighsInf, true, true);

                            self.pruned_treeweight = HighsCDouble::from(1.0);
                            return;
                        }
                        continue;
                    }
                    self.integer_cols.push(i);
                    self.integral_cols.push(i);
                    self.max_tree_size_log2 += dmin(1024.0, 1.0 + model.col_upper_[iu] - model.col_lower_[iu]).log2().ceil() as HighsInt;
                    num_binary += ((model.col_lower_[iu] == 0.0) as HighsInt) & ((model.col_upper_[iu] == 1.0) as HighsInt);
                }
                HighsVarType::kSemiContinuous | HighsVarType::kSemiInteger => {
                    highs_log_user(
                        &ms.options().log_options,
                        HighsLogType::kError,
                        "Semicontinuous or semiinteger variables should have been reformulated away before HighsMipSolverData::runSetup() is called.",
                    );
                    panic!("Unexpected variable type");
                }
            }
        }

        self.basis_transfer(model, root_basis);

        self.numintegercols = self.integer_cols.len() as HighsInt;
        self.detect_symmetries = self.detect_symmetries && num_binary > 0;
        self.num_clique_entries_after_presolve = self.cliquetable.get_num_entries();
        let num_col = ms.num_col();
        let num_general_integer = self.numintegercols - num_binary;
        let num_implied_integer = self.implint_cols.len() as HighsInt;
        let num_continuous = self.continuous_cols.len() as HighsInt;
        debug_assert!(num_col == num_continuous + num_binary + num_general_integer + num_implied_integer + num_domain_fixed);
        let s = |n: HighsInt| if n == 1 { "" } else { "s" };
        if self.num_restarts == 0 {
            self.num_clique_entries_after_first_presolve = self.cliquetable.get_num_entries();
            // available_core_count() is slow: skip it when nothing is logged
            let available_cores: HighsInt = if ms.options().output_flag { available_core_count() as HighsInt } else { 0 };
            let logical = std::thread::available_parallelism().map_or(0, |n| n.get()) as HighsInt;
            highs_log_user(
                &ms.options().log_options,
                HighsLogType::kInfo,
                &format!(
                    "\nSolving MIP model with:\n   {} row{}\n   {} col{} ({} binary, {} integer, {} implied int., {} continuous, {} domain fixed)\n   {} nonzero{}\n   Thread count: {} available cores, {} logical processors, using up to {} workers across {} threads.\n",
                    ms.num_row(),
                    s(ms.num_row()),
                    num_col,
                    s(num_col),
                    num_binary,
                    num_general_integer,
                    num_implied_integer,
                    num_continuous,
                    num_domain_fixed,
                    ms.num_nonzero(),
                    s(ms.num_nonzero()),
                    available_cores,
                    logical,
                    ms.get_max_num_workers(),
                    num_threads()
                ),
            );
        } else {
            highs_log_user(
                &ms.options().log_options,
                HighsLogType::kInfo,
                &format!(
                    "Model after restart has {} row{}, {} col{} ({} bin., {} int., {} impl., {} cont., {} dom.fix.), and {} nonzero{}\n",
                    ms.num_row(),
                    s(ms.num_row()),
                    num_col,
                    s(num_col),
                    num_binary,
                    num_general_integer,
                    num_implied_integer,
                    num_continuous,
                    num_domain_fixed,
                    ms.num_nonzero(),
                    s(ms.num_nonzero())
                ),
            );
        }

        self.heuristics.setup_int_cols(&self.integer_cols, &self.uplocks, &self.downlocks, &self.cliquetable, self.progress.feastol);

        if self.progress.upper_limit == kHighsInf {
            self.analytic_center_computed = false;
        }
        self.analytic_center_status = HighsModelStatus::kNotset;
        self.analytic_center.clear();

        self.symmetries.clear();

        if self.num_restarts != 0 {
            highs_log_user(&ms.options().log_options, HighsLogType::kInfo, "\n");
        }
    }
}

impl MipProgress {
    pub fn feasible_in_original_space(
        &mut self, ms: &HighsMipSolver,
        reduced_col_value: &[f64],
        mipsolver_reduced_objective_value: &mut f64,
        original_space_solution: &mut HighsSolution,
        original_space_objective_value: &mut f64,
        original_space_violation: &mut MipViolation,
    ) -> bool {
        original_space_solution.col_value = reduced_col_value.to_vec();
        original_space_solution.value_valid = true;
        // Perform primal postsolve to get the original column values
        let report_col: HighsInt = -kHighsIInf;
        self.report_original_presolved_col(ms, report_col, reduced_col_value);
        self.post_solve_stack.undo_primal(ms.options(), original_space_solution, report_col, false);
        // Determine the row values, as they aren't computed in primal
        // postsolve
        let orig = ms.orig_model();
        let _return_status = calculate_row_values_quad_solution(orig, original_space_solution, -1);
        let mut allow_try_again = true;
        let mut original_space_quad_objective_value;
        let mut feasible;
        loop {
            // compute the objective value in the original space
            original_space_quad_objective_value = HighsCDouble::from(0.0);
            feasible = ms.solution_feasible(
                orig,
                &original_space_solution.col_value,
                Some(&original_space_solution.row_value),
                original_space_violation,
                &mut original_space_quad_objective_value,
            );
            *original_space_objective_value = f64::from(original_space_quad_objective_value);
            if !feasible && allow_try_again {
                let mut fixed_model = orig.clone();
                fixed_model.integrality_.clear();
                for i in 0..orig.num_col_ as usize {
                    if orig.integrality_[i] == HighsVarType::kInteger {
                        let solval = original_space_solution.col_value[i].round();
                        fixed_model.col_lower_[i] = dmax(fixed_model.col_lower_[i], solval);
                        fixed_model.col_upper_[i] = dmin(fixed_model.col_upper_[i], solval);
                    }
                }
                self.total_repair_lp += 1;
                let opts = ms.options();
                let time_available = dmax(opts.time_limit - ms.timer_.read(0), 0.1);
                // Highs instantiation
                let mut tmp_solver = Highs::new();
                tmp_solver.set_option_value("output_flag", false);
                tmp_solver.set_option_value("time_limit", time_available);
                // Set primal feasibility tolerance for LP solves according to
                // mip_feasibility_tolerance. Interestingly, dual feasibility
                // tolerance not set to smaller tolerance as in
                // HighsLpRelaxationconstructor.
                tmp_solver.set_option_value("primal_feasibility_tolerance", opts.mip_feasibility_tolerance);
                // check if only root presolve is allowed
                let use_presolve = !opts.mip_root_presolve_only;
                let presolve = if use_presolve { kHighsChooseString } else { kHighsOffString };
                tmp_solver.set_option_value("presolve", presolve);
                tmp_solver.pass_model(fixed_model);
                // Until a good decision can be made on whether to use simplex,
                // HiPO or IPX to solve an LP without a basis, use simplex
                tmp_solver.set_option_value("solver", kSimplexString);
                tmp_solver.optimize_lp_with_profile(&mut ms.profiling().expect("MIP profile"));
                if use_presolve && *tmp_solver.get_model_status() == HighsModelStatus::kSolveError {
                    tmp_solver.set_option_value("presolve", kHighsOffString);
                    tmp_solver.optimize_lp_with_profile(&mut ms.profiling().expect("MIP profile"));
                }
                self.total_repair_lp_iterations += tmp_solver.get_info().simplex_iteration_count as i64;
                if tmp_solver.get_info().primal_solution_status == kSolutionStatusFeasible {
                    self.total_repair_lp_feasible += 1;
                    *original_space_solution = tmp_solver.get_solution().clone();
                    let HighsSolution { col_value, row_value, .. } = original_space_solution;
                    calculate_row_values_quad(orig, col_value, row_value, -1);
                    allow_try_again = false;
                    continue;
                }
            }
            break;
        }
        // Determine the objective used by the MIP solver in the reduced
        // space - being the objective for the reduced problem scaled by the
        // sense (since the MIP solver only minimizes) less the offset for
        // the reduced problem
        *mipsolver_reduced_objective_value =
            f64::from(original_space_quad_objective_value * (orig.sense_ as HighsInt as f64) - ms.model().offset_);

        feasible
    }
    pub fn transform_new_integer_feasible_solution(&mut self, ms: &HighsMipSolver, sol: &[f64], possibly_store_as_new_incumbent: bool) -> f64 {
        let mut original_space_objective_value = 0.0;
        let mut original_space_violation = MipViolation::default();
        let mut solution = HighsSolution::default();
        let mut mipsolver_reduced_objective_value = 0.0;
        let feasible = self.feasible_in_original_space(ms,
            sol,
            &mut mipsolver_reduced_objective_value,
            &mut solution,
            &mut original_space_objective_value,
            &mut original_space_violation,
        );
        if !ms.submip && feasible {
            if let Some(mut cb) = ms.callback.event(kCallbackMipSolution) {
                cb.data_out.mip_solution = solution.col_value.clone();
                let interrupt =
                    self.interrupt_from_callback_with_data(ms, &mut cb, kCallbackMipSolution, original_space_objective_value, "Feasible solution");
                debug_assert!(!interrupt);
            }
        }

        // Catch the case where the repaired solution now has worse
        // objective (as used by the MIP solver in the reduced space) than
        // the current stored solution
        if mipsolver_reduced_objective_value >= self.upper_bound && !sol.is_empty() {
            return mipsolver_reduced_objective_value;
        }

        if possibly_store_as_new_incumbent {
            if !feasible {
                original_space_violation.log(&ms.options().log_options, original_space_objective_value, "Solution");
            }
            let mut incumbent = ms.original_solution.write().unwrap();
            if feasible || !incumbent.feasible(ms.options().mip_feasibility_tolerance) {
                *incumbent = OriginalSolution { values: solution.col_value, objective: original_space_objective_value, violation: original_space_violation };
            }
            if !feasible {
                return kHighsInf;
            }
        }

        // Return the objective used by the MIP solver in the reduced space
        // - being the objective for the reduced problem scaled by the sense
        // (since the MIP solver only minimizes) less the offset for the
        // reduced problem
        mipsolver_reduced_objective_value
    }
}

impl HighsMipSolverData {
    pub fn percentage_inactive_integers(&self) -> f64 {
        100.0
            * (1.0
                - (self.integer_cols.len().wrapping_sub(self.cliquetable.get_substitutions().len())) as f64
                    / self.numintegercols as f64)
    }
    pub fn perform_restart(&mut self, ms: &mut HighsMipSolver) {
        let mut root_basis = HighsBasis::default();
        let pscostinit = HighsPseudocostInitialization::new_postsolve(
            &self.pseudocosts[0],
            ms.options().mip_pscost_minreliable,
            &self.progress.post_solve_stack,
        );

        ms.pscostinit = Some(pscostinit);
        self.num_restarts += 1;
        self.progress.num_leaves_before_run = self.progress.num_leaves;
        self.num_nodes_before_run = self.progress.num_nodes;
        self.total_lp_iterations_before_run = self.progress.total_lp_iterations;
        self.heuristic_lp_iterations_before_run = self.heuristic_lp_iterations;
        self.sepa_lp_iterations_before_run = self.sepa_lp_iterations;
        self.sb_lp_iterations_before_run = self.sb_lp_iterations;
        let num_lp_rows = self.lps[0].get_lp().num_row_;
        let num_model_rows = ms.num_row();
        let num_cuts = num_lp_rows - num_model_rows;
        self.progress.post_solve_stack.append_cuts_to_model(num_cuts);
        let model = ms.model_mut();
        let integrality = std::mem::take(&mut model.integrality_);
        let offset = model.offset_;
        model.clone_from(self.lps[0].get_lp());
        model.offset_ = offset;
        model.integrality_ = integrality;

        let basis = &self.firstrootbasis;
        if basis.valid {
            // if we have a basis after solving the root LP, we expand it to the
            // original space so that it can be used for constructing a starting
            // basis for the presolved model after the restart
            root_basis.col_status.resize(self.progress.post_solve_stack.get_next_col_index() as usize, HighsBasisStatus::default());
            root_basis.row_status.resize(self.progress.post_solve_stack.get_next_row_index() as usize, HighsBasisStatus::kBasic);
            root_basis.valid = true;
            root_basis.useful = true;

            for i in 0..basis.col_status.len() {
                root_basis.col_status[self.progress.post_solve_stack.get_orig_col_index(i as HighsInt) as usize] = basis.col_status[i];
            }

            for i in 0..basis.row_status.len() {
                root_basis.row_status[self.progress.post_solve_stack.get_orig_row_index(i as HighsInt) as usize] = basis.row_status[i];
            }
        }

        // Transform the reference of the objective limit and lower/upper
        // bounds to the original model, since offset will generally change
        // in presolve. Bound changes are transitory, so no real gap change,
        // and no update to P-D integral is necessary
        let model_offset = ms.model().offset_;
        self.progress.upper_limit += model_offset;
        self.progress.optimality_limit += model_offset;

        self.progress.upper_bound += model_offset;
        self.progress.lower_bound += model_offset;

        // remove the current incumbent. Any incumbent is already transformed
        // into the original space and kept there
        self.progress.incumbent.clear();
        self.pruned_treeweight = HighsCDouble::from(0.0);
        self.nodequeue.clear();
        self.global_orbits = None;

        // Need to be able to set presolve reduction limit separately when
        // restarting - so that bugs in presolve restart can be investigated
        // independently (see #1553)
        //
        // However, when restarting, presolve is (naturally) applied to the
        // presolved problem, so have to control the number of _further_
        // presolve reductions
        //
        // The number of further presolve reductions must be positive,
        // otherwise the MIP solver cycles, hence
        // restart_presolve_reduction_limit cannot be zero
        let num_reductions = self.progress.post_solve_stack.num_reductions() as HighsInt;
        let restart_presolve_reduction_limit = ms.options().restart_presolve_reduction_limit;
        debug_assert!(restart_presolve_reduction_limit != 0);
        let further_presolve_reduction_limit =
            if restart_presolve_reduction_limit >= 0 { num_reductions + restart_presolve_reduction_limit } else { -1 };
        ms.presolve_with_data(Some(self), further_presolve_reduction_limit);

        if ms.modelstatus_.get() != HighsModelStatus::kNotset {
            // transform the objective limit to the current model
            let model_offset = ms.model().offset_;
            self.progress.upper_limit -= model_offset;
            self.progress.optimality_limit -= model_offset;

            if ms.modelstatus_.get() == HighsModelStatus::kOptimal {
                self.progress.upper_bound = 0.0;
                self.progress.transform_new_integer_feasible_solution(ms, &[], true);
            } else {
                self.progress.upper_bound -= model_offset;
            }

            // lower_bound still relates to the original model, and the offset
            // is never applied, since MIP solving is complete, and
            // lower_bound is set to upper_bound, so apply the offset now, so
            // that housekeeping in updatePrimalDualIntegral is correct
            self.progress.lower_bound -= model_offset;

            // There must be a gap change, since it's now zero, so always call
            // updatePrimalDualIntegral (unless solving a sub-MIP)
            //
            // Surely there must be a lower bound change
            let not_optimal = ms.modelstatus_.get() != HighsModelStatus::kOptimal;
            self.progress.update_lower_bound(ms, self.progress.upper_bound, true, not_optimal);
            if ms.solution_objective() != kHighsInf && ms.modelstatus_.get() == HighsModelStatus::kInfeasible {
                ms.modelstatus_.set(HighsModelStatus::kOptimal);
            }
            ms.pscostinit = None;
            return;
        }
        // Bounds are currently in the original space since presolve will have
        // changed offset_
        self.run_setup(ms, root_basis.valid.then_some(&root_basis));
        ms.pscostinit = None;
        if ms.terminate() {
            return;
        }

        self.progress.post_solve_stack.remove_cuts_from_model(num_cuts);

        if !self.workers.is_empty() {
            let (ub, ul, ol) = (self.progress.upper_bound, self.progress.upper_limit, self.progress.optimality_limit);
            let w = &mut self.workers[0];
            w.upper_bound = ub;
            w.upper_limit = ul;
            w.optimality_limit = ol;
        }
    }

    pub(super) fn search_inputs(&self) -> SearchInputs<'_> {
        search_inputs!(self, self.parallel_lock_active())
    }

    pub(super) fn feasible_objective(&self, ms: &HighsMipSolver, solution: &[f64]) -> Option<f64> {
        let inputs = self.search_inputs();
        inputs.feasible_objective(MipView::Serial(ms, &inputs), solution)
    }
}

impl SearchInputs<'_> {
    pub fn get_infeasible_rows(&self, model: &HighsLp, solution: &[f64]) -> Vec<(HighsInt, HighsInt, f64)> {
        let mut infeasible_rows = Vec::new();
        for i in 0..model.num_row_ {
            let (indices, values) = self.get_row(i);
            let mut row_activity_quad = HighsCDouble::from(0.0);
            for (&col, &value) in indices.iter().zip(values) {
                row_activity_quad += HighsCDouble::from(solution[col as usize]) * value;
            }

            let row_activity = f64::from(row_activity_quad);
            let upper = model.row_upper_[i as usize];
            let lower = model.row_lower_[i as usize];
            if row_activity > upper + self.progress.feastol {
                let difference = (row_activity - upper).abs();
                infeasible_rows.push((i, 1, difference));
            }
            if row_activity < lower - self.progress.feastol {
                let difference = (lower - row_activity).abs();
                infeasible_rows.push((i, -1, difference));
            }
        }
        infeasible_rows
    }

    pub(super) fn feasible_objective(&self, ms: MipView<'_>, solution: &[f64]) -> Option<f64> {
        if solution.len() as HighsInt != ms.num_col() {
            return None;
        }

        let mut obj = HighsCDouble::from(0.0);
        let model = ms.model();

        for i in 0..ms.num_col() {
            let iu = i as usize;
            if solution[iu] < model.col_lower_[iu] - self.progress.feastol {
                return None;
            }
            if solution[iu] > model.col_upper_[iu] + self.progress.feastol {
                return None;
            }
            if ms.is_col_integer(i) && fractionality(solution[iu], None) > self.progress.feastol {
                return None;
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

            if rowactivity > ms.row_upper(i) + self.progress.feastol {
                return None;
            }
            if rowactivity < ms.row_lower(i) - self.progress.feastol {
                return None;
            }
        }

        Some(f64::from(obj))
    }
}

impl HighsMipSolverData {
    pub fn root_separation_round(&mut self, ms: &mut HighsMipSolver, sepa: &mut HighsSeparation, ncuts: &mut HighsInt, status: &mut LpStatus) -> bool {
        let before = self.get_lp().get_num_lp_iterations();
        let (mut round, worker, _) = SeparationRound::serial(ms, self, true);
        *ncuts = round.separation_round(RoundSolver::Serial(ms), sepa, None, worker, status);
        let iters = self.get_lp().get_num_lp_iterations() - before;
        self.avgrootlpiters = self.get_lp().get_avg_solve_iters();
        self.progress.total_lp_iterations += iters;
        self.sepa_lp_iterations += iters;

        // As in C++, an LP error in the round does not stop the root:
        // evaluate_root_lp resolves the LP if the domain changed and stops
        // only on a limit
        *status = self.evaluate_root_lp(ms);
        if Self::root_stopped(ms, *status) { return true; }

        if ms.submip || self.progress.incumbent.is_empty() {
            let (heuristics, lp, mut active) = self.root_heuristics(ms);
            let solvals = &lp.get_solution().col_value;
            heuristics.randomized_rounding(&mut active, solvals);
            if ms.options().mip_heuristic_run_shifting {
                heuristics.shifting(&mut active, lp, solvals);
            }
            HighsPrimalHeuristics::merge_statistics(ms, self, 0);
            *status = self.evaluate_root_lp(ms);
            if Self::root_stopped(ms, *status) { return true; }
        }
        false
    }

    fn prune_root(&mut self) {
        self.pruned_treeweight = 1.0.into();
        self.progress.num_nodes += 1;
        self.progress.num_leaves += 1;
    }

    pub fn evaluate_root_lp(&mut self, ms: &HighsMipSolver) -> LpStatus {
        loop {
            self.propagate_global();
            if let Some(orbits) = &self.global_orbits {
                if !self.domains[0].infeasible() {
                    let ctx = self.implications.state(self.progress.upper_limit, self.parallel_lock_active()).with_cliques(&self.cliquetable);
                    orbits.orbital_fixing(ctx, &self.symmetries, &mut self.domains[0]);
                }
            }
            if self.get_domain().infeasible() {
                self.progress.update_lower_bound(ms, kHighsInf.min(self.progress.upper_bound), true, true);
                self.prune_root();
                return LpStatus::kInfeasible;
            }

            let bounds_changed = !self.get_domain().get_changed_cols().is_empty();
            if bounds_changed {
                self.remove_fixed_indices();
                self.lps[0].flush_domain(&mut self.domains[0], true);
            }
            let solved = bounds_changed || *self.get_lp().get_lp_solver().get_model_status() == HighsModelStatus::kNotset;
            let status = if solved {
                let before = self.get_lp().get_num_lp_iterations();
                let result = self.lps[0].resolve_lp(
                    MipView::Serial(ms, &search_inputs!(self, false)), &self.cutpools[0],
                    LpDomain::Root(&mut self.domains[0]), self.progress.upper_limit,
                );
                if let Some((inds, vals, rhs)) = result.proof {
                    let mut updates = CliqueUpdates {
                        parallel: false,
                        upper_limit: self.progress.upper_limit,
                        debug_solution: &self.debug_solution,
                        nodequeue: &mut self.nodequeue,
                        pruned_treeweight: &mut self.pruned_treeweight,
                    };
                    self.cliquetable.extract_cliques_from_cut(
                        &mut updates, &mut self.implications, &mut self.domains[0], self.progress.feastol,
                        self.num_clique_entries_after_presolve, inds, vals, rhs,
                    );
                }
                let status = result.status;
                if let Some((sol, obj, source)) = result.candidate {
                    self.add_incumbent(ms, &sol, obj, source, true, false);
                }
                self.progress.total_lp_iterations += self.get_lp().get_num_lp_iterations() - before;
                self.avgrootlpiters = self.get_lp().get_avg_solve_iters();
                if status == LpStatus::kUnbounded {
                    ms.modelstatus_.set(if ms.original_solution.read().unwrap().values.is_empty() {
                        HighsModelStatus::kUnboundedOrInfeasible
                    } else {
                        HighsModelStatus::kUnbounded
                    });
                    self.prune_root();
                    return status;
                }
                if status == LpStatus::kOptimal && self.get_lp().get_fractional_integers().is_empty()
                    && self.add_incumbent(ms, &self.get_lp().get_solution().col_value.clone(), self.get_lp().get_objective(), kSolutionSourceEvaluateNode, true, false)
                {
                    ms.modelstatus_.set(HighsModelStatus::kOptimal);
                    self.progress.update_lower_bound(ms, self.progress.upper_bound, true, true);
                    self.prune_root();
                    return LpStatus::kInfeasible;
                }
                if status == LpStatus::kOptimal && ms.options().mip_heuristic_run_zi_round {
                    let (heuristics, lp, mut active) = self.root_heuristics(ms);
                    heuristics.zi_round(&mut active, &lp.get_solution().col_value);
                }
                status
            } else {
                self.get_lp().get_status()
            };
            if matches!(status, LpStatus::kError | LpStatus::kNotSet) {
                // C++ continues past a root LP solve error and lets the tree resolve
                // the node. Stop only on a limit or a relaxation that was never loaded.
                let failure = self.get_lp().failure_status();
                if failure != HighsModelStatus::kSolveError || self.get_lp().get_lp_solver().get_lp().num_col_ == 0 {
                    ms.modelstatus_.set(failure);
                    return LpStatus::kError;
                }
            }
            if status == LpStatus::kInfeasible {
                self.progress.update_lower_bound(ms, kHighsInf.min(self.progress.upper_bound), true, true);
                self.prune_root();
                return status;
            }
            if HighsLpRelaxation::unscaled_dual_feasible(self.get_lp().get_status()) {
                let objective = self.get_lp().get_objective();
                self.progress.update_lower_bound(ms, objective.max(self.progress.lower_bound), true, true);
                if solved {
                    self.redcostfixing.add_root_redcost_with_view(
                        MipView::Serial(ms, &search_inputs!(self, false)), &self.cutpools[0], &mut self.lps[0],
                        &self.domains[0], &self.integral_cols, self.progress.lower_bound, self.progress.feastol,
                    );
                    if self.progress.upper_limit != kHighsInf {
                        self.propagate_root_redcost();
                    }
                }
            }
            if self.progress.lower_bound > self.progress.optimality_limit {
                self.prune_root();
                return LpStatus::kInfeasible;
            }
            if self.get_domain().get_changed_cols().is_empty() { return status; }
        }
    }

    // Global bound changes after a heuristic warrant one extra separation round.
    fn reevaluate_root(&mut self, ms: &mut HighsMipSolver, sepa: &mut HighsSeparation, rounds: &mut HighsInt, status: &mut LpStatus) -> bool {
        let separate = !self.get_domain().get_changed_cols().is_empty();
        *status = self.evaluate_root_lp(ms);
        if Self::root_stopped(ms, *status) { return true; }
        if separate && HighsLpRelaxation::scaled_optimal(*status) {
            if self.root_separation_round(ms, sepa, &mut 0, status) { return true; }
            *rounds += 1;
            self.print_display_line(ms, kSolutionSourceNone);
        }
        false
    }

    fn root_stopped(ms: &HighsMipSolver, status: LpStatus) -> bool {
        status == LpStatus::kInfeasible
            || (status == LpStatus::kError && ms.modelstatus_.get() != HighsModelStatus::kNotset)
    }

    fn remove_obsolete_root_rows(&mut self, ms: &HighsMipSolver) -> bool {
        self.lps[0].remove_obsolete_rows(MipView::Serial(ms, &search_inputs!(self, false)), Some(&mut self.cutpools[0]));
        if self.get_lp().get_status() == LpStatus::kError {
            let failure = self.get_lp().failure_status();
            if failure != HighsModelStatus::kSolveError {
                ms.modelstatus_.set(failure);
                return false;
            }
        }
        true
    }

    pub fn evaluate_root_node(&mut self, ms: &mut HighsMipSolver) {
        use crate::lp_data::h_const::kHighsOnString;
        use crate::lp_data::highs_callback::*;
        use crate::mip::highs_cut_pool::HighsCutSet;

        let compute_centre = ms.options().mip_find_analytic_centre;
        let mut max_rounds = if ms.submip { 5 } else { kHighsIInf };
        if self.num_restarts == 0 {
            max_rounds = max_rounds.min((2.0 * (self.max_tree_size_log2 as f64).sqrt()) as HighsInt);
        }
        let tg = TaskGroup::new();
        loop {
            let symmetry = self.start_symmetry_detection(ms, &tg);
            let mut centre = (compute_centre && !self.analytic_center_computed)
                .then(|| self.start_analytic_center_computation(ms, &tg));
            self.get_lp_mut().set_iteration_limit(kHighsIInf);
            let inputs = search_inputs!(self, false);
            let view = MipView::Serial(ms, &inputs);
            if let Err(status) = self.lps[0].load_model(view, &self.domains[0]) {
                ms.modelstatus_.set(status);
                return;
            }
            self.domains[0].clear_changed_cols();
            self.lps[0].set_objective_limit(view, self.progress.upper_limit);
            self.progress.update_lower_bound(ms, self.progress.lower_bound.max(self.get_domain().get_objective_lower_bound()), true, true);
            self.print_display_line(ms, kSolutionSourceNone);
            if !ms.submip {
                self.query_external_solution(ms, kExternalMipSolutionQueryOriginEvaluateRootNode0);
            }
            let lp = self.lps[0].get_lp_solver_mut();
            if self.firstrootbasis.valid {
                lp.set_basis(&self.firstrootbasis, "HighsMipSolverData::evaluateRootNode");
            } else {
                lp.set_option_value("presolve", if ms.options().mip_root_presolve_only { kHighsOffString } else { kHighsOnString });
            }
            if ms.options().highs_debug_level != 0 { lp.set_option_value("output_flag", ms.options().output_flag); }
            let mut status = self.evaluate_root_lp(ms);
            if self.num_restarts == 0 { self.firstrootlpiters = self.progress.total_lp_iterations; }
            let lp = self.get_lp_mut().get_lp_solver_mut();
            lp.set_option_value("output_flag", false);
            lp.set_option_value("presolve", kHighsOffString);
            lp.set_option_value("parallel", kHighsOffString);
            if status == LpStatus::kUnbounded || Self::root_stopped(ms, status) { return; }

            self.firstlpsol = self.get_lp().get_solution().col_value.clone();
            self.firstlpsolobj = self.get_lp().get_objective();
            self.rootlpsolobj = self.firstlpsolobj;
            let basis = self.get_lp().get_lp_solver().get_basis();
            if basis.valid && self.get_lp().num_rows() == ms.num_row() {
                self.firstrootbasis = basis.clone();
            } else {
                // The basis must fit the original rows even after a restart with cuts.
                self.firstrootbasis.col_status = vec![HighsBasisStatus::kNonbasic; ms.num_col() as usize];
                self.firstrootbasis.row_status = vec![HighsBasisStatus::kBasic; ms.num_row() as usize];
                self.firstrootbasis.valid = true;
                self.firstrootbasis.useful = true;
            }
            if self.get_cut_pool().get_num_cuts() != 0 {
                debug_assert_ne!(self.num_restarts, 0);
                let mut cuts = HighsCutSet::default();
                self.get_cut_pool_mut().separate_lp_cuts_after_restart(&mut cuts);
                self.get_lp_mut().add_cuts(&mut cuts);
                status = self.evaluate_root_lp(ms);
                if Self::root_stopped(ms, status) { return; }
                if HighsLpRelaxation::scaled_optimal(status) {
                    if !self.remove_obsolete_root_rows(ms) { return; }
                } else {
                    self.lps[0].remove_obsolete_rows(MipView::Serial(ms, &search_inputs!(self, false)), Some(&mut self.cutpools[0]));
                }
            }
            self.lps[0].set_iteration_limit(10000.max((10.0 * self.avgrootlpiters) as HighsInt));
            self.progress.last_disptime = -kHighsInf;
            self.progress.disptime = 0.0;
            let (heuristics, lp, mut active) = self.root_heuristics(ms);
            let first = active.context.plan().firstlpsol;
            if ms.options().mip_heuristic_run_zi_round {
                heuristics.zi_round(&mut active, first);
            }
            heuristics.randomized_rounding(&mut active, first);
            if ms.options().mip_heuristic_run_shifting { heuristics.shifting(&mut active, lp, first); }
            HighsPrimalHeuristics::merge_statistics(ms, self, 0);
            status = self.evaluate_root_lp(ms);
            if Self::root_stopped(ms, status) { return; }

            self.rootlpsolobj = self.firstlpsolobj;
            self.remove_fixed_indices();
            let restart_allowed = ms.options().mip_allow_restart && ms.options().presolve != kHighsOffString;
            if restart_allowed && self.percentage_inactive_integers() >= 10.0 {
                tg.cancel();
                highs_log_user(&ms.options().log_options, HighsLogType::kInfo, &format!("\n{:.1}% inactive integer columns, restarting\n", self.percentage_inactive_integers()));
                tg.task_wait();
                self.perform_restart(ms);
                self.num_restarts_root += 1;
                if ms.modelstatus_.get() == HighsModelStatus::kNotset { continue; }
                return;
            }

            let mut avgdirection = vec![0.0; ms.num_col() as usize];
            let mut curdirection = vec![0.0; ms.num_col() as usize];
            let mut stall = 0;
            let mut smoothprogress = 0.0;
            let mut rounds = 0;
            let mut sepa = HighsSeparation::new(ms);
            while HighsLpRelaxation::scaled_optimal(status) && !self.get_lp().get_fractional_integers().is_empty() && stall < 3 {
                self.print_display_line(ms, kSolutionSourceNone);
                if self.check_limits(ms, 0) { return; }
                if rounds == max_rounds { break; }
                self.remove_fixed_indices();
                if !ms.submip && ms.options().presolve != kHighsOffString && self.percentage_inactive_integers() >= 10.0 {
                    stall = -1;
                    break;
                }
                rounds += 1;
                let mut ncuts = 0;
                if self.root_separation_round(ms, &mut sepa, &mut ncuts, &mut status) { return; }
                if rounds >= 5 && !ms.submip && let Some(result) = centre.take() {
                    if self.check_limits(ms, 0) { return; }
                    self.finish_analytic_center_computation(ms, &tg, result);
                    let (heuristics, _, mut active) = self.root_heuristics(ms);
                    heuristics.central_rounding(&mut active);
                    HighsPrimalHeuristics::merge_statistics(ms, self, 0);
                    if self.check_limits(ms, 0) { return; }
                    status = self.evaluate_root_lp(ms);
                    if Self::root_stopped(ms, status) { return; }
                }
                let mut sqrnorm = HighsCDouble::from(0.0);
                let solvals = &self.get_lp().get_solution().col_value;
                for i in 0..curdirection.len() {
                    curdirection[i] = self.firstlpsol[i] - solvals[i];
                    sqrnorm += curdirection[i] * curdirection[i];
                }
                let scale = f64::from(1.0 / sqrnorm.sqrt());
                sqrnorm = 0.0.into();
                let mut dotproduct = HighsCDouble::from(0.0);
                for i in 0..curdirection.len() {
                    avgdirection[i] = (scale * curdirection[i] - avgdirection[i]) / rounds as f64;
                    sqrnorm += avgdirection[i] * avgdirection[i];
                    dotproduct += avgdirection[i] * curdirection[i];
                }
                let progress = f64::from(dotproduct / sqrnorm.sqrt());
                if rounds == 1 {
                    smoothprogress = progress;
                } else {
                    let alpha = 1.0 / 3.0;
                    let nextprogress = (1.0 - alpha) * smoothprogress + alpha * progress;
                    let objective = self.get_lp().get_objective();
                    if nextprogress < smoothprogress * 1.01 && (objective - self.firstlpsolobj <= (self.rootlpsolobj - self.firstlpsolobj) * 1.001
                        || objective - self.rootlpsolobj < 0.0001 * self.progress.feastol) {
                        stall += 1;
                    } else {
                        stall = 0;
                    }
                    smoothprogress = nextprogress;
                }
                self.rootlpsolobj = self.get_lp().get_objective();
                self.lps[0].set_iteration_limit(10000.max((10.0 * self.avgrootlpiters) as HighsInt));
                if ncuts == 0 { break; }
                if !ms.submip {
                    self.query_external_solution(ms, kExternalMipSolutionQueryOriginEvaluateRootNode1);
                }
            }
            self.get_lp_mut().set_iteration_limit(kHighsIInf);
            status = self.evaluate_root_lp(ms);
            if Self::root_stopped(ms, status) { return; }
            self.rootlpsol = self.get_lp().get_solution().col_value.clone();
            self.rootlpsolobj = self.get_lp().get_objective();
            self.lps[0].set_iteration_limit(10000.max((10.0 * self.avgrootlpiters) as HighsInt));
            if ms.options().mip_heuristic_run_zi_round {
                let (heuristics, _, mut active) = self.root_heuristics(ms);
                let first = active.context.plan().firstlpsol;
                heuristics.zi_round(&mut active, first);
                HighsPrimalHeuristics::merge_statistics(ms, self, 0);
            }
            if ms.options().mip_heuristic_run_shifting {
                let (heuristics, lp, mut active) = self.root_heuristics(ms);
                let root = active.context.plan().rootlpsol;
                heuristics.shifting(&mut active, lp, root);
                HighsPrimalHeuristics::merge_statistics(ms, self, 0);
            }
            if let Some(result) = centre {
                if self.check_limits(ms, 0) { return; }
                self.finish_analytic_center_computation(ms, &tg, result);
                let (heuristics, _, mut active) = self.root_heuristics(ms);
                heuristics.central_rounding(&mut active);
                HighsPrimalHeuristics::merge_statistics(ms, self, 0);
                if self.check_limits(ms, 0) || self.reevaluate_root(ms, &mut sepa, &mut rounds, &mut status) { return; }
            }
            self.print_display_line(ms, kSolutionSourceNone);
            if !ms.submip {
                self.query_external_solution(ms, kExternalMipSolutionQueryOriginEvaluateRootNode2);
                ms.callback_get_cut_pool(self);
            }
            if self.check_limits(ms, 0) { return; }
            'heuristics: {
                if self.rootlpsol.is_empty() || (self.progress.upper_limit != kHighsInf && !self.more_heuristics_allowed(ms.submip)) { break 'heuristics; }
                if ms.options().mip_heuristic_run_root_reduced_cost {
                    let (heuristics, _, mut active) = self.root_heuristics(ms);
                    heuristics.root_reduced_cost(&mut active);
                    HighsPrimalHeuristics::merge_statistics(ms, self, 0);
                }
                if self.check_limits(ms, 0) || self.reevaluate_root(ms, &mut sepa, &mut rounds, &mut status) { return; }
                if self.progress.upper_limit != kHighsInf && !self.more_heuristics_allowed(ms.submip) { break 'heuristics; }
                if self.check_limits(ms, 0) { return; }
                if ms.options().mip_heuristic_run_rens {
                    let (heuristics, lp, mut active) = self.root_heuristics(ms);
                    let root = active.context.plan().rootlpsol;
                    heuristics.RENS(&mut active, lp, root);
                    HighsPrimalHeuristics::merge_statistics(ms, self, 0);
                }
                let before = rounds;
                if self.check_limits(ms, 0) || self.reevaluate_root(ms, &mut sepa, &mut rounds, &mut status) { return; }
                if rounds != before && !ms.submip {
                    self.query_external_solution(ms, kExternalMipSolutionQueryOriginEvaluateRootNode3);
                }
                if self.progress.upper_limit != kHighsInf || ms.submip { break 'heuristics; }
                if self.check_limits(ms, 0) { return; }
                let (heuristics, lp, mut active) = self.root_heuristics(ms);
                heuristics.feasibility_pump(&mut active, lp);
                HighsPrimalHeuristics::merge_statistics(ms, self, 0);
                if self.check_limits(ms, 0) { return; }
                let status = self.evaluate_root_lp(ms);
                if Self::root_stopped(ms, status) { return; }
            }
            if self.progress.lower_bound > self.progress.upper_limit {
                ms.modelstatus_.set(HighsModelStatus::kOptimal);
                self.prune_root();
                return;
            }
            if self.reevaluate_root(ms, &mut sepa, &mut rounds, &mut status) { return; }
            if !ms.submip {
                self.query_external_solution(ms, kExternalMipSolutionQueryOriginEvaluateRootNode4);
            }
            self.remove_fixed_indices();
            if self.get_lp().get_lp_solver().get_basis().valid && !self.remove_obsolete_root_rows(ms) { return; }
            self.rootlpsolobj = self.get_lp().get_objective();
            self.print_display_line(ms, kSolutionSourceNone);
            if self.progress.lower_bound <= self.progress.upper_limit {
                if !ms.submip && restart_allowed {
                    let rate = self.percentage_inactive_integers();
                    if rate >= 2.5 || (rate > 0.0 && self.num_restarts == 0) {
                        tg.cancel();
                        highs_log_user(&ms.options().log_options, HighsLogType::kInfo, &format!("\n{:.1}% inactive integer columns, restarting\n", rate));
                        if stall != -1 { max_rounds = max_rounds.min(rounds); }
                        tg.task_wait();
                        self.perform_restart(ms);
                        if ms.terminate() { return; }
                        self.num_restarts_root += 1;
                        if ms.modelstatus_.get() == HighsModelStatus::kNotset { continue; }
                        return;
                    }
                }
                if let Some(result) = symmetry {
                    self.finish_symmetry_detection(ms.options(), &tg, result);
                    status = self.evaluate_root_lp(ms);
                    if Self::root_stopped(ms, status) { return; }
                }
                let estimate = if HighsLpRelaxation::scaled_optimal(status) {
                    self.get_lp().compute_best_estimate(MipView::Serial(ms, &search_inputs!(self, false)), &self.pseudocosts[0])
                } else { self.progress.lower_bound };
                self.nodequeue.emplace_node(Vec::new(), Vec::new(), self.progress.lower_bound, estimate, 1);
            }
            return;
        }
    }

    pub fn add_incumbent(&mut self, ms: &HighsMipSolver, sol: &[f64], solobj: f64, solution_source: i32, print_display_line: bool, is_user_solution: bool) -> bool {
        let cuts = self.cutpools[0].get_num_cuts();
        let conflicts = self.conflictpools[0].get_num_conflicts();
        let (global, mut serial) = self.global_and_cliques();
        serial.publish(ms, global, None, cuts, conflicts,
            sol, solobj, solution_source, print_display_line, is_user_solution)
    }

    pub fn print_display_line(&mut self, ms: &HighsMipSolver, source: i32) {
        self.progress.print_display_line(ms, &self.nodequeue, self.pruned_treeweight, self.lps[0].num_rows(),
            self.cutpools[0].get_num_cuts(), self.conflictpools[0].get_num_conflicts(), source);
    }

    pub fn get_solution(&self) -> &Vec<f64> {
        &self.progress.incumbent
    }

}

impl MipProgress {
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
    pub fn print_solution_source_key(&self, ms: &HighsMipSolver) {
        // Last MipSolutionSource enum is kSolutionSourceCleanup - which is
        // not a solution source, but used to force the last logging line to
        // be printed
        let last_enum = kSolutionSourceCount - 1;
        // Set the index of the last solution source to be printed in each
        // line of the key. Four or five can be printed, depending on the
        // lengths of the solution source strings in that line
        let limits = [4, 9, 14, last_enum];
        debug_assert!(last_enum > limits[limits.len() - 2]);
        let log = &ms.options().log_options;

        let mut ss = String::new();
        for k in 0..limits[0] {
            if k == 0 {
                ss.push_str("\nSrc: ");
            } else {
                ss.push_str("; ");
            }
            ss.push_str(&format!("{} => {}", self.solution_source_to_string(k, true), self.solution_source_to_string(k, false)));
        }
        highs_log_user(log, HighsLogType::kInfo, &format!("{};\n", ss));
        let to_line = limits.len() - 1;
        for line in 0..to_line {
            ss.clear();
            for k in limits[line]..limits[line + 1] {
                if k == limits[line] {
                    ss.push_str("     ");
                } else {
                    ss.push_str("; ");
                }
                ss.push_str(&format!("{} => {}", self.solution_source_to_string(k, true), self.solution_source_to_string(k, false)));
            }
            highs_log_user(log, HighsLogType::kInfo, &format!("{}{}\n", ss, if line < to_line - 1 { ";" } else { "" }));
        }
    }
    pub fn print_display_line(&mut self, ms: &HighsMipSolver, queue: &HighsNodeQueue, treeweight: HighsCDouble, rows: HighsInt, cuts: HighsInt, conflicts: HighsInt, solution_source: i32) {
        // MIP logging method
        //
        // Note that if the original problem is a maximization, the cost
        // coefficients are negated so that the MIP solver only solves a
        // minimization. Hence, in preparing to print the display line, the
        // dual bound (lb) is always less than the primal bound (ub). When
        // printed, the sense of the optimization is applied so that the
        // values printed correspond to the original objective.

        let opts = ms.options();
        // No point in computing all the logging values if logging is off
        if !opts.log_options.output_flag {
            return;
        }

        let timeless_log = opts.timeless_log;
        self.disptime = if timeless_log { self.disptime + 1.0 } else { ms.timer_.read(0) };
        if solution_source == kSolutionSourceNone && self.disptime - self.last_disptime < opts.mip_min_logging_interval {
            return;
        }
        self.last_disptime = self.disptime;
        let time_string = if timeless_log { String::new() } else { format!(" {:7.1}s", self.disptime) };
        let log = &opts.log_options;

        if self.num_disp_lines % 20 == 0 {
            if self.num_disp_lines == 0 {
                self.print_solution_source_key(ms);
            }
            let work_string0 = if timeless_log { "   Work" } else { "      Work      " };
            let work_string1 = if timeless_log { "LpIters" } else { "LpIters     Time" };
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!(
                    "\n        Nodes      |    B&B Tree     |            Objective Bounds              |  Dynamic Constraints | {}\nSrc  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol              Gap |   Cuts   InLp Confl. | {}\n\n",
                    work_string0, work_string1
                ),
            );
        }

        self.num_disp_lines += 1;

        let print_nodes = convert_to_print_string_i64(self.num_nodes);
        let queue_nodes = convert_to_print_string_i64(queue.num_active_nodes());
        let print_leaves = convert_to_print_string_i64(self.num_leaves - self.num_leaves_before_run);

        let explored = 100.0 * f64::from(treeweight);

        let mut lb = 0.0;
        let mut ub = 0.0;
        let mut gap = self.limits_to_gap(ms, self.lower_bound, self.upper_bound, &mut lb, &mut ub);
        gap *= 1e2;
        if opts.objective_bound < ub {
            ub = opts.objective_bound;
        }

        let print_lp_iters = convert_to_print_string_i64(self.total_lp_iterations);
        let dynamic_constraints_in_lp = if rows > 0 { rows - ms.num_row() } else { 0 };
        let sense = ms.orig_model().sense_ as HighsInt as f64;
        let ub_string = if opts.objective_bound < ub {
            convert_to_print_string_f64(sense * ub, "*")
        } else {
            convert_to_print_string_f64(sense * ub, "")
        };
        let lb_string = convert_to_print_string_f64(sense * lb, "");
        let gap_field = if self.upper_bound != kHighsInf {
            let gap_string = if gap >= 9999.0 { "Large".to_string() } else { format!("{:.2}%", gap) };
            format!("{:>8}", gap_string)
        } else {
            format!("{:8.2}", gap)
        };
        highs_log_user(
            log,
            HighsLogType::kInfo,
            &format!(
                " {} {:>7} {:>7}   {:>7} {:6.2}%   {:<15} {:<15} {}   {:>6} {:>6} {:>6}   {:>7}{}\n",
                self.solution_source_to_string(solution_source, true),
                print_nodes,
                queue_nodes,
                print_leaves,
                explored,
                lb_string,
                ub_string,
                gap_field,
                cuts,
                dynamic_constraints_in_lp,
                conflicts,
                print_lp_iters,
                time_string
            ),
        );

        // Possibly interrupt from MIP logging callback
        if let Some(mut cb) = ms.callback.event(kCallbackMipLogging) {
            let interrupt = self.interrupt_from_callback_with_data(ms, &mut cb, kCallbackMipLogging, ms.solution_objective(), "MIP logging");
            debug_assert!(!interrupt);
        }
    }
}

impl HighsMipSolverData {

    /// `getRow(row, rowlen, rowinds, rowvals)`: the indices and values.
    pub fn get_row(&self, row: HighsInt) -> (&[HighsInt], &[f64]) {
        let start = self.ar_start_[row as usize] as usize;
        let end = self.ar_start_[row as usize + 1] as usize;
        (&self.ar_index_[start..end], &self.ar_value_[start..end])
    }

    pub fn check_limits(&self, ms: &HighsMipSolver, node_offset: i64) -> bool {
        self.search_inputs().check_limits(ms, node_offset)
    }
}

impl SearchInputs<'_> {
    pub fn check_limits(&self, ms: &HighsMipSolver, node_offset: i64) -> bool {
        self.check_limits_message(ms, node_offset, "MIP check limits")
    }

    /// `checkLimits(nodeOffset, message)`: `message` is what the interrupt
    /// callback is told.
    pub fn check_limits_message(&self, ms: &HighsMipSolver, node_offset: i64, message: &str) -> bool {
        let options = ms.options();
        let log = &options.log_options;

        // This MIP instance may have been terminated
        if ms.terminator_.concurrency() > 0 && ms.terminator_terminated() {
            return true;
        }

        // The search has shown that the MIP is unbounded (fix 3bdad90)
        if self.unbounded_node_found.load(Ordering::Relaxed) {
            return true;
        }

        // Possible user interrupt
        if !ms.submip && !self.parallel && let Some(mut cb) = ms.callback.event(kCallbackMipInterrupt) {
            if self.progress.interrupt_from_callback_with_data(ms, &mut cb, kCallbackMipInterrupt, ms.solution_objective(), message) {
                if ms.modelstatus_.get() == HighsModelStatus::kNotset {
                    highs_log_dev(log, HighsLogType::kInfo, "User interrupt\n");
                    ms.modelstatus_.set(HighsModelStatus::kInterrupt);
                }
                return true;
            }
        }
        // Possible termination due to objective being at least as good as
        // the target value
        if !ms.submip && ms.solution_objective() < kHighsInf && options.objective_target > -kHighsInf {
            let int_sense = ms.orig_model().sense_ as i32 as f64;
            let reached_objective_target = int_sense * ms.solution_objective() < int_sense * options.objective_target;
            if reached_objective_target {
                if ms.modelstatus_.get() == HighsModelStatus::kNotset {
                    highs_log_dev(log, HighsLogType::kInfo, "Reached objective target\n");
                    ms.modelstatus_.set(HighsModelStatus::kObjectiveTarget);
                }
                return true;
            }
        }

        if options.mip_max_nodes != kHighsIInf && self.progress.num_nodes + node_offset >= options.mip_max_nodes as i64 {
            if ms.modelstatus_.get() == HighsModelStatus::kNotset {
                highs_log_dev(log, HighsLogType::kInfo, "Reached node limit\n");
                ms.modelstatus_.set(HighsModelStatus::kSolutionLimit);
            }
            return true;
        }

        if options.mip_max_leaves != kHighsIInf && self.progress.num_leaves >= options.mip_max_leaves as i64 {
            if ms.modelstatus_.get() == HighsModelStatus::kNotset {
                highs_log_dev(log, HighsLogType::kInfo, "Reached leaf node limit\n");
                ms.modelstatus_.set(HighsModelStatus::kSolutionLimit);
            }
            return true;
        }

        if options.mip_max_improving_sols != kHighsIInf && self.progress.num_improving_sols >= options.mip_max_improving_sols {
            if ms.modelstatus_.get() == HighsModelStatus::kNotset {
                highs_log_dev(log, HighsLogType::kInfo, "Reached improving solution limit\n");
                ms.modelstatus_.set(HighsModelStatus::kSolutionLimit);
            }
            return true;
        }

        if options.time_limit < kHighsInf && ms.timer_.read(0) >= options.time_limit {
            if ms.modelstatus_.get() == HighsModelStatus::kNotset {
                highs_log_dev(log, HighsLogType::kInfo, "Reached time limit\n");
                ms.modelstatus_.set(HighsModelStatus::kTimeLimit);
            }
            return true;
        }

        false
    }
}

impl MipProgress {
    pub fn limits_to_bounds(&self, ms: &HighsMipSolver, dual_bound: &mut f64, primal_bound: &mut f64, mip_rel_gap: &mut f64) {
        *mip_rel_gap = self.limits_to_gap(ms, self.lower_bound, self.upper_bound, dual_bound, primal_bound);
        *primal_bound = dmin(ms.options().objective_bound, *primal_bound);
        // Adjust objective sense in case of maximization problem
        if ms.orig_model().sense_ == ObjSense::kMaximize {
            *dual_bound = -*dual_bound;
            *primal_bound = -*primal_bound;
        }
    }
    pub fn update_lower_bound(&mut self, ms: &HighsMipSolver, new_lower_bound: f64, check_bound_change: bool, check_prev_data: bool) {
        // Update lower bound
        let prev_lower_bound = self.lower_bound;
        self.lower_bound = new_lower_bound;
        if !ms.submip && self.lower_bound != prev_lower_bound {
            self.update_primal_dual_integral(ms,
                prev_lower_bound,
                self.lower_bound,
                self.upper_bound,
                self.upper_bound,
                check_bound_change,
                check_prev_data,
            );
        }
    }
    fn set_callback_data_out(&self, ms: &HighsMipSolver, out: &mut HighsCallbackOutput, original_space_objective_value: f64) {
        let mut dual_bound = 0.0;
        let mut primal_bound = 0.0;
        let mut mip_rel_gap = 0.0;
        self.limits_to_bounds(ms, &mut dual_bound, &mut primal_bound, &mut mip_rel_gap);
        out.running_time = ms.timer_.read(0);
        out.objective_function_value = original_space_objective_value;
        out.mip_node_count = self.num_nodes;
        out.mip_total_lp_iterations = self.total_lp_iterations;
        out.mip_primal_bound = primal_bound;
        out.mip_dual_bound = dual_bound;
        out.mip_gap = mip_rel_gap;
    }
    pub(super) fn interrupt_from_callback_with_data(&self, ms: &HighsMipSolver, cb: &mut HighsCallback, callback_type: i32, mipsolver_objective_value: f64, message: &str) -> bool {
        debug_assert!(!ms.submip);
        self.set_callback_data_out(ms, &mut cb.data_out, mipsolver_objective_value);
        cb.callback_action(callback_type, message)
    }
}

impl HighsMipSolverData {
    pub fn query_external_solution(&mut self, ms: &HighsMipSolver, external_solution_query_origin: ExternalMipSolutionQueryOrigin) {
        debug_assert!(!ms.submip);
        if let Some(mut callback) = ms.callback.event(kCallbackMipUserSolution) {
            self.progress.set_callback_data_out(ms, &mut callback.data_out, ms.solution_objective());
            callback.data_out.external_solution_query_origin = external_solution_query_origin;

            let interrupt = callback.callback_action(kCallbackMipUserSolution, "MIP User solution");
            debug_assert!(!interrupt);
            if callback.data_in.user_has_solution {
                // Objective is assumed to be original_offset +
                // (original_c)^T(original_x), but MIP solver bounds are based on
                // the reduced objective (reduced_c)^T(reduced_x)
                //
                // (reduced_c)^T(reduced_x) = original_sense*[original_offset +
                // (original_c)^T(original_x) - reduced_offset]
                let user_solution = callback.data_in.user_solution;
                let mut original_space_violation = MipViolation::default();
                let mut user_solution_quad_objective_value = HighsCDouble::from(0.0);
                let feasible = ms.solution_feasible(
                    ms.orig_model(),
                    &user_solution,
                    None,
                    &mut original_space_violation,
                    &mut user_solution_quad_objective_value,
                );
                if !feasible {
                    original_space_violation.log(
                        &ms.options().log_options,
                        f64::from(user_solution_quad_objective_value),
                        "User-supplied solution",
                    );
                    return;
                }
                let reduced_user_solution = self.progress.post_solve_stack.get_reduced_primal_solution(&user_solution);
                let reduced_user_solution_objective_value = f64::from(
                    user_solution_quad_objective_value * (ms.orig_model().sense_ as HighsInt as f64) - ms.model().offset_,
                );
                self.add_incumbent(ms,
                    &reduced_user_solution,
                    reduced_user_solution_objective_value,
                    kSolutionSourceUserSolution,
                    true,
                    true,
                );
            }
        }
    }


    pub fn parallel_lock_active(&self) -> bool {
        self.parallel_lock && self.has_multiple_workers()
    }

    pub fn locked_pools(&self) -> Option<(&HighsCutPool, &HighsConflictPool)> {
        self.parallel_lock_active().then(|| (self.get_cut_pool(), self.get_conflict_pool()))
    }

    pub fn implication_state(&self) -> ImplicationState<'_> {
        self.implications.state(self.progress.upper_limit, self.parallel_lock_active())
    }

    pub fn propagation(&self) -> Propagation<'_> {
        self.implication_state().with_cliques(&self.cliquetable)
    }

    pub fn conflict_inputs(&self) -> ConflictInputs<'_> {
        ConflictInputs { propagation: self.propagation(), nodequeue: &self.nodequeue, num_integral: self.integral_cols.len() }
    }

    pub fn domain_for_propagation(&mut self) -> (&mut HighsDomain, Propagation<'_>) {
        let state = self.implications.state(self.progress.upper_limit, self.parallel_lock_active());
        (&mut self.domains[0], state.with_cliques(&self.cliquetable))
    }

    pub fn propagate_global(&mut self) -> bool {
        let (domain, ctx) = self.domain_for_propagation();
        domain.propagate(ctx)
    }

    fn propagate_root_redcost(&mut self) {
        let ctx = self.implications.state(self.progress.upper_limit, self.parallel_lock_active()).with_cliques(&self.cliquetable);
        self.redcostfixing.propagate_root_redcost(&mut self.domains[0], ctx, &self.integral_cols, self.progress.lower_bound);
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

}

impl MipProgress {
    pub fn report_original_presolved_col(&mut self, ms: &HighsMipSolver, original_col: HighsInt, presolved_solution: &[f64]) {
        let orig = ms.orig_model();
        if original_col < 0 || original_col >= orig.num_col_ {
            return;
        }
        let oc = original_col as usize;
        // Find this column in the presolved model
        let presolved_col = self.post_solve_stack.get_presolved_column_index(original_col);
        let kind = |t: HighsVarType| if t == HighsVarType::kContinuous { "Continuous" } else { "Discrete" };
        print!(
            "Original col = {} ({}) [{}, {}] {}",
            original_col,
            orig.col_names_[oc],
            fmt_g(orig.col_lower_[oc], 0, 6),
            fmt_g(orig.col_upper_[oc], 0, 6),
            kind(orig.integrality_[oc])
        );
        if presolved_col > 0 {
            let m = ms.model();
            let pc = presolved_col as usize;
            println!(
                "; Presolved col = {} ({}) [{}, {}] {} has value {}",
                presolved_col,
                m.col_names_[pc],
                fmt_g(m.col_lower_[pc], 0, 6),
                fmt_g(m.col_upper_[pc], 0, 6),
                kind(m.integrality_[pc]),
                fmt_g(presolved_solution[pc], 0, 6)
            );
        } else {
            println!("; Not in presolved model");
        }
    }
}

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
fn dmin(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn dmax(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `convertToPrintString(int64_t)`.
fn convert_to_print_string_i64(val: i64) -> String {
    let l = dmax(1.0, val as f64).log10();
    match l as i32 {
        0..=5 => format!("{}", val),
        6..=8 => format!("{}k", val / 1000),
        _ => format!("{}m", val / 1000000),
    }
}

/// `convertToPrintString(double, trailingStr = "")`.
fn convert_to_print_string_f64(val: f64, trailing_str: &str) -> String {
    let l = if val.abs() == kHighsInf { 0.0 } else { dmax(1e-6, val.abs()).log10() };
    let prec = match l as i32 {
        0..=3 => 10,
        4 => 11,
        5 => 12,
        6..=10 => 13,
        _ => 9,
    };
    let mut s = format!("{}{}", fmt_g(val, 0, prec), trailing_str);
    // the C++ prints into a char[22]
    s.truncate(21);
    s
}

/// `possInfRelDiff(v0, v1, den)`.
fn poss_inf_rel_diff(v0: f64, v1: f64, den: f64) -> f64 {
    if v0.abs() == kHighsInf {
        if v1.abs() == kHighsInf { 0.0 } else { kHighsInf }
    } else if v1.abs() == kHighsInf {
        kHighsInf
    } else {
        (v1 - v0).abs() / dmax(1.0, den.abs())
    }
}

#[cfg(test)]
fn fractional_root(time_limit: f64) -> (HighsMipSolver, Box<HighsMipSolverData>) {
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::parallel::highs_task_executor::HighsTaskExecutor;

    HighsTaskExecutor::initialize(1);
    let mut highs = Highs::new();
    highs.set_option_value("time_limit", time_limit);
    highs.set_option_value("presolve", kHighsOffString);
    let callback = HighsCallback::new(&mut highs);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1., -1.];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![1.; 2];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    // Both directions are locked so rounding cannot close the root before restart.
    lp.row_lower_ = vec![1.];
    lp.row_upper_ = vec![3.];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![2., 2.];
    lp.set_matrix_dimensions();
    let mut solver = HighsMipSolver::new(&callback, highs.get_options(), &lp, &HighsSolution::default(), false, 0);
    solver.timer_.start(0);
    let mut profiling = HighsProfiling::default();
    profiling.initialize(true, false);
    solver.set_profiling(profiling);
    let mut data = HighsMipSolverData::new(&solver);
    data.init_with_tables(&solver, None, None);
    solver.presolve_with_data(Some(&mut data), -1);
    data.run_setup(&mut solver, None);

    let inputs = search_inputs!(data, false);
    data.lps[0].load_model(MipView::Serial(&solver, &inputs), &data.domains[0]).unwrap();
    (solver, data)
}

#[test]
fn unresolved_root_preserves_the_bound_and_stop_reason() {
    use crate::parallel::highs_task_executor::HighsTaskExecutor;

    for (limit, expected) in [(kHighsInf, HighsModelStatus::kSolveError), (0., HighsModelStatus::kTimeLimit)] {
        let (solver, mut data) = fractional_root(limit);
        if expected == HighsModelStatus::kSolveError {
            // A successful run on an empty child cannot solve this two-column LP.
            data.get_lp_mut().get_lp_solver_mut().clear_model();
        }
        let before = data.progress.lower_bound;
        assert_eq!(data.evaluate_root_lp(&solver), LpStatus::kError);
        assert_eq!(solver.modelstatus_.get(), expected);
        assert_eq!(data.progress.lower_bound, before);
        assert_eq!(data.progress.num_leaves, 0);
        assert!(data.progress.incumbent.is_empty());
        HighsTaskExecutor::shutdown(true);
    }
}

#[test]
fn restart_returns_cut_without_installed_data() {
    use crate::parallel::highs_task_executor::HighsTaskExecutor;
    let (mut solver, mut data) = fractional_root(kHighsInf);
    assert_eq!(data.evaluate_root_lp(&solver), LpStatus::kOptimal);
    assert_eq!(data.get_lp().get_objective(), -1.5);

    // The relaxation carries the extra cut x + y <= 1.
    data.lps[0].get_lp_solver_mut().add_row(-kHighsInf, 1., 2, &[0, 1], &[1., 1.]);
    data.perform_restart(&mut solver);
    assert_eq!(data.num_restarts, 1);
    assert_eq!(solver.model().row_lower_, [1.]);
    assert_eq!(solver.model().row_upper_, [3.]);
    assert_eq!(data.progress.post_solve_stack.get_orig_row_indices(), &[0]);
    assert_eq!(data.get_cut_pool().get_num_cuts(), 1);
    HighsTaskExecutor::shutdown(true);
}

#[test]
fn node_limit_uses_search_progress_without_installed_data() {
    use crate::lp_data::highs_callback::HighsCallback;

    let mut highs = Highs::new();
    highs.set_option_value("mip_max_nodes", 5);
    let callback = HighsCallback::new(&mut highs);
    let solver = HighsMipSolver::new(&callback, highs.get_options(), &HighsLp::default(), &HighsSolution::default(), false, 0);
    let mut data = HighsMipSolverData::new(&solver);
    data.progress.num_nodes = 3;
    let inputs = data.search_inputs();
    assert!(!inputs.check_limits(&solver, 1));
    assert_eq!(solver.modelstatus_.get(), HighsModelStatus::kNotset);
    assert!(inputs.check_limits(&solver, 2));
    assert_eq!(solver.modelstatus_.get(), HighsModelStatus::kSolutionLimit);
}

#[test]
fn abandoned_root_does_not_publish_its_centre() {
    use crate::lp_data::highs_callback::HighsCallback;
    use crate::parallel::highs_task_executor::HighsTaskExecutor;

    HighsTaskExecutor::initialize(2);
    let mut highs = Highs::new();
    let mut callback = HighsCallback::new(&mut highs);
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![1., 2.];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![1.; 2];
    lp.integrality_ = vec![HighsVarType::kInteger; 2];
    lp.row_lower_ = vec![1.];
    lp.row_upper_ = vec![1.];
    lp.a_matrix_.start_ = vec![0, 1, 2];
    lp.a_matrix_.index_ = vec![0, 0];
    lp.a_matrix_.value_ = vec![1., 1.];
    lp.set_matrix_dimensions();
    let solution = HighsSolution::default();
    let mut profiling = HighsProfiling::default();
    let mut solver = Box::new(HighsMipSolver::new(&mut callback, highs.get_options(), &lp, &solution, false, 0));
    solver.timer_.start(0);
    profiling.initialize(true, false);
    solver.set_profiling(profiling);
    let mut data = HighsMipSolverData::new(&solver);
    {
        let tasks = TaskGroup::new();
        let _pending = data.start_analytic_center_computation(&solver, &tasks);
        tasks.task_wait();
        // A restart abandons even a task that finished before cancellation.
    }
    assert!(data.analytic_center.is_empty());
    assert_eq!(data.analytic_center_status, HighsModelStatus::kNotset);
    {
        let tasks = TaskGroup::new();
        let result = data.start_analytic_center_computation(&solver, &tasks);
        data.finish_analytic_center_computation(&solver, &tasks, result);
    }
    assert_eq!(data.analytic_center.len(), 2);
    assert!((data.analytic_center.iter().sum::<f64>() - 1.).abs() < 1e-6);
    assert_eq!(solver.profiling().unwrap().record.iter().map(|r| r.num_call[kSubSolverIpxAc as usize]).sum::<HighsInt>(), 1);
    HighsTaskExecutor::shutdown(true);
}

#[cfg(test)]
mod teardown {
    use super::*;
    use crate::lp_data::highs_callback::HighsCallback;

    // Stop before a late domain destructor can access a freed pool, even
    // during unwinding. The allocator can otherwise mask a wrong drop order.
    fn check_empty(pool: &str, registered: usize) {
        if registered != 0 {
            eprintln!("dropping {pool} with {registered} registered domains");
            std::process::abort();
        }
    }

    impl Drop for HighsCutPool {
        fn drop(&mut self) {
            check_empty("cut pool", self.propagation_domains.len());
        }
    }

    impl Drop for HighsConflictPool {
        fn drop(&mut self) {
            check_empty("conflict pool", self.propagation_domains.len());
        }
    }

    #[test]
    fn global_and_worker_domains_unregister_before_pools_drop() {
        let mut highs = Highs::new();
        let mut callback = HighsCallback::new(&mut highs);
        let lp = HighsLp::default();
        let solution = HighsSolution::default();
        let mut solver = Box::new(HighsMipSolver::new(&mut callback, highs.get_options(), &lp, &solution, false, 0));
        let mut data = HighsMipSolverData::new(&solver);
        data.progress.upper_bound = 12.0;
        data.progress.upper_limit = 11.5;
        data.progress.optimality_limit = 11.0;
        let worker = HighsMipWorker::new(&solver, data.get_domain(), &data.progress, data.propagation());
        assert_eq!((worker.upper_bound, worker.upper_limit, worker.optimality_limit), (12.0, 11.5, 11.0));
        data.workers.push(worker);
        assert_eq!(data.cutpools[0].propagation_domains.len(), 2);
        assert_eq!(data.conflictpools[0].propagation_domains.len(), 2);
        solver.set_mipdata(Some(data));
        solver.set_mipdata(None);
    }
}

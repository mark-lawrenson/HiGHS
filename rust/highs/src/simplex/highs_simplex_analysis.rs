//! Port of `highs/simplex/HighsSimplexAnalysis.cpp`, `highs/simplex/HighsSimplexAnalysis.h`.
//!
//! The simplex records values here for its iteration log and analysis. Nothing
//! the solve path reads comes back from this class except the timers, so the
//! reports (iteration and INVERT log lines, summaries) and the value
//! distributions and AnIter trace records of `highs_analysis_level` are not
//! ported yet: their methods exist and do nothing. `user_invert_report` is the
//! one that reaches the user's log, and is next once logging is tested.
use crate::lp_data::h_const::*;
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::lp_data::highs_lp::HighsLp;
use crate::io::highs_io::HighsLogOptions;
use crate::lp_data::highs_options::HighsOptions;
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_timer::SimplexTimer;
use crate::util::factor_timer::FactorTimer;
use crate::util::h_factor::HFactor;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_timer::HighsTimer;

// enum TRAN_STAGE
pub const TRAN_STAGE_FTRAN_LOWER: HighsInt = 0;
pub const TRAN_STAGE_FTRAN_UPPER_FT: HighsInt = 1;
pub const TRAN_STAGE_FTRAN_UPPER: HighsInt = 2;
pub const TRAN_STAGE_BTRAN_UPPER: HighsInt = 3;
pub const TRAN_STAGE_BTRAN_UPPER_FT: HighsInt = 4;
pub const TRAN_STAGE_BTRAN_LOWER: HighsInt = 5;
pub const NUM_TRAN_STAGE_TYPE: HighsInt = 6;
pub const kIterationReportLogType: HighsLogType = HighsLogType::kVerbose;

pub const kAnIterTraceMaxNumRec: HighsInt = 20;

/// `TranStageAnalysis` without its `HighsScatterData`, which only the NLA
/// analysis reports read.
#[derive(Clone, Debug, Default)]
pub struct TranStageAnalysis {
    pub name_: String,
    pub num_decision_: HighsInt,
    pub num_wrong_original_sparse_decision_: HighsInt,
    pub num_wrong_original_hyper_decision_: HighsInt,
    pub num_wrong_new_sparse_decision_: HighsInt,
    pub num_wrong_new_hyper_decision_: HighsInt,
}

/// The number of threads the analysis sets up clocks for. The C++ takes
/// `highs::parallel::num_threads()`; the parallel layer is not ported yet, and
/// the timers only matter with `highs_analysis_level` set.
fn analysis_num_threads() -> HighsInt {
    1
}

pub struct HighsSimplexAnalysis {
    // SAFETY: points at the HighsTimer of the Highs that owns the HEkk that owns
    // this, set by HEkk before setup().
    pub timer_: *mut HighsTimer,

    pub thread_simplex_clocks: Vec<HighsTimerClock>,
    pub thread_factor_clocks: Vec<HighsTimerClock>,
    /// The C++ `pointer_serial_factor_clocks`: whether `thread_factor_clocks[0]`
    /// is the serial factor clock set.
    pub has_serial_factor_clocks: bool,

    pub numRow: HighsInt,
    pub numCol: HighsInt,
    pub numTot: HighsInt,
    pub model_name_: String,
    pub lp_name_: String,
    pub log_options: HighsLogOptions,
    pub analyse_lp_data: bool,
    pub analyse_simplex_summary_data: bool,
    pub analyse_simplex_runtime_data: bool,
    pub analyse_simplex_time: bool,
    pub analyse_factor_data: bool,
    pub analyse_factor_time: bool,
    pub analyse_simplex_data: bool,

    // Information for iteration logging
    pub simplex_strategy: HighsInt,
    pub edge_weight_mode: EdgeWeightMode,
    pub solve_phase: HighsInt,
    pub simplex_iteration_count: HighsInt,
    pub devex_iteration_count: HighsInt,
    pub pivotal_row_index: HighsInt,
    pub leaving_variable: HighsInt,
    pub entering_variable: HighsInt,
    pub rebuild_reason: HighsInt,
    pub rebuild_reason_string: String,
    pub reduced_rhs_value: f64,
    pub reduced_cost_value: f64,
    pub edge_weight: f64,
    pub edge_weight_error: f64,
    pub primal_delta: f64,
    pub primal_step: f64,
    pub dual_step: f64,
    pub pivot_value_from_column: f64,
    pub pivot_value_from_row: f64,
    pub factor_pivot_threshold: f64,
    pub numerical_trouble: f64,
    pub objective_value: f64,
    pub num_primal_infeasibility: HighsInt,
    pub num_dual_infeasibility: HighsInt,
    pub sum_primal_infeasibility: f64,
    pub sum_dual_infeasibility: f64,
    // Pass these through rather than computing them
    pub num_dual_phase_1_lp_dual_infeasibility: HighsInt,
    pub max_dual_phase_1_lp_dual_infeasibility: f64,
    pub sum_dual_phase_1_lp_dual_infeasibility: f64,
    pub num_devex_framework: HighsInt,
    pub col_aq_density: f64,
    pub row_ep_density: f64,
    pub row_ap_density: f64,
    pub row_DSE_density: f64,
    pub col_steepest_edge_density: f64,
    pub col_basic_feasibility_change_density: f64,
    pub row_basic_feasibility_change_density: f64,
    pub col_BFRT_density: f64,
    pub primal_col_density: f64,
    pub dual_col_density: f64,
    pub num_costly_DSE_iteration: HighsInt,
    pub costly_DSE_measure: f64,

    // Information for PAMI iteration logging
    pub multi_iteration_count: HighsInt,
    pub multi_chosen: HighsInt,
    pub multi_finished: HighsInt,
    pub min_concurrency: HighsInt,
    pub num_concurrency: HighsInt,
    pub max_concurrency: HighsInt,

    // Unused
    pub num_col_price: HighsInt,
    pub num_row_price: HighsInt,
    pub num_row_price_with_switch: HighsInt,

    pub num_primal_cycling_detections: HighsInt,
    pub num_dual_cycling_detections: HighsInt,

    pub num_quad_chuzc: HighsInt,
    pub num_heap_chuzc: HighsInt,
    pub sum_quad_chuzc_size: f64,
    pub sum_heap_chuzc_size: f64,
    pub max_quad_chuzc_size: HighsInt,
    pub max_heap_chuzc_size: HighsInt,

    pub num_improve_choose_column_row_call: HighsInt,
    pub num_remove_pivot_from_pack: HighsInt,

    pub num_correct_dual_primal_flip: HighsInt,
    pub min_correct_dual_primal_flip_dual_infeasibility: f64,
    pub max_correct_dual_primal_flip: f64,
    pub num_correct_dual_cost_shift: HighsInt,
    pub max_correct_dual_cost_shift_dual_infeasibility: f64,
    pub max_correct_dual_cost_shift: f64,
    pub net_num_single_cost_shift: HighsInt,
    pub num_single_cost_shift: HighsInt,
    pub max_single_cost_shift: f64,
    pub sum_single_cost_shift: f64,

    // Tolerances for analysis of TRAN stages - could be needed for
    // control if this is ever used!
    pub original_start_density_tolerance: Vec<f64>,
    pub new_start_density_tolerance: Vec<f64>,
    pub historical_density_tolerance: Vec<f64>,
    pub predicted_density_tolerance: Vec<f64>,
    pub tran_stage: Vec<TranStageAnalysis>,

    // Private in the C++
    pub num_dual_steepest_edge_weight_check: HighsInt,
    pub num_dual_steepest_edge_weight_reject: HighsInt,
    pub num_wrong_low_dual_steepest_edge_weight: HighsInt,
    pub num_wrong_high_dual_steepest_edge_weight: HighsInt,
    pub average_frequency_low_dual_steepest_edge_weight: f64,
    pub average_frequency_high_dual_steepest_edge_weight: f64,
    pub average_log_low_dual_steepest_edge_weight_error: f64,
    pub average_log_high_dual_steepest_edge_weight_error: f64,
    pub max_average_frequency_low_dual_steepest_edge_weight: f64,
    pub max_average_frequency_high_dual_steepest_edge_weight: f64,
    pub max_sum_average_frequency_extreme_dual_steepest_edge_weight: f64,
    pub max_average_log_low_dual_steepest_edge_weight_error: f64,
    pub max_average_log_high_dual_steepest_edge_weight_error: f64,
    pub max_sum_average_log_extreme_dual_steepest_edge_weight_error: f64,
    pub num_invert_report_since_last_header: HighsInt,
    pub num_iteration_report_since_last_header: HighsInt,
    pub highs_run_time: f64,
    pub last_user_log_time: f64,
    pub delta_user_log_time: f64,
    pub timeless_log: bool,

    pub average_concurrency: f64,
    pub average_fraction_of_possible_minor_iterations_performed: f64,
    pub sum_multi_chosen: HighsInt,
    pub sum_multi_finished: HighsInt,

    // Analysis of INVERT form
    pub num_invert: HighsInt,
    pub num_kernel: HighsInt,
    pub num_major_kernel: HighsInt,
    pub max_kernel_dim: f64,
    pub sum_kernel_dim: f64,
    pub running_average_kernel_dim: f64,
    pub sum_invert_fill_factor: f64,
    pub sum_kernel_fill_factor: f64,
    pub sum_major_kernel_fill_factor: f64,
    pub running_average_invert_fill_factor: f64,
    pub running_average_kernel_fill_factor: f64,
    pub running_average_major_kernel_fill_factor: f64,

    pub AnIterIt0: HighsInt,
    pub AnIterPrevIt: HighsInt,
    pub AnIterTraceNumRec: HighsInt,
    pub AnIterTraceIterDl: HighsInt,
    pub AnIterNumInvert: [HighsInt; kRebuildReasonCount as usize],
    pub AnIterNumEdWtIt: [HighsInt; EdgeWeightMode::kCount as usize],
}

impl Default for HighsSimplexAnalysis {
    fn default() -> Self {
        HighsSimplexAnalysis {
            timer_: std::ptr::null_mut(),
            thread_simplex_clocks: Vec::new(),
            thread_factor_clocks: Vec::new(),
            has_serial_factor_clocks: false,
            numRow: 0,
            numCol: 0,
            numTot: 0,
            model_name_: String::new(),
            lp_name_: String::new(),
            log_options: HighsLogOptions::default(),
            analyse_lp_data: false,
            analyse_simplex_summary_data: false,
            analyse_simplex_runtime_data: false,
            analyse_simplex_time: false,
            analyse_factor_data: false,
            analyse_factor_time: false,
            analyse_simplex_data: false,
            simplex_strategy: 0,
            edge_weight_mode: EdgeWeightMode::kSteepestEdge,
            solve_phase: 0,
            simplex_iteration_count: 0,
            devex_iteration_count: 0,
            pivotal_row_index: 0,
            leaving_variable: 0,
            entering_variable: 0,
            rebuild_reason: 0,
            rebuild_reason_string: String::new(),
            reduced_rhs_value: 0.0,
            reduced_cost_value: 0.0,
            edge_weight: 0.0,
            edge_weight_error: 0.0,
            primal_delta: 0.0,
            primal_step: 0.0,
            dual_step: 0.0,
            pivot_value_from_column: 0.0,
            pivot_value_from_row: 0.0,
            factor_pivot_threshold: 0.0,
            numerical_trouble: 0.0,
            objective_value: 0.0,
            num_primal_infeasibility: 0,
            num_dual_infeasibility: 0,
            sum_primal_infeasibility: 0.0,
            sum_dual_infeasibility: 0.0,
            num_dual_phase_1_lp_dual_infeasibility: 0,
            max_dual_phase_1_lp_dual_infeasibility: 0.0,
            sum_dual_phase_1_lp_dual_infeasibility: 0.0,
            num_devex_framework: 0,
            col_aq_density: 0.0,
            row_ep_density: 0.0,
            row_ap_density: 0.0,
            row_DSE_density: 0.0,
            col_steepest_edge_density: 0.0,
            col_basic_feasibility_change_density: 0.0,
            row_basic_feasibility_change_density: 0.0,
            col_BFRT_density: 0.0,
            primal_col_density: 0.0,
            dual_col_density: 0.0,
            num_costly_DSE_iteration: 0,
            costly_DSE_measure: 0.0,
            multi_iteration_count: 0,
            multi_chosen: 0,
            multi_finished: 0,
            min_concurrency: 0,
            num_concurrency: 0,
            max_concurrency: 0,
            num_col_price: 0,
            num_row_price: 0,
            num_row_price_with_switch: 0,
            num_primal_cycling_detections: 0,
            num_dual_cycling_detections: 0,
            num_quad_chuzc: 0,
            num_heap_chuzc: 0,
            sum_quad_chuzc_size: 0.0,
            sum_heap_chuzc_size: 0.0,
            max_quad_chuzc_size: 0,
            max_heap_chuzc_size: 0,
            num_improve_choose_column_row_call: 0,
            num_remove_pivot_from_pack: 0,
            num_correct_dual_primal_flip: 0,
            min_correct_dual_primal_flip_dual_infeasibility: kHighsInf,
            max_correct_dual_primal_flip: 0.0,
            num_correct_dual_cost_shift: 0,
            max_correct_dual_cost_shift_dual_infeasibility: 0.0,
            max_correct_dual_cost_shift: 0.0,
            net_num_single_cost_shift: 0,
            num_single_cost_shift: 0,
            max_single_cost_shift: 0.0,
            sum_single_cost_shift: 0.0,
            original_start_density_tolerance: Vec::new(),
            new_start_density_tolerance: Vec::new(),
            historical_density_tolerance: Vec::new(),
            predicted_density_tolerance: Vec::new(),
            tran_stage: Vec::new(),
            num_dual_steepest_edge_weight_check: 0,
            num_dual_steepest_edge_weight_reject: 0,
            num_wrong_low_dual_steepest_edge_weight: 0,
            num_wrong_high_dual_steepest_edge_weight: 0,
            average_frequency_low_dual_steepest_edge_weight: 0.0,
            average_frequency_high_dual_steepest_edge_weight: 0.0,
            average_log_low_dual_steepest_edge_weight_error: 0.0,
            average_log_high_dual_steepest_edge_weight_error: 0.0,
            max_average_frequency_low_dual_steepest_edge_weight: 0.0,
            max_average_frequency_high_dual_steepest_edge_weight: 0.0,
            max_sum_average_frequency_extreme_dual_steepest_edge_weight: 0.0,
            max_average_log_low_dual_steepest_edge_weight_error: 0.0,
            max_average_log_high_dual_steepest_edge_weight_error: 0.0,
            max_sum_average_log_extreme_dual_steepest_edge_weight_error: 0.0,
            num_invert_report_since_last_header: -1,
            num_iteration_report_since_last_header: -1,
            highs_run_time: 0.0,
            last_user_log_time: -kHighsInf,
            delta_user_log_time: 1e0,
            timeless_log: false,
            average_concurrency: 0.0,
            average_fraction_of_possible_minor_iterations_performed: 0.0,
            sum_multi_chosen: 0,
            sum_multi_finished: 0,
            num_invert: 0,
            num_kernel: 0,
            num_major_kernel: 0,
            max_kernel_dim: 0.0,
            sum_kernel_dim: 0.0,
            running_average_kernel_dim: 0.0,
            sum_invert_fill_factor: 0.0,
            sum_kernel_fill_factor: 0.0,
            sum_major_kernel_fill_factor: 0.0,
            running_average_invert_fill_factor: 1.0,
            running_average_kernel_fill_factor: 1.0,
            running_average_major_kernel_fill_factor: 1.0,
            AnIterIt0: 0,
            AnIterPrevIt: 0,
            AnIterTraceNumRec: 0,
            AnIterTraceIterDl: 0,
            AnIterNumInvert: [0; kRebuildReasonCount as usize],
            AnIterNumEdWtIt: [0; EdgeWeightMode::kCount as usize],
        }
    }
}

impl HighsSimplexAnalysis {
    pub fn setup(&mut self, lp_name: &str, lp: &HighsLp, options: &HighsOptions, simplex_iteration_count_: HighsInt) {
        // Copy Problem size
        self.numRow = lp.num_row_;
        self.numCol = lp.num_col_;
        self.numTot = self.numRow + self.numCol;
        self.model_name_ = lp.model_name_.clone();
        self.lp_name_ = lp_name.to_string();
        // Set up analysis logic short-cuts
        self.analyse_lp_data = kHighsAnalysisLevelModelData & options.highs_analysis_level != 0;
        self.analyse_simplex_summary_data = kHighsAnalysisLevelSolverSummaryData & options.highs_analysis_level != 0;
        self.analyse_simplex_runtime_data = kHighsAnalysisLevelSolverRuntimeData & options.highs_analysis_level != 0;
        self.analyse_factor_data = kHighsAnalysisLevelNlaData & options.highs_analysis_level != 0;
        self.analyse_simplex_data = self.analyse_simplex_summary_data || self.analyse_simplex_runtime_data;
        self.highs_run_time = 0.0;
        self.last_user_log_time = -kHighsInf;
        self.delta_user_log_time = 5e0;

        self.setup_simplex_time(options);
        self.setup_factor_time(options);

        // Copy tolerances from options
        self.AnIterIt0 = simplex_iteration_count_;
        self.messaging(&options.log_options);
        self.timeless_log = options.timeless_log;
        // Initialise the densities
        self.col_aq_density = 0.0;
        self.row_ep_density = 0.0;
        self.row_ap_density = 0.0;
        self.row_DSE_density = 0.0;
        self.col_steepest_edge_density = 0.0;
        self.col_basic_feasibility_change_density = 0.0;
        self.row_basic_feasibility_change_density = 0.0;
        self.col_BFRT_density = 0.0;
        self.primal_col_density = 0.0;
        // Set the row_dual_density to 1 since it's assumed all costs are at
        // least perturbed from zero, if not initially nonzero
        self.dual_col_density = 1.0;
        // Set up the data structures for scatter data
        let n = NUM_TRAN_STAGE_TYPE as usize;
        self.tran_stage.resize(n, TranStageAnalysis::default());
        let names = ["FTRAN lower", "FTRAN upper FT", "FTRAN upper", "BTRAN upper", "BTRAN upper FT", "BTRAN lower"];
        for (stage, name) in self.tran_stage.iter_mut().zip(names) {
            stage.name_ = name.to_string();
            stage.num_decision_ = 0;
            stage.num_wrong_original_sparse_decision_ = 0;
            stage.num_wrong_original_hyper_decision_ = 0;
            stage.num_wrong_new_sparse_decision_ = 0;
            stage.num_wrong_new_hyper_decision_ = 0;
        }
        self.original_start_density_tolerance.resize(n, 0.0);
        self.new_start_density_tolerance.resize(n, 0.0);
        self.historical_density_tolerance.resize(n, 0.0);
        self.predicted_density_tolerance.resize(n, 0.0);
        for t in 0..n {
            self.original_start_density_tolerance[t] = 0.05;
            self.new_start_density_tolerance[t] = 0.05;
        }
        self.historical_density_tolerance[TRAN_STAGE_FTRAN_LOWER as usize] = 0.15;
        self.historical_density_tolerance[TRAN_STAGE_FTRAN_UPPER as usize] = 0.10;
        self.historical_density_tolerance[TRAN_STAGE_BTRAN_UPPER as usize] = 0.10;
        self.historical_density_tolerance[TRAN_STAGE_BTRAN_LOWER as usize] = 0.15;
        self.predicted_density_tolerance[TRAN_STAGE_FTRAN_LOWER as usize] = 0.10;
        self.predicted_density_tolerance[TRAN_STAGE_FTRAN_UPPER as usize] = 0.10;
        self.predicted_density_tolerance[TRAN_STAGE_BTRAN_UPPER as usize] = 0.10;
        self.predicted_density_tolerance[TRAN_STAGE_BTRAN_LOWER as usize] = 0.10;

        // Initialise the measures used to analyse accuracy of steepest edge weights
        let dual_edge_weight_strategy = options.simplex_dual_edge_weight_strategy;
        if dual_edge_weight_strategy == kSimplexEdgeWeightStrategyChoose
            || dual_edge_weight_strategy == kSimplexEdgeWeightStrategySteepestEdge
        {
            self.num_dual_steepest_edge_weight_check = 0;
            self.num_dual_steepest_edge_weight_reject = 0;
            self.num_wrong_low_dual_steepest_edge_weight = 0;
            self.num_wrong_high_dual_steepest_edge_weight = 0;
            self.average_frequency_low_dual_steepest_edge_weight = 0.0;
            self.average_frequency_high_dual_steepest_edge_weight = 0.0;
            self.average_log_low_dual_steepest_edge_weight_error = 0.0;
            self.average_log_high_dual_steepest_edge_weight_error = 0.0;
            self.max_average_frequency_low_dual_steepest_edge_weight = 0.0;
            self.max_average_frequency_high_dual_steepest_edge_weight = 0.0;
            self.max_sum_average_frequency_extreme_dual_steepest_edge_weight = 0.0;
            self.max_average_log_low_dual_steepest_edge_weight_error = 0.0;
            self.max_average_log_high_dual_steepest_edge_weight_error = 0.0;
            self.max_sum_average_log_extreme_dual_steepest_edge_weight_error = 0.0;
        }
        self.num_devex_framework = 0;

        self.num_iteration_report_since_last_header = -1;
        self.num_invert_report_since_last_header = -1;

        // Set following to -1 to indicate that they are not known
        self.entering_variable = -1;
        self.pivotal_row_index = -1;

        // Set following to -1 to indicate that there's been no PAMI
        self.average_concurrency = -1.0;
        self.average_fraction_of_possible_minor_iterations_performed = -1.0;
        self.sum_multi_chosen = 0;
        self.sum_multi_finished = 0;

        if self.analyse_simplex_summary_data {
            // The summary analysis (AnIter records and value distributions) is
            // not ported: it only prints.
            self.AnIterPrevIt = simplex_iteration_count_;
            self.AnIterNumInvert = [0; kRebuildReasonCount as usize];
            self.num_col_price = 0;
            self.num_row_price = 0;
            self.num_row_price_with_switch = 0;
            self.num_primal_cycling_detections = 0;
            self.num_dual_cycling_detections = 0;
            self.num_quad_chuzc = 0;
            self.num_heap_chuzc = 0;
            self.sum_quad_chuzc_size = 0.0;
            self.sum_heap_chuzc_size = 0.0;
            self.max_quad_chuzc_size = 0;
            self.max_heap_chuzc_size = 0;
            self.num_improve_choose_column_row_call = 0;
            self.num_remove_pivot_from_pack = 0;
            self.num_correct_dual_primal_flip = 0;
            self.min_correct_dual_primal_flip_dual_infeasibility = kHighsInf;
            self.max_correct_dual_primal_flip = 0.0;
            self.num_correct_dual_cost_shift = 0;
            self.max_correct_dual_cost_shift_dual_infeasibility = 0.0;
            self.max_correct_dual_cost_shift = 0.0;
            self.net_num_single_cost_shift = 0;
            self.num_single_cost_shift = 0;
            self.max_single_cost_shift = 0.0;
            self.sum_single_cost_shift = 0.0;
            self.AnIterNumEdWtIt = [0; EdgeWeightMode::kCount as usize];
            self.AnIterTraceNumRec = 0;
            self.AnIterTraceIterDl = 1;
        }
    }

    fn new_clock_set(&self) -> Vec<HighsTimerClock> {
        (0..analysis_num_threads())
            .map(|_| HighsTimerClock { timer_pointer_: self.timer_, clock_: Vec::new() })
            .collect()
    }

    pub fn setup_simplex_time(&mut self, options: &HighsOptions) {
        self.analyse_simplex_time = kHighsAnalysisLevelSolverTime & options.highs_analysis_level != 0;
        if self.analyse_simplex_time {
            // Set up the thread clocks
            self.thread_simplex_clocks = self.new_clock_set();
            let simplex_timer = SimplexTimer;
            for clock in self.thread_simplex_clocks.iter_mut() {
                simplex_timer.initialise_simplex_clocks(clock);
            }
        }
    }

    pub fn setup_factor_time(&mut self, options: &HighsOptions) {
        self.analyse_factor_time = kHighsAnalysisLevelNlaTime & options.highs_analysis_level != 0;
        if self.analyse_factor_time {
            // Set up the thread clocks
            self.thread_factor_clocks = self.new_clock_set();
            self.has_serial_factor_clocks = true;
            let factor_timer = FactorTimer;
            for clock in self.thread_factor_clocks.iter_mut() {
                factor_timer.initialise_factor_clocks(clock);
            }
        } else {
            self.has_serial_factor_clocks = false;
        }
    }

    /// The C++ `pointer_serial_factor_clocks`.
    pub fn pointer_serial_factor_clocks(&self) -> Option<&HighsTimerClock> {
        if self.has_serial_factor_clocks { self.thread_factor_clocks.first() } else { None }
    }

    pub fn messaging(&mut self, log_options_: &HighsLogOptions) {
        self.log_options = log_options_.clone();
    }

    fn simplex_clock(&self, simplex_clock: HighsInt, thread_id: HighsInt) -> (&HighsTimerClock, usize) {
        let clock = &self.thread_simplex_clocks[thread_id as usize];
        let i = clock.clock_[simplex_clock as usize];
        (clock, i as usize)
    }

    pub fn simplex_timer_start(&mut self, simplex_clock: HighsInt) {
        self.simplex_timer_start_thread(simplex_clock, 0);
    }

    pub fn simplex_timer_start_thread(&mut self, simplex_clock: HighsInt, thread_id: HighsInt) {
        if !self.analyse_simplex_time {
            return;
        }
        let (clock, i) = self.simplex_clock(simplex_clock, thread_id);
        // SAFETY: see timer_.
        unsafe { (*clock.timer_pointer_).start(i as HighsInt) };
    }

    pub fn simplex_timer_stop(&mut self, simplex_clock: HighsInt) {
        self.simplex_timer_stop_thread(simplex_clock, 0);
    }

    pub fn simplex_timer_stop_thread(&mut self, simplex_clock: HighsInt, thread_id: HighsInt) {
        if !self.analyse_simplex_time {
            return;
        }
        let (clock, i) = self.simplex_clock(simplex_clock, thread_id);
        // SAFETY: see timer_.
        unsafe { (*clock.timer_pointer_).stop(i as HighsInt) };
    }

    pub fn simplex_timer_running(&self, simplex_clock: HighsInt) -> bool {
        if !self.analyse_simplex_time {
            return false;
        }
        let (clock, i) = self.simplex_clock(simplex_clock, 0);
        // SAFETY: see timer_.
        unsafe { (&*clock.timer_pointer_).clock_start[i] < 0.0 }
    }

    pub fn simplex_timer_num_call(&self, simplex_clock: HighsInt) -> HighsInt {
        if !self.analyse_simplex_time {
            return -1;
        }
        let (clock, i) = self.simplex_clock(simplex_clock, 0);
        // SAFETY: see timer_.
        unsafe { (&*clock.timer_pointer_).clock_num_call[i] }
    }

    pub fn simplex_timer_read(&self, simplex_clock: HighsInt) -> f64 {
        if !self.analyse_simplex_time {
            return -1.0;
        }
        let (clock, i) = self.simplex_clock(simplex_clock, 0);
        // SAFETY: see timer_.
        unsafe { (*clock.timer_pointer_).read(i as HighsInt) }
    }

    /// One thread, so thread 0's factor clocks.
    pub fn get_thread_factor_timer_clock_pointer(&self) -> Option<&HighsTimerClock> {
        if self.analyse_factor_time { self.thread_factor_clocks.first() } else { None }
    }

    // Reports and analysis records: see the module comment.
    pub fn iteration_report(&mut self) {}
    pub fn invert_report(&mut self) {}
    pub fn invert_report_header(&mut self, _header: bool) {}
    pub fn user_invert_report(&mut self, _force: bool) {}
    pub fn user_invert_report_header(&mut self, _header: bool, _force: bool) {}
    pub fn iteration_record(&mut self) {}
    pub fn iteration_record_major(&mut self) {}
    pub fn operation_record_before(&mut self, _operation_type: HighsInt, _vector: &HVector, _historical_density: f64) {}
    pub fn operation_record_before_count(&mut self, _operation_type: HighsInt, _current_count: HighsInt, _historical_density: f64) {}
    pub fn operation_record_after(&mut self, _operation_type: HighsInt, _vector: &HVector) {}
    pub fn operation_record_after_count(&mut self, _operation_type: HighsInt, _result_count: HighsInt) {}
    pub fn summary_report(&mut self) {}
    pub fn summary_report_factor(&self) {}
    pub fn report_simplex_timer(&self) {}
    pub fn report_factor_timer(&mut self) {}
    pub fn update_invert_form_data(&mut self, _factor: &HFactor) {}
    pub fn report_invert_form_data(&self) {}
    pub fn dual_steepest_edge_weight_error(&mut self, _computed_edge_weight: f64, _updated_edge_weight: f64) {}

    pub fn num_invert(&self) -> HighsInt {
        self.num_invert
    }
}

//! Port of `highs/simplex/HighsSimplexAnalysis.cpp`, `highs/simplex/HighsSimplexAnalysis.h`.
use crate::io::highs_io::{HighsLogOptions, c_format_g, highs_log_dev, highs_log_user};
use crate::lp_data::h_const::*;
use crate::lp_data::highs_analysis::HighsTimerClock;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::parallel::highs_parallel::{num_threads, thread_num};
use crate::simplex::simplex_const::*;
use crate::simplex::simplex_timer::SimplexTimer;
use crate::util::factor_timer::FactorTimer;
use crate::util::h_factor::HFactor;
use crate::util::h_factor_const::*;
use crate::util::h_vector::HVector;
use crate::util::highs_int::HighsInt;
use crate::util::highs_timer::HighsTimer;
use crate::util::highs_utils::{
    HighsScatterData, HighsValueDistribution, initialise_scatter_data, initialise_value_distribution, predict_from_scatter_data,
    regress_scatter_data, update_scatter_data, update_value_distribution,
};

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

#[derive(Clone, Debug, Default)]
pub struct TranStageAnalysis {
    pub name_: String,
    pub rhs_density_: HighsScatterData,
    pub num_decision_: HighsInt,
    pub num_wrong_original_sparse_decision_: HighsInt,
    pub num_wrong_original_hyper_decision_: HighsInt,
    pub num_wrong_new_sparse_decision_: HighsInt,
    pub num_wrong_new_hyper_decision_: HighsInt,
}

#[derive(Default, Clone, Copy)]
pub struct AnIterTraceRec {
    pub iteration: HighsInt,
    pub time: f64,
    pub multi: f64,
    pub density: [f64; kNumSimplexNlaOperation as usize],
    pub costly_dse: f64,
    pub simplex_strategy: HighsInt,
    pub edge_weight_mode: EdgeWeightMode,
}

#[derive(Default)]
pub struct AnIterOpRec {
    pub name: &'static str,
    pub hyper_cancel: f64,
    pub hyper_tran: f64,
    pub result_dim: HighsInt,
    pub num_call: HighsInt,
    pub num_hyper_op: HighsInt,
    pub num_hyper_result: HighsInt,
    pub sum_log10_result_density: f64,
    pub density: HighsValueDistribution,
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
    pub AnIterTrace: Vec<AnIterTraceRec>,
    pub AnIterOp: Vec<AnIterOpRec>,
    pub primal_step_distribution: HighsValueDistribution,
    pub dual_step_distribution: HighsValueDistribution,
    pub simplex_pivot_distribution: HighsValueDistribution,
    pub factor_pivot_threshold_distribution: HighsValueDistribution,
    pub numerical_trouble_distribution: HighsValueDistribution,
    pub edge_weight_error_distribution: HighsValueDistribution,
    pub cleanup_primal_step_distribution: HighsValueDistribution,
    pub cleanup_dual_step_distribution: HighsValueDistribution,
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
            AnIterTrace: Vec::new(),
            AnIterOp: Vec::new(),
            primal_step_distribution: HighsValueDistribution::default(),
            dual_step_distribution: HighsValueDistribution::default(),
            simplex_pivot_distribution: HighsValueDistribution::default(),
            factor_pivot_threshold_distribution: HighsValueDistribution::default(),
            numerical_trouble_distribution: HighsValueDistribution::default(),
            edge_weight_error_distribution: HighsValueDistribution::default(),
            cleanup_primal_step_distribution: HighsValueDistribution::default(),
            cleanup_dual_step_distribution: HighsValueDistribution::default(),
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
            initialise_scatter_data(20, &mut stage.rhs_density_);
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
            self.AnIterPrevIt = simplex_iteration_count_;
            self.AnIterOp.clear();
            for (k, name) in [
                "BTRAN Full",
                "PRICE Full",
                "BTRAN BcFsCg",
                "PRICE BcFsCg",
                "BTRAN e_p",
                "PRICE a_p",
                "FTRAN",
                "FTRAN BFRT",
                "FTRAN DSE",
                "BTRAN PSE",
            ]
            .into_iter()
            .enumerate()
            {
                let (hyper_cancel, hyper_tran, result_dim) = match k as HighsInt {
                    kSimplexNlaPriceAp | kSimplexNlaPriceBasicFeasibilityChange | kSimplexNlaPriceFull => (1.0, 1.0, self.numCol),
                    kSimplexNlaBtranEp | kSimplexNlaBtranBasicFeasibilityChange | kSimplexNlaBtranFull => {
                        (kHyperCancel, kHyperBtranU, self.numRow)
                    }
                    _ => (kHyperCancel, kHyperFtranL, self.numRow),
                };
                let mut op = AnIterOpRec { name, hyper_cancel, hyper_tran, result_dim, ..Default::default() };
                initialise_value_distribution("", "density ", 1e-8, 1.0, 10.0, &mut op.density);
                self.AnIterOp.push(op);
            }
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
            self.AnIterTrace = vec![AnIterTraceRec::default(); kAnIterTraceMaxNumRec as usize + 2];
            self.AnIterTrace[0].iteration = self.AnIterIt0;
            // SAFETY: see timer_.
            self.AnIterTrace[0].time = unsafe { (*self.timer_).get_wall_time() };
            initialise_value_distribution("Primal step summary", "", 1e-16, 1e16, 10.0, &mut self.primal_step_distribution);
            initialise_value_distribution("Dual step summary", "", 1e-16, 1e16, 10.0, &mut self.dual_step_distribution);
            initialise_value_distribution("Simplex pivot summary", "", 1e-8, 1e16, 10.0, &mut self.simplex_pivot_distribution);
            initialise_value_distribution(
                "Factor pivot threshold summary",
                "",
                kMinPivotThreshold,
                kMaxPivotThreshold,
                kPivotThresholdChangeFactor,
                &mut self.factor_pivot_threshold_distribution,
            );
            initialise_value_distribution("Numerical trouble summary", "", 1e-16, 1.0, 10.0, &mut self.numerical_trouble_distribution);
            initialise_value_distribution("Edge weight error summary", "", 1e-16, 1.0, 10.0, &mut self.edge_weight_error_distribution);
            initialise_value_distribution(
                "Cleanup primal change summary",
                "",
                1e-16,
                1e16,
                10.0,
                &mut self.cleanup_primal_step_distribution,
            );
            initialise_value_distribution(
                "Cleanup dual step summary",
                "",
                1e-16,
                1e16,
                10.0,
                &mut self.cleanup_dual_step_distribution,
            );
        }
    }

    fn new_clock_set(&self) -> Vec<HighsTimerClock> {
        (0..num_threads()).map(|_| HighsTimerClock { timer_pointer_: self.timer_, clock_: Vec::new() }).collect()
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

    pub fn get_thread_factor_timer_clock_pointer(&self) -> Option<&HighsTimerClock> {
        if self.analyse_factor_time { Some(&self.thread_factor_clocks[thread_num() as usize]) } else { None }
    }

    pub fn iteration_report(&mut self) {
        if self.log_options.log_dev_level < kIterationReportLogType as HighsInt {
            return;
        }
        if !(0..=49).contains(&self.num_iteration_report_since_last_header) {
            self.iteration_report_header(true);
            self.num_iteration_report_since_last_header = 0;
        }
        self.iteration_report_header(false);
    }

    fn iteration_report_header(&mut self, header: bool) {
        let dual = self.dual_algorithm();
        if !header && (if dual { self.pivotal_row_index } else { self.entering_variable }) < 0 {
            return;
        }
        let mut line = self.report_algorithm_phase(header);
        line += &self.report_iteration_objective(header);
        if self.analyse_simplex_runtime_data {
            line += &self.report_density(header);
            if header {
                line += "     EnC     LvC     LvR        ThDu        ThPr        DlPr       NumCk          Aa";
            } else {
                line += &format!(" {:7} {:7} {:7}", self.entering_variable, self.leaving_variable, self.pivotal_row_index);
                let field = |x| format!(" {:>11}", c_format_g(x, 4));
                if self.pivotal_row_index < 0 {
                    line += &format!("{}{}{:36}", field(self.dual_step), field(self.primal_step), "");
                } else if self.entering_variable < 0 {
                    line += &format!("{:24}{}{:24}", "", field(self.primal_delta), "");
                } else {
                    for v in
                        [self.dual_step, self.primal_step, self.primal_delta, self.numerical_trouble, self.pivot_value_from_column]
                    {
                        line += &field(v);
                    }
                }
            }
            line += &self.report_infeasibility(header);
        }
        highs_log_dev(&self.log_options, kIterationReportLogType, &(line + "\n"));
        if !header {
            self.num_iteration_report_since_last_header += 1;
        }
    }

    pub fn invert_report(&mut self) {
        if self.log_options.log_dev_level == 0 {
            self.user_invert_report(false);
            return;
        }
        if !(0..=49).contains(&self.num_invert_report_since_last_header) || self.num_iteration_report_since_last_header >= 0 {
            self.invert_report_header(true);
            self.num_invert_report_since_last_header = 0;
        }
        self.invert_report_header(false);
        if self.rebuild_reason == 0 {
            self.num_iteration_report_since_last_header = -1;
        }
    }

    pub fn invert_report_header(&mut self, header: bool) {
        let mut line = self.report_algorithm_phase(header);
        line += &self.report_iteration_objective(header);
        if self.analyse_simplex_runtime_data {
            if self.simplex_strategy == kSimplexStrategyDualMulti {
                if header {
                    line += " Concurr.  Multi";
                } else {
                    if self.num_concurrency > 0 {
                        line += &format!(" {:2}|{:2}|{:2}", self.min_concurrency, self.num_concurrency, self.max_concurrency);
                    } else {
                        line += "   |  |  ";
                    }
                    let fraction = self.average_fraction_of_possible_minor_iterations_performed;
                    if fraction >= 0.0 {
                        line += &format!("   {:3}%", (100.0 * fraction) as HighsInt);
                    } else {
                        line += "       ";
                    }
                }
            }
            line += &self.report_density(header);
        }
        line += &self.report_infeasibility(header);
        if !header {
            line += " ";
            line += &self.rebuild_reason_string;
            self.num_invert_report_since_last_header += 1;
        }
        highs_log_dev(&self.log_options, HighsLogType::kInfo, &(line + "\n"));
    }

    pub fn user_invert_report(&mut self, force: bool) {
        if self.last_user_log_time < 0.0 {
            self.user_invert_report_header(true, force);
        }
        self.user_invert_report_header(false, force);
    }

    pub fn user_invert_report_header(&mut self, header: bool, force: bool) {
        self.highs_run_time = if self.timeless_log {
            self.highs_run_time + 1.0
        } else {
            // SAFETY: see timer_.
            unsafe { (*self.timer_).read(0) }
        };
        if !force && self.highs_run_time < self.last_user_log_time + self.delta_user_log_time {
            return;
        }
        let mut line = self.report_iteration_objective(header);
        line += &self.report_infeasibility(header);
        if !header && !self.timeless_log {
            if cfg!(debug_assertions) {
                line += &format!(" {:>15}s", c_format_g(self.highs_run_time, 8));
            } else {
                line += &format!(" {:.1}s", self.highs_run_time);
            }
        }
        highs_log_user(&self.log_options, HighsLogType::kInfo, &(line + "\n"));
        if !header {
            self.last_user_log_time = self.highs_run_time;
        }
        if self.highs_run_time > 200.0 * self.delta_user_log_time {
            self.delta_user_log_time *= 10.0;
        }
    }

    fn dual_algorithm(&self) -> bool {
        matches!(self.simplex_strategy, kSimplexStrategyDual | kSimplexStrategyDualTasks | kSimplexStrategyDualMulti)
    }

    fn report_algorithm_phase(&self, header: bool) -> String {
        if header {
            return "     ".into();
        }
        format!("{}Ph{}", if self.dual_algorithm() { "Du" } else { "Pr" }, self.solve_phase)
    }

    fn report_iteration_objective(&self, header: bool) -> String {
        if header {
            return "  Iteration        Objective    ".into();
        }
        let mut objective = format!("{:.10e}", self.objective_value);
        if let Some((mantissa, exponent)) = objective.split_once('e') {
            objective = format!("{mantissa}e{:+03}", exponent.parse::<i32>().unwrap());
        }
        format!(" {:10} {:>20}", self.simplex_iteration_count, objective)
    }

    fn report_infeasibility(&self, header: bool) -> String {
        if header {
            return " Infeasibilities num(sum)".into();
        }
        if self.num_primal_infeasibility <= kHighsIllegalInfeasibilityCount
            || self.sum_primal_infeasibility >= kHighsIllegalInfeasibilityMeasure
        {
            return String::new();
        }
        let label = if self.solve_phase == 1 { "Ph1" } else { "Pr" };
        let mut line = format!(" {label}: {}({})", self.num_primal_infeasibility, c_format_g(self.sum_primal_infeasibility, 6));
        if self.sum_dual_infeasibility > 0.0 {
            line += &format!("; Du: {}({})", self.num_dual_infeasibility, c_format_g(self.sum_dual_infeasibility, 6));
        }
        line
    }

    fn report_density(&self, header: bool) -> String {
        let steepest = self.edge_weight_mode == EdgeWeightMode::kSteepestEdge;
        if header {
            return format!(" C_Aq R_Ep R_Ap{}", if steepest { " S_Ed" } else { "     " });
        }
        let edge = if !steepest {
            0.0
        } else if self.simplex_strategy == kSimplexStrategyPrimal {
            self.col_steepest_edge_density
        } else {
            self.row_DSE_density
        };
        let mut line = String::new();
        for v in [self.col_aq_density, self.row_ep_density, self.row_ap_density, edge] {
            line += &Self::report_one_density(v);
        }
        line
    }

    fn report_one_density(v: f64) -> String {
        let density = if v > 0.0 { (-2.0 * v.ln() / 10.0_f64.ln()) as HighsInt } else { 99 };
        if density > -99 { format!(" {density:4}") } else { "     ".into() }
    }

    pub fn predict_end_density(&self, stage: HighsInt, start: f64, end: &mut f64) -> bool {
        predict_from_scatter_data(&self.tran_stage[stage as usize].rhs_density_, start, end, false)
    }

    pub fn after_tran_stage(
        &mut self,
        stage: HighsInt,
        start: f64,
        end: f64,
        _historical: f64,
        predicted: f64,
        original_sparse: bool,
        new_sparse: bool,
    ) {
        let s = &mut self.tran_stage[stage as usize];
        if predicted > 0.0 {
            s.num_decision_ += 1;
            if end <= 0.1 {
                s.num_wrong_original_sparse_decision_ += original_sparse as HighsInt;
                s.num_wrong_new_sparse_decision_ += new_sparse as HighsInt;
            } else {
                s.num_wrong_original_hyper_decision_ += (!original_sparse) as HighsInt;
                s.num_wrong_new_hyper_decision_ += (!new_sparse) as HighsInt;
            }
        }
        update_scatter_data(start, end, &mut s.rhs_density_);
        regress_scatter_data(&mut s.rhs_density_);
    }

    pub fn iteration_record(&mut self) {
        debug_assert!(self.analyse_simplex_summary_data);
        let iteration = self.simplex_iteration_count;
        if self.rebuild_reason > 0 {
            self.AnIterNumInvert[self.rebuild_reason as usize] += 1;
        }
        if iteration > self.AnIterPrevIt {
            self.AnIterNumEdWtIt[self.edge_weight_mode as usize] += iteration - self.AnIterPrevIt;
        }
        if iteration == self.AnIterTrace[self.AnIterTraceNumRec as usize].iteration + self.AnIterTraceIterDl {
            if self.AnIterTraceNumRec == kAnIterTraceMaxNumRec {
                for i in 1..=kAnIterTraceMaxNumRec as usize / 2 {
                    self.AnIterTrace[i] = self.AnIterTrace[2 * i];
                }
                self.AnIterTraceNumRec /= 2;
                self.AnIterTraceIterDl *= 2;
            } else {
                self.record_trace();
            }
        }
        self.AnIterPrevIt = iteration;
        update_value_distribution(self.primal_step, &mut self.cleanup_primal_step_distribution);
        update_value_distribution(self.dual_step, &mut self.cleanup_dual_step_distribution);
        update_value_distribution(self.primal_step, &mut self.primal_step_distribution);
        update_value_distribution(self.dual_step, &mut self.dual_step_distribution);
        update_value_distribution(self.pivot_value_from_column, &mut self.simplex_pivot_distribution);
        update_value_distribution(self.factor_pivot_threshold, &mut self.factor_pivot_threshold_distribution);
        if self.numerical_trouble >= 0.0 {
            update_value_distribution(self.numerical_trouble, &mut self.numerical_trouble_distribution);
        }
        update_value_distribution(self.edge_weight_error, &mut self.edge_weight_error_distribution);
    }

    pub fn iteration_record_major(&mut self) {
        debug_assert!(self.analyse_simplex_summary_data && self.multi_chosen > 0);
        self.sum_multi_chosen += self.multi_chosen;
        self.sum_multi_finished += self.multi_finished;
        let update = |old: f64, value: f64| {
            if old < 0.0 { value } else { kRunningAverageMultiplier * value + (1.0 - kRunningAverageMultiplier) * old }
        };
        self.average_fraction_of_possible_minor_iterations_performed = update(
            self.average_fraction_of_possible_minor_iterations_performed,
            self.multi_finished as f64 / self.multi_chosen as f64,
        );
        self.average_concurrency = update(self.average_concurrency, self.num_concurrency as f64);
    }

    pub fn operation_record_before(&mut self, operation_type: HighsInt, vector: &HVector, historical_density: f64) {
        debug_assert!(self.analyse_simplex_summary_data);
        self.operation_record_before_count(operation_type, vector.count, historical_density);
    }

    pub fn operation_record_before_count(&mut self, operation_type: HighsInt, current_count: HighsInt, historical_density: f64) {
        let current_density = current_count as f64 / self.numRow as f64;
        let op = &mut self.AnIterOp[operation_type as usize];
        op.num_call += 1;
        if current_density <= op.hyper_cancel && historical_density <= op.hyper_tran {
            op.num_hyper_op += 1;
        }
    }

    pub fn operation_record_after(&mut self, operation_type: HighsInt, vector: &HVector) {
        debug_assert!(self.analyse_simplex_summary_data);
        self.operation_record_after_count(operation_type, vector.count);
    }

    pub fn operation_record_after_count(&mut self, operation_type: HighsInt, result_count: HighsInt) {
        let op = &mut self.AnIterOp[operation_type as usize];
        let density = result_count as f64 / op.result_dim as f64;
        if density <= kHyperResult {
            op.num_hyper_result += 1;
        }
        if density > 0.0 {
            op.sum_log10_result_density += density.ln() / 10.0_f64.ln();
        }
        update_value_distribution(density, &mut op.density);
    }

    fn record_trace(&mut self) {
        self.AnIterTraceNumRec += 1;
        let rec = &mut self.AnIterTrace[self.AnIterTraceNumRec as usize];
        rec.iteration = self.simplex_iteration_count;
        // SAFETY: see timer_.
        rec.time = unsafe { (*self.timer_).get_wall_time() };
        rec.multi = self.average_fraction_of_possible_minor_iterations_performed.max(0.0);
        rec.density[kSimplexNlaFtran as usize] = self.col_aq_density;
        rec.density[kSimplexNlaBtranEp as usize] = self.row_ep_density;
        rec.density[kSimplexNlaPriceAp as usize] = self.row_ap_density;
        rec.density[kSimplexNlaFtranBfrt as usize] = self.col_aq_density;
        if self.edge_weight_mode == EdgeWeightMode::kSteepestEdge {
            rec.density[kSimplexNlaFtranDse as usize] = self.row_DSE_density;
            rec.density[kSimplexNlaBtranPse as usize] = self.col_steepest_edge_density;
            rec.costly_dse = self.costly_DSE_measure;
        } else {
            rec.density[kSimplexNlaFtranDse as usize] = 0.0;
            rec.costly_dse = 0.0;
        }
        rec.simplex_strategy = self.simplex_strategy;
        rec.edge_weight_mode = self.edge_weight_mode;
    }

    pub fn summary_report(&mut self) {
        use crate::util::highs_utils::log_value_distribution;
        debug_assert!(self.analyse_simplex_summary_data);
        let n = self.simplex_iteration_count - self.AnIterIt0;
        if n <= 0 {
            return;
        }
        let g = |v| c_format_g(v, 6);
        println!("\nAnalysis of {n} iterations ({} to {})", self.AnIterIt0 + 1, self.simplex_iteration_count);
        let names = ["Dan", "Dvx", "DSE", "XXX"];
        for i in (0..EdgeWeightMode::kCount as usize).rev() {
            let count = self.AnIterNumEdWtIt[i];
            if count > 0 {
                println!("{} for {count:12} ({:3}%) iterations", names[i], 100 * count / n);
            }
        }
        for op in &self.AnIterOp {
            let calls = op.num_call;
            println!("\n{:<10} performed {calls} times", op.name);
            if calls == 0 {
                continue;
            }
            let density = 10.0_f64.powf(op.sum_log10_result_density / calls as f64);
            let nnz = (density * op.result_dim as f64) as HighsInt;
            println!("{:12} hyper-sparse operations ({:3}%)", op.num_hyper_op, 100 * op.num_hyper_op / calls);
            println!("{:12} hyper-sparse results    ({:3}%)", op.num_hyper_result, 100 * op.num_hyper_result / calls);
            println!("{:>12} density of result ({nnz} / {} nonzeros)", g(density), op.result_dim);
            log_value_distribution(&self.log_options, &op.density, op.result_dim);
        }
        let inverts = self.AnIterNumInvert[1..].iter().sum::<HighsInt>();
        if inverts > 0 {
            println!("\nInvert    performed {inverts} times: average frequency = {}", n / inverts);
            for (reason, label) in [
                (kRebuildReasonUpdateLimitReached, "update limit reached"),
                (kRebuildReasonSyntheticClockSaysInvert, "pseudo-clock"),
                (kRebuildReasonPossiblyOptimal, "possibly optimal"),
                (kRebuildReasonPossiblyPrimalUnbounded, "possibly primal unbounded"),
                (kRebuildReasonPossiblyDualUnbounded, "possibly dual unbounded"),
                (kRebuildReasonPossiblySingularBasis, "possibly singular basis"),
                (kRebuildReasonPrimalInfeasibleInPrimalSimplex, "primal infeasible in primal simplex"),
            ] {
                let count = self.AnIterNumInvert[reason as usize];
                if count > 0 {
                    println!("{count:12} ({:3}%) Invert operations due to {label}", 100 * count / inverts);
                }
            }
        }
        let prices = self.num_col_price + self.num_row_price + self.num_row_price_with_switch;
        if prices > 0 {
            println!("\n{prices:12} Price operations:");
            for (count, label) in [
                (self.num_col_price, "Col Price"),
                (self.num_row_price, "Row Price"),
                (self.num_row_price_with_switch, "Row PriceWSw"),
            ] {
                println!("{count:12} {label:<15}({:3}%)", 100 * count / prices);
            }
        }
        println!(
            "\n{:12} ({:3}%) costly DSE        iterations",
            self.num_costly_DSE_iteration,
            100 * self.num_costly_DSE_iteration / n
        );
        if self.num_devex_framework != 0 {
            println!("\nDevex summary\n{:12} Devex frameworks", self.num_devex_framework);
            println!(
                "{:12} average number of iterations",
                self.AnIterNumEdWtIt[EdgeWeightMode::kDevex as usize] / self.num_devex_framework
            );
        }
        let (pr, du) = (self.num_primal_cycling_detections, self.num_dual_cycling_detections);
        if pr + du != 0 {
            print!("\nCycling detected {} times:", pr + du);
            if pr != 0 {
                print!("{pr} in primal simplex");
            }
            if pr != 0 && du != 0 {
                print!("; ");
            }
            if du != 0 {
                print!("{du} in dual simplex");
            }
            println!();
        }
        let avg = |sum: f64, count: HighsInt| if count == 0 { 0 } else { (sum / count as f64) as HighsInt };
        let quad = avg(self.sum_quad_chuzc_size, self.num_quad_chuzc);
        let heap = avg(self.sum_heap_chuzc_size, self.num_heap_chuzc);
        if self.num_quad_chuzc + self.num_heap_chuzc != 0 {
            println!("\nQuad/heap CHUZC summary");
            for (label, count, mean, max) in [
                ("quad", self.num_quad_chuzc, quad, self.max_quad_chuzc_size),
                ("heap", self.num_heap_chuzc, heap, self.max_heap_chuzc_size),
            ] {
                if count != 0 {
                    println!("{count:12} {label} CHUZC: average / max = {mean} / {max}");
                }
            }
        }
        println!(
            "\ngrepQuadHeapChuzc,{},{}, {}, ,{quad},{}, {}, ,{heap},{}",
            self.model_name_,
            self.lp_name_,
            self.num_quad_chuzc,
            self.max_quad_chuzc_size,
            self.num_heap_chuzc,
            self.max_heap_chuzc_size
        );
        if self.num_improve_choose_column_row_call >= 0 {
            println!("\nDual_CHUZC: Number of improve CHUZC row calls =  {}", self.num_improve_choose_column_row_call);
            println!("Dual_CHUZC: Number of pivots removed from pack = {}", self.num_remove_pivot_from_pack);
        } else {
            debug_assert_eq!(self.num_remove_pivot_from_pack, 0);
        }
        let flips = self.num_correct_dual_primal_flip;
        let shifts = self.num_correct_dual_cost_shift;
        let single = self.num_single_cost_shift;
        if flips + shifts + single != 0 {
            println!("\nFlip/shift summary");
        }
        if flips != 0 {
            println!(
                "{flips:12}   correct dual primal flips (max = {}) for min dual infeasibility = {}",
                g(self.max_correct_dual_primal_flip),
                g(self.min_correct_dual_primal_flip_dual_infeasibility)
            );
        }
        if shifts != 0 {
            println!(
                "{shifts:12}   correct dual  cost shifts (max = {}) for max dual infeasibility = {}",
                g(self.max_correct_dual_cost_shift),
                g(self.max_correct_dual_cost_shift_dual_infeasibility)
            );
        }
        if single != 0 {
            println!(
                "{single:12}   single        cost shifts (sum / max = {} / {})",
                g(self.sum_single_cost_shift),
                g(self.max_single_cost_shift)
            );
        }
        println!(
            "\ngrepFlipShift,{},{},{flips},{},{},{shifts},{},{},{single},{},{}",
            self.model_name_,
            self.lp_name_,
            g(self.max_correct_dual_primal_flip),
            g(self.min_correct_dual_primal_flip_dual_infeasibility),
            g(self.max_correct_dual_cost_shift),
            g(self.max_correct_dual_cost_shift_dual_infeasibility),
            g(self.sum_single_cost_shift),
            g(self.max_single_cost_shift)
        );
        if self.sum_multi_chosen > 0 {
            println!("\nPAMI summary: for average of {} threads ", c_format_g(self.average_concurrency, 1));
            println!("{:12} Major iterations\n{:12} Minor iterations", self.multi_iteration_count, self.sum_multi_finished);
            println!(
                "{:12} Total rows chosen: performed {:3}% of possible minor iterations\n",
                self.sum_multi_chosen,
                100 * self.sum_multi_finished / self.sum_multi_chosen
            );
        }
        highs_log_dev(&self.log_options, HighsLogType::kInfo, "\nCost perturbation summary\n");
        for d in [
            &self.primal_step_distribution,
            &self.dual_step_distribution,
            &self.simplex_pivot_distribution,
            &self.factor_pivot_threshold_distribution,
            &self.numerical_trouble_distribution,
            &self.edge_weight_error_distribution,
            &self.cleanup_primal_step_distribution,
            &self.cleanup_dual_step_distribution,
        ] {
            log_value_distribution(&self.log_options, d, 0);
        }
        if self.AnIterTraceIterDl < 100 {
            return;
        }
        let extra = self.simplex_iteration_count > self.AnIterTrace[self.AnIterTraceNumRec as usize].iteration;
        if extra {
            self.record_trace();
        }
        let trace = &self.AnIterTrace[..=self.AnIterTraceNumRec as usize];
        let multi = trace[1..].iter().any(|r| r.multi.abs() > 0.0);
        let dse = trace[1..].iter().any(|r| r.density[kSimplexNlaFtranDse as usize].abs() > 0.0);
        let pse = trace[1..].iter().any(|r| r.density[kSimplexNlaBtranPse as usize].abs() > 0.0);
        println!("\n Iteration speed analysis");
        print!("        Iter (      FmIter:      ToIter)      Time      Iter/sec ");
        if multi {
            print!("| PAMI ");
        }
        print!("| C_Aq R_Ep R_Ap ");
        if dse {
            print!(" DSE ");
        }
        if pse {
            print!(" PSE ");
        }
        print!("| EdWt ");
        if dse {
            print!("| CostlyDse");
        }
        println!();
        for pair in trace.windows(2) {
            let (from, to) = (&pair[0], &pair[1]);
            let elapsed = to.time - from.time;
            let count = to.iteration - from.iteration;
            let speed = if elapsed > 0.0 { (count as f64 / elapsed) as HighsInt } else { 0 };
            print!("{count:12} ({:12}:{:12}) {elapsed:9.4}  {speed:12} ", from.iteration, to.iteration);
            if multi {
                print!("|  {:3} ", (100.0 * to.multi) as HighsInt);
            }
            print!("|");
            for k in [kSimplexNlaFtran, kSimplexNlaBtranEp, kSimplexNlaPriceAp] {
                print!("{}", Self::report_one_density(to.density[k as usize]));
            }
            if dse {
                print!("{}", Self::report_one_density(to.density[kSimplexNlaFtranDse as usize]));
            }
            print!(" |  {} ", names[to.edge_weight_mode as usize]);
            if dse {
                print!("|     {}", Self::report_one_density(to.costly_dse));
            }
            println!();
        }
        println!();
        if extra {
            self.AnIterTraceNumRec -= 1;
        }
    }

    pub fn summary_report_factor(&self) {
        for stage in &self.tran_stage {
            crate::util::highs_utils::print_scatter_data_regression_comparison(&stage.name_, &stage.rhs_density_);
            if stage.num_decision_ == 0 {
                return;
            }
            println!("Of {:10} Sps/Hyper decisions made using regression:", stage.num_decision_);
            println!(
                "   {:10} wrong sparseTRAN; {:10} wrong hyperTRAN: using original logic",
                stage.num_wrong_original_sparse_decision_, stage.num_wrong_original_hyper_decision_
            );
            println!(
                "   {:10} wrong sparseTRAN; {:10} wrong hyperTRAN: using new      logic",
                stage.num_wrong_new_sparse_decision_, stage.num_wrong_new_hyper_decision_
            );
        }
    }

    pub fn report_simplex_timer(&self) {
        debug_assert!(self.analyse_simplex_time);
        SimplexTimer.report_simplex_inner_clock(&self.thread_simplex_clocks[0], -1.0);
    }

    pub fn report_factor_timer(&mut self) {
        use crate::util::factor_timer::*;
        debug_assert!(self.analyse_factor_time);
        let report = |clocks: &HighsTimerClock| {
            // SAFETY: see timer_.
            let timer = unsafe { &*clocks.timer_pointer_ };
            let clock = |i: HighsInt| clocks.clock_[i as usize];
            let list = |stamp, indices: &[HighsInt]| {
                let total = timer.read(clock(FactorInvert)) + timer.read(clock(FactorFtran)) + timer.read(clock(FactorBtran));
                let ids: Vec<_> = indices.iter().copied().map(clock).collect();
                timer.report_on_tolerance(stamp, &ids, total, 1e-8);
            };
            list("FactorLevel0", &[FactorInvert, FactorReinvert, FactorFtran, FactorBtran]);
            list(
                "FactorLevel1",
                &[
                    FactorInvertSimple,
                    FactorInvertKernel,
                    FactorInvertDeficient,
                    FactorInvertFinish,
                    FactorFtranLower,
                    FactorFtranUpper,
                    FactorBtranLower,
                    FactorBtranUpper,
                ],
            );
            list(
                "FactorLevel2",
                &[
                    FactorInvertSimple,
                    FactorInvertKernel,
                    FactorInvertDeficient,
                    FactorInvertFinish,
                    FactorFtranLowerAPF,
                    FactorFtranLowerDse,
                    FactorFtranLowerSps,
                    FactorFtranLowerHyper,
                    FactorFtranUpperFT,
                    FactorFtranUpperMPF,
                    FactorFtranUpperDse,
                    FactorFtranUpperSps0,
                    FactorFtranUpperSps1,
                    FactorFtranUpperSps2,
                    FactorFtranUpperHyper0,
                    FactorFtranUpperHyper1,
                    FactorFtranUpperHyper2,
                    FactorFtranUpperHyper3,
                    FactorFtranUpperHyper4,
                    FactorFtranUpperHyper5,
                    FactorFtranUpperPF,
                    FactorBtranLowerDse,
                    FactorBtranLowerSps,
                    FactorBtranLowerHyper,
                    FactorBtranLowerAPF,
                    FactorBtranUpperPF,
                    FactorBtranUpperDse,
                    FactorBtranUpperSps,
                    FactorBtranUpperHyper,
                    FactorBtranUpperFT,
                    FactorBtranUpperMPF,
                ],
            );
        };
        let threads = self.thread_factor_clocks.len();
        for (i, clock) in self.thread_factor_clocks.iter().enumerate() {
            println!("reportFactorTimer: HFactor clocks for thread {i} / {}", threads - 1);
            report(clock);
        }
        if threads > 1 {
            let mut all = HighsTimerClock { timer_pointer_: self.timer_, clock_: Vec::new() };
            FactorTimer.initialise_factor_clocks(&mut all);
            // SAFETY: the solver owns the timer and the worker solves have finished.
            let timer = unsafe { &mut *self.timer_ };
            for clocks in &self.thread_factor_clocks {
                for (&dest, &src) in all.clock_.iter().zip(&clocks.clock_) {
                    timer.clock_num_call[dest as usize] += timer.clock_num_call[src as usize];
                    timer.clock_time[dest as usize] += timer.clock_time[src as usize];
                }
            }
            println!("reportFactorTimer: HFactor clocks for all {threads} threads");
            report(&all);
        }
    }

    pub fn update_invert_form_data(&mut self, factor: &HFactor) {
        debug_assert!(self.analyse_factor_data && factor.basis_matrix_num_el != 0);
        self.num_invert += 1;
        let fill = factor.invert_num_el as f64 / factor.basis_matrix_num_el as f64;
        self.sum_invert_fill_factor += fill;
        self.running_average_invert_fill_factor = 0.95 * self.running_average_invert_fill_factor + 0.05 * fill;
        if factor.kernel_dim != 0 {
            let dim = factor.kernel_dim as f64 / self.numRow as f64;
            self.num_kernel += 1;
            self.max_kernel_dim = dim.max(self.max_kernel_dim);
            self.sum_kernel_dim += dim;
            self.running_average_kernel_dim = 0.95 * self.running_average_kernel_dim + 0.05 * dim;
            let kernel_el = factor.invert_num_el - (factor.basis_matrix_num_el - factor.kernel_num_el) - factor.kernel_dim;
            debug_assert_ne!(factor.kernel_num_el, 0);
            let fill = kernel_el as f64 / (factor.kernel_num_el + factor.kernel_dim) as f64;
            self.sum_kernel_fill_factor += fill;
            self.running_average_kernel_fill_factor = 0.95 * self.running_average_kernel_fill_factor + 0.05 * fill;
            if dim > 0.1 {
                self.num_major_kernel += 1;
                self.sum_major_kernel_fill_factor += fill;
                self.running_average_major_kernel_fill_factor = 0.95 * self.running_average_major_kernel_fill_factor + 0.05 * fill;
            }
        }
    }

    pub fn report_invert_form_data(&self) {
        debug_assert!(self.analyse_factor_data);
        let g = |v| c_format_g(v, 6);
        let average = |sum: f64, n: HighsInt| if n == 0 { String::new() } else { g(sum / n as f64) };
        println!(
            "grep_kernel,{},{},{},{},{},{},{},{},{}{},{},{},{},{},{}",
            self.model_name_,
            self.lp_name_,
            self.num_invert,
            self.num_kernel,
            self.num_major_kernel,
            average(self.sum_kernel_dim, self.num_kernel),
            g(self.running_average_kernel_dim),
            g(self.max_kernel_dim),
            if self.num_invert != 0 { "Fill-in," } else { "" },
            average(self.sum_invert_fill_factor, self.num_invert),
            average(self.sum_kernel_fill_factor, self.num_kernel),
            average(self.sum_major_kernel_fill_factor, self.num_major_kernel),
            g(self.running_average_invert_fill_factor),
            g(self.running_average_kernel_fill_factor),
            g(self.running_average_major_kernel_fill_factor)
        );
    }

    pub fn dual_steepest_edge_weight_error(&mut self, computed: f64, updated: f64) {
        self.num_dual_steepest_edge_weight_check += 1;
        if !(updated >= kAcceptDseWeightThreshold * computed) {
            self.num_dual_steepest_edge_weight_reject += 1;
        }
        let low = updated < computed;
        let error = if low { computed / updated } else { updated / computed };
        let average = if low {
            &mut self.average_log_low_dual_steepest_edge_weight_error
        } else {
            &mut self.average_log_high_dual_steepest_edge_weight_error
        };
        *average = 0.99 * *average + 0.01 * error.ln();
        let low_frequency =
            0.99 * self.average_frequency_low_dual_steepest_edge_weight + 0.01 * (low && error > 4.0) as HighsInt as f64;
        let high_frequency =
            0.99 * self.average_frequency_high_dual_steepest_edge_weight + 0.01 * (!low && error > 4.0) as HighsInt as f64;
        self.average_frequency_low_dual_steepest_edge_weight = low_frequency;
        self.average_frequency_high_dual_steepest_edge_weight = high_frequency;
        self.max_average_frequency_low_dual_steepest_edge_weight =
            self.max_average_frequency_low_dual_steepest_edge_weight.max(low_frequency);
        self.max_average_frequency_high_dual_steepest_edge_weight =
            self.max_average_frequency_high_dual_steepest_edge_weight.max(high_frequency);
        self.max_sum_average_frequency_extreme_dual_steepest_edge_weight =
            self.max_sum_average_frequency_extreme_dual_steepest_edge_weight.max(low_frequency + high_frequency);
        let low_log = self.average_log_low_dual_steepest_edge_weight_error;
        let high_log = self.average_log_high_dual_steepest_edge_weight_error;
        self.max_average_log_low_dual_steepest_edge_weight_error =
            self.max_average_log_low_dual_steepest_edge_weight_error.max(low_log);
        self.max_average_log_high_dual_steepest_edge_weight_error =
            self.max_average_log_high_dual_steepest_edge_weight_error.max(high_log);
        self.max_sum_average_log_extreme_dual_steepest_edge_weight_error =
            self.max_sum_average_log_extreme_dual_steepest_edge_weight_error.max(low_log + high_log);
    }

    pub fn num_invert(&self) -> HighsInt {
        self.num_invert
    }
}

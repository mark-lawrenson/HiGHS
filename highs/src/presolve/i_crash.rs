//! Port of `highs/presolve/ICrash.cpp`, `highs/presolve/ICrash.h`.
use super::i_crash_util::*;
use crate::io::highs_io::{HighsLogOptions, c_format_g, highs_log_user};
use crate::lp_data::{
    h_const::HighsLogType, h_struct::HighsSolution, highs_lp::HighsLp,
    highs_lp_utils::calculate_row_values_quad_solution, highs_status::HighsStatus,
};
use crate::util::highs_utils::get_norm2;
use ICrashStrategy::*;
use std::time::Instant;

const kExitTolerance: f64 = 1e-8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ICrashStrategy {
    #[default]
    kPenalty,
    kAdmm,
    kICA,
    kUpdatePenalty,
    kUpdateAdmm,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ICrashIterationDetails {
    pub num: i32,
    pub weight: f64,
    pub lambda_norm_2: f64,

    pub lp_objective: f64,
    pub quadratic_objective: f64,
    pub residual_norm_2: f64,

    pub time: f64,
}

/// The C++ default-initialises this struct, leaving its numbers unset; here
/// they start at zero.
#[derive(Clone, Debug, Default)]
pub struct ICrashInfo {
    pub num_iterations: i32,

    pub final_lp_objective: f64,
    pub final_quadratic_objective: f64,
    pub final_residual_norm_2: f64,

    pub starting_weight: f64,
    pub final_weight: f64,

    pub details: Vec<ICrashIterationDetails>,
    pub x_values: Vec<f64>,

    pub total_time: f64,
}

#[derive(Clone, Debug, Default)]
pub struct ICrashOptions {
    pub dualize: bool,
    pub strategy: ICrashStrategy,
    pub starting_weight: f64,
    pub iterations: crate::util::highs_int::HighsInt,
    pub approximate_minimization_iterations: crate::util::highs_int::HighsInt,
    pub exact: bool,
    /// gets ignored if exact is set to true
    pub breakpoints: bool,
    pub log_options: HighsLogOptions,
}

pub fn parse_i_crash_strategy(strategy: &str) -> Option<ICrashStrategy> {
    match strategy.trim().to_ascii_lowercase().as_str() {
        "penalty" => Some(kPenalty),
        "admm" => Some(kAdmm),
        "ica" => Some(kICA),
        "update_penalty" => Some(kUpdatePenalty),
        "update_admm" => Some(kUpdateAdmm),
        _ => None,
    }
}

struct Quadratic {
    lp: HighsLp,
    xk: HighsSolution,
    lambda: Vec<f64>,
    mu: f64,
}

impl Quadratic {
    fn update(&mut self, num: i32, time: f64) -> ICrashIterationDetails {
        let lp_objective = vector_product(&self.lp.col_cost_, &self.xk.col_value);
        calculate_row_values_quad_solution(&self.lp, &mut self.xk, -1);
        let residual = update_residual(&self.lp, &self.xk, false);
        let residual_norm_2 = get_norm2(&residual);
        let mut quadratic_objective = lp_objective;
        quadratic_objective += vector_product(&self.lambda, &residual);
        quadratic_objective += vector_product(&residual, &residual) / (2. * self.mu);
        ICrashIterationDetails {
            num,
            time,
            weight: self.mu,
            lambda_norm_2: get_norm2(&self.lambda),
            lp_objective,
            quadratic_objective,
            residual_norm_2,
        }
    }

    fn update_parameters(&mut self, strategy: ICrashStrategy, iteration: i32) {
        if iteration == 1 {
            return;
        }
        match strategy {
            kPenalty => self.mu *= 0.1,
            kICA | kUpdatePenalty | kUpdateAdmm if iteration % 3 == 0 => self.mu *= 0.1,
            kICA => {
                for (lambda, r) in self.lambda.iter_mut().zip(update_residual(&self.lp, &self.xk, true)) {
                    *lambda = self.mu * r;
                }
            }
            kUpdateAdmm => {
                calculate_row_values_quad_solution(&self.lp, &mut self.xk, -1);
                for (lambda, r) in self.lambda.iter_mut().zip(update_residual(&self.lp, &self.xk, false)) {
                    *lambda += self.mu * r;
                }
            }
            kUpdatePenalty | kAdmm => {}
        }
    }

    fn solve_subproblem(&mut self, options: &ICrashOptions) -> bool {
        let ica = match options.strategy {
            kICA | kUpdatePenalty | kUpdateAdmm => true,
            kPenalty => {
                calculate_row_values_quad_solution(&self.lp, &mut self.xk, -1);
                false
            }
            kAdmm => {
                highs_log_user(
                    &options.log_options,
                    HighsLogType::kInfo,
                    "ICrashError: not implemented yet.\n",
                );
                return false;
            }
        };
        let mut residual = update_residual(&self.lp, &self.xk, ica);
        let mut objective = 0.;
        for _ in 0..options.approximate_minimization_iterations {
            for col in 0..self.lp.num_col_ as usize {
                if self.lp.a_matrix_.start_[col] == self.lp.a_matrix_.start_[col + 1] {
                    continue;
                }
                minimize_component(
                    col,
                    self.mu,
                    ica.then_some(self.lambda.as_slice()),
                    &self.lp,
                    &mut objective,
                    &mut residual,
                    &mut self.xk,
                );
                debug_assert!(!ica || (objective - vector_product(&self.lp.col_cost_, &self.xk.col_value)).abs() < 1e8);
            }
            debug_assert!(
                !ica || (get_norm2(&residual) - get_norm2(&update_residual(&self.lp, &self.xk, true))).abs() < 1e8
            );
        }
        true
    }
}

pub fn call_i_crash(lp: &HighsLp, options: &ICrashOptions, result: &mut ICrashInfo) -> HighsStatus {
    use crate::ipm::ipx::control::scientific;
    let log = |message: &str| highs_log_user(&options.log_options, HighsLogType::kInfo, message);
    if options.exact || options.breakpoints {
        log(if options.exact {
            "ICrashError: exact subproblem solution not available at the moment.\n"
        } else if options.dualize {
            "ICrashError: breakpoints does not support dualize option.\n"
        } else {
            "ICrashError: breakpoints not implemented yet.\n"
        });
        return HighsStatus::kError;
    }
    debug_assert!(lp.a_matrix_.is_colwise());
    let mut lp = lp.clone();
    convert_to_minimization(&mut lp);
    let strategy = match options.strategy {
        kPenalty => "Penalty",
        kAdmm => "ADMM",
        kICA => "ICA",
        kUpdatePenalty => "UpdatePenalty",
        kUpdateAdmm => "UpdateAdmm",
    };
    log(&format!(
        "ICrashOptions \ndualize: {}\nstrategy: {strategy}\nstarting_weight: {}\niterations: {}\napproximate_minimization_iterations: {}\nbreakpoints: {}\n\n",
        options.dualize,
        scientific(options.starting_weight, 0, 6),
        options.iterations,
        options.approximate_minimization_iterations,
        options.breakpoints
    ));
    let mut data = Quadratic {
        xk: initialize(&lp),
        lambda: vec![0.; lp.num_row_ as usize],
        lp,
        mu: options.starting_weight,
    };
    let initial = data.update(0, 0.);
    log(&format!(
        "Iteration   0: objective {:3.2} residual {}\n",
        initial.lp_objective,
        scientific(initial.residual_norm_2, 5, 2)
    ));
    let mut details = vec![initial];
    let start = Instant::now();
    for iteration in 1..=options.iterations {
        data.update_parameters(options.strategy, iteration as i32);
        let start_iteration = Instant::now();
        if !data.solve_subproblem(options) {
            return HighsStatus::kError;
        }
        let d = data.update(iteration as i32, start_iteration.elapsed().as_secs_f64());
        log(&format!(
            "Iter {iteration:3}, mu {}, c'x {}, res {}, quad_obj {}\n",
            c_format_g(data.mu, 6),
            scientific(d.lp_objective, 0, 5),
            scientific(d.residual_norm_2, 0, 5),
            scientific(d.quadratic_objective, 0, 5)
        ));
        details.push(d);
        if d.residual_norm_2 < kExitTolerance {
            log(&format!(
                "Solution feasible within exit tolerance: {}\n",
                c_format_g(kExitTolerance, 6)
            ));
            break;
        }
        if d.residual_norm_2 > 5. * initial.residual_norm_2 {
            log("Residual growing too large: exit iCrash\n");
            return HighsStatus::kError;
        }
    }
    let last = *details.last().unwrap();
    *result = ICrashInfo {
        num_iterations: last.num,
        final_lp_objective: last.lp_objective,
        final_quadratic_objective: last.quadratic_objective,
        final_residual_norm_2: last.residual_norm_2,
        starting_weight: initial.weight,
        final_weight: last.weight,
        details,
        x_values: data.xk.col_value,
        total_time: start.elapsed().as_secs_f64(),
    };
    log(&format!(
        "\nICrash finished successfully after: {} sec.\n",
        c_format_g(result.total_time, 3)
    ));
    HighsStatus::kOk
}

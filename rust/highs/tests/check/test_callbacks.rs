//! Port of `check/TestCallbacks.cpp`.
use highs::highs_api::highs::Highs;
use highs::io::highs_io::*;
use highs::lp_data::{
    h_const::*,
    h_struct::HighsSolution,
    highs_callback::*,
    highs_callback_struct::*,
    highs_lp::HighsLp,
    highs_options::{hipo_available, kHiPdlpString, kHipoString, kIpxString},
    highs_status::HighsStatus::*,
};
use std::{
    ffi::{c_char, c_void},
    ptr::null_mut,
    sync::{Arc, Mutex},
};

fn quiet() -> Highs {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h
}
fn no_presolve() -> Highs {
    let mut h = quiet();
    h.set_option_value("presolve", kHighsOffString);
    h
}

const SIMPLEX_FREQUENCY: i32 = 5;
fn user_interrupt_callback(
    kind: i32,
    _: &str,
    out: &HighsCallbackOutput,
    input: &mut HighsCallbackInput,
    data: *mut c_void,
) {
    if kind == kCallbackMipImprovingSolution {
        assert!(!data.is_null());
        // SAFETY: highs_callback_mip_improving owns the objective throughout run.
        let previous = unsafe { &mut *data.cast::<f64>() };
        assert!(*previous >= out.objective_function_value);
        *previous = out.objective_function_value;
    } else if kind == kCallbackSimplexInterrupt {
        // SAFETY: highs_callback_simplex_interrupt keeps this count alive throughout run.
        let first = unsafe { *data.cast::<i32>() };
        assert_eq!((out.simplex_iteration_count - first) % SIMPLEX_FREQUENCY, 0);
        input.user_interrupt = out.simplex_iteration_count > 30;
    } else {
        if !data.is_null() {
            assert_eq!(data as usize, 99);
        }
        match kind {
            kCallbackIpmInterrupt => input.user_interrupt = out.ipm_iteration_count > 5,
            kCallbackPdlpInterrupt => input.user_interrupt = out.pdlp_iteration_count > 1,
            kCallbackMipInterrupt => input.user_interrupt = out.objective_function_value < 610.,
            _ => (),
        }
    }
}

#[test]
fn my_callback_logging() {
    let printed = Arc::new(Mutex::new(String::new()));
    let sink = printed.clone();
    let mut log = HighsLogOptions::default();
    log.clear();
    log.output_flag = true;
    log.log_to_console = false;
    log.log_dev_level = kHighsLogDevLevelInfo;
    log.user_callback = Some(Arc::new(move |_, message, _| {
        *sink.lock().unwrap() = message.to_owned();
    }));
    log.user_callback_active = true;
    highs_log_dev(&log, HighsLogType::kInfo, "Hi HiGHS!");
    assert_eq!(*printed.lock().unwrap(), "Hi HiGHS!");
    printed.lock().unwrap().clear();
    highs_log_dev(&log, HighsLogType::kVerbose, "Hi HiGHS!");
    assert!(printed.lock().unwrap().is_empty());
    let long = "H".repeat(kIoBufferSize as usize - 2);
    highs_log_dev(&log, HighsLogType::kInfo, &long);
    assert!(printed.lock().unwrap().starts_with("HHHH"));
    assert!(printed.lock().unwrap().len() <= kIoBufferSize as usize);
    highs_log_user(&log, HighsLogType::kInfo, "Hello HiGHS!\n");
    assert!(printed.lock().unwrap().len() > 9);
    assert_eq!(*printed.lock().unwrap(), "Hello HiGHS!\n");
    highs_log_user(&log, HighsLogType::kWarning, &long);
    assert!(printed.lock().unwrap().contains("HHHH"));
    assert!(printed.lock().unwrap().len() <= kIoBufferSize as usize);
}
#[test]
fn highs_callback_logging() {
    let mut h = quiet();
    h.set_callback(Box::new(user_interrupt_callback), 99usize as *mut c_void);
    h.start_callback(kCallbackLogging);
    h.read_model(&crate::instance("avgas.mps"));
    h.run();
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_solution_basis_logging() {
    let mut h = quiet();
    h.read_model(&crate::instance("avgas.mps"));
    h.run();
    h.set_callback(Box::new(user_interrupt_callback), 99usize as *mut c_void);
    h.start_callback(kCallbackLogging);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn highs_exception_then_solve_again() {
    let throwing = |h: &mut Highs| {
        let flag = Arc::new(Mutex::new(true));
        let active = flag.clone();
        h.set_callback(
            Box::new(move |_, message, _, _, _| {
                if *active.lock().unwrap() && message.contains("Solving the presolved LP") {
                    panic!("test exception");
                }
            }),
            null_mut(),
        );
        h.start_callback(kCallbackLogging);
        h.read_model(&crate::instance("adlittle.mps"));
        flag
    };
    for strategy in [0, 5] {
        let mut h = Highs::new();
        h.set_option_value("log_to_console", false);
        h.set_option_value("solver_select_strategy", strategy);
        let flag = throwing(&mut h);
        h.change_col_cost(0, kHighsInf);
        assert_eq!(h.run(), kError);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kSolveError);
        assert_eq!(h.get_options().solver, kHighsChooseString);
        assert_eq!(h.get_lp().col_cost_[0], kHighsInf);
        *flag.lock().unwrap() = false;
        assert_eq!(h.run(), kOk);
        assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
        assert_eq!(h.get_info().ipm_iteration_count > 0, strategy == 5);
        Highs::reset_thread_scheduler(true);
    }
    let mut h = Highs::new();
    h.set_option_value("log_to_console", false);
    throwing(&mut h);
    let mut lp = h.get_lp().clone();
    lp.mods_.save_inf_cost_variable_index = vec![0];
    lp.mods_.save_inf_cost_variable_cost = vec![kHighsInf];
    lp.mods_.save_inf_cost_variable_lower = vec![-5.];
    lp.mods_.save_inf_cost_variable_upper = vec![kHighsInf];
    h.pass_model(lp.clone());
    assert_eq!(h.run(), kError);
    assert_eq!(h.get_lp().col_cost_[0], lp.col_cost_[0]);
    assert_eq!(h.get_lp().col_lower_[0], lp.col_lower_[0]);
    Highs::reset_thread_scheduler(true);
}
fn interrupted(h: &mut Highs) {
    assert_eq!(h.run(), kWarning);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kInterrupt);
}
#[test]
fn highs_callback_simplex_interrupt() {
    let mut first = 0i32;
    let mut h = quiet();
    h.set_option_value("simplex_callback_frequency", SIMPLEX_FREQUENCY);
    h.set_callback(Box::new(user_interrupt_callback), (&raw mut first).cast());
    h.start_callback(kCallbackSimplexInterrupt);
    h.read_model(&crate::instance("adlittle.mps"));
    interrupted(&mut h);
    assert!(h.get_info().simplex_iteration_count > 30);
    assert_eq!(h.get_info().simplex_iteration_count % SIMPLEX_FREQUENCY, 0);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_ipm_interrupt() {
    let mut h = quiet();
    h.set_callback(Box::new(user_interrupt_callback), null_mut());
    h.start_callback(kCallbackIpmInterrupt);
    let path = crate::instance("adlittle.mps");
    h.read_model(&path);
    h.set_option_value("solver", kIpxString);
    interrupted(&mut h);
    assert_eq!(h.get_info().ipm_iteration_count, 6);
    h.read_model(&path);
    if hipo_available() {
        assert_eq!(h.set_option_value("solver", kHipoString), kOk);
        interrupted(&mut h);
        assert_eq!(h.get_info().ipm_iteration_count, 6);
    }
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_pdlp_interrupt() {
    let mut h = no_presolve();
    h.set_option_value("solver", kHiPdlpString);
    h.set_callback(Box::new(user_interrupt_callback), null_mut());
    h.start_callback(kCallbackPdlpInterrupt);
    h.read_model(&crate::instance("adlittle.mps"));
    interrupted(&mut h);
    assert!(h.get_info().pdlp_iteration_count > 1);
    assert!(h.get_solution().value_valid);
    assert!(
        h.get_solution()
            .col_value
            .iter()
            .fold(0.0_f64, |m, x| m.max(x.abs()))
            > 0.
    );
    h.stop_callback(kCallbackPdlpInterrupt);
    h.clear_solver();
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_mip_interrupt() {
    let mut h = no_presolve();
    h.set_callback(Box::new(user_interrupt_callback), null_mut());
    h.start_callback(kCallbackMipInterrupt);
    h.read_model(&crate::instance("egout.mps"));
    interrupted(&mut h);
    assert!(h.get_info().objective_function_value > 568.1007);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_mip_improving() {
    let mut previous = kHighsInf;
    let mut h = no_presolve();
    h.set_callback(
        Box::new(user_interrupt_callback),
        (&raw mut previous).cast(),
    );
    h.start_callback(kCallbackMipImprovingSolution);
    h.read_model(&crate::instance("egout.mps"));
    h.run();
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_mip_data() {
    let mut h = no_presolve();
    h.set_callback(
        Box::new(|kind, _, _, _, _| {
            assert!(matches!(
                kind,
                kCallbackMipInterrupt | kCallbackMipLogging | kCallbackMipImprovingSolution
            ))
        }),
        null_mut(),
    );
    h.start_callback(kCallbackMipImprovingSolution);
    h.start_callback(kCallbackMipLogging);
    h.read_model(&crate::instance("egout.mps"));
    h.run();
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_mip_solution() {
    let mut h = no_presolve();
    h.read_model(&crate::instance("egout.mps"));
    let mut lp = h.get_lp().clone();
    let mut data = (lp.num_col_, lp.integrality_.as_mut_ptr());
    h.set_callback(Box::new(|_, _, _, _, _| {}), (&raw mut data).cast());
    h.start_callback(kCallbackMipSolution);
    h.run();
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_mip_cut_pool() {
    let mut h = quiet();
    h.read_model(&crate::instance("flugpl.mps"));
    h.set_callback(Box::new(|_, _, _, _, _| {}), null_mut());
    h.start_callback(kCallbackMipGetCutPool);
    h.run();
    Highs::reset_thread_scheduler(true);
}

fn run_mip_user_solution_test(
    callback: fn(&HighsCallbackOutput, &mut HighsCallbackInput, f64, &[f64]),
) {
    let mut h = quiet();
    h.set_option_value("mip_rel_gap", 0);
    for (origin, model) in ["p0548", "flugpl", "gt2", "egout", "sp150x300d"]
        .into_iter()
        .enumerate()
    {
        h.read_model(&crate::instance(&format!("{model}.mps")));
        h.run();
        let optimal = h.get_solution().col_value.clone();
        let obj = h.get_info().objective_function_value;
        h.clear_solver();
        h.set_callback(
            Box::new(move |_, _, out, input, _| {
                if out.external_solution_query_origin == origin as i32 {
                    callback(out, input, obj, &optimal);
                }
            }),
            null_mut(),
        );
        h.start_callback(kCallbackMipUserSolution);
        h.run();
        h.stop_callback(kCallbackMipUserSolution);
        assert!(
            (h.get_info().objective_function_value - obj).abs() / 1.0_f64.max(obj.abs()) < 1e-12
        );
    }
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_mip_user_solution() {
    run_mip_user_solution_test(|out, input, obj, optimal| {
        if out.mip_primal_bound > obj {
            input.user_has_solution = true;
            input.user_solution = optimal.to_vec();
        }
    });
}
#[test]
fn highs_callback_mip_user_set_solution() {
    run_mip_user_solution_test(|_, input, _, optimal| {
        input.set_solution(optimal.len() as i32, optimal);
    });
}
#[test]
fn highs_callback_mip_user_set_partial_solution() {
    run_mip_user_solution_test(|_, input, _, optimal| {
        let index: Vec<_> = (0..optimal.len() as i32).step_by(2).collect();
        let values: Vec<_> = optimal.iter().step_by(2).copied().collect();
        input.set_solution_by_index(index.len() as i32, &index, &values);
        input.repair_solution();
    });
}
#[test]
fn highs_callback_mip_user_solution_c() {
    unsafe extern "C" fn callback(
        kind: i32,
        _: *const c_char,
        _: *const HighsCallbackDataOut,
        input: *mut HighsCallbackDataIn,
        data: *mut c_void,
    ) {
        assert!(!data.is_null());
        if kind == kCallbackMipLogging || kind == kCallbackMipInterrupt {
            // SAFETY: HighsCallback supplies the mutable input for this callback invocation.
            unsafe {
                (*input).user_interrupt = 1;
            }
        }
    }
    let mut data = 5.5f64;
    let mut h = no_presolve();
    h.read_model(&crate::instance("egout.mps"));
    h.set_c_callback(Some(callback), (&raw mut data).cast());
    h.start_callback(kCallbackMipSolution);
    h.run();
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_qpasm() {
    let mut h = quiet();
    h.read_model(&crate::instance("primal1.mps"));
    h.set_callback(
        Box::new(|kind, _, out, input, _| {
            if kind == kCallbackQpInterrupt {
                input.user_interrupt = out.qpasm_iteration_count > 5;
            }
        }),
        null_mut(),
    );
    h.start_callback(kCallbackQpFirstFeasiblePoint);
    h.start_callback(kCallbackQpInterrupt);
    h.run();
    assert_eq!(h.get_info().qp_iteration_count, 6);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3340() {
    let mut cost = vec![0.; 41];
    let mut lower = vec![0.; 41];
    let mut index = vec![0; 40];
    let mut weight = vec![0.; 40];
    for i in 0..40 {
        cost[i] = -((10 + (i * 37) % 23) as f64);
        index[i] = i as i32;
        weight[i] = (5 + (i * 53) % 19) as f64;
    }
    cost[40] = 1e6;
    lower[40] = 1.;
    let mut h = quiet();
    h.set_option_value("mip_heuristic_effort", 0.0);
    h.set_option_value("mip_heuristic_run_feasibility_jump", false);
    h.add_cols(41, &cost, &lower, &[1.; 41], 0, &[], &[], &[]);
    h.change_cols_integrality_by_range(0, 39, &[HighsVarType::kInteger; 40]);
    h.add_row(-kHighsInf, 97., 40, &index, &weight);
    h.run();
    let solution = h.get_solution().col_value.clone();
    let optimum = h.get_info().objective_function_value;
    h.clear_solver();
    let mut start = HighsSolution::default();
    start.col_value = vec![0.; 41];
    start.col_value[0] = 1.;
    start.col_value[40] = 1.;
    h.set_solution(&start);
    let bounds = Arc::new(Mutex::new(Vec::new()));
    let queries = bounds.clone();
    h.set_callback(
        Box::new(move |_, _, out, input, _| {
            if queries.lock().unwrap().is_empty() {
                input.user_has_solution = true;
                input.user_solution = solution.clone();
            }
            queries.lock().unwrap().push(out.mip_primal_bound);
        }),
        null_mut(),
    );
    h.start_callback(kCallbackMipUserSolution);
    h.run();
    for &bound in bounds.lock().unwrap().iter().skip(1) {
        assert_eq!(bound, optimum);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3821() {
    for mode in 0..5 {
        let mut h = no_presolve();
        let mut lp = HighsLp::default();
        lp.num_col_ = 2;
        lp.num_row_ = 1;
        lp.col_cost_ = vec![1.; 2];
        lp.col_lower_ = vec![0.; 2];
        lp.col_upper_ = vec![10.; 2];
        lp.row_lower_ = vec![3.];
        lp.row_upper_ = vec![kHighsInf];
        lp.a_matrix_.start_ = vec![0, 1, 2];
        lp.a_matrix_.index_ = vec![0, 0];
        lp.a_matrix_.value_ = vec![1.; 2];
        lp.integrality_ = vec![HighsVarType::kInteger; 2];
        assert_eq!(h.pass_model(lp), kOk);
        let result = Arc::new(Mutex::new(None));
        let saved = result.clone();
        let mut first = true;
        h.set_callback(
            Box::new(move |_, _, _, input, _| {
                if saved.lock().unwrap().is_some() {
                    return;
                }
                if mode == 4 && first {
                    first = false;
                    input.set_solution_by_index(1, &[0], &[1.]);
                    input.user_has_solution = false;
                    return;
                }
                let status = match mode {
                    0 => input.set_solution(1, &[1.]),
                    1 => {
                        input.set_solution_by_index(1, &[0], &[1.]);
                        input.set_solution_by_index(1, &[1], &[2.])
                    }
                    2 => input.set_solution_by_index(3, &[0, 0, 1], &[0., 1., 2.]),
                    3 => input.set_solution_by_index(2, &[0, 1], &[11., 2.]),
                    _ => input.set_solution_by_index(1, &[1], &[2.]),
                };
                *saved.lock().unwrap() =
                    Some((status, input.user_has_solution, input.user_solution.clone()));
            }),
            null_mut(),
        );
        h.start_callback(kCallbackMipUserSolution);
        h.run();
        let (status, has, solution) = result.lock().unwrap().take().expect("callback completed");
        let expected = [
            [kHighsUndefined; 2],
            [1., 2.],
            [1., 2.],
            [11., 2.],
            [kHighsUndefined, 2.],
        ];
        assert_eq!(status, [kError, kOk, kWarning, kWarning, kOk][mode]);
        assert_eq!(has, mode != 0);
        assert_eq!(solution, expected[mode]);
        Highs::reset_thread_scheduler(true);
    }
}

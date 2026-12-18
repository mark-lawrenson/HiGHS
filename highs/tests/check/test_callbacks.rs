//! Port of `check/TestCallbacks.cpp`.
use highs::highs_api::highs::Highs;
use highs::io::highs_io::*;
use highs::lp_data::{
    h_const::*,
    h_struct::HighsSolution,
    highs_callback::*,
    highs_lp::HighsLp,
    highs_options::{hipo_available, kHiPdlpString, kHipoString, kIpxString},
    highs_status::HighsStatus::*,
};
use highs::util::highs_int::HighsInt;
use std::sync::{Arc, Mutex};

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

const SIMPLEX_FREQUENCY: HighsInt = 5;
fn user_interrupt_callback(
    kind: i32,
    _: &str,
    out: &HighsCallbackOutput,
    input: &mut HighsCallbackInput,
) {
    match kind {
        kCallbackIpmInterrupt => input.user_interrupt = out.ipm_iteration_count > 5,
        kCallbackPdlpInterrupt => input.user_interrupt = out.pdlp_iteration_count > 1,
        kCallbackMipInterrupt => input.user_interrupt = out.objective_function_value < 610.,
        _ => panic!("unexpected callback {kind}"),
    }
}

fn install_logging(h: &mut Highs) {
    let messages = Arc::new(Mutex::new(Vec::new()));
    let sink = messages.clone();
    let data = 99;
    h.set_callback(move |kind, message, _, _| {
        assert_eq!(kind, kCallbackLogging);
        sink.lock().unwrap().push((data, message.to_owned()));
    });
    h.start_callback(kCallbackLogging);
    let mut log = h.get_options().log_options.clone();
    log.output_flag = true;
    log.log_to_console = false;
    highs_log_user(&log, HighsLogType::kInfo, "probe");
    assert_eq!(*messages.lock().unwrap(), [(99, "probe".to_owned())]);
}

#[test]
fn cloned_log_keeps_both_callbacks_alive() {
    fn thread_safe<T: Send + Sync>() {}
    thread_safe::<HighsLogOptions>();
    thread_safe::<HighsCallback>();

    let (tx, rx) = std::sync::mpsc::channel();
    let mut h = quiet();
    let legacy = tx.clone();
    h.set_log_callback(move |_, message| legacy.send(("legacy", message.to_owned())).unwrap());
    h.set_callback(move |_, message, _, _| tx.send(("general", message.to_owned())).unwrap());
    h.start_callback(kCallbackLogging);
    let mut log = h.get_options().log_options.clone();
    drop(h);
    log.output_flag = true;
    log.log_to_console = false;
    log.log_dev_level = kHighsLogDevLevelInfo;
    std::thread::spawn(move || {
        highs_log_user(&log, HighsLogType::kInfo, "user");
        highs_log_dev(&log, HighsLogType::kInfo, "dev");
        log.clear();
        log.output_flag = true;
        highs_log_user(&log, HighsLogType::kInfo, "cleared");
    })
    .join()
    .unwrap();
    assert_eq!(
        rx.try_iter().collect::<Vec<_>>(),
        [
            ("legacy", "user".to_owned()),
            ("general", "user".to_owned()),
            ("legacy", "dev".to_owned()),
        ]
    );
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
    log.user_callback = Some(Arc::new(move |_, message| {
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
    install_logging(&mut h);
    h.read_model(&crate::instance("avgas.mps"));
    h.run();
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_solution_basis_logging() {
    let mut h = quiet();
    h.read_model(&crate::instance("avgas.mps"));
    h.run();
    install_logging(&mut h);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn highs_exception_then_solve_again() {
    let throwing = |h: &mut Highs| {
        let flag = Arc::new(Mutex::new(true));
        let active = flag.clone();
        h.set_callback(move |_, message, _, _| {
            if *active.lock().unwrap() && message.contains("Solving the presolved LP") {
                panic!("test exception");
            }
        });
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
    let first = 0i32;
    let mut h = quiet();
    h.set_option_value("simplex_callback_frequency", SIMPLEX_FREQUENCY);
    h.set_callback(move |kind, _, out, input| {
        assert_eq!(kind, kCallbackSimplexInterrupt);
        assert_eq!((out.simplex_iteration_count - first as HighsInt) % SIMPLEX_FREQUENCY, 0);
        input.user_interrupt = out.simplex_iteration_count > 30;
    });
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
    h.set_callback(user_interrupt_callback);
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
    h.set_callback(user_interrupt_callback);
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
    highs::parallel::highs_parallel::initialize_scheduler(1);
    h.profiling_.initialize(true, false);
    h.set_callback(user_interrupt_callback);
    h.start_callback(kCallbackMipInterrupt);
    h.read_model(&crate::instance("egout.mps"));
    interrupted(&mut h);
    assert!(h.get_info().objective_function_value > 568.1007);
    assert_eq!(h.profiling_.record[0].num_call[kSubSolverMip as usize], 1);
    h.stop_callback(kCallbackMipInterrupt);
    h.clear_solver();
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(h.profiling_.record[0].num_call[kSubSolverMip as usize], 2);
    Highs::reset_thread_scheduler(true);
}
// Feasibility jump, central rounding and the feasibility pump poll the limits
// at the root. The callback interrupts at the first poll of one, or sleeps
// there until the time limit has passed, and the solve must stop at once,
// before any branching.
#[test]
fn highs_callback_mip_heuristic_limits() {
    // The pump runs only while there is no incumbent, so the heuristics that
    // would find one on flugpl are off for it
    let earlier_heuristics = [
        "mip_heuristic_run_feasibility_jump",
        "mip_heuristic_run_rens",
        "mip_heuristic_run_rins",
        "mip_heuristic_run_root_reduced_cost",
        "mip_heuristic_run_shifting",
        "mip_heuristic_run_zi_round",
        "mip_find_analytic_centre",
    ];
    for target in ["MIP feasibility jump", "MIP rounding heuristic", "MIP feasibility pump"] {
        // Feasibility jump does not run with a 64-bit HighsInt
        if cfg!(feature = "highsint64") && target == "MIP feasibility jump" {
            continue;
        }
        let pump = target == "MIP feasibility pump";
        let filename = crate::instance(if pump { "flugpl.mps" } else { "egout.mps" });
        for interrupt in [true, false] {
            let time_limit = 1.0;
            // (count of polls by the target heuristic, node count at the last one)
            let polls = Arc::new(Mutex::new((0 as HighsInt, -1i64)));
            let seen = polls.clone();
            let mut h = quiet();
            if pump {
                for option in earlier_heuristics {
                    h.set_option_value(option, false);
                }
            }
            if !interrupt {
                h.set_option_value("time_limit", time_limit);
            }
            h.set_callback(move |_, message, out, input| {
                let mut polls = seen.lock().unwrap();
                if message == target {
                    polls.0 += 1;
                    polls.1 = out.mip_node_count;
                    if !interrupt && polls.0 == 1 {
                        std::thread::sleep(std::time::Duration::from_secs_f64(time_limit - out.running_time + 0.05));
                    }
                }
                // Once asked to stop, it says so at every later poll too
                if interrupt && polls.0 > 0 {
                    input.user_interrupt = true;
                }
            });
            h.start_callback(kCallbackMipInterrupt);
            h.read_model(&filename);
            assert_eq!(h.run(), kWarning, "{target} interrupt={interrupt}");
            let expected = if interrupt { HighsModelStatus::kInterrupt } else { HighsModelStatus::kTimeLimit };
            assert_eq!(*h.get_model_status(), expected, "{target} interrupt={interrupt}");
            assert_eq!(*polls.lock().unwrap(), (1, 0), "{target} interrupt={interrupt}");
            assert_eq!(h.get_info().mip_node_count, 0);
            Highs::reset_thread_scheduler(true);
        }
    }
}
#[test]
fn highs_callback_mip_improving() {
    let mut previous = kHighsInf;
    let mut h = no_presolve();
    let (tx, rx) = std::sync::mpsc::channel();
    h.set_callback(move |kind, _, out, _| {
        assert_eq!(kind, kCallbackMipImprovingSolution);
        assert!(previous >= out.objective_function_value);
        previous = out.objective_function_value;
        tx.send(previous).unwrap();
    });
    h.start_callback(kCallbackMipImprovingSolution);
    h.read_model(&crate::instance("egout.mps"));
    assert_eq!(h.run(), kOk);
    assert_eq!(
        rx.try_iter().last().unwrap(),
        h.get_info().objective_function_value
    );
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_mip_data() {
    let mut h = no_presolve();
    h.set_callback(|kind, _, _, _| {
        assert!(matches!(
            kind,
            kCallbackMipInterrupt | kCallbackMipLogging | kCallbackMipImprovingSolution
        ))
    });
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
    let num_col = h.get_num_col() as usize;
    h.set_callback(move |kind, _, out, _| {
        assert_eq!(kind, kCallbackMipSolution);
        assert_eq!(out.mip_solution.len(), num_col);
    });
    h.start_callback(kCallbackMipSolution);
    assert_eq!(h.run(), kOk);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn mip_callback_input_is_local_to_one_event() {
    let mut h = no_presolve();
    h.read_model(&crate::instance("egout.mps"));
    let events = Arc::new(Mutex::new(Vec::new()));
    let recorded = events.clone();
    h.set_callback(move |kind, _, _, input| {
        recorded.lock().unwrap().push((kind, input.user_has_solution));
        input.user_has_solution = true;
    });
    h.start_callback(kCallbackMipSolution);
    h.start_callback(kCallbackMipImprovingSolution);
    assert_eq!(h.run(), kOk);
    let events = events.lock().unwrap();
    assert!(events.contains(&(kCallbackMipSolution, false)));
    assert!(events.contains(&(kCallbackMipImprovingSolution, false)));
    assert!(events.iter().all(|&(_, has_solution)| !has_solution));
    Highs::reset_thread_scheduler(true);
}

#[test]
fn highs_callback_mip_cut_pool() {
    let mut h = quiet();
    h.read_model(&crate::instance("flugpl.mps"));
    h.set_callback(|_, _, _, _| {});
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
        h.set_callback(move |_, _, out, input| {
            if out.external_solution_query_origin == origin as HighsInt {
                callback(out, input, obj, &optimal);
            }
        });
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
        input.set_solution(optimal.len() as HighsInt, optimal);
    });
}
#[test]
fn highs_callback_mip_user_set_partial_solution() {
    run_mip_user_solution_test(|_, input, _, optimal| {
        let index: Vec<_> = (0..optimal.len() as HighsInt).step_by(2).collect();
        let values: Vec<_> = optimal.iter().step_by(2).copied().collect();
        input.set_solution_by_index(index.len() as HighsInt, &index, &values);
        input.repair_solution();
    });
}
#[test]
fn highs_callback_mip_user_solution_c() {
    let data = 5.5f64;
    let (tx, rx) = std::sync::mpsc::channel();
    let mut h = no_presolve();
    h.read_model(&crate::instance("egout.mps"));
    h.set_c_callback(Some(Box::new(move |kind, _, out, input| {
        if kind == kCallbackMipLogging || kind == kCallbackMipInterrupt {
            input.user_interrupt = 1;
        } else {
            assert_eq!(out.mip_solution_size as usize, out.mip_solution.len());
            tx.send((kind, data)).unwrap();
        }
    })));
    h.start_callback(kCallbackMipSolution);
    assert_eq!(h.run(), kOk);
    assert_eq!(rx.try_recv().unwrap(), (kCallbackMipSolution, 5.5));
    h.clear_solver();
    h.start_callback(kCallbackMipInterrupt);
    interrupted(&mut h);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn highs_callback_qpasm() {
    let mut h = quiet();
    h.read_model(&crate::instance("primal1.mps"));
    h.set_callback(|kind, _, out, input| {
        if kind == kCallbackQpInterrupt {
            input.user_interrupt = out.qpasm_iteration_count > 5;
        }
    });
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
        index[i] = i as HighsInt;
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
    h.set_callback(move |_, _, out, input| {
        if queries.lock().unwrap().is_empty() {
            input.user_has_solution = true;
            input.user_solution = solution.clone();
        }
        queries.lock().unwrap().push(out.mip_primal_bound);
    });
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
        h.set_callback(move |_, _, _, input| {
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
        });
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

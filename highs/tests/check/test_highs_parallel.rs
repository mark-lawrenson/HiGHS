//! Port of `check/TestHighsParallel.cpp`.
//!
//! The OpenMP cases are `#if 0` in the C++ and are not ported. AffinityReducedCoreCount
//! changes the affinity of the whole test process on Linux, which the other
//! tests running in parallel would see, so it runs under a lock of its own
//! that the other tests here also take.

use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, AtomicI64, Ordering};
use std::time::{Duration, Instant};

use highs::parallel::highs_parallel as parallel;
use highs::parallel::highs_task_executor::HighsTaskExecutor;
use highs::util::highs_int::HighsInt;

/// Each test owns this thread's scheduler; the lock keeps the affinity test
/// from running beside the others
static SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn issue_3637() {
    use highs::{highs_api::highs::Highs, lp_data::highs_status::HighsStatus::*};
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    Highs::reset_thread_scheduler(true);
    assert_eq!(Highs::get_thread_scheduler_num_threads(), 0);
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(h.read_model(&crate::instance("flugpl.mps")), kOk);
    h.set_option_value("threads", 2);
    assert_eq!(h.run(), kOk);
    assert_eq!(Highs::get_thread_scheduler_num_threads(), 2);
    h.set_option_value("threads", 1);
    assert_eq!(h.run(), kError);
    Highs::reset_thread_scheduler(true);
    assert_eq!(Highs::get_thread_scheduler_num_threads(), 0);
    assert_eq!(h.run(), kOk);
    assert_eq!(Highs::get_thread_scheduler_num_threads(), 1);
    Highs::reset_thread_scheduler(true);
}

fn num_threads() -> i32 {
    parallel::available_core_count() as i32
}

fn fib_sequential(n: i64) -> i64 {
    if n <= 1 {
        return 1;
    }
    fib_sequential(n - 1) + fib_sequential(n - 2)
}

fn fib(n: i64) -> i64 {
    if n <= 20 {
        return fib_sequential(n);
    }
    let mut n1 = 0;
    let n2 = parallel::TaskGroup::scope(|group| {
        group.spawn(|| n1 = fib(n - 1));
        fib(n - 2)
    });
    n1 + n2
}

fn matrix_multiplication() {
    for n in (128..=512).step_by(128) {
        let a: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
        let b: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
        let c: Vec<Vec<f64>> = vec![vec![0.0; n]; n];
        let (a, b, c) = (Mutex::new(a), Mutex::new(b), Mutex::new(c));
        let n = n as HighsInt;
        parallel::for_each(
            0,
            n,
            &|start, end| {
                let mut a = a.lock().unwrap();
                for i in start..end {
                    for j in 0..n {
                        a[i as usize][j as usize] = (i + j) as f64;
                    }
                }
            },
            1,
        );
        parallel::for_each(
            0,
            n,
            &|start, end| {
                let mut b = b.lock().unwrap();
                for i in start..end {
                    for j in 0..n {
                        b[i as usize][j as usize] = (i * j) as f64;
                    }
                }
            },
            1,
        );
        let (a, b) = (a.into_inner().unwrap(), b.into_inner().unwrap());
        parallel::for_each(
            0,
            n,
            &|start, end| {
                let mut rows = Vec::new();
                for i in start..end {
                    let mut row = vec![0.0; n as usize];
                    for j in 0..n as usize {
                        for k in 0..n as usize {
                            row[j] += a[i as usize][k] * b[k][j];
                        }
                    }
                    rows.push(row);
                }
                let mut c = c.lock().unwrap();
                for (i, row) in (start..end).zip(rows) {
                    c[i as usize] = row;
                }
            },
            1,
        );
        let c = c.into_inner().unwrap();
        // c[i][j] = sum_k (i + k) * k * j
        let (i, j) = (n as usize - 1, n as usize / 2);
        let expect: f64 = (0..n as usize).map(|k| ((i + k) * k * j) as f64).sum();
        assert_eq!(c[i][j], expect);
    }
}

#[test]
fn matrix_mult_highs() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    HighsTaskExecutor::shutdown(false);
    parallel::initialize_scheduler(num_threads());
    matrix_multiplication();
    HighsTaskExecutor::shutdown(false);
}

#[test]
fn fibonacci_tasks_highs() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    HighsTaskExecutor::shutdown(false);
    parallel::initialize_scheduler(num_threads());
    // fib(41) in the C++; fib(32) keeps the debug-free test short
    assert_eq!(fib(32), 3524578);
    HighsTaskExecutor::shutdown(false);
}

fn lose_time() {
    let mut total: i64 = 0;
    for i in 0..1000i64 {
        total = total.wrapping_add(i * i * i);
    }
    std::hint::black_box(total);
}

fn nested_task() {
    let tg = parallel::TaskGroup::new();
    tg.spawn(lose_time);
    tg.spawn(lose_time);
}

#[test]
fn cancel_nested_tasks() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    parallel::initialize_scheduler(0);
    for _ in 0..1000 {
        let tg = parallel::TaskGroup::new();
        tg.spawn(nested_task);
        tg.spawn(nested_task);
        lose_time();
    }
    HighsTaskExecutor::shutdown(false);
}

#[test]
fn available_core_count() {
    assert!(parallel::available_core_count() > 0);
}

#[cfg(target_os = "linux")]
#[test]
fn affinity_reduced_core_count() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    parallel::initialize_scheduler(0);
    let initial_threads = parallel::num_threads();

    // Restrict the affinity of the process (all its threads) to one core
    let pid = std::process::id().to_string();
    let original = std::process::Command::new("taskset")
        .args(["-a", "-p", "-c", &pid])
        .output();
    let Ok(original) = original else {
        eprintln!("taskset not available: skipped");
        HighsTaskExecutor::shutdown(false);
        return;
    };
    let original = String::from_utf8_lossy(&original.stdout);
    let original_list = original.rsplit(':').next().unwrap().trim().to_string();
    let status = std::process::Command::new("taskset")
        .args(["-a", "-p", "-c", "0", &pid])
        .output()
        .unwrap();
    assert!(status.status.success());

    let cores = parallel::available_core_count();
    std::process::Command::new("taskset")
        .args(["-a", "-p", "-c", &original_list, &pid])
        .output()
        .unwrap();
    assert_eq!(cores, 1);
    assert!(initial_threads >= cores as HighsInt);
    HighsTaskExecutor::shutdown(false);
}

fn wait_for(flag: &AtomicI32, value: i32) -> bool {
    let start = Instant::now();
    while flag.load(Ordering::SeqCst) < value {
        if start.elapsed() > Duration::from_secs(30) {
            return false;
        }
        std::thread::yield_now();
    }
    true
}

fn parallel_sum(n: HighsInt) -> i64 {
    let sum = AtomicI64::new(0);
    parallel::for_each(
        0,
        n,
        &|start, end| {
            let local: i64 = (start..end).map(|i| i as i64).sum();
            sum.fetch_add(local, Ordering::SeqCst);
        },
        16,
    );
    sum.load(Ordering::SeqCst)
}

#[derive(Default)]
struct ThreadResult {
    threads_after_init: HighsInt,
    sum_after_init: i64,
    threads_after_reset: HighsInt,
    sum_after_reset: i64,
    synced: bool,
}

#[test]
fn parallel_scheduler_is_per_thread() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (num_threads_a_first, num_threads_a_second, num_threads_b) = (2, 4, 3);
    let n: HighsInt = 1000;
    let expected_sum = n as i64 * (n as i64 - 1) / 2;
    let init_done = AtomicI32::new(0);
    let reset_done = AtomicI32::new(0);

    let (a, b) = std::thread::scope(|s| {
        let ta = s.spawn(|| {
            let mut a = ThreadResult::default();
            parallel::initialize_scheduler(num_threads_a_first);
            a.threads_after_init = parallel::num_threads();
            a.sum_after_init = parallel_sum(n);
            init_done.fetch_add(1, Ordering::SeqCst);
            a.synced = wait_for(&init_done, 2);
            HighsTaskExecutor::shutdown(true);
            reset_done.fetch_add(1, Ordering::SeqCst);
            parallel::initialize_scheduler(num_threads_a_second);
            a.threads_after_reset = parallel::num_threads();
            a.sum_after_reset = parallel_sum(n);
            HighsTaskExecutor::shutdown(true);
            a
        });
        let tb = s.spawn(|| {
            let mut b = ThreadResult::default();
            parallel::initialize_scheduler(num_threads_b);
            b.threads_after_init = parallel::num_threads();
            b.sum_after_init = parallel_sum(n);
            init_done.fetch_add(1, Ordering::SeqCst);
            b.synced = wait_for(&reset_done, 1);
            b.threads_after_reset = parallel::num_threads();
            b.sum_after_reset = parallel_sum(n);
            HighsTaskExecutor::shutdown(true);
            b
        });
        (ta.join().unwrap(), tb.join().unwrap())
    });

    assert!(a.synced);
    assert!(b.synced);
    assert_eq!(a.threads_after_init, num_threads_a_first as HighsInt);
    assert_eq!(b.threads_after_init, num_threads_b as HighsInt);
    assert_eq!(a.sum_after_init, expected_sum);
    assert_eq!(b.sum_after_init, expected_sum);
    assert_eq!(b.threads_after_reset, num_threads_b as HighsInt);
    assert_eq!(b.sum_after_reset, expected_sum);
    HighsTaskExecutor::shutdown(true);
    assert_eq!(a.threads_after_reset, num_threads_a_second as HighsInt);
    assert_eq!(a.sum_after_reset, expected_sum);
}

/// With one thread, tasks run at sync, newest first, as in the C++
#[test]
fn one_thread_runs_tasks_serially_newest_first() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    HighsTaskExecutor::shutdown(true);
    parallel::initialize_scheduler(1);
    assert_eq!(parallel::num_threads(), 1);
    assert_eq!(parallel::thread_num(), 0);
    let order = Mutex::new(Vec::new());
    parallel::TaskGroup::scope(|tg| {
        for i in 0..5 {
            let order = &order;
            tg.spawn(move || order.lock().unwrap().push(i));
        }
        assert!(order.lock().unwrap().is_empty());
        tg.sync();
        assert_eq!(*order.lock().unwrap(), vec![4]);
    });
    assert_eq!(*order.lock().unwrap(), vec![4, 3, 2, 1, 0]);
    HighsTaskExecutor::shutdown(true);
}

#[test]
fn nested_scope_completes_while_the_other_worker_waits_for_its_result() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    HighsTaskExecutor::shutdown(true);
    parallel::initialize_scheduler(2);
    let (started, ready) = std::sync::mpsc::channel();
    let (send, receive) = std::sync::mpsc::channel();
    parallel::TaskGroup::scope(|outer| {
        outer.spawn(move || {
            started.send(parallel::thread_num()).unwrap();
            assert_eq!(receive.recv_timeout(Duration::from_secs(3)).unwrap(), 4950);
        });
        assert_eq!(ready.recv_timeout(Duration::from_secs(3)).unwrap(), 1);
        send.send(parallel_sum(100)).unwrap();
    });
    HighsTaskExecutor::shutdown(true);
}

#[test]
fn borrowed_task_finishes_before_scope_propagates_a_panic() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    HighsTaskExecutor::shutdown(true);
    parallel::initialize_scheduler(2);
    let (started, ready) = std::sync::mpsc::channel();
    let (release, wait) = std::sync::mpsc::channel();
    let mut output = 0;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        parallel::TaskGroup::scope(|group| {
            let slot = &mut output;
            group.spawn(move || {
                started.send(parallel::thread_num()).unwrap();
                wait.recv().unwrap();
                *slot = 37;
            });
            assert_eq!(ready.recv_timeout(Duration::from_secs(10)).unwrap(), 1);
            group.spawn(move || {
                release.send(()).unwrap();
                panic!("sibling failed");
            });
        });
    }));
    assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"sibling failed"));
    assert_eq!(output, 37);
    assert_eq!(HighsTaskExecutor::get_this_worker_deque().get_current_head(), 0);
    HighsTaskExecutor::shutdown(true);
}

#[test]
fn scoped_panic_cancels_pending_work_before_returning() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    HighsTaskExecutor::shutdown(true);
    parallel::initialize_scheduler(1);
    let calls = AtomicI32::new(0);
    let result = std::panic::catch_unwind(|| {
        parallel::TaskGroup::scope(|group| {
            group.spawn(|| { calls.fetch_add(1, Ordering::Relaxed); });
            group.spawn(|| panic!("task failed"));
        });
    });
    assert!(result.is_err());
    assert_eq!(HighsTaskExecutor::get_this_worker_deque().get_current_head(), 0);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    HighsTaskExecutor::shutdown(true);
}

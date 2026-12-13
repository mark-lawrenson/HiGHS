//! Port of `highs/parallel/HighsTaskExecutor.cpp`, `highs/parallel/HighsTaskExecutor.h`.
//!
//! Each thread that calls `initialize` gets its own executor, as in the C++,
//! whose handle and worker deque are thread-local. Worker 0 is the calling
//! thread; workers 1.. are threads that steal tasks, and sleep on a condition
//! variable when there are none (the C++ `WorkerBunk`).

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::highs_scheduler_constants::HighsSchedulerConstants;
use super::highs_split_deque::HighsSplitDeque;
use super::highs_task::HighsTask;

pub struct HighsTaskExecutor {
    worker_deques: Vec<Arc<HighsSplitDeque>>,
    worker_threads: Mutex<Vec<JoinHandle<()>>>,
    has_stopped: AtomicBool,
    // the WorkerBunk: a generation counter of new tasks, and the sleepers
    new_task_generation: AtomicU64,
    num_sleepers: AtomicUsize,
    bunk_mutex: Mutex<()>,
    bunk_condvar: Condvar,
}

/// `ExecutorHandle`: a thread's reference to its executor
#[derive(Default)]
struct ExecutorHandle {
    ptr: Option<Arc<HighsTaskExecutor>>,
    is_main: bool,
}

impl ExecutorHandle {
    fn dispose(&mut self) {
        if let Some(ptr) = self.ptr.take() {
            if self.is_main {
                ptr.stop_worker_threads(false);
            }
        }
    }
}

impl Drop for ExecutorHandle {
    fn drop(&mut self) {
        self.dispose();
    }
}

thread_local! {
    static THREAD_LOCAL_WORKER_DEQUE: RefCell<Option<Arc<HighsSplitDeque>>> = const { RefCell::new(None) };
    static THREAD_LOCAL_EXECUTOR_HANDLE: RefCell<ExecutorHandle> = RefCell::new(ExecutorHandle::default());
}

/// A small xorshift generator for the order in which a worker visits the
/// others when stealing; which worker runs a task never changes a result
struct StealRng(u64);

impl StealRng {
    fn next(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

impl HighsTaskExecutor {
    fn new(num_threads: i32) -> Arc<Self> {
        assert!(num_threads > 0);
        let executor = Arc::new_cyclic(|weak| HighsTaskExecutor {
            worker_deques: (0..num_threads).map(|i| Arc::new(HighsSplitDeque::new(weak.clone(), i, num_threads))).collect(),
            worker_threads: Mutex::new(Vec::new()),
            has_stopped: AtomicBool::new(false),
            new_task_generation: AtomicU64::new(0),
            num_sleepers: AtomicUsize::new(0),
            bunk_mutex: Mutex::new(()),
            bunk_condvar: Condvar::new(),
        });
        THREAD_LOCAL_WORKER_DEQUE.with(|d| *d.borrow_mut() = Some(executor.worker_deques[0].clone()));
        let mut threads = executor.worker_threads.lock().unwrap();
        for i in 1..num_threads {
            let ptr = executor.clone();
            threads.push(
                std::thread::Builder::new()
                    .name(format!("highs-worker-{i}"))
                    .spawn(move || Self::run_worker(i, ptr))
                    .expect("HighsTaskExecutor: cannot start a worker thread"),
            );
        }
        drop(threads);
        executor
    }

    pub(crate) fn worker(&self, id: i32) -> Arc<HighsSplitDeque> {
        self.worker_deques[id as usize].clone()
    }

    /// Wakes a sleeping worker after a push
    pub(crate) fn notify_new_task(&self) {
        self.new_task_generation.fetch_add(1, Ordering::SeqCst);
        if self.num_sleepers.load(Ordering::SeqCst) > 0 {
            let _g = self.bunk_mutex.lock().unwrap();
            self.bunk_condvar.notify_one();
        }
    }

    fn try_steal(&self, local: &HighsSplitDeque, rng: &mut StealRng) -> Option<Arc<HighsTask>> {
        let n = self.worker_deques.len();
        let start = rng.next(n);
        for k in 0..n {
            let victim = &self.worker_deques[(start + k) % n];
            if victim.get_owner_id() == local.get_owner_id() {
                continue;
            }
            if let Some(t) = victim.steal(local.get_owner_id()) {
                return Some(t);
            }
        }
        None
    }

    fn run_worker(worker_id: i32, ptr: Arc<HighsTaskExecutor>) {
        let local = ptr.worker_deques[worker_id as usize].clone();
        THREAD_LOCAL_EXECUTOR_HANDLE.with(|h| h.borrow_mut().ptr = Some(ptr.clone()));
        THREAD_LOCAL_WORKER_DEQUE.with(|d| *d.borrow_mut() = Some(local.clone()));
        let mut rng = StealRng(0x9e3779b97f4a7c15 ^ (worker_id as u64 + 1).wrapping_mul(0xbf58476d1ce4e5b9));
        let spin_time = Duration::from_micros(HighsSchedulerConstants::kMicroSecsBeforeGlobalSync as u64);
        while !ptr.has_stopped.load(Ordering::SeqCst) {
            // spin for a while looking for work, then sleep until a push
            let generation = ptr.new_task_generation.load(Ordering::SeqCst);
            let t_start = Instant::now();
            let mut task = None;
            loop {
                if let Some(t) = ptr.try_steal(&local, &mut rng) {
                    task = Some(t);
                    break;
                }
                if ptr.has_stopped.load(Ordering::SeqCst) || t_start.elapsed() >= spin_time {
                    break;
                }
                std::thread::yield_now();
            }
            if let Some(t) = task {
                local.run_stolen_task(t);
                continue;
            }
            let mut g = ptr.bunk_mutex.lock().unwrap();
            ptr.num_sleepers.fetch_add(1, Ordering::SeqCst);
            while !ptr.has_stopped.load(Ordering::SeqCst)
                && ptr.new_task_generation.load(Ordering::SeqCst) == generation
            {
                g = ptr.bunk_condvar.wait(g).unwrap();
            }
            ptr.num_sleepers.fetch_sub(1, Ordering::SeqCst);
        }
        THREAD_LOCAL_WORKER_DEQUE.with(|d| *d.borrow_mut() = None);
        THREAD_LOCAL_EXECUTOR_HANDLE.with(|h| h.borrow_mut().dispose());
    }

    fn stop_worker_threads(&self, blocking: bool) {
        if self.has_stopped.swap(true, Ordering::SeqCst) {
            return;
        }
        {
            let _g = self.bunk_mutex.lock().unwrap();
            self.bunk_condvar.notify_all();
        }
        let threads = std::mem::take(&mut *self.worker_threads.lock().unwrap());
        if blocking {
            let current = std::thread::current().id();
            for t in threads {
                if t.thread().id() != current {
                    let _ = t.join();
                }
            }
        }
        // otherwise the handles are dropped, which detaches the threads
    }

    /// The deque of this thread's worker. Panics if this thread has no
    /// scheduler, where the C++ dereferences a null pointer.
    pub fn get_this_worker_deque() -> Arc<HighsSplitDeque> {
        THREAD_LOCAL_WORKER_DEQUE.with(|d| {
            d.borrow().clone().expect("HighsTaskExecutor: the scheduler of this thread is not initialized")
        })
    }

    pub fn is_running() -> bool {
        THREAD_LOCAL_EXECUTOR_HANDLE.with(|h| h.borrow().ptr.is_some())
    }

    pub fn get_num_worker_threads() -> i32 {
        Self::get_this_worker_deque().get_num_workers()
    }

    pub fn initialize(num_threads: i32) {
        let running = Self::is_running();
        if !running {
            let executor = Self::new(num_threads);
            THREAD_LOCAL_EXECUTOR_HANDLE.with(|h| {
                let mut h = h.borrow_mut();
                h.is_main = true;
                h.ptr = Some(executor);
            });
        }
    }

    pub fn shutdown(blocking: bool) {
        let handle = THREAD_LOCAL_EXECUTOR_HANDLE.with(|h| std::mem::take(&mut *h.borrow_mut()));
        if let Some(ptr) = &handle.ptr {
            let is_main = handle.is_main;
            ptr.stop_worker_threads(blocking && is_main);
            drop(handle);
            if is_main {
                THREAD_LOCAL_WORKER_DEQUE.with(|d| *d.borrow_mut() = None);
            }
        }
    }

    /// Waits for a task of `local_deque` that a thief took, stealing back
    /// from the thief meanwhile, and removes it from the deque
    pub(super) fn sync_stolen_task(local_deque: &HighsSplitDeque, stolen_task: &HighsTask) {
        if !local_deque.leapfrog_stolen_task(stolen_task) {
            stolen_task.wait_finished();
        }
        local_deque.pop_stolen();
        if let Some(p) = stolen_task.take_panic() {
            std::panic::resume_unwind(p);
        }
    }
}

fn fallback_core_count() -> u32 {
    let n = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    (n + 1) / 2
}

/// The CPUs this process may run on, from `Cpus_allowed_list`
fn allowed_cpus() -> Option<Vec<u32>> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("Cpus_allowed_list:"))?;
    let mut cpus = Vec::new();
    for part in line["Cpus_allowed_list:".len()..].trim().split(',') {
        if part.is_empty() {
            continue;
        }
        match part.split_once('-') {
            Some((a, b)) => cpus.extend(a.trim().parse::<u32>().ok()?..=b.trim().parse::<u32>().ok()?),
            None => cpus.push(part.trim().parse().ok()?),
        }
    }
    Some(cpus)
}

/// `highs::parallel::available_core_count`: the physical cores of the CPUs
/// this process may run on
pub fn available_core_count() -> u32 {
    if cfg!(target_os = "linux") {
        if let Some(cpus) = allowed_cpus() {
            let mut physical_cores = BTreeSet::new();
            for cpu in cpus {
                let prefix = format!("/sys/devices/system/cpu/cpu{cpu}/topology/");
                let pkg = std::fs::read_to_string(format!("{prefix}physical_package_id"));
                let core = std::fs::read_to_string(format!("{prefix}core_id"));
                let (Ok(pkg), Ok(core)) = (pkg, core) else {
                    return fallback_core_count();
                };
                let pkg: i32 = pkg.trim().parse().unwrap_or(0);
                let core: i32 = core.trim().parse().unwrap_or(0);
                physical_cores.insert((pkg, core));
            }
            if !physical_cores.is_empty() {
                return physical_cores.len() as u32;
            }
        }
    }
    fallback_core_count()
}

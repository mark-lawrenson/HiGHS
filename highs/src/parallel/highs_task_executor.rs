//! Each calling thread owns a separate scheduler. Worker zero stays on the
//! calling thread, so callbacks and solver-local state never migrate. Rayon
//! owns the other workers and joins borrowed tasks at the scope boundary.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;

use super::highs_split_deque::HighsSplitDeque;

pub struct HighsTaskExecutor {
    worker_deques: Vec<Arc<HighsSplitDeque>>,
    pub(super) pool: Option<rayon_core::ThreadPool>,
    threads: Vec<JoinHandle<()>>,
    available: Arc<AtomicUsize>,
}

pub(super) struct WorkerPermit(Arc<AtomicUsize>);

impl Drop for WorkerPermit {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

thread_local! {
    static OWNER: RefCell<Option<Arc<HighsTaskExecutor>>> = const { RefCell::new(None) };
    static WORKER: RefCell<Option<Arc<HighsSplitDeque>>> = const { RefCell::new(None) };
}

impl HighsTaskExecutor {
    // Rayon must join even an empty dispatch after the owner ran its job.
    // Never queue one behind a parent waiting for this scope's result.
    pub(super) fn reserve_worker(&self) -> Option<WorkerPermit> {
        self.available.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
            .ok().map(|_| WorkerPermit(self.available.clone()))
    }

    pub(super) fn worker(&self, id: i32) -> Arc<HighsSplitDeque> {
        self.worker_deques[id as usize].clone()
    }

    pub fn get_this_worker_deque() -> Arc<HighsSplitDeque> {
        WORKER.with(|d| d.borrow().clone().expect("scheduler not initialized"))
    }

    pub fn is_running() -> bool {
        WORKER.with(|d| d.borrow().is_some())
    }

    pub fn get_num_worker_threads() -> i32 {
        Self::get_this_worker_deque().get_num_workers()
    }

    pub fn initialize(num_threads: i32) {
        if Self::is_running() { return; }
        assert!(num_threads > 0);
        let executor = Arc::new_cyclic(|weak| {
            let worker_deques: Vec<_> = (0..num_threads)
                .map(|i| Arc::new(HighsSplitDeque::new(weak.clone(), i, num_threads)))
                .collect();
            let mut threads = Vec::new();
            let pool = (num_threads > 1).then(|| {
                rayon_core::ThreadPoolBuilder::new()
                    .num_threads(num_threads as usize - 1)
                    .spawn_handler(|thread| {
                        let id = thread.index() + 1;
                        let worker = worker_deques[id].clone();
                        threads.push(std::thread::Builder::new().name(format!("highs-worker-{id}")).spawn(move || {
                            WORKER.set(Some(worker));
                            thread.run();
                        })?);
                        Ok(())
                    })
                    .build()
                    .expect("cannot start scheduler workers")
            });
            let available = Arc::new(AtomicUsize::new(threads.len()));
            Self { worker_deques, pool, threads, available }
        });
        WORKER.set(Some(executor.worker(0)));
        OWNER.set(Some(executor));
    }

    pub fn shutdown(blocking: bool) {
        let Some(executor) = OWNER.take() else { return };
        WORKER.set(None);
        if blocking && let Ok(executor) = Arc::try_unwrap(executor) {
            drop(executor.pool);
            for thread in executor.threads {
                thread.join().expect("scheduler worker panicked");
            }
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

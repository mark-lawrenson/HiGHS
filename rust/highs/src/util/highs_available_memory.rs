//! Port of `highs/util/HighsAvailableMemory.cpp`, `highs/util/HighsAvailableMemory.h`.

use std::sync::atomic::{AtomicU64, Ordering};

static FOR_TESTING: AtomicU64 = AtomicU64::new((-1.0f64).to_bits());

pub fn available_memory_bytes_set_for_testing() -> bool {
    f64::from_bits(FOR_TESTING.load(Ordering::SeqCst)) >= 0.0
}

#[cfg(target_os = "linux")]
fn read_key_value(path: &str, key: &str) -> f64 {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .find_map(|line| {
            let mut fields = line.split_whitespace();
            if fields.next()? != key {
                return None;
            }
            fields.next()?.parse().ok()
        })
        .unwrap_or(0.)
}

#[cfg(target_os = "linux")]
fn cgroup_available_bytes() -> f64 {
    let mut available = f64::INFINITY;
    for line in std::fs::read_to_string("/proc/self/cgroup")
        .unwrap_or_default()
        .lines()
    {
        let mut parts = line.splitn(3, ':');
        let (Some(controllers), Some(mut path)) = (parts.nth(1), parts.next()) else {
            continue;
        };
        let (root, limit_file, usage_file, inactive) = if controllers.is_empty() {
            (
                "/sys/fs/cgroup",
                "memory.max",
                "memory.current",
                "inactive_file",
            )
        } else if controllers.split(',').any(|c| c == "memory") {
            (
                "/sys/fs/cgroup/memory",
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
                "total_inactive_file",
            )
        } else {
            continue;
        };
        // Every ancestor can impose a tighter limit. Always reach the root,
        // even when the container cannot see its own path under the mount.
        loop {
            let number = |file: &str| {
                std::fs::read_to_string(format!("{root}{path}/{file}"))
                    .ok()?
                    .trim()
                    .parse::<f64>()
                    .ok()
            };
            if let (Some(limit), Some(usage)) = (number(limit_file), number(usage_file)) {
                let reclaimable = read_key_value(&format!("{root}{path}/memory.stat"), inactive);
                available = available.min((limit - (usage - reclaimable)).max(0.));
            }
            let Some((parent, _)) = path.rsplit_once('/') else {
                break;
            };
            path = parent;
        }
    }
    available
}

// Win32 MEMORYSTATUSEX. The trailing counters cover page file and virtual memory.
#[cfg(any(windows, test))]
#[derive(Default)]
#[repr(C)]
struct MemoryStatusEx {
    length: u32,
    memory_load: u32,
    total_phys: u64,
    avail_phys: u64,
    remaining: [u64; 5],
}

#[cfg(any(windows, test))]
impl MemoryStatusEx {
    fn available(&self, success: i32) -> f64 {
        if success != 0 {
            self.avail_phys as f64
        } else {
            -1.0
        }
    }
}

#[cfg(windows)]
fn system_available_bytes() -> f64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: size_of::<MemoryStatusEx>() as u32,
        ..Default::default()
    };
    // SAFETY: the writable MEMORYSTATUSEX has its required length field set.
    let success = unsafe { GlobalMemoryStatusEx(&mut status) };
    status.available(success)
}

// Mach vm_statistics64 revision 2. The kernel limits its reply to the
// supplied number of integer_t words. Only the first four counters are needed.
#[cfg(any(target_vendor = "apple", test))]
#[derive(Default)]
#[repr(C, align(8))]
struct VmStatistics64 {
    free_count: u32,
    active_count: u32,
    inactive_count: u32,
    wire_count: u32,
    remaining: [u64; 18],
}

#[cfg(any(target_vendor = "apple", test))]
impl VmStatistics64 {
    fn available(&self, result: i32, page_size: usize) -> f64 {
        if result != 0 {
            return -1.0;
        }
        self.free_count.wrapping_add(self.inactive_count) as f64 * page_size as f64
    }
}

#[cfg(target_vendor = "apple")]
fn system_available_bytes() -> f64 {
    const HOST_VM_INFO64: i32 = 4;
    unsafe extern "C" {
        fn mach_host_self() -> u32;
        fn host_statistics64(host: u32, flavor: i32, stats: *mut i32, count: *mut u32) -> i32;
        fn mach_port_deallocate(task: u32, name: u32) -> i32;
        static mach_task_self_: u32;
        static vm_kernel_page_size: usize;
    }
    let mut stats = VmStatistics64::default();
    let mut count = (size_of::<VmStatistics64>() / size_of::<i32>()) as u32;
    // SAFETY: the aligned buffer holds count words. The host send right is
    // owned by this call and released after the query, even on failure.
    unsafe {
        let host = mach_host_self();
        let result = host_statistics64(host, HOST_VM_INFO64, (&raw mut stats).cast(), &mut count);
        mach_port_deallocate(mach_task_self_, host);
        stats.available(result, vm_kernel_page_size)
    }
}

/// Memory that can be used without swapping, in bytes, or negative if unknown
pub fn available_memory_bytes() -> f64 {
    let bytes = f64::from_bits(FOR_TESTING.load(Ordering::SeqCst));
    if bytes >= 0. {
        return bytes;
    }
    #[cfg(target_os = "linux")]
    {
        let available = read_key_value("/proc/meminfo", "MemAvailable:") * 1024.;
        if available > 0. {
            return available.min(cgroup_available_bytes());
        }
    }
    #[cfg(any(windows, target_vendor = "apple"))]
    {
        system_available_bytes()
    }
    #[cfg(not(any(windows, target_vendor = "apple")))]
    {
        -1.
    }
}

/// For tests: available_memory_bytes() returns bytes if it is nonnegative,
/// and measures the memory again if it is negative
pub fn set_available_memory_bytes_for_testing(bytes: f64) {
    FOR_TESTING.store(bytes.to_bits(), Ordering::SeqCst);
}

#[test]
fn memory_override_includes_zero() {
    for bytes in [12345.0, 0.0] {
        set_available_memory_bytes_for_testing(bytes);
        assert!(available_memory_bytes_set_for_testing());
        assert_eq!(available_memory_bytes(), bytes);
    }
    set_available_memory_bytes_for_testing(-1.0);
    assert!(!available_memory_bytes_set_for_testing());
    #[cfg(any(windows, target_vendor = "apple"))]
    assert!(available_memory_bytes() >= 0.0);
}

#[test]
fn windows_reports_only_available_physical_bytes() {
    let mut status = MemoryStatusEx::default();
    assert_eq!(size_of::<MemoryStatusEx>(), 64);
    assert_eq!(std::mem::offset_of!(MemoryStatusEx, avail_phys), 16);
    status.avail_phys = 5_000_000_123;
    assert_eq!(status.available(1), 5_000_000_123.0);
    assert_eq!(status.available(0), -1.0);
}

#[test]
fn apple_counts_free_and_inactive_kernel_pages() {
    let mut stats = VmStatistics64::default();
    assert_eq!(size_of::<VmStatistics64>(), 160);
    assert_eq!(std::mem::offset_of!(VmStatistics64, inactive_count), 8);
    stats.free_count = 3;
    stats.inactive_count = 8;
    assert_eq!(stats.available(0, 16384), 180224.0);
    assert_eq!(stats.available(0, 4096), 45056.0);
    assert_eq!(stats.available(5, 4096), -1.0);
}

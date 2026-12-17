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

#[cfg(any(windows, test))]
fn physical_bytes(available: Option<u64>) -> f64 {
    available.map_or(-1.0, |bytes| bytes as f64)
}

#[cfg(windows)]
fn windows_available_bytes(status: winsafe::SysResult<winsafe::MEMORYSTATUSEX>) -> f64 {
    physical_bytes(status.ok().map(|s| s.ullAvailPhys))
}

/// `(free_count + inactive_count) * vm_kernel_page_size`, as the C++ computes it
/// from Mach `host_statistics64`, or -1 when the call fails.
#[cfg(any(target_vendor = "apple", test))]
fn apple_available_bytes(stats: Option<(u32, u32, usize)>) -> f64 {
    match stats {
        Some((free, inactive, page_size)) => free.wrapping_add(inactive) as f64 * page_size as f64,
        None => -1.0,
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
    #[cfg(windows)]
    {
        windows_available_bytes(winsafe::GlobalMemoryStatusEx())
    }
    #[cfg(target_vendor = "apple")]
    {
        apple_available_bytes(highs_mach::free_and_inactive_pages())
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
    assert_eq!(physical_bytes(Some(5_000_000_123)), 5_000_000_123.0);
    assert_eq!(physical_bytes(Some(0)), 0.0);
    assert_eq!(physical_bytes(None), -1.0);
    #[cfg(windows)]
    {
        assert_eq!(size_of::<winsafe::MEMORYSTATUSEX>(), 64);
        assert_eq!(
            std::mem::offset_of!(winsafe::MEMORYSTATUSEX, ullAvailPhys),
            16
        );
        let mut status = winsafe::MEMORYSTATUSEX::default();
        status.ullAvailPhys = 5_000_000_123;
        assert_eq!(windows_available_bytes(Ok(status)), 5_000_000_123.0);
        assert_eq!(
            windows_available_bytes(Err(winsafe::co::ERROR::ACCESS_DENIED)),
            -1.0
        );
    }
}

#[test]
fn apple_counts_free_and_inactive_kernel_pages() {
    assert_eq!(apple_available_bytes(Some((3, 8, 16384))), 180224.0);
    assert_eq!(apple_available_bytes(Some((3, 8, 4096))), 45056.0);
    assert_eq!(apple_available_bytes(None), -1.0);
}

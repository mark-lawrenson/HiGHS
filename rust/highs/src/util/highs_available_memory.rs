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
    -1.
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
}

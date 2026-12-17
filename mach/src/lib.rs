//! The Mach host statistics that `HighsAvailableMemory.cpp` reads on Apple
//! systems, behind a safe function. This is the only foreign call the solver
//! makes; keeping it here lets the solver crate forbid unsafe code on every
//! target, as rustix and winsafe do for Linux and Windows.

/// The free and inactive page counts and the kernel page size, as in
/// `stats.free_count + stats.inactive_count` and `vm_kernel_page_size`, or
/// `None` when `host_statistics64` does not return `KERN_SUCCESS`.
#[cfg(target_vendor = "apple")]
pub fn free_and_inactive_pages() -> Option<(u32, u32, usize)> {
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
    // SAFETY: the aligned buffer holds `count` words. The host send right is
    // owned by this call and released after the query, even on failure.
    let (result, page_size) = unsafe {
        let host = mach_host_self();
        let result = host_statistics64(host, HOST_VM_INFO64, (&raw mut stats).cast(), &mut count);
        mach_port_deallocate(mach_task_self_, host);
        (result, vm_kernel_page_size)
    };
    (result == 0).then_some((stats.free_count, stats.inactive_count, page_size))
}

// Mach vm_statistics64 revision 2 (40 integer_t words, ending in swapped_count).
// The kernel limits its reply to the supplied number of words. Only the first
// four counters are read.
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

#[test]
fn layout_matches_host_vm_info64_count() {
    // HOST_VM_INFO64_COUNT = sizeof(vm_statistics64_data_t) / sizeof(integer_t) = 40.
    assert_eq!(size_of::<VmStatistics64>(), 160);
    assert_eq!(std::mem::offset_of!(VmStatistics64, inactive_count), 8);
}

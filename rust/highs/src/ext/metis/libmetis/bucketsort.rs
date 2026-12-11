//! Port of `extern/metis/libmetis/bucketsort.c`.
use crate::ext::metis::gklib::gk_macros::MAKECSR;
use crate::ext::metis::metis::idx_t;

/// This function uses simple counting sort to return a permutation array
/// corresponding to the sorted order. The keys are arsumed to start from
/// 0 and they are positive. This sorting is used during matching.
pub fn BucketSortKeysInc(n: idx_t, max: idx_t, keys: &[idx_t], tperm: &[idx_t], perm: &mut [idx_t]) {
    let mut counts = vec![0 as idx_t; (max + 2) as usize];
    for i in 0..n as usize {
        counts[keys[i] as usize] += 1;
    }
    MAKECSR(max + 1, &mut counts);

    for ii in 0..n as usize {
        let i = tperm[ii] as usize;
        perm[counts[keys[i] as usize] as usize] = i as idx_t;
        counts[keys[i] as usize] += 1;
    }
}

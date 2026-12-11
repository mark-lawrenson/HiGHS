//! Port of `highs/util/HighsSort.cpp`, `highs/util/HighsSort.h`.

use crate::lp_data::h_const::{kHighsIInf, kHighsInf, kHighsTiny};
use crate::util::highs_int::HighsInt;

/// `increasingSetOk(const vector<HighsInt>&, lower, upper, strict)`
pub fn increasing_set_ok(set: &[HighsInt], set_entry_lower: HighsInt, set_entry_upper: HighsInt, strict: bool) -> bool {
    let check_bounds = set_entry_lower <= set_entry_upper;
    let mut previous_entry: HighsInt = if check_bounds {
        if strict { set_entry_lower - 1 } else { set_entry_lower }
    } else {
        -kHighsIInf
    };
    for &entry in set {
        if strict {
            if entry <= previous_entry {
                return false;
            }
        } else if entry < previous_entry {
            return false;
        }
        if check_bounds && entry > set_entry_upper {
            return false;
        }
        previous_entry = entry;
    }
    true
}

/// `increasingSetOk(const vector<double>&, lower, upper, strict)`
pub fn increasing_set_ok_f64(set: &[f64], set_entry_lower: f64, set_entry_upper: f64, strict: bool) -> bool {
    let check_bounds = set_entry_lower <= set_entry_upper;
    let mut previous_entry: f64 = if check_bounds {
        if strict {
            if set_entry_lower < 0.0 {
                (1.0 + kHighsTiny) * set_entry_lower
            } else if set_entry_lower > 0.0 {
                (1.0 - kHighsTiny) * set_entry_lower
            } else {
                -kHighsTiny
            }
        } else {
            set_entry_lower
        }
    } else {
        -kHighsInf
    };
    for &entry in set {
        if strict {
            if entry <= previous_entry {
                return false;
            }
        } else if entry < previous_entry {
            return false;
        }
        if check_bounds && entry > set_entry_upper {
            return false;
        }
        previous_entry = entry;
    }
    true
}

/// `addToDecreasingHeap` (ported by factor for HEkkPrimal's hyper-sparse
/// CHUZC). Heap entries are 1-based; heap_ix[0] = 1 marks a heap.
pub fn add_to_decreasing_heap(
    n: &mut HighsInt,
    mx_n: HighsInt,
    heap_v: &mut [f64],
    heap_ix: &mut [HighsInt],
    v: f64,
    ix: HighsInt,
) {
    let mut cd_p: usize;
    let mut pa_p: usize;
    if *n < mx_n {
        // The new value goes at the end of the heap and sifts up
        *n += 1;
        cd_p = *n as usize;
        pa_p = cd_p / 2;
        while pa_p > 0 && v < heap_v[pa_p] {
            heap_v[cd_p] = heap_v[pa_p];
            heap_ix[cd_p] = heap_ix[pa_p];
            cd_p = pa_p;
            pa_p /= 2;
        }
        heap_v[cd_p] = v;
        heap_ix[cd_p] = ix;
    } else if v > heap_v[1] {
        // The new value replaces the smallest at the root and sifts down
        let n = *n as usize;
        pa_p = 1;
        cd_p = pa_p + pa_p;
        while cd_p <= n {
            if cd_p < n && heap_v[cd_p] > heap_v[cd_p + 1] {
                cd_p += 1;
            }
            if v > heap_v[cd_p] {
                heap_v[pa_p] = heap_v[cd_p];
                heap_ix[pa_p] = heap_ix[cd_p];
                pa_p = cd_p;
                cd_p += cd_p;
                continue;
            }
            break;
        }
        heap_v[pa_p] = v;
        heap_ix[pa_p] = ix;
    }
    // Set heap_ix[0]=1 to indicate that the values form a heap
    heap_ix[0] = 1;
}

/// `sortDecreasingHeap` (ported by factor)
pub fn sort_decreasing_heap(n: HighsInt, heap_v: &mut [f64], heap_ix: &mut [HighsInt]) {
    if n <= 1 {
        return;
    }
    let mut fo_p: usize;
    let mut srt_p: usize = n as usize;
    if heap_ix[0] != 1 {
        // Data are not a heap so set up the heap in phase 1
        fo_p = n as usize / 2 + 1;
    } else {
        // Data are a heap so skip phase 1
        fo_p = 1;
    }
    loop {
        let v;
        let ix;
        if fo_p > 1 {
            fo_p -= 1;
            v = heap_v[fo_p];
            ix = heap_ix[fo_p];
        } else {
            v = heap_v[srt_p];
            ix = heap_ix[srt_p];
            heap_v[srt_p] = heap_v[1];
            heap_ix[srt_p] = heap_ix[1];
            srt_p -= 1;
            if srt_p == 1 {
                heap_v[1] = v;
                heap_ix[1] = ix;
                return;
            }
        }
        let mut pa_p = fo_p;
        let mut cd_p = fo_p + fo_p;
        while cd_p <= srt_p {
            if cd_p < srt_p && heap_v[cd_p] > heap_v[cd_p + 1] {
                cd_p += 1;
            }
            if v > heap_v[cd_p] {
                heap_v[pa_p] = heap_v[cd_p];
                heap_ix[pa_p] = heap_ix[cd_p];
                pa_p = cd_p;
                cd_p += cd_p;
                continue;
            }
            break;
        }
        heap_v[pa_p] = v;
        heap_ix[pa_p] = ix;
    }
}

//! Port of `highs/util/HighsSort.cpp`, `highs/util/HighsSort.h`.

use crate::lp_data::h_const::{kHighsIInf, kHighsInf, kHighsTiny};
use crate::util::highs_int::HighsInt;

/// `increasingSetOk(const vector<HighsInt>&, lower, upper, strict)`
pub fn increasing_set_ok(
    set: &[HighsInt],
    set_entry_lower: HighsInt,
    set_entry_upper: HighsInt,
    strict: bool,
) -> bool {
    let check_bounds = set_entry_lower <= set_entry_upper;
    let mut previous_entry: HighsInt = if check_bounds {
        if strict {
            set_entry_lower - 1
        } else {
            set_entry_lower
        }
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
pub fn increasing_set_ok_f64(
    set: &[f64],
    set_entry_lower: f64,
    set_entry_upper: f64,
    strict: bool,
) -> bool {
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

// maxheapsort(HighsInt*, HighsInt*, n) and sortSetData: added by mip-cuts for
// the set overloads of Highs::change*, in util's file by agreement.

/// `maxHeapify`: 1-based heap, with or without an index array.
fn max_heapify<T: Copy + PartialOrd>(
    heap_v: &mut [T],
    heap_i: &mut [HighsInt],
    i: HighsInt,
    n: HighsInt,
) {
    let temp_v = heap_v[i as usize];
    let temp_i = heap_i.get(i as usize).copied();
    let mut j = 2 * i;
    while j <= n {
        if j < n && heap_v[(j + 1) as usize] > heap_v[j as usize] {
            j += 1;
        }
        if temp_v > heap_v[j as usize] {
            break;
        } else {
            heap_v[(j / 2) as usize] = heap_v[j as usize];
            if temp_i.is_some() {
                heap_i[(j / 2) as usize] = heap_i[j as usize];
            }
            j *= 2;
        }
    }
    heap_v[(j / 2) as usize] = temp_v;
    if let Some(ix) = temp_i {
        heap_i[(j / 2) as usize] = ix;
    }
}

/// Sort entries 1..=n of `heap_v` into increasing order. Pass an empty
/// `heap_i` for the overload without indices.
pub fn maxheapsort<T: Copy + PartialOrd>(heap_v: &mut [T], heap_i: &mut [HighsInt], n: HighsInt) {
    // buildMaxheap
    let mut i = n / 2;
    while i >= 1 {
        max_heapify(heap_v, heap_i, i, n);
        i -= 1;
    }
    // maxHeapsort
    let mut i = n;
    while i >= 2 {
        heap_v.swap(i as usize, 1);
        if !heap_i.is_empty() {
            heap_i.swap(i as usize, 1);
        }
        max_heapify(heap_v, heap_i, 1, i - 1);
        i -= 1;
    }
}

/// `sortSetData`: sorts the first `num_entries` of `set` into increasing
/// order and returns, for each sorted position, the original position, as
/// the `perm` of the C++. Each overload of sortSetData is this followed by
/// `sorted_data[ix] = data[perm[ix]]` for each data array given.
pub fn sort_set_data_perm(num_entries: HighsInt, set: &mut [HighsInt]) -> Vec<usize> {
    if num_entries <= 0 {
        return Vec::new();
    }
    let n = num_entries as usize;
    let mut sort_set: Vec<HighsInt> = vec![0; 1 + n];
    let mut perm: Vec<HighsInt> = vec![0; 1 + n];
    for ix in 0..n {
        sort_set[1 + ix] = set[ix];
        perm[1 + ix] = ix as HighsInt;
    }
    maxheapsort(&mut sort_set, &mut perm, num_entries);
    for ix in 0..n {
        set[ix] = sort_set[1 + ix];
    }
    perm[1..].iter().map(|&p| p as usize).collect()
}

/// `sortSetData(num_entries, set, data0, data1, data2, sorted_data0, sorted_data1, sorted_data2)`
/// with the data arrays that are not NULL.
pub fn sort_set_data<T: Copy>(
    num_entries: HighsInt,
    set: &mut [HighsInt],
    data: &[&[T]],
    sorted_data: &mut [&mut [T]],
) {
    let perm = sort_set_data_perm(num_entries, set);
    for (d, s) in data.iter().zip(sorted_data.iter_mut()) {
        for (ix, &p) in perm.iter().enumerate() {
            s[ix] = d[p];
        }
    }
}

//! Port of `extern/metis/libmetis/sort.cpp`, which sorts with `std::sort`.
//!
//! `ikvsorti` compares keys only, so the order of equal keys is the one
//! libstdc++'s introsort leaves, and it decides which vertices compression and
//! 2-hop matching merge. `std_sort` is an exact port of libstdc++'s
//! `std::sort` (GCC 14), for when `util::std_algo` is not yet there.
use crate::ext::metis::libmetis::gklib_defs::ikv_t;
use crate::ext::metis::metis::idx_t;

/// sorts an array of idx_t in decreasing order
pub fn isortd(n: usize, base: &mut [idx_t]) {
    // Equal integers cannot be told apart, so any correct sort gives the
    // std::sort result.
    base[..n].sort_unstable_by(|a, b| b.cmp(a));
}

/// sorts an array of ikv_t in increasing order of key
pub fn ikvsorti(n: usize, base: &mut [ikv_t]) {
    std_sort(&mut base[..n], &|a: &ikv_t, b: &ikv_t| a.key < b.key);
}

const S_THRESHOLD: isize = 16;

/// libstdc++'s std::sort(first, last, comp)
pub fn std_sort<T: Copy>(v: &mut [T], comp: &dyn Fn(&T, &T) -> bool) {
    let n = v.len() as isize;
    if n != 0 {
        let lg = 63 - (n as u64).leading_zeros() as isize;
        introsort_loop(v, 0, n, lg * 2, comp);
        final_insertion_sort(v, 0, n, comp);
    }
}

fn introsort_loop<T: Copy>(v: &mut [T], first: isize, mut last: isize, mut depth_limit: isize, comp: &dyn Fn(&T, &T) -> bool) {
    while last - first > S_THRESHOLD {
        if depth_limit == 0 {
            // __partial_sort(first, last, last): make_heap then sort_heap
            make_heap(v, first, last, comp);
            sort_heap(v, first, last, comp);
            return;
        }
        depth_limit -= 1;
        let cut = unguarded_partition_pivot(v, first, last, comp);
        introsort_loop(v, cut, last, depth_limit, comp);
        last = cut;
    }
}

fn move_median_to_first<T: Copy>(v: &mut [T], result: isize, a: isize, b: isize, c: isize, comp: &dyn Fn(&T, &T) -> bool) {
    let (r, a, b, c) = (result as usize, a as usize, b as usize, c as usize);
    if comp(&v[a], &v[b]) {
        if comp(&v[b], &v[c]) {
            v.swap(r, b);
        } else if comp(&v[a], &v[c]) {
            v.swap(r, c);
        } else {
            v.swap(r, a);
        }
    } else if comp(&v[a], &v[c]) {
        v.swap(r, a);
    } else if comp(&v[b], &v[c]) {
        v.swap(r, c);
    } else {
        v.swap(r, b);
    }
}

fn unguarded_partition<T: Copy>(v: &mut [T], mut first: isize, mut last: isize, pivot: isize, comp: &dyn Fn(&T, &T) -> bool) -> isize {
    loop {
        while comp(&v[first as usize], &v[pivot as usize]) {
            first += 1;
        }
        last -= 1;
        while comp(&v[pivot as usize], &v[last as usize]) {
            last -= 1;
        }
        if !(first < last) {
            return first;
        }
        v.swap(first as usize, last as usize);
        first += 1;
    }
}

fn unguarded_partition_pivot<T: Copy>(v: &mut [T], first: isize, last: isize, comp: &dyn Fn(&T, &T) -> bool) -> isize {
    let mid = first + (last - first) / 2;
    move_median_to_first(v, first, first + 1, mid, last - 1, comp);
    unguarded_partition(v, first + 1, last, first, comp)
}

fn unguarded_linear_insert<T: Copy>(v: &mut [T], mut last: isize, comp: &dyn Fn(&T, &T) -> bool) {
    let val = v[last as usize];
    let mut next = last - 1;
    while comp(&val, &v[next as usize]) {
        v[last as usize] = v[next as usize];
        last = next;
        next -= 1;
    }
    v[last as usize] = val;
}

fn insertion_sort<T: Copy>(v: &mut [T], first: isize, last: isize, comp: &dyn Fn(&T, &T) -> bool) {
    if first == last {
        return;
    }
    let mut i = first + 1;
    while i != last {
        if comp(&v[i as usize], &v[first as usize]) {
            let val = v[i as usize];
            v.copy_within(first as usize..i as usize, first as usize + 1);
            v[first as usize] = val;
        } else {
            unguarded_linear_insert(v, i, comp);
        }
        i += 1;
    }
}

fn final_insertion_sort<T: Copy>(v: &mut [T], first: isize, last: isize, comp: &dyn Fn(&T, &T) -> bool) {
    if last - first > S_THRESHOLD {
        insertion_sort(v, first, first + S_THRESHOLD, comp);
        for i in first + S_THRESHOLD..last {
            unguarded_linear_insert(v, i, comp);
        }
    } else {
        insertion_sort(v, first, last, comp);
    }
}

fn push_heap<T: Copy>(v: &mut [T], first: isize, mut hole: isize, top: isize, value: T, comp: &dyn Fn(&T, &T) -> bool) {
    let mut parent = (hole - 1) / 2;
    while hole > top && comp(&v[(first + parent) as usize], &value) {
        v[(first + hole) as usize] = v[(first + parent) as usize];
        hole = parent;
        parent = (hole - 1) / 2;
    }
    v[(first + hole) as usize] = value;
}

fn adjust_heap<T: Copy>(v: &mut [T], first: isize, mut hole: isize, len: isize, value: T, comp: &dyn Fn(&T, &T) -> bool) {
    let top = hole;
    let mut second = hole;
    while second < (len - 1) / 2 {
        second = 2 * (second + 1);
        if comp(&v[(first + second) as usize], &v[(first + second - 1) as usize]) {
            second -= 1;
        }
        v[(first + hole) as usize] = v[(first + second) as usize];
        hole = second;
    }
    if (len & 1) == 0 && second == (len - 2) / 2 {
        second = 2 * (second + 1);
        v[(first + hole) as usize] = v[(first + second - 1) as usize];
        hole = second - 1;
    }
    push_heap(v, first, hole, top, value, comp);
}

fn make_heap<T: Copy>(v: &mut [T], first: isize, last: isize, comp: &dyn Fn(&T, &T) -> bool) {
    if last - first < 2 {
        return;
    }
    let len = last - first;
    let mut parent = (len - 2) / 2;
    loop {
        let value = v[(first + parent) as usize];
        adjust_heap(v, first, parent, len, value, comp);
        if parent == 0 {
            return;
        }
        parent -= 1;
    }
}

fn sort_heap<T: Copy>(v: &mut [T], first: isize, mut last: isize, comp: &dyn Fn(&T, &T) -> bool) {
    while last - first > 1 {
        last -= 1;
        // __pop_heap(first, last, last)
        let value = v[last as usize];
        v[last as usize] = v[first as usize];
        adjust_heap(v, first, 0, last - first, value, comp);
    }
}

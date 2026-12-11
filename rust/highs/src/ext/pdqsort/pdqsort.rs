//! Port of `extern/pdqsort/pdqsort.h` (Orson Peters' pattern-defeating
//! quicksort), move for move: on ties it gives the C++ order.
//!
//! `pdqsort(v)` is the C++ `pdqsort(begin, end)`: it uses the branchless
//! partition exactly when the C++ does, i.e. when the element type is
//! arithmetic (`std::less<T>` and `std::is_arithmetic<T>`). `pdqsort_by` is the
//! C++ call with a lambda, which never uses it. A comparator `less(a, b)` is
//! the C++ `comp(a, b)`. The recorded outputs of g++ are the unit tests at the
//! end of this file.

use std::any::TypeId;

use crate::util::std_algo::{make_heap_by, sort_heap_by};

const insertion_sort_threshold: usize = 24;
const ninther_threshold: usize = 128;
const partial_insertion_sort_limit: usize = 8;
const block_size: usize = 64;

/// `pdqsort_detail::log2`
#[inline]
fn log2(mut n: usize) -> i32 {
    let mut log = 0;
    loop {
        n >>= 1;
        if n == 0 {
            break;
        }
        log += 1;
    }
    log
}

/// `insertion_sort` on v[begin..end]
fn insertion_sort<T: Clone, C: FnMut(&T, &T) -> bool>(v: &mut [T], begin: usize, end: usize, comp: &mut C) {
    if begin == end {
        return;
    }
    for cur in begin + 1..end {
        let mut sift = cur;
        let mut sift_1 = cur - 1;
        if comp(&v[sift], &v[sift_1]) {
            let tmp = v[sift].clone();
            loop {
                v[sift] = v[sift_1].clone();
                sift -= 1;
                if sift == begin {
                    break;
                }
                sift_1 -= 1;
                if !comp(&tmp, &v[sift_1]) {
                    break;
                }
            }
            v[sift] = tmp;
        }
    }
}

/// `unguarded_insertion_sort`: v[begin - 1] is no greater than any element
fn unguarded_insertion_sort<T: Clone, C: FnMut(&T, &T) -> bool>(v: &mut [T], begin: usize, end: usize, comp: &mut C) {
    if begin == end {
        return;
    }
    for cur in begin + 1..end {
        let mut sift = cur;
        let mut sift_1 = cur - 1;
        if comp(&v[sift], &v[sift_1]) {
            let tmp = v[sift].clone();
            loop {
                v[sift] = v[sift_1].clone();
                sift -= 1;
                sift_1 -= 1;
                if !comp(&tmp, &v[sift_1]) {
                    break;
                }
            }
            v[sift] = tmp;
        }
    }
}

/// `partial_insertion_sort`: gives up after moving more than 8 elements
fn partial_insertion_sort<T: Clone, C: FnMut(&T, &T) -> bool>(v: &mut [T], begin: usize, end: usize, comp: &mut C) -> bool {
    if begin == end {
        return true;
    }
    let mut limit: usize = 0;
    for cur in begin + 1..end {
        let mut sift = cur;
        let mut sift_1 = cur - 1;
        if comp(&v[sift], &v[sift_1]) {
            let tmp = v[sift].clone();
            loop {
                v[sift] = v[sift_1].clone();
                sift -= 1;
                if sift == begin {
                    break;
                }
                sift_1 -= 1;
                if !comp(&tmp, &v[sift_1]) {
                    break;
                }
            }
            v[sift] = tmp;
            limit += cur - sift;
        }
        if limit > partial_insertion_sort_limit {
            return false;
        }
    }
    true
}

#[inline]
fn sort2<T, C: FnMut(&T, &T) -> bool>(v: &mut [T], a: usize, b: usize, comp: &mut C) {
    if comp(&v[b], &v[a]) {
        v.swap(a, b);
    }
}

#[inline]
fn sort3<T, C: FnMut(&T, &T) -> bool>(v: &mut [T], a: usize, b: usize, c: usize, comp: &mut C) {
    sort2(v, a, b, comp);
    sort2(v, b, c, comp);
    sort2(v, a, b, comp);
}

/// `swap_offsets(first, last, offsets_l, offsets_r, num, use_swaps)`
fn swap_offsets<T: Clone>(v: &mut [T], first: usize, last: usize, offsets_l: &[u8], offsets_r: &[u8], num: usize, use_swaps: bool) {
    if use_swaps {
        for i in 0..num {
            v.swap(first + offsets_l[i] as usize, last - offsets_r[i] as usize);
        }
    } else if num > 0 {
        let mut l = first + offsets_l[0] as usize;
        let mut r = last - offsets_r[0] as usize;
        let tmp = v[l].clone();
        v[l] = v[r].clone();
        for i in 1..num {
            l = first + offsets_l[i] as usize;
            v[r] = v[l].clone();
            r = last - offsets_r[i] as usize;
            v[l] = v[r].clone();
        }
        v[r] = tmp;
    }
}

/// `partition_right_branchless`: returns (pivot position, already partitioned)
fn partition_right_branchless<T: Clone, C: FnMut(&T, &T) -> bool>(v: &mut [T], begin: usize, end: usize, comp: &mut C) -> (usize, bool) {
    let pivot = v[begin].clone();
    let mut first = begin;
    let mut last = end;

    loop {
        first += 1;
        if !comp(&v[first], &pivot) {
            break;
        }
    }
    if first - 1 == begin {
        while first < last {
            last -= 1;
            if comp(&v[last], &pivot) {
                break;
            }
        }
    } else {
        loop {
            last -= 1;
            if comp(&v[last], &pivot) {
                break;
            }
        }
    }

    let already_partitioned = first >= last;
    if !already_partitioned {
        v.swap(first, last);
        first += 1;

        let mut offsets_l_storage = [0u8; block_size];
        let mut offsets_r_storage = [0u8; block_size];
        let mut offsets_l_base = first;
        let mut offsets_r_base = last;
        let (mut num_l, mut num_r, mut start_l, mut start_r) = (0usize, 0usize, 0usize, 0usize);

        while first < last {
            let num_unknown = last - first;
            let left_split = if num_l == 0 { if num_r == 0 { num_unknown / 2 } else { num_unknown } } else { 0 };
            let right_split = if num_r == 0 { num_unknown - left_split } else { 0 };

            if left_split >= block_size {
                for i in 0..block_size {
                    offsets_l_storage[num_l] = i as u8;
                    num_l += !comp(&v[first], &pivot) as usize;
                    first += 1;
                }
            } else {
                for i in 0..left_split {
                    offsets_l_storage[num_l] = i as u8;
                    num_l += !comp(&v[first], &pivot) as usize;
                    first += 1;
                }
            }

            if right_split >= block_size {
                for i in 1..=block_size {
                    offsets_r_storage[num_r] = i as u8;
                    last -= 1;
                    num_r += comp(&v[last], &pivot) as usize;
                }
            } else {
                for i in 1..=right_split {
                    offsets_r_storage[num_r] = i as u8;
                    last -= 1;
                    num_r += comp(&v[last], &pivot) as usize;
                }
            }

            let num = num_l.min(num_r);
            swap_offsets(
                v,
                offsets_l_base,
                offsets_r_base,
                &offsets_l_storage[start_l..],
                &offsets_r_storage[start_r..],
                num,
                num_l == num_r,
            );
            num_l -= num;
            num_r -= num;
            start_l += num;
            start_r += num;

            if num_l == 0 {
                start_l = 0;
                offsets_l_base = first;
            }
            if num_r == 0 {
                start_r = 0;
                offsets_r_base = last;
            }
        }

        if num_l != 0 {
            while num_l > 0 {
                num_l -= 1;
                last -= 1;
                v.swap(offsets_l_base + offsets_l_storage[start_l + num_l] as usize, last);
            }
            first = last;
        }
        if num_r != 0 {
            while num_r > 0 {
                num_r -= 1;
                v.swap(offsets_r_base - offsets_r_storage[start_r + num_r] as usize, first);
                first += 1;
            }
            last = first;
        }
    }

    let pivot_pos = first - 1;
    v[begin] = v[pivot_pos].clone();
    v[pivot_pos] = pivot;
    (pivot_pos, already_partitioned)
}

/// `partition_right`: returns (pivot position, already partitioned)
fn partition_right<T: Clone, C: FnMut(&T, &T) -> bool>(v: &mut [T], begin: usize, end: usize, comp: &mut C) -> (usize, bool) {
    let pivot = v[begin].clone();
    let mut first = begin;
    let mut last = end;

    loop {
        first += 1;
        if !comp(&v[first], &pivot) {
            break;
        }
    }
    if first - 1 == begin {
        while first < last {
            last -= 1;
            if comp(&v[last], &pivot) {
                break;
            }
        }
    } else {
        loop {
            last -= 1;
            if comp(&v[last], &pivot) {
                break;
            }
        }
    }

    let already_partitioned = first >= last;
    while first < last {
        v.swap(first, last);
        loop {
            first += 1;
            if !comp(&v[first], &pivot) {
                break;
            }
        }
        loop {
            last -= 1;
            if comp(&v[last], &pivot) {
                break;
            }
        }
    }

    let pivot_pos = first - 1;
    v[begin] = v[pivot_pos].clone();
    v[pivot_pos] = pivot;
    (pivot_pos, already_partitioned)
}

/// `partition_left`: elements equal to the pivot go to its left
fn partition_left<T: Clone, C: FnMut(&T, &T) -> bool>(v: &mut [T], begin: usize, end: usize, comp: &mut C) -> usize {
    let pivot = v[begin].clone();
    let mut first = begin;
    let mut last = end;

    loop {
        last -= 1;
        if !comp(&pivot, &v[last]) {
            break;
        }
    }
    if last + 1 == end {
        while first < last {
            first += 1;
            if comp(&pivot, &v[first]) {
                break;
            }
        }
    } else {
        loop {
            first += 1;
            if comp(&pivot, &v[first]) {
                break;
            }
        }
    }

    while first < last {
        v.swap(first, last);
        loop {
            last -= 1;
            if !comp(&pivot, &v[last]) {
                break;
            }
        }
        loop {
            first += 1;
            if comp(&pivot, &v[first]) {
                break;
            }
        }
    }

    let pivot_pos = last;
    v[begin] = v[pivot_pos].clone();
    v[pivot_pos] = pivot;
    pivot_pos
}

fn pdqsort_loop<T: Clone, C: FnMut(&T, &T) -> bool>(
    v: &mut [T],
    mut begin: usize,
    end: usize,
    comp: &mut C,
    mut bad_allowed: i32,
    mut leftmost: bool,
    branchless: bool,
) {
    loop {
        let size = end - begin;

        if size < insertion_sort_threshold {
            if leftmost {
                insertion_sort(v, begin, end, comp);
            } else {
                unguarded_insertion_sort(v, begin, end, comp);
            }
            return;
        }

        // choose the pivot as median of 3 or pseudomedian of 9
        let s2 = size / 2;
        if size > ninther_threshold {
            sort3(v, begin, begin + s2, end - 1, comp);
            sort3(v, begin + 1, begin + (s2 - 1), end - 2, comp);
            sort3(v, begin + 2, begin + (s2 + 1), end - 3, comp);
            sort3(v, begin + (s2 - 1), begin + s2, begin + (s2 + 1), comp);
            v.swap(begin, begin + s2);
        } else {
            sort3(v, begin + s2, begin, end - 1, comp);
        }

        // equal elements to the predecessor of this range go to the left
        if !leftmost && !comp(&v[begin - 1], &v[begin]) {
            begin = partition_left(v, begin, end, comp) + 1;
            continue;
        }

        let (pivot_pos, already_partitioned) = if branchless {
            partition_right_branchless(v, begin, end, comp)
        } else {
            partition_right(v, begin, end, comp)
        };

        let l_size = pivot_pos - begin;
        let r_size = end - (pivot_pos + 1);
        let highly_unbalanced = l_size < size / 8 || r_size < size / 8;

        if highly_unbalanced {
            bad_allowed -= 1;
            if bad_allowed == 0 {
                make_heap_by(&mut v[begin..end], &mut *comp);
                sort_heap_by(&mut v[begin..end], &mut *comp);
                return;
            }

            if l_size >= insertion_sort_threshold {
                v.swap(begin, begin + l_size / 4);
                v.swap(pivot_pos - 1, pivot_pos - l_size / 4);
                if l_size > ninther_threshold {
                    v.swap(begin + 1, begin + (l_size / 4 + 1));
                    v.swap(begin + 2, begin + (l_size / 4 + 2));
                    v.swap(pivot_pos - 2, pivot_pos - (l_size / 4 + 1));
                    v.swap(pivot_pos - 3, pivot_pos - (l_size / 4 + 2));
                }
            }

            if r_size >= insertion_sort_threshold {
                v.swap(pivot_pos + 1, pivot_pos + (1 + r_size / 4));
                v.swap(end - 1, end - r_size / 4);
                if r_size > ninther_threshold {
                    v.swap(pivot_pos + 2, pivot_pos + (2 + r_size / 4));
                    v.swap(pivot_pos + 3, pivot_pos + (3 + r_size / 4));
                    v.swap(end - 2, end - (1 + r_size / 4));
                    v.swap(end - 3, end - (2 + r_size / 4));
                }
            }
        } else if already_partitioned
            && partial_insertion_sort(v, begin, pivot_pos, comp)
            && partial_insertion_sort(v, pivot_pos + 1, end, comp)
        {
            return;
        }

        pdqsort_loop(v, begin, pivot_pos, comp, bad_allowed, leftmost, branchless);
        begin = pivot_pos + 1;
        leftmost = false;
    }
}

fn pdqsort_impl<T: Clone, C: FnMut(&T, &T) -> bool>(v: &mut [T], mut comp: C, branchless: bool) {
    if v.is_empty() {
        return;
    }
    let n = v.len();
    pdqsort_loop(v, 0, n, &mut comp, log2(n), true, branchless);
}

/// `std::is_arithmetic<T>`
fn is_arithmetic<T: 'static>() -> bool {
    let t = TypeId::of::<T>();
    [
        TypeId::of::<bool>(),
        TypeId::of::<i8>(),
        TypeId::of::<u8>(),
        TypeId::of::<i16>(),
        TypeId::of::<u16>(),
        TypeId::of::<i32>(),
        TypeId::of::<u32>(),
        TypeId::of::<i64>(),
        TypeId::of::<u64>(),
        TypeId::of::<isize>(),
        TypeId::of::<usize>(),
        TypeId::of::<f32>(),
        TypeId::of::<f64>(),
    ]
    .contains(&t)
}

/// `pdqsort(begin, end)` with `std::less`: branchless on arithmetic types, as
/// in C++. Signature added by simplex (CHUZR in HEkkDualRHS).
pub fn pdqsort<T: PartialOrd + Clone + 'static>(v: &mut [T]) {
    pdqsort_impl(v, |a: &T, b: &T| a < b, is_arithmetic::<T>())
}

/// `pdqsort(begin, end, comp)` with a lambda or functor comparator
pub fn pdqsort_by<T: Clone>(v: &mut [T], comp: impl FnMut(&T, &T) -> bool) {
    pdqsort_impl(v, comp, false)
}

/// `pdqsort_branchless(begin, end)`
pub fn pdqsort_branchless<T: PartialOrd + Clone>(v: &mut [T]) {
    pdqsort_impl(v, |a: &T, b: &T| a < b, true)
}

/// `pdqsort_branchless(begin, end, comp)`
pub fn pdqsort_branchless_by<T: Clone>(v: &mut [T], comp: impl FnMut(&T, &T) -> bool) {
    pdqsort_impl(v, comp, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    include!("pdqsort_recorded.rs");

    type P = (i32, i32);

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
    }

    fn input(n: usize, pattern: u32, seed: u64) -> Vec<P> {
        let mut g = Lcg(seed);
        let n_i = n as i32;
        (0..n_i)
            .map(|i| {
                let key = match pattern {
                    0 => 0,
                    1 => (g.next() % 2) as i32,
                    2 => (g.next() % 3) as i32,
                    3 => (g.next() % 10) as i32,
                    4 => (g.next() % 1000) as i32,
                    5 => i / 3,
                    6 => (n_i - i) / 3,
                    7 => if i < n_i / 2 { i / 2 } else { (n_i - i) / 2 },
                    _ => (g.next() % 100000) as i32,
                };
                (key, i)
            })
            .collect()
    }

    fn fnv(v: &[P]) -> u64 {
        let mut h: u64 = 1469598103934665603;
        for p in v {
            h ^= p.1 as u32 as u64;
            h = h.wrapping_mul(1099511628211);
        }
        h
    }

    fn fnv_f64(v: &[f64]) -> u64 {
        let mut h: u64 = 1469598103934665603;
        for x in v {
            h ^= x.to_bits();
            h = h.wrapping_mul(1099511628211);
        }
        h
    }

    fn less_key(a: &P, b: &P) -> bool {
        a.0 < b.0
    }

    #[test]
    fn pdqsort_by_matches_cxx() {
        for &(n, pat, h) in BY_CASES {
            let mut v = input(n, pat, 3);
            pdqsort_by(&mut v, less_key);
            assert_eq!(fnv(&v), h, "pdqsort_by n={n} pattern={pat}");
        }
    }

    #[test]
    fn pdqsort_branchless_by_matches_cxx() {
        for &(n, pat, h) in BRANCHLESS_CASES {
            let mut v = input(n, pat, 3);
            pdqsort_branchless_by(&mut v, less_key);
            assert_eq!(fnv(&v), h, "pdqsort_branchless_by n={n} pattern={pat}");
        }
    }

    #[test]
    fn pdqsort_default_on_pairs_and_doubles_matches_cxx() {
        // pairs (f64, i32) as in CHUZR: std::less on a pair, not branchless
        for &(n, pat, h) in PAIR_CASES {
            let mut v: Vec<(f64, i32)> = input(n, pat, 5).iter().map(|p| ((p.0 % 4) as f64, p.1)).collect();
            pdqsort(&mut v);
            let ids: Vec<P> = v.iter().map(|p| (0, p.1)).collect();
            assert_eq!(fnv(&ids), h, "pdqsort pairs n={n} pattern={pat}");
        }
        // doubles: branchless; 0.0 and -0.0 compare equal, so ties are visible
        for &(n, pat, h) in DOUBLE_CASES {
            let mut v: Vec<f64> =
                input(n, pat, 5).iter().map(|p| if p.0 % 3 == 0 { if p.1 % 2 == 0 { 0.0 } else { -0.0 } } else { p.0 as f64 }).collect();
            pdqsort(&mut v);
            assert_eq!(fnv_f64(&v), h, "pdqsort doubles n={n} pattern={pat}");
        }
    }
}

/// `pdqsort(begin, end, comp)`, with `comp` the C++ less-than. Signature added
/// by presolve (HighsPostsolveStack, HighsSymmetry); util ports the body.
pub fn pdqsort_by<T>(v: &mut [T], comp: impl FnMut(&T, &T) -> bool) {
    todo!()
}

/// `pdqsort_branchless(begin, end, comp)`, with `comp` the C++ less-than.
/// Signature added by mip-cuts (HighsCutGeneration); util ports the body.
pub fn pdqsort_branchless_by<T>(v: &mut [T], comp: impl FnMut(&T, &T) -> bool) {
    todo!()
}

//! Exact ports of the libstdc++ (GCC 14) algorithms the C++ calls whose result
//! depends on more than the comparator: sort, nth_element, partial_sort,
//! partition, shuffle, and the random engines and distributions. See
//! rust/PORTING.md. A comparator `less(a, b)` is the C++ `comp(a, b)`.
//!
//! The recorded outputs of g++ on tie-heavy inputs are the unit tests at the
//! end of this file.

// ---------------------------------------------------------------------------
// Heap internals used by sort, nth_element and partial_sort
// (std::__adjust_heap, std::__push_heap, std::__make_heap, std::__pop_heap).

fn push_heap_hole<T: Clone>(v: &mut [T], mut hole: usize, top: usize, value: T, less: &mut impl FnMut(&T, &T) -> bool) {
    let mut parent = hole.wrapping_sub(1) / 2;
    while hole > top && less(&v[parent], &value) {
        v[hole] = v[parent].clone();
        hole = parent;
        parent = hole.wrapping_sub(1) / 2;
    }
    v[hole] = value;
}

fn adjust_heap<T: Clone>(v: &mut [T], mut hole: usize, len: usize, value: T, less: &mut impl FnMut(&T, &T) -> bool) {
    let top = hole;
    let mut second_child = hole;
    while len >= 1 && second_child < (len - 1) / 2 {
        second_child = 2 * (second_child + 1);
        if less(&v[second_child], &v[second_child - 1]) {
            second_child -= 1;
        }
        v[hole] = v[second_child].clone();
        hole = second_child;
    }
    if len & 1 == 0 && len >= 2 && second_child == (len - 2) / 2 {
        second_child = 2 * (second_child + 1);
        v[hole] = v[second_child - 1].clone();
        hole = second_child - 1;
    }
    push_heap_hole(v, hole, top, value, less);
}

fn make_heap_internal<T: Clone>(v: &mut [T], less: &mut impl FnMut(&T, &T) -> bool) {
    let len = v.len();
    if len < 2 {
        return;
    }
    let mut parent = (len - 2) / 2;
    loop {
        let value = v[parent].clone();
        adjust_heap(v, parent, len, value, less);
        if parent == 0 {
            return;
        }
        parent -= 1;
    }
}

/// std::__pop_heap(first, last, result): moves the top to `result` and the
/// value at `result` into the heap v[..last].
fn pop_heap_to<T: Clone>(v: &mut [T], last: usize, result: usize, less: &mut impl FnMut(&T, &T) -> bool) {
    let value = v[result].clone();
    v[result] = v[0].clone();
    adjust_heap(&mut v[..last], 0, last, value, less);
}

fn heap_select<T: Clone>(v: &mut [T], middle: usize, less: &mut impl FnMut(&T, &T) -> bool) {
    if middle == 0 {
        // libstdc++'s __pop_heap(first, first, i) on an empty heap stores *first
        // into *i and *i into *first: a swap.
        for i in 0..v.len() {
            if less(&v[i], &v[0]) {
                v.swap(0, i);
            }
        }
        return;
    }
    make_heap_internal(&mut v[..middle], less);
    for i in middle..v.len() {
        if less(&v[i], &v[0]) {
            pop_heap_to(v, middle, i, less);
        }
    }
}

fn sort_heap_internal<T: Clone>(v: &mut [T], less: &mut impl FnMut(&T, &T) -> bool) {
    let mut last = v.len();
    while last > 1 {
        last -= 1;
        pop_heap_to(v, last, last, less);
    }
}

// ---------------------------------------------------------------------------
// sort

const S_THRESHOLD: usize = 16;

#[inline]
fn lg(n: usize) -> usize {
    (usize::BITS - 1 - n.leading_zeros()) as usize
}

fn move_median_to_first<T>(v: &mut [T], result: usize, a: usize, b: usize, c: usize, less: &mut impl FnMut(&T, &T) -> bool) {
    if less(&v[a], &v[b]) {
        if less(&v[b], &v[c]) {
            v.swap(result, b);
        } else if less(&v[a], &v[c]) {
            v.swap(result, c);
        } else {
            v.swap(result, a);
        }
    } else if less(&v[a], &v[c]) {
        v.swap(result, a);
    } else if less(&v[b], &v[c]) {
        v.swap(result, c);
    } else {
        v.swap(result, b);
    }
}

/// std::__unguarded_partition(first, last, pivot) with the pivot at index 0
/// and the range [first, last).
fn unguarded_partition<T>(v: &mut [T], mut first: usize, mut last: usize, less: &mut impl FnMut(&T, &T) -> bool) -> usize {
    loop {
        while less(&v[first], &v[0]) {
            first += 1;
        }
        last -= 1;
        while less(&v[0], &v[last]) {
            last -= 1;
        }
        if !(first < last) {
            return first;
        }
        v.swap(first, last);
        first += 1;
    }
}

fn unguarded_partition_pivot<T>(v: &mut [T], less: &mut impl FnMut(&T, &T) -> bool) -> usize {
    let n = v.len();
    let mid = n / 2;
    move_median_to_first(v, 0, 1, mid, n - 1, less);
    unguarded_partition(v, 1, n, less)
}

fn unguarded_linear_insert<T: Clone>(v: &mut [T], mut last: usize, less: &mut impl FnMut(&T, &T) -> bool) {
    let val = v[last].clone();
    let mut next = last - 1;
    while less(&val, &v[next]) {
        v[last] = v[next].clone();
        last = next;
        next = next.wrapping_sub(1);
    }
    v[last] = val;
}

fn insertion_sort<T: Clone>(v: &mut [T], less: &mut impl FnMut(&T, &T) -> bool) {
    if v.is_empty() {
        return;
    }
    for i in 1..v.len() {
        if less(&v[i], &v[0]) {
            let val = v[i].clone();
            for j in (0..i).rev() {
                v[j + 1] = v[j].clone();
            }
            v[0] = val;
        } else {
            unguarded_linear_insert(v, i, less);
        }
    }
}

fn final_insertion_sort<T: Clone>(v: &mut [T], less: &mut impl FnMut(&T, &T) -> bool) {
    if v.len() > S_THRESHOLD {
        insertion_sort(&mut v[..S_THRESHOLD], less);
        for i in S_THRESHOLD..v.len() {
            unguarded_linear_insert(v, i, less);
        }
    } else {
        insertion_sort(v, less);
    }
}

fn introsort_loop<T: Clone>(v: &mut [T], mut depth_limit: usize, less: &mut impl FnMut(&T, &T) -> bool) {
    let mut last = v.len();
    while last > S_THRESHOLD {
        if depth_limit == 0 {
            // std::__partial_sort(first, last, last)
            heap_select(&mut v[..last], last, less);
            sort_heap_internal(&mut v[..last], less);
            return;
        }
        depth_limit -= 1;
        let cut = unguarded_partition_pivot(&mut v[..last], less);
        introsort_loop(&mut v[cut..last], depth_limit, less);
        last = cut;
    }
}

/// `std::sort(first, last, comp)`
pub fn sort_by<T: Clone>(v: &mut [T], mut less: impl FnMut(&T, &T) -> bool) {
    if v.is_empty() {
        return;
    }
    let n = v.len();
    introsort_loop(v, lg(n) * 2, &mut less);
    final_insertion_sort(v, &mut less);
}

/// `std::sort(first, last)` with `operator<`
pub fn sort<T: Clone + PartialOrd>(v: &mut [T]) {
    sort_by(v, |a, b| a < b)
}

/// `std::greater<T>()`
#[inline]
pub fn greater<T: PartialOrd>(a: &T, b: &T) -> bool {
    a > b
}

/// `std::less<T>()`
#[inline]
pub fn less<T: PartialOrd>(a: &T, b: &T) -> bool {
    a < b
}

/// `std::nth_element(first, first + nth, last, comp)`
pub fn nth_element_by<T: Clone>(v: &mut [T], nth: usize, mut less: impl FnMut(&T, &T) -> bool) {
    if v.is_empty() || nth == v.len() {
        return;
    }
    let mut first = 0usize;
    let mut last = v.len();
    let mut depth_limit = lg(v.len()) * 2;
    while last - first > 3 {
        if depth_limit == 0 {
            heap_select(&mut v[first..last], nth + 1 - first, &mut less);
            v.swap(first, nth);
            return;
        }
        depth_limit -= 1;
        let cut = first + unguarded_partition_pivot(&mut v[first..last], &mut less);
        if cut <= nth {
            first = cut;
        } else {
            last = cut;
        }
    }
    insertion_sort(&mut v[first..last], &mut less);
}

/// `std::nth_element(first, first + nth, last)` with `operator<`
pub fn nth_element<T: Clone + PartialOrd>(v: &mut [T], nth: usize) {
    nth_element_by(v, nth, |a, b| a < b)
}

/// `std::partial_sort(first, first + middle, last, comp)`
pub fn partial_sort_by<T: Clone>(v: &mut [T], middle: usize, mut less: impl FnMut(&T, &T) -> bool) {
    heap_select(v, middle, &mut less);
    sort_heap_internal(&mut v[..middle], &mut less);
}

/// `std::partition` (libstdc++, bidirectional iterators): returns the size of
/// the part for which `pred` holds.
pub fn partition<T>(v: &mut [T], mut pred: impl FnMut(&T) -> bool) -> usize {
    let mut first = 0usize;
    let mut last = v.len();
    loop {
        loop {
            if first == last {
                return first;
            } else if pred(&v[first]) {
                first += 1;
            } else {
                break;
            }
        }
        last -= 1;
        loop {
            if first == last {
                return first;
            } else if !pred(&v[last]) {
                last -= 1;
            } else {
                break;
            }
        }
        v.swap(first, last);
        first += 1;
    }
}

// ---------------------------------------------------------------------------
// Heaps and std::priority_queue, from mip-cuts (verified against g++: the
// recorded HEAP_ORDER test). `comp` is the C++ "less": std::less gives a
// max-heap, std::greater a min-heap. Swaps stand in for libstdc++'s moves into
// a hole; the element positions are the same.

/// libstdc++ `__push_heap`: moves the value at `hole` up towards `top`.
fn push_heap_hole_swap<T>(v: &mut [T], mut hole: usize, top: usize, comp: &mut impl FnMut(&T, &T) -> bool) {
    while hole > top {
        let parent = (hole - 1) / 2;
        if comp(&v[parent], &v[hole]) {
            v.swap(parent, hole);
            hole = parent;
        } else {
            break;
        }
    }
}

/// libstdc++ `__adjust_heap(first, hole, len, value)`, value being the element at `hole`.
fn adjust_heap_swap<T>(v: &mut [T], mut hole: usize, len: usize, comp: &mut impl FnMut(&T, &T) -> bool) {
    let top = hole;
    let mut second = hole;
    while len > 0 && second < (len - 1) / 2 {
        second = 2 * (second + 1);
        if comp(&v[second], &v[second - 1]) {
            second -= 1;
        }
        v.swap(hole, second);
        hole = second;
    }
    if len & 1 == 0 && len >= 2 && second == (len - 2) / 2 {
        second = 2 * (second + 1);
        v.swap(hole, second - 1);
        hole = second - 1;
    }
    push_heap_hole_swap(v, hole, top, comp);
}

/// `std::push_heap(first, last, comp)`
pub fn push_heap_by<T>(v: &mut [T], mut comp: impl FnMut(&T, &T) -> bool) {
    if v.len() > 1 {
        push_heap_hole_swap(v, v.len() - 1, 0, &mut comp);
    }
}

/// `std::pop_heap(first, last, comp)`: the top goes to the end.
pub fn pop_heap_by<T>(v: &mut [T], mut comp: impl FnMut(&T, &T) -> bool) {
    let len = v.len();
    if len > 1 {
        v.swap(0, len - 1);
        adjust_heap_swap(&mut v[..len - 1], 0, len - 1, &mut comp);
    }
}

/// `std::make_heap(first, last, comp)`
pub fn make_heap_by<T>(v: &mut [T], mut comp: impl FnMut(&T, &T) -> bool) {
    let len = v.len();
    if len < 2 {
        return;
    }
    let mut parent = (len - 2) / 2;
    loop {
        adjust_heap_swap(v, parent, len, &mut comp);
        if parent == 0 {
            return;
        }
        parent -= 1;
    }
}

/// `std::sort_heap(first, last, comp)`
pub fn sort_heap_by<T>(v: &mut [T], mut comp: impl FnMut(&T, &T) -> bool) {
    let mut last = v.len();
    while last > 1 {
        pop_heap_by(&mut v[..last], &mut comp);
        last -= 1;
    }
}

/// `std::priority_queue<T, std::vector<T>, Compare>` as libstdc++ implements it.
#[derive(Clone)]
pub struct PriorityQueue<T, C: FnMut(&T, &T) -> bool> {
    pub c: Vec<T>,
    pub comp: C,
}

impl<T, C: FnMut(&T, &T) -> bool> PriorityQueue<T, C> {
    pub fn new(comp: C) -> Self {
        PriorityQueue { c: Vec::new(), comp }
    }
    pub fn empty(&self) -> bool {
        self.c.is_empty()
    }
    pub fn size(&self) -> usize {
        self.c.len()
    }
    pub fn top(&self) -> &T {
        &self.c[0]
    }
    pub fn push(&mut self, v: T) {
        self.c.push(v);
        push_heap_by(&mut self.c, &mut self.comp);
    }
    pub fn pop(&mut self) {
        pop_heap_by(&mut self.c, &mut self.comp);
        self.c.pop();
    }
}

// ---------------------------------------------------------------------------
// Random engines

/// A uniform random bit generator, as `std::uniform_int_distribution` and
/// `std::generate_canonical` see it.
pub trait UniformRandomBitGenerator {
    fn min() -> u64;
    fn max() -> u64;
    fn generate(&mut self) -> u64;
}

/// `std::mt19937`
#[derive(Clone)]
pub struct Mt19937 {
    x: [u32; 624],
    p: usize,
}

impl Default for Mt19937 {
    /// `std::mt19937()` seeds with 5489
    fn default() -> Self {
        Mt19937::new(5489)
    }
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut m = Mt19937 { x: [0; 624], p: 624 };
        m.seed(seed);
        m
    }

    pub fn seed(&mut self, seed: u32) {
        self.x[0] = seed;
        for i in 1..624 {
            let prev = self.x[i - 1];
            self.x[i] = 1812433253u32.wrapping_mul(prev ^ (prev >> 30)).wrapping_add(i as u32);
        }
        self.p = 624;
    }

    fn gen_rand(&mut self) {
        const UPPER: u32 = 0x80000000;
        const LOWER: u32 = 0x7fffffff;
        const A: u32 = 0x9908b0df;
        for k in 0..(624 - 397) {
            let y = (self.x[k] & UPPER) | (self.x[k + 1] & LOWER);
            self.x[k] = self.x[k + 397] ^ (y >> 1) ^ (if y & 1 != 0 { A } else { 0 });
        }
        for k in (624 - 397)..623 {
            let y = (self.x[k] & UPPER) | (self.x[k + 1] & LOWER);
            self.x[k] = self.x[k + 397 - 624] ^ (y >> 1) ^ (if y & 1 != 0 { A } else { 0 });
        }
        let y = (self.x[623] & UPPER) | (self.x[0] & LOWER);
        self.x[623] = self.x[396] ^ (y >> 1) ^ (if y & 1 != 0 { A } else { 0 });
        self.p = 0;
    }

    /// `operator()()`
    pub fn next_u32(&mut self) -> u32 {
        if self.p >= 624 {
            self.gen_rand();
        }
        let mut z = self.x[self.p];
        self.p += 1;
        z ^= z >> 11;
        z ^= (z << 7) & 0x9d2c5680;
        z ^= (z << 15) & 0xefc60000;
        z ^= z >> 18;
        z
    }

    /// `discard(n)`
    pub fn discard(&mut self, n: u64) {
        for _ in 0..n {
            self.next_u32();
        }
    }
}

impl UniformRandomBitGenerator for Mt19937 {
    fn min() -> u64 {
        0
    }
    fn max() -> u64 {
        0xffffffff
    }
    #[inline]
    fn generate(&mut self) -> u64 {
        self.next_u32() as u64
    }
}

/// `std::minstd_rand0`, which is libstdc++'s `std::default_random_engine`
#[derive(Clone)]
pub struct MinstdRand0 {
    x: u32,
}

impl Default for MinstdRand0 {
    fn default() -> Self {
        MinstdRand0::new(1)
    }
}

impl MinstdRand0 {
    const M: u64 = 2147483647;
    pub fn new(seed: u32) -> Self {
        let s = seed as u64 % Self::M;
        MinstdRand0 { x: if s == 0 { 1 } else { s as u32 } }
    }
    pub fn next_u32(&mut self) -> u32 {
        self.x = ((self.x as u64 * 16807) % Self::M) as u32;
        self.x
    }
}

impl UniformRandomBitGenerator for MinstdRand0 {
    fn min() -> u64 {
        1
    }
    fn max() -> u64 {
        2147483646
    }
    #[inline]
    fn generate(&mut self) -> u64 {
        self.next_u32() as u64
    }
}

/// libstdc++ `std::generate_canonical<double, 53>(urng)`
pub fn generate_canonical<G: UniformRandomBitGenerator>(urng: &mut G) -> f64 {
    let b: usize = 53;
    let r: f64 = (G::max() - G::min()) as f64 + 1.0;
    let log2r = (r.ln() / 2f64.ln()) as usize;
    let k = std::cmp::max(1, (b + log2r - 1) / log2r);
    let mut sum = 0.0f64;
    let mut tmp = 1.0f64;
    for _ in 0..k {
        sum += (urng.generate() - G::min()) as f64 * tmp;
        tmp *= r;
    }
    let mut ret = sum / tmp;
    if ret >= 1.0 {
        ret = 1.0f64.next_down();
    }
    ret
}

/// `std::uniform_real_distribution<double>(a, b)(urng)`
#[inline]
pub fn uniform_real_distribution<G: UniformRandomBitGenerator>(a: f64, b: f64, urng: &mut G) -> f64 {
    generate_canonical(urng) * (b - a) + a
}

/// `std::uniform_int_distribution<IntType>(a, b)(urng)` on the unsigned
/// common type (64 bits for every engine here); `a <= b`.
pub fn uniform_int_distribution_u64<G: UniformRandomBitGenerator>(a: u64, b: u64, urng: &mut G) -> u64 {
    let urngmin = G::min();
    let urngrange = G::max() - urngmin;
    let urange = b - a;
    let ret: u64;
    if urngrange > urange {
        let uerange = urange + 1;
        if urngrange == 0xffffffff {
            // Lemire's nearly divisionless method with 64-bit arithmetic
            let mut product: u64 = urng.generate().wrapping_mul(uerange);
            let mut low = product as u32;
            if (low as u64) < uerange {
                let threshold = (uerange as u32).wrapping_neg() % (uerange as u32);
                while low < threshold {
                    product = urng.generate().wrapping_mul(uerange);
                    low = product as u32;
                }
            }
            ret = product >> 32;
        } else {
            let scaling = urngrange / uerange;
            let past = uerange * scaling;
            let mut r;
            loop {
                r = urng.generate() - urngmin;
                if r < past {
                    break;
                }
            }
            ret = r / scaling;
        }
    } else if urngrange < urange {
        let uerngrange = urngrange + 1;
        let mut r;
        loop {
            let tmp = uerngrange * uniform_int_distribution_u64(0, urange / uerngrange, urng);
            r = tmp.wrapping_add(urng.generate() - urngmin);
            if !(r > urange || r < tmp) {
                break;
            }
        }
        ret = r;
    } else {
        ret = urng.generate() - urngmin;
    }
    ret + a
}

/// `std::uniform_int_distribution<int>(a, b)(urng)`
pub fn uniform_int_distribution<G: UniformRandomBitGenerator>(a: i64, b: i64, urng: &mut G) -> i64 {
    // the arithmetic is on the unsigned type; a + ret wraps back into range
    let urange = (b as u64).wrapping_sub(a as u64);
    let r = uniform_int_distribution_u64(0, urange, urng);
    (a as u64).wrapping_add(r) as i64
}

/// `std::shuffle(first, last, g)`
pub fn shuffle<T, G: UniformRandomBitGenerator>(v: &mut [T], g: &mut G) {
    if v.is_empty() {
        return;
    }
    let urngrange = G::max() - G::min();
    let urange = v.len() as u64;
    if urngrange / urange >= urange {
        let mut i = 1usize;
        if urange % 2 == 0 {
            let pos = uniform_int_distribution_u64(0, 1, g);
            v.swap(i, pos as usize);
            i += 1;
        }
        while i != v.len() {
            let swap_range = i as u64 + 1;
            let b0 = swap_range;
            let b1 = swap_range + 1;
            let x = uniform_int_distribution_u64(0, b0 * b1 - 1, g);
            v.swap(i, (x / b1) as usize);
            i += 1;
            v.swap(i, (x % b1) as usize);
            i += 1;
        }
        return;
    }
    for i in 1..v.len() {
        let pos = uniform_int_distribution_u64(0, i as u64, g);
        v.swap(i, pos as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    include!("std_algo_recorded.rs");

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
                    _ => if i < n_i / 2 { i / 2 } else { (n_i - i) / 2 },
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

    fn less_key(a: &P, b: &P) -> bool {
        a.0 < b.0
    }

    #[test]
    fn sort_matches_libstdcxx() {
        for &(n, pat, seed, h) in SORT_CASES {
            let mut v = input(n, pat, seed);
            sort_by(&mut v, less_key);
            assert_eq!(fnv(&v), h, "sort n={n} pattern={pat} seed={seed}");
        }
    }

    #[test]
    fn nth_element_matches_libstdcxx() {
        for &(n, pat, nth, h) in NTH_CASES {
            let mut v = input(n, pat, 7);
            nth_element_by(&mut v, nth, less_key);
            assert_eq!(fnv(&v), h, "nth_element n={n} pattern={pat} nth={nth}");
        }
    }

    #[test]
    fn partial_sort_matches_libstdcxx() {
        for &(n, pat, m, h) in PARTIAL_CASES {
            let mut v = input(n, pat, 9);
            partial_sort_by(&mut v, m, less_key);
            assert_eq!(fnv(&v), h, "partial_sort n={n} pattern={pat} middle={m}");
        }
    }

    #[test]
    fn partition_matches_libstdcxx() {
        for &(n, pat, mid, h) in PARTITION_CASES {
            let mut v = input(n, pat, 11);
            let it = partition(&mut v, |p| p.0 % 2 == 0);
            assert_eq!((it, fnv(&v)), (mid, h), "partition n={n} pattern={pat}");
        }
    }

    #[test]
    fn heap_and_priority_queue_match_libstdcxx() {
        let mut g = Lcg(12345);
        let mut q = PriorityQueue::new(|a: &P, b: &P| a.0 > b.0);
        let mut out: Vec<P> = Vec::new();
        for i in 0..20000 {
            if g.next() % 3 != 0 || q.empty() {
                q.push(((g.next() % 7) as i32, i));
            } else {
                out.push(*q.top());
                q.pop();
            }
        }
        while !q.empty() {
            out.push(*q.top());
            q.pop();
        }
        let mut v: Vec<P> = (0..3001).map(|i| ((g.next() % 5) as i32, i)).collect();
        make_heap_by(&mut v, less_key);
        while !v.is_empty() {
            pop_heap_by(&mut v, less_key);
            out.push(v.pop().unwrap());
        }
        assert_eq!((out.len(), fnv(&out)), HEAP_ORDER);
    }

    #[test]
    fn mt19937_matches_libstdcxx() {
        let mut g = Mt19937::default();
        let got: Vec<u32> = (0..10).map(|_| g.next_u32()).collect();
        assert_eq!(got, MT_5489);
        let mut g = Mt19937::new(12345);
        g.discard(9999);
        assert_eq!(g.next_u32(), MT_12345_AT_10000);
    }

    #[test]
    fn uniform_real_distribution_matches_libstdcxx() {
        let mut g = Mt19937::new(12345);
        for &b in REAL_12345 {
            assert_eq!(uniform_real_distribution(-1.0, 1.0, &mut g).to_bits(), b);
        }
        let mut g = Mt19937::new(7);
        for &b in CANONICAL_7 {
            assert_eq!(uniform_real_distribution(0.0, 1.0, &mut g).to_bits(), b);
        }
    }

    #[test]
    fn uniform_int_distribution_matches_libstdcxx() {
        let mut re = MinstdRand0::default();
        for &(m, x) in INT_MINSTD {
            assert_eq!(uniform_int_distribution(0, m - 1, &mut re), x, "minstd m={m}");
        }
        let mut g = Mt19937::new(99);
        for &(m, x) in INT_MT {
            assert_eq!(uniform_int_distribution(0, m - 1, &mut g), x, "mt m={m}");
        }
    }

    #[test]
    fn shuffle_matches_libstdcxx() {
        for &(n, seed, h) in SHUFFLE_CASES {
            let mut v: Vec<P> = (0..n as i32).map(|i| (0, i)).collect();
            let mut g = Mt19937::new(seed);
            shuffle(&mut v, &mut g);
            assert_eq!(fnv(&v), h, "shuffle n={n} seed={seed}");
        }
    }
}

/// `std::nth_element(first, first + nth, last)` with `std::less` (libstdc++
/// introselect). Signature added by simplex (HEkkDualRHS::createInfeasList);
/// util ports the body.
pub fn nth_element<T: PartialOrd>(v: &mut [T], nth: usize) {
    todo!()
}

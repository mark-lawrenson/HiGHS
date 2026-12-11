//! Exact ports of the libstdc++ algorithms the C++ calls whose result depends
//! on more than the comparator (sort, nth_element, heaps, priority_queue,
//! partition, shuffle, mt19937, ...). See rust/PORTING.md.

/// `std::partition` (libstdc++, bidirectional iterators): returns the size of
/// the part for which `pred` holds.
pub fn partition<T>(v: &mut [T], pred: impl FnMut(&T) -> bool) -> usize {
    todo!()
}

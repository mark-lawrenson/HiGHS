//! Port of `extern/pdqsort/pdqsort.h`.

/// `pdqsort(begin, end)` with `std::less`. Signature added by simplex (CHUZR in
/// HEkkDualRHS); util ports the body.
pub fn pdqsort<T: PartialOrd>(v: &mut [T]) {
    todo!()
}

/// `pdqsort(begin, end, comp)`, with `comp` the C++ less-than. Signature added
/// by presolve (HighsPostsolveStack, HighsSymmetry); util ports the body.
pub fn pdqsort_by<T>(v: &mut [T], comp: impl FnMut(&T, &T) -> bool) {
    todo!()
}

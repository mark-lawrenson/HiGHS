//! Port of `highs/qpsolver/snippets.hpp`.
use crate::util::highs_int::HighsInt;

pub fn contains<T: PartialEq>(vec: &[T], element: &T) -> bool {
    vec.iter().any(|x| x == element)
}

/// `std::remove` then `erase`: the C++ compares the iterator `erase` returns
/// with `end()`, which are always equal, so it always returns false.
pub fn remove<T: PartialEq>(vec: &mut Vec<T>, element: &T) -> bool {
    vec.retain(|x| x != element);
    false
}

pub fn indexof<T: PartialEq>(vec: &[T], element: &T) -> HighsInt {
    match vec.iter().position(|x| x == element) {
        Some(i) => i as HighsInt,
        None => -1,
    }
}

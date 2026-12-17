//! Port of `highs/util/HighsMemoryAllocation.h`.

use crate::util::{highs_int::HighsInt, std_algo::UnorderedMap};

pub fn ok_reserve<T>(v: &mut Vec<T>, dimension: HighsInt) -> bool {
    dimension >= 0
        && v.try_reserve_exact((dimension as usize).saturating_sub(v.len()))
            .is_ok()
}

pub fn ok_reserve_map<K: Eq, V>(map: &mut UnorderedMap<K, V>, dimension: HighsInt) -> bool {
    dimension >= 0 && map.try_reserve(dimension as usize).is_ok()
}

pub fn ok_resize<T: Clone>(v: &mut Vec<T>, dimension: HighsInt, value: T) -> bool {
    if !ok_reserve(v, dimension) {
        return false;
    }
    v.resize(dimension as usize, value);
    true
}

pub fn ok_assign<T: Clone>(v: &mut Vec<T>, dimension: HighsInt, value: T) -> bool {
    if !ok_reserve(v, dimension) {
        return false;
    }
    v.clear();
    v.resize(dimension as usize, value);
    true
}

#[test]
fn dimensions_are_absolute() {
    let mut v = vec![2, 1];
    assert!(ok_reserve(&mut v, 8));
    assert!(v.capacity() >= 8);
    assert!(ok_resize(&mut v, 4, 7));
    assert_eq!(v, [2, 1, 7, 7]);
    assert!(ok_assign(&mut v, 3, 8));
    assert_eq!(v, [8, 8, 8]);
    assert!(!ok_reserve(&mut v, -1));
    let mut map = UnorderedMap::<HighsInt, HighsInt>::default();
    assert!(ok_reserve_map(&mut map, 12));
    assert_eq!(map.bucket_count(), 13);
}

//! Port of `check/TestHSet.cpp`.
use highs::util::h_set::HSet;

#[test]
fn h_set() {
    let mut set = HSet::default();
    assert!(!set.setup_default(-1, 10));
    assert!(!set.setup_default(0, 10));
    assert!(!set.setup_default(5, -1));
    assert!(set.setup(5, 10, false, true, false));
    assert!(!set.add(-1));
    assert!(set.add(0));
    assert!(set.add(1));
    assert!(!set.add(1));
    for i in [3, 8, 7, 5, 11, 99] {
        assert!(set.add(i));
    }
    assert!(!set.remove(4));
    for i in [3, 11, 0] {
        assert!(set.remove(i));
    }
    assert!(set.in_(8));
    assert!(set.remove(8));
    for i in [8, -1, 999] {
        assert!(!set.in_(i));
    }
    for i in [5, 99, 1, 7] {
        assert!(set.remove(i));
    }
    set.clear();
    for i in [3, 8, 7, 5] {
        assert!(set.add(i));
    }
    set.print();
    assert_eq!(set.count(), 4);
    assert_eq!(set.entry().len(), 8);
    assert_eq!(&set.entry()[..4], &[3, 8, 7, 5]);
}

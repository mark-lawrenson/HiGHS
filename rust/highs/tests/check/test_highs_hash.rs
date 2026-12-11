//! Port of `check/TestHighsHash.cpp`.

use highs::util::highs_hash::HighsHashHelpers;
use highs::util::highs_hash_tree::HighsHashTree;

#[test]
fn highs_log2i() {
    // 32 bit and 64 bit values whose log2 value should be floored
    let mut x: u32 = 12345;
    let mut y: u64 = 1234567891011;
    assert_eq!(HighsHashHelpers::log2i_u32(x), 13);
    assert_eq!(HighsHashHelpers::log2i(y), 40);

    // 2^13 and 2^40 should yield the same result
    x = 8192;
    y = 1099511627776;
    assert_eq!(HighsHashHelpers::log2i_u32(x), 13);
    assert_eq!(HighsHashHelpers::log2i(y), 40);
}

#[test]
fn highs_hash_tree() {
    let mut htree: HighsHashTree<i32> = HighsHashTree::new();

    htree.insert(1, ());
    htree.insert(2, ());
    htree.insert(3, ());

    assert!(!htree.contains(&4));
    assert!(htree.contains(&1));
    assert!(htree.contains(&2));
    assert!(htree.contains(&3));

    htree.erase(&2);
    assert!(htree.contains(&1));
    assert!(!htree.contains(&2));
    assert!(htree.contains(&3));

    assert!(!htree.insert(1, ()));
    assert!(!htree.insert(3, ()));

    const NUM_CHECK: i32 = 10000;
    for i in 0..NUM_CHECK {
        htree.insert(i, ());
    }

    let mut test: Vec<i32> = Vec::new();
    let mut test_reference: Vec<i32> = (0..NUM_CHECK).collect();

    htree.for_each_until(|k, _| {
        test.push(*k);
        false
    });

    assert_eq!(test.len(), NUM_CHECK as usize);
    test.sort();
    assert_eq!(test, test_reference);

    for i in 0..NUM_CHECK {
        assert!(htree.contains(&i));
    }

    test_reference.clear();

    for i in 0..NUM_CHECK {
        if i % 7 == 0 {
            assert!(htree.contains(&i));
            htree.erase(&i);
            assert!(!htree.contains(&i));
        } else {
            test_reference.push(i);
        }
    }

    test.clear();
    htree.for_each_until(|k, _| {
        test.push(*k);
        false
    });

    assert_eq!(test.len(), test_reference.len());
    test.sort();
    assert_eq!(test, test_reference);

    let mut htree2: HighsHashTree<i32> = HighsHashTree::new();
    for i in 0..NUM_CHECK {
        if htree.contains(&i) {
            assert!(i % 7 != 0);
        } else {
            assert!(i % 7 == 0);
            htree2.insert(i, ());
        }
    }

    assert!(htree.find_common(&htree2).is_none());

    for i in 0..NUM_CHECK {
        if i % 7 != 0 {
            htree2.insert(i, ());
            let common_element = htree.find_common(&htree2);
            assert!(common_element.is_some());
            assert_eq!(*common_element.unwrap().key(), i);
            htree.erase(&i);

            assert!(htree.find_common(&htree2).is_none());
        }
    }

    let htree3 = htree2.clone();

    for i in 0..NUM_CHECK {
        let a = htree2.find(&i);
        let b = htree3.find(&i);
        // the C++ compares pointers: equal only when both are null
        assert_eq!(a.is_some(), b.is_some());
        if let (Some(a), Some(b)) = (a, b) {
            assert_eq!(*a, *b);
        }
    }
}

#[test]
fn highs_hash_tree_find_common_hash_collision() {
    // findCommonInLeaf may not work when 16-bit hashes match but keys differ.

    // These three keys all share the same top-16 bits of their 64-bit hash
    let key_a: i32 = 57501;
    let key_b: i32 = 91344;
    let key_c: i32 = 159347;

    assert_eq!(HighsHashHelpers::hash(&key_a) >> 48, HighsHashHelpers::hash(&key_b) >> 48);
    assert_eq!(HighsHashHelpers::hash(&key_a) >> 48, HighsHashHelpers::hash(&key_c) >> 48);

    let mut tree1: HighsHashTree<i32> = HighsHashTree::new();
    let mut tree2: HighsHashTree<i32> = HighsHashTree::new();

    tree1.insert(key_a, ());
    tree1.insert(key_b, ());
    tree2.insert(key_b, ());
    tree2.insert(key_c, ());

    assert!(tree1.contains(&key_b));
    assert!(tree2.contains(&key_b));

    // Confirm that a common element exists
    let mut has_common = false;
    tree1.for_each(|k, _| {
        if tree2.contains(k) {
            has_common = true;
        }
    });
    assert!(has_common);

    // find_common should find the common element in both orders
    assert!(tree1.find_common(&tree2).is_some());
    assert!(tree2.find_common(&tree1).is_some());
}

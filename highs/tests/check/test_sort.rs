//! Port of `check/TestSort.cpp`.
use highs::util::{highs_int::HighsInt, highs_random::HighsRandom, highs_sort::*, std_algo};

fn random_values() -> ([f64; 11], [HighsInt; 11]) {
    let mut random = HighsRandom::default();
    let mut values = [0.; 11];
    let mut indices = [0; 11];
    for i in 1..=10 {
        values[i] = random.fraction();
        indices[i] = i as HighsInt - 1;
    }
    (values, indices)
}

#[test]
fn highs_sort() {
    let (mut values, mut indices) = random_values();
    let original = values;
    maxheapsort(&mut values, &mut indices, 10);
    assert!(values[1..].windows(2).all(|v| v[0] <= v[1]));
    for i in 1..=10 {
        assert_eq!(values[i], original[1 + indices[i] as usize]);
    }
    std_algo::make_heap_by(&mut indices[1..], std_algo::less);
    std_algo::sort_heap_by(&mut indices[1..], std_algo::less);
    assert!(increasing_set_ok_f64(&values[1..], 0., 1., true));
    assert!(increasing_set_ok(&indices[1..], 0, 10, false));
    let set = [6, 7, 8, 13, 4, 5, 2, 3, 11, 0, 1, 14, 9, 15];
    let lb = [
        60., 6., 60., 600., 70., 16., 70., 7., 200., 75., 12., 0., 6., 600.,
    ];
    let ub = [
        60., 6., 60., 1200., 70., 16., 70., 7., 1400., 75., 12., 1400., 6., 1200.,
    ];
    let mut sorted = set;
    let (mut lower, mut upper) = ([0.; 14], [0.; 14]);
    sort_set_data(14, &mut sorted, &[&lb, &ub], &mut [&mut lower, &mut upper]);
    assert!(sorted.is_sorted());
    for (i, &ix) in sorted.iter().enumerate() {
        let j = set.iter().position(|&x| x == ix).unwrap();
        assert_eq!(lower[i], lb[j]);
        assert_eq!(upper[i], ub[j]);
    }
    let (values, indices) = random_values();
    let (mut n, mut best, mut ix) = (0, [0.; 6], [0; 6]);
    for i in 1..=10 {
        add_to_decreasing_heap(&mut n, 5, &mut best, &mut ix, values[i], indices[i]);
    }
    sort_decreasing_heap(n, &mut best, &mut ix);
    assert!(best[1..].windows(2).all(|v| v[0] >= v[1]));
    for i in 1..=n as usize {
        assert_eq!(best[i], values[1 + ix[i] as usize]);
    }
}

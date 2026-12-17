//! Port of `check/TestLpModification.cpp`.
use crate::avgas::{Avgas, avgas_num_col, avgas_num_row};
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::HighsStatus::{self, *};
use highs::util::highs_int::HighsInt;

const INF: f64 = kHighsInf;
fn quiet() -> Highs {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h
}

#[test]
fn short_edits_preserve_presolve() {
    let mut h = quiet();
    assert_eq!(h.read_model(&crate::instance("adlittle.mps")), kOk);
    assert_eq!(h.presolve(), kOk);
    assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kReduced);
    let original = h.get_lp().clone();
    let reduced = h.get_presolved_lp().clone();
    let cols = h.get_num_col() as usize;
    let rows = h.get_num_row() as usize;
    let set = [2, 0];
    let lo = [1., 2.];
    let up = [5., 6.];
    for len in [0, 1] {
        let indices = &set[..len];
        let values = &lo[..len];
        assert_eq!(h.change_cols_cost_by_set(2, indices, &lo), kError);
        assert_eq!(h.change_cols_cost_by_set(2, &set, values), kError);
        assert_eq!(h.change_cols_cost_by_range(1, 2, values), kError);
        assert_eq!(h.change_cols_bounds_by_set(2, indices, &lo, &up), kError);
        assert_eq!(h.change_rows_bounds_by_set(2, indices, &lo, &up), kError);
        for (lower, upper) in [(values, &up[..]), (&lo[..], &up[..len])] {
            assert_eq!(h.change_cols_bounds_by_set(2, &set, lower, upper), kError);
            assert_eq!(h.change_rows_bounds_by_set(2, &set, lower, upper), kError);
            assert_eq!(h.change_cols_bounds_by_range(1, 2, lower, upper), kError);
            assert_eq!(h.change_rows_bounds_by_range(1, 2, lower, upper), kError);
        }
    }
    // Mask data is indexed by model position, not by the number of selected entries.
    let mut mask = vec![0; cols.max(rows)];
    mask[1] = 1;
    let lower = vec![3.; mask.len()];
    let upper = vec![7.; mask.len()];
    for len in [0, cols - 1] {
        assert_eq!(h.change_cols_cost_by_mask(&mask[..len], &lower), kError);
        assert_eq!(h.change_cols_cost_by_mask(&mask, &lower[..len]), kError);
        assert_eq!(h.change_cols_bounds_by_mask(&mask[..len], &lower, &upper), kError);
        assert_eq!(h.change_cols_bounds_by_mask(&mask, &lower[..len], &upper), kError);
        assert_eq!(h.change_cols_bounds_by_mask(&mask, &lower, &upper[..len]), kError);
    }
    for len in [0, rows - 1] {
        assert_eq!(h.change_rows_bounds_by_mask(&mask[..len], &lower, &upper), kError);
        assert_eq!(h.change_rows_bounds_by_mask(&mask, &lower[..len], &upper), kError);
        assert_eq!(h.change_rows_bounds_by_mask(&mask, &lower, &upper[..len]), kError);
    }
    assert_eq!(h.change_cols_cost_by_set(0, &[], &[]), kOk);
    assert_eq!(h.change_cols_bounds_by_set(0, &[], &[], &[]), kOk);
    assert_eq!(h.change_rows_bounds_by_set(0, &[], &[], &[]), kOk);
    assert_eq!(h.get_lp(), &original);
    assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kReduced);
    assert_eq!(h.get_presolved_lp(), &reduced);

    assert_eq!(h.change_cols_cost_by_set(2, &set, &lo), kOk);
    assert_eq!(*h.get_model_presolve_status(), HighsPresolveStatus::kNotPresolved);
    assert_eq!(h.change_cols_bounds_by_set(2, &set, &lo, &up), kOk);
    assert_eq!(h.change_rows_bounds_by_set(2, &set, &lo, &up), kOk);
    assert_eq!(h.change_cols_cost_by_mask(&mask, &lower), kOk);
    assert_eq!(h.change_cols_bounds_by_mask(&mask, &lower, &upper), kOk);
    assert_eq!(h.change_rows_bounds_by_mask(&mask, &lower, &upper), kOk);
    assert_eq!(h.change_cols_cost_by_range(3, 4, &lo), kOk);
    assert_eq!(h.change_cols_bounds_by_range(3, 4, &lo, &up), kOk);
    assert_eq!(h.change_rows_bounds_by_range(3, 4, &lo, &up), kOk);
    let lp = h.get_lp();
    for values in [&lp.col_cost_, &lp.col_lower_, &lp.row_lower_] {
        assert_eq!(&values[..5], &[2., 3., 1., 1., 2.]);
    }
    for values in [&lp.col_upper_, &lp.row_upper_] {
        assert_eq!(&values[..5], &[6., 7., 5., 5., 6.]);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_717_od() {
    let mut h = quiet();
    assert_eq!(h.add_col(0., -INF, INF, 0, &[], &[]), kOk);
    assert_eq!(h.add_row(2., INF, 1, &[0], &[1.]), kOk);
    assert_eq!(h.add_col(0., -INF, INF, 0, &[], &[]), kOk);
    assert_eq!(h.run(), kOk);
    Highs::reset_thread_scheduler(true);
}

fn full_717(cost: Vec<f64>, upper: Vec<f64>, start: Vec<HighsInt>, index: Vec<HighsInt>, value: Vec<f64>) {
    let n = cost.len();
    let m = upper.len();
    let mut lp = HighsLp::default();
    lp.num_col_ = n as HighsInt;
    lp.num_row_ = m as HighsInt;
    lp.col_cost_ = cost;
    lp.col_lower_ = vec![0.; n];
    lp.col_upper_ = vec![1.; n];
    lp.row_lower_ = vec![-INF; m];
    lp.row_upper_ = upper;
    let a = &mut lp.a_matrix_;
    a.num_col_ = lp.num_col_;
    a.num_row_ = lp.num_row_;
    a.start_ = start;
    a.index_ = index;
    a.value_ = value;
    a.format_ = MatrixFormat::kRowwise;
    let mut h = quiet();
    h.pass_model(lp.clone());
    h.run();
    h.clear();
    h.set_option_value("output_flag", false);
    let split = n - 3;
    let a = &lp.a_matrix_;
    let (mut start, mut index, mut value) = (vec![], vec![], vec![]);
    for r in 0..3 {
        start.push(index.len() as HighsInt);
        for i in a.start_[r] as usize..a.start_[r + 1] as usize {
            if a.index_[i] < split as HighsInt {
                index.push(a.index_[i]);
                value.push(a.value_[i]);
            }
        }
    }
    assert_eq!(
        h.add_cols(
            split as HighsInt,
            &lp.col_cost_[..split],
            &lp.col_lower_[..split],
            &lp.col_upper_[..split],
            0,
            &[],
            &[],
            &[]
        ),
        kOk
    );
    let add_rows = |h: &mut Highs| {
        h.add_rows(
            3,
            &lp.row_lower_,
            &lp.row_upper_,
            index.len() as HighsInt,
            &start,
            &index,
            &value,
        )
    };
    assert_eq!(add_rows(&mut h), kOk);
    assert_eq!(
        h.add_cols(
            3,
            &lp.col_cost_[split..],
            &lp.col_lower_[split..],
            &lp.col_upper_[split..],
            6,
            &[0, 2, 4],
            &[0, 1, 1, 2, 0, 1],
            &[-1., 1., -2., 2., -3., 3.]
        ),
        kOk
    );
    if m == 6 {
        assert_eq!(add_rows(&mut h), kOk);
    }
    if n == 8 {
        assert!(&lp == h.get_lp());
    }
    h.run();
    Highs::reset_thread_scheduler(true);
}
#[test]
fn lp_717_full0() {
    full_717(
        vec![-2., -1., -2., -3., -3.],
        vec![-2., 2., 1.],
        vec![0, 3, 8, 10],
        vec![0, 2, 4, 0, 1, 2, 3, 4, 1, 3],
        vec![1., -1., -3., 1., 1., 1., -2., 3., 1., 2.],
    );
}
#[test]
fn lp_717_full1() {
    full_717(
        vec![-1., -1., -1., -1., -2., -2., -3., -3.],
        vec![-5., 5., 1.],
        vec![0, 5, 13, 16],
        vec![0, 2, 4, 5, 7, 0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 6],
        vec![
            1., -1., 1., -1., -3., 1., 1., 1., 1., 1., 1., -2., 3., 1., -1., 2.,
        ],
    );
}
#[test]
fn lp_717_full2() {
    full_717(
        vec![-1., -1., -1., -1., -2., -2., -3., -3.],
        vec![-1., 6., 2., -1., 6., 2.],
        vec![0, 5, 13, 16, 19, 24, 26],
        vec![
            0, 2, 4, 5, 7, 0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 6, 0, 2, 4, 0, 1, 2, 3, 4, 1, 3,
        ],
        vec![
            1., -1., 1., -1., -3., 1., 1., 1., 1., 1., 1., -2., 3., 1., -1., 2., 1., -1., 1., 1.,
            1., 1., 1., 1., 1., -1.,
        ],
    );
}

#[test]
fn lp_getcols() {
    let mut h = quiet();
    for _ in 0..2 {
        h.add_col(-1., 0., 1., 0, &[], &[]);
    }
    h.add_row(0., 0., 2, &[0, 1], &[1., -1.]);
    let (mut n, mut nz, mut start) = (0, 0, [-1; 2]);
    h.get_cols_by_range(
        0,
        1,
        &mut n,
        &mut [],
        &mut [],
        &mut [],
        &mut nz,
        &mut start,
        &mut [],
        &mut [],
    );
    assert_eq!((n, nz, start), (2, 2, [0, 1]));
    let (mut index, mut value) = ([-1; 2], [0.; 2]);
    h.get_cols_by_range(
        0,
        1,
        &mut n,
        &mut [],
        &mut [],
        &mut [],
        &mut nz,
        &mut start,
        &mut index,
        &mut value,
    );
    assert_eq!(index, [0, 0]);
    assert_eq!(value, [1., -1.]);
    Highs::reset_thread_scheduler(true);
}
#[test]
fn lp_getrows() {
    let mut h = quiet();
    for _ in 0..2 {
        h.add_col(-1., 0., 1., 0, &[], &[]);
    }
    h.add_row(0., 0., 1, &[0], &[1.]);
    h.add_row(0., 0., 1, &[1], &[-2.]);
    let (mut n, mut nz, mut start) = (0, 0, [-1; 2]);
    h.get_rows_by_range(
        0,
        1,
        &mut n,
        &mut [],
        &mut [],
        &mut nz,
        &mut start,
        &mut [],
        &mut [],
    );
    assert_eq!((n, nz, start), (2, 2, [0, 1]));
    let (mut index, mut value) = ([-1; 2], [0.; 2]);
    h.get_rows_by_range(
        0,
        1,
        &mut n,
        &mut [],
        &mut [],
        &mut nz,
        &mut start,
        &mut index,
        &mut value,
    );
    assert_eq!(index, [0, 1]);
    assert_eq!(value, [1., -2.]);
    Highs::reset_thread_scheduler(true);
}

#[derive(Default)]
struct Vectors {
    n: HighsInt,
    nz: HighsInt,
    cost: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    start: Vec<HighsInt>,
    index: Vec<HighsInt>,
    value: Vec<f64>,
}
impl Vectors {
    fn new(n: usize, nz: usize) -> Self {
        Self {
            cost: vec![0.; n],
            lower: vec![0.; n],
            upper: vec![0.; n],
            start: vec![0; n],
            index: vec![0; nz],
            value: vec![0.; nz],
            ..Self::default()
        }
    }
    fn add_rows(&self, h: &mut Highs) -> HighsStatus {
        h.add_rows(
            self.n,
            &self.lower,
            &self.upper,
            self.nz,
            &self.start,
            &self.index,
            &self.value,
        )
    }
    fn add_cols(&self, h: &mut Highs) -> HighsStatus {
        h.add_cols(
            self.n,
            &self.cost,
            &self.lower,
            &self.upper,
            self.nz,
            &self.start,
            &self.index,
            &self.value,
        )
    }
    fn check_avgas(&self, cols: bool, selected: &[HighsInt]) {
        assert_eq!(self.n as usize, selected.len());
        for (i, &k) in selected.iter().enumerate() {
            let (mut c, mut l, mut u, mut idx, mut val) = (0., 0., 0., vec![], vec![]);
            if cols {
                Avgas.get_col(k, &mut c, &mut l, &mut u, &mut idx, &mut val);
                assert_eq!(self.cost[i], c);
            } else {
                Avgas.get_row(k, &mut l, &mut u, &mut idx, &mut val);
            }
            assert_eq!((self.lower[i], self.upper[i]), (l, u));
            let end = if i + 1 == selected.len() {
                self.nz
            } else {
                self.start[i + 1]
            };
            assert_eq!((end - self.start[i]) as usize, idx.len());
            let mut full = vec![0.; if cols { avgas_num_row } else { avgas_num_col } as usize];
            for (j, v) in idx.into_iter().zip(val) {
                full[j as usize] = v;
            }
            for j in self.start[i] as usize..end as usize {
                let x = &mut full[self.index[j] as usize];
                assert_eq!(*x, self.value[j]);
                *x = 0.;
            }
            assert!(full.iter().all(|&v| v == 0.));
        }
    }
}

fn test_avgas_get_row(h: &Highs) {
    let mut v = Vectors::new(1, 8);
    for r in 0..avgas_num_row {
        h.get_rows_by_range(
            r,
            r,
            &mut v.n,
            &mut v.lower,
            &mut v.upper,
            &mut v.nz,
            &mut v.start,
            &mut v.index,
            &mut v.value,
        );
        v.check_avgas(false, &[r]);
    }
    let mut v = Vectors::new(4, 32);
    h.get_rows_by_range(
        2,
        5,
        &mut v.n,
        &mut v.lower,
        &mut v.upper,
        &mut v.nz,
        &mut v.start,
        &mut v.index,
        &mut v.value,
    );
    v.check_avgas(false, &[2, 3, 4, 5]);
    let mut v = Vectors::new(5, 40);
    let set = [1, 2, 3, 6, 7];
    h.get_rows_by_set(
        5,
        &set,
        &mut v.n,
        &mut v.lower,
        &mut v.upper,
        &mut v.nz,
        &mut v.start,
        &mut v.index,
        &mut v.value,
    );
    v.check_avgas(false, &set);
    h.get_rows_by_mask(
        &[1, 1, 0, 0, 1, 0, 1, 1, 0, 0],
        &mut v.n,
        &mut v.lower,
        &mut v.upper,
        &mut v.nz,
        &mut v.start,
        &mut v.index,
        &mut v.value,
    );
    v.check_avgas(false, &[0, 1, 4, 6, 7]);
}
fn test_avgas_get_col(h: &Highs) {
    let mut v = Vectors::new(1, 10);
    for c in 0..avgas_num_col {
        h.get_cols_by_range(
            c,
            c,
            &mut v.n,
            &mut v.cost,
            &mut v.lower,
            &mut v.upper,
            &mut v.nz,
            &mut v.start,
            &mut v.index,
            &mut v.value,
        );
        v.check_avgas(true, &[c]);
        h.get_cols_by_set(
            1,
            &[c],
            &mut v.n,
            &mut v.cost,
            &mut v.lower,
            &mut v.upper,
            &mut v.nz,
            &mut v.start,
            &mut v.index,
            &mut v.value,
        );
        v.check_avgas(true, &[c]);
        let mut mask = [0; 8];
        mask[c as usize] = 1;
        h.get_cols_by_mask(
            &mask,
            &mut v.n,
            &mut v.cost,
            &mut v.lower,
            &mut v.upper,
            &mut v.nz,
            &mut v.start,
            &mut v.index,
            &mut v.value,
        );
        v.check_avgas(true, &[c]);
    }
    let mut v = Vectors::new(4, 40);
    h.get_cols_by_range(
        2,
        5,
        &mut v.n,
        &mut v.cost,
        &mut v.lower,
        &mut v.upper,
        &mut v.nz,
        &mut v.start,
        &mut v.index,
        &mut v.value,
    );
    v.check_avgas(true, &[2, 3, 4, 5]);
    let mut v = Vectors::new(5, 50);
    let set = [1, 2, 3, 6, 7];
    h.get_cols_by_set(
        5,
        &set,
        &mut v.n,
        &mut v.cost,
        &mut v.lower,
        &mut v.upper,
        &mut v.nz,
        &mut v.start,
        &mut v.index,
        &mut v.value,
    );
    v.check_avgas(true, &set);
    h.get_cols_by_mask(
        &[1, 1, 0, 0, 1, 0, 1, 1],
        &mut v.n,
        &mut v.cost,
        &mut v.lower,
        &mut v.upper,
        &mut v.nz,
        &mut v.start,
        &mut v.index,
        &mut v.value,
    );
    v.check_avgas(true, &[0, 1, 4, 6, 7]);
}
#[test]
fn row_wise_get_row_avgas() {
    let mut h = quiet();
    let (mut c, mut l, mut u, mut idx, mut val) = (0., 0., 0., vec![], vec![]);
    for col in 0..avgas_num_col {
        Avgas.get_col(col, &mut c, &mut l, &mut u, &mut idx, &mut val);
        assert_eq!(h.add_col(c, l, u, 0, &[], &[]), kOk);
    }
    for row in 0..avgas_num_row {
        Avgas.get_row(row, &mut l, &mut u, &mut idx, &mut val);
        assert_eq!(h.add_row(l, u, idx.len() as HighsInt, &idx, &val), kOk);
    }
    h.ensure_rowwise();
    test_avgas_get_row(&h);
    test_avgas_get_col(&h);
    h.ensure_colwise();
    test_avgas_get_row(&h);
    test_avgas_get_col(&h);
}

const DOUBLE_EQUAL_TOLERANCE: f64 = 1e-5;
fn objective(h: &Highs) -> f64 {
    let mut value = f64::NAN;
    h.get_info_value("objective_function_value", &mut value);
    value
}

#[test]
fn lp_interval_changes() {
    let mut h = quiet();
    assert_eq!(h.read_model(&crate::instance("avgas.mps")), kOk);
    assert_eq!(h.run(), kOk);
    let original = h.get_info().objective_function_value;
    assert_eq!(h.get_info().objective_function_value, original);
    let (mut n, mut nz) = (0, 0);
    let (mut old, mut got, mut upper) = ([0.; 8], [0.; 8], [0.; 8]);
    let cost = [2., 3., 4., 5.];
    assert_eq!(
        h.get_cols_by_range(
            2,
            5,
            &mut n,
            &mut old,
            &mut [],
            &mut [],
            &mut nz,
            &mut [],
            &mut [],
            &mut []
        ),
        kOk
    );
    assert_eq!(h.change_cols_cost_by_range(2, 5, &cost), kOk);
    assert_eq!(
        h.get_cols_by_range(
            2,
            5,
            &mut n,
            &mut got,
            &mut [],
            &mut [],
            &mut nz,
            &mut [],
            &mut [],
            &mut []
        ),
        kOk
    );
    assert_eq!(n, 4);
    assert_eq!(got[..4], cost);
    assert_eq!(h.change_cols_cost_by_range(2, 5, &old), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(objective(&h), original);
    let lower = [0., 1., 2., 3., 4.];
    assert_eq!(
        h.get_cols_by_range(
            0,
            4,
            &mut n,
            &mut [],
            &mut old,
            &mut upper,
            &mut nz,
            &mut [],
            &mut [],
            &mut []
        ),
        kOk
    );
    assert_eq!(h.change_cols_bounds_by_range(0, 4, &lower, &upper), kOk);
    assert_eq!(
        h.get_cols_by_range(
            0,
            4,
            &mut n,
            &mut [],
            &mut got,
            &mut upper,
            &mut nz,
            &mut [],
            &mut [],
            &mut []
        ),
        kOk
    );
    assert_eq!(n, 5);
    assert_eq!(got[..5], lower);
    assert_eq!(h.change_cols_bounds_by_range(0, 4, &old, &upper), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(objective(&h), original);
    let (mut old, mut got, mut upper) = ([0.; 10], [0.; 10], [0.; 10]);
    let lower = [5., 6., 7., 8., 9.];
    assert_eq!(
        h.get_rows_by_range(
            5,
            9,
            &mut n,
            &mut old,
            &mut upper,
            &mut nz,
            &mut [],
            &mut [],
            &mut []
        ),
        kOk
    );
    assert_eq!(h.change_rows_bounds_by_range(5, 9, &lower, &upper), kOk);
    assert_eq!(
        h.get_rows_by_range(
            5,
            9,
            &mut n,
            &mut got,
            &mut upper,
            &mut nz,
            &mut [],
            &mut [],
            &mut []
        ),
        kOk
    );
    assert_eq!(n, 5);
    assert_eq!(got[..5], lower);
    assert_eq!(h.change_rows_bounds_by_range(5, 9, &old, &upper), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(objective(&h), original);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_delete() {
    let mut h = quiet();
    for _ in 0..2 {
        assert_eq!(h.read_model(&crate::instance("adlittle.mps")), kOk);
    }
    assert_eq!(h.run(), kOk);
    let original = objective(&h);
    let mut random = highs::util::highs_random::HighsRandom::new(0);
    let nz = h.get_lp().a_matrix_.num_nz();
    for cols in [true, false] {
        let dim = |h: &Highs| {
            if cols {
                h.get_lp().num_col_
            } else {
                h.get_lp().num_row_
            }
        };
        let n = dim(&h);
        let rm = n / 5;
        assert!(rm >= 10);
        let mut mask = vec![0; n as usize];
        let mut count = 0;
        while count < rm {
            let i = random.integer_sup(n) as usize;
            if mask[i] == 0 {
                mask[i] = 1;
                count += 1;
            }
        }
        let mut new_index = 0;
        let check: Vec<_> = mask
            .iter()
            .map(|&x| {
                if x == 0 {
                    new_index += 1;
                    new_index - 1
                } else {
                    -1
                }
            })
            .collect();
        let mut v = Vectors::new(rm as usize, nz as usize);
        let status = if cols {
            h.get_cols_by_mask(
                &mask,
                &mut v.n,
                &mut v.cost,
                &mut v.lower,
                &mut v.upper,
                &mut v.nz,
                &mut v.start,
                &mut v.index,
                &mut v.value,
            )
        } else {
            h.get_rows_by_mask(
                &mask,
                &mut v.n,
                &mut v.lower,
                &mut v.upper,
                &mut v.nz,
                &mut v.start,
                &mut v.index,
                &mut v.value,
            )
        };
        assert_eq!(status, kOk);
        assert_eq!(v.n, rm);
        v.index.truncate(v.nz as usize);
        v.value.truncate(v.nz as usize);
        assert_eq!(
            if cols {
                h.delete_cols_by_mask(&mut mask)
            } else {
                h.delete_rows_by_mask(&mut mask)
            },
            kOk
        );
        assert_eq!(mask, check);
        assert_eq!(dim(&h), n - rm);
        assert_eq!(
            if cols {
                v.add_cols(&mut h)
            } else {
                v.add_rows(&mut h)
            },
            kOk
        );
        assert_eq!(dim(&h), n);
        assert_eq!(h.run(), kOk);
        assert!((objective(&h) - original).abs() < DOUBLE_EQUAL_TOLERANCE);
    }
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_free_row() {
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = vec![-1., -2.];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![1.; 2];
    lp.row_lower_ = vec![-INF];
    lp.row_upper_ = vec![1.];
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1., 1.];
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    let mut h = quiet();
    h.set_option_value("presolve", "off");
    h.pass_model(lp);
    h.run();
    assert_eq!(h.get_info().objective_function_value, -2.);
    assert_eq!(h.get_basis().row_status[0], HighsBasisStatus::kUpper);
    assert!(h.get_solution().row_dual[0] < -0.5);
    h.change_row_bounds(0, -INF, INF);
    h.run();
    assert_eq!(h.get_info().objective_function_value, -3.);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn lp_delete_ip_var() {
    use HighsVarType::{kContinuous as c, kInteger as i};
    let mut h = quiet();
    let bounds = [1., 2., 3., 4., 5.];
    h.add_vars(5, &bounds, &bounds);
    h.change_cols_integrality_by_set(1, &[3], &[i]);
    assert_eq!(h.get_lp().integrality_, [c, c, c, i, c]);
    h.delete_vars_by_set(1, &[2]);
    assert_eq!(h.get_lp().integrality_, [c, c, i, c]);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn mod_duplicate_indices() {
    let mut h = quiet();
    h.read_model(&crate::instance("avgas.mps"));
    let set = [5, 2, 7, 3];
    assert_eq!(
        h.change_cols_bounds_by_set(4, &set, &[1.; 4], &[1.; 4]),
        kOk
    );
    h.run();
    let objective1 = h.get_info().objective_function_value;
    assert_eq!(
        h.change_cols_bounds_by_set(5, &[5, 2, 7, 3, 2], &[0.; 5], &[1.; 5]),
        kError
    );
    assert_eq!(
        h.change_cols_bounds_by_set(4, &set, &[0.; 4], &[1.; 4]),
        kOk
    );
    h.run();
    let objective0 = h.get_info().objective_function_value;
    assert!(objective0 < objective1);
    assert!((objective0 + 7.75).abs() < DOUBLE_EQUAL_TOLERANCE);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn resize_integrality() {
    let mut h = quiet();
    let mut lp = HighsLp::default();
    crate::special_lps::SpecialLps.distillation_lp(
        &mut lp,
        &mut HighsModelStatus::kNotset,
        &mut 0.,
    );
    let n = lp.num_col_;
    for k in 0..4 {
        if k == 1 || k == 3 {
            lp.integrality_ = vec![HighsVarType::kInteger; n as usize];
        } else {
            lp.integrality_.clear();
        }
        assert_eq!(h.pass_model(lp.clone()), kOk);
        assert_eq!(h.get_num_col(), n);
        h.add_cols(1, &[0.], &[0.], &[1.], 0, &[], &[], &[]);
        assert_eq!(
            h.get_lp().integrality_.len() as HighsInt,
            if k == 0 || k == 2 { 0 } else { n + 1 }
        );
        if k >= 2 {
            assert_eq!(h.change_col_integrality(2, HighsVarType::kInteger), kOk);
        }
        assert_eq!(
            h.get_lp().integrality_.len() as HighsInt,
            if k == 0 { 0 } else { n + 1 }
        );
    }
}

#[test]
fn modify_empty_model() {
    let mut h = quiet();
    assert_eq!(h.change_col_integrality(0, HighsVarType::kInteger), kError);
    assert_eq!(h.change_col_cost(0, 1.), kError);
    assert_eq!(h.change_col_bounds(0, 1., 1.), kError);
    assert_eq!(h.change_row_bounds(0, 1., 1.), kError);
}

#[test]
fn zero_matrix_entries() {
    let mut h = quiet();
    let mut lp = HighsLp::default();
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![0.; 2];
    lp.col_lower_ = vec![0.; 2];
    lp.col_upper_ = vec![1.; 2];
    lp.row_lower_ = vec![-INF; 2];
    lp.row_upper_ = vec![5., 8.];
    lp.a_matrix_.start_ = vec![0, 2, 4];
    lp.a_matrix_.index_ = vec![0, 1, 0, 1];
    lp.a_matrix_.value_ = vec![1., 0., 0., 1.];
    assert_eq!(h.pass_model(lp), kOk);
}

#[test]
fn no_modification_on_error() {
    use HighsVarType::{kContinuous, kInteger};
    let mut lp = HighsLp::default();
    lp.num_col_ = 1;
    lp.num_row_ = 2;
    lp.col_cost_ = vec![-1.];
    lp.col_lower_ = vec![0.];
    lp.col_upper_ = vec![1.];
    lp.row_lower_ = vec![0.; 2];
    lp.row_upper_ = vec![INF; 2];
    lp.a_matrix_.num_col_ = 1;
    lp.a_matrix_.num_row_ = 2;
    lp.a_matrix_.start_ = vec![0, 2];
    lp.a_matrix_.index_ = vec![0, 1];
    lp.a_matrix_.value_ = vec![1., 1.];
    lp.integrality_ = vec![kInteger];
    lp.col_names_ = vec!["C".into()];
    lp.row_names_ = vec!["R0".into(), "R1".into()];
    let mut h = quiet();
    assert_eq!(h.pass_model(lp.clone()), kOk);
    assert_eq!(h.change_col_cost(-1, INF), kError);
    assert!(&lp == h.get_lp());
    assert_eq!(h.change_col_cost(0, INF), kOk);
    assert_eq!(h.change_col_cost(0, -1.), kOk);
    assert!(&lp == h.get_lp());
    assert_eq!(h.change_col_bounds(-1, INF, -INF), kError);
    assert!(&lp == h.get_lp());
    assert_eq!(h.change_col_bounds(0, -INF, -INF), kError);
    assert!(&lp == h.get_lp());
    assert_eq!(h.change_col_bounds(0, 1., -1.), kOk);
    assert_eq!(h.change_col_bounds(0, 0., 1.), kOk);
    assert!(&lp == h.get_lp());
    assert_eq!(h.change_row_bounds(-1, INF, -INF), kError);
    assert!(&lp == h.get_lp());
    assert_eq!(h.change_row_bounds(0, -INF, -INF), kError);
    assert!(&lp == h.get_lp());
    assert_eq!(h.change_row_bounds(0, 1., -1.), kOk);
    assert_eq!(h.change_row_bounds(0, 0., INF), kOk);
    assert!(&lp == h.get_lp());
    assert_eq!(h.change_col_integrality(-1, kContinuous), kError);
    assert!(&lp == h.get_lp());
    assert_eq!(h.change_col_integrality(0, kContinuous), kOk);
    assert_eq!(h.change_col_integrality(0, kInteger), kOk);
    assert!(&lp == h.get_lp());
    let mut index = [0];
    let value = [1.];
    assert_eq!(index.len(), value.len());
    index[0] = h.get_lp().num_row_;
    assert_eq!(h.add_col(1., 0., INF, 1, &index, &value), kError);
    assert!(&lp == h.get_lp());
    index[0] = h.get_lp().num_col_;
    assert_eq!(h.add_row(0., INF, 1, &index, &value), kError);
    assert!(&lp == h.get_lp());
}

#[test]
fn add_extreme_values() {
    let mut h = quiet();
    let large = [1., 10. * h.get_options().large_matrix_value];
    let small = [1., 0.1 * h.get_options().small_matrix_value];
    let ok = [1., 8.];
    for _ in 0..2 {
        assert_eq!(h.add_col(0., 0., 1., 0, &[], &[]), kOk);
    }
    let (mut cols, mut rows, mut nz) = (2, 0, 0);
    for col in [false, true] {
        for (l, u, v, status, added) in [
            (0., 1., large, kError, 0),
            (0., 1., small, kWarning, 1),
            (INF, INF, ok, kError, 0),
            (1., 0., ok, kOk, 2),
            (0., 1., ok, kOk, 2),
        ] {
            let result = if col {
                h.add_col(0., l, u, 2, &[0, 1], &v)
            } else {
                h.add_row(l, u, 2, &[0, 1], &v)
            };
            assert_eq!(result, status);
            if added > 0 {
                if col {
                    cols += 1;
                } else {
                    rows += 1;
                }
                nz += added;
            }
            let lp = h.get_lp();
            assert_eq!((lp.num_col_, lp.num_row_, lp.num_nz()), (cols, rows, nz));
        }
    }
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kInfeasible);
    Highs::reset_global_scheduler(true);
}

#[test]
fn issue_3671() {
    let mut h = quiet();
    h.add_cols(1, &[1.], &[0.], &[10.], 0, &[], &[], &[]);
    assert_eq!(h.delete_cols_by_mask(&mut []), kError);
}

impl Vectors {
    fn cols_by_set(&mut self, h: &Highs, set: &[HighsInt]) -> HighsStatus {
        h.get_cols_by_set(
            set.len() as HighsInt,
            set,
            &mut self.n,
            &mut self.cost,
            &mut self.lower,
            &mut self.upper,
            &mut self.nz,
            &mut self.start,
            &mut self.index,
            &mut self.value,
        )
    }
    fn cols_by_mask(&mut self, h: &Highs, mask: &[HighsInt]) -> HighsStatus {
        h.get_cols_by_mask(
            mask,
            &mut self.n,
            &mut self.cost,
            &mut self.lower,
            &mut self.upper,
            &mut self.nz,
            &mut self.start,
            &mut self.index,
            &mut self.value,
        )
    }
    fn rows_by_set(&mut self, h: &Highs, set: &[HighsInt]) -> HighsStatus {
        h.get_rows_by_set(
            set.len() as HighsInt,
            set,
            &mut self.n,
            &mut self.lower,
            &mut self.upper,
            &mut self.nz,
            &mut self.start,
            &mut self.index,
            &mut self.value,
        )
    }
    fn rows_by_mask(&mut self, h: &Highs, mask: &[HighsInt]) -> HighsStatus {
        h.get_rows_by_mask(
            mask,
            &mut self.n,
            &mut self.lower,
            &mut self.upper,
            &mut self.nz,
            &mut self.start,
            &mut self.index,
            &mut self.value,
        )
    }
}

#[test]
fn hot_start_after_delete() {
    let mut h = quiet();
    h.read_model(&crate::instance("avgas.mps"));
    h.run();
    let initial = h.get_info().simplex_iteration_count;
    let dim = h.get_lp().num_col_.max(h.get_lp().num_row_) as usize;
    let mut v = Vectors::new(1, dim);
    for c in [1, 4] {
        h.get_cols_by_range(
            c,
            c,
            &mut v.n,
            &mut v.cost,
            &mut v.lower,
            &mut v.upper,
            &mut v.nz,
            &mut v.start,
            &mut v.index,
            &mut v.value,
        );
        h.delete_cols_by_range(c, c);
        h.add_col(v.cost[0], v.lower[0], v.upper[0], v.nz, &v.index, &v.value);
        h.run();
        assert!(h.get_info().simplex_iteration_count < initial);
    }
    for r in [1, 8] {
        h.get_rows_by_range(
            r,
            r,
            &mut v.n,
            &mut v.lower,
            &mut v.upper,
            &mut v.nz,
            &mut v.start,
            &mut v.index,
            &mut v.value,
        );
        h.delete_rows_by_range(r, r);
        h.add_row(v.lower[0], v.upper[0], v.nz, &v.index, &v.value);
        h.run();
        assert!(h.get_info().simplex_iteration_count < initial);
    }
    let set = [1, 3, 4];
    let mut v = Vectors::new(3, 3 * dim);
    v.cols_by_set(&h, &set);
    h.delete_cols_by_set(3, &set);
    v.add_cols(&mut h);
    h.run();
    v.rows_by_set(&h, &set);
    h.delete_rows_by_set(3, &set);
    v.add_rows(&mut h);
    h.run();
    let mut mask = vec![0; dim];
    for i in [1, 4, 5] {
        mask[i] = 1;
    }
    v.cols_by_mask(&h, &mask);
    h.delete_cols_by_mask(&mut mask);
    v.add_cols(&mut h);
    h.run();
    let mut v = Vectors::new(dim, dim * dim);
    mask.fill(0);
    for i in [1, 4, 5, 8, 9] {
        mask[i] = 1;
    }
    v.rows_by_mask(&h, &mask);
    h.delete_rows_by_mask(&mut mask);
    v.add_rows(&mut h);
    h.run();
    Highs::reset_thread_scheduler(true);
}

fn test_all_delete_keep() {
    use highs::util::highs_utils::{HighsIndexCollection, update_out_in_index};
    let mut ic = HighsIndexCollection {
        dimension_: 10,
        set_num_entries_: 4,
        set_: vec![1, 4, 5, 8],
        mask_: vec![0, 1, 0, 0, 1, 1, 0, 0, 1, 0],
        ..Default::default()
    };
    // The C++ collection owns copies of the original set and mask.
    for (from, to) in [(3, 6), (0, 6), (3, 9)] {
        ic.from_ = from;
        ic.to_ = to;
        for kind in 0..3 {
            ic.is_interval_ = kind == 0;
            ic.is_set_ = kind == 1;
            ic.is_mask_ = kind == 2;
            let mut keep_to = if ic.is_interval_ {
                ic.from_ - 1
            } else if ic.is_set_ {
                ic.set_[0] - 1
            } else {
                ic.mask_.iter().position(|&x| x != 0).unwrap() as HighsInt - 1
            };
            let (mut del_from, mut del_to, mut keep_from, mut current) = (0, 0, 0, 0);
            for _ in 0..ic.dimension_ {
                update_out_in_index(
                    &ic,
                    &mut del_from,
                    &mut del_to,
                    &mut keep_from,
                    &mut keep_to,
                    &mut current,
                );
                if del_to >= ic.dimension_ - 1 || keep_to >= ic.dimension_ - 1 {
                    break;
                }
            }
        }
    }
}

fn check_lp_equal(a: &HighsLp, b: &HighsLp, infinite_bound: f64) {
    assert_eq!(a.a_matrix_.format_, b.a_matrix_.format_);
    assert_eq!(a.num_col_, b.num_col_);
    assert_eq!(a.num_row_, b.num_row_);
    assert_eq!(a.col_cost_, b.col_cost_);
    for (l0, l1, u0, u1) in [
        (&a.col_lower_, &b.col_lower_, &a.col_upper_, &b.col_upper_),
        (&a.row_lower_, &b.row_lower_, &a.row_upper_, &b.row_upper_),
    ] {
        for i in 0..l0.len() {
            if l0[i] <= -infinite_bound && l1[i] <= -infinite_bound {
                continue;
            }
            assert_eq!(l0[i], l1[i]);
            if u0[i] >= infinite_bound && u1[i] >= infinite_bound {
                continue;
            }
            assert_eq!(u0[i], u1[i]);
        }
    }
    let n = a.num_col_ as usize;
    let nz = a.a_matrix_.start_[n] as usize;
    assert_eq!(a.a_matrix_.start_[..=n], b.a_matrix_.start_[..=n]);
    assert_eq!(a.a_matrix_.index_[..nz], b.a_matrix_.index_[..nz]);
    assert_eq!(a.a_matrix_.value_[..nz], b.a_matrix_.value_[..nz]);
}

#[test]
fn lp_modification() {
    test_all_delete_keep();
    let options = highs::lp_data::highs_options::HighsOptions::new();
    let mut r = Vectors::default();
    let mut c = Vectors::default();
    for i in 0..avgas_num_row {
        Avgas.add_row(
            i,
            &mut r.n,
            &mut r.nz,
            &mut r.lower,
            &mut r.upper,
            &mut r.start,
            &mut r.index,
            &mut r.value,
        );
    }
    for i in 0..avgas_num_col {
        Avgas.add_col(
            i,
            &mut c.n,
            &mut c.nz,
            &mut c.cost,
            &mut c.lower,
            &mut c.upper,
            &mut c.start,
            &mut c.index,
            &mut c.value,
        );
    }
    let add_empty_cols =
        |h: &mut Highs| h.add_cols(c.n, &c.cost, &c.lower, &c.upper, 0, &[], &[], &[]);
    let mut avgas = Highs::new();
    avgas.pass_options(&options);
    avgas.set_option_value("output_flag", false);
    assert_eq!(avgas.pass_model(HighsLp::default()), kOk);
    assert_eq!(add_empty_cols(&mut avgas), kOk);
    assert_eq!(r.add_rows(&mut avgas), kOk);
    let mut h = Highs::new();
    h.pass_options(&options);
    h.set_option_value("output_flag", false);
    assert_eq!(h.set_option_value("highs_debug_level", 3), kOk);
    let mut lp = HighsLp::default();
    lp.model_name_ = "Building avgas".into();
    assert_eq!(h.pass_model(lp), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kNotset);
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kModelEmpty);
    assert_eq!(c.add_cols(&mut h), kError);
    assert_eq!(add_empty_cols(&mut h), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(r.add_rows(&mut h), kOk);
    check_lp_equal(h.get_lp(), avgas.get_lp(), options.infinite_bound);
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    let original = objective(&h);

    let cm = [0, 1, 0, 1, 0, 1, 0, 1];
    let cs = [1, 3, 5, 7];
    let mut v = Vectors::new(4, c.nz as usize);
    assert_eq!(
        h.get_cols_by_range(
            3,
            6,
            &mut v.n,
            &mut v.cost,
            &mut v.lower,
            &mut v.upper,
            &mut v.nz,
            &mut v.start,
            &mut v.index,
            &mut v.value
        ),
        kOk
    );
    assert_eq!(v.cols_by_set(&h, &[3, 7, 1, 5]), kError);
    assert_eq!(v.cols_by_set(&h, &cs), kOk);
    assert_eq!(v.cols_by_mask(&h, &cm), kOk);
    assert_eq!(h.delete_cols_by_range(0, -1), kOk);
    assert_eq!(h.delete_cols_by_range(0, c.n + 1), kError);
    assert_eq!(h.delete_cols_by_set(4, &cs), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(v.add_cols(&mut h), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!((objective(&h) - original).abs() < DOUBLE_EQUAL_TOLERANCE);
    assert_eq!(h.delete_cols_by_range(0, c.n - 1), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(h.delete_rows_by_range(0, r.n - 1), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(add_empty_cols(&mut h), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(r.add_rows(&mut h), kOk);
    assert_eq!(h.run(), kOk);

    let rs = [0, 1, 3, 5, 7, 8, 9];
    let rm = [1, 1, 0, 1, 0, 1, 0, 1, 1, 1];
    let mut rows = Vectors::new(7, r.nz as usize);
    assert_eq!(
        h.get_rows_by_range(
            0,
            3,
            &mut rows.n,
            &mut rows.lower,
            &mut rows.upper,
            &mut rows.nz,
            &mut rows.start,
            &mut rows.index,
            &mut rows.value
        ),
        kOk
    );
    assert_eq!(rows.rows_by_set(&h, &rs), kOk);
    assert_eq!(rows.rows_by_mask(&h, &rm), kOk);
    assert_eq!(rows.rows_by_set(&h, &rs), kOk);
    assert_eq!(h.delete_rows_by_set(7, &rs), kOk);
    let mut rest = Vectors::new(3, r.nz as usize);
    assert_eq!(rest.rows_by_set(&h, &[0, 1, 2]), kOk);
    assert_eq!(h.delete_rows_by_mask(&mut [1; 3]), kOk);
    assert_eq!(h.delete_cols_by_range(0, c.n - 1), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(rows.add_rows(&mut h), kError);
    assert_eq!(h.run(), kOk);
    assert_eq!(add_empty_cols(&mut h), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(rows.add_rows(&mut h), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(rest.add_rows(&mut h), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!((objective(&h) - original).abs() < DOUBLE_EQUAL_TOLERANCE);
    assert_eq!(h.delete_rows_by_range(0, -1), kOk);
    assert_eq!(h.delete_rows_by_range(0, r.n), kError);
    assert_eq!(v.cols_by_mask(&h, &cm), kOk);
    assert_eq!(h.delete_cols_by_set(4, &cs), kOk);
    assert_eq!(h.run(), kOk);
    let mut other = Vectors::new(4, c.nz as usize);
    let mut mask = [1; 4];
    assert_eq!(other.cols_by_mask(&h, &mask), kOk);
    assert_eq!(h.delete_rows_by_range(0, r.n - 1), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(h.delete_cols_by_mask(&mut mask), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(
        h.add_rows(rows.n, &rows.lower, &rows.upper, 0, &[], &[], &[]),
        kOk
    );
    assert_eq!(h.run(), kOk);
    assert_eq!(
        h.add_rows(
            rest.n,
            &rest.lower,
            &rest.upper,
            0,
            &rest.start,
            &rest.index,
            &rest.value
        ),
        kOk
    );
    assert_eq!(h.run(), kOk);
    assert_eq!(v.add_cols(&mut h), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert_eq!(other.add_cols(&mut h), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(*h.get_model_status(), HighsModelStatus::kOptimal);
    assert!(objective(&h) - original < 1e-10);
    for upper in [0., 1.] {
        assert_eq!(
            h.change_cols_bounds_by_set(4, &cs, &[0.; 4], &[upper; 4]),
            kOk
        );
        assert_eq!(h.run(), kOk);
    }
    assert!(objective(&h) - original < 1e-10);
    let lower = rs.map(|i| h.get_lp().row_lower_[i as usize]);
    assert_eq!(h.change_rows_bounds_by_set(7, &rs, &lower, &lower), kOk);
    assert_eq!(h.run(), kOk);
    let upper = rs.map(|i| h.get_lp().row_upper_[i as usize]);
    assert_eq!(h.change_rows_bounds_by_set(7, &rs, &lower, &upper), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(h.delete_rows_by_range(0, r.n - 1), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(h.delete_cols_by_range(0, c.n - 1), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(add_empty_cols(&mut h), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(r.add_rows(&mut h), kOk);
    assert_eq!(h.run(), kOk);

    assert_eq!(h.change_col_cost(7, INF), kOk);
    assert_eq!(h.change_col_cost(7, 77.), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(
        h.change_cols_cost_by_set(4, &cs, &[2.01, 2.31, 2.51, 2.71]),
        kOk
    );
    assert_eq!(h.run(), kOk);
    assert_eq!(h.change_row_bounds(2, INF, 3.21), kError);
    assert_eq!(h.change_row_bounds(2, -INF, 3.21), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(h.change_col_bounds(2, 0.21, -INF), kError);
    assert_eq!(h.change_col_bounds(2, 0.21, INF), kOk);
    assert_eq!(
        h.change_rows_bounds_by_set(
            7,
            &rs,
            &[-0.01, -0.11, -0.31, -0.51, -0.71, -0.81, -0.91],
            &[3.01, 3.11, 3.31, 3.51, 3.71, 3.81, 3.91]
        ),
        kOk
    );
    assert_eq!(
        h.change_cols_bounds_by_set(4, &cs, &[0.01, 0.31, 0.51, 0.71], &[1.01, 1.31, 1.51, 1.71]),
        kOk
    );
    assert_eq!(h.change_cols_cost_by_mask(&cm, &c.cost), kOk);
    assert_eq!(h.change_col_bounds(2, c.lower[2], c.upper[2]), kOk);
    assert_eq!(h.change_cols_bounds_by_mask(&cm, &c.lower, &c.upper), kOk);
    assert_eq!(h.change_rows_bounds_by_mask(&rm, &r.lower, &r.upper), kOk);
    assert_eq!(h.change_row_bounds(2, r.lower[2], r.upper[2]), kOk);
    avgas.set_matrix_format(MatrixFormat::kColwise);
    check_lp_equal(avgas.get_lp(), h.get_lp(), options.infinite_bound);
    for last in [false, true] {
        let n = h.get_num_col();
        let col = if last { n - 1 } else { 0 };
        assert_eq!(h.delete_cols_by_range(col, col), kOk);
        assert_eq!(h.get_num_col(), n - 1);
        assert_eq!(h.run(), kOk);
        let n = h.get_num_row();
        let row = if last { n - 1 } else { 0 };
        assert_eq!(h.delete_rows_by_range(row, row), kOk);
        assert_eq!(h.get_num_row(), n - 1);
        assert_eq!(h.run(), kOk);
    }
    assert_eq!(h.scale_col(-1, 2.), kError);
    assert_eq!(h.scale_col(h.get_num_col(), 2.), kError);
    assert_eq!(h.scale_col(0, 0.), kError);
    assert_eq!(h.scale_col(h.get_num_col() - 1, 2.), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(h.scale_col(0, -2.), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(h.scale_row(-1, 2.), kError);
    assert_eq!(h.scale_row(h.get_num_row(), 2.), kError);
    assert_eq!(h.scale_row(0, 0.), kError);
    assert_eq!(h.scale_row(0, 2.), kOk);
    assert_eq!(h.run(), kOk);
    assert_eq!(h.scale_row(h.get_num_row() - 1, -2.), kOk);
    assert_eq!(h.run(), kOk);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn issue_3672() {
    let mut h = quiet();
    h.add_cols(1, &[1.], &[0.], &[10.], 0, &[], &[], &[]);
    assert_eq!(h.change_objective_sense_raw(42), kError);
}

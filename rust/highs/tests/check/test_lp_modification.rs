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
fn lp_717_od() {
    let mut h = quiet();
    assert_eq!(h.add_col(0., -INF, INF, 0, &[], &[]), kOk);
    assert_eq!(h.add_row(2., INF, 1, &[0], &[1.]), kOk);
    assert_eq!(h.add_col(0., -INF, INF, 0, &[], &[]), kOk);
    assert_eq!(h.run(), kOk);
    Highs::reset_thread_scheduler(true);
}

fn full_717(cost: Vec<f64>, upper: Vec<f64>, start: Vec<i32>, index: Vec<i32>, value: Vec<f64>) {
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

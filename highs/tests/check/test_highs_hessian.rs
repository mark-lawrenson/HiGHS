//! Port of `check/TestHighsHessian.cpp`.
use highs::lp_data::{
    h_const::{
        HessianFormat::{self, *},
        ObjSense::*,
    },
    highs_options::HighsOptions,
    highs_status::HighsStatus::*,
};
use highs::model::{highs_hessian::HighsHessian, highs_hessian_utils::*};
use highs::util::highs_int::HighsInt;

fn matrix(format: HessianFormat, start: &[HighsInt], index: &[HighsInt], value: &[i32]) -> HighsHessian {
    HighsHessian {
        dim_: start.len() as HighsInt - 1,
        format_: format,
        start_: start.to_vec(),
        index_: index.to_vec(),
        value_: value.iter().map(|&v| v as f64).collect(),
        ..Default::default()
    }
}

#[test]
fn highs_hessian() {
    let mut options = HighsOptions::new();
    options.output_flag = false;
    options.set_log_options();
    let assess = |h: &mut HighsHessian| assess_hessian(h, &options, None);
    let square0 = matrix(
        kSquare,
        &[0, 4, 7, 9, 12, 15],
        &[0, 1, 3, 4, 0, 1, 4, 2, 3, 0, 2, 3, 0, 1, 4],
        &[5, 1, -1, 2, 1, 4, 1, 3, -1, -1, -1, 4, 2, 1, 5],
    );
    let tri0 = matrix(
        kTriangular,
        &[0, 4, 6, 8, 9, 10],
        &[0, 1, 3, 4, 1, 4, 2, 3, 3, 4],
        &[5, 1, -1, 2, 4, 1, 3, -1, 4, 5],
    );
    let mut square = square0.clone();
    let mut tri = tri0.clone();
    assert_eq!(assess(&mut square), kOk);
    assert!(ok_hessian_diagonal(&options, &mut square, kMinimize));
    assert!(!ok_hessian_diagonal(&options, &mut square, kMaximize));
    assert_eq!(assess(&mut tri), kOk);
    assert!(ok_hessian_diagonal(&options, &mut square, kMinimize));
    assert!(!ok_hessian_diagonal(&options, &mut square, kMaximize));
    assert_eq!(tri, tri0);
    assert_eq!(extract_triangular_hessian(&options, &mut square), kOk);
    assert_eq!(extract_triangular_hessian(&options, &mut tri), kOk);
    let mut negative = tri.clone();
    for i in [0, 4, 6, 8, 9] {
        negative.value_[i] *= -1.0;
    }
    assert_eq!(assess(&mut negative), kOk);
    assert!(!ok_hessian_diagonal(&options, &mut negative, kMinimize));
    assert!(ok_hessian_diagonal(&options, &mut negative, kMaximize));
    let mut h0 = matrix(
        kSquare,
        &[0, 1, 3, 4, 7, 10],
        &[0, 0, 1, 2, 0, 2, 3, 0, 1, 4],
        &[5, 2, 4, 3, -2, -2, 4, 4, 2, 5],
    );
    assert_eq!(assess(&mut h0), kError);
    let mut h1 = matrix(
        kSquare,
        &[0, 3, 5, 7, 10, 14],
        &[0, 3, 4, 0, 1, 2, 4, 0, 2, 3, 0, 1, 2, 4],
        &[5, -5, 1, 2, 4, 3, 1, 3, -2, 4, 3, 2, -1, 5],
    );
    assert_eq!(assess(&mut h1), kError);
    let mut indefinite = matrix(kTriangular, &[0, 2, 2, 3], &[0, 2, 2], &[2, 1, 4]);
    let nnz = indefinite.num_nz();
    assert_eq!(assess(&mut indefinite), kOk);
    assert_eq!(indefinite.num_nz(), nnz + 1);
    for col in 0..indefinite.dim_ {
        let el = indefinite.start_[col as usize] as usize;
        assert_eq!(indefinite.index_[el], col);
        indefinite.value_[el] *= -1.0;
    }
    assert_eq!(assess(&mut indefinite), kOk);
    assert!(!ok_hessian_diagonal(&options, &mut indefinite, kMinimize));
    assert!(ok_hessian_diagonal(&options, &mut indefinite, kMaximize));
    assert_eq!((square0.index_[12], square0.value_[12]), (0, 2.0));
    let check_opposite =
        |original: HighsHessian, [i41, i12, i14, i34]: [usize; 4], rows: [HighsInt; 4]| {
            for ((i, row), v) in [i41, i12, i14, i34]
                .into_iter()
                .zip(rows)
                .zip([0.0, 0.0, 1.0, 0.0])
            {
                assert_eq!((original.index_[i], original.value_[i]), (row, v));
            }
            let mut h = original.clone();
            assert_eq!(assess(&mut h), kWarning);
            assert_eq!(h, tri0);
            h = original.clone();
            h.value_[i41] = -1.0;
            h.value_[i14] = 2.0;
            assert_eq!(assess(&mut h), kWarning);
            assert_eq!(h, tri0);
            h = original;
            h.value_[i12] = -1.0;
            h.value_[i34] = -2.0;
            assert_eq!(assess(&mut h), kWarning);
        };
    check_opposite(
        matrix(
            kTriangular,
            &[0, 4, 6, 9, 10, 13],
            &[0, 1, 3, 4, 1, 4, 1, 2, 3, 3, 1, 3, 4],
            &[5, 1, -1, 2, 4, 0, 0, 3, -1, 4, 1, 0, 5],
        ),
        [5, 6, 10, 11],
        [4, 1, 1, 3],
    );
    tri = square0;
    tri.format_ = kTriangular;
    assert_eq!(assess(&mut tri), kWarning);
    check_opposite(
        matrix(
            kTriangular,
            &[0, 1, 5, 6, 10, 13],
            &[0, 0, 1, 2, 4, 2, 0, 2, 3, 4, 0, 1, 4],
            &[5, 1, 4, 0, 1, 3, -1, -1, 4, 0, 2, 0, 5],
        ),
        [11, 3, 4, 9],
        [1, 2, 4, 4],
    );
}

#[test]
fn square_near_symmetric_hessian() {
    let mut options = HighsOptions::new();
    options.output_flag = false;
    options.set_log_options();
    let mut square = HighsHessian {
        dim_: 3,
        format_: kSquare,
        start_: vec![0, 4, 6, 8],
        index_: vec![0, 1, 2, 1, 0, 1, 0, 2],
        value_: vec![5.0, 1.0, 1.0, 0.1, 1.1, 4.0, 1.0 + 1e-15, 3.0],
        ..Default::default()
    };
    assert_eq!(assess_hessian(&mut square, &options, None), kOk);
}

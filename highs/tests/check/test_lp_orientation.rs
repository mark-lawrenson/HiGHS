//! Port of `check/TestLpOrientation.cpp`.
use crate::avgas::*;
use highs::highs_api::highs::Highs;
use highs::lp_data::{h_const::MatrixFormat, highs_lp::HighsLp, highs_status::HighsStatus::kOk};
use highs::util::highs_int::HighsInt;

#[test]
fn lp_orientation() {
    let mut lp = HighsLp::default();
    let (mut row_nz, mut col_nz) = (0, 0);
    let (mut start, mut index, mut value) = (vec![], vec![], vec![]);
    for row in 0..avgas_num_row {
        Avgas.add_row(
            row,
            &mut lp.num_row_,
            &mut row_nz,
            &mut lp.row_lower_,
            &mut lp.row_upper_,
            &mut start,
            &mut index,
            &mut value,
        );
    }
    start.push(row_nz);
    let a = &mut lp.a_matrix_;
    a.start_.clear();
    for col in 0..avgas_num_col {
        Avgas.add_col(
            col,
            &mut lp.num_col_,
            &mut col_nz,
            &mut lp.col_cost_,
            &mut lp.col_lower_,
            &mut lp.col_upper_,
            &mut a.start_,
            &mut a.index_,
            &mut a.value_,
        );
    }
    a.start_.push(col_nz);
    assert_eq!(col_nz, row_nz);
    a.format_ = MatrixFormat::kColwise;
    a.num_col_ = lp.num_col_;
    a.num_row_ = lp.num_row_;
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    assert_eq!(h.get_lp().a_matrix_.format_, MatrixFormat::kColwise);
    let solve = |h: &mut Highs| {
        h.run();
        assert!((h.get_info().objective_function_value + 7.75).abs() < 1e-5);
    };
    h.pass_model(lp.clone());
    solve(&mut h);
    lp.ensure_rowwise();
    h.pass_model(lp.clone());
    solve(&mut h);
    lp.ensure_colwise();
    h.pass_model(lp.clone());
    solve(&mut h);
    h.clear_model();
    assert_eq!(
        h.add_cols(
            lp.num_col_,
            &lp.col_cost_,
            &lp.col_lower_,
            &lp.col_upper_,
            0,
            &[],
            &[],
            &[]
        ),
        kOk
    );
    assert_eq!(
        h.add_rows(
            lp.num_row_,
            &lp.row_lower_,
            &lp.row_upper_,
            row_nz,
            &start,
            &index,
            &value
        ),
        kOk
    );
    solve(&mut h);
    h.clear_model();
    h.add_cols(
        lp.num_col_,
        &lp.col_cost_,
        &lp.col_lower_,
        &lp.col_upper_,
        0,
        &[],
        &[],
        &[],
    );
    let (mut lower, mut upper) = (0.0, 0.0);
    for row in 0..avgas_num_row {
        Avgas.get_row(row, &mut lower, &mut upper, &mut index, &mut value);
        assert_eq!(
            h.add_row(lower, upper, index.len() as HighsInt, &index, &value),
            kOk
        );
    }
    solve(&mut h);
    Highs::reset_thread_scheduler(true);
}

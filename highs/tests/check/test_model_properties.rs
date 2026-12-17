//! Port of `check/TestModelProperties.cpp`.
use highs::highs_api::highs::Highs;
use highs::lp_data::{
    h_const::{HighsBasisStatus::*, HighsVarType::*, kHighsInf},
    h_struct::HighsIllConditioning,
    highs_lp::HighsLp,
    highs_status::HighsStatus::kOk,
};
use highs::util::highs_int::HighsInt;

fn check_conditioning(rhs: Vec<f64>, start: Vec<HighsInt>, index: Vec<HighsInt>) {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    let n = rhs.len();
    let mut lp = HighsLp::default();
    lp.num_col_ = n as HighsInt;
    lp.num_row_ = n as HighsInt;
    lp.col_cost_ = rhs.clone();
    lp.col_lower_ = vec![0.0; n];
    lp.col_upper_ = vec![kHighsInf; n];
    lp.row_lower_ = rhs;
    lp.row_upper_ = vec![kHighsInf; n];
    lp.a_matrix_.start_ = start;
    lp.a_matrix_.value_ = vec![1.0; index.len()];
    *lp.a_matrix_.value_.last_mut().unwrap() += 1e-4;
    lp.a_matrix_.index_ = index;
    h.pass_model(lp);
    h.run();
    let mut ill = HighsIllConditioning::default();
    h.get_ill_conditioning(&mut ill, true, 0, 1e-4);
    assert_eq!(ill.record.len(), n);
    for r in &ill.record[..2] {
        assert!(r.multiplier.abs() > 0.45);
        assert!(r.multiplier.abs() < 0.55);
    }
    h.get_ill_conditioning(&mut ill, false, 0, 1e-4);
    if n == 2 {
        for bound in [0.1, 1.0, 10.0] {
            assert_eq!(h.get_ill_conditioning(&mut ill, true, 1, bound), kOk);
        }
        Highs::reset_thread_scheduler(true);
    }
}

#[test]
fn simplest_ill_conditioning() {
    check_conditioning(vec![2.0, 2.0 + 1e-4], vec![0, 2, 4], vec![0, 1, 0, 1]);
}

#[test]
fn simple_ill_conditioning() {
    check_conditioning(
        vec![3.0, 2.0, 3.0 + 1e-4],
        vec![0, 3, 5, 8],
        vec![0, 1, 2, 0, 2, 0, 1, 2],
    );
}

#[test]
fn afiro_ill_conditioning() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.read_model(&crate::instance("afiro.mps"));
    let mut index = vec![0; h.get_lp().num_col_ as usize];
    let mut value = vec![0.0; index.len()];
    let mut nz = 0;
    h.run();
    h.get_lp()
        .a_matrix_
        .get_row(0, &mut nz, &mut index, &mut value);
    value[0] += 1e-4;
    h.add_row(0.0, 0.0, nz, &index, &value);
    let bad = h.get_lp().num_row_ - 1;
    h.pass_row_name(bad, "R09bad");
    let mut basis = h.get_basis().clone();
    let nonbasic = (1..h.get_lp().num_row_ as usize).find(|&r| basis.row_status[r] != kBasic);
    assert_eq!(basis.row_status[bad as usize], kBasic);
    assert!(nonbasic.is_some());
    basis.row_status[bad as usize] = kLower;
    basis.row_status[nonbasic.unwrap()] = kBasic;
    h.set_basis(&basis, "");
    let mut ill = HighsIllConditioning::default();
    h.get_ill_conditioning(&mut ill, true, 0, 1e-4);
    h.get_ill_conditioning(&mut ill, false, 0, 1e-4);
}

#[test]
fn infinite_bounds() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    let mut lp = HighsLp::default();
    lp.col_lower_ = [-1e25, 0.0, -1e12, 0.0, -1e25, -1e12].repeat(2);
    lp.col_upper_ = [0.0, 1e25, 0.0, 1e12, 1e25, 1e12].repeat(2);
    lp.num_col_ = lp.col_lower_.len() as HighsInt;
    lp.col_cost_ = vec![0.0; 12];
    lp.integrality_ = vec![
        kContinuous,
        kContinuous,
        kInteger,
        kInteger,
        kContinuous,
        kInteger,
        kSemiContinuous,
        kSemiContinuous,
        kSemiInteger,
        kSemiInteger,
        kSemiContinuous,
        kSemiInteger,
    ];
    assert_eq!(h.pass_model(lp), kOk);
}

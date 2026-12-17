//! Port of `check/TestHighsModel.cpp`.
use crate::special_lps::SpecialLps;
use highs::highs_api::highs::Highs;
use highs::lp_data::{h_const::HighsVarType::*, highs_lp::HighsLp, highs_status::HighsStatus::*};
use highs::model::highs_model::HighsModel;

#[test]
fn highs_model() {
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    h.read_model(&crate::instance("adlittle.mps"));
    let mut model = HighsModel::default();
    model.lp_ = h.get_lp().clone();
    let dim = model.lp_.num_col_;
    model.hessian_.dim_ = dim;
    model.hessian_.start_ = (0..=dim).collect();
    model.hessian_.index_ = (0..dim).collect();
    model.hessian_.value_ = vec![1.0; dim as usize];
    assert_eq!(h.pass_model(model.clone()), kOk);
    assert_eq!(h.run(), kOk);
    h.clear();
    model.clear();
    SpecialLps.distillation_lp(&mut model.lp_, &mut Default::default(), &mut 0.0);
    let dim = model.lp_.num_col_;
    model.hessian_.dim_ = dim;
    model.hessian_.start_ = vec![0; dim as usize + 1];
    h.set_option_value("output_flag", false);
    assert_eq!(h.pass_model(model.clone()), kOk);
    assert_eq!(dim, 2);
    model.hessian_.start_ = vec![0, 1, 2];
    model.hessian_.index_ = vec![0, 1];
    model.hessian_.value_ = vec![1e-12, -1.0];
    assert_eq!(h.pass_model(model), kWarning);
    assert_eq!(h.run(), kError);
    Highs::reset_thread_scheduler(true);
}

#[test]
fn highs_integrality() {
    let mut lp = HighsLp::default();
    let mut status = Default::default();
    let mut optimum = 0.0;
    SpecialLps.distillation_lp(&mut lp, &mut status, &mut optimum);
    let mut h = Highs::new();
    h.set_option_value("output_flag", false);
    let mut kind = kInteger;
    for types in [vec![], vec![kContinuous; 2]] {
        lp.integrality_ = types;
        h.pass_model(lp.clone());
        assert_eq!(h.get_col_integrality(-1, &mut kind), kError);
        assert_eq!(h.get_col_integrality(0, &mut kind), kOk);
        assert_eq!(kind, kContinuous);
        assert_eq!(h.get_col_integrality(lp.num_col_, &mut kind), kError);
    }
    h.run();
    assert_eq!(*h.get_model_status(), status);
    assert!((h.get_info().objective_function_value - optimum).abs() < 1e-5);
    assert_eq!(h.change_col_integrality(0, kInteger), kOk);
    assert_eq!(h.get_col_integrality(0, &mut kind), kOk);
    assert_eq!(kind, kInteger);
    Highs::reset_thread_scheduler(true);
}

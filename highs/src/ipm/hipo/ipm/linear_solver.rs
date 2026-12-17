//! Port of `highs/ipm/hipo/ipm/LinearSolver.h`.
use super::super::auxiliary::{
    auxiliary::{Clock, permute_vector},
    int_config::Int,
};
use super::{
    control::Control, factor_highs_solver::FactorHighsSolver, info::*, ipm_data::IpmData,
    kkt_matrix::KktMatrix, model::Model, options::Options, parameters::*, status::*,
    up_looking_solver::UpLookingSolver,
};
use crate::lp_data::highs_options::{kHipoFactorMultifrontal, kHipoFactorUplooking};
pub const kFactorHighsType: Int = 1;
pub const kUpLookingType: Int = 2;
pub enum Factor {
    Multifrontal(Box<FactorHighsSolver>),
    UpLooking(UpLookingSolver),
}
pub struct LinearSolver {
    pub valid_: bool,
    pub factor_: Factor,
    pub kkt_: KktMatrix,
    pub as_buffer_: Vec<f64>,
}
impl LinearSolver {
    pub fn new(options: &Options) -> Self {
        Self {
            valid_: false,
            factor_: Factor::Multifrontal(Box::new(FactorHighsSolver::new(options))),
            kkt_: KktMatrix::new(),
            as_buffer_: vec![],
        }
    }
    pub fn setup(
        &mut self,
        model: &Model,
        options: &mut Options,
        info: &mut Info,
        control: &Control,
    ) -> Int {
        let Factor::Multifrontal(fh) = &mut self.factor_ else {
            unreachable!()
        };
        let status = fh.with_control(control, |f| f.setup(&mut self.kkt_, model, options, info));
        if status != 0 {
            return status;
        }
        fh.fh_.new_iter();
        let s = &self.kkt_.s;
        let n = self.kkt_.n() as f64;
        let switch = match options.factor.as_str() {
            kHipoFactorMultifrontal => false,
            kHipoFactorUplooking => true,
            _ => {
                s.flops() < kUplookFlopsThresh
                    || (s.nz() as f64) < kUplookNzPerColLower * n
                    || s.flops() < kUplookSpopsRatioLower * s.spops()
                    || ((s.nz() as f64) < kUplookNzPerColUpper * n
                        && s.flops() < kUplookSpopsRatioUpper * s.spops())
            }
        };
        let status = fh.check_memory(&self.kkt_, options);
        if status != 0 {
            return status;
        }
        if switch {
            let mut up = UpLookingSolver::default();
            up.setup(&self.kkt_, model);
            self.factor_ = Factor::UpLooking(up);
            self.clear();
        }
        kOk
    }
    pub fn clear(&mut self) {
        self.valid_ = false;
        if let Factor::Multifrontal(fh) = &mut self.factor_ {
            fh.fh_.new_iter();
        }
    }
    pub fn solver_type(&self) -> Int {
        match self.factor_ {
            Factor::Multifrontal(_) => kFactorHighsType,
            Factor::UpLooking(_) => kUpLookingType,
        }
    }
    pub fn effort(&self) -> (f64, f64, f64) {
        let s = &self.kkt_.s;
        match &self.factor_ {
            Factor::Multifrontal(_) => (s.flops(), s.spops(), s.nz() as f64),
            Factor::UpLooking(up) => (up.flops_, 0., up.val_l_.len() as f64),
        }
    }
    pub fn factor(
        &mut self,
        model: &Model,
        info: &mut Info,
        regul: &Regularisation,
        control: &Control,
        scaling: &[f64],
    ) -> Int {
        debug_assert!(!self.valid_);
        // Without rows the normal equations are empty, and FactorHighs cannot
        // factorise an empty matrix. There is nothing to factorise.
        if matches!(self.factor_, Factor::Multifrontal(_)) && self.kkt_.is_ne() && self.kkt_.n() == 0 {
            self.valid_ = true;
            return kOk;
        }
        let k = &mut self.kkt_;
        if k.is_as() {
            k.build_as_values(model, info, scaling);
        } else if k.is_ne() {
            k.build_ne_values(model, info, regul, scaling);
        } else {
            return kErrorFactorise;
        }
        let clock = Clock::new();
        let status = match &mut self.factor_ {
            Factor::Multifrontal(fh) => {
                let (p, r, v) = k.matrix();
                fh.fh_.set_regularisation(regul.primal, regul.dual);
                fh.with_control(control, |f| f.fh_.factorise(&k.s, k.n(), k.nz(), r, p, v))
            }
            Factor::UpLooking(up) => up.factor(k, regul, control),
        };
        if status != 0 {
            return kErrorFactorise;
        }
        info.times[kFactoriseTime] += clock.stop();
        info.factor_number += 1;
        self.valid_ = true;
        kOk
    }
    pub fn solve(
        &mut self,
        rhs_x: &[f64],
        rhs_y: &[f64],
        lhs_x: &mut [f64],
        lhs_y: &mut [f64],
        info: &mut Info,
        data: &mut IpmData,
    ) -> Int {
        debug_assert!(self.valid_);
        let mut clock = Clock::new();
        let n = rhs_x.len();
        let empty_ne = self.kkt_.is_ne() && self.kkt_.n() == 0;
        let x = if self.kkt_.is_as() {
            self.as_buffer_.clear();
            self.as_buffer_.extend_from_slice(rhs_x);
            self.as_buffer_.extend_from_slice(rhs_y);
            info.times[kInsertSplitTime] += clock.stop();
            &mut self.as_buffer_[..]
        } else {
            lhs_y.copy_from_slice(rhs_y);
            &mut *lhs_y
        };
        clock.start();
        match &self.factor_ {
            Factor::Multifrontal(fh) => {
                if empty_ne {
                    return kOk;
                }
                if fh.fh_.solve(x, 1) != 0 {
                    return kErrorSolve;
                }
            }
            Factor::UpLooking(up) => up.solve(x, self.kkt_.s.iperm()),
        }
        info.times[kSolveTime] += clock.stop();
        info.solve_number += 1;
        data.back().num_solves += 1;
        if self.kkt_.is_as() {
            clock.start();
            lhs_x.copy_from_slice(&self.as_buffer_[..n]);
            lhs_y.copy_from_slice(&self.as_buffer_[n..]);
            info.times[kInsertSplitTime] += clock.stop();
        }
        kOk
    }
    pub fn get_reg(&self, reg: &mut [f64]) {
        match &self.factor_ {
            Factor::Multifrontal(fh) => fh.fh_.get_regularisation(reg),
            Factor::UpLooking(up) => {
                reg.copy_from_slice(&up.regularisation_);
                permute_vector(reg, self.kkt_.s.iperm());
            }
        }
    }
}

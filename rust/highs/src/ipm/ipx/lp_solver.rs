//! Port of `highs/ipm/ipx/lp_solver.cc`, `highs/ipm/ipx/lp_solver.h`.

use super::{basis::Basis, control::Control, ipx_internal::*, iterate::Iterate, model::Model};
use crate::lp_data::highs_callback::HighsCallback;

#[derive(Default)]
pub struct LpSolver {
    // Basis and Iterate retain these addresses even if LpSolver moves.
    control_: Box<Control>,
    model_: Box<Model>,
    info_: Info,
    iterate_: Option<Iterate>,
    basis_: Option<Basis>,
    x_crossover_: Vector,
    y_crossover_: Vector,
    z_crossover_: Vector,
    crossover_weights_: Vector,
    basic_statuses_: Vec<Int>,
}
impl LpSolver {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn set_parameters(&mut self, p: Parameters) {
        self.control_.set_parameters(&p)
    }
    pub fn get_parameters(&self) -> Parameters {
        self.control_.parameters().clone()
    }
    pub fn set_callback(&mut self, c: *mut HighsCallback) {
        self.control_.set_callback(c)
    }
    pub fn get_info(&self) -> Info {
        self.info_
    }
    pub fn clear_solution(&mut self) {
        self.iterate_ = None;
        self.basis_ = None;
        self.x_crossover_.clear();
        self.y_crossover_.clear();
        self.z_crossover_.clear();
        self.crossover_weights_.clear();
        self.basic_statuses_ = vec![];
        self.info_ = Info::default();
        self.model_.get_info(&mut self.info_);
    }
    pub fn clear_model(&mut self) {
        self.model_.clear();
        self.clear_solution();
    }
    pub fn load_model(
        &mut self,
        num_var: Int,
        offset: f64,
        obj: &[f64],
        lb: &[f64],
        ub: &[f64],
        num_constr: Int,
        ap: &[Int],
        ai: &[Int],
        ax: &[f64],
        rhs: &[f64],
        constr_type: &[u8],
    ) -> Int {
        self.clear_model();
        let err = self.model_.load(
            &self.control_,
            num_constr,
            num_var,
            ap,
            ai,
            ax,
            rhs,
            constr_type,
            offset,
            obj,
            lb,
            ub,
        );
        self.model_.get_info(&mut self.info_);
        err
    }
    pub fn solve(&mut self) -> Int {
        todo!()
    }
    pub fn crossover_from_starting_point(
        &mut self,
        x: &[f64],
        slack: &[f64],
        y: &[f64],
        z: &[f64],
    ) -> Int {
        todo!()
    }
    pub fn get_interior_solution(
        &self,
        x: &mut [f64],
        xl: &mut [f64],
        xu: &mut [f64],
        slack: &mut [f64],
        y: &mut [f64],
        zl: &mut [f64],
        zu: &mut [f64],
    ) -> Int {
        let Some(pt) = &self.iterate_ else { return -1 };
        self.model_.postsolve_interior_solution(
            pt.x(),
            pt.xl(),
            pt.xu(),
            pt.y(),
            pt.zl(),
            pt.zu(),
            Some(x),
            Some(xl),
            Some(xu),
            Some(slack),
            Some(y),
            Some(zl),
            Some(zu),
        );
        0
    }
    pub fn get_basic_solution(
        &self,
        x: &mut [f64],
        slack: &mut [f64],
        y: &mut [f64],
        z: &mut [f64],
        cbasis: &mut [Int],
        vbasis: &mut [Int],
    ) -> Int {
        if self.basic_statuses_.is_empty() {
            return -1;
        }
        self.model_.postsolve_basic_solution(
            &self.x_crossover_,
            &self.y_crossover_,
            &self.z_crossover_,
            &self.basic_statuses_,
            Some(x),
            Some(slack),
            Some(y),
            Some(z),
        );
        self.model_
            .postsolve_basis(&self.basic_statuses_, Some(cbasis), Some(vbasis));
        0
    }
}

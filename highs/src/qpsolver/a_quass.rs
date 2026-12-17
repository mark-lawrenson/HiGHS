//! Port of `highs/qpsolver/a_quass.cpp`, `highs/qpsolver/a_quass.hpp`.
use crate::util::highs_int::HighsInt;
use super::{
    a_asm::QpHotstartInformation,
    feasibility_bounded::compute_starting_point_bounded,
    feasibility_highs::compute_starting_point_highs,
    instance::Instance,
    qpconst::{
        BasisStatus::*,
        QpModelStatus::{self, *},
    },
    quass::Quass,
};
use crate::{
    lp_data::{
        h_const::*,
        h_struct::{HighsBasis, HighsSolution},
        highs_callback::HighsCallback,
        highs_status::HighsStatus,
    },
    util::highs_timer::HighsTimer,
};

impl Quass {
    pub fn solveqp(
        &mut self,
        inst: &mut Instance,
        timer: &HighsTimer,
        cb: &mut HighsCallback,
        basis: &mut HighsBasis,
        sol: &mut HighsSolution,
        status: &mut HighsModelStatus,
    ) -> HighsStatus {
        let (n, m) = (inst.lp.num_col_, inst.lp.num_row_);
        let q = &mut inst.q.mat;
        let reg = inst.options.qp_regularization_value;
        for j in 0..q.num_col as usize {
            for k in q.start[j] as usize..q.start[j + 1] as usize {
                if q.index[k] == j as HighsInt {
                    q.value[k] += reg;
                }
            }
        }
        if q.is_oracle() {
            q.oracle_.shift_ = reg;
        }
        let mut start = QpHotstartInformation::new(n, m);
        if m == 0 && (n <= 5000 || q.is_diagonal()) {
            let outcome = compute_starting_point_bounded(inst, &mut start);
            if outcome == kOptimal {
                self.x = start.primal;
                return self.quass2highs(inst, outcome, basis, sol, status);
            }
            if matches!(outcome, kUnbounded | kNonConvex) {
                return self.quass2highs(inst, outcome, basis, sol, status);
            }
        } else if let Err(outcome) =
            compute_starting_point_highs(inst, &mut start, basis, sol, timer, &mut self.phase1)
        {
            return self.quass2highs(inst, outcome, basis, sol, status);
        }
        if cb.user_callback.is_some() {
            if cb.active[kCallbackQpFirstFeasiblePoint as usize] != 0 {
                cb.clear_highs_callback_output();
                cb.data_out.qp_solution.clone_from(&start.primal.value);
                cb.callback_action(kCallbackQpFirstFeasiblePoint, "QP: first feasible solution");
            }
            self.x.clone_from(&start.primal);
            if self.interrupt(inst, cb) {
                *status = HighsModelStatus::kInterrupt;
                return HighsStatus::kOk;
            }
        }
        let outcome = match self.solve(inst, start, timer, cb) {
            Ok(s) | Err(s) => s,
        };
        self.quass2highs(inst, outcome, basis, sol, status)
    }
    fn quass2highs(
        &self,
        inst: &Instance,
        outcome: QpModelStatus,
        basis: &mut HighsBasis,
        sol: &mut HighsSolution,
        status: &mut HighsModelStatus,
    ) -> HighsStatus {
        use HighsModelStatus as H;
        *status = match outcome {
            kOptimal => H::kOptimal,
            kUnbounded => H::kUnbounded,
            kInfeasible => H::kInfeasible,
            kIterationLimit => H::kIterationLimit,
            kTimeLimit => H::kTimeLimit,
            kInterrupt => H::kInterrupt,
            kNotset => H::kNotset,
            _ => H::kSolveError,
        };
        if matches!(*status, H::kSolveError | H::kNotset) {
            return HighsStatus::kError;
        }
        let m = inst.lp.num_row_ as usize;
        let sense = inst.lp.sense_ as i32 as f64;
        sol.col_value.clone_from(&self.x.value);
        sol.row_value.clone_from(&self.rows.value);
        sol.row_dual = self.dual[..m].iter().map(|v| sense * v).collect();
        sol.col_dual = self.dual[m..].iter().map(|v| sense * v).collect();
        sol.value_valid = true;
        sol.dual_valid = true;
        let convert = |s: &_| match s {
            kActiveAtLower => HighsBasisStatus::kLower,
            kActiveAtUpper => HighsBasisStatus::kUpper,
            kInactiveInBasis => HighsBasisStatus::kNonbasic,
            kInactive => HighsBasisStatus::kBasic,
        };
        basis.col_status = self.status[m..].iter().map(convert).collect();
        basis.row_status = self.status[..m].iter().map(convert).collect();
        basis.valid = true;
        basis.alien = false;
        basis.useful = true;
        if matches!(outcome, kIterationLimit | kTimeLimit | kInterrupt) {
            HighsStatus::kWarning
        } else {
            HighsStatus::kOk
        }
    }
}

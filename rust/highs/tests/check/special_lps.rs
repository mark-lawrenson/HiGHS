//! Port of `check/SpecialLps.h`.
// Off until api's Highs, HighsInfo and HighsModelStatus declarations are on
// `rust`. Remove this line then, and fix the calls to the real signatures.
#![cfg(any())]
use highs::highs_api::highs::Highs;
use highs::lp_data::h_const::*;
use highs::lp_data::highs_lp::HighsLp;
use highs::lp_data::highs_status::HighsModelStatus;
use highs::util::highs_int::HighsInt;

pub const inf: f64 = kHighsInf;

#[derive(Default)]
pub struct SpecialLps;

impl SpecialLps {
    pub fn issue272_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
        optimal_objective: &mut f64,
    ) {
        lp.model_name_ = "issue272".to_string();
        lp.num_col_ = 2;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![3.0, 2.0];
        lp.col_lower_ = vec![0.0, 0.0];
        lp.col_upper_ = vec![inf, inf];
        lp.row_lower_ = vec![-inf, -inf];
        lp.row_upper_ = vec![23.0, 10.0];
        lp.a_matrix_.start_ = vec![0, 2, 4];
        lp.a_matrix_.index_ = vec![0, 1, 0, 1];
        lp.a_matrix_.value_ = vec![3.0, 5.0, 6.0, 2.0];
        lp.sense_ = ObjSense::kMaximize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kOptimal;
        *optimal_objective = 8.83333333333333;
    }

    pub fn issue280_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
        optimal_objective: &mut f64,
    ) {
        lp.model_name_ = "issue280".to_string();
        lp.num_col_ = 2;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![-1.0, 1.0];
        lp.col_lower_ = vec![1.0, 2.0];
        lp.col_upper_ = vec![1.0, 2.0];
        lp.row_lower_ = vec![-inf, 2.0];
        lp.row_upper_ = vec![1.0, 2.0];
        lp.a_matrix_.start_ = vec![0, 1, 2];
        lp.a_matrix_.index_ = vec![0, 1];
        lp.a_matrix_.value_ = vec![1.0, 1.0];
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kOptimal;
        *optimal_objective = 1.0;
    }

    pub fn issue282_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
        optimal_objective: &mut f64,
    ) {
        lp.model_name_ = "issue282".to_string();
        lp.num_col_ = 2;
        lp.num_row_ = 3;
        lp.col_cost_ = vec![-3.0, -2.0];
        lp.col_lower_ = vec![0.0, 0.0];
        lp.col_upper_ = vec![inf, inf];
        lp.row_lower_ = vec![-inf, -inf, -inf];
        lp.row_upper_ = vec![10.0, 8.0, 4.0];
        lp.a_matrix_.start_ = vec![0, 3, 5];
        lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1];
        lp.a_matrix_.value_ = vec![2.0, 1.0, 1.0, 1.0, 1.0];
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kOptimal;
        *optimal_objective = -18.0;
    }

    pub fn issue285_lp(&self, lp: &mut HighsLp, require_model_status: &mut HighsModelStatus) {
        lp.model_name_ = "issue285".to_string();
        lp.num_col_ = 2;
        lp.num_row_ = 3;
        lp.col_cost_ = vec![-4.0, 1.0];
        lp.col_lower_ = vec![2.0, 0.0];
        lp.col_upper_ = vec![2.0, inf];
        lp.row_lower_ = vec![-inf, -inf, -inf];
        lp.row_upper_ = vec![14.0, 0.0, 3.0];
        lp.a_matrix_.start_ = vec![0, 2, 5];
        lp.a_matrix_.index_ = vec![0, 2, 0, 1, 2];
        lp.a_matrix_.value_ = vec![7.0, 2.0, -2.0, 1.0, -2.0];
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kInfeasible;
    }

    pub fn issue295_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
        optimal_objective: &mut f64,
    ) {
        lp.model_name_ = "issue295".to_string();
        lp.num_col_ = 5;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![0.0, 0.0, 0.0, 1.0, -1.0];
        lp.col_lower_ = vec![-inf, -inf, -inf, -1.0, -1.0];
        lp.col_upper_ = vec![inf, inf, inf, 1.0, 1.0];
        lp.row_lower_ = vec![-inf, -inf];
        lp.row_upper_ = vec![2.0, -2.0];
        lp.a_matrix_.start_ = vec![0, 1, 2, 2, 2, 2];
        lp.a_matrix_.index_ = vec![0, 1];
        lp.a_matrix_.value_ = vec![1.0, 1.0];
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kOptimal;
        *optimal_objective = -2.0;
    }

    pub fn issue306_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
        optimal_objective: &mut f64,
    ) {
        lp.model_name_ = "issue30".to_string();
        lp.num_col_ = 10;
        lp.num_row_ = 6;
        lp.col_cost_ = vec![-1.64, 0.7, 1.8, -1.06, -1.16, 0.26, 2.13, 1.53, 0.66, 0.28];
        lp.col_lower_ = vec![-0.84, -0.97, 0.34, 0.4, -0.33, -0.74, 0.47, 0.09, -1.45, -0.73];
        lp.col_upper_ = vec![0.37, 0.02, 2.86, 0.86, 1.18, 0.5, 1.76, 0.17, 0.32, -0.15];
        lp.row_lower_ = vec![0.9626, -1e+200, -1e+200, -1e+200, -1e+200, -1e+200];
        lp.row_upper_ = vec![0.9626, 0.615, 0.0, 0.172, -0.869, -0.022];
        lp.a_matrix_.start_ = vec![0, 0, 1, 2, 5, 5, 6, 7, 9, 10, 12];
        lp.a_matrix_.index_ = vec![4, 4, 0, 1, 3, 0, 4, 1, 5, 0, 1, 4];
        lp.a_matrix_.value_ =
            vec![-1.22, -0.25, 0.93, 1.18, 0.43, 0.65, -2.06, -0.2, -0.25, 0.83, -0.22, 1.37];
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kOptimal;
        *optimal_objective = -1.191;
    }

    pub fn issue425_lp(&self, lp: &mut HighsLp, require_model_status: &mut HighsModelStatus) {
        lp.model_name_ = "issue425".to_string();
        lp.num_col_ = 4;
        lp.num_row_ = 4;
        lp.col_cost_ = vec![1.0, 1.0, 1.0, 2.0];
        lp.col_lower_ = vec![0.0, 0.0, 0.0, 0.0];
        lp.col_upper_ = vec![inf, inf, inf, inf];
        lp.row_lower_ = vec![1.0, 2.0, 2.0, 4.0];
        lp.row_upper_ = vec![1.0, 2.0, 2.0, 4.0];
        lp.a_matrix_.start_ = vec![0, 3, 5, 6, 7];
        lp.a_matrix_.index_ = vec![0, 2, 3, 1, 3, 3, 3];
        lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0];
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kInfeasible;
    }

    pub fn issue669_lp(&self, lp: &mut HighsLp, require_model_status: &mut HighsModelStatus) {
        lp.model_name_ = "issue669".to_string();
        lp.num_col_ = 27;
        lp.num_row_ = 9;
        let zero_vector_col = vec![0.0; lp.num_col_ as usize];
        let zero_vector_row = vec![0.0; lp.num_row_ as usize];
        lp.col_cost_ = zero_vector_col.clone();
        lp.col_lower_ = zero_vector_col.clone();
        lp.col_upper_ = zero_vector_col;
        lp.row_lower_ = zero_vector_row.clone();
        lp.row_upper_ = zero_vector_row;
        for _iCol in 0..lp.num_col_ {
            lp.a_matrix_.start_.push(0);
        }
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kOptimal;
    }

    pub fn primal_dual_infeasible1_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
    ) {
        lp.model_name_ = "primalDualInfeasible1".to_string();
        lp.num_col_ = 2;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![2.0, -1.0];
        lp.col_lower_ = vec![0.0, 0.0];
        lp.col_upper_ = vec![inf, inf];
        lp.row_lower_ = vec![-inf, -inf];
        lp.row_upper_ = vec![1.0, -2.0];
        lp.a_matrix_.start_ = vec![0, 2, 4];
        lp.a_matrix_.index_ = vec![0, 1, 0, 1];
        lp.a_matrix_.value_ = vec![1.0, -1.0, -1.0, 1.0];
        lp.sense_ = ObjSense::kMaximize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kInfeasible;
    }

    pub fn primal_dual_infeasible2_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
    ) {
        lp.model_name_ = "primalDualInfeasible2".to_string();
        lp.num_col_ = 2;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![1.0, 1.0];
        lp.col_lower_ = vec![-inf, -inf];
        lp.col_upper_ = vec![inf, inf];
        lp.row_lower_ = vec![-inf, -inf];
        lp.row_upper_ = vec![0.0, -1.0];
        lp.a_matrix_.start_ = vec![0, 2, 4];
        lp.a_matrix_.index_ = vec![0, 1, 0, 1];
        lp.a_matrix_.value_ = vec![1.0, -1.0, -1.0, 1.0];
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kInfeasible;
    }

    pub fn primal_dual_infeasible3_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
    ) {
        lp.model_name_ = "primalDualInfeasible3".to_string();
        lp.num_col_ = 3;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![-1.0, 0.0, 0.0];
        lp.col_lower_ = vec![0.0, 0.0, 0.0];
        lp.col_upper_ = vec![inf, inf, inf];
        lp.row_lower_ = vec![-inf, -inf];
        lp.row_upper_ = vec![1.0, -2.0];
        lp.a_matrix_.start_ = vec![0, 2, 4];
        lp.a_matrix_.index_ = vec![1, 2, 1, 2];
        lp.a_matrix_.value_ = vec![1.0, 1.0, 1.0, -1.0];
        lp.a_matrix_.format_ = MatrixFormat::kRowwise;
        *require_model_status = HighsModelStatus::kInfeasible;
    }

    pub fn scip_lpi2_lp(&self, lp: &mut HighsLp, require_model_status: &mut HighsModelStatus) {
        lp.model_name_ = "scipLpi2".to_string();
        lp.num_col_ = 2;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![3.0, 1.0];
        lp.col_lower_ = vec![-inf, -inf];
        lp.col_upper_ = vec![inf, inf];
        lp.row_lower_ = vec![-inf, -inf];
        lp.row_upper_ = vec![10.0, 15.0];
        lp.a_matrix_.start_ = vec![0, 2, 4];
        lp.a_matrix_.index_ = vec![0, 1, 0, 1];
        lp.a_matrix_.value_ = vec![2.0, 1.0, 1.0, 3.0];
        lp.sense_ = ObjSense::kMaximize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kUnbounded;
    }

    pub fn scip_lpi3_lp(&self, lp: &mut HighsLp, require_model_status: &mut HighsModelStatus) {
        lp.model_name_ = "scipLpi3".to_string();
        lp.num_col_ = 2;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![10.0, 15.0];
        lp.col_lower_ = vec![0.0, 0.0];
        lp.col_upper_ = vec![inf, inf];
        lp.row_lower_ = vec![3.0, 1.0];
        lp.row_upper_ = vec![3.0, 1.0];
        lp.a_matrix_.start_ = vec![0, 2, 4];
        lp.a_matrix_.index_ = vec![0, 1, 0, 1];
        lp.a_matrix_.value_ = vec![2.0, 1.0, 1.0, 3.0];
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kInfeasible;
    }

    pub fn distillation_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
        optimal_objective: &mut f64,
    ) {
        lp.model_name_ = "distillation".to_string();
        lp.num_col_ = 2;
        lp.num_row_ = 3;
        lp.col_cost_ = vec![8.0, 10.0];
        lp.col_lower_ = vec![0.0, 0.0];
        lp.col_upper_ = vec![inf, inf];
        lp.row_lower_ = vec![7.0, 12.0, 6.0];
        lp.row_upper_ = vec![inf, inf, inf];
        lp.a_matrix_.start_ = vec![0, 3, 6];
        lp.a_matrix_.index_ = vec![0, 1, 2, 0, 1, 2];
        lp.a_matrix_.value_ = vec![2.0, 3.0, 2.0, 2.0, 4.0, 1.0];
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kOptimal;
        *optimal_objective = 31.2;
    }

    pub fn distillation_mip(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
        optimal_objective: &mut f64,
    ) {
        self.distillation_lp(lp, require_model_status, optimal_objective);
        lp.integrality_ = vec![HighsVarType::kInteger, HighsVarType::kInteger];
        *optimal_objective = 32.0;
    }

    pub fn blending_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
        optimal_objective: &mut f64,
    ) {
        lp.model_name_ = "blending".to_string();
        lp.num_col_ = 2;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![-8.0, -10.0];
        lp.col_lower_ = vec![0.0, 0.0];
        lp.col_upper_ = vec![inf, inf];
        lp.row_lower_ = vec![-inf, -inf];
        lp.row_upper_ = vec![120.0, 210.0];
        lp.a_matrix_.start_ = vec![0, 2, 4];
        lp.a_matrix_.index_ = vec![0, 1, 0, 1];
        lp.a_matrix_.value_ = vec![0.3, 0.7, 0.5, 0.5];
        lp.sense_ = ObjSense::kMinimize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kOptimal;
        *optimal_objective = -2850.0;
    }

    pub fn blending_max_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
        optimal_objective: &mut f64,
    ) {
        self.blending_lp(lp, require_model_status, optimal_objective);
        lp.model_name_ = "blendingMax".to_string();
        for iCol in 0..lp.num_col_ as usize {
            lp.col_cost_[iCol] = -lp.col_cost_[iCol];
        }
        lp.sense_ = ObjSense::kMaximize;
        *optimal_objective = -*optimal_objective;
    }

    pub fn three_d_lp(
        &self,
        lp: &mut HighsLp,
        require_model_status: &mut HighsModelStatus,
        optimal_objective: &mut f64,
    ) {
        lp.model_name_ = "3-d LP".to_string();
        lp.num_col_ = 3;
        lp.num_row_ = 2;
        lp.col_cost_ = vec![1.0, 2.0, 3.0];
        lp.col_lower_ = vec![0.0, 0.0, 0.0];
        lp.col_upper_ = vec![inf, inf, inf];
        lp.row_lower_ = vec![-inf, -inf];
        lp.row_upper_ = vec![3.0, 2.0];
        lp.a_matrix_.start_ = vec![0, 1, 2, 4];
        lp.a_matrix_.index_ = vec![0, 1, 0, 1];
        lp.a_matrix_.value_ = vec![1.0, 1.0, 2.0, 2.0];
        lp.sense_ = ObjSense::kMaximize;
        lp.offset_ = 0.0;
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        *require_model_status = HighsModelStatus::kOptimal;
        *optimal_objective = 7.0;
    }

    pub fn report_issue(&self, issue: HighsInt, dev_run: bool) {
        if dev_run {
            println!("\n *************\n * Issue {:3} *\n *************", issue);
        }
    }

    pub fn report_lp_name(&self, lp_name: &str, dev_run: bool) {
        if dev_run {
            let stars = "*".repeat(lp_name.len());
            println!("\n **{stars}**\n * {lp_name} *\n **{stars}**");
        }
    }

    pub fn objective_ok(
        &self,
        optimal_objective: f64,
        require_optimal_objective: f64,
        dev_run: bool,
    ) -> bool {
        let error = (optimal_objective - require_optimal_objective).abs()
            / f64::max(1.0, require_optimal_objective.abs());
        let error_ok = error < 1e-10;
        if !error_ok && dev_run {
            println!(
                "Objective is {} but require {} (error {})",
                optimal_objective, require_optimal_objective, error
            );
        }
        error_ok
    }

    pub fn report_solution(&self, highs: &Highs, dev_run: bool) {
        if !dev_run {
            return;
        }
        let info = highs.get_info();
        if info.primal_solution_status == kSolutionStatusFeasible {
            let solution = highs.get_solution();
            println!("Solution\nCol       Value        Dual");
            for iCol in 0..highs.get_lp().num_col_ as usize {
                println!(
                    "{:3} {:11.4} {:11.4}",
                    iCol, solution.col_value[iCol], solution.col_dual[iCol]
                );
            }
            println!("Row       Value        Dual");
            for iRow in 0..highs.get_lp().num_row_ as usize {
                println!(
                    "{:3} {:11.4} {:11.4}",
                    iRow, solution.row_value[iRow], solution.row_dual[iRow]
                );
            }
        } else {
            println!("info.primal_solution_status = {}", info.primal_solution_status);
        }
    }
}

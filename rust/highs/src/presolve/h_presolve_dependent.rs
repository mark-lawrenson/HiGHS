//! Port of `highs/presolve/HPresolveDependent.cpp`.
use super::h_presolve::HPresolve;
use super::highs_postsolve_stack::HighsPostsolveStack;
use crate::lp_data::h_const::{kHighsDebugLevelMin, kPresolveRuleDependentEquations};
use crate::util::h_factor::{kBuildKernelReturnTimeout, HFactor};
use crate::util::h_factor_const::{kDefaultPivotThreshold, kDefaultPivotTolerance};
use crate::util::highs_int::HighsInt;
use crate::util::highs_sparse_matrix::HighsSparseMatrix;

impl HPresolve {
    pub(super) fn remove_dependent_equations(&mut self, stack: &mut HighsPostsolveStack) {
        if self.equations.is_empty() {
            return;
        }
        let on = self.start_rule(kPresolveRuleDependentEquations);
        // Factor [A | b] transposed. A dependency in A alone could hide an
        // inconsistent equation, so the right-hand side gets its own row.
        let lp = self.model();
        let n = self.equations.len();
        let capacity = self.a_value.len() - self.freeslots.len() + n;
        let mut matrix = HighsSparseMatrix {
            num_col_: n as HighsInt,
            num_row_: lp.num_col_ + 1,
            start_: vec![0; n + 1],
            index_: Vec::with_capacity(capacity),
            value_: Vec::with_capacity(capacity),
            ..Default::default()
        };
        let mut rows = Vec::with_capacity(n);
        for &(_, row) in &self.equations {
            rows.push(row);
            for nz in self.get_row_vector(row) {
                matrix.index_.push(nz.index());
                matrix.value_.push(nz.value());
            }
            if lp.row_lower_[row] != 0. {
                matrix.index_.push(lp.num_col_);
                matrix.value_.push(lp.row_lower_[row]);
            }
            matrix.start_[rows.len()] = matrix.value_.len() as HighsInt;
        }

        let mut columns = (0..matrix.num_col_).collect();
        let mut factor = HFactor::default();
        factor.setup(
            &matrix,
            &mut columns,
            kDefaultPivotThreshold,
            kDefaultPivotTolerance,
            kHighsDebugLevelMin,
            None,
        );
        // SAFETY: set_input retains the caller's options throughout presolve.
        let time_limit = unsafe { (*self.options).time_limit };
        factor.set_time_limit((0.01 * time_limit).clamp(1., 100.));
        let deficiency = factor.build(None);
        if deficiency != kBuildKernelReturnTimeout {
            for &col in &factor.var_with_no_pivot[..deficiency as usize] {
                if col >= 0 {
                    let row = rows[col as usize];
                    stack.redundant_row(row as HighsInt);
                    self.remove_row(row);
                }
            }
        }
        self.stop_rule(kPresolveRuleDependentEquations, on);
    }
}

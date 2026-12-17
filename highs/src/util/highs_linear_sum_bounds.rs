//! Port of `highs/util/HighsLinearSumBounds.cpp`, `highs/util/HighsLinearSumBounds.h`.

use crate::lp_data::h_const::kHighsInf;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;

/// The current bounds for one term. A row cannot use bounds it implied itself.
#[derive(Clone, Copy, Debug)]
pub struct VarBounds {
    pub lower: f64,
    pub upper: f64,
    pub implied_lower: f64,
    pub implied_upper: f64,
    pub lower_source: HighsInt,
    pub upper_source: HighsInt,
}

#[cfg(test)]
#[test]
fn residual_excludes_own_implications_and_fixes_second_term() {
    let mut sums = HighsLinearSumBounds::default();
    sums.set_num_sums(2);
    let x = VarBounds { lower: 1., upper: 9., implied_lower: 3., implied_upper: 6., lower_source: 0, upper_source: 1 };
    let y = VarBounds { lower: 0., upper: 1., implied_lower: 0., implied_upper: 1., lower_source: -1, upper_source: -1 };
    for row in 0..2 {
        sums.add(row, x, -2.);
        sums.add(row, y, 5.);
    }
    assert_eq!(sums.get_sum_lower(0, 0.), -12.);
    assert_eq!(sums.get_sum_upper(0, 0.), 3.);
    assert_eq!(sums.get_sum_lower(1, 0.), -18.);
    assert_eq!(sums.get_sum_upper(1, 0.), -1.);
    assert_eq!(sums.get_residual_sum_lower(0, x, -2., Some(y), 5., 1.), 5.);
    assert_eq!(sums.get_residual_sum_upper(1, y, 5., None, 0., 0.), -6.);
}

#[derive(Clone, Debug, Default)]
pub struct HighsLinearSumBounds {
    pub sum_lower_orig: Vec<HighsCDouble>,
    pub sum_upper_orig: Vec<HighsCDouble>,
    pub num_inf_sum_lower_orig: Vec<HighsInt>,
    pub num_inf_sum_upper_orig: Vec<HighsInt>,
    pub sum_lower: Vec<HighsCDouble>,
    pub sum_upper: Vec<HighsCDouble>,
    pub num_inf_sum_lower: Vec<HighsInt>,
    pub num_inf_sum_upper: Vec<HighsInt>,
}

/// `update(numInfs, activity, direction, bound, coefficient)`.
#[inline]
fn update_dir(num_infs: &mut HighsInt, activity: &mut HighsCDouble, direction: HighsInt, bound: f64, coefficient: f64) {
    if bound.abs() != kHighsInf {
        // `direction * static_cast<HighsCDouble>(bound) * coefficient`
        *activity += (direction as f64) * HighsCDouble::from(bound) * coefficient;
    } else {
        *num_infs += direction;
    }
}

/// `update(numInfs, activity, oldBound, newBound, coefficient)`.
#[inline]
fn update_change(num_infs: &mut HighsInt, activity: &mut HighsCDouble, old_bound: f64, new_bound: f64, coefficient: f64) {
    if old_bound == new_bound {
        return;
    }
    update_dir(num_infs, activity, -1, old_bound, coefficient);
    update_dir(num_infs, activity, 1, new_bound, coefficient);
}

/// `residual(numInfs, activity, varBound, coefficient, boundVar,
/// boundVarCoefficient, oldBoundVarBound, newBoundVarBound)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn residual(
    num_infs: &mut HighsInt,
    activity: &mut HighsCDouble,
    var_bound: f64,
    coefficient: f64,
    has_bound_var: bool,
    bound_var_coefficient: f64,
    old_bound_var_bound: f64,
    new_bound_var_bound: f64,
) {
    // remove contribution of 'var'
    update_dir(num_infs, activity, -1, var_bound, coefficient);
    // update contribution of 'boundVar'
    if has_bound_var {
        update_change(num_infs, activity, old_bound_var_bound, new_bound_var_bound, bound_var_coefficient);
    }
}

impl HighsLinearSumBounds {
    pub fn set_num_sums(&mut self, num_sums: HighsInt) {
        let n = num_sums as usize;
        self.num_inf_sum_lower.resize(n, 0);
        self.num_inf_sum_upper.resize(n, 0);
        self.sum_lower.resize(n, HighsCDouble::default());
        self.sum_upper.resize(n, HighsCDouble::default());
        self.num_inf_sum_lower_orig.resize(n, 0);
        self.num_inf_sum_upper_orig.resize(n, 0);
        self.sum_lower_orig.resize(n, HighsCDouble::default());
        self.sum_upper_orig.resize(n, HighsCDouble::default());
    }

    pub fn sum_scaled(&mut self, sum: HighsInt, scale: f64) {
        let s = sum as usize;
        self.sum_lower_orig[s] *= scale;
        self.sum_upper_orig[s] *= scale;
        self.sum_lower[s] *= scale;
        self.sum_upper[s] *= scale;

        if scale < 0.0 {
            std::mem::swap(&mut self.sum_lower[s], &mut self.sum_upper[s]);
            std::mem::swap(&mut self.sum_lower_orig[s], &mut self.sum_upper_orig[s]);
            let t = self.num_inf_sum_lower[s];
            self.num_inf_sum_lower[s] = self.num_inf_sum_upper[s];
            self.num_inf_sum_upper[s] = t;
            let t = self.num_inf_sum_lower_orig[s];
            self.num_inf_sum_lower_orig[s] = self.num_inf_sum_upper_orig[s];
            self.num_inf_sum_upper_orig[s] = t;
        }
    }

    pub fn add(&mut self, sum: HighsInt, var: VarBounds, coefficient: f64) {
        self.handle_var_upper(sum, coefficient, var.upper, 1);
        self.handle_var_lower(sum, coefficient, var.lower, 1);
        self.handle_impl_var_upper(sum, coefficient, self.get_impl_var_upper(sum, var), 1);
        self.handle_impl_var_lower(sum, coefficient, self.get_impl_var_lower(sum, var), 1);
    }

    pub fn remove(&mut self, sum: HighsInt, var: VarBounds, coefficient: f64) {
        self.handle_var_upper(sum, coefficient, var.upper, -1);
        self.handle_var_lower(sum, coefficient, var.lower, -1);
        self.handle_impl_var_upper(sum, coefficient, self.get_impl_var_upper(sum, var), -1);
        self.handle_impl_var_lower(sum, coefficient, self.get_impl_var_lower(sum, var), -1);
    }

    pub fn updated_var_upper(&mut self, sum: HighsInt, var: VarBounds, coefficient: f64, old_var_upper: f64) {
        self.handle_var_upper(sum, coefficient, old_var_upper, -1);
        self.handle_var_upper(sum, coefficient, var.upper, 1);
        self.updated_impl_var_upper_full(sum, var, coefficient, old_var_upper, var.implied_upper, var.upper_source);
    }

    pub fn updated_var_lower(&mut self, sum: HighsInt, var: VarBounds, coefficient: f64, old_var_lower: f64) {
        self.handle_var_lower(sum, coefficient, old_var_lower, -1);
        self.handle_var_lower(sum, coefficient, var.lower, 1);
        self.updated_impl_var_lower_full(sum, var, coefficient, old_var_lower, var.implied_lower, var.lower_source);
    }

    pub fn updated_impl_var_upper(
        &mut self,
        sum: HighsInt,
        var: VarBounds,
        coefficient: f64,
        old_impl_var_upper: f64,
        old_impl_var_upper_source: HighsInt,
    ) {
        self.updated_impl_var_upper_full(sum, var, coefficient, var.upper, old_impl_var_upper, old_impl_var_upper_source);
    }

    pub fn updated_impl_var_lower(
        &mut self,
        sum: HighsInt,
        var: VarBounds,
        coefficient: f64,
        old_impl_var_lower: f64,
        old_impl_var_lower_source: HighsInt,
    ) {
        self.updated_impl_var_lower_full(sum, var, coefficient, var.lower, old_impl_var_lower, old_impl_var_lower_source);
    }

    /// `getResidualSumLower`; the C++ defaults are `boundVar = -1`,
    /// `boundVarCoefficient = -kHighsInf`, `boundVarValue = -kHighsInf`.
    pub fn get_residual_sum_lower(
        &self,
        sum: HighsInt,
        var: VarBounds,
        coefficient: f64,
        bound_var: Option<VarBounds>,
        bound_var_coefficient: f64,
        bound_var_value: f64,
    ) -> f64 {
        let mut activity = self.sum_lower[sum as usize];
        let mut num_infs = self.num_inf_sum_lower[sum as usize];
        residual(
            &mut num_infs,
            &mut activity,
            if coefficient > 0.0 { self.get_impl_var_lower(sum, var) } else { self.get_impl_var_upper(sum, var) },
            coefficient,
            bound_var.is_some(),
            bound_var_coefficient,
            if let Some(bound_var) = bound_var {
                if bound_var_coefficient > 0.0 {
                    self.get_impl_var_lower(sum, bound_var)
                } else {
                    self.get_impl_var_upper(sum, bound_var)
                }
            } else {
                kHighsInf
            },
            bound_var_value,
        );
        if num_infs == 0 { activity.to_f64() } else { -kHighsInf }
    }

    pub fn get_residual_sum_upper(
        &self,
        sum: HighsInt,
        var: VarBounds,
        coefficient: f64,
        bound_var: Option<VarBounds>,
        bound_var_coefficient: f64,
        bound_var_value: f64,
    ) -> f64 {
        let mut activity = self.sum_upper[sum as usize];
        let mut num_infs = self.num_inf_sum_upper[sum as usize];
        residual(
            &mut num_infs,
            &mut activity,
            if coefficient < 0.0 { self.get_impl_var_lower(sum, var) } else { self.get_impl_var_upper(sum, var) },
            coefficient,
            bound_var.is_some(),
            bound_var_coefficient,
            if let Some(bound_var) = bound_var {
                if bound_var_coefficient < 0.0 {
                    self.get_impl_var_lower(sum, bound_var)
                } else {
                    self.get_impl_var_upper(sum, bound_var)
                }
            } else {
                kHighsInf
            },
            bound_var_value,
        );
        if num_infs == 0 { activity.to_f64() } else { kHighsInf }
    }

    pub fn get_residual_sum_lower_orig(
        &self,
        sum: HighsInt,
        var: VarBounds,
        coefficient: f64,
        bound_var: Option<VarBounds>,
        bound_var_coefficient: f64,
        bound_var_value: f64,
    ) -> f64 {
        let mut activity = self.sum_lower_orig[sum as usize];
        let mut num_infs = self.num_inf_sum_lower_orig[sum as usize];
        residual(
            &mut num_infs,
            &mut activity,
            if coefficient > 0.0 { var.lower } else { var.upper },
            coefficient,
            bound_var.is_some(),
            bound_var_coefficient,
            if let Some(bound_var) = bound_var {
                if bound_var_coefficient > 0.0 { bound_var.lower } else { bound_var.upper }
            } else {
                kHighsInf
            },
            bound_var_value,
        );
        if num_infs == 0 { activity.to_f64() } else { -kHighsInf }
    }

    pub fn get_residual_sum_upper_orig(
        &self,
        sum: HighsInt,
        var: VarBounds,
        coefficient: f64,
        bound_var: Option<VarBounds>,
        bound_var_coefficient: f64,
        bound_var_value: f64,
    ) -> f64 {
        let mut activity = self.sum_upper_orig[sum as usize];
        let mut num_infs = self.num_inf_sum_upper_orig[sum as usize];
        residual(
            &mut num_infs,
            &mut activity,
            if coefficient < 0.0 { var.lower } else { var.upper },
            coefficient,
            bound_var.is_some(),
            bound_var_coefficient,
            if let Some(bound_var) = bound_var {
                if bound_var_coefficient < 0.0 { bound_var.lower } else { bound_var.upper }
            } else {
                kHighsInf
            },
            bound_var_value,
        );
        if num_infs == 0 { activity.to_f64() } else { kHighsInf }
    }

    /// `getSumLowerOrig(sum, offset)`: `offset` is a double or a
    /// HighsCDouble, as the C++ template; `0.0` is the default.
    pub fn get_sum_lower_orig(&self, sum: HighsInt, offset: impl Into<HighsCDouble>) -> f64 {
        let s = sum as usize;
        if self.num_inf_sum_lower_orig[s] == 0 { (self.sum_lower_orig[s] + offset.into()).to_f64() } else { -kHighsInf }
    }

    pub fn get_sum_upper_orig(&self, sum: HighsInt, offset: impl Into<HighsCDouble>) -> f64 {
        let s = sum as usize;
        if self.num_inf_sum_upper_orig[s] == 0 { (self.sum_upper_orig[s] + offset.into()).to_f64() } else { kHighsInf }
    }

    pub fn get_sum_lower(&self, sum: HighsInt, offset: impl Into<HighsCDouble>) -> f64 {
        let s = sum as usize;
        if self.num_inf_sum_lower[s] == 0 { (self.sum_lower[s] + offset.into()).to_f64() } else { -kHighsInf }
    }

    pub fn get_sum_upper(&self, sum: HighsInt, offset: impl Into<HighsCDouble>) -> f64 {
        let s = sum as usize;
        if self.num_inf_sum_upper[s] == 0 { (self.sum_upper[s] + offset.into()).to_f64() } else { kHighsInf }
    }

    pub fn get_num_inf_sum_lower(&self, sum: HighsInt) -> HighsInt {
        self.num_inf_sum_lower[sum as usize]
    }

    pub fn get_num_inf_sum_upper(&self, sum: HighsInt) -> HighsInt {
        self.num_inf_sum_upper[sum as usize]
    }

    pub fn get_num_inf_sum_lower_orig(&self, sum: HighsInt) -> HighsInt {
        self.num_inf_sum_lower_orig[sum as usize]
    }

    pub fn get_num_inf_sum_upper_orig(&self, sum: HighsInt) -> HighsInt {
        self.num_inf_sum_upper_orig[sum as usize]
    }

    pub fn shrink(&mut self, new_indices: &[HighsInt], new_size: HighsInt) {
        for (i, &ni) in new_indices.iter().enumerate() {
            if ni != -1 {
                let n = ni as usize;
                self.sum_lower[n] = self.sum_lower[i];
                self.sum_upper[n] = self.sum_upper[i];
                self.num_inf_sum_lower[n] = self.num_inf_sum_lower[i];
                self.num_inf_sum_upper[n] = self.num_inf_sum_upper[i];
                self.sum_lower_orig[n] = self.sum_lower_orig[i];
                self.sum_upper_orig[n] = self.sum_upper_orig[i];
                self.num_inf_sum_lower_orig[n] = self.num_inf_sum_lower_orig[i];
                self.num_inf_sum_upper_orig[n] = self.num_inf_sum_upper_orig[i];
            }
        }

        let n = new_size as usize;
        self.sum_lower.resize(n, HighsCDouble::default());
        self.sum_upper.resize(n, HighsCDouble::default());
        self.num_inf_sum_lower.resize(n, 0);
        self.num_inf_sum_upper.resize(n, 0);
        self.sum_lower_orig.resize(n, HighsCDouble::default());
        self.sum_upper_orig.resize(n, HighsCDouble::default());
        self.num_inf_sum_lower_orig.resize(n, 0);
        self.num_inf_sum_upper_orig.resize(n, 0);
    }

    pub fn get_impl_var_upper(&self, sum: HighsInt, var: VarBounds) -> f64 {
        Self::impl_var_upper_of(sum, var.upper, var.implied_upper, var.upper_source)
    }

    pub fn get_impl_var_lower(&self, sum: HighsInt, var: VarBounds) -> f64 {
        Self::impl_var_lower_of(sum, var.lower, var.implied_lower, var.lower_source)
    }

    pub fn impl_bnds_valid_after_coef_change(&mut self, sum: HighsInt, var: VarBounds, old_coef: f64, new_coef: f64) -> bool {
        let s = sum as usize;
        let old_num_inf_lower = self.num_inf_sum_lower[s];
        let old_sum_lower = self.sum_lower[s];
        let old_num_inf_upper = self.num_inf_sum_upper[s];
        let old_sum_upper = self.sum_upper[s];

        if old_coef != 0.0 {
            self.remove(sum, var, old_coef);
        }
        if new_coef != 0.0 {
            self.add(sum, var, new_coef);
        }

        self.num_inf_sum_lower[s] <= old_num_inf_lower
            && self.sum_lower[s] >= old_sum_lower
            && self.num_inf_sum_upper[s] <= old_num_inf_upper
            && self.sum_upper[s] <= old_sum_upper
    }

    /// The private `getImplVarUpper(sum, myVarUpper, myImplVarUpper,
    /// myImplVarUpperSource)`.
    fn impl_var_upper_of(sum: HighsInt, my_var_upper: f64, my_impl_var_upper: f64, my_impl_var_upper_source: HighsInt) -> f64 {
        if my_impl_var_upper_source == sum {
            my_var_upper
        } else {
            // std::min(a, b): b < a ? b : a
            if my_var_upper < my_impl_var_upper { my_var_upper } else { my_impl_var_upper }
        }
    }

    fn impl_var_lower_of(sum: HighsInt, my_var_lower: f64, my_impl_var_lower: f64, my_impl_var_lower_source: HighsInt) -> f64 {
        if my_impl_var_lower_source == sum {
            my_var_lower
        } else {
            // std::max(a, b): a < b ? b : a
            if my_impl_var_lower < my_var_lower { my_var_lower } else { my_impl_var_lower }
        }
    }

    fn handle_var_upper(&mut self, sum: HighsInt, coefficient: f64, my_var_upper: f64, direction: HighsInt) {
        let s = sum as usize;
        if coefficient > 0.0 {
            update_dir(&mut self.num_inf_sum_upper_orig[s], &mut self.sum_upper_orig[s], direction, my_var_upper, coefficient);
        } else {
            update_dir(&mut self.num_inf_sum_lower_orig[s], &mut self.sum_lower_orig[s], direction, my_var_upper, coefficient);
        }
    }

    fn handle_var_lower(&mut self, sum: HighsInt, coefficient: f64, my_var_lower: f64, direction: HighsInt) {
        let s = sum as usize;
        if coefficient > 0.0 {
            update_dir(&mut self.num_inf_sum_lower_orig[s], &mut self.sum_lower_orig[s], direction, my_var_lower, coefficient);
        } else {
            update_dir(&mut self.num_inf_sum_upper_orig[s], &mut self.sum_upper_orig[s], direction, my_var_lower, coefficient);
        }
    }

    fn handle_impl_var_upper(&mut self, sum: HighsInt, coefficient: f64, my_impl_var_upper: f64, direction: HighsInt) {
        let s = sum as usize;
        if coefficient > 0.0 {
            update_dir(&mut self.num_inf_sum_upper[s], &mut self.sum_upper[s], direction, my_impl_var_upper, coefficient);
        } else {
            update_dir(&mut self.num_inf_sum_lower[s], &mut self.sum_lower[s], direction, my_impl_var_upper, coefficient);
        }
    }

    fn handle_impl_var_lower(&mut self, sum: HighsInt, coefficient: f64, my_impl_var_lower: f64, direction: HighsInt) {
        let s = sum as usize;
        if coefficient > 0.0 {
            update_dir(&mut self.num_inf_sum_lower[s], &mut self.sum_lower[s], direction, my_impl_var_lower, coefficient);
        } else {
            update_dir(&mut self.num_inf_sum_upper[s], &mut self.sum_upper[s], direction, my_impl_var_lower, coefficient);
        }
    }

    /// The private `updatedImplVarUpper(sum, var, coefficient, oldVarUpper,
    /// oldImplVarUpper, oldImplVarUpperSource)`.
    fn updated_impl_var_upper_full(
        &mut self,
        sum: HighsInt,
        var: VarBounds,
        coefficient: f64,
        old_var_upper: f64,
        old_impl_var_upper: f64,
        old_impl_var_upper_source: HighsInt,
    ) {
        let old_v_upper = Self::impl_var_upper_of(sum, old_var_upper, old_impl_var_upper, old_impl_var_upper_source);
        let v_upper = self.get_impl_var_upper(sum, var);

        if v_upper == old_v_upper {
            return;
        }

        self.handle_impl_var_upper(sum, coefficient, old_v_upper, -1);
        self.handle_impl_var_upper(sum, coefficient, v_upper, 1);
    }

    fn updated_impl_var_lower_full(
        &mut self,
        sum: HighsInt,
        var: VarBounds,
        coefficient: f64,
        old_var_lower: f64,
        old_impl_var_lower: f64,
        old_impl_var_lower_source: HighsInt,
    ) {
        let old_v_lower = Self::impl_var_lower_of(sum, old_var_lower, old_impl_var_lower, old_impl_var_lower_source);
        let v_lower = self.get_impl_var_lower(sum, var);

        if v_lower == old_v_lower {
            return;
        }

        self.handle_impl_var_lower(sum, coefficient, old_v_lower, -1);
        self.handle_impl_var_lower(sum, coefficient, v_lower, 1);
    }
}

//! Port of `highs/lp_data/HighsIis.cpp`, `highs/lp_data/HighsIis.h`.

use super::{
    h_const::*, h_struct::HighsBasis, highs_callback::HighsCallback, highs_lp::HighsLp,
    highs_options::HighsOptions, highs_status::HighsStatus,
};
use crate::model::highs_model::HighsModel;
use crate::util::highs_int::HighsInt;
use crate::{highs_api::highs::Highs, io::highs_io::highs_log_user};
use HighsStatus::{kOk, kWarning};
pub const kIisDevReport: bool = false;
pub type IisBoundStatus = i32;
pub const kIisBoundStatusDropped: i32 = -1;
pub const kIisBoundStatusNull: i32 = 0;
pub const kIisBoundStatusFree: i32 = 1;
pub const kIisBoundStatusLower: i32 = 2;
pub const kIisBoundStatusUpper: i32 = 3;
pub const kIisBoundStatusBoxed: i32 = 4;
pub type IisModelStatus = HighsInt;
pub const kIisModelStatusFeasible: HighsInt = -1;
pub const kIisModelStatusUnknown: HighsInt = 0;
pub const kIisModelStatusTimeLimit: HighsInt = 1;
pub const kIisModelStatusReducible: HighsInt = 2;
pub const kIisModelStatusIrreducible: HighsInt = 3;

#[derive(Clone, Debug)]
pub struct HighsIisInfo {
    pub num_lp_solved: HighsInt,
    pub sum_simplex_iteration_counts: HighsInt,
    pub min_simplex_iteration_count: HighsInt,
    pub max_simplex_iteration_count: HighsInt,
    pub sum_simplex_times: f64,
    pub min_simplex_time: f64,
    pub max_simplex_time: f64,
    pub iis_last_disptime: f64,
    pub iis_num_disp_lines: HighsInt,
}
impl Default for HighsIisInfo {
    fn default() -> Self {
        Self {
            num_lp_solved: 0,
            sum_simplex_iteration_counts: 0,
            min_simplex_iteration_count: 0,
            max_simplex_iteration_count: 0,
            sum_simplex_times: 0.,
            min_simplex_time: 0.,
            max_simplex_time: 0.,
            iis_last_disptime: -kHighsInf,
            iis_num_disp_lines: 0,
        }
    }
}
impl HighsIisInfo {
    pub fn clear(&mut self) {
        *self = Self::default();
    }
    pub fn update(&mut self, time: f64, iterations: HighsInt) {
        if self.num_lp_solved == 0 {
            self.min_simplex_iteration_count = kHighsIInf;
            self.min_simplex_time = kHighsInf;
        }
        self.num_lp_solved += 1;
        self.sum_simplex_times += time;
        self.min_simplex_time = time.min(self.min_simplex_time);
        self.max_simplex_time = time.max(self.max_simplex_time);
        self.sum_simplex_iteration_counts += iterations;
        self.min_simplex_iteration_count = iterations.min(self.min_simplex_iteration_count);
        self.max_simplex_iteration_count = iterations.max(self.max_simplex_iteration_count);
    }
}

#[derive(Clone, Debug, Default)]
pub struct HighsIis {
    pub valid_: bool,
    pub status_: HighsInt,
    pub strategy_: HighsInt,
    pub col_index_: Vec<HighsInt>,
    pub row_index_: Vec<HighsInt>,
    pub col_bound_: Vec<HighsInt>,
    pub row_bound_: Vec<HighsInt>,
    pub col_status_: Vec<HighsInt>,
    pub row_status_: Vec<HighsInt>,
    pub info_: HighsIisInfo,
    pub model_: HighsModel,
}

impl HighsIis {
    pub fn clear(&mut self) {
        *self = HighsIis::default();
    }
    pub fn clear_data(&mut self) {
        *self = Self {
            info_: std::mem::take(&mut self.info_),
            ..Self::default()
        };
    }
    pub fn clear_log_info(&mut self) {
        self.info_.iis_last_disptime = -kHighsInf;
        self.info_.iis_num_disp_lines = 0;
    }
    pub fn invalid(&mut self, lp: &HighsLp) {
        self.clear();
        self.col_status_ = vec![kIisStatusMaybeInConflict as HighsInt; lp.num_col_ as usize];
        self.row_status_ = vec![kIisStatusMaybeInConflict as HighsInt; lp.num_row_ as usize];
    }
    pub fn iis_model_status_to_string(&self, status: HighsInt) -> String {
        match status {
            kIisModelStatusFeasible => "Feasible",
            kIisModelStatusUnknown => "Unknown",
            kIisModelStatusTimeLimit => "Time limit reached",
            kIisModelStatusReducible => "Reducible",
            kIisModelStatusIrreducible => "Irreducible",
            _ => "*****",
        }
        .into()
    }
    pub fn iis_bound_status_to_string(&self, status: i32) -> String {
        match status {
            kIisBoundStatusDropped => "Dropped",
            kIisBoundStatusNull => "   Null",
            kIisBoundStatusFree => "   Free",
            kIisBoundStatusLower => "  Lower",
            kIisBoundStatusUpper => "  Upper",
            kIisBoundStatusBoxed => "  Boxed",
            _ => "*****",
        }
        .into()
    }
    pub fn report_iteration(
        &mut self,
        options: &HighsOptions,
        iter: HighsInt,
        num_rows_remaining: HighsInt,
        force: bool,
    ) {
        let log = &options.log_options;
        if !log.output_flag {
            return;
        }
        let time = self.info_.sum_simplex_times;
        if !force
            && self.info_.iis_last_disptime > -0.5 * kHighsInf
            && time - self.info_.iis_last_disptime < 5.
        {
            return;
        }
        self.info_.iis_last_disptime = time;
        if self.info_.iis_num_disp_lines % 20 == 0 {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("{:>11}{:>21}{:>24}\n", "Iteration", "Rows", "Runtime"),
            );
        }
        self.info_.iis_num_disp_lines += 1;
        highs_log_user(
            log,
            HighsLogType::kInfo,
            &format!(
                "{iter:>11}{num_rows_remaining:>21}{:>24}\n",
                format!("{time:.2}s")
            ),
        );
    }
    pub fn report_final(&self, options: &HighsOptions) {
        let log = &options.log_options;
        if !log.output_flag {
            return;
        }
        highs_log_user(log, HighsLogType::kInfo, "\n");
        for (label, value) in [
            ("IIS status", self.iis_model_status_to_string(self.status_)),
            ("Rows", self.row_index_.len().to_string()),
            ("Columns", self.col_index_.len().to_string()),
            (
                "HiGHS run time",
                format!("{:.2}s", self.info_.sum_simplex_times),
            ),
        ] {
            highs_log_user(
                log,
                HighsLogType::kInfo,
                &format!("{label:<19} : {value}\n"),
            );
        }
    }
    pub fn add_col(&mut self, col: HighsInt, status: HighsInt) {
        self.col_index_.push(col);
        self.col_bound_.push(status);
    }
    pub fn add_row(&mut self, row: HighsInt, status: HighsInt) {
        self.row_index_.push(row);
        self.row_bound_.push(status);
    }
    pub fn deduce(
        &mut self,
        lp: &HighsLp,
        options: &HighsOptions,
        callback: &HighsCallback,
        _basis: &HighsBasis,
    ) -> HighsStatus {
        debug_assert!(!self.row_index_.is_empty() && lp.a_matrix_.is_colwise());
        let rows = std::mem::take(&mut self.row_index_);
        self.clear_data();
        let mut to_row = vec![-1; lp.num_row_ as usize];
        for (r, &original) in rows.iter().enumerate() {
            to_row[original as usize] = r as HighsInt;
        }
        let a = &lp.a_matrix_;
        let cols: Vec<_> = (0..lp.num_col_)
            .filter(|&j| {
                let j = j as usize;
                a.index_[a.start_[j] as usize..a.start_[j + 1] as usize]
                    .iter()
                    .any(|&r| to_row[r as usize] >= 0)
            })
            .collect();
        let reduced = Self::sub_lp(lp, &cols, &rows);
        let result = self.compute(&reduced, options, callback, None);
        for j in &mut self.col_index_ {
            *j = cols[*j as usize];
        }
        for r in &mut self.row_index_ {
            *r = rows[*r as usize];
        }
        result
    }
    pub fn remove_col(&mut self, col: HighsInt) {
        self.col_index_.swap_remove(col as usize);
    }
    pub fn remove_row(&mut self, row: HighsInt) {
        self.row_index_.swap_remove(row as usize);
    }
    fn sub_lp(lp: &HighsLp, cols: &[HighsInt], rows: &[HighsInt]) -> HighsLp {
        let mut sub = HighsLp::default();
        sub.num_col_ = cols.len() as HighsInt;
        sub.num_row_ = rows.len() as HighsInt;
        for &j in cols {
            let j = j as usize;
            sub.col_cost_.push(0.);
            sub.col_lower_.push(lp.col_lower_[j]);
            sub.col_upper_.push(lp.col_upper_[j]);
            if !lp.col_names_.is_empty() {
                sub.col_names_.push(lp.col_names_[j].clone());
            }
        }
        for &r in rows {
            let r = r as usize;
            sub.row_lower_.push(lp.row_lower_[r]);
            sub.row_upper_.push(lp.row_upper_[r]);
            if !lp.row_names_.is_empty() {
                sub.row_names_.push(lp.row_names_[r].clone());
            }
        }
        let a = &lp.a_matrix_;
        let b = &mut sub.a_matrix_;
        b.format_ = a.format_;
        b.num_col_ = sub.num_col_;
        b.num_row_ = sub.num_row_;
        let (major, minor, n) = if a.is_colwise() {
            (cols, rows, lp.num_row_)
        } else {
            (rows, cols, lp.num_col_)
        };
        let mut map = vec![-1; n as usize];
        for (i, &x) in minor.iter().enumerate() {
            map[x as usize] = i as HighsInt;
        }
        b.start_ = vec![0];
        for &x in major {
            let x = x as usize;
            for p in a.start_[x] as usize..a.start_[x + 1] as usize {
                let i = map[a.index_[p] as usize];
                if i >= 0 {
                    b.index_.push(i);
                    b.value_.push(a.value_[p]);
                }
            }
            b.start_.push(b.index_.len() as HighsInt);
        }
        sub
    }
    fn retained_bounds(lower: f64, upper: f64, status: HighsInt) -> (f64, f64) {
        (
            if status == kIisBoundStatusLower as HighsInt
                || status == kIisBoundStatusBoxed as HighsInt
            {
                lower
            } else {
                -kHighsInf
            },
            if status == kIisBoundStatusUpper as HighsInt
                || status == kIisBoundStatusBoxed as HighsInt
            {
                upper
            } else {
                kHighsInf
            },
        )
    }
    pub fn set_lp(&mut self, lp: &HighsLp) {
        let mut sub = Self::sub_lp(lp, &self.col_index_, &self.row_index_);
        for (i, &s) in self.row_bound_.iter().enumerate() {
            (sub.row_lower_[i], sub.row_upper_[i]) =
                Self::retained_bounds(sub.row_lower_[i], sub.row_upper_[i], s);
        }
        for (i, &s) in self.col_bound_.iter().enumerate() {
            (sub.col_lower_[i], sub.col_upper_[i]) =
                Self::retained_bounds(sub.col_lower_[i], sub.col_upper_[i], s);
        }
        sub.model_name_ = format!("{}_IIS", lp.model_name_);
        self.model_.lp_ = sub;
    }
    pub fn non_is_status(&self) -> HighsInt {
        if self.status_ == kIisModelStatusFeasible
            || !self.col_index_.is_empty()
            || !self.row_index_.is_empty()
        {
            kIisStatusNotInConflict as HighsInt
        } else {
            kIisStatusMaybeInConflict as HighsInt
        }
    }
    pub fn set_status(&mut self, lp: &HighsLp) {
        if !self.valid_ {
            return;
        }
        let outside = self.non_is_status();
        let inside = if self.status_ == kIisModelStatusIrreducible {
            kIisStatusInConflict as HighsInt
        } else {
            kIisStatusMaybeInConflict as HighsInt
        };
        self.col_status_ = vec![outside; lp.num_col_ as usize];
        self.row_status_ = vec![outside; lp.num_row_ as usize];
        for &j in &self.col_index_ {
            self.col_status_[j as usize] = inside;
        }
        for &r in &self.row_index_ {
            self.row_status_[r as usize] = inside;
        }
    }
    pub fn determine_bound_status(&self, lower: f64, upper: f64, is_row: bool) -> HighsInt {
        match (lower <= -kHighsInf, upper >= kHighsInf) {
            (true, true) if is_row => kIisBoundStatusDropped as HighsInt,
            (true, true) => kIisBoundStatusFree as HighsInt,
            (true, false) => kIisBoundStatusUpper as HighsInt,
            (false, true) => kIisBoundStatusLower as HighsInt,
            (false, false) => kIisBoundStatusBoxed as HighsInt,
        }
    }
    pub fn compute(
        &mut self,
        lp: &HighsLp,
        options: &HighsOptions,
        callback: &HighsCallback,
        basis: Option<&HighsBasis>,
    ) -> HighsStatus {
        let row_first = options.iis_strategy & kIisStrategyColPriority as HighsInt == 0;
        let mut rows = 0;
        for j in 0..lp.num_col_ as usize {
            self.add_col(
                j as HighsInt,
                self.determine_bound_status(lp.col_lower_[j], lp.col_upper_[j], false),
            );
        }
        for r in 0..lp.num_row_ as usize {
            let s = self.determine_bound_status(lp.row_lower_[r], lp.row_upper_[r], true);
            self.add_row(r as HighsInt, s);
            if s != kIisBoundStatusDropped as HighsInt {
                rows += 1;
            }
        }
        let mut h = Highs::new();
        h.pass_options(options);
        h.set_option_value("output_flag", kIisDevReport);
        h.set_option_value("presolve", kHighsOffString);
        h.set_option_value(
            "time_limit",
            (options.iis_time_limit - self.info_.sum_simplex_times).max(0.),
        );
        if options.log_options.user_log_callback.is_some()
            || callback.active[kCallbackLogging as usize] != 0
            || callback.active[kCallbackSimplexInterrupt as usize] != 0
        {
            h.set_shared_callback(callback);
            for kind in [kCallbackLogging, kCallbackSimplexInterrupt] {
                if callback.active[kind as usize] != 0 {
                    h.start_callback(kind);
                }
            }
        }
        let status = h.pass_model(lp.clone());
        debug_assert_eq!(status, kOk);
        if let Some(b) = basis {
            h.set_basis(b, "");
        }
        let status =
            h.change_cols_cost_by_range(0, lp.num_col_ - 1, &vec![0.; lp.num_col_ as usize]);
        debug_assert_eq!(status, kOk);
        if let Some(b) = basis {
            h.set_basis(b, "");
        }
        if self.solve_lp(&mut h) != kOk {
            self.valid_ = true;
            self.strategy_ = options.iis_strategy;
            self.status_ = if *h.get_model_status() == HighsModelStatus::kTimeLimit {
                kIisModelStatusTimeLimit
            } else {
                kIisModelStatusReducible
            };
            return kWarning;
        }
        debug_assert_eq!(*h.get_model_status(), HighsModelStatus::kInfeasible);
        let mut iis_status = kIisModelStatusIrreducible;
        let mut result = kOk;
        let mut iter = 0;
        self.clear_log_info();
        highs_log_user(
            &options.log_options,
            HighsLogType::kInfo,
            "\nRunning deletion filter to identify an IIS\n",
        );
        self.report_iteration(options, iter, rows, true);
        for (pass, row) in [row_first, !row_first].into_iter().enumerate() {
            let n = if row { lp.num_row_ } else { lp.num_col_ } as usize;
            for x in 0..n {
                iter += 1;
                let force = row && x + 1 == n;
                let bound = if row {
                    self.row_bound_[x]
                } else {
                    self.col_bound_[x]
                };
                if bound == kIisBoundStatusDropped as HighsInt || bound == kIisBoundStatusFree as HighsInt {
                    self.report_iteration(options, iter, rows, force);
                    continue;
                }
                let (mut lower, mut upper) = if row {
                    (lp.row_lower_[x], lp.row_upper_[x])
                } else {
                    (lp.col_lower_[x], lp.col_upper_[x])
                };
                for drop_lower in [true, false] {
                    if iis_status == kIisModelStatusTimeLimit {
                        break;
                    }
                    if drop_lower {
                        if lower <= -kHighsInf {
                            continue;
                        }
                        Self::change_bounds(&mut h, row, x, -kHighsInf, upper);
                    } else {
                        if upper >= kHighsInf {
                            continue;
                        }
                        Self::change_bounds(&mut h, row, x, lower, kHighsInf);
                    }
                    self.solve_lp(&mut h);
                    Self::process_bound_relaxation(
                        &mut h,
                        row,
                        drop_lower,
                        x,
                        &mut lower,
                        &mut upper,
                        &mut iis_status,
                        &mut result,
                    );
                }
                let bound = self.determine_bound_status(lower, upper, row);
                if row {
                    self.row_bound_[x] = bound;
                    if bound == kIisBoundStatusDropped as HighsInt {
                        rows -= 1;
                    }
                } else {
                    self.col_bound_[x] = bound;
                }
                self.report_iteration(options, iter, rows, force);
            }
            if pass == 0 && row {
                let a = &lp.a_matrix_;
                for j in 0..lp.num_col_ as usize {
                    if a.index_[a.start_[j] as usize..a.start_[j + 1] as usize]
                        .iter()
                        .all(|&r| self.row_bound_[r as usize] == kIisBoundStatusDropped as HighsInt)
                    {
                        self.col_bound_[j] = kIisBoundStatusDropped as HighsInt;
                        Self::change_bounds(&mut h, false, j, -kHighsInf, kHighsInf);
                    }
                }
            }
        }
        for (index, bound) in [
            (&mut self.col_index_, &mut self.col_bound_),
            (&mut self.row_index_, &mut self.row_bound_),
        ] {
            let mut kept = 0;
            for i in 0..bound.len() {
                if bound[i] != kIisBoundStatusDropped as HighsInt {
                    index[kept] = index[i];
                    bound[kept] = bound[i];
                    kept += 1;
                }
            }
            index.truncate(kept);
            bound.truncate(kept);
        }
        self.valid_ = true;
        self.status_ = iis_status;
        self.strategy_ = options.iis_strategy;
        result
    }
    fn solve_lp(&mut self, h: &mut Highs) -> HighsStatus {
        let start = h.get_run_time();
        let before = h.get_info().simplex_iteration_count;
        let status = h.optimize_model();
        self.info_.update(
            h.get_run_time() - start,
            h.get_info().simplex_iteration_count - before,
        );
        status
    }
    fn change_bounds(h: &mut Highs, row: bool, x: usize, lower: f64, upper: f64) {
        let status = if row {
            h.change_row_bounds(x as HighsInt, lower, upper)
        } else {
            h.change_col_bounds(x as HighsInt, lower, upper)
        };
        debug_assert_eq!(status, kOk);
    }
    fn process_bound_relaxation(
        h: &mut Highs,
        row: bool,
        drop_lower: bool,
        x: usize,
        lower: &mut f64,
        upper: &mut f64,
        status: &mut IisModelStatus,
        result: &mut HighsStatus,
    ) {
        let model_status = *h.get_model_status();
        match model_status {
            HighsModelStatus::kOptimal => {
                Self::change_bounds(h, row, x, *lower, *upper);
                // Reciprocal rule: a necessary lower bound makes the upper bound redundant.
                if drop_lower && *upper < kHighsInf {
                    *upper = kHighsInf;
                    Self::change_bounds(h, row, x, *lower, *upper);
                }
            }
            HighsModelStatus::kInfeasible => {
                if drop_lower {
                    *lower = -kHighsInf;
                } else {
                    *upper = kHighsInf;
                }
            }
            _ => {
                Self::change_bounds(h, row, x, *lower, *upper);
                *status = if model_status == HighsModelStatus::kTimeLimit {
                    kIisModelStatusTimeLimit
                } else {
                    kIisModelStatusReducible
                };
                *result = kWarning;
            }
        }
    }
    pub fn trivial(&mut self, lp: &HighsLp, options: &HighsOptions) -> bool {
        self.clear();
        let tol = options.primal_feasibility_tolerance;
        let col_first = options.iis_strategy & kIisStrategyColPriority as HighsInt != 0;
        for col in [col_first, !col_first] {
            let (lo, up, n) = if col {
                (&lp.col_lower_, &lp.col_upper_, lp.num_col_)
            } else {
                (&lp.row_lower_, &lp.row_upper_, lp.num_row_)
            };
            if let Some(x) = (0..n as usize).find(|&i| lo[i] - up[i] > 2. * tol) {
                if col {
                    self.add_col(x as HighsInt, kIisBoundStatusBoxed as HighsInt);
                } else {
                    self.add_row(x as HighsInt, kIisBoundStatusBoxed as HighsInt);
                }
                self.mark_irreducible(options);
                return true;
            }
        }
        let a = &lp.a_matrix_;
        let mut count = vec![0; lp.num_row_ as usize];
        if a.is_colwise() {
            for &r in &a.index_[..a.start_[lp.num_col_ as usize] as usize] {
                count[r as usize] += 1;
            }
        } else {
            for (r, c) in count.iter_mut().enumerate() {
                *c = a.start_[r + 1] - a.start_[r];
            }
        }
        for (r, n) in count.into_iter().enumerate() {
            if n > 0 {
                continue;
            }
            if lp.row_lower_[r] > tol {
                self.add_row(r as HighsInt, kIisBoundStatusLower as HighsInt);
            } else if lp.row_upper_[r] < -tol {
                self.add_row(r as HighsInt, kIisBoundStatusUpper as HighsInt);
            } else {
                continue;
            }
            self.mark_irreducible(options);
            return true;
        }
        false
    }
    fn mark_irreducible(&mut self, options: &HighsOptions) {
        self.valid_ = true;
        self.status_ = kIisModelStatusIrreducible;
        self.strategy_ = options.iis_strategy;
    }
    fn entries(lp: &HighsLp, mut visit: impl FnMut(usize, usize, f64)) {
        let a = &lp.a_matrix_;
        let colwise = a.is_colwise();
        let n = if colwise { lp.num_col_ } else { lp.num_row_ };
        for x in 0..n as usize {
            for p in a.start_[x] as usize..a.start_[x + 1] as usize {
                let y = a.index_[p] as usize;
                let (r, j) = if colwise { (y, x) } else { (x, y) };
                visit(r, j, a.value_[p]);
            }
        }
    }
    pub fn row_value_bounds(&mut self, lp: &HighsLp, options: &HighsOptions) -> bool {
        self.clear();
        let n = lp.num_row_ as usize;
        let mut low = vec![0.; n];
        let mut high = vec![0.; n];
        Self::entries(lp, |r, j, v| {
            let l = lp.col_lower_[j];
            let u = lp.col_upper_[j];
            low[r] += v * if v > 0. { l } else { u };
            high[r] += v * if v > 0. { u } else { l };
        });
        let tol = options.primal_feasibility_tolerance;
        for r in 0..n {
            let below = high[r] < lp.row_lower_[r] - tol;
            let above = low[r] > lp.row_upper_[r] + tol;
            if !below && !above {
                continue;
            }
            self.add_row(
                r as HighsInt,
                if below {
                    kIisBoundStatusLower as HighsInt
                } else {
                    kIisBoundStatusUpper as HighsInt
                },
            );
            let name = lp
                .row_names_
                .get(r)
                .map(|s| format!("({s})"))
                .unwrap_or_default();
            let msg = if below {
                format!(
                    "maximum row value of {}, below lower bound of {}",
                    high[r], lp.row_lower_[r]
                )
            } else {
                format!(
                    "minimum row value of {}, above upper bound of {}",
                    low[r], lp.row_upper_[r]
                )
            };
            highs_log_user(
                &options.log_options,
                HighsLogType::kInfo,
                &format!("LP row {r} {name}has {msg}\n"),
            );
            Self::entries(lp, |row, j, v| {
                if row == r && v != 0. {
                    self.add_col(
                        j as HighsInt,
                        if below == (v > 0.) {
                            kIisBoundStatusUpper as HighsInt
                        } else {
                            kIisBoundStatusLower as HighsInt
                        },
                    );
                }
            });
            self.mark_irreducible(options);
            return true;
        }
        self.valid_ = true;
        self.status_ = kIisModelStatusUnknown;
        self.strategy_ = options.iis_strategy;
        false
    }
    pub fn index_status_ok(&self, lp: &HighsLp) -> bool {
        if self.col_status_.len() != lp.num_col_ as usize
            || self.row_status_.len() != lp.num_row_ as usize
        {
            return false;
        }
        let inside = if self.col_status_.contains(&(kIisStatusInConflict as HighsInt))
            || self.row_status_.contains(&(kIisStatusInConflict as HighsInt))
        {
            kIisStatusInConflict as HighsInt
        } else {
            kIisStatusMaybeInConflict as HighsInt
        };
        for (index, status) in [
            (&self.col_index_, &self.col_status_),
            (&self.row_index_, &self.row_status_),
        ] {
            let mut remaining = status.clone();
            for &x in index {
                if status.get(x as usize) != Some(&inside) {
                    return false;
                }
                remaining[x as usize] = -99;
            }
            if remaining
                .iter()
                .any(|&s| s > -99 && s != self.non_is_status())
            {
                return false;
            }
        }
        true
    }
    pub fn lp_data_ok(&self, lp: &HighsLp, _options: &HighsOptions) -> bool {
        let sub = &self.model_.lp_;
        if sub.num_col_ as usize != self.col_index_.len()
            || sub.num_row_ as usize != self.row_index_.len()
        {
            return false;
        }
        for (i, &r) in self.row_index_.iter().enumerate() {
            let r = r as usize;
            if (sub.row_lower_[i], sub.row_upper_[i])
                != Self::retained_bounds(lp.row_lower_[r], lp.row_upper_[r], self.row_bound_[i])
            {
                return false;
            }
        }
        for (i, &j) in self.col_index_.iter().enumerate() {
            let j = j as usize;
            if sub.col_cost_[i] != 0.
                || (sub.col_lower_[i], sub.col_upper_[i])
                    != Self::retained_bounds(lp.col_lower_[j], lp.col_upper_[j], self.col_bound_[i])
            {
                return false;
            }
        }
        let a = &lp.a_matrix_;
        let b = &sub.a_matrix_;
        let (major, minor, n) = if a.is_colwise() {
            (&self.col_index_, &self.row_index_, lp.num_row_)
        } else {
            (&self.row_index_, &self.col_index_, lp.num_col_)
        };
        let mut map = vec![-1; n as usize];
        for (i, &x) in minor.iter().enumerate() {
            map[x as usize] = i as HighsInt;
        }
        // Check both directions independently of the order of each sparse vector.
        let mut values = vec![None; minor.len()];
        for (i, &x) in major.iter().enumerate() {
            let x = x as usize;
            for p in b.start_[i] as usize..b.start_[i + 1] as usize {
                values[b.index_[p] as usize] = Some(b.value_[p]);
            }
            for p in a.start_[x] as usize..a.start_[x + 1] as usize {
                let y = map[a.index_[p] as usize];
                if y >= 0 && values[y as usize].take() != Some(a.value_[p]) {
                    return false;
                }
            }
            if values.iter().any(Option::is_some) {
                return false;
            }
        }
        true
    }
    pub fn lp_ok(&self, options: &HighsOptions) -> bool {
        if !self.valid_ || self.col_index_.is_empty() {
            return true;
        }
        let lp = &self.model_.lp_;
        let mut h = Highs::new();
        h.pass_options(options);
        h.set_option_value("output_flag", false);
        h.pass_model(lp.clone());
        h.write_model("");
        if h.optimize_model() != kOk || *h.get_model_status() != HighsModelStatus::kInfeasible {
            highs_log_user(
                &options.log_options,
                HighsLogType::kWarning,
                "HighsIis: Failed to prove infeasibility for IIS LP\n",
            );
            return false;
        }
        if self.status_ != kIisModelStatusIrreducible {
            return true;
        }
        for (row, bounds, lo, up) in [
            (false, &self.col_bound_, &lp.col_lower_, &lp.col_upper_),
            (true, &self.row_bound_, &lp.row_lower_, &lp.row_upper_),
        ] {
            for (x, &bound) in bounds.iter().enumerate() {
                match bound {
                    b if b == kIisBoundStatusLower as HighsInt => Self::change_bounds(&mut h, row, x, -kHighsInf, up[x]),
                    b if b == kIisBoundStatusUpper as HighsInt => Self::change_bounds(&mut h, row, x, lo[x], kHighsInf),
                    _ => continue,
                }
                if options.log_dev_level > 0 {
                    h.write_model("");
                }
                h.optimize_model();
                if *h.get_model_status() != HighsModelStatus::kOptimal {
                    return false;
                }
                Self::change_bounds(&mut h, row, x, lo[x], up[x]);
            }
        }
        true
    }
}

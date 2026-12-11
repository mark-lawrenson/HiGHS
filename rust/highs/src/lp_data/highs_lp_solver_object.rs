//! Port of `highs/lp_data/HighsLpSolverObject.h`.
//!
//! The C++ holds references to members of the Highs that builds it; here
//! they are raw pointers, so that one of them (say `ekk_instance_`) can be
//! used mutably while the object is also passed on, as the C++ does.
use crate::lp_data::h_const::HighsModelStatus;
use crate::lp_data::h_struct::{HighsBasis, HighsProfiling, HighsSolution};
use crate::lp_data::highs_callback::HighsCallback;
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_lp::HighsLp;
use crate::lp_data::highs_options::HighsOptions;
use crate::simplex::h_ekk::HEkk;
use crate::util::highs_timer::HighsTimer;

// SAFETY: every pointer points at a member of the Highs (or the caller)
// that builds this object, and the object never outlives that owner: it is
// built on the stack for one solve, as in the C++.
pub struct HighsLpSolverObject {
    pub lp_: *mut HighsLp,
    pub basis_: *mut HighsBasis,
    pub solution_: *mut HighsSolution,
    pub highs_info_: *mut HighsInfo,
    pub ekk_instance_: *mut HEkk,
    pub callback_: *mut HighsCallback,
    pub options_: *mut HighsOptions,
    pub timer_: *mut HighsTimer,
    pub profiling_: *mut HighsProfiling,
    pub model_status_: HighsModelStatus,
}

impl HighsLpSolverObject {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lp: &mut HighsLp,
        basis: &mut HighsBasis,
        solution: &mut HighsSolution,
        highs_info: &mut HighsInfo,
        ekk_instance: &mut HEkk,
        callback: &mut HighsCallback,
        options: &mut HighsOptions,
        timer: &mut HighsTimer,
    ) -> Self {
        HighsLpSolverObject {
            lp_: lp,
            basis_: basis,
            solution_: solution,
            highs_info_: highs_info,
            ekk_instance_: ekk_instance,
            callback_: callback,
            options_: options,
            timer_: timer,
            profiling_: std::ptr::null_mut(),
            model_status_: HighsModelStatus::kNotset,
        }
    }

    pub fn set_profiling(&mut self, profiling: *mut HighsProfiling) {
        assert!(!profiling.is_null());
        self.profiling_ = profiling;
    }

    // SAFETY (all accessors): see the struct. The references they return
    // alias as the C++ references do; callers keep to the C++'s pattern
    // of use.
    #[allow(clippy::mut_from_ref)]
    pub fn lp<'a>(&self) -> &'a mut HighsLp {
        unsafe { &mut *self.lp_ }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn basis<'a>(&self) -> &'a mut HighsBasis {
        unsafe { &mut *self.basis_ }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn solution<'a>(&self) -> &'a mut HighsSolution {
        unsafe { &mut *self.solution_ }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn highs_info<'a>(&self) -> &'a mut HighsInfo {
        unsafe { &mut *self.highs_info_ }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn ekk_instance<'a>(&self) -> &'a mut HEkk {
        unsafe { &mut *self.ekk_instance_ }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn options<'a>(&self) -> &'a mut HighsOptions {
        unsafe { &mut *self.options_ }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn timer<'a>(&self) -> &'a mut HighsTimer {
        unsafe { &mut *self.timer_ }
    }
}

//! Port of `highs/ipm/hipo/ipm/Control.cpp`, `highs/ipm/hipo/ipm/Control.h`.
use super::super::auxiliary::int_config::Int;
use super::status::*;
use crate::lp_data::{h_const::kCallbackIpmInterrupt, highs_callback::HighsCallback};
use crate::parallel::highs_task_executor::HighsTaskExecutor;
use crate::util::highs_timer::HighsTimer;

#[derive(Default)]
pub struct Control<'a> {
    pub callback_: Option<&'a mut HighsCallback>,
    pub timer_: Option<&'a HighsTimer>,
    pub time_limit: Option<f64>,
}
impl Control<'_> {
    pub fn elapsed(&self) -> f64 {
        self.timer_.map_or(-1., |t| t.read(0))
    }
    pub fn time_limit_reached(&self) -> bool {
        self.time_limit
            .is_some_and(|limit| limit >= 0. && self.elapsed() > limit)
    }
    pub fn interrupt_check(&mut self, ipm_iteration_count: Int) -> Int {
        HighsTaskExecutor::get_this_worker_deque().check_interrupt();
        if self.time_limit_reached() {
            return kStatusTimeLimit;
        }
        if let Some(cb) = self.callback_.as_deref_mut() {
            if cb.user_callback.is_some() && cb.active[kCallbackIpmInterrupt as usize] != 0 {
                cb.clear_highs_callback_output();
                cb.data_out.ipm_iteration_count = ipm_iteration_count;
                if cb.callback_action(kCallbackIpmInterrupt, "IPM interrupt") {
                    return kStatusUserInterrupt;
                }
            }
        }
        0
    }
}

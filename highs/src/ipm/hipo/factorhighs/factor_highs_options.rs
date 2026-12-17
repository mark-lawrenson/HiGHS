//! Port of `highs/ipm/hipo/factorhighs/FactorHighsOptions.h`.
use super::factor_highs_settings::kBlockSize;
use crate::ipm::hipo::auxiliary::int_config::Int;

/// Callback that returns nonzero to stop a long computation early.
/// It must not panic and may be called concurrently.
pub type StopCallback = std::sync::Arc<dyn Fn() -> i32 + Send + Sync>;

#[derive(Clone)]
pub struct FHoptions {
    pub should_stop: Option<StopCallback>,
    pub reg_p: f64,
    pub reg_d: f64,
    pub nb: Int,
    pub pivoting: bool,
    pub one_indexing: bool,
    pub parallel_tree: bool,
    pub parallel_node: bool,
    pub parallel_forward: bool,
    pub parallel_backward: bool,
    pub parallel_diag: bool,
}


impl Default for FHoptions {
    fn default() -> Self {
        FHoptions {
            should_stop: None,
            reg_p: 0.0,
            reg_d: 0.0,
            nb: kBlockSize,
            pivoting: true,
            one_indexing: false,
            parallel_tree: false,
            parallel_node: false,
            parallel_forward: false,
            parallel_backward: false,
            parallel_diag: false,
        }
    }
}

impl FHoptions {
    pub fn stop_requested(&self) -> bool {
        match &self.should_stop {
            Some(f) => f() != 0,
            None => false,
        }
    }
}

//! Port of `highs/lp_data/HighsInterface.cpp`.

// Signature added by api-checks for TestRunData; the api thread owns this file.
impl crate::lp_data::h_struct::HighsProfiling {
    pub fn initialize(&mut self, timer: &mut crate::util::highs_timer::HighsTimer, subsolver_profiling: bool, mip_profiling: bool) {
        todo!()
    }

    pub fn clear(&mut self) {
        self.timer = std::ptr::null_mut();
        self.multi_threaded = true;
        self.model_name_ = String::new();
        self.sub_solver_ = false;
        self.mip_ = false;
        self.num_profiling_clock_ = -1;
        self.name.clear();
        self.submip.clear();
        self.record.clear();
        self.submip_record.clear();
        self.initialized = false;
    }
}

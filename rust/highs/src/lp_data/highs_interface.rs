//! Port of `highs/lp_data/HighsInterface.cpp`.

// Signature added by api-checks for TestRunData; the api thread owns this file.
impl crate::lp_data::h_struct::HighsProfiling {
    pub fn initialize(&mut self, timer: &mut crate::util::highs_timer::HighsTimer, subsolver_profiling: bool, mip_profiling: bool) {
        use crate::lp_data::h_const::*;
        use crate::lp_data::h_struct::HighsProfilingRecord;
        // NB this->multi_threaded is set externally:
        //
        // * true in HighsProfiling::clear()
        //
        // * false in initializeSingleThreadedProfiling
        //
        // Hence don't call this->clear() here!
        self.timer = timer;
        self.num_profiling_clock_ = kToPresolveSolvePostsolve as _;
        self.name = vec![String::new(); self.num_profiling_clock_ as usize];
        self.name[kPresolveTime as usize] = "Presolve".to_string();
        self.name[kSolveTime as usize] = "Solve".to_string();
        self.name[kPostsolveTime as usize] = "Postsolve".to_string();
        // Now add clocks if performing subsolver profiling
        self.sub_solver_ = subsolver_profiling;
        if self.sub_solver_ {
            self.num_profiling_clock_ = kToSubSolver as _;
            self.name.resize(self.num_profiling_clock_ as usize, String::new());
            self.name[kSubSolverDuSimplexBasis as usize] = "Du simplex (basis)".to_string();
            self.name[kSubSolverDuSimplexNoBasis as usize] = "Du simplex (no basis)".to_string();
            self.name[kSubSolverPrSimplexBasis as usize] = "Pr simplex (basis)".to_string();
            self.name[kSubSolverPrSimplexNoBasis as usize] = "Pr simplex (no basis)".to_string();
            self.name[kSubSolverHipo as usize] = "HiPO".to_string();
            self.name[kSubSolverIpx as usize] = "IPX".to_string();
            self.name[kSubSolverHipoAc as usize] = "HiPO (AC)".to_string();
            self.name[kSubSolverIpxAc as usize] = "IPX (AC)".to_string();
            self.name[kSubSolverPdlp as usize] = "PDLP".to_string();
            self.name[kSubSolverQpAsm as usize] = "QP ASM".to_string();
            self.name[kSubSolverMip as usize] = "MIP".to_string();
            self.name[kSubSolverSubMip as usize] = "Sub-MIP".to_string();
        }
        // Now add clocks if also performing MIP profiling
        // Cannot perform MIP profiling without subsolver profiling
        if mip_profiling {
            debug_assert!(subsolver_profiling);
        }
        self.mip_ = subsolver_profiling && mip_profiling;
        if self.mip_ {
            self.num_profiling_clock_ = crate::mip::mip_timer::kToMipClock as _;
            self.name.resize(self.num_profiling_clock_ as usize, String::new());
            crate::mip::mip_timer::initialise_mip_profiling_names(&mut self.name);
        }
        let n = self.num_profiling_clock_ as usize;
        let thread_record = HighsProfilingRecord { num_call: vec![0; n], run_time: vec![0.0; n], start_time: vec![1.0; n] };
        let num_thread = self.num_thread();
        debug_assert!(num_thread > 0);
        self.submip = vec![0; num_thread as usize];
        self.record = vec![thread_record.clone(); num_thread as usize];
        self.submip_record = vec![thread_record; num_thread as usize];
        self.initialized = true;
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

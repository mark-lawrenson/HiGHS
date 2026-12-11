//! Port of `highs/ipm/hipo/factorhighs/CliqueStack.cpp`, `CliqueStack.h`.
//!
//! Class to manage the stack of cliques when processing the elimination tree
//! in serial: see CliqueStack.h for how it is used. The workspace is kept as
//! an offset into the stack, where the C++ keeps a pointer.
use crate::ipm::hipo::auxiliary::int_config::{Int, Int64};

pub struct CliqueStack {
    pub stack_: Vec<f64>,
    workspace_: Option<usize>,
    worksize_: Int64,
    empty_: bool,
    // pairs (sn, size) of supernodes that got pushed
    sn_pushed_: Vec<(Int, Int64)>,
    top_: Int64,
}

impl Default for CliqueStack {
    fn default() -> Self {
        CliqueStack { stack_: Vec::new(), workspace_: None, worksize_: 0, empty_: true, sn_pushed_: Vec::new(), top_: 0 }
    }
}

impl CliqueStack {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn init(&mut self, stack_size: Int64) {
        self.top_ = 0;
        self.workspace_ = None;
        self.worksize_ = 0;
        self.empty_ = false;
        self.stack_.resize(stack_size as usize, 0.0);
    }

    /// Clear the workspace for a clique of clique_size entries, and return a
    /// pointer to it (null if the clique is empty).
    pub fn setup(&mut self, clique_size: Int64, reallocation: &mut bool) -> *mut f64 {
        debug_assert!(self.workspace_.is_none() && self.worksize_ == 0);
        *reallocation = false;

        if clique_size > 0 {
            // This should not trigger reallocation, because the resize in init
            // is done with the maximum possible size of the stack.
            if self.top_ + clique_size > self.stack_.len() as Int64 {
                *reallocation = true;
                self.stack_.resize((self.top_ + clique_size) as usize, 0.0);
            }

            let top = self.top_ as usize;
            self.workspace_ = Some(top);
            self.worksize_ = clique_size;

            // initialize workspace to zero
            self.stack_[top..top + clique_size as usize].fill(0.0);
        }
        match self.workspace_ {
            Some(w) => self.stack_[w..].as_mut_ptr(),
            None => std::ptr::null_mut(),
        }
    }

    pub fn empty(&self) -> bool {
        self.empty_
    }

    /// Get the top of the stack, in terms of supernode ID of the child and
    /// pointer to its data.
    pub fn get_child(&self, child_sn: &mut Int) -> *const f64 {
        let &(sn, child_size) = self.sn_pushed_.last().unwrap();
        *child_sn = sn;
        self.stack_[(self.top_ - child_size) as usize..].as_ptr()
    }

    /// Remove top child from the stack
    pub fn pop_child(&mut self) {
        let (_, child_size) = self.sn_pushed_.pop().unwrap();
        self.top_ -= child_size;
    }

    /// Put the content of the workspace at the top of the stack
    pub fn push_work(&mut self, sn: Int) {
        if self.worksize_ > 0 {
            // stack_[top_] has lower address than workspace, so no need to
            // resize.
            let w = self.workspace_.unwrap();
            let top = self.top_ as usize;
            self.stack_.copy_within(w..w + self.worksize_ as usize, top);
            self.top_ += self.worksize_;

            // keep track of supernodes pushed
            self.sn_pushed_.push((sn, self.worksize_));
        }
        self.worksize_ = 0;
        self.workspace_ = None;
    }
}

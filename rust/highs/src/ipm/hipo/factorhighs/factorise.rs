//! Port of `highs/ipm/hipo/factorhighs/Factorise.cpp`, `Factorise.h`.
//!
//! With parallel_tree the C++ spawns the children of each supernode as tasks
//! and keeps their cliques in schur_contribution_; here the children are
//! processed one after the other in the order they are spawned, with the same
//! storage. Each child's clique is computed alone and assembled into its
//! parent in a fixed order, so the result does not depend on the threads.
use super::clique_stack::CliqueStack;
use super::data_collector::DataCollector;
use super::factor_highs_options::FHoptions;
use super::factor_highs_settings::kDynamicDiagCoeff;
use super::format_handler::FormatHandler;
use super::numeric::Numeric;
use super::return_values::*;
use super::symbolic::Symbolic;
use crate::ipm::hipo::auxiliary::auxiliary::*;
use crate::ipm::hipo::auxiliary::int_config::Int;
use crate::ipm::hipo::auxiliary::logger::Logger;
use crate::lp_data::h_const::kHighsInf;

pub struct Factorise<'a> {
    pub rowsM_: Vec<Int>,
    pub ptrM_: Vec<Int>,
    pub valM_: Vec<f64>,
    pub n_: Int,
    pub nzM_: Int,
    S_: &'a Symbolic,
    first_child_: Vec<Int>,
    next_child_: Vec<Int>,
    first_child_reverse_: Vec<Int>,
    next_child_reverse_: Vec<Int>,
    schur_contribution_: Vec<Vec<f64>>,
    sn_columns_: &'a mut Vec<Vec<f64>>,
    swaps_: Vec<Vec<Int>>,
    pivot_2x2_: Vec<Vec<f64>>,
    max_diag_: f64,
    min_diag_: f64,
    M_norm1_: f64,
    total_reg_: Vec<f64>,
    flag_stop_: bool,
    logger_: Option<&'a Logger>,
    data_: &'a DataCollector,
    FH_opt_: &'a FHoptions,
    stack_: Option<&'a mut CliqueStack>,
}

impl<'a> Factorise<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        S: &'a Symbolic,
        n: Int,
        nz: Int,
        rowsM: &[Int],
        ptrM: &[Int],
        valM: &[f64],
        FH_opt: &'a FHoptions,
        logger: Option<&'a Logger>,
        data: &'a DataCollector,
        sn_columns: &'a mut Vec<Vec<f64>>,
        stack: Option<&'a mut CliqueStack>,
    ) -> Self {
        let mut f = Factorise {
            rowsM_: Vec::new(),
            ptrM_: Vec::new(),
            valM_: Vec::new(),
            n_: n,
            nzM_: 0,
            S_: S,
            first_child_: Vec::new(),
            next_child_: Vec::new(),
            first_child_reverse_: Vec::new(),
            next_child_reverse_: Vec::new(),
            schur_contribution_: Vec::new(),
            sn_columns_: sn_columns,
            swaps_: Vec::new(),
            pivot_2x2_: Vec::new(),
            max_diag_: 0.0,
            min_diag_: 0.0,
            M_norm1_: 0.0,
            total_reg_: Vec::new(),
            flag_stop_: false,
            logger_: logger,
            data_: data,
            FH_opt_: FH_opt,
            stack_: stack,
        };

        if f.n_ != S.size() {
            if let Some(l) = logger {
                l.print_info("Matrix provided to Factorise has size incompatible with symbolic object.\n");
            }
            return f;
        }

        let nu = n as usize;
        f.rowsM_ = rowsM[..nz as usize].to_vec();
        f.valM_ = valM[..nz as usize].to_vec();
        f.ptrM_ = ptrM[..nu + 1].to_vec();

        // adjust data if one-based indexing is used
        if FH_opt.one_indexing {
            for i in f.rowsM_.iter_mut() {
                *i -= 1;
            }
            for i in f.ptrM_.iter_mut() {
                *i -= 1;
            }
        }

        // Permute the matrix.
        permute_sym(S.iperm(), &mut f.ptrM_, &mut f.rowsM_, &mut f.valM_, true);
        f.nzM_ = *f.ptrM_.last().unwrap();

        // double transpose to sort columns
        let nzm = f.nzM_ as usize;
        let mut temp_ptr = vec![0 as Int; nu + 1];
        let mut temp_rows = vec![0 as Int; nzm];
        let mut temp_val = vec![0.0f64; nzm];
        transpose_val_vec(&f.ptrM_, &f.rowsM_, &f.valM_, &mut temp_ptr, &mut temp_rows, &mut temp_val);
        transpose_val_vec(&temp_ptr, &temp_rows, &temp_val, &mut f.ptrM_, &mut f.rowsM_, &mut f.valM_);

        // create linked lists of children in supernodal elimination tree
        children_linked_list(S.sn_parent(), &mut f.first_child_, &mut f.next_child_);

        // create reverse linked lists of children
        f.first_child_reverse_ = f.first_child_.clone();
        f.next_child_reverse_ = f.next_child_.clone();
        reverse_linked_list(&mut f.first_child_reverse_, &mut f.next_child_reverse_);

        // compute largest diagonal entry in absolute value
        f.max_diag_ = 0.0;
        f.min_diag_ = kHighsInf;
        for col in 0..nu {
            let val = f.valM_[f.ptrM_[col] as usize].abs();
            f.max_diag_ = f.max_diag_.max(val);
            f.min_diag_ = f.min_diag_.min(val);
        }

        // infinity norm of the matrix (= one norm, symmetric)
        let mut one_norm_cols = vec![0.0f64; nu];
        for col in 0..nu {
            for el in f.ptrM_[col]..f.ptrM_[col + 1] {
                let row = f.rowsM_[el as usize] as usize;
                let val = f.valM_[el as usize];
                one_norm_cols[col] += val.abs();
                if row != col {
                    one_norm_cols[row] += val.abs();
                }
            }
        }
        f.M_norm1_ = one_norm_cols.iter().cloned().fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
        data.set_norms(f.M_norm1_, f.max_diag_);
        f
    }

    fn process_supernode(&mut self, sn: Int) {
        let parallel = self.FH_opt_.parallel_tree;
        let serial = !parallel;
        let snu = sn as usize;

        if self.flag_stop_ {
            return;
        }
        if self.FH_opt_.stop_requested() {
            self.flag_stop_ = true;
            return;
        }

        if parallel {
            let mut child_to_spawn = self.first_child_[snu];
            while child_to_spawn != -1 {
                self.process_supernode(child_to_spawn);
                child_to_spawn = self.next_child_[child_to_spawn as usize];
            }
        }

        let S = self.S_;
        let sn_begin = S.sn_start_at(sn);
        let sn_end = S.sn_start_at(sn + 1);
        let sn_size = sn_end - sn_begin;

        let mut clique_ptr: *mut f64 = std::ptr::null_mut();
        if serial {
            let mut reallocation = false;
            clique_ptr = self.stack_.as_mut().unwrap().setup(S.clique_size(sn), &mut reallocation);
            if reallocation {
                if let Some(l) = self.logger_ {
                    l.print_info("Reallocation of CliqueStack\n");
                }
            }
        }

        let mut frontal = std::mem::take(&mut self.sn_columns_[snu]);
        let mut FH = FormatHandler::new(S, sn, self.data_, &mut frontal, clique_ptr, self.FH_opt_);

        // assemble original matrix M into frontal
        for j in 0..sn_size {
            let col = (sn_begin + j) as usize;
            for el in self.ptrM_[col]..self.ptrM_[col + 1] {
                let i = S.relind_cols(el);
                FH.assemble_frontal(i, j, self.valM_[el as usize]);
            }
        }

        // assemble frontal matrices of children
        let mut child_sn = self.first_child_reverse_[snu];
        let mut stopped = false;
        while child_sn != -1 {
            let child_clique: *const f64;
            if parallel {
                if self.flag_stop_ {
                    stopped = true;
                    break;
                }
                child_clique = self.schur_contribution_[child_sn as usize].as_ptr();
                if self.schur_contribution_[child_sn as usize].is_empty() {
                    // the C++ checks data() for null, which an empty vector
                    // that never allocated gives
                    if let Some(l) = self.logger_ {
                        l.print_info("Missing child supernode contribution\n");
                    }
                    self.flag_stop_ = true;
                    stopped = true;
                    break;
                }
            } else {
                let mut child: Int = 0;
                child_clique = self.stack_.as_ref().unwrap().get_child(&mut child);
                debug_assert!(child == child_sn);
            }

            // SAFETY: child_clique is the child's clique, in the stack below
            // the workspace or in schur_contribution_, neither touched here.
            unsafe { FH.assemble_child(child_sn, child_clique) };

            if parallel {
                free_vector(&mut self.schur_contribution_[child_sn as usize]);
            } else {
                self.stack_.as_mut().unwrap().pop_child();
            }

            child_sn = self.next_child_reverse_[child_sn as usize];
        }

        if stopped || self.flag_stop_ {
            drop(FH);
            self.sn_columns_[snu] = frontal;
            return;
        }

        // Partial factorisation
        let reg_thresh = self.M_norm1_ * kDynamicDiagCoeff;
        let flag = FH.dense_factorise(reg_thresh);
        if flag != 0 {
            self.flag_stop_ = true;
            if let Some(l) = self.logger_ {
                if flag == kRetInvalidInput {
                    l.print_info("DenseFact: invalid input\n");
                } else if flag == kRetInvalidPivot {
                    l.print_info("DenseFact: invalid pivot\n");
                }
            }
            drop(FH);
            self.sn_columns_[snu] = frontal;
            return;
        }

        FH.extreme_entries();

        // terminate the format handler
        FH.terminate(
            &mut self.schur_contribution_[snu],
            &mut self.total_reg_,
            &mut self.swaps_[snu],
            &mut self.pivot_2x2_[snu],
        );
        self.sn_columns_[snu] = frontal;

        if serial {
            self.stack_.as_mut().unwrap().push_work(sn);
        }
    }

    fn process_tree_serial(&mut self) {
        let Some(stack) = self.stack_.as_mut() else {
            self.flag_stop_ = true;
            return;
        };
        if stack.empty() {
            stack.init(self.S_.max_stack_size());
        }
        for sn in 0..self.S_.sn() {
            self.process_supernode(sn);
        }
    }

    fn process_tree_parallel(&mut self) {
        for sn in 0..self.S_.sn() {
            if self.S_.sn_parent_at(sn) == -1 {
                self.process_supernode(sn);
            }
        }
    }

    /// Returns true on failure, as the C++.
    pub fn run(&mut self, num: &mut Numeric) -> bool {
        let S = self.S_;
        let nsn = S.sn() as usize;
        self.total_reg_ = vec![0.0; self.n_ as usize];
        self.schur_contribution_.resize(nsn, Vec::new());
        self.swaps_.resize(nsn, Vec::new());
        self.pivot_2x2_.resize(nsn, Vec::new());
        self.sn_columns_.resize(nsn, Vec::new());

        if self.FH_opt_.parallel_tree {
            self.process_tree_parallel();
        } else {
            self.process_tree_serial();
        }

        if self.flag_stop_ {
            return true;
        }

        // move factorisation to numerical object
        permute_vector(&mut self.total_reg_, S.iperm());
        num.S_ = Some(S as *const Symbolic);
        num.total_reg_ = std::mem::take(&mut self.total_reg_);
        num.swaps_ = std::mem::take(&mut self.swaps_);
        num.pivot_2x2_ = std::mem::take(&mut self.pivot_2x2_);
        if num.prepare(self.FH_opt_) != 0 {
            return true;
        }
        false
    }
}

//! Port of `highs/ipm/hipo/factorhighs/HybridHybridFormatHandler.cpp`,
//! `HybridHybridFormatHandler.h` and the base class in `FormatHandler.cpp`.
//! The handler builds the frontal matrix of one supernode in hybrid format
//! and its clique (the Schur complement) in caller-owned storage.
use super::call_and_time_blas::callAndTime_daxpy;
use super::data_collector::DataCollector;
use super::dense_fact::{dense_fact_fh, dense_fact_fp2fh};
use super::factor_highs_options::FHoptions;
use super::factor_highs_settings::kMinConsecutiveSums;
use super::format_handler::extra_space_frontal;
use super::symbolic::Symbolic;
use crate::ipm::hipo::auxiliary::auxiliary::get_diag_start;
use crate::ipm::hipo::auxiliary::int_config::{Int, Int64};

pub struct HybridHybridFormatHandler<'a> {
    S_: &'a Symbolic,
    sn_: Int,
    sn_size_: Int,
    ldf_: Int,
    ldc_: Int,
    FH_opt_: &'a FHoptions,
    frontal_: &'a mut Vec<f64>,
    clique_: &'a mut [f64],
    local_reg_: Vec<f64>,
    swaps_: Vec<Int>,
    pivot_2x2_: Vec<f64>,

    diag_start_: Vec<Int64>,
    data_: &'a DataCollector,
    nb_: Int,
}

impl<'a> HybridHybridFormatHandler<'a> {
    pub fn new(
        S: &'a Symbolic,
        sn: Int,
        data: &'a DataCollector,
        frontal: &'a mut Vec<f64>,
        clique: &'a mut [f64],
        FH_opt: &'a FHoptions,
    ) -> Self {
        let sn_size = S.sn_start_at(sn + 1) - S.sn_start_at(sn);
        let ldf = (S.ptr_at(sn + 1) - S.ptr_at(sn)) as Int;
        let mut h = HybridHybridFormatHandler {
            S_: S,
            sn_: sn,
            sn_size_: sn_size,
            ldf_: ldf,
            ldc_: ldf - sn_size,
            FH_opt_: FH_opt,
            frontal_: frontal,
            clique_: clique,
            local_reg_: vec![0.0; sn_size as usize],
            swaps_: vec![0; sn_size as usize],
            pivot_2x2_: vec![0.0; sn_size as usize],
            diag_start_: Vec::new(),
            data_: data,
            nb_: FH_opt.nb,
        };
        h.init_frontal();
        h
    }

    fn init_frontal(&mut self) {
        let n_blocks = (self.sn_size_ - 1) / self.nb_ + 1;
        self.diag_start_.resize(n_blocks as usize, 0);
        let frontal_size = get_diag_start(
            self.ldf_,
            self.sn_size_,
            self.nb_,
            n_blocks,
            &mut self.diag_start_,
            false,
        ) + extra_space_frontal as Int64;
        self.frontal_.resize(frontal_size as usize, 0.0);
        self.frontal_.fill(0.0);
    }

    pub fn assemble_frontal(&mut self, i: Int, j: Int, val: f64) {
        let block_id = j / self.nb_;
        let ldb = self.ldf_ - block_id * self.nb_;
        let i_in_block = i - block_id * self.nb_;
        let j_in_block = j - block_id * self.nb_;
        self.frontal_[(self.diag_start_[block_id as usize] + (i_in_block + ldb * j_in_block) as Int64) as usize] = val;
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_frontal_multiple(
        &mut self,
        num: &mut Int,
        child_data: &[f64],
        child_size: Int,
        child_sn: Int,
        row_c: Int,
        col_c: Int,
        row_f: Int,
        col_f: Int,
    ) {
        let nb = self.nb_;
        let block_child_id = col_c / nb;
        let jb_child = nb.min(child_size - nb * block_child_id);
        let row_c_local = row_c - block_child_id * nb;
        let col_c_local = col_c - block_child_id * nb;
        let start_block_child = self.S_.clique_block_start(child_sn, block_child_id);

        let block_frontal_id = col_f / nb;
        let ldb = self.ldf_ - block_frontal_id * nb;
        let row_f_local = row_f - block_frontal_id * nb;
        let col_f_local = col_f - block_frontal_id * nb;

        let src = start_block_child + (col_c_local + jb_child * row_c_local) as Int64;
        let dst = self.diag_start_[block_frontal_id as usize] + (row_f_local + ldb * col_f_local) as Int64;
        if *num > kMinConsecutiveSums {
            callAndTime_daxpy(
                *num,
                1.0,
                &child_data[src as usize..],
                jb_child,
                &mut self.frontal_[dst as usize..],
                1,
                self.data_,
            );
        } else {
            self.frontal_[dst as usize] += child_data[src as usize];
            *num = 1;
        }
    }

    pub fn dense_factorise(&mut self, reg_thresh: f64) -> Int {
        let status = dense_fact_fp2fh(self.frontal_, self.ldf_, self.sn_size_, self.nb_, self.data_);
        if status != 0 {
            return status;
        }

        let sn_start = self.S_.sn_start_at(self.sn_);
        let pivot_sign = &self.S_.pivot_sign()[sn_start as usize..];

        dense_fact_fh(
            b'H',
            self.ldf_,
            self.sn_size_,
            self.frontal_,
            self.clique_,
            pivot_sign,
            reg_thresh,
            &mut self.local_reg_,
            &mut self.swaps_,
            &mut self.pivot_2x2_,
            self.data_,
            self.FH_opt_,
        )
    }

    fn assemble_clique(&mut self, child_data: &[f64], child_size: Int, child_sn: Int) {
        let nb = self.nb_;
        let S = self.S_;
        let sn_size = self.sn_size_;
        let blocks = (child_size - 1) / nb + 1;
        let mut row_start: Int = 0;
        for block in 0..blocks {
            let block_start = S.clique_block_start(child_sn, block);
            let col_start = row_start;
            let col_end = (col_start + nb).min(child_size);

            for row in row_start..child_size {
                let row_clique = S.relind_clique(child_sn, row) - sn_size;
                if row_clique < 0 {
                    continue;
                }
                let mut col = col_start;
                while col < col_end {
                    let mut col_clique = S.relind_clique(child_sn, col);
                    if col_clique < sn_size {
                        col += 1;
                        continue;
                    }
                    col_clique -= sn_size;

                    let jb_child = nb.min(child_size - nb * block);
                    let row_local = row - block * nb;
                    let col_local = col - block * nb;

                    let zeros_stored_row = (0 as Int).max(jb_child - (row - row_start) - 1);
                    let mut consecutive = S.consecutive_sums(child_sn, col);
                    let left_in_child = col_end - col - zeros_stored_row;
                    consecutive = consecutive.min(left_in_child);

                    let block_in_parent = col_clique / nb;
                    let col_end_parent = ((block_in_parent + 1) * nb).min(self.ldc_);
                    let left_in_parent = col_end_parent - col_clique;
                    consecutive = consecutive.min(left_in_parent);

                    if consecutive == 0 {
                        break;
                    }

                    let jb_clique = nb.min(self.ldc_ - nb * block_in_parent);
                    let row_clique_local = row_clique - block_in_parent * nb;
                    let col_clique_local = col_clique - block_in_parent * nb;
                    let block_start_clique = S.clique_block_start(self.sn_, block_in_parent);

                    let src = block_start + (col_local + jb_child * row_local) as Int64;
                    let dst = block_start_clique + (col_clique_local + jb_clique * row_clique_local) as Int64;
                    if consecutive > kMinConsecutiveSums {
                        callAndTime_daxpy(
                            consecutive,
                            1.0,
                            &child_data[src as usize..],
                            1,
                            &mut self.clique_[dst as usize..],
                            1,
                            self.data_,
                        );
                        col += consecutive;
                    } else {
                        self.clique_[dst as usize] += child_data[src as usize];
                        col += 1;
                    }
                }
            }
            row_start += nb;
        }
    }

    pub fn assemble_child(&mut self, child_sn: Int, child_data: &[f64]) {
        let S = self.S_;
        let child_begin = S.sn_start_at(child_sn);
        let child_end = S.sn_start_at(child_sn + 1);
        let child_sn_size = child_end - child_begin;
        let child_clique_size = (S.ptr_at(child_sn + 1) - S.ptr_at(child_sn)) as Int - child_sn_size;

        for col in 0..child_clique_size {
            let col_f = S.relind_clique(child_sn, col);
            if col_f < self.sn_size_ {
                let mut row = col;
                while row < child_clique_size {
                    let row_f = S.relind_clique(child_sn, row);
                    let mut consecutive = S.consecutive_sums(child_sn, row);
                    self.assemble_frontal_multiple(
                        &mut consecutive,
                        child_data,
                        child_clique_size,
                        child_sn,
                        row,
                        col,
                        row_f,
                        col_f,
                    );
                    row += consecutive;
                }
            } else {
                break;
            }
        }
        self.assemble_clique(child_data, child_clique_size, child_sn);
    }

    /// HIPO_COLLECT_EXPENSIVE_DATA is off: nothing to collect.
    pub fn extreme_entries(&self) {}

    /// Move the results out of the handler.
    pub fn terminate(self) -> (Vec<f64>, Vec<Int>, Vec<f64>) {
        (self.local_reg_, self.swaps_, self.pivot_2x2_)
    }
}

//! Port of `highs/ipm/hipo/factorhighs/HybridSolveHandler.cpp`,
//! `HybridSolveHandler.h`.
//!
//! The parallel forward, backward and diagonal solves of the C++ run their
//! tasks with highs::parallel. Here the tasks run one after the other; what a
//! task writes does not depend on the order of its siblings (deferred
//! contributions are applied by the parent in child order), so the result is
//! the C++'s with any number of threads.
#![allow(clippy::missing_safety_doc)]
use super::call_and_time_blas::{callAndTime_dgemv, callAndTime_dtrsv};
use super::data_collector::DataCollector;
use super::format_handler::extra_space_frontal;
use super::solve_handler::SolveCtx;
use super::swaps::permute_with_swaps;
use super::symbolic::Symbolic;
use crate::ipm::hipo::auxiliary::auxiliary::children_linked_list;
use crate::ipm::hipo::auxiliary::int_config::{Int, Int64};
use std::cell::RefCell;

pub struct HybridSolveHandler {
    parallel_gemv_workspace_: RefCell<Vec<Vec<f64>>>,
    serial_gemv_workspace_: RefCell<Vec<f64>>,
    first_child_: Vec<Int>,
    next_child_: Vec<Int>,
    task_rows_: RefCell<Vec<Vec<Int>>>,
    task_vals_: RefCell<Vec<Vec<f64>>>,
    data_: DataCollector,
}

macro_rules! xa {
    ($x:expr, $i:expr) => {
        *$x.offset(($i) as isize)
    };
}

impl HybridSolveHandler {
    pub fn new(S: &Symbolic, options: &super::factor_highs_options::FHoptions) -> Self {
        let (mut first_child, mut next_child) = (Vec::new(), Vec::new());
        children_linked_list(&S.schedule().task_parent, &mut first_child, &mut next_child);

        let need_parallel_work = options.parallel_backward || options.parallel_forward;
        let need_serial_work = !options.parallel_backward || !options.parallel_forward;

        let mut parallel = Vec::new();
        if need_parallel_work {
            parallel.resize(S.schedule().count() as usize, Vec::new());
            for task in 0..S.schedule().count() as usize {
                let mut largest_front: Int64 = 0;
                for &sn in &S.schedule().sn_per_task[task] {
                    largest_front = largest_front.max(S.ptr_at(sn + 1) - S.ptr_at(sn));
                }
                parallel[task].resize(largest_front as usize, 0.0);
            }
        }
        let mut serial = Vec::new();
        if need_serial_work {
            serial.resize(S.largest_front() as usize, 0.0);
        }
        HybridSolveHandler {
            parallel_gemv_workspace_: RefCell::new(parallel),
            serial_gemv_workspace_: RefCell::new(serial),
            first_child_: first_child,
            next_child_: next_child,
            task_rows_: RefCell::new(Vec::new()),
            task_vals_: RefCell::new(Vec::new()),
            data_: DataCollector::default(),
        }
    }

    unsafe fn process_forward_sn(
        &self,
        c: &SolveCtx,
        sn: Int,
        x: *mut f64,
        work: &mut [f64],
        task: Int,
        end_col_in_task: Int,
    ) {
        let S = c.S;
        let opts = c.options;
        let data = &self.data_;
        let nb = opts.nb;
        let defer = task >= 0;
        let ld_sn = (S.ptr_at(sn + 1) - S.ptr_at(sn)) as Int;
        let sn_size = S.sn_start_at(sn + 1) - S.sn_start_at(sn);
        let sn_start = S.sn_start_at(sn);
        let start_row = S.ptr_at(sn);
        let n_blocks = (sn_size - 1) / nb + 1;
        let cols = &c.sn_columns[sn as usize];
        let snu = sn as usize;
        let mut sn_col_ind: Int64 = 0;

        unsafe {
            if sn_size < nb {
                let jb = sn_size;
                let x_start = sn_start;
                let mut current_swaps: *const Int = std::ptr::null();
                let mut any_swaps_in_block = false;
                if opts.pivoting {
                    any_swaps_in_block = c.any_swaps[snu][0] != 0;
                    if any_swaps_in_block {
                        current_swaps = c.swaps[snu].as_ptr();
                        permute_with_swaps(x.offset(x_start as isize), current_swaps, jb, false);
                    }
                }

                for row in 0..jb {
                    for col in 0..row {
                        xa!(x, x_start + row) -= cols[(col + jb * row) as usize] * xa!(x, x_start + col);
                    }
                }

                for row in jb..ld_sn {
                    let r = S.rows(start_row + row as Int64);
                    if defer {
                        if r < end_col_in_task {
                            for col in 0..jb {
                                xa!(x, r) -= cols[(col + jb * row) as usize] * xa!(x, x_start + col);
                            }
                        } else {
                            let mut tr = self.task_rows_.borrow_mut();
                            let mut tv = self.task_vals_.borrow_mut();
                            tr[task as usize].push(r);
                            tv[task as usize].push(0.0);
                            for col in 0..jb {
                                *tv[task as usize].last_mut().unwrap() +=
                                    cols[(col + jb * row) as usize] * xa!(x, x_start + col);
                            }
                        }
                    } else {
                        for col in 0..jb {
                            xa!(x, r) -= cols[(col + jb * row) as usize] * xa!(x, x_start + col);
                        }
                    }
                }

                if any_swaps_in_block && opts.pivoting {
                    permute_with_swaps(x.offset(x_start as isize), current_swaps, jb, true);
                }
            } else {
                for j in 0..n_blocks {
                    let jb = nb.min(sn_size - nb * j);
                    let diag_entries = jb * jb;
                    let x_start = sn_start + nb * j;

                    let mut current_swaps: *const Int = std::ptr::null();
                    let mut any_swaps_in_block = false;
                    if opts.pivoting {
                        any_swaps_in_block = c.any_swaps[snu][j as usize] != 0;
                        if any_swaps_in_block {
                            current_swaps = c.swaps[snu].as_ptr().offset((nb * j) as isize);
                            permute_with_swaps(x.offset(x_start as isize), current_swaps, jb, false);
                        }
                    }

                    callAndTime_dtrsv(
                        b'U',
                        b'T',
                        b'U',
                        jb,
                        cols.as_ptr().offset(sn_col_ind as isize),
                        jb,
                        x.offset(x_start as isize),
                        1,
                        data,
                    );
                    sn_col_ind += diag_entries as Int64;

                    let gemv_size = ld_sn - nb * j - jb;
                    if gemv_size > 0 {
                        callAndTime_dgemv(
                            b'T',
                            jb,
                            gemv_size,
                            1.0,
                            cols.as_ptr().offset(sn_col_ind as isize),
                            jb,
                            x.offset(x_start as isize),
                            1,
                            0.0,
                            work.as_mut_ptr(),
                            1,
                            data,
                        );
                        sn_col_ind += (jb * gemv_size) as Int64;

                        for i in 0..gemv_size {
                            let row = S.rows(start_row + (nb * j + jb + i) as Int64);
                            if defer {
                                if row < end_col_in_task {
                                    xa!(x, row) -= work[i as usize];
                                } else {
                                    self.task_rows_.borrow_mut()[task as usize].push(row);
                                    self.task_vals_.borrow_mut()[task as usize].push(work[i as usize]);
                                }
                            } else {
                                xa!(x, row) -= work[i as usize];
                            }
                        }
                    }

                    if any_swaps_in_block && opts.pivoting {
                        permute_with_swaps(x.offset(x_start as isize), current_swaps, jb, true);
                    }
                }
            }
        }
    }

    unsafe fn process_forward_task(&self, c: &SolveCtx, task: Int, x: *mut f64) {
        let tu = task as usize;
        unsafe {
            let mut child = self.first_child_[tu];
            while child != -1 {
                self.process_forward_task(c, child, x);
                child = self.next_child_[child as usize];
            }

            self.task_rows_.borrow_mut()[tu].clear();
            self.task_vals_.borrow_mut()[tu].clear();

            let lead_sn = *c.S.schedule().sn_per_task[tu].last().unwrap();
            let end_col_in_task = c.S.sn_start_at(lead_sn + 1);

            child = self.first_child_[tu];
            while child != -1 {
                let cu = child as usize;
                let mut tr = self.task_rows_.borrow_mut();
                let mut tv = self.task_vals_.borrow_mut();
                for i in 0..tr[cu].len() {
                    if tr[cu][i] < end_col_in_task {
                        xa!(x, tr[cu][i]) -= tv[cu][i];
                    } else {
                        let (r, v) = (tr[cu][i], tv[cu][i]);
                        tr[tu].push(r);
                        tv[tu].push(v);
                    }
                }
                drop(tr);
                drop(tv);
                child = self.next_child_[cu];
            }

            let mut ws = std::mem::take(&mut self.parallel_gemv_workspace_.borrow_mut()[tu]);
            for &sn in &c.S.schedule().sn_per_task[tu] {
                self.process_forward_sn(c, sn, x, &mut ws, task, end_col_in_task);
            }
            self.parallel_gemv_workspace_.borrow_mut()[tu] = ws;
        }
    }

    pub unsafe fn forward_solve(&self, c: &SolveCtx, x: *mut f64) {
        let S = c.S;
        unsafe {
            if c.options.parallel_forward && S.schedule().valid {
                let count = S.schedule().count() as usize;
                self.task_rows_.borrow_mut().resize(count, Vec::new());
                self.task_vals_.borrow_mut().resize(count, Vec::new());
                for task in 0..count {
                    if S.schedule().task_parent[task] == -1 {
                        self.process_forward_task(c, task as Int, x);
                    }
                }
            } else {
                let mut ws = std::mem::take(&mut *self.serial_gemv_workspace_.borrow_mut());
                for sn in 0..S.sn() {
                    self.process_forward_sn(c, sn, x, &mut ws, -1, -1);
                }
                *self.serial_gemv_workspace_.borrow_mut() = ws;
            }
        }
    }

    unsafe fn process_backward_sn(&self, c: &SolveCtx, sn: Int, x: *mut f64, work: &mut [f64]) {
        let S = c.S;
        let opts = c.options;
        let data = &self.data_;
        let nb = opts.nb;
        let ld_sn = (S.ptr_at(sn + 1) - S.ptr_at(sn)) as Int;
        let sn_size = S.sn_start_at(sn + 1) - S.sn_start_at(sn);
        let sn_start = S.sn_start_at(sn);
        let start_row = S.ptr_at(sn);
        let n_blocks = (sn_size - 1) / nb + 1;
        let snu = sn as usize;
        let cols = &c.sn_columns[snu];
        let mut sn_col_ind: Int64 = cols.len() as Int64 - extra_space_frontal as Int64;

        unsafe {
            if sn_size < nb {
                let jb = sn_size;
                let x_start = sn_start;
                let mut current_swaps: *const Int = std::ptr::null();
                let mut any_swaps_in_block = false;
                if opts.pivoting {
                    any_swaps_in_block = c.any_swaps[snu][0] != 0;
                    if any_swaps_in_block {
                        current_swaps = c.swaps[snu].as_ptr();
                        permute_with_swaps(x.offset(x_start as isize), current_swaps, jb, false);
                    }
                }

                let mut row = ld_sn - 1;
                while row >= jb {
                    let xr = S.rows(start_row + row as Int64);
                    let mut col = jb - 1;
                    while col >= 0 {
                        xa!(x, x_start + col) -= cols[(col + row * jb) as usize] * xa!(x, xr);
                        col -= 1;
                    }
                    row -= 1;
                }
                let mut row = jb - 1;
                while row >= 0 {
                    let mut col = row - 1;
                    while col >= 0 {
                        xa!(x, x_start + col) -= cols[(col + row * jb) as usize] * xa!(x, x_start + row);
                        col -= 1;
                    }
                    row -= 1;
                }

                if any_swaps_in_block && opts.pivoting {
                    permute_with_swaps(x.offset(x_start as isize), current_swaps, jb, true);
                }
            } else {
                let mut j = n_blocks - 1;
                while j >= 0 {
                    let jb = nb.min(sn_size - nb * j);
                    let diag_entries = jb * jb;
                    let x_start = sn_start + nb * j;

                    let mut current_swaps: *const Int = std::ptr::null();
                    let mut any_swaps_in_block = false;
                    if opts.pivoting {
                        any_swaps_in_block = c.any_swaps[snu][j as usize] != 0;
                        if any_swaps_in_block {
                            current_swaps = c.swaps[snu].as_ptr().offset((nb * j) as isize);
                            permute_with_swaps(x.offset(x_start as isize), current_swaps, jb, false);
                        }
                    }

                    let gemv_size = ld_sn - nb * j - jb;
                    if gemv_size > 0 {
                        for i in 0..gemv_size {
                            let row = S.rows(start_row + (nb * j + jb + i) as Int64);
                            work[i as usize] = xa!(x, row);
                        }
                        sn_col_ind -= (jb * gemv_size) as Int64;
                        callAndTime_dgemv(
                            b'N',
                            jb,
                            gemv_size,
                            -1.0,
                            cols.as_ptr().offset(sn_col_ind as isize),
                            jb,
                            work.as_ptr(),
                            1,
                            1.0,
                            x.offset(x_start as isize),
                            1,
                            data,
                        );
                    }

                    sn_col_ind -= diag_entries as Int64;
                    callAndTime_dtrsv(
                        b'U',
                        b'N',
                        b'U',
                        jb,
                        cols.as_ptr().offset(sn_col_ind as isize),
                        jb,
                        x.offset(x_start as isize),
                        1,
                        data,
                    );

                    if any_swaps_in_block && opts.pivoting {
                        permute_with_swaps(x.offset(x_start as isize), current_swaps, jb, true);
                    }
                    j -= 1;
                }
            }
        }
    }

    unsafe fn process_backward_task(&self, c: &SolveCtx, task: Int, x: *mut f64) {
        let tu = task as usize;
        unsafe {
            let mut ws = std::mem::take(&mut self.parallel_gemv_workspace_.borrow_mut()[tu]);
            for &sn in c.S.schedule().sn_per_task[tu].iter().rev() {
                self.process_backward_sn(c, sn, x, &mut ws);
            }
            self.parallel_gemv_workspace_.borrow_mut()[tu] = ws;

            let mut child = self.first_child_[tu];
            while child != -1 {
                self.process_backward_task(c, child, x);
                child = self.next_child_[child as usize];
            }
        }
    }

    pub unsafe fn backward_solve(&self, c: &SolveCtx, x: *mut f64) {
        let S = c.S;
        unsafe {
            if c.options.parallel_backward && S.schedule().valid {
                for task in 0..S.schedule().count() {
                    if S.schedule().task_parent[task as usize] == -1 {
                        self.process_backward_task(c, task, x);
                    }
                }
            } else {
                let mut ws = std::mem::take(&mut *self.serial_gemv_workspace_.borrow_mut());
                let mut sn = S.sn() - 1;
                while sn >= 0 {
                    self.process_backward_sn(c, sn, x, &mut ws);
                    sn -= 1;
                }
                *self.serial_gemv_workspace_.borrow_mut() = ws;
            }
        }
    }

    unsafe fn process_diag_sn(&self, c: &SolveCtx, sn: Int, x: *mut f64) {
        let S = c.S;
        let opts = c.options;
        let nb = opts.nb;
        let ld_sn = (S.ptr_at(sn + 1) - S.ptr_at(sn)) as Int;
        let sn_size = S.sn_start_at(sn + 1) - S.sn_start_at(sn);
        let sn_start = S.sn_start_at(sn);
        let n_blocks = (sn_size - 1) / nb + 1;
        let snu = sn as usize;
        let cols = &c.sn_columns[snu];

        let mut diag_start: Int = 0;
        unsafe {
            for j in 0..n_blocks {
                let jb = nb.min(sn_size - nb * j);
                let xs = sn_start + nb * j;

                let mut current_swaps: *const Int = std::ptr::null();
                let mut any_swaps_in_block = false;
                if opts.pivoting {
                    any_swaps_in_block = c.any_swaps[snu][j as usize] != 0;
                    if any_swaps_in_block {
                        current_swaps = c.swaps[snu].as_ptr().offset((nb * j) as isize);
                        permute_with_swaps(x.offset(xs as isize), current_swaps, jb, false);
                    }
                }

                let current_2x2 = &c.pivot_2x2[snu][(nb * j) as usize..];
                let mut step: Int;
                let mut col: Int = 0;
                while col < jb {
                    if current_2x2[col as usize] == 0.0 {
                        step = 1;
                        let inv_d = cols[(diag_start + col + jb * col) as usize];
                        xa!(x, xs + col) *= inv_d;
                    } else {
                        step = 2;
                        let i_d1 = cols[(diag_start + col + jb * col) as usize];
                        let i_d2 = cols[(diag_start + col + 1 + jb * (col + 1)) as usize];
                        let i_off = current_2x2[col as usize];
                        let x1 = xa!(x, xs + col);
                        let x2 = xa!(x, xs + col + 1);
                        xa!(x, xs + col) = i_d1 * x1 + i_off * x2;
                        xa!(x, xs + col + 1) = i_d2 * x2 + i_off * x1;
                    }
                    col += step;
                }

                if any_swaps_in_block && opts.pivoting {
                    permute_with_swaps(x.offset(xs as isize), current_swaps, jb, true);
                }

                diag_start += jb * jb;
                diag_start += (ld_sn - nb * j - jb) * jb;
            }
        }
    }

    pub unsafe fn diag_solve(&self, c: &SolveCtx, x: *mut f64) {
        unsafe {
            for sn in 0..c.S.sn() {
                self.process_diag_sn(c, sn, x);
            }
        }
    }

    pub fn inertia(&self, c: &SolveCtx, pos: &mut Int, neg: &mut Int, zero: &mut Int, tol: f64) {
        let S = c.S;
        *pos = 0;
        *neg = 0;
        *zero = 0;
        let nb = c.options.nb;
        for sn in 0..S.sn() {
            let snu = sn as usize;
            let ld_sn = (S.ptr_at(sn + 1) - S.ptr_at(sn)) as Int;
            let sn_size = S.sn_start_at(sn + 1) - S.sn_start_at(sn);
            let n_blocks = (sn_size - 1) / nb + 1;
            let cols = &c.sn_columns[snu];
            let mut diag_start: Int = 0;
            for j in 0..n_blocks {
                let jb = nb.min(sn_size - nb * j);
                let current_2x2 = &c.pivot_2x2[snu][(nb * j) as usize..];
                let mut step: Int;
                let mut col: Int = 0;
                while col < jb {
                    if current_2x2[col as usize] == 0.0 {
                        step = 1;
                        let inv_d = cols[(diag_start + col + jb * col) as usize];
                        let pivot = 1.0 / inv_d;
                        if pivot > tol {
                            *pos += 1;
                        } else if pivot < -tol {
                            *neg += 1;
                        } else {
                            *zero += 1;
                        }
                    } else {
                        step = 2;
                        let i_d1 = cols[(diag_start + col + jb * col) as usize];
                        let i_d2 = cols[(diag_start + col + 1 + jb * (col + 1)) as usize];
                        let i_off = current_2x2[col as usize];
                        let i_det = i_d1 * i_d2 - i_off * i_off;
                        let i_trace = i_d1 + i_d2;
                        let det = 1.0 / i_det;
                        let trace = det * i_trace;
                        if det.abs() < tol {
                            *zero += 1;
                            if trace > tol {
                                *pos += 1;
                            } else if trace < -tol {
                                *neg += 1;
                            } else {
                                *zero += 1;
                            }
                        } else if det > tol {
                            if trace > 0.0 {
                                *pos += 2;
                            } else {
                                *neg += 2;
                            }
                        } else {
                            *pos += 1;
                            *neg += 1;
                        }
                    }
                    col += step;
                }
                diag_start += jb * jb;
                diag_start += (ld_sn - nb * j - jb) * jb;
            }
        }
    }
}

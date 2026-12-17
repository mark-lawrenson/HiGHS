//! Port of `highs/ipm/hipo/factorhighs/HybridSolveHandler.cpp`,
//! `HybridSolveHandler.h`.
//!
//! Each solve owns its work vectors. Sibling tasks defer contributions to
//! their parent, which combines them in a fixed order.
use super::call_and_time_blas::{callAndTime_dgemv, callAndTime_dtrsv};
use super::data_collector::DataCollector;
use super::format_handler::extra_space_frontal;
use super::solve_handler::SolveCtx;
use super::swaps::permute_with_swaps;
use super::symbolic::Symbolic;
use crate::ipm::hipo::auxiliary::auxiliary::children_linked_list;
use crate::ipm::hipo::auxiliary::int_config::{Int, Int64};
use crate::parallel::highs_parallel::TaskGroup;

pub struct HybridSolveHandler {
    levels: Vec<Vec<usize>>,
    first_child_: Vec<Int>,
    next_child_: Vec<Int>,
    data_: DataCollector,
}

macro_rules! xa {
    ($x:expr, $i:expr) => {
        $x[($i) as usize]
    };
}

impl HybridSolveHandler {
    pub fn new(S: &Symbolic) -> Self {
        let (mut first_child, mut next_child) = (Vec::new(), Vec::new());
        children_linked_list(&S.schedule().task_parent, &mut first_child, &mut next_child);
        HybridSolveHandler {
            first_child_: first_child,
            next_child_: next_child,
            levels: super::symbolic::tree_levels(&S.schedule().task_parent),
            data_: DataCollector::default(),
        }
    }

    pub fn forward_solve(&self, c: &SolveCtx, x: &mut [f64]) {
        if c.options.parallel_forward && c.S.schedule().valid {
            self.solve_levels(c, x, true);
        } else {
            let mut work = vec![0.; c.S.largest_front() as usize];
            let mut deferred = Vec::new();
            for sn in 0..c.S.sn() {
                self.process_forward_sn(c, sn, x, &mut work, 0, &mut deferred);
            }
        }
    }

    pub fn backward_solve(&self, c: &SolveCtx, x: &mut [f64]) {
        if c.options.parallel_backward && c.S.schedule().valid {
            self.solve_levels(c, x, false);
        } else {
            let mut work = vec![0.; c.S.largest_front() as usize];
            for sn in (0..c.S.sn()).rev() {
                self.process_backward_sn(c, sn, x, &mut work, 0, &[]);
            }
        }
    }

    fn solve_levels(&self, c: &SolveCtx, x: &mut [f64], forward: bool) {
        let tasks = &c.S.schedule().sn_per_task;
        let mut deferred = vec![Vec::<(Int, f64)>::new(); tasks.len()];
        for i in 0..self.levels.len() {
            let level = &self.levels[if forward { self.levels.len() - 1 - i } else { i }];
            let mut outputs = vec![(Vec::new(), Vec::new()); level.len()];
            let input = &*x;
            let children = &deferred;
            TaskGroup::scope(|group| {
                for (&task, (local, updates)) in level.iter().zip(&mut outputs) {
                    group.spawn(move || {
                        let nodes = &tasks[task];
                        let start = c.S.sn_start_at(nodes[0]);
                        let end = c.S.sn_start_at(nodes.last().unwrap() + 1);
                        local.extend_from_slice(&input[start as usize..end as usize]);
                        let size = nodes
                            .iter()
                            .map(|&sn| c.S.ptr_at(sn + 1) - c.S.ptr_at(sn))
                            .max()
                            .unwrap();
                        let mut work = vec![0.; size as usize];
                        if forward {
                            let mut child = self.first_child_[task];
                            while child >= 0 {
                                for &(row, value) in &children[child as usize] {
                                    if row < end {
                                        local[(row - start) as usize] -= value;
                                    } else {
                                        updates.push((row, value));
                                    }
                                }
                                child = self.next_child_[child as usize];
                            }
                            for &sn in nodes {
                                self.process_forward_sn(c, sn, local, &mut work, start, updates);
                            }
                        } else {
                            for &sn in nodes.iter().rev() {
                                self.process_backward_sn(c, sn, local, &mut work, start, input);
                            }
                        }
                    });
                }
            });
            // A task may skip supernodes assigned to a different subtree.
            // Publish only the columns this task owns.
            for (&task, (local, updates)) in level.iter().zip(outputs) {
                let offset = c.S.sn_start_at(tasks[task][0]) as usize;
                for &sn in &tasks[task] {
                    let a = c.S.sn_start_at(sn) as usize;
                    let b = c.S.sn_start_at(sn + 1) as usize;
                    x[a..b].copy_from_slice(&local[a - offset..b - offset]);
                }
                deferred[task] = updates;
                let mut child = self.first_child_[task];
                while child >= 0 {
                    deferred[child as usize] = Vec::new();
                    child = self.next_child_[child as usize];
                }
            }
        }
    }

    fn process_forward_sn(
        &self,
        c: &SolveCtx,
        sn: Int,
        x: &mut [f64],
        work: &mut [f64],
        offset: Int,
        deferred: &mut Vec<(Int, f64)>,
    ) {
        let S = c.S;
        let opts = c.options;
        let data = &self.data_;
        let nb = opts.nb;
        let end_col_in_task = offset + x.len() as Int;
        let ld_sn = (S.ptr_at(sn + 1) - S.ptr_at(sn)) as Int;
        let sn_size = S.sn_start_at(sn + 1) - S.sn_start_at(sn);
        let sn_start = S.sn_start_at(sn) - offset;
        let start_row = S.ptr_at(sn);
        let n_blocks = (sn_size - 1) / nb + 1;
        let cols = &c.sn_columns[sn as usize];
        let snu = sn as usize;
        let mut sn_col_ind: Int64 = 0;

        if sn_size < nb {
            let jb = sn_size;
            let x_start = sn_start;
            let mut current_swaps: &[Int] = &[];
            let mut any_swaps_in_block = false;
            if opts.pivoting {
                any_swaps_in_block = c.any_swaps[snu][0] != 0;
                if any_swaps_in_block {
                    current_swaps = &c.swaps[snu];
                    permute_with_swaps(&mut x[x_start as usize..], current_swaps, jb, false);
                }
            }

            // Each entry is accumulated in a local in the same column order as
            // before, so the result is unchanged. The entries below the
            // diagonal block are rows of other supernodes, so they never alias
            // x[x_start + col].
            let jbu = jb as usize;
            let xs0 = x_start as usize;
            for row in 0..jbu {
                let l_row = &cols[jbu * row..jbu * row + row];
                let (head, tail) = x[xs0..].split_at_mut(row);
                let mut t = tail[0];
                for (l, xc) in l_row.iter().zip(head.iter()) {
                    t -= l * xc;
                }
                tail[0] = t;
            }

            let sn_rows = &S.rows_[start_row as usize..start_row as usize + ld_sn as usize];
            for row in jbu..ld_sn as usize {
                let l_row = &cols[jbu * row..jbu * row + jbu];
                let r = sn_rows[row];
                if r < end_col_in_task {
                    let ri = (r - offset) as usize;
                    let mut t = x[ri];
                    for (l, xc) in l_row.iter().zip(&x[xs0..xs0 + jbu]) {
                        t -= l * xc;
                    }
                    x[ri] = t;
                } else {
                    let mut value = 0.;
                    for (l, xc) in l_row.iter().zip(&x[xs0..xs0 + jbu]) {
                        value += l * xc;
                    }
                    deferred.push((r, value));
                }
            }

            if any_swaps_in_block && opts.pivoting {
                permute_with_swaps(&mut x[x_start as usize..], current_swaps, jb, true);
            }
        } else {
            for j in 0..n_blocks {
                let jb = nb.min(sn_size - nb * j);
                let diag_entries = jb * jb;
                let x_start = sn_start + nb * j;

                let mut current_swaps: &[Int] = &[];
                let mut any_swaps_in_block = false;
                if opts.pivoting {
                    any_swaps_in_block = c.any_swaps[snu][j as usize] != 0;
                    if any_swaps_in_block {
                        current_swaps = &c.swaps[snu][(nb * j) as usize..];
                        permute_with_swaps(&mut x[x_start as usize..], current_swaps, jb, false);
                    }
                }

                callAndTime_dtrsv(
                    b'U',
                    b'T',
                    b'U',
                    jb,
                    &cols[sn_col_ind as usize..],
                    jb,
                    &mut x[x_start as usize..],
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
                        &cols[sn_col_ind as usize..],
                        jb,
                        &mut x[x_start as usize..],
                        1,
                        0.0,
                        work,
                        1,
                        data,
                    );
                    sn_col_ind += (jb * gemv_size) as Int64;

                    for i in 0..gemv_size {
                        let row = S.rows(start_row + (nb * j + jb + i) as Int64);
                        if row < end_col_in_task {
                            xa!(x, row - offset) -= work[i as usize];
                        } else {
                            deferred.push((row, work[i as usize]));
                        }
                    }
                }

                if any_swaps_in_block && opts.pivoting {
                    permute_with_swaps(&mut x[x_start as usize..], current_swaps, jb, true);
                }
            }
        }
    }

    fn process_backward_sn(
        &self,
        c: &SolveCtx,
        sn: Int,
        x: &mut [f64],
        work: &mut [f64],
        offset: Int,
        ancestors: &[f64],
    ) {
        let S = c.S;
        let opts = c.options;
        let data = &self.data_;
        let nb = opts.nb;
        let ld_sn = (S.ptr_at(sn + 1) - S.ptr_at(sn)) as Int;
        let sn_size = S.sn_start_at(sn + 1) - S.sn_start_at(sn);
        let sn_start = S.sn_start_at(sn) - offset;
        let start_row = S.ptr_at(sn);
        let n_blocks = (sn_size - 1) / nb + 1;
        let snu = sn as usize;
        let cols = &c.sn_columns[snu];
        let mut sn_col_ind: Int64 = cols.len() as Int64 - extra_space_frontal as Int64;

        if sn_size < nb {
            let jb = sn_size;
            let x_start = sn_start;
            let mut current_swaps: &[Int] = &[];
            let mut any_swaps_in_block = false;
            if opts.pivoting {
                any_swaps_in_block = c.any_swaps[snu][0] != 0;
                if any_swaps_in_block {
                    current_swaps = &c.swaps[snu];
                    permute_with_swaps(&mut x[x_start as usize..], current_swaps, jb, false);
                }
            }

            // The multiplier is held in a local. Each entry of x still
            // receives its subtractions in the same row order, and the
            // multiplier is never one of the entries the inner loop writes.
            let jbu = jb as usize;
            let xs0 = x_start as usize;
            let sn_rows = &S.rows_[start_row as usize..start_row as usize + ld_sn as usize];
            for row in (jbu..ld_sn as usize).rev() {
                let l_row = &cols[jbu * row..jbu * row + jbu];
                let xr = sn_rows[row];
                let x_row = x
                    .get((xr - offset) as usize)
                    .copied()
                    .unwrap_or_else(|| ancestors[xr as usize]);
                for (xc, l) in x[xs0..xs0 + jbu].iter_mut().zip(l_row) {
                    *xc -= l * x_row;
                }
            }
            for row in (0..jbu).rev() {
                let l_row = &cols[jbu * row..jbu * row + row];
                let (head, tail) = x[xs0..].split_at_mut(row);
                let x_row = tail[0];
                for (xc, l) in head.iter_mut().zip(l_row) {
                    *xc -= l * x_row;
                }
            }

            if any_swaps_in_block && opts.pivoting {
                permute_with_swaps(&mut x[x_start as usize..], current_swaps, jb, true);
            }
        } else {
            let mut j = n_blocks - 1;
            while j >= 0 {
                let jb = nb.min(sn_size - nb * j);
                let diag_entries = jb * jb;
                let x_start = sn_start + nb * j;

                let mut current_swaps: &[Int] = &[];
                let mut any_swaps_in_block = false;
                if opts.pivoting {
                    any_swaps_in_block = c.any_swaps[snu][j as usize] != 0;
                    if any_swaps_in_block {
                        current_swaps = &c.swaps[snu][(nb * j) as usize..];
                        permute_with_swaps(&mut x[x_start as usize..], current_swaps, jb, false);
                    }
                }

                let gemv_size = ld_sn - nb * j - jb;
                if gemv_size > 0 {
                    for i in 0..gemv_size {
                        let row = S.rows(start_row + (nb * j + jb + i) as Int64);
                        work[i as usize] = x
                            .get((row - offset) as usize)
                            .copied()
                            .unwrap_or_else(|| ancestors[row as usize]);
                    }
                    sn_col_ind -= (jb * gemv_size) as Int64;
                    callAndTime_dgemv(
                        b'N',
                        jb,
                        gemv_size,
                        -1.0,
                        &cols[sn_col_ind as usize..],
                        jb,
                        work,
                        1,
                        1.0,
                        &mut x[x_start as usize..],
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
                    &cols[sn_col_ind as usize..],
                    jb,
                    &mut x[x_start as usize..],
                    1,
                    data,
                );

                if any_swaps_in_block && opts.pivoting {
                    permute_with_swaps(&mut x[x_start as usize..], current_swaps, jb, true);
                }
                j -= 1;
            }
        }
    }

    fn process_diag_sn(&self, c: &SolveCtx, sn: Int, x: &mut [f64]) {
        let S = c.S;
        let opts = c.options;
        let nb = opts.nb;
        let ld_sn = (S.ptr_at(sn + 1) - S.ptr_at(sn)) as Int;
        let sn_size = S.sn_start_at(sn + 1) - S.sn_start_at(sn);
        let n_blocks = (sn_size - 1) / nb + 1;
        let snu = sn as usize;
        let cols = &c.sn_columns[snu];

        let mut diag_start: Int = 0;
        for j in 0..n_blocks {
            let jb = nb.min(sn_size - nb * j);
            let xs = nb * j;

            let mut current_swaps: &[Int] = &[];
            let mut any_swaps_in_block = false;
            if opts.pivoting {
                any_swaps_in_block = c.any_swaps[snu][j as usize] != 0;
                if any_swaps_in_block {
                    current_swaps = &c.swaps[snu][(nb * j) as usize..];
                    permute_with_swaps(&mut x[xs as usize..], current_swaps, jb, false);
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
                permute_with_swaps(&mut x[xs as usize..], current_swaps, jb, true);
            }

            diag_start += jb * jb;
            diag_start += (ld_sn - nb * j - jb) * jb;
        }
    }

    pub fn diag_solve(&self, c: &SolveCtx, x: &mut [f64]) {
        let blocks = c.S.sn_start().windows(2).enumerate();
        if !c.options.parallel_diag {
            for (sn, span) in blocks {
                self.process_diag_sn(c, sn as Int, &mut x[span[0] as usize..span[1] as usize]);
            }
            return;
        }
        TaskGroup::scope(move |group| {
            let mut tail = x;
            for (sn, span) in blocks {
                let (block, rest) = tail.split_at_mut((span[1] - span[0]) as usize);
                tail = rest;
                group.spawn(move || self.process_diag_sn(c, sn as Int, block));
            }
        });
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

//! Port of `highs/mip/HighsGFkSolve.cpp`, `highs/mip/HighsGFkSolve.h`.
//!
//! Linear system solve in GF(k) for mod-k cut separation.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::lp_data::h_const::kHighsIInf;


use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_splay::{highs_splay, highs_splay_link, highs_splay_unlink};
use crate::util::std_algo::PriorityQueue;

/// `HighsGFk<k>`: the multiplicative inverse in GF(k) by Fermat's theorem.
///
/// The C++ computes `a^(k-2)` in `unsigned int` by repeated squaring and then
/// reduces it mod k. Products of unsigned integers wrap identically in any order,
/// so `a^(k-2)` with wrapping multiplication is the same number.
pub struct HighsGFk<const K: u32>;

impl<const K: u32> HighsGFk<K> {
    pub fn powk(a: u32) -> u32 {
        let mut r: u32 = 1;
        for _ in 0..K {
            r = r.wrapping_mul(a);
        }
        r
    }

    pub fn inverse(a: u32) -> u32 {
        match K {
            2 => 1,
            3 => a,
            _ => {
                let mut r: u32 = 1;
                for _ in 0..K - 2 {
                    r = r.wrapping_mul(a);
                }
                r % K
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SolutionEntry {
    pub index: HighsInt,
    pub weight: HighsUInt,
}

impl PartialOrd for SolutionEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// `operator<` compares the index only.
impl Ord for SolutionEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.index.cmp(&other.index)
    }
}

/// The C++ struct is hashed by its bytes: `index` then `weight`, each
/// `sizeof(HighsInt)` bytes (8 in all, 16 with `HIGHSINT64`).
impl crate::util::highs_hash::HighsHashable for SolutionEntry {
    const SIZE: usize = 2 * std::mem::size_of::<HighsInt>();
    const ALIGN: usize = std::mem::align_of::<HighsInt>();
    #[inline(always)]
    fn write_bytes(&self, out: &mut [u8]) {
        const N: usize = std::mem::size_of::<HighsInt>();
        out[..N].copy_from_slice(&self.index.to_le_bytes());
        out[N..2 * N].copy_from_slice(&self.weight.to_le_bytes());
    }
}

/// A value of the matrix handed to `from_csc`: the C++ template takes `HighsInt`
/// and `int64_t`.
pub trait GFkValue: Copy {
    fn to_i64(self) -> i64;
}
impl GFkValue for i32 {
    fn to_i64(self) -> i64 {
        self as i64
    }
}
impl GFkValue for i64 {
    fn to_i64(self) -> i64 {
        self
    }
}

#[derive(Default)]
pub struct HighsGFkSolve {
    pub num_col: HighsInt,
    pub num_row: HighsInt,

    // triplet format
    pub arow: Vec<HighsInt>,
    pub acol: Vec<HighsInt>,
    pub avalue: Vec<u32>,

    // sizes of rows and columns
    pub rowsize: Vec<HighsInt>,
    pub colsize: Vec<HighsInt>,

    // linked list links for column based links for each nonzero
    pub colhead: Vec<HighsInt>,
    pub anext: Vec<HighsInt>,
    pub aprev: Vec<HighsInt>,

    // splay tree links for row based iteration and lookup
    pub rowroot: Vec<HighsInt>,
    pub a_rleft: Vec<HighsInt>,
    pub a_rright: Vec<HighsInt>,

    // right hand side vector
    pub rhs: Vec<u32>,

    // column permutation for the factorization required for backwards solve
    pub factor_col_perm: Vec<HighsInt>,
    pub factor_row_perm: Vec<HighsInt>,
    pub col_basis_status: Vec<i8>,
    pub row_used: Vec<bool>,

    // rows of the factor sorted by column, for the back substitution
    pub factor_row_start: Vec<HighsInt>,
    pub factor_row_entries: Vec<(HighsInt, u32)>,
    // weight of each column in the solution being computed, 0 if not in it
    pub solution_weight: Vec<u32>,

    // working memory
    pub iterstack: Vec<HighsInt>,
    pub rowpositions: Vec<HighsInt>,
    pub row_pos_colsizes: Vec<HighsInt>,

    // priority queue to reuse free slots. Its entries are distinct, so the order
    // in which they are popped does not depend on the heap's layout.
    pub freeslots: BinaryHeap<Reverse<HighsInt>>,
}

impl HighsGFkSolve {
    fn link(&mut self, pos: HighsInt) {
        let p = pos as usize;
        let col = self.acol[p] as usize;
        self.anext[p] = self.colhead[col];
        self.aprev[p] = -1;
        self.colhead[col] = pos;
        if self.anext[p] != -1 {
            self.aprev[self.anext[p] as usize] = pos;
        }

        self.colsize[col] += 1;

        let row = self.arow[p] as usize;
        let acol = &self.acol;
        highs_splay_link(
            pos,
            &mut self.rowroot[row],
            &mut self.a_rleft,
            &mut self.a_rright,
            |pos| acol[pos as usize],
        );
        self.rowsize[row] += 1;
    }

    fn unlink(&mut self, pos: HighsInt) {
        let p = pos as usize;
        let next = self.anext[p];
        let prev = self.aprev[p];

        if next != -1 {
            self.aprev[next as usize] = prev;
        }

        if prev != -1 {
            self.anext[prev as usize] = next;
        } else {
            self.colhead[self.acol[p] as usize] = next;
        }
        self.colsize[self.acol[p] as usize] -= 1;

        let row = self.arow[p] as usize;
        let acol = &self.acol;
        highs_splay_unlink(
            pos,
            &mut self.rowroot[row],
            &mut self.a_rleft,
            &mut self.a_rright,
            |pos| acol[pos as usize],
        );
        self.rowsize[row] -= 1;

        self.avalue[p] = 0;
        self.freeslots.push(Reverse(pos));
    }

    fn drop_if_zero(&mut self, pos: HighsInt) {
        if self.avalue[pos as usize] == 0 {
            self.unlink(pos);
        }
    }

    fn store_row_positions(&mut self, mut pos: HighsInt) {
        if pos == -1 {
            return;
        }

        debug_assert!(self.iterstack.is_empty());
        self.iterstack.push(pos);
        loop {
            pos = self.iterstack.pop().unwrap();
            let p = pos as usize;

            self.rowpositions.push(pos);
            self.row_pos_colsizes.push(self.colsize[self.acol[p] as usize]);

            if self.a_rleft[p] != -1 {
                self.iterstack.push(self.a_rleft[p]);
            }
            if self.a_rright[p] != -1 {
                self.iterstack.push(self.a_rright[p]);
            }
            if self.iterstack.is_empty() {
                break;
            }
        }
    }

    fn add_nonzero(&mut self, row: HighsInt, col: HighsInt, val: u32) {
        debug_assert!(self.find_nonzero(row, col) == -1);
        let pos;
        if self.freeslots.is_empty() {
            pos = self.avalue.len() as HighsInt;
            self.avalue.push(val);
            self.arow.push(row);
            self.acol.push(col);
            self.anext.push(-1);
            self.aprev.push(-1);
            self.a_rleft.push(-1);
            self.a_rright.push(-1);
        } else {
            pos = self.freeslots.pop().unwrap().0;
            let p = pos as usize;
            self.avalue[p] = val;
            self.arow[p] = row;
            self.acol[p] = col;
            self.aprev[p] = -1;
        }

        self.link(pos);
    }

    // access to triplets and find nonzero function for unit test
    pub fn get_arow(&self) -> &Vec<HighsInt> {
        &self.arow
    }
    pub fn get_acol(&self) -> &Vec<HighsInt> {
        &self.acol
    }
    pub fn get_avalue(&self) -> &Vec<u32> {
        &self.avalue
    }
    pub fn num_nonzeros(&self) -> HighsInt {
        (self.avalue.len() - self.freeslots.len()) as HighsInt
    }

    pub fn find_nonzero(&mut self, row: HighsInt, col: HighsInt) -> HighsInt {
        let r = row as usize;
        if self.rowroot[r] == -1 {
            return -1;
        }

        let acol = &self.acol;
        self.rowroot[r] = highs_splay(
            &col,
            self.rowroot[r],
            &mut self.a_rleft,
            &mut self.a_rright,
            |pos| acol[pos as usize],
        );

        if self.acol[self.rowroot[r] as usize] == col {
            return self.rowroot[r];
        }

        -1
    }

    pub fn from_csc<const K: u32, const K_NUM_RHS: usize, T: GFkValue>(
        &mut self,
        aval: &[T],
        aindex: &[HighsInt],
        astart: &[HighsInt],
        num_row: HighsInt,
    ) {
        self.avalue.clear();
        self.acol.clear();
        self.arow.clear();

        self.freeslots = BinaryHeap::new();

        self.num_col = (astart.len() - 1) as HighsInt;
        self.num_row = num_row;

        self.colhead.clear();
        self.colhead.resize(self.num_col as usize, -1);
        self.colsize.clear();
        self.colsize.resize(self.num_col as usize, 0);

        self.rhs.clear();
        self.rhs.resize(K_NUM_RHS * num_row as usize, 0);
        self.rowroot.clear();
        self.rowroot.resize(num_row as usize, -1);
        self.rowsize.clear();
        self.rowsize.resize(num_row as usize, 0);

        self.avalue.reserve(aval.len());
        self.acol.reserve(aval.len());
        self.arow.reserve(aval.len());

        for i in 0..self.num_col {
            for j in astart[i as usize]..astart[i as usize + 1] {
                let j = j as usize;
                let mut val = aval[j].to_i64() % K as i64;
                if val == 0 {
                    continue;
                }

                if val < 0 {
                    val += K as i64;
                }
                debug_assert!(val >= 0);

                self.avalue.push(val as u32);
                self.acol.push(i);
                self.arow.push(aindex[j]);
            }
        }

        let nnz = self.avalue.len();
        self.anext.resize(nnz, 0);
        self.aprev.resize(nnz, 0);
        self.a_rleft.resize(nnz, 0);
        self.a_rright.resize(nnz, 0);
        for pos in 0..nnz as HighsInt {
            self.link(pos);
        }
    }

    pub fn set_rhs<const K: u32, const K_NUM_RHS: usize, T: GFkValue>(
        &mut self,
        row: HighsInt,
        val: T,
        rhs_index: i32,
    ) {
        // (unsigned int)std::abs(val): the absolute value truncated to 32 bits
        self.rhs[K_NUM_RHS * row as usize + rhs_index as usize] =
            (val.to_i64().wrapping_abs() as u32) % K;
    }

    // Consistency is independent of pivot order. Leave the sparse matrix intact
    // so solve reports solutions in its original order whenever one may exist.
    pub fn may_have_solution<const K: u32, const K_NUM_RHS: usize>(&self) -> bool {
        let mut dense_row = vec![-1; self.num_row as usize];
        let mut solvable = [true; K_NUM_RHS];
        let mut num_dense_row = 0;
        for row in 0..self.num_row as usize {
            if self.rowsize[row] != 0 {
                dense_row[row] = num_dense_row;
                num_dense_row += 1;
            } else {
                for i in 0..K_NUM_RHS {
                    if self.rhs[K_NUM_RHS * row + i] != 0 {
                        solvable[i] = false;
                    }
                }
            }
        }
        let num_dense_col = self.colsize.iter().filter(|&&size| size != 0).count();
        if !solvable.contains(&true) {
            return false;
        }

        // Leave large or sparse systems to solve.
        let width = num_dense_col + K_NUM_RHS;
        let area = num_dense_row as usize * width;
        if area > 64 * self.num_nonzeros() as usize || area > 1 << 22 {
            return true;
        }

        let mut a = vec![0u8; area];
        let mut dense_col = 0;
        for col in 0..self.num_col as usize {
            if self.colsize[col] == 0 {
                continue;
            }
            let mut pos = self.colhead[col];
            while pos != -1 {
                let row = self.arow[pos as usize] as usize;
                a[dense_row[row] as usize * width + dense_col] = self.avalue[pos as usize] as u8;
                pos = self.anext[pos as usize];
            }
            dense_col += 1;
        }
        for row in 0..self.num_row as usize {
            if dense_row[row] != -1 {
                for i in 0..K_NUM_RHS {
                    a[dense_row[row] as usize * width + num_dense_col + i] =
                        self.rhs[K_NUM_RHS * row + i] as u8;
                }
            }
        }

        // Reduce each row with previous pivots. A zero row requires a zero RHS.
        let mut pivot_row_of_col = vec![-1; num_dense_col];
        let mut pivot_inverse = vec![0u8; num_dense_col];
        for row in 0..num_dense_row {
            let (previous, r) = a.split_at_mut(row as usize * width);
            let mut col = 0;
            while col != num_dense_col {
                if r[col] != 0 {
                    let pivot_row = pivot_row_of_col[col];
                    if pivot_row == -1 {
                        break;
                    }
                    let p = &previous[pivot_row as usize * width..];
                    let scale = (pivot_inverse[col] as u32 * (K - r[col] as u32)) % K;
                    for j in col..width {
                        r[j] = ((r[j] as u32 + scale * p[j] as u32) % K) as u8;
                    }
                }
                col += 1;
            }
            if col != num_dense_col {
                pivot_row_of_col[col] = row;
                pivot_inverse[col] = HighsGFk::<K>::inverse(r[col] as u32) as u8;
                continue;
            }
            for i in 0..K_NUM_RHS {
                if r[num_dense_col + i] != 0 {
                    solvable[i] = false;
                }
            }
            if !solvable.contains(&true) {
                return false;
            }
        }
        true
    }

    pub fn solve<const K: u32, const K_NUM_RHS: usize>(
        &mut self,
        mut report_solution: impl FnMut(&mut Vec<SolutionEntry>, i32),
    ) {
        if !self.may_have_solution::<K, K_NUM_RHS>() {
            return;
        }

        // std::priority_queue with a comparator that compares the first entry
        // only: ties are broken by libstdc++'s heap, so the exact port is used.
        let mut pqueue: PriorityQueue<(HighsInt, HighsInt), _> =
            PriorityQueue::new(|a: &(HighsInt, HighsInt), b: &(HighsInt, HighsInt)| a.0 > b.0);

        for i in 0..self.num_col {
            pqueue.push((self.colsize[i as usize], i));
        }

        let max_pivot = self.num_row.min(self.num_col);
        self.factor_col_perm.clear();
        self.factor_row_perm.clear();
        self.factor_col_perm.reserve(max_pivot as usize);
        self.factor_row_perm.reserve(max_pivot as usize);
        self.col_basis_status.clear();
        self.col_basis_status.resize(self.num_col as usize, 0);
        self.row_used.clear();
        self.row_used.resize(self.num_row as usize, false);
        let mut num_pivot: HighsInt = 0;

        while !pqueue.empty() {
            let (old_col_size, pivot_col) = *pqueue.top();
            pqueue.pop();

            if self.colsize[pivot_col as usize] == 0 {
                continue;
            }

            debug_assert!(self.col_basis_status[pivot_col as usize] == 0);

            if self.colsize[pivot_col as usize] != old_col_size {
                pqueue.push((self.colsize[pivot_col as usize], pivot_col));
                continue;
            }

            let mut pivot: HighsInt = -1;
            let mut pivot_row: HighsInt = -1;
            let mut pivot_row_len: HighsInt = kHighsIInf;
            let mut coliter = self.colhead[pivot_col as usize];
            while coliter != -1 {
                let row = self.arow[coliter as usize];
                if !self.row_used[row as usize] && self.rowsize[row as usize] < pivot_row_len {
                    pivot_row_len = self.rowsize[row as usize];
                    pivot_row = row;
                    pivot = coliter;
                }
                coliter = self.anext[coliter as usize];
            }

            debug_assert!(pivot != -1);
            debug_assert!(self.acol[pivot as usize] == pivot_col);
            debug_assert!(self.arow[pivot as usize] == pivot_row);
            debug_assert!(self.avalue[pivot as usize] > 0);
            debug_assert!(self.avalue[pivot as usize] < K);

            let pivot_inverse = HighsGFk::<K>::inverse(self.avalue[pivot as usize]);
            debug_assert!((self.avalue[pivot as usize] * pivot_inverse) % K == 1);

            self.rowpositions.clear();
            self.row_pos_colsizes.clear();
            self.store_row_positions(self.rowroot[pivot_row as usize]);
            debug_assert!(pivot_row_len == self.rowpositions.len() as HighsInt);
            let mut coliter = self.colhead[pivot_col as usize];
            while coliter != -1 {
                let next = self.anext[coliter as usize];
                if coliter == pivot {
                    coliter = next;
                    continue;
                }

                debug_assert!(self.acol[coliter as usize] == pivot_col);
                debug_assert!(self.arow[coliter as usize] != pivot_row);
                debug_assert!(self.avalue[coliter as usize] != 0);

                let row = self.arow[coliter as usize];
                if self.row_used[row as usize] {
                    coliter = next;
                    continue;
                }

                let pivot_row_scale =
                    pivot_inverse.wrapping_mul(K - self.avalue[coliter as usize]);

                for i in 0..K_NUM_RHS {
                    let r = K_NUM_RHS * row as usize + i;
                    let pr = K_NUM_RHS * pivot_row as usize + i;
                    self.rhs[r] = self.rhs[r]
                        .wrapping_add(pivot_row_scale.wrapping_mul(self.rhs[pr]))
                        % K;
                }

                for k in 0..self.rowpositions.len() {
                    let pivot_row_pos = self.rowpositions[k] as usize;
                    let nonzero_pos =
                        self.find_nonzero(self.arow[coliter as usize], self.acol[pivot_row_pos]);

                    if nonzero_pos == -1 {
                        debug_assert!(self.acol[pivot_row_pos] != pivot_col);
                        let val = pivot_row_scale.wrapping_mul(self.avalue[pivot_row_pos]) % K;
                        if val != 0 {
                            self.add_nonzero(row, self.acol[pivot_row_pos], val);
                        }
                    } else {
                        let nz = nonzero_pos as usize;
                        self.avalue[nz] = self.avalue[nz]
                            .wrapping_add(pivot_row_scale.wrapping_mul(self.avalue[pivot_row_pos]))
                            % K;
                        debug_assert!(
                            self.acol[pivot_row_pos] != pivot_col || self.avalue[nz] == 0
                        );
                        self.drop_if_zero(nonzero_pos);
                    }
                }
                coliter = next;
            }

            num_pivot += 1;
            self.factor_col_perm.push(pivot_col);
            self.factor_row_perm.push(pivot_row);
            self.col_basis_status[pivot_col as usize] = 1;
            self.row_used[pivot_row as usize] = true;
            if num_pivot == max_pivot {
                break;
            }

            for i in 0..pivot_row_len as usize {
                debug_assert!(self.arow[self.rowpositions[i] as usize] == pivot_row);
                let col = self.acol[self.rowpositions[i] as usize];
                let oldsize = self.row_pos_colsizes[i];

                // we only want to count rows that are not used so far, so we need
                // to decrease the counter for all columns in the pivot row by one
                self.colsize[col as usize] -= 1;

                // the column size should never get negative
                debug_assert!(self.colsize[col as usize] >= 0);

                if self.colsize[col as usize] == 0 {
                    continue;
                }

                // the pivot column should occur in zero unused rows
                debug_assert!(col != pivot_col);

                // only reinsert the column if the size is smaller, as it otherwise
                // either is already at the correct position in the queue, or is at
                // a too good position and will be lazily reinserted when it is
                // extracted from the queue and the size does not match
                if self.colsize[col as usize] < oldsize {
                    pqueue.push((self.colsize[col as usize], col));
                }
            }
        }

        // check if a solution exists by scanning the linearly dependent rows for
        // nonzero right hand sides
        let mut has_solution = [false; K_NUM_RHS];
        let mut num_rhs_with_solution: HighsInt = 0;
        for rhs_index in 0..K_NUM_RHS {
            has_solution[rhs_index] = true;
            for i in 0..self.num_row as usize {
                // if the row was used it is linearly independent
                if self.row_used[i] {
                    continue;
                }

                // if the row is linearly dependent, the right hand side must be
                // zero, otherwise no solution exists
                if self.rhs[K_NUM_RHS * i + rhs_index] != 0 {
                    has_solution[rhs_index] = false;
                    break;
                }
            }

            num_rhs_with_solution += has_solution[rhs_index] as HighsInt;
        }

        if num_rhs_with_solution == 0 {
            return;
        }

        // now iterate a subset of the basic solutions.
        // When a column leaves the basis we do not allow it to enter again so
        // that we iterate at most one solution for each nonbasic column
        let mut solution: [Vec<SolutionEntry>; K_NUM_RHS] = std::array::from_fn(|_| Vec::new());
        for rhs_index in 0..K_NUM_RHS {
            if has_solution[rhs_index] {
                solution[rhs_index].reserve(self.num_col as usize);
            }
        }

        let num_factor_rows = self.factor_row_perm.len() as HighsInt;

        // create vector for swapping different columns into the basis
        // For each column we want to iterate one basic solution where the
        // column is basic
        let mut basis_swaps: Vec<(HighsInt, HighsInt)> = Vec::new();
        debug_assert!(self.iterstack.is_empty());
        for i in (0..num_factor_rows).rev() {
            let row = self.factor_row_perm[i as usize];
            self.iterstack.push(self.rowroot[row as usize]);

            while let Some(rowpos) = self.iterstack.pop() {
                debug_assert!(rowpos != -1);
                let rp = rowpos as usize;

                if self.a_rleft[rp] != -1 {
                    self.iterstack.push(self.a_rleft[rp]);
                }
                if self.a_rright[rp] != -1 {
                    self.iterstack.push(self.a_rright[rp]);
                }

                let col = self.acol[rp];
                if self.col_basis_status[col as usize] != 0 {
                    continue;
                }

                self.col_basis_status[col as usize] = -1;
                basis_swaps.push((i, col));
            }
        }

        // The rows of the factor do not change while the basic solutions are
        // iterated. Copy each into an array sorted by column, so that the back
        // substitution below needs no lookups in the splay trees.
        self.factor_row_start.resize(num_factor_rows as usize + 1, 0);
        self.factor_row_entries.clear();
        for i in 0..num_factor_rows as usize {
            self.factor_row_start[i] = self.factor_row_entries.len() as HighsInt;
            self.iterstack.push(self.rowroot[self.factor_row_perm[i] as usize]);
            while let Some(rowpos) = self.iterstack.pop() {
                let rp = rowpos as usize;
                if self.a_rleft[rp] != -1 {
                    self.iterstack.push(self.a_rleft[rp]);
                }
                if self.a_rright[rp] != -1 {
                    self.iterstack.push(self.a_rright[rp]);
                }
                self.factor_row_entries.push((self.acol[rp], self.avalue[rp]));
            }
            // the columns of a row are distinct, so any sort gives std::sort's order
            let start = self.factor_row_start[i] as usize;
            self.factor_row_entries[start..].sort_unstable();
        }
        self.factor_row_start[num_factor_rows as usize] = self.factor_row_entries.len() as HighsInt;
        self.solution_weight.clear();
        self.solution_weight.resize(K_NUM_RHS * self.num_col as usize, 0);

        // position of a column in the sorted factor row i, or -1
        let find_in_factor_row =
            |entries: &[(HighsInt, u32)], starts: &[HighsInt], i: usize, col: HighsInt| -> HighsInt {
                let row_start = starts[i] as usize;
                let row_end = starts[i + 1] as usize;
                let it = row_start
                    + entries[row_start..row_end].partition_point(|e| *e < (col, 0u32));
                if it == row_end || entries[it].0 != col {
                    return -1;
                }
                it as HighsInt
            };

        let mut basis_swap_pos: HighsInt = 0;

        loop {
            let mut performed_basis_swap = false;

            for rhs_index in 0..K_NUM_RHS {
                solution[rhs_index].clear();
            }

            for i in (0..num_factor_rows as usize).rev() {
                let row = self.factor_row_perm[i] as usize;
                let row_start = self.factor_row_start[i];
                let row_len = self.factor_row_start[i + 1] - row_start;

                let mut solval = [0u32; K_NUM_RHS];

                for rhs_index in 0..K_NUM_RHS {
                    if !has_solution[rhs_index] {
                        continue;
                    }
                    solval[rhs_index] = 0;

                    // the sum over the columns in both the row and the solution:
                    // scan the row when it is short, and look up each solution
                    // entry in the row otherwise
                    let sol = &solution[rhs_index];
                    if row_len <= 8 * sol.len() as HighsInt {
                        for p in row_start..row_start + row_len {
                            let (c, v) = self.factor_row_entries[p as usize];
                            solval[rhs_index] = solval[rhs_index].wrapping_add(v.wrapping_mul(
                                self.solution_weight[K_NUM_RHS * c as usize + rhs_index],
                            ));
                        }
                    } else {
                        for solentry in sol {
                            let pos = find_in_factor_row(
                                &self.factor_row_entries,
                                &self.factor_row_start,
                                i,
                                solentry.index,
                            );
                            if pos != -1 {
                                solval[rhs_index] = (solval[rhs_index] as HighsUInt).wrapping_add(
                                    (self.factor_row_entries[pos as usize].1 as HighsUInt)
                                        .wrapping_mul(solentry.weight),
                                ) as u32;
                            }
                        }
                    }

                    solval[rhs_index] = self.rhs[K_NUM_RHS * row + rhs_index]
                        .wrapping_add(K)
                        .wrapping_sub(solval[rhs_index] % K);
                }

                let col = self.factor_col_perm[i];
                let pos =
                    find_in_factor_row(&self.factor_row_entries, &self.factor_row_start, i, col);
                debug_assert!(pos != -1);
                let col_val_inverse =
                    HighsGFk::<K>::inverse(self.factor_row_entries[pos as usize].1);

                for rhs_index in 0..K_NUM_RHS {
                    if !has_solution[rhs_index] {
                        continue;
                    }
                    debug_assert!(col_val_inverse != 0);

                    solval[rhs_index] = solval[rhs_index].wrapping_mul(col_val_inverse) % K;

                    debug_assert!(solval[rhs_index] < K);

                    // only record nonzero solution values
                    if solval[rhs_index] != 0 {
                        solution[rhs_index].push(SolutionEntry {
                            index: col,
                            weight: solval[rhs_index] as HighsUInt,
                        });
                        self.solution_weight[K_NUM_RHS * col as usize + rhs_index] =
                            solval[rhs_index];
                    }
                }
            }

            for rhs_index in 0..K_NUM_RHS {
                for solentry in &solution[rhs_index] {
                    self.solution_weight[K_NUM_RHS * solentry.index as usize + rhs_index] = 0;
                }
            }

            for rhs_index in 0..K_NUM_RHS {
                if has_solution[rhs_index] {
                    report_solution(&mut solution[rhs_index], rhs_index as i32);
                }
            }

            if basis_swap_pos < basis_swaps.len() as HighsInt {
                let (basis_index, entering_col) = basis_swaps[basis_swap_pos as usize];
                let leaving_col = self.factor_col_perm[basis_index as usize];
                debug_assert!(self.col_basis_status[leaving_col as usize] == 1);
                self.factor_col_perm[basis_index as usize] = entering_col;
                self.col_basis_status[entering_col as usize] = 1;
                self.col_basis_status[leaving_col as usize] = 0;
                performed_basis_swap = true;
                basis_swap_pos += 1;
            }
            if !performed_basis_swap {
                break;
            }
        }
    }
}

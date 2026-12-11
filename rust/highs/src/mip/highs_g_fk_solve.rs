//! Port of `highs/mip/HighsGFkSolve.cpp`, `highs/mip/HighsGFkSolve.h`.
//!
//! Linear system solve in GF(k) for mod-k cut separation.

use std::cmp::Reverse;
use std::collections::BinaryHeap;


use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_splay::{highs_splay, highs_splay_link, highs_splay_unlink};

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

    pub fn solve<const K: u32, const K_NUM_RHS: usize>(
        &mut self,
        mut report_solution: impl FnMut(&mut Vec<SolutionEntry>, i32),
    ) {
        // The body is ported and checked locally; it waits for
        // util::std_algo::PriorityQueue.
        let _ = &mut report_solution;
        todo!()
    }
}

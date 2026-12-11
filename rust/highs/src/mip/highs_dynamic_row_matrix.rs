//! Port of `mip/HighsDynamicRowMatrix.h` and `mip/HighsDynamicRowMatrix.cpp`.
use crate::util::highs_int::HighsInt;
use std::collections::BTreeSet;

#[derive(Clone, Debug, Default)]
pub struct HighsDynamicRowMatrix {
    /// vector of index ranges in the index and value arrays of AR for each row
    pub ar_range_: Vec<(HighsInt, HighsInt)>,
    /// column indices for each nonzero in AR
    pub ar_index_: Vec<HighsInt>,
    /// values for each nonzero in AR
    pub ar_value_: Vec<f64>,

    pub ar_rowindex_: Vec<HighsInt>,
    pub anext_pos_: Vec<HighsInt>,
    pub aprev_pos_: Vec<HighsInt>,
    pub anext_neg_: Vec<HighsInt>,
    pub aprev_neg_: Vec<HighsInt>,

    /// head of the nonzero block list for each column
    pub ahead_pos_: Vec<HighsInt>,
    pub ahead_neg_: Vec<HighsInt>,

    pub cols_linked: Vec<u8>,

    /// ordered set of free spaces (length, start) in the row arrays
    pub freespaces_: BTreeSet<(HighsInt, HighsInt)>,

    /// deleted rows whose indices can be reused
    pub deletedrows_: Vec<HighsInt>,
}

impl HighsDynamicRowMatrix {
    pub fn new(ncols: HighsInt) -> Self {
        HighsDynamicRowMatrix {
            ahead_pos_: vec![-1; ncols as usize],
            ahead_neg_: vec![-1; ncols as usize],
            ..Default::default()
        }
    }

    pub fn columns_linked(&self, rowindex: HighsInt) -> bool {
        self.cols_linked[rowindex as usize] != 0
    }

    /// adds a row to the matrix with the given values and returns its index
    pub fn add_row(&mut self, Rindex: &[HighsInt], Rvalue: &[f64], Rlen: HighsInt, linkCols: bool) -> HighsInt {
        let rowindex: HighsInt;
        let start: HighsInt;
        let end: HighsInt;

        // insert the row in an existing empty space or append the values to the
        // end if no space that is large enough exists
        let found = if self.freespaces_.is_empty() {
            None
        } else {
            self.freespaces_.range((Rlen, -1 as HighsInt)..).next().copied()
        };
        match found {
            None => {
                start = self.ar_index_.len() as HighsInt;
                end = start + Rlen;
                let e = end as usize;
                self.ar_index_.resize(e, 0);
                self.ar_value_.resize(e, 0.0);
                self.ar_rowindex_.resize(e, 0);
                self.aprev_pos_.resize(e, -1);
                self.anext_pos_.resize(e, -1);
                self.aprev_neg_.resize(e, -1);
                self.anext_neg_.resize(e, -1);
            }
            Some(freeslot) => {
                self.freespaces_.remove(&freeslot);
                start = freeslot.1;
                end = start + Rlen;
                // if the space was not completely occupied, we register the
                // remainder of it again
                if freeslot.0 > Rlen {
                    self.freespaces_.insert((freeslot.0 - Rlen, end));
                }
            }
        }

        // register the range of values for this row with a reused or a new index
        if let Some(r) = self.deletedrows_.pop() {
            rowindex = r;
            self.ar_range_[r as usize] = (start, end);
            self.cols_linked[r as usize] = linkCols as u8;
        } else {
            rowindex = self.ar_range_.len() as HighsInt;
            self.ar_range_.push((start, end));
            self.cols_linked.push(linkCols as u8);
        }

        for i in start..end {
            let iu = i as usize;
            self.ar_index_[iu] = Rindex[(i - start) as usize];
            self.ar_value_[iu] = Rvalue[(i - start) as usize];
            self.ar_rowindex_[iu] = rowindex;
        }

        // link the row values to the columns
        if !linkCols {
            return rowindex;
        }

        for i in start..end {
            let iu = i as usize;
            let col = self.ar_index_[iu] as usize;
            if self.ar_value_[iu] > 0.0 {
                self.aprev_pos_[iu] = -1;
                let head = self.ahead_pos_[col];
                self.ahead_pos_[col] = i;
                self.anext_pos_[iu] = head;
                if head != -1 {
                    self.aprev_pos_[head as usize] = i;
                }
            } else {
                self.aprev_neg_[iu] = -1;
                let head = self.ahead_neg_[col];
                self.ahead_neg_[col] = i;
                self.anext_neg_[iu] = head;
                if head != -1 {
                    self.aprev_neg_[head as usize] = i;
                }
            }
        }

        rowindex
    }

    fn unlink_range(&mut self, start: HighsInt, end: HighsInt) {
        for i in start..end {
            let iu = i as usize;
            let col = self.ar_index_[iu] as usize;
            if self.ar_value_[iu] > 0.0 {
                let prev = self.aprev_pos_[iu];
                let next = self.anext_pos_[iu];
                if next != -1 {
                    debug_assert!(self.aprev_pos_[next as usize] == i);
                    self.aprev_pos_[next as usize] = prev;
                }
                if prev != -1 {
                    debug_assert!(self.anext_pos_[prev as usize] == i);
                    self.anext_pos_[prev as usize] = next;
                } else {
                    debug_assert!(self.ahead_pos_[col] == i);
                    self.ahead_pos_[col] = next;
                }
            } else {
                let prev = self.aprev_neg_[iu];
                let next = self.anext_neg_[iu];
                if next != -1 {
                    debug_assert!(self.aprev_neg_[next as usize] == i);
                    self.aprev_neg_[next as usize] = prev;
                }
                if prev != -1 {
                    debug_assert!(self.anext_neg_[prev as usize] == i);
                    self.anext_neg_[prev as usize] = next;
                } else {
                    debug_assert!(self.ahead_neg_[col] == i);
                    self.ahead_neg_[col] = next;
                }
            }
        }
    }

    pub fn unlink_columns(&mut self, rowindex: HighsInt) {
        let r = rowindex as usize;
        if self.cols_linked[r] == 0 {
            return;
        }
        self.cols_linked[r] = 0;
        let (start, end) = self.ar_range_[r];
        self.unlink_range(start, end);
    }

    /// removes the row with the given index from the matrix, afterwards the
    /// index can be reused for new rows
    pub fn remove_row(&mut self, rowindex: HighsInt) {
        let r = rowindex as usize;
        let (start, end) = self.ar_range_[r];
        if self.cols_linked[r] != 0 {
            self.unlink_range(start, end);
        }
        self.deletedrows_.push(rowindex);
        self.freespaces_.insert((end - start, start));
        // set the range to -1,-1 to indicate a deleted row
        self.ar_range_[r] = (-1, -1);
    }

    pub fn nonzero_capacity(&self) -> usize {
        self.ar_value_.len()
    }

    /// Calls `f(row, value)` for each positive entry of the column until it
    /// returns false.
    pub fn for_each_positive_column_entry<F: FnMut(HighsInt, f64) -> bool>(&self, col: HighsInt, mut f: F) {
        let mut iter = self.ahead_pos_[col as usize];
        while iter != -1 {
            let iu = iter as usize;
            if !f(self.ar_rowindex_[iu], self.ar_value_[iu]) {
                break;
            }
            iter = self.anext_pos_[iu];
        }
    }

    pub fn for_each_negative_column_entry<F: FnMut(HighsInt, f64) -> bool>(&self, col: HighsInt, mut f: F) {
        let mut iter = self.ahead_neg_[col as usize];
        while iter != -1 {
            let iu = iter as usize;
            if !f(self.ar_rowindex_[iu], self.ar_value_[iu]) {
                break;
            }
            iter = self.anext_neg_[iu];
        }
    }

    pub fn get_num_rows(&self) -> HighsInt {
        self.ar_range_.len() as HighsInt
    }

    pub fn get_num_del_rows(&self) -> HighsInt {
        self.deletedrows_.len() as HighsInt
    }

    pub fn get_row_start(&self, row: HighsInt) -> HighsInt {
        self.ar_range_[row as usize].0
    }

    pub fn get_row_end(&self, row: HighsInt) -> HighsInt {
        self.ar_range_[row as usize].1
    }

    pub fn get_ar_index(&self) -> &[HighsInt] {
        &self.ar_index_
    }

    pub fn get_ar_value(&self) -> &[f64] {
        &self.ar_value_
    }
}

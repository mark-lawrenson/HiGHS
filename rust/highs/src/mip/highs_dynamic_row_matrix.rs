//! Port of `mip/HighsDynamicRowMatrix.h` and `mip/HighsDynamicRowMatrix.cpp`.
use crate::util::highs_int::HighsInt;
use std::collections::BTreeSet;

#[derive(Clone, Debug, Default)]
pub struct HighsDynamicRowMatrix {
    /// vector of index ranges in the index and value arrays of AR for each row
    pub ARrange_: Vec<(HighsInt, HighsInt)>,
    /// column indices for each nonzero in AR
    pub ARindex_: Vec<HighsInt>,
    /// values for each nonzero in AR
    pub ARvalue_: Vec<f64>,

    pub ARrowindex_: Vec<HighsInt>,
    pub AnextPos_: Vec<HighsInt>,
    pub AprevPos_: Vec<HighsInt>,
    pub AnextNeg_: Vec<HighsInt>,
    pub AprevNeg_: Vec<HighsInt>,

    /// head of the nonzero block list for each column
    pub AheadPos_: Vec<HighsInt>,
    pub AheadNeg_: Vec<HighsInt>,

    pub colsLinked: Vec<u8>,

    /// ordered set of free spaces (length, start) in the row arrays
    pub freespaces_: BTreeSet<(HighsInt, HighsInt)>,

    /// deleted rows whose indices can be reused
    pub deletedrows_: Vec<HighsInt>,
}

impl HighsDynamicRowMatrix {
    pub fn new(ncols: HighsInt) -> Self {
        HighsDynamicRowMatrix {
            AheadPos_: vec![-1; ncols as usize],
            AheadNeg_: vec![-1; ncols as usize],
            ..Default::default()
        }
    }

    pub fn columns_linked(&self, rowindex: HighsInt) -> bool {
        self.colsLinked[rowindex as usize] != 0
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
                start = self.ARindex_.len() as HighsInt;
                end = start + Rlen;
                let e = end as usize;
                self.ARindex_.resize(e, 0);
                self.ARvalue_.resize(e, 0.0);
                self.ARrowindex_.resize(e, 0);
                self.AprevPos_.resize(e, -1);
                self.AnextPos_.resize(e, -1);
                self.AprevNeg_.resize(e, -1);
                self.AnextNeg_.resize(e, -1);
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
            self.ARrange_[r as usize] = (start, end);
            self.colsLinked[r as usize] = linkCols as u8;
        } else {
            rowindex = self.ARrange_.len() as HighsInt;
            self.ARrange_.push((start, end));
            self.colsLinked.push(linkCols as u8);
        }

        for i in start..end {
            let iu = i as usize;
            self.ARindex_[iu] = Rindex[(i - start) as usize];
            self.ARvalue_[iu] = Rvalue[(i - start) as usize];
            self.ARrowindex_[iu] = rowindex;
        }

        // link the row values to the columns
        if !linkCols {
            return rowindex;
        }

        for i in start..end {
            let iu = i as usize;
            let col = self.ARindex_[iu] as usize;
            if self.ARvalue_[iu] > 0.0 {
                self.AprevPos_[iu] = -1;
                let head = self.AheadPos_[col];
                self.AheadPos_[col] = i;
                self.AnextPos_[iu] = head;
                if head != -1 {
                    self.AprevPos_[head as usize] = i;
                }
            } else {
                self.AprevNeg_[iu] = -1;
                let head = self.AheadNeg_[col];
                self.AheadNeg_[col] = i;
                self.AnextNeg_[iu] = head;
                if head != -1 {
                    self.AprevNeg_[head as usize] = i;
                }
            }
        }

        rowindex
    }

    fn unlink_range(&mut self, start: HighsInt, end: HighsInt) {
        for i in start..end {
            let iu = i as usize;
            let col = self.ARindex_[iu] as usize;
            if self.ARvalue_[iu] > 0.0 {
                let prev = self.AprevPos_[iu];
                let next = self.AnextPos_[iu];
                if next != -1 {
                    debug_assert!(self.AprevPos_[next as usize] == i);
                    self.AprevPos_[next as usize] = prev;
                }
                if prev != -1 {
                    debug_assert!(self.AnextPos_[prev as usize] == i);
                    self.AnextPos_[prev as usize] = next;
                } else {
                    debug_assert!(self.AheadPos_[col] == i);
                    self.AheadPos_[col] = next;
                }
            } else {
                let prev = self.AprevNeg_[iu];
                let next = self.AnextNeg_[iu];
                if next != -1 {
                    debug_assert!(self.AprevNeg_[next as usize] == i);
                    self.AprevNeg_[next as usize] = prev;
                }
                if prev != -1 {
                    debug_assert!(self.AnextNeg_[prev as usize] == i);
                    self.AnextNeg_[prev as usize] = next;
                } else {
                    debug_assert!(self.AheadNeg_[col] == i);
                    self.AheadNeg_[col] = next;
                }
            }
        }
    }

    pub fn unlink_columns(&mut self, rowindex: HighsInt) {
        let r = rowindex as usize;
        if self.colsLinked[r] == 0 {
            return;
        }
        self.colsLinked[r] = 0;
        let (start, end) = self.ARrange_[r];
        self.unlink_range(start, end);
    }

    /// removes the row with the given index from the matrix, afterwards the
    /// index can be reused for new rows
    pub fn remove_row(&mut self, rowindex: HighsInt) {
        let r = rowindex as usize;
        let (start, end) = self.ARrange_[r];
        if self.colsLinked[r] != 0 {
            self.unlink_range(start, end);
        }
        self.deletedrows_.push(rowindex);
        self.freespaces_.insert((end - start, start));
        // set the range to -1,-1 to indicate a deleted row
        self.ARrange_[r] = (-1, -1);
    }

    pub fn nonzero_capacity(&self) -> usize {
        self.ARvalue_.len()
    }

    /// Calls `f(row, value)` for each positive entry of the column until it
    /// returns false.
    pub fn for_each_positive_column_entry<F: FnMut(HighsInt, f64) -> bool>(&self, col: HighsInt, mut f: F) {
        let mut iter = self.AheadPos_[col as usize];
        while iter != -1 {
            let iu = iter as usize;
            if !f(self.ARrowindex_[iu], self.ARvalue_[iu]) {
                break;
            }
            iter = self.AnextPos_[iu];
        }
    }

    pub fn for_each_negative_column_entry<F: FnMut(HighsInt, f64) -> bool>(&self, col: HighsInt, mut f: F) {
        let mut iter = self.AheadNeg_[col as usize];
        while iter != -1 {
            let iu = iter as usize;
            if !f(self.ARrowindex_[iu], self.ARvalue_[iu]) {
                break;
            }
            iter = self.AnextNeg_[iu];
        }
    }

    pub fn get_num_rows(&self) -> HighsInt {
        self.ARrange_.len() as HighsInt
    }

    pub fn get_num_del_rows(&self) -> HighsInt {
        self.deletedrows_.len() as HighsInt
    }

    pub fn get_row_start(&self, row: HighsInt) -> HighsInt {
        self.ARrange_[row as usize].0
    }

    pub fn get_row_end(&self, row: HighsInt) -> HighsInt {
        self.ARrange_[row as usize].1
    }

    pub fn get_ARindex(&self) -> &[HighsInt] {
        &self.ARindex_
    }

    pub fn get_ARvalue(&self) -> &[f64] {
        &self.ARvalue_
    }
}

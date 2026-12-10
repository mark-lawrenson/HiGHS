//! Port of `check/Avgas.cpp` and `check/Avgas.h`.
use highs::util::highs_int::HighsInt;

// TODO: use lp_data::h_const::kHighsInf once the api thread pushes HConst.
const kHighsInf: f64 = f64::INFINITY;

const dev_run: bool = false;

pub const avgas_num_col: HighsInt = 8;
pub const avgas_num_row: HighsInt = 10;

/// Utilities for tests with AVGAS
#[derive(Default)]
pub struct Avgas;

impl Avgas {
    pub fn add_row(
        &self,
        row: HighsInt,
        num_row: &mut HighsInt,
        num_row_nz: &mut HighsInt,
        rowLower: &mut Vec<f64>,
        rowUpper: &mut Vec<f64>,
        ARstart: &mut Vec<HighsInt>,
        ARindex: &mut Vec<HighsInt>,
        ARvalue: &mut Vec<f64>,
    ) {
        let mut lower = 0.0;
        let mut upper = 0.0;
        let mut index = Vec::new();
        let mut value = Vec::new();
        self.get_row(row, &mut lower, &mut upper, &mut index, &mut value);
        rowLower.push(lower);
        rowUpper.push(upper);
        let num_nz = index.len() as HighsInt;
        ARstart.push(*num_row_nz);
        assert!(ARstart.len() as HighsInt == *num_row + 1);
        for iEl in 0..num_nz as usize {
            ARvalue.push(value[iEl]);
            ARindex.push(index[iEl]);
        }
        *num_row += 1;
        *num_row_nz += num_nz;
    }

    pub fn get_row(
        &self,
        row: HighsInt,
        lower: &mut f64,
        upper: &mut f64,
        index: &mut Vec<HighsInt>,
        value: &mut Vec<f64>,
    ) {
        index.clear();
        value.clear();
        *upper = kHighsInf;
        let entries: &[(HighsInt, f64)] = match row {
            0 => {
                *lower = -1.0;
                &[(0, -1.0), (1, -1.0)]
            }
            1 => {
                *lower = -1.0;
                &[(2, -1.0), (3, -1.0)]
            }
            2 => {
                *lower = -1.0;
                &[(4, -1.0), (5, -1.0)]
            }
            3 => {
                *lower = -1.0;
                &[(6, -1.0), (7, -1.0)]
            }
            4 => {
                *lower = -2.0;
                &[(0, -1.0), (2, -1.0), (4, -1.0), (6, -1.0)]
            }
            5 => {
                *lower = -2.0;
                &[(1, -1.0), (3, -1.0), (5, -1.0), (7, -1.0)]
            }
            6 => {
                *lower = 0.0;
                &[(0, 2.0), (2, 1.0), (6, -1.0)]
            }
            7 => {
                *lower = 0.0;
                &[(0, 5.0), (2, 3.0), (4, -3.0), (6, -1.0)]
            }
            8 => {
                *lower = 0.0;
                &[(1, 1.0), (3, -1.0), (5, -3.0), (7, -5.0)]
            }
            9 => {
                *lower = 0.0;
                &[(1, 1.0), (5, -3.0), (7, -2.0)]
            }
            _ => {
                if dev_run {
                    println!("Avgas: row {} out of range", row);
                }
                &[]
            }
        };
        for &(i, v) in entries {
            index.push(i);
            value.push(v);
        }
    }

    pub fn add_col(
        &self,
        col: HighsInt,
        num_col: &mut HighsInt,
        num_col_nz: &mut HighsInt,
        colCost: &mut Vec<f64>,
        colLower: &mut Vec<f64>,
        colUpper: &mut Vec<f64>,
        Astart: &mut Vec<HighsInt>,
        Aindex: &mut Vec<HighsInt>,
        Avalue: &mut Vec<f64>,
    ) {
        let mut cost = 0.0;
        let mut lower = 0.0;
        let mut upper = 0.0;
        let mut index = Vec::new();
        let mut value = Vec::new();
        self.get_col(col, &mut cost, &mut lower, &mut upper, &mut index, &mut value);
        colCost.push(cost);
        colLower.push(lower);
        colUpper.push(upper);
        let num_nz = index.len() as HighsInt;
        Astart.push(*num_col_nz);
        assert!(Astart.len() as HighsInt == *num_col + 1);
        for iEl in 0..num_nz as usize {
            Avalue.push(value[iEl]);
            Aindex.push(index[iEl]);
        }
        *num_col += 1;
        *num_col_nz += num_nz;
    }

    pub fn get_col(
        &self,
        col: HighsInt,
        cost: &mut f64,
        lower: &mut f64,
        upper: &mut f64,
        index: &mut Vec<HighsInt>,
        value: &mut Vec<f64>,
    ) {
        index.clear();
        value.clear();
        *lower = 0.0;
        *upper = 1.0;
        let (c, entries): (f64, &[(HighsInt, f64)]) = match col {
            0 => (0.0, &[(0, -1.0), (4, -1.0), (6, 2.0), (7, 5.0)]),
            1 => (-2.0, &[(0, -1.0), (5, -1.0), (8, 1.0), (9, 1.0)]),
            2 => (-1.0, &[(1, -1.0), (4, -1.0), (6, 1.0), (7, 3.0)]),
            3 => (-3.0, &[(1, -1.0), (5, -1.0), (8, -1.0)]),
            4 => (-2.0, &[(2, -1.0), (4, -1.0), (7, -3.0)]),
            5 => (-4.0, &[(2, -1.0), (5, -1.0), (8, -3.0), (9, -3.0)]),
            6 => (-3.0, &[(3, -1.0), (4, -1.0), (6, -1.0), (7, -1.0)]),
            7 => (-5.0, &[(3, -1.0), (5, -1.0), (8, -5.0), (9, -2.0)]),
            _ => {
                if dev_run {
                    println!("Avgas: col {} out of range", col);
                }
                // The C++ leaves cost unassigned here.
                return;
            }
        };
        *cost = c;
        for &(i, v) in entries {
            index.push(i);
            value.push(v);
        }
    }
}

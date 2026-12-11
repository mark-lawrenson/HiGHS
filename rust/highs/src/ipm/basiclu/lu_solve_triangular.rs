//! Port of `highs/ipm/basiclu/lu_solve_triangular.c`.

use super::lu_def::*;

/// Solve a triangular system with the topologically ordered pattern
/// pattern_symb[0..nz_symb-1]. The solution overwrites lhs; its nonzero pattern
/// goes to pattern. Return its number of nonzeros; add the flop count to flops.
pub fn lu_solve_triangular(
    nz_symb: lu_int,
    pattern_symb: P<lu_int>,
    begin: P<lu_int>,
    end: P<lu_int>,
    index: P<lu_int>,
    value: P<f64>,
    pivot: P<f64>,
    droptol: f64,
    mut lhs: P<f64>,
    mut pattern: P<lu_int>,
    flops: &mut lu_int,
) -> lu_int {
    let mut nz: lu_int = 0;
    let mut flop_count: lu_int = 0;

    if !pivot.is_null() && !end.is_null() {
        for n in 0..nz_symb {
            let ipivot = pattern_symb[n];
            if lhs[ipivot] != 0.0 {
                lhs[ipivot] /= pivot[ipivot];
                let x = lhs[ipivot];
                flop_count += 1;
                for pos in begin[ipivot]..end[ipivot] {
                    let i = index[pos];
                    lhs[i] -= x * value[pos];
                    flop_count += 1;
                }
                if x.abs() > droptol {
                    pattern[nz] = ipivot;
                    nz += 1;
                } else {
                    lhs[ipivot] = 0.0;
                }
            }
        }
    } else if !pivot.is_null() {
        for n in 0..nz_symb {
            let ipivot = pattern_symb[n];
            if lhs[ipivot] != 0.0 {
                lhs[ipivot] /= pivot[ipivot];
                let x = lhs[ipivot];
                flop_count += 1;
                let mut pos = begin[ipivot];
                loop {
                    let i = index[pos];
                    if i < 0 {
                        break;
                    }
                    lhs[i] -= x * value[pos];
                    flop_count += 1;
                    pos += 1;
                }
                if x.abs() > droptol {
                    pattern[nz] = ipivot;
                    nz += 1;
                } else {
                    lhs[ipivot] = 0.0;
                }
            }
        }
    } else if !end.is_null() {
        for n in 0..nz_symb {
            let ipivot = pattern_symb[n];
            if lhs[ipivot] != 0.0 {
                let x = lhs[ipivot];
                for pos in begin[ipivot]..end[ipivot] {
                    let i = index[pos];
                    lhs[i] -= x * value[pos];
                    flop_count += 1;
                }
                if x.abs() > droptol {
                    pattern[nz] = ipivot;
                    nz += 1;
                } else {
                    lhs[ipivot] = 0.0;
                }
            }
        }
    } else {
        for n in 0..nz_symb {
            let ipivot = pattern_symb[n];
            if lhs[ipivot] != 0.0 {
                let x = lhs[ipivot];
                let mut pos = begin[ipivot];
                loop {
                    let i = index[pos];
                    if i < 0 {
                        break;
                    }
                    lhs[i] -= x * value[pos];
                    flop_count += 1;
                    pos += 1;
                }
                if x.abs() > droptol {
                    pattern[nz] = ipivot;
                    nz += 1;
                } else {
                    lhs[ipivot] = 0.0;
                }
            }
        }
    }
    *flops = flops.wrapping_add(flop_count);
    nz
}

//! Port of `highs/ipm/basiclu/lu_solve_triangular.c`.

use super::lu_def::*;

/// Solve a triangular system with the topologically ordered pattern
/// pattern_symb[0..nz_symb-1]. The solution overwrites lhs; its nonzero pattern
/// goes to pattern. Return its number of nonzeros; add the flop count to flops.
pub fn lu_solve_triangular(
    nz_symb: lu_int,
    pattern_symb: View<'_, lu_int>,
    begin: View<'_, lu_int>,
    end: View<'_, lu_int>,
    index: View<'_, lu_int>,
    value: View<'_, f64>,
    pivot: View<'_, f64>,
    droptol: f64,
    lhs: View<'_, f64>,
    pattern: View<'_, lu_int>,
    flops: &mut lu_int,
) -> lu_int {
    let mut nz: lu_int = 0;
    let mut flop_count: lu_int = 0;

    if !pivot.is_missing() && !end.is_missing() {
        for n in 0..nz_symb {
            let ipivot = pattern_symb.get(n);
            if lhs.get(ipivot) != 0.0 {
                lhs.set(ipivot, lhs.get(ipivot) / (pivot.get(ipivot)));
                let x = lhs.get(ipivot);
                flop_count += 1;
                for pos in begin.get(ipivot)..end.get(ipivot) {
                    let i = index.get(pos);
                    lhs.set(i, lhs.get(i) - (x * value.get(pos)));
                    flop_count += 1;
                }
                if x.abs() > droptol {
                    pattern.set(nz, ipivot);
                    nz += 1;
                } else {
                    lhs.set(ipivot, 0.0);
                }
            }
        }
    } else if !pivot.is_missing() {
        for n in 0..nz_symb {
            let ipivot = pattern_symb.get(n);
            if lhs.get(ipivot) != 0.0 {
                lhs.set(ipivot, lhs.get(ipivot) / (pivot.get(ipivot)));
                let x = lhs.get(ipivot);
                flop_count += 1;
                let mut pos = begin.get(ipivot);
                loop {
                    let i = index.get(pos);
                    if i < 0 {
                        break;
                    }
                    lhs.set(i, lhs.get(i) - (x * value.get(pos)));
                    flop_count += 1;
                    pos += 1;
                }
                if x.abs() > droptol {
                    pattern.set(nz, ipivot);
                    nz += 1;
                } else {
                    lhs.set(ipivot, 0.0);
                }
            }
        }
    } else if !end.is_missing() {
        for n in 0..nz_symb {
            let ipivot = pattern_symb.get(n);
            if lhs.get(ipivot) != 0.0 {
                let x = lhs.get(ipivot);
                for pos in begin.get(ipivot)..end.get(ipivot) {
                    let i = index.get(pos);
                    lhs.set(i, lhs.get(i) - (x * value.get(pos)));
                    flop_count += 1;
                }
                if x.abs() > droptol {
                    pattern.set(nz, ipivot);
                    nz += 1;
                } else {
                    lhs.set(ipivot, 0.0);
                }
            }
        }
    } else {
        for n in 0..nz_symb {
            let ipivot = pattern_symb.get(n);
            if lhs.get(ipivot) != 0.0 {
                let x = lhs.get(ipivot);
                let mut pos = begin.get(ipivot);
                loop {
                    let i = index.get(pos);
                    if i < 0 {
                        break;
                    }
                    lhs.set(i, lhs.get(i) - (x * value.get(pos)));
                    flop_count += 1;
                    pos += 1;
                }
                if x.abs() > droptol {
                    pattern.set(nz, ipivot);
                    nz += 1;
                } else {
                    lhs.set(ipivot, 0.0);
                }
            }
        }
    }
    *flops = flops.wrapping_add(flop_count);
    nz
}

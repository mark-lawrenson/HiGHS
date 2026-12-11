//! Port of `highs/ipm/basiclu/lu_solve_sparse.c`.

use super::lu_def::*;
use super::lu_internal::lu;
use super::lu_solve_symbolic::lu_solve_symbolic;
use super::lu_solve_triangular::lu_solve_triangular;

pub fn lu_solve_sparse(
    this: &mut lu,
    nrhs: lu_int,
    irhs: P<lu_int>,
    xrhs: P<f64>,
    p_nlhs: &mut lu_int,
    mut ilhs: P<lu_int>,
    mut xlhs: P<f64>,
    trans: u8,
) {
    let m = this.m;
    let nforrest = this.nforrest;
    let pivotlen = this.pivotlen;
    let nz_sparse = (this.sparse_thres * m as f64) as lu_int;
    let droptol = this.droptol;
    let p = this.p;
    let pmap = this.pmap;
    let qmap = this.qmap;
    let eta_row = this.eta_row;
    let pivotcol = this.pivotcol;
    let pivotrow = this.pivotrow;
    let Lbegin = this.Lbegin;
    let Ltbegin = this.Ltbegin;
    let Ltbegin_p = this.Ltbegin_p;
    let Ubegin = this.Ubegin;
    let Rbegin = this.Rbegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let col_pivot = this.col_pivot;
    let row_pivot = this.row_pivot;
    let Lindex = this.Lindex;
    let Lvalue = this.Lvalue;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;
    let mut marked = this.marked;

    let mut Lflops: lu_int = 0;
    let mut Uflops: lu_int = 0;
    let mut Rflops: lu_int = 0;

    let pattern_symb = this.iwork1;
    let mut pattern = this.iwork1.add(m);
    let mut work = this.work0;
    let pstack: P<lu_int> = this.work1.cast::<lu_int>();

    if trans == b't' || trans == b'T' {
        // Solve with U'. The result is in pattern[0..nz-1].
        this.marker += 1;
        let mut M = this.marker;
        let mut top = lu_solve_symbolic(m, Wbegin, Wend, Windex, nrhs, irhs, pattern_symb, pstack, marked, M);
        let mut nz_symb = m - top;

        for n in 0..nrhs {
            work[irhs[n]] = xrhs[n];
        }
        let mut nz = lu_solve_triangular(
            nz_symb, pattern_symb.add(top), Wbegin, Wend, Windex, Wvalue, col_pivot, droptol, work, pattern,
            &mut Uflops,
        );

        // Permute solution into xlhs. Map pattern from column indices to row
        // indices.
        this.marker += 1;
        M = this.marker;
        for n in 0..nz {
            let j = pattern[n];
            let i = pmap[j];
            pattern[n] = i;
            xlhs[i] = work[j];
            work[j] = 0.0;
            marked[i] = M;
        }

        // Solve with update etas in reverse order.
        for t in (0..nforrest).rev() {
            let ipivot = eta_row[t];
            if xlhs[ipivot] != 0.0 {
                let x = xlhs[ipivot];
                for pos in Rbegin[t]..Rbegin[t + 1] {
                    let i = Lindex[pos];
                    if marked[i] != M {
                        marked[i] = M;
                        pattern[nz] = i;
                        nz += 1;
                    }
                    xlhs[i] -= x * Lvalue[pos];
                    Rflops += 1;
                }
            }
        }

        if nz <= nz_sparse {
            // Sparse triangular solve with L'.
            this.marker += 1;
            M = this.marker;
            top = lu_solve_symbolic(m, Ltbegin, P::null(), Lindex, nz, pattern, pattern_symb, pstack, marked, M);
            nz_symb = m - top;
            nz = lu_solve_triangular(
                nz_symb, pattern_symb.add(top), Ltbegin, P::null(), Lindex, Lvalue, P::null(), droptol, xlhs, ilhs,
                &mut Lflops,
            );
            *p_nlhs = nz;
        } else {
            // Sequential triangular solve with L'.
            nz = 0;
            for k in (0..m).rev() {
                let ipivot = p[k];
                if xlhs[ipivot] != 0.0 {
                    let x = xlhs[ipivot];
                    let mut pos = Ltbegin_p[k];
                    loop {
                        let i = Lindex[pos];
                        if i < 0 {
                            break;
                        }
                        xlhs[i] -= x * Lvalue[pos];
                        Lflops += 1;
                        pos += 1;
                    }
                    if x.abs() > droptol {
                        ilhs[nz] = ipivot;
                        nz += 1;
                    } else {
                        xlhs[ipivot] = 0.0;
                    }
                }
            }
            *p_nlhs = nz;
        }
    } else {
        // Solve with L. The result is in pattern[0..nz-1].
        this.marker += 1;
        let mut M = this.marker;
        let mut top = lu_solve_symbolic(m, Lbegin, P::null(), Lindex, nrhs, irhs, pattern_symb, pstack, marked, M);
        let mut nz_symb = m - top;

        for n in 0..nrhs {
            work[irhs[n]] = xrhs[n];
        }
        let mut nz = lu_solve_triangular(
            nz_symb, pattern_symb.add(top), Lbegin, P::null(), Lindex, Lvalue, P::null(), droptol, work, pattern,
            &mut Lflops,
        );

        // unmark cancellation
        if nz < nz_symb {
            let mut t = top;
            let mut n = 0;
            while n < nz {
                let i = pattern_symb[t];
                if i == pattern[n] {
                    n += 1;
                } else {
                    marked[i] -= 1;
                }
                t += 1;
            }
            while t < m {
                marked[pattern_symb[t]] -= 1;
                t += 1;
            }
        }

        // Solve with update etas.
        let mut pos = Rbegin[0];
        for t in 0..nforrest {
            let ipivot = eta_row[t];
            let mut x = 0.0;
            while pos < Rbegin[t + 1] {
                x += work[Lindex[pos]] * Lvalue[pos];
                pos += 1;
            }
            work[ipivot] -= x;
            if x != 0.0 && marked[ipivot] != M {
                marked[ipivot] = M;
                pattern[nz] = ipivot;
                nz += 1;
            }
        }
        Rflops += Rbegin[nforrest] - Rbegin[0];

        if nz <= nz_sparse {
            // Sparse triangular solve with U.
            this.marker += 1;
            M = this.marker;
            top = lu_solve_symbolic(m, Ubegin, P::null(), Uindex, nz, pattern, pattern_symb, pstack, marked, M);
            nz_symb = m - top;
            nz = lu_solve_triangular(
                nz_symb, pattern_symb.add(top), Ubegin, P::null(), Uindex, Uvalue, row_pivot, droptol, work, ilhs,
                &mut Uflops,
            );

            // Permute solution into xlhs. Map pattern from row indices to
            // column indices.
            for n in 0..nz {
                let i = ilhs[n];
                let j = qmap[i];
                ilhs[n] = j;
                xlhs[j] = work[i];
                work[i] = 0.0;
            }
        } else {
            // Sequential triangular solve with U.
            nz = 0;
            for k in (0..pivotlen).rev() {
                let ipivot = pivotrow[k];
                let jpivot = pivotcol[k];
                if work[ipivot] != 0.0 {
                    let x = work[ipivot] / row_pivot[ipivot];
                    work[ipivot] = 0.0;
                    let mut pos = Ubegin[ipivot];
                    loop {
                        let i = Uindex[pos];
                        if i < 0 {
                            break;
                        }
                        work[i] -= x * Uvalue[pos];
                        Uflops += 1;
                        pos += 1;
                    }
                    if x.abs() > droptol {
                        ilhs[nz] = jpivot;
                        nz += 1;
                        xlhs[jpivot] = x;
                    }
                }
            }
        }
        *p_nlhs = nz;
    }
    this.Lflops += Lflops as f64;
    this.Uflops += Uflops as f64;
    this.Rflops += Rflops as f64;
    this.update_cost_numer += Rflops as f64;
}

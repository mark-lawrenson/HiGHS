//! Port of `highs/ipm/basiclu/lu_solve_for_update.c`.
//!
//! trans 'N': ftran with the column entering the basis; store the spike in U.
//! trans 'T': btran with a unit vector for the leaving column; store the row
//! eta in R. Optionally return the solution.

use super::basiclu::*;
use super::lu_def::*;
use super::lu_internal::lu;
use super::lu_solve_symbolic::lu_solve_symbolic;
use super::lu_solve_triangular::lu_solve_triangular;

/// `p_nlhs` is None when the caller wants no solution (the C passes NULL).
pub fn lu_solve_for_update(
    this: &mut lu,
    nrhs: lu_int,
    irhs: P<lu_int>,
    xrhs: P<f64>,
    p_nlhs: Option<&mut lu_int>,
    mut ilhs: P<lu_int>,
    mut xlhs: P<f64>,
    trans: u8,
) -> lu_int {
    let m = this.m;
    let nforrest = this.nforrest;
    let pivotlen = this.pivotlen;
    let nz_sparse = (this.sparse_thres * m as f64) as lu_int;
    let droptol = this.droptol;
    let p = this.p;
    let pmap = this.pmap;
    let qmap = this.qmap;
    let mut eta_row = this.eta_row;
    let pivotcol = this.pivotcol;
    let pivotrow = this.pivotrow;
    let Lbegin = this.Lbegin;
    let Ltbegin = this.Ltbegin;
    let Ltbegin_p = this.Ltbegin_p;
    let Ubegin = this.Ubegin;
    let mut Rbegin = this.Rbegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let col_pivot = this.col_pivot;
    let row_pivot = this.row_pivot;
    let mut Lindex = this.Lindex;
    let mut Lvalue = this.Lvalue;
    let mut Uindex = this.Uindex;
    let mut Uvalue = this.Uvalue;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;
    let mut marked = this.marked;

    let want_solution = p_nlhs.is_some() && !ilhs.is_null() && !xlhs.is_null();
    let mut Lflops: lu_int = 0;
    let mut Uflops: lu_int = 0;
    let mut Rflops: lu_int = 0;

    let mut pattern_symb = this.iwork1;
    let mut pattern = this.iwork1.add(m);
    let mut work = this.work0;
    let pstack: P<lu_int> = this.work1.cast::<lu_int>();

    'done: {
        if trans == b't' || trans == b'T' {
            // Find the pattern of the row eta, i.e. of U'\e_jpivot without its
            // diagonal entry.
            let jpivot = irhs[0];
            let mut ipivot = pmap[jpivot];
            let jbegin = Wbegin[jpivot];
            let jend = Wend[jpivot];
            this.marker += 1;
            let mut M = this.marker;
            let mut top = lu_solve_symbolic(
                m, Wbegin, Wend, Windex, jend - jbegin, Windex.add(jbegin), pattern_symb, pstack, marked, M,
            );
            let mut nz_symb = m - top;

            // reallocate if not enough memory in Li, Lx (where we store R)
            let room = this.Lmem - Rbegin[nforrest];
            if room < nz_symb {
                this.addmemL = nz_symb - room;
                return BASICLU_REALLOCATE;
            }

            // Solve with U'.
            for pos in jbegin..jend {
                work[Windex[pos]] = Wvalue[pos];
            }
            lu_solve_triangular(
                nz_symb, pattern_symb.add(top), Wbegin, Wend, Windex, Wvalue, col_pivot, 0.0, work, pattern,
                &mut Uflops,
            );

            // Store R. Permute to row indices.
            let mut put = Rbegin[nforrest];
            for t in top..m {
                let j = pattern_symb[t];
                let i = pmap[j];
                Lindex[put] = i;
                Lvalue[put] = work[j];
                put += 1;
                work[j] = 0.0;
            }
            Rbegin[nforrest + 1] = put;
            eta_row[nforrest] = ipivot;
            this.btran_for_update = jpivot;

            if !want_solution {
                break 'done;
            }
            let p_nlhs = p_nlhs.unwrap();

            // Compute the solution: start with the scaled unit vector and the
            // row eta, then solve with the update etas and L'.
            this.marker += 1;
            M = this.marker;
            pattern[0] = ipivot;
            marked[ipivot] = M;
            let pivot = col_pivot[jpivot];
            xlhs[ipivot] = 1.0 / pivot;

            let xdrop = droptol * pivot.abs();
            let mut nz: lu_int = 1;
            for pos in Rbegin[nforrest]..Rbegin[nforrest + 1] {
                if Lvalue[pos].abs() > xdrop {
                    let i = Lindex[pos];
                    pattern[nz] = i;
                    nz += 1;
                    marked[i] = M;
                    xlhs[i] = -Lvalue[pos] / pivot;
                }
            }

            // Solve with update etas in reverse order.
            for t in (0..nforrest).rev() {
                ipivot = eta_row[t];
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
                    nz_symb, pattern_symb.add(top), Ltbegin, P::null(), Lindex, Lvalue, P::null(), droptol, xlhs,
                    ilhs, &mut Lflops,
                );
                *p_nlhs = nz;
            } else {
                // Sequential triangular solve with L'.
                nz = 0;
                for k in (0..m).rev() {
                    ipivot = p[k];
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
            let mut top =
                lu_solve_symbolic(m, Lbegin, P::null(), Lindex, nrhs, irhs, pattern_symb, pstack, marked, M);
            let mut nz_symb = m - top;

            for n in 0..nrhs {
                work[irhs[n]] = xrhs[n];
            }
            let mut nz = lu_solve_triangular(
                nz_symb, pattern_symb.add(top), Lbegin, P::null(), Lindex, Lvalue, P::null(), droptol, work,
                pattern, &mut Lflops,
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

            // reallocate if not enough memory in U
            let room = this.Umem - Ubegin[m];
            let need = nz + 1;
            if room < need {
                for n in 0..nz {
                    work[pattern[n]] = 0.0;
                }
                this.addmemU = need - room;
                return BASICLU_REALLOCATE;
            }

            // Store spike in U.
            let mut put = Ubegin[m];
            for n in 0..nz {
                let i = pattern[n];
                Uindex[put] = i;
                Uvalue[put] = work[i];
                put += 1;
                if !want_solution {
                    work[i] = 0.0;
                }
            }
            Uindex[put] = -1; // terminate column
            this.ftran_for_update = 0;

            if !want_solution {
                break 'done;
            }
            let p_nlhs = p_nlhs.unwrap();

            if nz <= nz_sparse {
                // Sparse triangular solve with U.
                this.marker += 1;
                M = this.marker;
                top = lu_solve_symbolic(m, Ubegin, P::null(), Uindex, nz, pattern, pattern_symb, pstack, marked, M);
                nz_symb = m - top;
                nz = lu_solve_triangular(
                    nz_symb, pattern_symb.add(top), Ubegin, P::null(), Uindex, Uvalue, row_pivot, droptol, work,
                    ilhs, &mut Uflops,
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
    }

    let _ = &mut pattern_symb;
    this.Lflops += Lflops as f64;
    this.Uflops += Uflops as f64;
    this.Rflops += Rflops as f64;
    this.update_cost_numer += Rflops as f64;
    BASICLU_OK
}

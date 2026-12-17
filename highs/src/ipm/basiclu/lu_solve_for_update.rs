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
    irhs: View<'_, lu_int>,
    xrhs: View<'_, f64>,
    p_nlhs: Option<&mut lu_int>,
    ilhs: View<'_, lu_int>,
    xlhs: View<'_, f64>,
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
    let marked = this.marked;

    let want_solution = p_nlhs.is_some() && !ilhs.is_missing() && !xlhs.is_missing();
    let mut Lflops: lu_int = 0;
    let mut Uflops: lu_int = 0;
    let mut Rflops: lu_int = 0;

    let pattern_symb = this.iwork1;
    let pattern = this.iwork1.tail(m);
    let work = this.work0;
    let mut stack = vec![0; m as usize];
    let pstack = View::of(&mut stack);

    'done: {
        if trans == b't' || trans == b'T' {
            // Find the pattern of the row eta, i.e. of U'\e_jpivot without its
            // diagonal entry.
            let jpivot = irhs.get(0);
            let mut ipivot = pmap.get(jpivot);
            let jbegin = Wbegin.get(jpivot);
            let jend = Wend.get(jpivot);
            this.marker += 1;
            let mut M = this.marker;
            let mut top = lu_solve_symbolic(
                m, Wbegin, Wend, Windex, jend - jbegin, Windex.tail(jbegin), pattern_symb, pstack, marked, M,
            );
            let mut nz_symb = m - top;

            // reallocate if not enough memory in Li, Lx (where we store R)
            let room = this.Lmem - Rbegin.get(nforrest);
            if room < nz_symb {
                this.addmemL = nz_symb - room;
                return BASICLU_REALLOCATE;
            }

            // Solve with U'.
            for pos in jbegin..jend {
                work.set(Windex.get(pos), Wvalue.get(pos));
            }
            lu_solve_triangular(
                nz_symb, pattern_symb.tail(top), Wbegin, Wend, Windex, Wvalue, col_pivot, 0.0, work, pattern,
                &mut Uflops,
            );

            // Store R. Permute to row indices.
            let mut put = Rbegin.get(nforrest);
            for t in top..m {
                let j = pattern_symb.get(t);
                let i = pmap.get(j);
                Lindex.set(put, i);
                Lvalue.set(put, work.get(j));
                put += 1;
                work.set(j, 0.0);
            }
            Rbegin.set(nforrest + 1, put);
            eta_row.set(nforrest, ipivot);
            this.btran_for_update = jpivot;

            if !want_solution {
                break 'done;
            }
            let p_nlhs = p_nlhs.unwrap();

            // Compute the solution: start with the scaled unit vector and the
            // row eta, then solve with the update etas and L'.
            this.marker += 1;
            M = this.marker;
            pattern.set(0, ipivot);
            marked.set(ipivot, M);
            let pivot = col_pivot.get(jpivot);
            xlhs.set(ipivot, 1.0 / pivot);

            let xdrop = droptol * pivot.abs();
            let mut nz: lu_int = 1;
            for pos in Rbegin.get(nforrest)..Rbegin.get(nforrest + 1) {
                if Lvalue.get(pos).abs() > xdrop {
                    let i = Lindex.get(pos);
                    pattern.set(nz, i);
                    nz += 1;
                    marked.set(i, M);
                    xlhs.set(i, -Lvalue.get(pos) / pivot);
                }
            }

            // Solve with update etas in reverse order.
            for t in (0..nforrest).rev() {
                ipivot = eta_row.get(t);
                if xlhs.get(ipivot) != 0.0 {
                    let x = xlhs.get(ipivot);
                    for pos in Rbegin.get(t)..Rbegin.get(t + 1) {
                        let i = Lindex.get(pos);
                        if marked.get(i) != M {
                            marked.set(i, M);
                            pattern.set(nz, i);
                            nz += 1;
                        }
                        xlhs.set(i, xlhs.get(i) - (x * Lvalue.get(pos)));
                        Rflops += 1;
                    }
                }
            }

            if nz <= nz_sparse {
                // Sparse triangular solve with L'.
                this.marker += 1;
                M = this.marker;
                top = lu_solve_symbolic(m, Ltbegin, View::Missing, Lindex, nz, pattern, pattern_symb, pstack, marked, M);
                nz_symb = m - top;
                nz = lu_solve_triangular(
                    nz_symb, pattern_symb.tail(top), Ltbegin, View::Missing, Lindex, Lvalue, View::Missing, droptol, xlhs,
                    ilhs, &mut Lflops,
                );
                *p_nlhs = nz;
            } else {
                // Sequential triangular solve with L'.
                nz = 0;
                for k in (0..m).rev() {
                    ipivot = p.get(k);
                    if xlhs.get(ipivot) != 0.0 {
                        let x = xlhs.get(ipivot);
                        let mut pos = Ltbegin_p.get(k);
                        loop {
                            let i = Lindex.get(pos);
                            if i < 0 {
                                break;
                            }
                            xlhs.set(i, xlhs.get(i) - (x * Lvalue.get(pos)));
                            Lflops += 1;
                            pos += 1;
                        }
                        if x.abs() > droptol {
                            ilhs.set(nz, ipivot);
                            nz += 1;
                        } else {
                            xlhs.set(ipivot, 0.0);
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
                lu_solve_symbolic(m, Lbegin, View::Missing, Lindex, nrhs, irhs, pattern_symb, pstack, marked, M);
            let mut nz_symb = m - top;

            for n in 0..nrhs {
                work.set(irhs.get(n), xrhs.get(n));
            }
            let mut nz = lu_solve_triangular(
                nz_symb, pattern_symb.tail(top), Lbegin, View::Missing, Lindex, Lvalue, View::Missing, droptol, work,
                pattern, &mut Lflops,
            );

            // unmark cancellation
            if nz < nz_symb {
                let mut t = top;
                let mut n = 0;
                while n < nz {
                    let i = pattern_symb.get(t);
                    if i == pattern.get(n) {
                        n += 1;
                    } else {
                        marked.set(i, marked.get(i) - 1);
                    }
                    t += 1;
                }
                while t < m {
                    marked.set(pattern_symb.get(t), marked.get(pattern_symb.get(t)) - 1);
                    t += 1;
                }
            }

            // Solve with update etas.
            let mut pos = Rbegin.get(0);
            for t in 0..nforrest {
                let ipivot = eta_row.get(t);
                let mut x = 0.0;
                while pos < Rbegin.get(t + 1) {
                    x += work.get(Lindex.get(pos)) * Lvalue.get(pos);
                    pos += 1;
                }
                work.set(ipivot, work.get(ipivot) - (x));
                if x != 0.0 && marked.get(ipivot) != M {
                    marked.set(ipivot, M);
                    pattern.set(nz, ipivot);
                    nz += 1;
                }
            }
            Rflops += Rbegin.get(nforrest) - Rbegin.get(0);

            // reallocate if not enough memory in U
            let room = this.Umem - Ubegin.get(m);
            let need = nz + 1;
            if room < need {
                for n in 0..nz {
                    work.set(pattern.get(n), 0.0);
                }
                this.addmemU = need - room;
                return BASICLU_REALLOCATE;
            }

            // Store spike in U.
            let mut put = Ubegin.get(m);
            for n in 0..nz {
                let i = pattern.get(n);
                Uindex.set(put, i);
                Uvalue.set(put, work.get(i));
                put += 1;
                if !want_solution {
                    work.set(i, 0.0);
                }
            }
            Uindex.set(put, -1); // terminate column
            this.ftran_for_update = 0;

            if !want_solution {
                break 'done;
            }
            let p_nlhs = p_nlhs.unwrap();

            if nz <= nz_sparse {
                // Sparse triangular solve with U.
                this.marker += 1;
                M = this.marker;
                top = lu_solve_symbolic(m, Ubegin, View::Missing, Uindex, nz, pattern, pattern_symb, pstack, marked, M);
                nz_symb = m - top;
                nz = lu_solve_triangular(
                    nz_symb, pattern_symb.tail(top), Ubegin, View::Missing, Uindex, Uvalue, row_pivot, droptol, work,
                    ilhs, &mut Uflops,
                );

                // Permute solution into xlhs. Map pattern from row indices to
                // column indices.
                for n in 0..nz {
                    let i = ilhs.get(n);
                    let j = qmap.get(i);
                    ilhs.set(n, j);
                    xlhs.set(j, work.get(i));
                    work.set(i, 0.0);
                }
            } else {
                // Sequential triangular solve with U.
                nz = 0;
                for k in (0..pivotlen).rev() {
                    let ipivot = pivotrow.get(k);
                    let jpivot = pivotcol.get(k);
                    if work.get(ipivot) != 0.0 {
                        let x = work.get(ipivot) / row_pivot.get(ipivot);
                        work.set(ipivot, 0.0);
                        let mut pos = Ubegin.get(ipivot);
                        loop {
                            let i = Uindex.get(pos);
                            if i < 0 {
                                break;
                            }
                            work.set(i, work.get(i) - (x * Uvalue.get(pos)));
                            Uflops += 1;
                            pos += 1;
                        }
                        if x.abs() > droptol {
                            ilhs.set(nz, jpivot);
                            nz += 1;
                            xlhs.set(jpivot, x);
                        }
                    }
                }
            }
            *p_nlhs = nz;
        }
    }

    this.Lflops += Lflops as f64;
    this.Uflops += Uflops as f64;
    this.Rflops += Rflops as f64;
    this.update_cost_numer += Rflops as f64;
    BASICLU_OK
}

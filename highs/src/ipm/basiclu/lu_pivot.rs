//! Port of `highs/ipm/basiclu/lu_pivot.c`: eliminate the pivot element
//! (pivot_row, pivot_col) from the active submatrix.

use super::basiclu::*;
use super::lu_def::*;
use super::lu_file::*;
use super::lu_internal::*;
use super::lu_list::*;

const MAXROW_SMALL: lu_int = 64;

pub fn lu_pivot(this: &mut lu) -> lu_int {
    let m = this.m;
    let rank = this.rank;
    let Lmem = this.Lmem;
    let Umem = this.Umem;
    let pivot_col = this.pivot_col;
    let pivot_row = this.pivot_row;
    let colmax = this.col_pivot;
    let Lbegin_p = this.Lbegin_p;
    let Ubegin = this.Ubegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Uindex = this.Uindex;
    let nz_col = Wend.get(pivot_col) - Wbegin.get(pivot_col);
    let nz_row = Wend.get(m + pivot_row) - Wbegin.get(m + pivot_row);

    let mut status = BASICLU_OK;

    debug_assert!(nz_row >= 1);
    debug_assert!(nz_col >= 1);

    // Check if L and U have enough memory to store the pivot col and row.
    let mut room = Lmem - Lbegin_p.get(rank);
    let mut need = nz_col; // # off-diagonals in pivot col + end marker (-1)
    if room < need {
        this.addmemL = need - room;
        status = BASICLU_REALLOCATE;
    }
    room = Umem - Ubegin.get(rank);
    need = nz_row - 1; // # off-diagonals in pivot row
    if room < need {
        this.addmemU = need - room;
        status = BASICLU_REALLOCATE;
    }
    if status != BASICLU_OK {
        return status;
    }

    // Branch out to implementation of pivot operation.
    if nz_row == 1 {
        status = lu_pivot_singleton_row(this);
    } else if nz_col == 1 {
        status = lu_pivot_singleton_col(this);
    } else if nz_col == 2 {
        status = lu_pivot_doubleton_col(this);
    } else if nz_col - 1 <= MAXROW_SMALL {
        status = lu_pivot_small(this);
    } else {
        status = lu_pivot_any(this);
    }

    // Remove all entries in columns whose maximum entry has dropped below
    // absolute pivot tolerance.
    if status == BASICLU_OK {
        for pos in Ubegin.get(rank)..Ubegin.get(rank + 1) {
            let j = Uindex.get(pos);
            debug_assert!(j != pivot_col);
            if colmax.get(j) == 0.0 || colmax.get(j) < this.abstol {
                lu_remove_col(this, j);
            }
        }
    }

    this.factor_flops += (nz_col - 1) * (nz_row - 1);
    status
}

fn lu_pivot_any(this: &mut lu) -> lu_int {
    let m = this.m;
    let rank = this.rank;
    let droptol = this.droptol;
    let pad = this.pad;
    let stretch = this.stretch;
    let pivot_col = this.pivot_col;
    let pivot_row = this.pivot_row;
    let colcount_flink = this.colcount_flink;
    let colcount_blink = this.colcount_blink;
    let rowcount_flink = this.rowcount_flink;
    let rowcount_blink = this.rowcount_blink;
    let colmax = this.col_pivot;
    let Lbegin_p = this.Lbegin_p;
    let Ubegin = this.Ubegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Wflink = this.Wflink;
    let Wblink = this.Wblink;
    let Lindex = this.Lindex;
    let Lvalue = this.Lvalue;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;
    let marked = this.iwork0;
    let work = this.work0;

    let mut cbeg = Wbegin.get(pivot_col); // changed by file compression
    let mut cend = Wend.get(pivot_col);
    let mut rbeg = Wbegin.get(m + pivot_row);
    let mut rend = Wend.get(m + pivot_row);
    let cnz1 = cend - cbeg - 1; // nz in pivot column except pivot
    let rnz1 = rend - rbeg - 1; // nz in pivot row except pivot

    // Check if room is available in W. Columns can grow by at most rnz1 and
    // rows by at most cnz1 elements.
    let mut grow: lu_int = 0;
    let mut where_: lu_int = -1;
    for pos in cbeg..cend {
        let i = Windex.get(pos);
        if i == pivot_row {
            where_ = pos;
        } else {
            let nz = Wend.get(m + i) - Wbegin.get(m + i);
            grow = add_f(grow, (nz + rnz1) as f64 + stretch * (nz + rnz1) as f64 + pad as f64);
        }
    }
    debug_assert!(where_ >= 0);
    lu_iswap(Windex, cbeg, where_);
    lu_fswap(Wvalue, cbeg, where_);
    let pivot = Wvalue.get(cbeg);
    debug_assert!(pivot != 0.0);
    where_ = -1;
    for rpos in rbeg..rend {
        let j = Windex.get(rpos);
        if j == pivot_col {
            where_ = rpos;
        } else {
            let nz = Wend.get(j) - Wbegin.get(j);
            grow = add_f(grow, (nz + cnz1) as f64 + stretch * (nz + cnz1) as f64 + pad as f64);
        }
    }
    debug_assert!(where_ >= 0);
    lu_iswap(Windex, rbeg, where_);
    let mut room = Wend.get(2 * m) - Wbegin.get(2 * m);
    if grow > room {
        lu_file_compress(2 * m, Wbegin, Wend, Wflink, Windex, Wvalue, stretch, pad);
        cbeg = Wbegin.get(pivot_col);
        cend = Wend.get(pivot_col);
        rbeg = Wbegin.get(m + pivot_row);
        rend = Wend.get(m + pivot_row);
        room = Wend.get(2 * m) - Wbegin.get(2 * m);
        this.ngarbage += 1;
    }
    if grow > room {
        this.addmemW = grow - room;
        return BASICLU_REALLOCATE;
    }

    // get pointer to U
    let mut Uput = Ubegin.get(rank);
    debug_assert!(Uput >= 0);
    debug_assert!(Uput < this.Umem);

    // Column file update: mark pivot column rows, then process each column
    // of the pivot row.
    let mut position: lu_int = 1;
    for pos in cbeg + 1..cend {
        let i = Windex.get(pos);
        marked.set(i, position);
        position += 1;
    }
    let wi = Windex.tail(cbeg);
    let wx = Wvalue.tail(cbeg);
    for rpos in rbeg + 1..rend {
        let j = Windex.get(rpos);
        debug_assert!(j != pivot_col);
        let mut cmx: f64 = 0.0;

        // Compress column j: unmarked entries are moved to the front, the
        // marked ones are scattered into work.
        where_ = -1;
        let pos1 = Wbegin.get(j);
        let mut put = pos1;
        for pos in pos1..Wend.get(j) {
            let i = Windex.get(pos);
            let position = marked.get(i);
            if position > 0 {
                debug_assert!(i != pivot_row);
                work.set(position, Wvalue.get(pos));
            } else {
                debug_assert!(position == 0);
                if i == pivot_row {
                    where_ = put;
                } else {
                    let x = Wvalue.get(pos).abs();
                    if x > cmx {
                        cmx = x;
                    }
                }
                Windex.set(put, Windex.get(pos));
                Wvalue.set(put, Wvalue.get(pos));
                put += 1;
            }
        }
        debug_assert!(where_ >= 0);
        Wend.set(j, put);
        lu_iswap(Windex, pos1, where_);
        lu_fswap(Wvalue, pos1, where_);
        let xrj = Wvalue.get(pos1); // pivot row entry

        // Reappend column if no room for update.
        let mut room = Wbegin.get(Wflink.get(j)) - put;
        if room < cnz1 {
            let nz = Wend.get(j) - Wbegin.get(j);
            room = (cnz1 as f64 + stretch * (nz + cnz1) as f64 + pad as f64) as lu_int;
            lu_file_reappend(j, 2 * m, Wbegin, Wend, Wflink, Wblink, Windex, Wvalue, room);
            put = Wend.get(j);
            debug_assert!(Wbegin.get(Wflink.get(j)) - put == room);
            this.nexpand += 1;
        }

        // Compute update in workspace and append to column.
        let a = xrj / pivot;
        for pos in 1..=cnz1 {
            work.set(pos, work.get(pos) - (a * wx.get(pos)));
        }
        for pos in 1..=cnz1 {
            Windex.set(put, wi.get(pos));
            Wvalue.set(put, work.get(pos));
            put += 1;
            let x = work.get(pos).abs();
            if x > cmx {
                cmx = x;
            }
            work.set(pos, 0.0);
        }
        Wend.set(j, put);

        // Write pivot row entry to U and remove from file.
        if xrj.abs() > droptol {
            debug_assert!(Uput < this.Umem);
            Uindex.set(Uput, j);
            Uvalue.set(Uput, xrj);
            Uput += 1;
        }
        debug_assert!(Windex.get(Wbegin.get(j)) == pivot_row);
        Wbegin.set(j, Wbegin.get(j) + 1);

        // Move column to new list and update min_colnz.
        let nz = Wend.get(j) - Wbegin.get(j);
        lu_list_move(j, nz, colcount_flink, colcount_blink, m, Some(&mut this.min_colnz));

        colmax.set(j, cmx);
    }
    for pos in cbeg + 1..cend {
        marked.set(Windex.get(pos), 0);
    }

    // Row file update.
    for rpos in rbeg..rend {
        marked.set(Windex.get(rpos), 1);
    }
    debug_assert!(marked.get(pivot_col) == 1);

    for pos in cbeg + 1..cend {
        let i = Windex.get(pos);
        debug_assert!(i != pivot_row);

        // Compress row i: remove entries in columns of the pivot row.
        let mut found = false;
        let mut put = Wbegin.get(m + i);
        for rpos in Wbegin.get(m + i)..Wend.get(m + i) {
            let j = Windex.get(rpos);
            if j == pivot_col {
                found = true;
            }
            if marked.get(j) == 0 {
                Windex.set(put, j);
                put += 1;
            }
        }
        debug_assert!(found);
        let _ = found;
        Wend.set(m + i, put);

        // Reappend row if no room for update. Append pattern of pivot row.
        let mut room = Wbegin.get(Wflink.get(m + i)) - put;
        if room < rnz1 {
            let nz = Wend.get(m + i) - Wbegin.get(m + i);
            room = (rnz1 as f64 + stretch * (nz + rnz1) as f64 + pad as f64) as lu_int;
            lu_file_reappend(m + i, 2 * m, Wbegin, Wend, Wflink, Wblink, Windex, Wvalue, room);
            put = Wend.get(m + i);
            debug_assert!(Wbegin.get(Wflink.get(m + i)) - put == room);
            this.nexpand += 1;
        }
        for rpos in rbeg + 1..rend {
            Windex.set(put, Windex.get(rpos));
            put += 1;
        }
        Wend.set(m + i, put);

        // Move to new list. The row must be reinserted even if nz are unchanged
        // since it might have been taken out by Markowitz search.
        let nz = Wend.get(m + i) - Wbegin.get(m + i);
        lu_list_move(i, nz, rowcount_flink, rowcount_blink, m, Some(&mut this.min_rownz));
    }
    for rpos in rbeg..rend {
        marked.set(Windex.get(rpos), 0);
    }

    // Store column in L.
    let mut put = Lbegin_p.get(rank);
    for pos in cbeg + 1..cend {
        let x = Wvalue.get(pos) / pivot;
        if x.abs() > droptol {
            Lindex.set(put, Windex.get(pos));
            Lvalue.set(put, x);
            put += 1;
        }
    }
    Lindex.set(put, -1); // terminate column
    put += 1;
    Lbegin_p.set(rank + 1, put);
    Ubegin.set(rank + 1, Uput);

    // Cleanup: store pivot element in colmax; set pivot column and row empty.
    colmax.set(pivot_col, pivot);
    Wend.set(pivot_col, cbeg);
    Wend.set(m + pivot_row, rbeg);
    lu_list_remove(colcount_flink, colcount_blink, pivot_col);
    lu_list_remove(rowcount_flink, rowcount_blink, pivot_row);

    BASICLU_OK
}

fn lu_pivot_small(this: &mut lu) -> lu_int {
    let m = this.m;
    let rank = this.rank;
    let droptol = this.droptol;
    let pad = this.pad;
    let stretch = this.stretch;
    let pivot_col = this.pivot_col;
    let pivot_row = this.pivot_row;
    let colcount_flink = this.colcount_flink;
    let colcount_blink = this.colcount_blink;
    let rowcount_flink = this.rowcount_flink;
    let rowcount_blink = this.rowcount_blink;
    let colmax = this.col_pivot;
    let Lbegin_p = this.Lbegin_p;
    let Ubegin = this.Ubegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Wflink = this.Wflink;
    let Wblink = this.Wblink;
    let Lindex = this.Lindex;
    let Lvalue = this.Lvalue;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;
    let marked = this.iwork0;
    let work = this.work0;

    let mut cbeg = Wbegin.get(pivot_col);
    let mut cend = Wend.get(pivot_col);
    let mut rbeg = Wbegin.get(m + pivot_row);
    let mut rend = Wend.get(m + pivot_row);
    let cnz1 = cend - cbeg - 1;
    let rnz1 = rend - rbeg - 1;

    debug_assert!(cnz1 <= MAXROW_SMALL);

    let mut grow: lu_int = 0;
    let mut where_: lu_int = -1;
    for pos in cbeg..cend {
        let i = Windex.get(pos);
        if i == pivot_row {
            where_ = pos;
        } else {
            let nz = Wend.get(m + i) - Wbegin.get(m + i);
            grow = add_f(grow, (nz + rnz1) as f64 + stretch * (nz + rnz1) as f64 + pad as f64);
        }
    }
    debug_assert!(where_ >= 0);
    lu_iswap(Windex, cbeg, where_);
    lu_fswap(Wvalue, cbeg, where_);
    let pivot = Wvalue.get(cbeg);
    debug_assert!(pivot != 0.0);
    where_ = -1;
    for rpos in rbeg..rend {
        let j = Windex.get(rpos);
        if j == pivot_col {
            where_ = rpos;
        } else {
            let nz = Wend.get(j) - Wbegin.get(j);
            grow = add_f(grow, (nz + cnz1) as f64 + stretch * (nz + cnz1) as f64 + pad as f64);
        }
    }
    debug_assert!(where_ >= 0);
    lu_iswap(Windex, rbeg, where_);
    let mut room = Wend.get(2 * m) - Wbegin.get(2 * m);
    if grow > room {
        lu_file_compress(2 * m, Wbegin, Wend, Wflink, Windex, Wvalue, stretch, pad);
        cbeg = Wbegin.get(pivot_col);
        cend = Wend.get(pivot_col);
        rbeg = Wbegin.get(m + pivot_row);
        rend = Wend.get(m + pivot_row);
        room = Wend.get(2 * m) - Wbegin.get(2 * m);
        this.ngarbage += 1;
    }
    if grow > room {
        this.addmemW = grow - room;
        return BASICLU_REALLOCATE;
    }

    let mut Uput = Ubegin.get(rank);
    debug_assert!(Uput >= 0);
    debug_assert!(Uput < this.Umem);

    // Column file update.
    let mut position: lu_int = 1;
    for pos in cbeg + 1..cend {
        let i = Windex.get(pos);
        marked.set(i, position);
        position += 1;
    }
    let wi = Windex.tail(cbeg);
    let wx = Wvalue.tail(cbeg);
    let mut cancelled = vec![0u64; rnz1 as usize];
    let mut col_number: lu_int = 0; // pivot row entries are numbered 0..rnz1-1
    for rpos in rbeg + 1..rend {
        let j = Windex.get(rpos);
        debug_assert!(j != pivot_col);
        let mut cmx: f64 = 0.0;

        where_ = -1;
        let pos1 = Wbegin.get(j);
        let mut put = pos1;
        for pos in pos1..Wend.get(j) {
            let i = Windex.get(pos);
            let position = marked.get(i);
            if position > 0 {
                debug_assert!(i != pivot_row);
                work.set(position, Wvalue.get(pos));
            } else {
                debug_assert!(position == 0);
                if i == pivot_row {
                    where_ = put;
                } else {
                    let x = Wvalue.get(pos).abs();
                    if x > cmx {
                        cmx = x;
                    }
                }
                Windex.set(put, Windex.get(pos));
                Wvalue.set(put, Wvalue.get(pos));
                put += 1;
            }
        }
        debug_assert!(where_ >= 0);
        Wend.set(j, put);
        lu_iswap(Windex, pos1, where_);
        lu_fswap(Wvalue, pos1, where_);
        let xrj = Wvalue.get(pos1);

        let mut room = Wbegin.get(Wflink.get(j)) - put;
        if room < cnz1 {
            let nz = Wend.get(j) - Wbegin.get(j);
            room = (cnz1 as f64 + stretch * (nz + cnz1) as f64 + pad as f64) as lu_int;
            lu_file_reappend(j, 2 * m, Wbegin, Wend, Wflink, Wblink, Windex, Wvalue, room);
            put = Wend.get(j);
            debug_assert!(Wbegin.get(Wflink.get(j)) - put == room);
            this.nexpand += 1;
        }

        // Compute update in workspace and append to column. Entries that
        // cancel are dropped and remembered in a bitmask.
        let a = xrj / pivot;
        for pos in 1..=cnz1 {
            work.set(pos, work.get(pos) - (a * wx.get(pos)));
        }
        let mut mask: u64 = 0;
        for pos in 1..=cnz1 {
            let x = work.get(pos).abs();
            if x > droptol {
                Windex.set(put, wi.get(pos));
                Wvalue.set(put, work.get(pos));
                put += 1;
                if x > cmx {
                    cmx = x;
                }
            } else {
                // cancellation in row wi[pos]
                mask |= 1u64 << (pos - 1);
            }
            work.set(pos, 0.0);
        }
        Wend.set(j, put);
        cancelled[col_number as usize] = mask;

        if xrj.abs() > droptol {
            debug_assert!(Uput < this.Umem);
            Uindex.set(Uput, j);
            Uvalue.set(Uput, xrj);
            Uput += 1;
        }
        debug_assert!(Windex.get(Wbegin.get(j)) == pivot_row);
        Wbegin.set(j, Wbegin.get(j) + 1);

        let nz = Wend.get(j) - Wbegin.get(j);
        lu_list_move(j, nz, colcount_flink, colcount_blink, m, Some(&mut this.min_colnz));

        colmax.set(j, cmx);
        col_number += 1;
    }
    for pos in cbeg + 1..cend {
        marked.set(Windex.get(pos), 0);
    }

    // Row file update.
    for rpos in rbeg..rend {
        marked.set(Windex.get(rpos), 1);
    }
    debug_assert!(marked.get(pivot_col) == 1);

    let mut mask: u64 = 1;
    for pos in cbeg + 1..cend {
        debug_assert!(mask != 0);
        let i = Windex.get(pos);
        debug_assert!(i != pivot_row);

        let mut found = false;
        let mut put = Wbegin.get(m + i);
        for rpos in Wbegin.get(m + i)..Wend.get(m + i) {
            let j = Windex.get(rpos);
            if j == pivot_col {
                found = true;
            }
            if marked.get(j) == 0 {
                Windex.set(put, j);
                put += 1;
            }
        }
        debug_assert!(found);
        let _ = found;
        Wend.set(m + i, put);

        let mut room = Wbegin.get(Wflink.get(m + i)) - put;
        if room < rnz1 {
            let nz = Wend.get(m + i) - Wbegin.get(m + i);
            room = (rnz1 as f64 + stretch * (nz + rnz1) as f64 + pad as f64) as lu_int;
            lu_file_reappend(m + i, 2 * m, Wbegin, Wend, Wflink, Wblink, Windex, Wvalue, room);
            put = Wend.get(m + i);
            debug_assert!(Wbegin.get(Wflink.get(m + i)) - put == room);
            this.nexpand += 1;
        }
        // Append pattern of pivot row without the cancelled entries.
        let mut col_number: lu_int = 0;
        for rpos in rbeg + 1..rend {
            if cancelled[col_number as usize] & mask == 0 {
                Windex.set(put, Windex.get(rpos));
                put += 1;
            }
            col_number += 1;
        }
        Wend.set(m + i, put);

        let nz = Wend.get(m + i) - Wbegin.get(m + i);
        lu_list_move(i, nz, rowcount_flink, rowcount_blink, m, Some(&mut this.min_rownz));
        mask <<= 1;
    }
    for rpos in rbeg..rend {
        marked.set(Windex.get(rpos), 0);
    }

    // Store column in L.
    let mut put = Lbegin_p.get(rank);
    for pos in cbeg + 1..cend {
        let x = Wvalue.get(pos) / pivot;
        if x.abs() > droptol {
            Lindex.set(put, Windex.get(pos));
            Lvalue.set(put, x);
            put += 1;
        }
    }
    Lindex.set(put, -1);
    put += 1;
    Lbegin_p.set(rank + 1, put);
    Ubegin.set(rank + 1, Uput);

    colmax.set(pivot_col, pivot);
    Wend.set(pivot_col, cbeg);
    Wend.set(m + pivot_row, rbeg);
    lu_list_remove(colcount_flink, colcount_blink, pivot_col);
    lu_list_remove(rowcount_flink, rowcount_blink, pivot_row);

    BASICLU_OK
}

fn lu_pivot_singleton_row(this: &mut lu) -> lu_int {
    let m = this.m;
    let rank = this.rank;
    let droptol = this.droptol;
    let pivot_col = this.pivot_col;
    let pivot_row = this.pivot_row;
    let colcount_flink = this.colcount_flink;
    let colcount_blink = this.colcount_blink;
    let rowcount_flink = this.rowcount_flink;
    let rowcount_blink = this.rowcount_blink;
    let colmax = this.col_pivot;
    let Lbegin_p = this.Lbegin_p;
    let Ubegin = this.Ubegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Lindex = this.Lindex;
    let Lvalue = this.Lvalue;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;

    let cbeg = Wbegin.get(pivot_col);
    let cend = Wend.get(pivot_col);
    let rbeg = Wbegin.get(m + pivot_row);
    let rend = Wend.get(m + pivot_row);
    let rnz1 = rend - rbeg - 1;
    debug_assert!(rnz1 == 0);
    let _ = rnz1;

    // Find pivot.
    let mut where_ = cbeg;
    while Windex.get(where_) != pivot_row {
        debug_assert!(where_ < cend - 1);
        where_ += 1;
    }
    let pivot = Wvalue.get(where_);
    debug_assert!(pivot != 0.0);

    // Store column in L.
    let mut put = Lbegin_p.get(rank);
    for pos in cbeg..cend {
        let x = Wvalue.get(pos) / pivot;
        if pos != where_ && x.abs() > droptol {
            Lindex.set(put, Windex.get(pos));
            Lvalue.set(put, x);
            put += 1;
        }
    }
    Lindex.set(put, -1);
    put += 1;
    Lbegin_p.set(rank + 1, put);
    Ubegin.set(rank + 1, Ubegin.get(rank));

    // Remove the pivot column from the row file. Update row lists.
    for pos in cbeg..cend {
        let i = Windex.get(pos);
        if i == pivot_row {
            continue;
        }
        let mut where_ = Wbegin.get(m + i);
        while Windex.get(where_) != pivot_col {
            debug_assert!(where_ < Wend.get(m + i) - 1);
            where_ += 1;
        }
        Wend.set(m + i, Wend.get(m + i) - 1);
        Windex.set(where_, Windex.get(Wend.get(m + i)));
        let nz = Wend.get(m + i) - Wbegin.get(m + i);
        lu_list_move(i, nz, rowcount_flink, rowcount_blink, m, Some(&mut this.min_rownz));
    }

    colmax.set(pivot_col, pivot);
    Wend.set(pivot_col, cbeg);
    Wend.set(m + pivot_row, rbeg);
    lu_list_remove(colcount_flink, colcount_blink, pivot_col);
    lu_list_remove(rowcount_flink, rowcount_blink, pivot_row);

    BASICLU_OK
}

fn lu_pivot_singleton_col(this: &mut lu) -> lu_int {
    let m = this.m;
    let rank = this.rank;
    let droptol = this.droptol;
    let pivot_col = this.pivot_col;
    let pivot_row = this.pivot_row;
    let colcount_flink = this.colcount_flink;
    let colcount_blink = this.colcount_blink;
    let rowcount_flink = this.rowcount_flink;
    let rowcount_blink = this.rowcount_blink;
    let colmax = this.col_pivot;
    let Lbegin_p = this.Lbegin_p;
    let Ubegin = this.Ubegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Lindex = this.Lindex;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;

    let cbeg = Wbegin.get(pivot_col);
    let cend = Wend.get(pivot_col);
    let rbeg = Wbegin.get(m + pivot_row);
    let rend = Wend.get(m + pivot_row);
    let cnz1 = cend - cbeg - 1;
    debug_assert!(cnz1 == 0);
    let _ = cnz1;

    // Remove the pivot row from the column file and store in U.
    // Update column lists.
    let mut put = Ubegin.get(rank);
    let pivot = Wvalue.get(cbeg);
    debug_assert!(pivot != 0.0);
    let mut found = false;
    let mut xrj = 0.0; // initialize to make the compiler happy
    for rpos in rbeg..rend {
        let j = Windex.get(rpos);
        if j == pivot_col {
            found = true;
            continue;
        }
        let mut where_: lu_int = -1;
        let mut cmx: f64 = 0.0; // compute column maximum without pivot row
        for pos in Wbegin.get(j)..Wend.get(j) {
            if Windex.get(pos) == pivot_row {
                where_ = pos;
                xrj = Wvalue.get(pos);
            } else {
                let x = Wvalue.get(pos).abs();
                if x > cmx {
                    cmx = x;
                }
            }
        }
        debug_assert!(where_ >= 0);
        if xrj.abs() > droptol {
            Uindex.set(put, j);
            Uvalue.set(put, xrj);
            put += 1;
        }
        Wend.set(j, Wend.get(j) - 1);
        Windex.set(where_, Windex.get(Wend.get(j)));
        Wvalue.set(where_, Wvalue.get(Wend.get(j)));
        let nz = Wend.get(j) - Wbegin.get(j);
        lu_list_move(j, nz, colcount_flink, colcount_blink, m, Some(&mut this.min_colnz));
        colmax.set(j, cmx);
    }
    debug_assert!(found);
    let _ = found;
    Ubegin.set(rank + 1, put);

    // Store empty column in L.
    let mut put = Lbegin_p.get(rank);
    Lindex.set(put, -1);
    put += 1;
    Lbegin_p.set(rank + 1, put);

    colmax.set(pivot_col, pivot);
    Wend.set(pivot_col, cbeg);
    Wend.set(m + pivot_row, rbeg);
    lu_list_remove(colcount_flink, colcount_blink, pivot_col);
    lu_list_remove(rowcount_flink, rowcount_blink, pivot_row);

    BASICLU_OK
}

fn lu_pivot_doubleton_col(this: &mut lu) -> lu_int {
    let m = this.m;
    let rank = this.rank;
    let droptol = this.droptol;
    let pad = this.pad;
    let stretch = this.stretch;
    let pivot_col = this.pivot_col;
    let pivot_row = this.pivot_row;
    let colcount_flink = this.colcount_flink;
    let colcount_blink = this.colcount_blink;
    let rowcount_flink = this.rowcount_flink;
    let rowcount_blink = this.rowcount_blink;
    let colmax = this.col_pivot;
    let Lbegin_p = this.Lbegin_p;
    let Ubegin = this.Ubegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Wflink = this.Wflink;
    let Wblink = this.Wblink;
    let Lindex = this.Lindex;
    let Lvalue = this.Lvalue;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;
    let marked = this.iwork0;

    let mut cbeg = Wbegin.get(pivot_col); // changed by file compression
    let mut cend = Wend.get(pivot_col);
    let mut rbeg = Wbegin.get(m + pivot_row);
    let mut rend = Wend.get(m + pivot_row);
    let cnz1 = cend - cbeg - 1;
    let rnz1 = rend - rbeg - 1;

    debug_assert!(cnz1 == 1);
    let _ = cnz1;

    // Move pivot element to front of pivot column and pivot row.
    if Windex.get(cbeg) != pivot_row {
        lu_iswap(Windex, cbeg, cbeg + 1);
        lu_fswap(Wvalue, cbeg, cbeg + 1);
    }
    debug_assert!(Windex.get(cbeg) == pivot_row);
    let pivot = Wvalue.get(cbeg);
    debug_assert!(pivot != 0.0);
    let other_row = Windex.get(cbeg + 1);
    let other_value = Wvalue.get(cbeg + 1);
    let mut where_ = rbeg;
    while Windex.get(where_) != pivot_col {
        debug_assert!(where_ < rend - 1);
        where_ += 1;
    }
    lu_iswap(Windex, rbeg, where_);

    // Check if there is enough memory in W. The other row can grow by at most
    // rnz1 elements.
    let mut nz = Wend.get(m + other_row) - Wbegin.get(m + other_row);
    let grow = ((nz + rnz1) as f64 + stretch * (nz + rnz1) as f64 + pad as f64) as lu_int;
    let mut room = Wend.get(2 * m) - Wbegin.get(2 * m);
    if grow > room {
        lu_file_compress(2 * m, Wbegin, Wend, Wflink, Windex, Wvalue, stretch, pad);
        cbeg = Wbegin.get(pivot_col);
        cend = Wend.get(pivot_col);
        rbeg = Wbegin.get(m + pivot_row);
        rend = Wend.get(m + pivot_row);
        room = Wend.get(2 * m) - Wbegin.get(2 * m);
        this.ngarbage += 1;
    }
    if grow > room {
        this.addmemW = grow - room;
        return BASICLU_REALLOCATE;
    }
    let _ = cend;

    // Column file update: for each column j of the pivot row, remove the
    // pivot row entry and update the entry in other_row. Columns in which
    // other_row gets filled in are collected in rbeg+1..put of the pivot row.
    let mut Uput = Ubegin.get(rank);
    let mut put = rbeg + 1;
    let mut ncancelled: lu_int = 0;
    for rpos in rbeg + 1..rend {
        let j = Windex.get(rpos);
        debug_assert!(j != pivot_col);
        let mut cmx: f64 = 0.0;

        // Find position of pivot row entry and possibly other row entry in
        // column j.
        let mut where_pivot: lu_int = -1;
        let mut where_other: lu_int = -1;
        let mut end = Wend.get(j);
        for pos in Wbegin.get(j)..end {
            if Windex.get(pos) == pivot_row {
                where_pivot = pos;
            } else if Windex.get(pos) == other_row {
                where_other = pos;
            } else {
                let x = Wvalue.get(pos).abs();
                if x > cmx {
                    cmx = x;
                }
            }
        }
        debug_assert!(where_pivot >= 0);
        let xrj = Wvalue.get(where_pivot);

        // Store pivot row entry in U.
        if Wvalue.get(where_pivot).abs() > droptol {
            Uindex.set(Uput, j);
            Uvalue.set(Uput, Wvalue.get(where_pivot));
            Uput += 1;
        }

        if where_other == -1 {
            // Compute fill-in element.
            let x = -xrj * (other_value / pivot);
            let xabs = x.abs();
            if xabs > droptol {
                // Store fill-in where pivot row entry was.
                Windex.set(where_pivot, other_row);
                Wvalue.set(where_pivot, x);
                Windex.set(put, j);
                put += 1;
                if xabs > cmx {
                    cmx = xabs;
                }
            } else {
                // Remove pivot row entry.
                Wend.set(j, Wend.get(j) - 1);
                end = Wend.get(j);
                Windex.set(where_pivot, Windex.get(end));
                Wvalue.set(where_pivot, Wvalue.get(end));

                // Decrease column count.
                let nz = end - Wbegin.get(j);
                lu_list_move(j, nz, colcount_flink, colcount_blink, m, Some(&mut this.min_colnz));
            }
        } else {
            // Remove pivot row entry and update other row entry.
            Wend.set(j, Wend.get(j) - 1);
            end = Wend.get(j);
            Windex.set(where_pivot, Windex.get(end));
            Wvalue.set(where_pivot, Wvalue.get(end));
            if where_other == end {
                where_other = where_pivot;
            }
            Wvalue.set(where_other, Wvalue.get(where_other) - (xrj * (other_value / pivot)));

            // If we have numerical cancellation, then remove the entry and
            // mark the column.
            let x = Wvalue.get(where_other).abs();
            if x <= droptol {
                Wend.set(j, Wend.get(j) - 1);
                end = Wend.get(j);
                Windex.set(where_other, Windex.get(end));
                Wvalue.set(where_other, Wvalue.get(end));
                marked.set(j, 1);
                ncancelled += 1;
            } else if x > cmx {
                cmx = x;
            }

            // Decrease column count.
            let nz = Wend.get(j) - Wbegin.get(j);
            lu_list_move(j, nz, colcount_flink, colcount_blink, m, Some(&mut this.min_colnz));
        }
        colmax.set(j, cmx);
    }
    rend = put;
    Ubegin.set(rank + 1, Uput);

    // Remove cancelled entries from other row file.
    if ncancelled != 0 {
        debug_assert!(marked.get(pivot_col) == 0);
        marked.set(pivot_col, 1); // treat as cancelled
        let mut put = Wbegin.get(m + other_row); // compress remaining entries
        let end = Wend.get(m + other_row);
        for pos in put..end {
            let j = Windex.get(pos);
            if marked.get(j) != 0 {
                marked.set(j, 0);
            } else {
                Windex.set(put, j);
                put += 1;
            }
        }
        debug_assert!(end - put == ncancelled + 1);
        Wend.set(m + other_row, put);
    } else {
        // Remove pivot column from other row file.
        let mut where_ = Wbegin.get(m + other_row);
        while Windex.get(where_) != pivot_col {
            debug_assert!(where_ < Wend.get(m + other_row) - 1);
            where_ += 1;
        }
        Wend.set(m + other_row, Wend.get(m + other_row) - 1);
        let end = Wend.get(m + other_row);
        Windex.set(where_, Windex.get(end));
    }

    // Append fill-in to other row file.
    let nfill = rend - (rbeg + 1);
    let room = Wbegin.get(Wflink.get(m + other_row)) - Wend.get(m + other_row);
    if nfill > room {
        nz = Wend.get(m + other_row) - Wbegin.get(m + other_row);
        let space = (nfill as f64 + stretch * (nz + nfill) as f64 + pad as f64) as lu_int;
        lu_file_reappend(m + other_row, 2 * m, Wbegin, Wend, Wflink, Wblink, Windex, Wvalue, space);
        this.nexpand += 1;
    }
    let mut put = Wend.get(m + other_row);
    for pos in rbeg + 1..rend {
        Windex.set(put, Windex.get(pos));
        put += 1;
    }
    Wend.set(m + other_row, put);

    // Reinsert other row into row count list.
    nz = Wend.get(m + other_row) - Wbegin.get(m + other_row);
    lu_list_move(other_row, nz, rowcount_flink, rowcount_blink, m, Some(&mut this.min_rownz));

    // Store column in L.
    let mut put = Lbegin_p.get(rank);
    let x = other_value / pivot;
    if x.abs() > droptol {
        Lindex.set(put, other_row);
        Lvalue.set(put, x);
        put += 1;
    }
    Lindex.set(put, -1);
    put += 1;
    Lbegin_p.set(rank + 1, put);

    colmax.set(pivot_col, pivot);
    Wend.set(pivot_col, cbeg);
    Wend.set(m + pivot_row, rbeg);
    lu_list_remove(colcount_flink, colcount_blink, pivot_col);
    lu_list_remove(rowcount_flink, rowcount_blink, pivot_row);

    BASICLU_OK
}

/// Remove all entries from column j and put j on the list of empty columns.
fn lu_remove_col(this: &mut lu, j: lu_int) {
    let m = this.m;
    let colcount_flink = this.colcount_flink;
    let colcount_blink = this.colcount_blink;
    let rowcount_flink = this.rowcount_flink;
    let rowcount_blink = this.rowcount_blink;
    let colmax = this.col_pivot;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Windex = this.Windex;
    let cbeg = Wbegin.get(j);
    let cend = Wend.get(j);

    // Remove column j from row file.
    for pos in cbeg..cend {
        let i = Windex.get(pos);
        let mut where_ = Wbegin.get(m + i);
        while Windex.get(where_) != j {
            debug_assert!(where_ < Wend.get(m + i) - 1);
            where_ += 1;
        }
        Wend.set(m + i, Wend.get(m + i) - 1);
        Windex.set(where_, Windex.get(Wend.get(m + i)));
        let nz = Wend.get(m + i) - Wbegin.get(m + i);
        lu_list_move(i, nz, rowcount_flink, rowcount_blink, m, Some(&mut this.min_rownz));
    }

    // Remove column j from column file.
    colmax.set(j, 0.0);
    Wend.set(j, cbeg);
    lu_list_move(j, 0, colcount_flink, colcount_blink, m, Some(&mut this.min_colnz));
}

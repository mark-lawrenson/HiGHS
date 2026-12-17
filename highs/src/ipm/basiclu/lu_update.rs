//! Port of `highs/ipm/basiclu/lu_update.c`: the Forrest-Tomlin update, with a
//! symmetric permutation of U instead of a row eta when that keeps U triangular.

use super::basiclu::*;
use super::lu_def::*;
use super::lu_dfs::lu_dfs;
use super::lu_file::*;
use super::lu_garbage_perm::lu_garbage_perm;
use super::lu_internal::lu;
use super::lu_list::*;

const GAP: lu_int = -1;

#[inline]
fn FLIP(i: lu_int) -> lu_int {
    -i - 1
}

/// Find position of index j in index[start..end-1]. If end < 0, then the search
/// stops at the first nonnegative index. Return end if not found.
fn find(j: lu_int, index: View<'_, lu_int>, mut start: lu_int, end: lu_int) -> lu_int {
    if end >= 0 {
        while start < end && index.get(start) != j {
            start += 1;
        }
        start
    } else {
        while index.get(start) != j && index.get(start) >= 0 {
            start += 1;
        }
        if index.get(start) == j { start } else { end }
    }
}

/// Breadth first search for a path j0 -> ... -> j0 in the graph of the
/// columns of U. On return the path is in jlist[top..m-1]; return top, or m if
/// no path was found. marked must be >= 0 on entry and is reset on return.
fn bfs_path(
    m: lu_int,
    j0: lu_int,
    begin: View<'_, lu_int>,
    end: View<'_, lu_int>,
    index: View<'_, lu_int>,
    jlist: View<'_, lu_int>,
    marked: View<'_, lu_int>,
    queue: View<'_, lu_int>,
) -> lu_int {
    let mut j: lu_int = -1;
    let mut tail: lu_int = 1;
    let mut top = m;
    let mut found = false;

    queue.set(0, j0);
    let mut front = 0;
    while front < tail && !found {
        j = queue.get(front);
        for pos in begin.get(j)..end.get(j) {
            let k = index.get(pos);
            if k == j0 {
                found = true;
                break;
            }
            if marked.get(k) >= 0 {
                // not in queue yet
                marked.set(k, FLIP(j)); // parent[k] = j
                queue.set(tail, k);
                tail += 1;
            }
        }
        front += 1;
    }
    if found {
        // build path (j0,..,j)
        while j != j0 {
            top -= 1;
            jlist.set(top, j);
            j = FLIP(marked.get(j)); // go to parent
            debug_assert!(j >= 0);
        }
        top -= 1;
        jlist.set(top, j0);
    }

    for pos in 0..tail {
        marked.set(queue.get(pos), 0); // reset
    }
    top
}

/// Compress the row file of U, stored as rows terminated by GAP, the first
/// entry of each row overwritten by the row's code. Return the number of
/// entries.
fn compress_packed(m: lu_int, begin: View<'_, lu_int>, index: View<'_, lu_int>, value: View<'_, f64>) -> lu_int {
    let mut nz = 0;
    let end = begin.get(m);

    // Mark the beginning of each nonempty row.
    for i in 0..m {
        let p = begin.get(i);
        if index.get(p) == GAP {
            begin.set(i, 0);
        } else {
            debug_assert!(index.get(p) > GAP);
            begin.set(i, index.get(p)); // temporarily store index here
            index.set(p, GAP - i - 1); // mark beginning of row i
        }
    }

    // Compress nonempty rows, terminating each row with GAP.
    debug_assert!(index.get(0) == GAP);
    let mut i: lu_int = -1;
    let mut put: lu_int = 1;
    for get in 1..end {
        if index.get(get) > GAP {
            // shift entry of current row
            debug_assert!(i >= 0);
            index.set(put, index.get(get));
            value.set(put, value.get(get));
            put += 1;
            nz += 1;
        } else if index.get(get) < GAP {
            // beginning of row i
            debug_assert!(i == -1);
            i = GAP - index.get(get) - 1;
            index.set(put, begin.get(i)); // store back
            begin.set(i, put);
            value.set(put, value.get(get));
            put += 1;
            nz += 1;
        } else if i >= 0 {
            // end of row i
            i = -1;
            index.set(put, GAP);
            put += 1;
        }
    }
    debug_assert!(i == -1);
    begin.set(m, put);
    nz
}

/// Symmetric permutation of the columns jlist[0..nswap] (cyclic shift).
fn permute(this: &mut lu, jlist: View<'_, lu_int>, nswap: lu_int) {
    let pmap = this.pmap;
    let qmap = this.qmap;
    let Ubegin = this.Ubegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Wflink = this.Wflink;
    let Wblink = this.Wblink;
    let col_pivot = this.col_pivot;
    let row_pivot = this.row_pivot;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;

    let j0 = jlist.get(0);
    let jn = jlist.get(nswap);
    let i0 = pmap.get(j0);
    let in_ = pmap.get(jn);

    debug_assert!(nswap >= 1);
    debug_assert!(qmap.get(i0) == j0);
    debug_assert!(qmap.get(in_) == jn);
    debug_assert!(row_pivot.get(i0) == 0.0);
    debug_assert!(col_pivot.get(j0) == 0.0);
    let _ = i0;

    // Update column file.
    let mut begin = Wbegin.get(jn); // keep for later
    let end = Wend.get(jn);
    let piv = col_pivot.get(jn);

    let mut n = nswap;
    while n > 0 {
        let j = jlist.get(n);
        let jprev = jlist.get(n - 1);

        // When row i_{n-1} is permuted to the position of row i_n, then the
        // column of jprev moves to j.
        Wbegin.set(j, Wbegin.get(jprev));
        Wend.set(j, Wend.get(jprev));
        lu_list_swap(Wflink, Wblink, j, jprev);

        // Let column j have its pivot element at the position of entry j in
        // its (old) column file.
        let where_ = find(j, Windex, Wbegin.get(j), Wend.get(j));
        debug_assert!(where_ < Wend.get(j));
        if n > 1 {
            debug_assert!(jprev != j0);
            Windex.set(where_, jprev);
            col_pivot.set(j, Wvalue.get(where_));
            debug_assert!(col_pivot.get(j) != 0.0);
            Wvalue.set(where_, col_pivot.get(jprev));
        } else {
            debug_assert!(jprev == j0);
            col_pivot.set(j, Wvalue.get(where_));
            debug_assert!(col_pivot.get(j) != 0.0);
            Wend.set(j, Wend.get(j) - 1);
            Windex.set(where_, Windex.get(Wend.get(j)));
            Wvalue.set(where_, Wvalue.get(Wend.get(j)));
        }
        this.min_pivot = fmin(this.min_pivot, col_pivot.get(j).abs());
        this.max_pivot = fmax(this.max_pivot, col_pivot.get(j).abs());
        n -= 1;
    }
    Wbegin.set(j0, begin);
    Wend.set(j0, end);
    let where_ = find(j0, Windex, Wbegin.get(j0), Wend.get(j0));
    debug_assert!(where_ < Wend.get(j0));
    Windex.set(where_, jn);
    col_pivot.set(j0, Wvalue.get(where_));
    debug_assert!(col_pivot.get(j0) != 0.0);
    Wvalue.set(where_, piv);
    this.min_pivot = fmin(this.min_pivot, col_pivot.get(j0).abs());
    this.max_pivot = fmax(this.max_pivot, col_pivot.get(j0).abs());

    // Update row file.
    begin = Ubegin.get(i0);
    for n in 0..nswap {
        let i = pmap.get(jlist.get(n));
        let inext = pmap.get(jlist.get(n + 1));
        Ubegin.set(i, Ubegin.get(inext));
        let where_ = find(i, Uindex, Ubegin.get(i), -1);
        debug_assert!(where_ >= 0);
        Uindex.set(where_, inext);
        row_pivot.set(i, Uvalue.get(where_));
        debug_assert!(row_pivot.get(i) != 0.0);
        Uvalue.set(where_, row_pivot.get(inext));
    }
    Ubegin.set(in_, begin);
    let where_ = find(in_, Uindex, Ubegin.get(in_), -1);
    debug_assert!(where_ >= 0);
    row_pivot.set(in_, Uvalue.get(where_));
    debug_assert!(row_pivot.get(in_) != 0.0);
    let mut end = where_;
    while Uindex.get(end) >= 0 {
        end += 1;
    }
    Uindex.set(where_, Uindex.get(end - 1));
    Uvalue.set(where_, Uvalue.get(end - 1));
    Uindex.set(end - 1, -1);

    // Update pivot maps.
    let mut n = nswap;
    while n > 0 {
        let j = jlist.get(n);
        let i = pmap.get(jlist.get(n - 1));
        pmap.set(j, i);
        qmap.set(i, j);
        n -= 1;
    }
    pmap.set(j0, in_);
    qmap.set(in_, j0);

    #[cfg(debug_assertions)]
    for n in 0..=nswap {
        let j = jlist.get(n);
        let i = pmap.get(j);
        debug_assert!(row_pivot.get(i) == col_pivot.get(j));
    }
}

pub fn lu_update(this: &mut lu, xtbl: f64) -> lu_int {
    let m = this.m;
    let nforrest = this.nforrest;
    let mut Unz = this.Unz;
    let pad = this.pad;
    let stretch = this.stretch;
    let pmap = this.pmap;
    let qmap = this.qmap;
    let pivotcol = this.pivotcol;
    let pivotrow = this.pivotrow;
    let Ubegin = this.Ubegin;
    let Rbegin = this.Rbegin;
    let Wbegin = this.Wbegin;
    let Wend = this.Wend;
    let Wflink = this.Wflink;
    let Wblink = this.Wblink;
    let col_pivot = this.col_pivot;
    let row_pivot = this.row_pivot;
    let Lindex = this.Lindex;
    let Lvalue = this.Lvalue;
    let Uindex = this.Uindex;
    let Uvalue = this.Uvalue;
    let Windex = this.Windex;
    let Wvalue = this.Wvalue;
    let marked = this.marked;
    let iwork1 = this.iwork1;
    let iwork2 = iwork1.tail(m);
    let work1 = this.work1;

    let jpivot = this.btran_for_update;
    let ipivot = pmap.get(jpivot);
    let oldpiv = col_pivot.get(jpivot);
    let status = BASICLU_OK;

    debug_assert!(nforrest < m);

    // Prepare the spike: remove the diagonal entry and remember it.
    let mut spike_diag = 0.0;
    let mut have_diag = false;
    let mut put = Ubegin.get(m);
    let mut pos = put;
    loop {
        let i = Uindex.get(pos);
        if i < 0 {
            break;
        }
        if i != ipivot {
            Uindex.set(put, i);
            Uvalue.set(put, Uvalue.get(pos));
            put += 1;
        } else {
            spike_diag = Uvalue.get(pos);
            have_diag = true;
        }
        pos += 1;
    }
    if have_diag {
        Uindex.set(put, ipivot);
        Uvalue.set(put, spike_diag);
    }
    let nz_spike = put - Ubegin.get(m); // nz excluding diagonal

    // Compute the new pivot element from the spike and the row eta.
    let nz_roweta = Rbegin.get(nforrest + 1) - Rbegin.get(nforrest);
    this.marker += 1;
    let mut M = this.marker;
    for pos in Rbegin.get(nforrest)..Rbegin.get(nforrest + 1) {
        let i = Lindex.get(pos);
        marked.set(i, M);
        work1.set(i, Lvalue.get(pos));
    }
    let mut newpiv = spike_diag;
    let mut intersect: lu_int = 0;
    for pos in Ubegin.get(m)..Ubegin.get(m) + nz_spike {
        let i = Uindex.get(pos);
        debug_assert!(i != ipivot);
        if marked.get(i) == M {
            newpiv -= Uvalue.get(pos) * work1.get(i);
            intersect += 1;
        }
    }

    // Refuse the update if the new pivot is zero or below the absolute pivot
    // tolerance.
    if newpiv == 0.0 || newpiv.abs() < this.abstol {
        return BASICLU_ERROR_singular_update;
    }
    let piverr = (newpiv - xtbl * oldpiv).abs();

    // Check memory in W for the spike: each column of the spike's rows gets
    // one more entry.
    let mut grow: lu_int = 0;
    for pos in Ubegin.get(m)..Ubegin.get(m) + nz_spike {
        let i = Uindex.get(pos);
        debug_assert!(i != ipivot);
        let j = qmap.get(i);
        let jnext = Wflink.get(j);
        if Wend.get(j) == Wbegin.get(jnext) {
            let nz = Wend.get(j) - Wbegin.get(j);
            grow += nz + 1; // row including spike entry
            grow = add_f(grow, stretch * (nz + 1) as f64 + pad as f64); // extra room
        }
    }
    let room = Wend.get(m) - Wbegin.get(m);
    if grow > room {
        this.addmemW = grow - room;
        return BASICLU_REALLOCATE;
    }

    // Remove the column jpivot from the row file (row ipivot of U).
    let mut nz: lu_int = 0;
    let mut pos = Ubegin.get(ipivot);
    loop {
        let i = Uindex.get(pos);
        if i < 0 {
            break;
        }
        let j = qmap.get(i);
        let end = Wend.get(j);
        Wend.set(j, Wend.get(j) - 1);
        let where_ = find(jpivot, Windex, Wbegin.get(j), end);
        debug_assert!(where_ < end);
        Windex.set(where_, Windex.get(end - 1));
        Wvalue.set(where_, Wvalue.get(end - 1));
        nz += 1;
        pos += 1;
    }
    Unz -= nz;

    // Erase row ipivot in U and store the spike as new row ipivot.
    let mut pos = Ubegin.get(ipivot);
    while Uindex.get(pos) >= 0 {
        Uindex.set(pos, GAP);
        pos += 1;
    }
    Ubegin.set(ipivot, Ubegin.get(m));
    Ubegin.set(m, Ubegin.get(m) + (nz_spike));
    let e = Ubegin.get(m);
    Uindex.set(e, GAP);
    Ubegin.set(m, Ubegin.get(m) + 1);

    // Insert the spike into the column file.
    let mut pos = Ubegin.get(ipivot);
    loop {
        let i = Uindex.get(pos);
        if i < 0 {
            break;
        }
        let j = qmap.get(i);
        let jnext = Wflink.get(j);
        if Wend.get(j) == Wbegin.get(jnext) {
            let nz = Wend.get(j) - Wbegin.get(j);
            let room = (1.0 + stretch * (nz + 1) as f64 + pad as f64) as lu_int;
            lu_file_reappend(j, m, Wbegin, Wend, Wflink, Wblink, Windex, Wvalue, room);
        }
        let end = Wend.get(j);
        Wend.set(j, Wend.get(j) + 1);
        Windex.set(end, jpivot);
        Wvalue.set(end, Uvalue.get(pos));
        pos += 1;
    }
    Unz += nz_spike;

    // Test if the bump is triangular after a symmetric permutation, else
    // finish with a row eta.
    col_pivot.set(jpivot, spike_diag);
    row_pivot.set(ipivot, spike_diag);
    let mut istriangular;
    let mut nreach: lu_int = 0;
    let mut row_reach: View<'_, lu_int> = View::Missing;
    let mut col_reach: View<'_, lu_int> = View::Missing;
    // Storage for the row eta case, where row_reach and col_reach point to
    // ipivot and jpivot.
    let mut single_row = [0 as lu_int; 1];
    let mut single_col = [0 as lu_int; 1];

    if have_diag {
        istriangular = intersect == 0;
        if istriangular {
            this.min_pivot = fmin(this.min_pivot, newpiv.abs());
            this.max_pivot = fmax(this.max_pivot, newpiv.abs());

            // build row and col pivot sequence
            nreach = nz_roweta + 1;
            row_reach = iwork1;
            col_reach = iwork2;
            row_reach.set(0, ipivot);
            col_reach.set(0, jpivot);
            let mut pos = Rbegin.get(nforrest);
            for n in 1..nreach {
                let i = Lindex.get(pos);
                pos += 1;
                row_reach.set(n, i);
                col_reach.set(n, qmap.get(i));
            }
            this.nsymperm_total += 1;
        }
    } else {
        let path = iwork1;
        let reach = iwork2;
        let mut stack = vec![0; m as usize];
        let pstack = View::of(&mut stack);

        // Find a path j0 -> ... -> jpivot in the columns of U.
        let top = bfs_path(m, jpivot, Wbegin, Wend, Windex, path, marked, iwork2);
        debug_assert!(top < m - 1);
        debug_assert!(path.get(top) == jpivot);

        // Check that the column file is triangular after the symmetric
        // permutation along the path.
        istriangular = true;
        let mut rtop = m;
        this.marker += 1;
        M = this.marker;
        let mut t = top;
        while t < m - 1 && istriangular {
            let j = path.get(t);
            let jnext = path.get(t + 1);
            let where_ = find(jnext, Windex, Wbegin.get(j), Wend.get(j));
            debug_assert!(where_ < Wend.get(j));
            Windex.set(where_, j); // take out for a moment
            rtop = lu_dfs(j, Wbegin, Wend, Windex, rtop, reach, pstack, marked, M);
            debug_assert!(reach.get(rtop) == j);
            let reach_ = reach;
            reach_.set(rtop, jnext);
            Windex.set(where_, jnext); // restore
            istriangular = marked.get(jnext) != M;
            t += 1;
        }

        // The last swap is with the new spike column.
        if istriangular {
            let j = path.get(m - 1);
            rtop = lu_dfs(j, Wbegin, Wend, Windex, rtop, reach, pstack, marked, M);
            debug_assert!(reach.get(rtop) == j);
            let reach_ = reach;
            reach_.set(rtop, jpivot);
            marked.set(j, marked.get(j) - 1); // unmark for a moment
            let mut pos = Ubegin.get(ipivot);
            loop {
                let i = Uindex.get(pos);
                if i < 0 {
                    break;
                }
                if marked.get(qmap.get(i)) == M {
                    istriangular = false;
                }
                pos += 1;
            }
            marked.set(j, marked.get(j) + 1); // restore
        }

        // If triangular, permute U and build the pivot sequence.
        if istriangular {
            let nswap = m - top - 1;
            permute(this, path.tail(top), nswap);
            Unz -= 1;

            debug_assert!(reach.get(rtop) == jpivot);
            col_reach = reach.tail(rtop); // stored in iwork2[rtop..m-1]
            row_reach = iwork1.tail(rtop); // stored in iwork1[rtop..m-1]
            nreach = m - rtop;
            for n in 0..nreach {
                row_reach.set(n, pmap.get(col_reach.get(n)));
            }
        }
    }

    // Forrest-Tomlin update if no symmetric permutation was possible.
    if !istriangular {
        // remove row ipivot from column file
        for pos in Wbegin.get(jpivot)..Wend.get(jpivot) {
            let j = Windex.get(pos);
            debug_assert!(j != jpivot);
            let mut where_: lu_int = -1;
            let mut end = Ubegin.get(pmap.get(j));
            loop {
                let i = Uindex.get(end);
                if i < 0 {
                    break;
                }
                if i == ipivot {
                    where_ = end;
                }
                end += 1;
            }
            debug_assert!(where_ >= 0);
            Uindex.set(where_, Uindex.get(end - 1));
            Uvalue.set(where_, Uvalue.get(end - 1));
            Uindex.set(end - 1, -1);
            Unz -= 1;
        }

        // remove row ipivot from row file
        Wend.set(jpivot, Wbegin.get(jpivot));

        // replace pivot
        col_pivot.set(jpivot, newpiv);
        row_pivot.set(ipivot, newpiv);
        this.min_pivot = fmin(this.min_pivot, newpiv.abs());
        this.max_pivot = fmax(this.max_pivot, newpiv.abs());

        // drop zeros from row eta; update max entry of row etas
        nz = 0;
        let mut put = Rbegin.get(nforrest);
        let mut max_eta: f64 = 0.0;
        for pos in put..Rbegin.get(nforrest + 1) {
            if Lvalue.get(pos) != 0.0 {
                max_eta = fmax(max_eta, Lvalue.get(pos).abs());
                Lindex.set(put, Lindex.get(pos));
                Lvalue.set(put, Lvalue.get(pos));
                put += 1;
                nz += 1;
            }
        }
        Rbegin.set(nforrest + 1, put);
        this.Rnz += nz;
        this.max_eta = fmax(this.max_eta, max_eta);

        // prepare permutation update
        nreach = 1;
        single_row[0] = ipivot;
        single_col[0] = jpivot;
        row_reach = View::of(&mut single_row);
        col_reach = View::of(&mut single_col);
        this.nforrest += 1;
        this.nforrest_total += 1;
    }

    // Update pivot sequence.
    if this.pivotlen + nreach > 2 * m {
        lu_garbage_perm(this);
    }

    // append row indices row_reach[0..nreach-1] to end of pivot sequence
    let mut put = this.pivotlen;
    for n in 0..nreach {
        pivotrow.set(put, row_reach.get(n));
        put += 1;
    }

    // append col indices col_reach[0..nreach-1] to end of pivot sequence
    put = this.pivotlen;
    for n in 0..nreach {
        pivotcol.set(put, col_reach.get(n));
        put += 1;
    }

    this.pivotlen += nreach;

    // Clean up: compress U if the row file has too much garbage, compress W
    // if it has too much unused space.
    let used = Ubegin.get(m);
    if (used - Unz - m) as f64 > this.compress_thres * used as f64 {
        nz = compress_packed(m, Ubegin, Uindex, Uvalue);
        debug_assert!(nz == Unz);
    }

    let used = Wbegin.get(m);
    let need = (Unz as f64 + stretch * Unz as f64 + (m * pad) as f64) as lu_int;
    if (used - need) as f64 > this.compress_thres * used as f64 {
        nz = lu_file_compress(m, Wbegin, Wend, Wflink, Windex, Wvalue, stretch, pad);
        debug_assert!(nz == Unz);
    }

    // Data for stability test.
    this.pivot_error = piverr / (1.0 + newpiv.abs());

    this.Unz = Unz;
    this.btran_for_update = -1;
    this.ftran_for_update = -1;
    this.update_cost_numer += nz_roweta as f64;
    this.nupdate += 1;
    this.nupdate_total += 1;

    status
}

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
fn find(j: lu_int, index: P<lu_int>, mut start: lu_int, end: lu_int) -> lu_int {
    if end >= 0 {
        while start < end && index[start] != j {
            start += 1;
        }
        start
    } else {
        while index[start] != j && index[start] >= 0 {
            start += 1;
        }
        if index[start] == j { start } else { end }
    }
}

/// Breadth first search for a path j0 -> ... -> j0 in the graph of the
/// columns of U. On return the path is in jlist[top..m-1]; return top, or m if
/// no path was found. marked must be >= 0 on entry and is reset on return.
fn bfs_path(
    m: lu_int,
    j0: lu_int,
    begin: P<lu_int>,
    end: P<lu_int>,
    index: P<lu_int>,
    mut jlist: P<lu_int>,
    mut marked: P<lu_int>,
    mut queue: P<lu_int>,
) -> lu_int {
    let mut j: lu_int = -1;
    let mut tail: lu_int = 1;
    let mut top = m;
    let mut found = false;

    queue[0] = j0;
    let mut front = 0;
    while front < tail && !found {
        j = queue[front];
        for pos in begin[j]..end[j] {
            let k = index[pos];
            if k == j0 {
                found = true;
                break;
            }
            if marked[k] >= 0 {
                // not in queue yet
                marked[k] = FLIP(j); // parent[k] = j
                queue[tail] = k;
                tail += 1;
            }
        }
        front += 1;
    }
    if found {
        // build path (j0,..,j)
        while j != j0 {
            top -= 1;
            jlist[top] = j;
            j = FLIP(marked[j]); // go to parent
            debug_assert!(j >= 0);
        }
        top -= 1;
        jlist[top] = j0;
    }

    for pos in 0..tail {
        marked[queue[pos]] = 0; // reset
    }
    top
}

/// Compress the row file of U, stored as rows terminated by GAP, the first
/// entry of each row overwritten by the row's code. Return the number of
/// entries.
fn compress_packed(m: lu_int, mut begin: P<lu_int>, mut index: P<lu_int>, mut value: P<f64>) -> lu_int {
    let mut nz = 0;
    let end = begin[m];

    // Mark the beginning of each nonempty row.
    for i in 0..m {
        let p = begin[i];
        if index[p] == GAP {
            begin[i] = 0;
        } else {
            debug_assert!(index[p] > GAP);
            begin[i] = index[p]; // temporarily store index here
            index[p] = GAP - i - 1; // mark beginning of row i
        }
    }

    // Compress nonempty rows, terminating each row with GAP.
    debug_assert!(index[0] == GAP);
    let mut i: lu_int = -1;
    let mut put: lu_int = 1;
    for get in 1..end {
        if index[get] > GAP {
            // shift entry of current row
            debug_assert!(i >= 0);
            index[put] = index[get];
            value[put] = value[get];
            put += 1;
            nz += 1;
        } else if index[get] < GAP {
            // beginning of row i
            debug_assert!(i == -1);
            i = GAP - index[get] - 1;
            index[put] = begin[i]; // store back
            begin[i] = put;
            value[put] = value[get];
            put += 1;
            nz += 1;
        } else if i >= 0 {
            // end of row i
            i = -1;
            index[put] = GAP;
            put += 1;
        }
    }
    debug_assert!(i == -1);
    begin[m] = put;
    nz
}

/// Symmetric permutation of the columns jlist[0..nswap] (cyclic shift).
fn permute(this: &mut lu, jlist: P<lu_int>, nswap: lu_int) {
    let mut pmap = this.pmap;
    let mut qmap = this.qmap;
    let mut Ubegin = this.Ubegin;
    let mut Wbegin = this.Wbegin;
    let mut Wend = this.Wend;
    let Wflink = this.Wflink;
    let Wblink = this.Wblink;
    let mut col_pivot = this.col_pivot;
    let mut row_pivot = this.row_pivot;
    let mut Uindex = this.Uindex;
    let mut Uvalue = this.Uvalue;
    let mut Windex = this.Windex;
    let mut Wvalue = this.Wvalue;

    let j0 = jlist[0];
    let jn = jlist[nswap];
    let i0 = pmap[j0];
    let in_ = pmap[jn];

    debug_assert!(nswap >= 1);
    debug_assert!(qmap[i0] == j0);
    debug_assert!(qmap[in_] == jn);
    debug_assert!(row_pivot[i0] == 0.0);
    debug_assert!(col_pivot[j0] == 0.0);
    let _ = i0;

    // Update column file.
    let mut begin = Wbegin[jn]; // keep for later
    let end = Wend[jn];
    let piv = col_pivot[jn];

    let mut n = nswap;
    while n > 0 {
        let j = jlist[n];
        let jprev = jlist[n - 1];

        // When row i_{n-1} is permuted to the position of row i_n, then the
        // column of jprev moves to j.
        Wbegin[j] = Wbegin[jprev];
        Wend[j] = Wend[jprev];
        lu_list_swap(Wflink, Wblink, j, jprev);

        // Let column j have its pivot element at the position of entry j in
        // its (old) column file.
        let where_ = find(j, Windex, Wbegin[j], Wend[j]);
        debug_assert!(where_ < Wend[j]);
        if n > 1 {
            debug_assert!(jprev != j0);
            Windex[where_] = jprev;
            col_pivot[j] = Wvalue[where_];
            debug_assert!(col_pivot[j] != 0.0);
            Wvalue[where_] = col_pivot[jprev];
        } else {
            debug_assert!(jprev == j0);
            col_pivot[j] = Wvalue[where_];
            debug_assert!(col_pivot[j] != 0.0);
            Wend[j] -= 1;
            Windex[where_] = Windex[Wend[j]];
            Wvalue[where_] = Wvalue[Wend[j]];
        }
        this.min_pivot = fmin(this.min_pivot, col_pivot[j].abs());
        this.max_pivot = fmax(this.max_pivot, col_pivot[j].abs());
        n -= 1;
    }
    Wbegin[j0] = begin;
    Wend[j0] = end;
    let where_ = find(j0, Windex, Wbegin[j0], Wend[j0]);
    debug_assert!(where_ < Wend[j0]);
    Windex[where_] = jn;
    col_pivot[j0] = Wvalue[where_];
    debug_assert!(col_pivot[j0] != 0.0);
    Wvalue[where_] = piv;
    this.min_pivot = fmin(this.min_pivot, col_pivot[j0].abs());
    this.max_pivot = fmax(this.max_pivot, col_pivot[j0].abs());

    // Update row file.
    begin = Ubegin[i0];
    for n in 0..nswap {
        let i = pmap[jlist[n]];
        let inext = pmap[jlist[n + 1]];
        Ubegin[i] = Ubegin[inext];
        let where_ = find(i, Uindex, Ubegin[i], -1);
        debug_assert!(where_ >= 0);
        Uindex[where_] = inext;
        row_pivot[i] = Uvalue[where_];
        debug_assert!(row_pivot[i] != 0.0);
        Uvalue[where_] = row_pivot[inext];
    }
    Ubegin[in_] = begin;
    let where_ = find(in_, Uindex, Ubegin[in_], -1);
    debug_assert!(where_ >= 0);
    row_pivot[in_] = Uvalue[where_];
    debug_assert!(row_pivot[in_] != 0.0);
    let mut end = where_;
    while Uindex[end] >= 0 {
        end += 1;
    }
    Uindex[where_] = Uindex[end - 1];
    Uvalue[where_] = Uvalue[end - 1];
    Uindex[end - 1] = -1;

    // Update pivot maps.
    let mut n = nswap;
    while n > 0 {
        let j = jlist[n];
        let i = pmap[jlist[n - 1]];
        pmap[j] = i;
        qmap[i] = j;
        n -= 1;
    }
    pmap[j0] = in_;
    qmap[in_] = j0;

    #[cfg(debug_assertions)]
    for n in 0..=nswap {
        let j = jlist[n];
        let i = pmap[j];
        debug_assert!(row_pivot[i] == col_pivot[j]);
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
    let mut pivotcol = this.pivotcol;
    let mut pivotrow = this.pivotrow;
    let mut Ubegin = this.Ubegin;
    let mut Rbegin = this.Rbegin;
    let Wbegin = this.Wbegin;
    let mut Wend = this.Wend;
    let Wflink = this.Wflink;
    let Wblink = this.Wblink;
    let mut col_pivot = this.col_pivot;
    let mut row_pivot = this.row_pivot;
    let mut Lindex = this.Lindex;
    let mut Lvalue = this.Lvalue;
    let mut Uindex = this.Uindex;
    let mut Uvalue = this.Uvalue;
    let mut Windex = this.Windex;
    let mut Wvalue = this.Wvalue;
    let mut marked = this.marked;
    let mut iwork1 = this.iwork1;
    let mut iwork2 = iwork1.add(m);
    let mut work1 = this.work1;

    let mut jpivot = this.btran_for_update;
    let mut ipivot = pmap[jpivot];
    let oldpiv = col_pivot[jpivot];
    let status = BASICLU_OK;

    debug_assert!(nforrest < m);

    // Prepare the spike: remove the diagonal entry and remember it.
    let mut spike_diag = 0.0;
    let mut have_diag = false;
    let mut put = Ubegin[m];
    let mut pos = put;
    loop {
        let i = Uindex[pos];
        if i < 0 {
            break;
        }
        if i != ipivot {
            Uindex[put] = i;
            Uvalue[put] = Uvalue[pos];
            put += 1;
        } else {
            spike_diag = Uvalue[pos];
            have_diag = true;
        }
        pos += 1;
    }
    if have_diag {
        Uindex[put] = ipivot;
        Uvalue[put] = spike_diag;
    }
    let nz_spike = put - Ubegin[m]; // nz excluding diagonal

    // Compute the new pivot element from the spike and the row eta.
    let nz_roweta = Rbegin[nforrest + 1] - Rbegin[nforrest];
    this.marker += 1;
    let mut M = this.marker;
    for pos in Rbegin[nforrest]..Rbegin[nforrest + 1] {
        let i = Lindex[pos];
        marked[i] = M;
        work1[i] = Lvalue[pos];
    }
    let mut newpiv = spike_diag;
    let mut intersect: lu_int = 0;
    for pos in Ubegin[m]..Ubegin[m] + nz_spike {
        let i = Uindex[pos];
        debug_assert!(i != ipivot);
        if marked[i] == M {
            newpiv -= Uvalue[pos] * work1[i];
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
    for pos in Ubegin[m]..Ubegin[m] + nz_spike {
        let i = Uindex[pos];
        debug_assert!(i != ipivot);
        let j = qmap[i];
        let jnext = Wflink[j];
        if Wend[j] == Wbegin[jnext] {
            let nz = Wend[j] - Wbegin[j];
            grow += nz + 1; // row including spike entry
            grow = add_f(grow, stretch * (nz + 1) as f64 + pad as f64); // extra room
        }
    }
    let room = Wend[m] - Wbegin[m];
    if grow > room {
        this.addmemW = grow - room;
        return BASICLU_REALLOCATE;
    }

    // Remove the column jpivot from the row file (row ipivot of U).
    let mut nz: lu_int = 0;
    let mut pos = Ubegin[ipivot];
    loop {
        let i = Uindex[pos];
        if i < 0 {
            break;
        }
        let j = qmap[i];
        let end = Wend[j];
        Wend[j] -= 1;
        let where_ = find(jpivot, Windex, Wbegin[j], end);
        debug_assert!(where_ < end);
        Windex[where_] = Windex[end - 1];
        Wvalue[where_] = Wvalue[end - 1];
        nz += 1;
        pos += 1;
    }
    Unz -= nz;

    // Erase row ipivot in U and store the spike as new row ipivot.
    let mut pos = Ubegin[ipivot];
    while Uindex[pos] >= 0 {
        Uindex[pos] = GAP;
        pos += 1;
    }
    Ubegin[ipivot] = Ubegin[m];
    Ubegin[m] += nz_spike;
    let e = Ubegin[m];
    Uindex[e] = GAP;
    Ubegin[m] += 1;

    // Insert the spike into the column file.
    let mut pos = Ubegin[ipivot];
    loop {
        let i = Uindex[pos];
        if i < 0 {
            break;
        }
        let j = qmap[i];
        let jnext = Wflink[j];
        if Wend[j] == Wbegin[jnext] {
            let nz = Wend[j] - Wbegin[j];
            let room = (1.0 + stretch * (nz + 1) as f64 + pad as f64) as lu_int;
            lu_file_reappend(j, m, Wbegin, Wend, Wflink, Wblink, Windex, Wvalue, room);
        }
        let end = Wend[j];
        Wend[j] += 1;
        Windex[end] = jpivot;
        Wvalue[end] = Uvalue[pos];
        pos += 1;
    }
    Unz += nz_spike;

    // Test if the bump is triangular after a symmetric permutation, else
    // finish with a row eta.
    col_pivot[jpivot] = spike_diag;
    row_pivot[ipivot] = spike_diag;
    let mut istriangular;
    let mut nreach: lu_int = 0;
    let mut row_reach: P<lu_int> = P::null();
    let mut col_reach: P<lu_int> = P::null();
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
            row_reach[0] = ipivot;
            col_reach[0] = jpivot;
            let mut pos = Rbegin[nforrest];
            for n in 1..nreach {
                let i = Lindex[pos];
                pos += 1;
                row_reach[n] = i;
                col_reach[n] = qmap[i];
            }
            this.nsymperm_total += 1;
        }
    } else {
        let path = iwork1;
        let reach = iwork2;
        let pstack: P<lu_int> = work1.cast::<lu_int>();

        // Find a path j0 -> ... -> jpivot in the columns of U.
        let top = bfs_path(m, jpivot, Wbegin, Wend, Windex, path, marked, iwork2);
        debug_assert!(top < m - 1);
        debug_assert!(path[top] == jpivot);

        // Check that the column file is triangular after the symmetric
        // permutation along the path.
        istriangular = true;
        let mut rtop = m;
        this.marker += 1;
        M = this.marker;
        let mut t = top;
        while t < m - 1 && istriangular {
            let j = path[t];
            let jnext = path[t + 1];
            let where_ = find(jnext, Windex, Wbegin[j], Wend[j]);
            debug_assert!(where_ < Wend[j]);
            Windex[where_] = j; // take out for a moment
            rtop = lu_dfs(j, Wbegin, Wend, Windex, rtop, reach, pstack, marked, M);
            debug_assert!(reach[rtop] == j);
            let mut reach_ = reach;
            reach_[rtop] = jnext;
            Windex[where_] = jnext; // restore
            istriangular = marked[jnext] != M;
            t += 1;
        }

        // The last swap is with the new spike column.
        if istriangular {
            let j = path[m - 1];
            rtop = lu_dfs(j, Wbegin, Wend, Windex, rtop, reach, pstack, marked, M);
            debug_assert!(reach[rtop] == j);
            let mut reach_ = reach;
            reach_[rtop] = jpivot;
            marked[j] -= 1; // unmark for a moment
            let mut pos = Ubegin[ipivot];
            loop {
                let i = Uindex[pos];
                if i < 0 {
                    break;
                }
                if marked[qmap[i]] == M {
                    istriangular = false;
                }
                pos += 1;
            }
            marked[j] += 1; // restore
        }

        // If triangular, permute U and build the pivot sequence.
        if istriangular {
            let nswap = m - top - 1;
            permute(this, path.add(top), nswap);
            Unz -= 1;

            debug_assert!(reach[rtop] == jpivot);
            col_reach = reach.add(rtop); // stored in iwork2[rtop..m-1]
            row_reach = iwork1.add(rtop); // stored in iwork1[rtop..m-1]
            nreach = m - rtop;
            for n in 0..nreach {
                row_reach[n] = pmap[col_reach[n]];
            }
        }
    }

    // Forrest-Tomlin update if no symmetric permutation was possible.
    if !istriangular {
        // remove row ipivot from column file
        for pos in Wbegin[jpivot]..Wend[jpivot] {
            let j = Windex[pos];
            debug_assert!(j != jpivot);
            let mut where_: lu_int = -1;
            let mut end = Ubegin[pmap[j]];
            loop {
                let i = Uindex[end];
                if i < 0 {
                    break;
                }
                if i == ipivot {
                    where_ = end;
                }
                end += 1;
            }
            debug_assert!(where_ >= 0);
            Uindex[where_] = Uindex[end - 1];
            Uvalue[where_] = Uvalue[end - 1];
            Uindex[end - 1] = -1;
            Unz -= 1;
        }

        // remove row ipivot from row file
        Wend[jpivot] = Wbegin[jpivot];

        // replace pivot
        col_pivot[jpivot] = newpiv;
        row_pivot[ipivot] = newpiv;
        this.min_pivot = fmin(this.min_pivot, newpiv.abs());
        this.max_pivot = fmax(this.max_pivot, newpiv.abs());

        // drop zeros from row eta; update max entry of row etas
        nz = 0;
        let mut put = Rbegin[nforrest];
        let mut max_eta: f64 = 0.0;
        for pos in put..Rbegin[nforrest + 1] {
            if Lvalue[pos] != 0.0 {
                max_eta = fmax(max_eta, Lvalue[pos].abs());
                Lindex[put] = Lindex[pos];
                Lvalue[put] = Lvalue[pos];
                put += 1;
                nz += 1;
            }
        }
        Rbegin[nforrest + 1] = put;
        this.Rnz += nz;
        this.max_eta = fmax(this.max_eta, max_eta);

        // prepare permutation update
        nreach = 1;
        single_row[0] = ipivot;
        single_col[0] = jpivot;
        row_reach = P::of(&mut single_row);
        col_reach = P::of(&mut single_col);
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
        pivotrow[put] = row_reach[n];
        put += 1;
    }

    // append col indices col_reach[0..nreach-1] to end of pivot sequence
    put = this.pivotlen;
    for n in 0..nreach {
        pivotcol[put] = col_reach[n];
        put += 1;
    }

    this.pivotlen += nreach;

    // Clean up: compress U if the row file has too much garbage, compress W
    // if it has too much unused space.
    let used = Ubegin[m];
    if (used - Unz - m) as f64 > this.compress_thres * used as f64 {
        nz = compress_packed(m, Ubegin, Uindex, Uvalue);
        debug_assert!(nz == Unz);
    }

    let used = Wbegin[m];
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

    let _ = (&mut jpivot, &mut ipivot, &mut iwork1, &mut iwork2);
    status
}

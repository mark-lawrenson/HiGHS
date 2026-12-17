//! Port of `highs/ipm/basiclu/lu_file.c`, `lu_file.h`: a file of lines stored in
//! one index/value array, with a list giving their order in memory.

use super::lu_def::*;
use super::lu_list::*;

/// Initialize a file with nlines empty lines and memory size fmem.
pub fn lu_file_empty(
    nlines: lu_int,
    begin: View<'_, lu_int>,
    end: View<'_, lu_int>,
    next: View<'_, lu_int>,
    prev: View<'_, lu_int>,
    fmem: lu_int,
) {
    begin.set(nlines, 0);
    end.set(nlines, fmem);
    for i in 0..nlines {
        begin.set(i, 0);
        end.set(i, 0);
    }
    for i in 0..nlines {
        next.set(i, i + 1);
        prev.set(i + 1, i);
    }
    next.set(nlines, 0);
    prev.set(0, nlines);
}

/// Reappend line to the end of the file and leave extra_space after it.
pub fn lu_file_reappend(
    line: lu_int,
    nlines: lu_int,
    begin: View<'_, lu_int>,
    end: View<'_, lu_int>,
    next: View<'_, lu_int>,
    prev: View<'_, lu_int>,
    index: View<'_, lu_int>,
    value: View<'_, f64>,
    extra_space: lu_int,
) {
    let fmem = end.get(nlines);
    let mut used = begin.get(nlines);
    let mut room = fmem - used;
    let ibeg = begin.get(line);
    let iend = end.get(line);
    begin.set(line, used);
    debug_assert!(iend - ibeg <= room);
    for pos in ibeg..iend {
        index.set(used, index.get(pos));
        value.set(used, value.get(pos));
        used += 1;
    }
    end.set(line, used);
    room = fmem - used;
    debug_assert!(room >= extra_space);
    let _ = room;
    used += extra_space;
    begin.set(nlines, used);
    lu_list_move(line, 0, next, prev, nlines, None);
}

/// Compress the file, leaving stretch*nz+pad space after each line.
/// Return the number of entries.
pub fn lu_file_compress(
    nlines: lu_int,
    begin: View<'_, lu_int>,
    end: View<'_, lu_int>,
    next: View<'_, lu_int>,
    index: View<'_, lu_int>,
    value: View<'_, f64>,
    stretch: f64,
    pad: lu_int,
) -> lu_int {
    let mut nz: lu_int = 0;
    let mut used: lu_int = 0;
    let mut extra_space: lu_int = 0;
    let mut i = next.get(nlines);
    while i < nlines {
        let ibeg = begin.get(i);
        let iend = end.get(i);
        debug_assert!(ibeg >= used);
        used += extra_space;
        if used > ibeg {
            used = ibeg;
        }
        begin.set(i, used);
        for pos in ibeg..iend {
            index.set(used, index.get(pos));
            value.set(used, value.get(pos));
            used += 1;
        }
        end.set(i, used);
        extra_space = (stretch * (iend - ibeg) as f64 + pad as f64) as lu_int;
        nz += iend - ibeg;
        i = next.get(i);
    }
    debug_assert!(used <= begin.get(nlines));
    used += extra_space;
    if used > begin.get(nlines) {
        used = begin.get(nlines);
    }
    begin.set(nlines, used);
    nz
}

/// Count the entries of the row file that are not in the column file (with the
/// same value if value is given).
pub fn lu_file_diff(
    nrow: lu_int,
    begin_row: View<'_, lu_int>,
    end_row: View<'_, lu_int>,
    begin_col: View<'_, lu_int>,
    end_col: View<'_, lu_int>,
    index: View<'_, lu_int>,
    value: View<'_, f64>,
) -> lu_int {
    let mut ndiff = 0;
    for i in 0..nrow {
        for pos in begin_row.get(i)..end_row.get(i) {
            let j = index.get(pos);
            let mut where_ = begin_col.get(j);
            while where_ < end_col.get(j) && index.get(where_) != i {
                where_ += 1;
            }
            if where_ == end_col.get(j) || (!value.is_missing() && value.get(pos) != value.get(where_)) {
                ndiff += 1;
            }
        }
    }
    ndiff
}

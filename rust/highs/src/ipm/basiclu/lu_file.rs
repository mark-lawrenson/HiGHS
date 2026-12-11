//! Port of `highs/ipm/basiclu/lu_file.c`, `lu_file.h`: a file of lines stored in
//! one index/value array, with a list giving their order in memory.

use super::lu_def::*;
use super::lu_list::*;

/// Initialize a file with nlines empty lines and memory size fmem.
pub fn lu_file_empty(
    nlines: lu_int,
    mut begin: P<lu_int>,
    mut end: P<lu_int>,
    mut next: P<lu_int>,
    mut prev: P<lu_int>,
    fmem: lu_int,
) {
    begin[nlines] = 0;
    end[nlines] = fmem;
    for i in 0..nlines {
        begin[i] = 0;
        end[i] = 0;
    }
    for i in 0..nlines {
        next[i] = i + 1;
        prev[i + 1] = i;
    }
    next[nlines] = 0;
    prev[0] = nlines;
}

/// Reappend line to the end of the file and leave extra_space after it.
pub fn lu_file_reappend(
    line: lu_int,
    nlines: lu_int,
    mut begin: P<lu_int>,
    mut end: P<lu_int>,
    next: P<lu_int>,
    prev: P<lu_int>,
    mut index: P<lu_int>,
    mut value: P<f64>,
    extra_space: lu_int,
) {
    let fmem = end[nlines];
    let mut used = begin[nlines];
    let mut room = fmem - used;
    let ibeg = begin[line];
    let iend = end[line];
    begin[line] = used;
    debug_assert!(iend - ibeg <= room);
    for pos in ibeg..iend {
        index[used] = index[pos];
        value[used] = value[pos];
        used += 1;
    }
    end[line] = used;
    room = fmem - used;
    debug_assert!(room >= extra_space);
    let _ = room;
    used += extra_space;
    begin[nlines] = used;
    lu_list_move(line, 0, next, prev, nlines, None);
}

/// Compress the file, leaving stretch*nz+pad space after each line.
/// Return the number of entries.
pub fn lu_file_compress(
    nlines: lu_int,
    mut begin: P<lu_int>,
    mut end: P<lu_int>,
    next: P<lu_int>,
    mut index: P<lu_int>,
    mut value: P<f64>,
    stretch: f64,
    pad: lu_int,
) -> lu_int {
    let mut nz: lu_int = 0;
    let mut used: lu_int = 0;
    let mut extra_space: lu_int = 0;
    let mut i = next[nlines];
    while i < nlines {
        let ibeg = begin[i];
        let iend = end[i];
        debug_assert!(ibeg >= used);
        used += extra_space;
        if used > ibeg {
            used = ibeg;
        }
        begin[i] = used;
        for pos in ibeg..iend {
            index[used] = index[pos];
            value[used] = value[pos];
            used += 1;
        }
        end[i] = used;
        extra_space = (stretch * (iend - ibeg) as f64 + pad as f64) as lu_int;
        nz += iend - ibeg;
        i = next[i];
    }
    debug_assert!(used <= begin[nlines]);
    used += extra_space;
    if used > begin[nlines] {
        used = begin[nlines];
    }
    begin[nlines] = used;
    nz
}

/// Count the entries of the row file that are not in the column file (with the
/// same value if value is given).
pub fn lu_file_diff(
    nrow: lu_int,
    begin_row: P<lu_int>,
    end_row: P<lu_int>,
    begin_col: P<lu_int>,
    end_col: P<lu_int>,
    index: P<lu_int>,
    value: P<f64>,
) -> lu_int {
    let mut ndiff = 0;
    for i in 0..nrow {
        for pos in begin_row[i]..end_row[i] {
            let j = index[pos];
            let mut where_ = begin_col[j];
            while where_ < end_col[j] && index[where_] != i {
                where_ += 1;
            }
            if where_ == end_col[j] || (!value.is_null() && value[pos] != value[where_]) {
                ndiff += 1;
            }
        }
    }
    ndiff
}

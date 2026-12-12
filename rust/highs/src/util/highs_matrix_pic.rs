//! Port of `highs/util/HighsMatrixPic.cpp`, `highs/util/HighsMatrixPic.h`.

#[test]
fn rectangular_image_with_partial_pixels() {
    let options = HighsOptions::default();
    let mut bytes = vec![];
    // 899 rows require two rows and two columns per pixel. The last
    // row and column each occupy a partial pixel.
    let mut start = vec![2; 900];
    start[0] = 0;
    start[1] = 1;
    start[899] = 3;
    write_pbm(&options, &mut bytes, 899, 3, &start, &[0, 1, 2]).unwrap();
    let expected = format!(
        "P1\n4 452\n1 1 1 1 \n1 1 0 1 \n{}1 0 1 1 \n1 1 1 1 \n",
        "1 0 0 1 \n".repeat(448)
    );
    assert_eq!(bytes, expected.as_bytes());
}

use crate::io::highs_io::highs_log_user;
use crate::lp_data::{
    h_const::HighsLogType, highs_options::HighsOptions, highs_status::HighsStatus,
};
use crate::util::highs_int::HighsInt;
use std::io::{self, BufWriter, Write};

pub fn write_lp_matrix_pic_to_file(
    options: &HighsOptions,
    fileprefix: &str,
    lp: &crate::lp_data::highs_lp::HighsLp,
) -> HighsStatus {
    write_matrix_pic_to_file(
        options,
        fileprefix,
        lp.num_row_,
        lp.num_col_,
        &lp.a_matrix_.start_,
        &lp.a_matrix_.index_,
    )
}

pub fn write_hessian_pic_to_file(
    options: &HighsOptions,
    fileprefix: &str,
    hessian: &crate::model::highs_hessian::HighsHessian,
) -> HighsStatus {
    write_matrix_pic_to_file(
        options,
        fileprefix,
        hessian.dim_,
        hessian.dim_,
        &hessian.start_,
        &hessian.index_,
    )
}

pub fn write_matrix_pic_to_file(
    options: &HighsOptions,
    fileprefix: &str,
    num_row: HighsInt,
    num_col: HighsInt,
    start: &[HighsInt],
    index: &[HighsInt],
) -> HighsStatus {
    if num_row == 0 || num_col == 0 {
        highs_log_user(
            &options.log_options,
            HighsLogType::kError,
            "Cannot generate image of matrix with a zero dimension\n",
        );
        return HighsStatus::kError;
    }
    let nz = start[num_col as usize] as usize;
    let mut row_start = vec![0; num_row as usize + 1];
    let mut row_index = vec![0; nz];
    for &r in &index[..nz] {
        row_start[r as usize + 1] += 1;
    }
    for r in 0..num_row as usize {
        row_start[r + 1] += row_start[r];
    }
    let mut next = row_start.clone();
    for c in 0..num_col as usize {
        for &r in &index[start[c] as usize..start[c + 1] as usize] {
            row_index[next[r as usize] as usize] = c as HighsInt;
            next[r as usize] += 1;
        }
    }
    write_rmatrix_pic_to_file(
        options, fileprefix, num_row, num_col, &row_start, &row_index,
    )
}

pub fn write_rmatrix_pic_to_file(
    options: &HighsOptions,
    fileprefix: &str,
    num_row: HighsInt,
    num_col: HighsInt,
    start: &[HighsInt],
    index: &[HighsInt],
) -> HighsStatus {
    if fileprefix.is_empty() {
        return HighsStatus::kError;
    }
    let Ok(file) = std::fs::File::create(format!("{fileprefix}.pbm")) else {
        return HighsStatus::kError;
    };
    let mut out = BufWriter::new(file);
    if write_pbm(
        options,
        &mut out,
        num_row as usize,
        num_col as usize,
        start,
        index,
    )
    .and_then(|_| out.flush())
    .is_err()
    {
        return HighsStatus::kError;
    }
    HighsStatus::kOk
}

fn write_pbm(
    options: &HighsOptions,
    out: &mut impl Write,
    rows: usize,
    cols: usize,
    start: &[HighsInt],
    index: &[HighsInt],
) -> io::Result<()> {
    // Reserve a one-pixel border on all four sides of a 1600 x 900 image.
    let dim = cols.div_ceil(1598).max(rows.div_ceil(898)).max(1);
    let width = cols.div_ceil(dim) + 2;
    let depth = rows.div_ceil(dim) + 2;
    highs_log_user(
        &options.log_options,
        HighsLogType::kInfo,
        &format!(
            "Representing matrix sparsity pattern {width}x{depth} .pbm file, mapping entries in square of size {dim} onto one pixel\n"
        ),
    );
    let border = "1 ".repeat(width);
    writeln!(out, "P1\n{width} {depth}\n{border}")?;
    let mut pixels = vec![0; width - 2];
    for from in (0..rows).step_by(dim) {
        let to = (from + dim).min(rows);
        for &c in &index[start[from] as usize..start[to] as usize] {
            pixels[c as usize / dim] = 1;
        }
        write!(out, "1 ")?;
        for value in &pixels {
            write!(out, "{value} ")?;
        }
        writeln!(out, "1 ")?;
        pixels.fill(0);
    }
    writeln!(out, "{border}")
}

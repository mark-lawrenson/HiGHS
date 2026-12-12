//! Port of `highs/util/HFactorUtils.cpp`.
use crate::io::highs_io::c_format_g;
use crate::util::h_factor::HFactor;
use crate::util::h_factor_const::*;
use crate::util::highs_int::HighsInt;
use std::fmt::Display;
use std::io::{self, Write};

fn write_vector(
    out: &mut impl Write,
    name: &str,
    capacity: usize,
    entries: impl ExactSizeIterator<Item = impl Display>,
) -> io::Result<()> {
    write!(out, "{name:<12}: siz {:4}; cap {capacity:4}: ", entries.len())?;
    for (i, value) in entries.enumerate() {
        if i > 0 && i % 10 == 0 {
            write!(out, "\n                                  ")?;
        }
        write!(out, "{value:>11} ")?;
    }
    writeln!(out)
}

impl HFactor {
    pub fn invalid_a_matrix_action(&mut self) {
        self.a_matrix_valid = false;
        self.refactor_info_.clear();
    }

    pub fn report_lu(&self, l_u_or_both: HighsInt, full: bool) {
        self.write_lu(&mut io::stdout().lock(), l_u_or_both, full).unwrap();
    }

    fn write_lu(&self, out: &mut impl Write, l_u_or_both: HighsInt, full: bool) -> io::Result<()> {
        if !(kReportLuJustL..=kReportLuBoth).contains(&l_u_or_both) {
            return Ok(());
        }
        let ints = |out: &mut _, name: &str, v: &Vec<HighsInt>| write_vector(out, name, v.capacity(), v.iter());
        let doubles = |out: &mut _, name: &str, v: &Vec<f64>| {
            write_vector(out, name, v.capacity(), v.iter().map(|&x| c_format_g(x, 4)))
        };
        let suffix = if full { " - full" } else { "" };
        if l_u_or_both & kReportLuJustL != 0 {
            writeln!(out, "L{suffix}:")?;
            if full {
                ints(out, "l_pivot_lookup", &self.l_pivot_lookup)?;
                ints(out, "l_pivot_index", &self.l_pivot_index)?;
            }
            ints(out, "l_start", &self.l_start)?;
            ints(out, "l_index", &self.l_index)?;
            doubles(out, "l_value", &self.l_value)?;
            if full {
                ints(out, "lr_start", &self.lr_start)?;
                ints(out, "lr_index", &self.lr_index)?;
                doubles(out, "lr_value", &self.lr_value)?;
            }
        }
        if l_u_or_both & kReportLuJustU != 0 {
            writeln!(out, "U{suffix}:")?;
            if full {
                ints(out, "u_pivot_lookup", &self.u_pivot_lookup)?;
            }
            ints(out, "u_pivot_index", &self.u_pivot_index)?;
            doubles(out, "u_pivot_value", &self.u_pivot_value)?;
            ints(out, "u_start", &self.u_start)?;
            if full {
                ints(out, "u_last_p", &self.u_last_p)?;
            }
            ints(out, "u_index", &self.u_index)?;
            doubles(out, "u_value", &self.u_value)?;
            if full {
                ints(out, "ur_start", &self.ur_start)?;
                ints(out, "ur_lastp", &self.ur_lastp)?;
                ints(out, "ur_space", &self.ur_space)?;
                for (row, (&start, &end)) in self.ur_start.iter().zip(&self.ur_lastp).enumerate() {
                    if start >= end {
                        continue;
                    }
                    write!(out, "UR    Row {row:2}: ")?;
                    for i in start..end {
                        write!(out, "{:11} ", self.ur_index[i as usize])?;
                    }
                    write!(out, "\n              ")?;
                    for i in start..end {
                        write!(out, "{:>11} ", c_format_g(self.ur_value[i as usize], 4))?;
                    }
                    writeln!(out)?;
                }
            }
        }
        if l_u_or_both == kReportLuBoth && full {
            doubles(out, "pf_pivot_value", &self.pf_pivot_value)?;
            ints(out, "pf_pivot_index", &self.pf_pivot_index)?;
            ints(out, "pf_start", &self.pf_start)?;
            ints(out, "pf_index", &self.pf_index)?;
            doubles(out, "pf_value", &self.pf_value)?;
        }
        Ok(())
    }

    // A standalone slice exposes only its length. The LU report has the
    // owning vectors and passes their allocated capacities instead.
    pub fn report_int_vector(&self, name: &str, entry: &[HighsInt]) {
        write_vector(&mut io::stdout().lock(), name, entry.len(), entry.iter()).unwrap();
    }

    pub fn report_double_vector(&self, name: &str, entry: &[f64]) {
        let values = entry.iter().map(|&x| c_format_g(x, 4));
        write_vector(&mut io::stdout().lock(), name, entry.len(), values).unwrap();
    }

    pub fn report_asm(&self) {
        self.write_asm(&mut io::stdout().lock()).unwrap();
    }

    fn write_asm(&self, out: &mut impl Write) -> io::Result<()> {
        for count in 1..=self.num_row {
            let mut col = self.col_link_first[count as usize];
            while col >= 0 {
                let j = col as usize;
                let min_pivot = self.mc_min_pivot[j];
                let start = self.mc_start[j];
                let end = start + self.mc_count_a[j];
                writeln!(
                    out,
                    "Col {j:4}: count = {count:2}; min_pivot = {:>10}; [{start:4}, {end:4})",
                    c_format_g(min_pivot, 4)
                )?;
                for k in start..end {
                    let row = self.mc_index[k as usize];
                    let value = self.mc_value[k as usize];
                    let row_count = self.mr_count[row as usize];
                    let merit = (count - 1) as f64 * (row_count - 1) as f64;
                    let ok = if value.abs() >= min_pivot { "OK" } else { "" };
                    writeln!(
                        out,
                        "   Row {row:4}; Count = {row_count:2}; Merit = {:>11}; Value = {:>11}: {ok}",
                        c_format_g(merit, 4),
                        c_format_g(value, 4)
                    )?;
                }
                col = self.col_link_next[j];
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_l_includes_empty_vectors_and_capacity() {
        let mut factor = HFactor::default();
        factor.l_start = Vec::with_capacity(13);
        factor.l_start.extend([0, 2]);
        let mut out = Vec::new();
        factor.write_lu(&mut out, 0, true).unwrap();
        factor.write_lu(&mut out, kReportLuJustL, false).unwrap();
        assert_eq!(
            out,
            b"L:\n\
            l_start     : siz    2; cap   13:           0           2 \n\
            l_index     : siz    0; cap    0: \n\
            l_value     : siz    0; cap    0: \n"
        );
    }

    #[test]
    fn full_lu_reports_only_used_row_entries_and_includes_updates() {
        let mut factor = HFactor::default();
        factor.ur_start = vec![0, 0, 3];
        factor.ur_lastp = vec![0, 2];
        factor.ur_index = vec![3, 9, 77];
        factor.ur_value = vec![1e-5, 1.23456, 77.];
        let mut out = Vec::new();
        factor.write_lu(&mut out, kReportLuBoth, true).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("L - full:\nl_pivot_lookup: siz    0; cap    0: \n"));
        assert!(text.contains("U - full:\nu_pivot_lookup: siz    0; cap    0: \n"));
        assert!(text.contains(
            "UR    Row  1:           3           9 \n                    1e-05       1.235 \npf_pivot_value:"
        ));
        assert_eq!(text.matches("UR    Row").count(), 1);
        assert!(text.ends_with("pf_value    : siz    0; cap    0: \n"));
    }

    #[test]
    fn active_matrix_reports_absolute_pivot_threshold_and_merit() {
        let mut factor = HFactor::default();
        factor.num_row = 2;
        factor.col_link_first = vec![-1, -1, 0];
        factor.col_link_next = vec![-1];
        factor.mc_start = vec![0];
        factor.mc_count_a = vec![2];
        factor.mc_min_pivot = vec![0.5];
        factor.mc_index = vec![0, 1];
        factor.mc_value = vec![-0.5, 0.4];
        factor.mr_count = vec![2, 1];
        let mut out = Vec::new();
        factor.write_asm(&mut out).unwrap();
        assert_eq!(
            out,
            concat!(
                "Col    0: count =  2; min_pivot =        0.5; [   0,    2)\n",
                "   Row    0; Count =  2; Merit =           1; Value =        -0.5: OK\n",
                "   Row    1; Count =  1; Merit =           0; Value =         0.4: \n",
            )
            .as_bytes()
        );
    }
}

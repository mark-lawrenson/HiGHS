//! Port of `highs/io/FilereaderLp.cpp`, `highs/io/FilereaderLp.h`.

use crate::io::filereader::{Filereader, FilereaderRetcode};
use crate::io::highs_io::{c_format_g, highs_log_user};
use crate::lp_data::h_const::{HighsLogType, HighsVarType::*, ObjSense, kHighsInf as INF};
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::model::highs_model::HighsModel;
use std::fs::File;
use std::io::{self, BufWriter, Write};

#[derive(Default)]
pub struct FilereaderLp {}

impl Filereader for FilereaderLp {
    fn read_model_from_file(
        &mut self,
        options: &HighsOptions,
        filename: &str,
        model: &mut HighsModel,
    ) -> FilereaderRetcode {
        super::lp_reader::read_lp_file(&options.log_options, filename, model)
    }
    fn write_model_to_file(
        &mut self,
        options: &HighsOptions,
        filename: &str,
        model: &HighsModel,
    ) -> HighsStatus {
        if !model.lp_.ok_names() {
            return HighsStatus::kError;
        }
        let Ok(file) = File::create(filename) else {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!("Cannot open file {filename}\n"),
            );
            return HighsStatus::kError;
        };
        let mut writer = LpWriter {
            file: BufWriter::new(file),
            linelength: 0,
        };
        if let Err(e) = writer.write_model(model) {
            highs_log_user(
                &options.log_options,
                HighsLogType::kError,
                &format!("Error writing {filename}: {e}\n"),
            );
            return HighsStatus::kError;
        }
        HighsStatus::kOk
    }
}

const LP_MAX_LINE_LENGTH: usize = 560;
struct LpWriter {
    file: BufWriter<File>,
    linelength: usize,
}
impl LpWriter {
    fn write_to_file(&mut self, token: &str) -> io::Result<()> {
        if self.linelength + token.len() >= LP_MAX_LINE_LENGTH {
            self.line_end()?;
        }
        self.linelength += token.len();
        self.file
            .write_all(&token.as_bytes()[..token.len().min(LP_MAX_LINE_LENGTH)])
    }
    fn line_end(&mut self) -> io::Result<()> {
        self.linelength = 0;
        self.file.write_all(b"\n")
    }
    fn value(&mut self, value: f64, force_plus: bool) -> io::Result<()> {
        let sign = if force_plus && !value.is_sign_negative() {
            "+"
        } else {
            ""
        };
        self.write_to_file(&format!(" {sign}{}", c_format_g(value, 17)))
    }
    fn var(&mut self, name: &str) -> io::Result<()> {
        self.write_to_file(&format!(" {name}"))
    }
    fn write_model(&mut self, model: &HighsModel) -> io::Result<()> {
        let lp = &model.lp_;
        let a = lp.a_matrix_.get_rowwise();
        let names = &lp.col_names_;
        self.write_to_file("\\ File written by HiGHS .lp file handler")?;
        self.line_end()?;
        self.write_to_file(if lp.sense_ == ObjSense::kMinimize {
            "min"
        } else {
            "max"
        })?;
        self.line_end()?;
        self.write_to_file(" obj:")?;
        for (i, &cost) in lp.col_cost_.iter().enumerate() {
            if cost != 0. {
                self.value(cost, true)?;
                self.var(&names[i])?;
            }
        }
        self.write_to_file(" ")?;
        if model.is_qp() {
            self.write_to_file("+ [")?;
            let q = &model.hessian_;
            for i in 0..lp.num_col_ as usize {
                for j in q.start_[i] as usize..q.start_[i + 1] as usize {
                    let row = q.index_[j] as usize;
                    if i > row {
                        continue;
                    }
                    let mut coef = q.value_[j];
                    if i != row {
                        coef *= 2.;
                    }
                    if coef != 0. {
                        self.value(coef, true)?;
                        self.var(&names[i])?;
                        self.write_to_file(" *")?;
                        self.var(&names[row])?;
                    }
                }
            }
            self.write_to_file("  ]/2 ")?;
        }
        if lp.offset_ != 0. {
            self.value(lp.offset_, true)?;
        }
        self.line_end()?;
        self.write_to_file("st")?;
        self.line_end()?;
        for i in 0..lp.num_row_ as usize {
            let lo = lp.row_lower_[i];
            let up = lp.row_upper_[i];
            let boxed = lo > -INF && up < INF;
            let mut row = |suffix: &str, op: &str, rhs: f64| -> io::Result<()> {
                self.var(&lp.row_names_[i])?;
                self.write_to_file(suffix)?;
                for j in a.start_[i] as usize..a.start_[i + 1] as usize {
                    self.value(a.value_[j], true)?;
                    self.var(&names[a.index_[j] as usize])?;
                }
                self.write_to_file(op)?;
                self.value(rhs, true)?;
                self.line_end()
            };
            if lo == up {
                row(":", " =", lo)?;
            } else {
                if lo > -INF {
                    row(if boxed { "lo:" } else { ":" }, " >=", lo)?;
                }
                if up < INF {
                    row(if boxed { "up:" } else { ":" }, " <=", up)?;
                }
            }
        }
        self.write_to_file("bounds")?;
        self.line_end()?;
        for (i, name) in names.iter().enumerate() {
            let lo = lp.col_lower_[i];
            let up = lp.col_upper_[i];
            if lo == 0. && up == INF {
                continue;
            }
            if lo <= -INF && up >= INF {
                self.var(name)?;
                self.write_to_file(" free")?;
            } else if lo == up {
                self.var(name)?;
                self.write_to_file(" =")?;
                self.value(up, false)?;
            } else {
                if lo != 0. {
                    self.value(lo, false)?;
                    self.write_to_file(" <=")?;
                }
                self.var(name)?;
                if up < INF {
                    self.write_to_file(" <=")?;
                    self.value(up, false)?;
                }
            }
            self.line_end()?;
        }
        if !lp.integrality_.is_empty() {
            for section in ["bin", "gen", "semi"] {
                self.write_to_file(section)?;
                self.line_end()?;
                for (i, &kind) in lp.integrality_.iter().enumerate() {
                    let binary = lp.col_lower_[i] == 0. && lp.col_upper_[i] == 1.;
                    let include = match section {
                        "bin" => kind == kInteger && binary,
                        "gen" => kind == kSemiInteger || (kind == kInteger && !binary),
                        _ => matches!(kind, kSemiContinuous | kSemiInteger),
                    };
                    if include {
                        self.var(&names[i])?;
                        self.line_end()?;
                    }
                }
            }
        }
        self.write_to_file("end")?;
        self.line_end()?;
        self.file.flush()
    }
}

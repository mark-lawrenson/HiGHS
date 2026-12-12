//! Port of `highs/io/Filereader.cpp`, `highs/io/Filereader.h`.

use crate::io::filereader_lp::FilereaderLp;
use crate::io::filereader_mps::FilereaderMps;
use crate::io::highs_io::{get_filename_ext, highs_log_user, HighsLogOptions};
use crate::lp_data::h_const::HighsLogType;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::model::highs_model::HighsModel;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilereaderRetcode {
    kOk = 0,
    kWarning = 1,
    kFileNotFound = 2,
    kParserError = 3,
    kNotImplemented = 4,
    kTimeout,
}

pub trait Filereader {
    fn read_model_from_file(&mut self, options: &HighsOptions, filename: &str, model: &mut HighsModel)
        -> FilereaderRetcode;
    fn write_model_to_file(&mut self, options: &HighsOptions, filename: &str, model: &HighsModel) -> HighsStatus;
}

/// Like zstr, detect compression from the stream, independently of the extension.
pub(crate) fn open_input(filename: &str) -> std::io::Result<Box<dyn std::io::Read>> {
    use flate2::bufread::{MultiGzDecoder, ZlibDecoder};
    use std::io::{BufRead, BufReader, Error, ErrorKind};
    let mut input = BufReader::new(std::fs::File::open(filename)?);
    match input.fill_buf()? {
        [0x1f, 0x8b, ..] => {
            let mut gzip = MultiGzDecoder::new(input);
            // miniz reports only a generic error for the reserved DEFLATE block type.
            if gzip.header().is_some() && gzip.get_mut().fill_buf()?.first().is_some_and(|b| b & 6 == 6) {
                return Err(Error::new(ErrorKind::InvalidData, "invalid block type"));
            }
            Ok(Box::new(gzip))
        }
        [0x78, 0x01 | 0x9c | 0xda, ..] => Ok(Box::new(ZlibDecoder::new(input))),
        _ => Ok(Box::new(input)),
    }
}

/// `Filereader::getFilereader`
pub fn get_filereader(_log_options: &HighsLogOptions, filename: &str) -> Option<Box<dyn Filereader>> {
    let extension = get_filename_ext(filename.strip_suffix(".gz").unwrap_or(filename));
    let lower_case_extension = extension.to_ascii_lowercase();
    if lower_case_extension == "mps" {
        Some(Box::new(FilereaderMps::default()))
    } else if lower_case_extension == "lp" {
        Some(Box::new(FilereaderLp::default()))
    } else {
        None
    }
}

/// `interpretFilereaderRetcode`
pub fn interpret_filereader_retcode(log_options: &HighsLogOptions, filename: &str, code: FilereaderRetcode) {
    match code {
        FilereaderRetcode::kOk | FilereaderRetcode::kWarning => {}
        FilereaderRetcode::kFileNotFound => {
            highs_log_user(log_options, HighsLogType::kError, &format!("File {} not found\n", filename))
        }
        FilereaderRetcode::kParserError => {
            highs_log_user(log_options, HighsLogType::kError, &format!("Parser error reading {}\n", filename))
        }
        FilereaderRetcode::kNotImplemented => {
            highs_log_user(log_options, HighsLogType::kError, &format!("Parser not implemented for {}", filename))
        }
        FilereaderRetcode::kTimeout => highs_log_user(log_options, HighsLogType::kError, "Parser reached timeout\n"),
    }
}

/// `extractModelName`
pub fn extract_model_name(filename: &str) -> String {
    let mut name = filename.to_string();
    if let Some(found) = name.rfind(['/', '\\']) {
        name = name[found + 1..].to_string();
    }
    let Some(mut found) = name.rfind('.') else { return name };
    if &name[found + 1..] == "gz" {
        name.truncate(found);
        match name.rfind('.') {
            Some(f) => found = f,
            None => return name,
        }
    }
    name.truncate(found);
    name
}

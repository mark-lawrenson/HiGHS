//! Port of `highs/io/FilereaderMps.cpp`, `highs/io/FilereaderMps.h`.

use crate::io::filereader::{Filereader, FilereaderRetcode};
use crate::io::h_mps_ff::{FreeFormatParserReturnCode, HMpsFF};
use crate::io::highs_io::highs_log_user;
use crate::io::hmpsio::{read_mps, write_model_as_mps};
use crate::lp_data::h_const::{kHighsInf, HighsLogType};
use crate::lp_data::highs_model_utils::has_names_with_spaces;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::model::highs_model::HighsModel;

#[derive(Default)]
pub struct FilereaderMps {}

impl Filereader for FilereaderMps {
    fn read_model_from_file(&mut self, options: &HighsOptions, filename: &str, model: &mut HighsModel)
        -> FilereaderRetcode {
        // if free format parser
        // Parse file and return status.
        if options.mps_parser_type_free {
            let mut parser = HMpsFF::new(&options.log_options);
            if options.time_limit < kHighsInf && options.time_limit > 0.0 {
                parser.time_limit_ = options.time_limit;
            }

            let result = parser.load_problem(filename, model);
            match result {
                FreeFormatParserReturnCode::kSuccess => {
                    model.lp_.ensure_colwise();
                    debug_assert!(!model.lp_.objective_name_.is_empty());
                    return if parser.warning_issued_ { FilereaderRetcode::kWarning } else { FilereaderRetcode::kOk };
                }
                FreeFormatParserReturnCode::kParserError => return FilereaderRetcode::kParserError,
                FreeFormatParserReturnCode::kFileNotFound => return FilereaderRetcode::kFileNotFound,
                FreeFormatParserReturnCode::kFixedFormat => {
                    highs_log_user(
                        &options.log_options,
                        HighsLogType::kWarning,
                        "Free format reader has detected row name with spaces: switching to fixed format parser\n",
                    );
                }
                FreeFormatParserReturnCode::kTimeout => {
                    highs_log_user(
                        &options.log_options,
                        HighsLogType::kWarning,
                        "Free format reader reached time_limit while parsing the input file\n",
                    );
                    return FilereaderRetcode::kTimeout;
                }
            }
        }

        // else use fixed format parser
        let mut warning_issued = false;
        let lp = &mut model.lp_;
        let hessian = &mut model.hessian_;
        let mut return_code = read_mps(
            &options.log_options,
            filename,
            -1,
            -1,
            &mut lp.num_row_,
            &mut lp.num_col_,
            &mut lp.sense_,
            &mut lp.offset_,
            &mut lp.a_matrix_.start_,
            &mut lp.a_matrix_.index_,
            &mut lp.a_matrix_.value_,
            &mut lp.col_cost_,
            &mut lp.col_lower_,
            &mut lp.col_upper_,
            &mut lp.row_lower_,
            &mut lp.row_upper_,
            &mut lp.integrality_,
            &mut lp.objective_name_,
            &mut lp.col_names_,
            &mut lp.row_names_,
            &mut hessian.dim_,
            &mut hessian.start_,
            &mut hessian.index_,
            &mut hessian.value_,
            &mut lp.cost_row_location_,
            &mut warning_issued,
            options.keep_n_rows,
        );
        if return_code == FilereaderRetcode::kOk {
            lp.ensure_colwise();
        }
        // Comment on existence of names with spaces
        has_names_with_spaces(&options.log_options, lp);
        // Fixed format was used so issue a warning if free format was asked for
        warning_issued = options.mps_parser_type_free || warning_issued;
        if return_code == FilereaderRetcode::kOk && warning_issued {
            return_code = FilereaderRetcode::kWarning;
        }
        return_code
    }

    fn write_model_to_file(&mut self, options: &HighsOptions, filename: &str, model: &HighsModel) -> HighsStatus {
        debug_assert!(model.lp_.a_matrix_.is_colwise());
        write_model_as_mps(options, filename, model, options.mps_parser_type_free)
    }
}

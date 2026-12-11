//! Port of `highs/io/FilereaderLp.cpp`, `highs/io/FilereaderLp.h`.

use crate::io::filereader::{Filereader, FilereaderRetcode};
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::model::highs_model::HighsModel;

#[derive(Default)]
pub struct FilereaderLp {}

impl Filereader for FilereaderLp {
    fn read_model_from_file(&mut self, options: &HighsOptions, filename: &str, model: &mut HighsModel)
        -> FilereaderRetcode {
        todo!()
    }
    fn write_model_to_file(&mut self, options: &HighsOptions, filename: &str, model: &HighsModel) -> HighsStatus {
        todo!()
    }
}

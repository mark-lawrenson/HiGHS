//! Port of `highs/util/HighsMatrixPic.cpp`, `highs/util/HighsMatrixPic.h`.

// Signatures added by api (Highs::passModel calls them when
// write_matrix_image / write_hessian_image are set); util ports the bodies.
pub fn write_lp_matrix_pic_to_file(
    options: &crate::lp_data::highs_options::HighsOptions,
    fileprefix: &str,
    lp: &crate::lp_data::highs_lp::HighsLp,
) -> crate::lp_data::highs_status::HighsStatus {
    todo!()
}

pub fn write_hessian_pic_to_file(
    options: &crate::lp_data::highs_options::HighsOptions,
    fileprefix: &str,
    hessian: &crate::model::highs_hessian::HighsHessian,
) -> crate::lp_data::highs_status::HighsStatus {
    todo!()
}

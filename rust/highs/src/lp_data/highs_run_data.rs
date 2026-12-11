//! Port of `highs/lp_data/HighsRunData.cpp`, `highs/lp_data/HighsRunData.h`.

// A stand-in added by the api thread so that `Highs` can hold a `run_data_`; the
// api-checks thread owns this file and replaces it with the real struct.
#[derive(Clone, Debug, Default)]
pub struct HighsRunData {}

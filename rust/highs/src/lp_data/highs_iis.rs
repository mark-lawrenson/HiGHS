//! Port of `highs/lp_data/HighsIis.cpp`, `highs/lp_data/HighsIis.h`.

// A stand-in added by the api thread so that `Highs` can hold an `iis_`; the
// api-checks thread owns this file and replaces it with the real struct.
#[derive(Clone, Debug, Default)]
pub struct HighsIis {}

impl HighsIis {
    /// Resets the stand-in; api-checks replaces it with `HighsIis::clear`.
    pub fn clear(&mut self) {
        *self = HighsIis::default();
    }
}

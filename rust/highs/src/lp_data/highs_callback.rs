//! Port of `highs/lp_data/HighsCallback.cpp`, `highs/lp_data/HighsCallback.h`.

// Stand-ins added by the api thread for the signatures of Highs::setCallback; the
// api-checks thread owns this file and replaces them with the real types (the
// function type as api-checks proposed it).
use std::ffi::c_void;

#[derive(Clone, Debug, Default)]
pub struct HighsCallbackOutput {}

#[derive(Clone, Debug, Default)]
pub struct HighsCallbackInput {}

pub type HighsCallbackFunctionType =
    Box<dyn FnMut(i32, &str, &HighsCallbackOutput, &mut HighsCallbackInput, *mut c_void)>;

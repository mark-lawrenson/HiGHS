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

// Placeholder declared by mip-core so that its types compile; api-checks
// owns this file and replaces it with the real declarations.
pub type ExternalMipSolutionQueryOrigin = crate::util::highs_int::HighsInt;
pub const kExternalMipSolutionQueryOriginAfterSetup: ExternalMipSolutionQueryOrigin = 0;
pub const kExternalMipSolutionQueryOriginBeforeDive: ExternalMipSolutionQueryOrigin = 1;
pub const kExternalMipSolutionQueryOriginEvaluateRootNode0: ExternalMipSolutionQueryOrigin = 2;
pub const kExternalMipSolutionQueryOriginEvaluateRootNode1: ExternalMipSolutionQueryOrigin = 3;
pub const kExternalMipSolutionQueryOriginEvaluateRootNode2: ExternalMipSolutionQueryOrigin = 4;
pub const kExternalMipSolutionQueryOriginEvaluateRootNode3: ExternalMipSolutionQueryOrigin = 5;
pub const kExternalMipSolutionQueryOriginEvaluateRootNode4: ExternalMipSolutionQueryOrigin = 6;

// Placeholder declared by mip-core so that its types compile; api-checks
// owns this file and replaces it with the real struct.
#[derive(Default)]
pub struct HighsCallback {}

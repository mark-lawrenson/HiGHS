//! Port of `extern/HighsExtrasExternalDeps.cpp`, `extern/HighsExtrasExternalDeps.h`
//! and the parts of `extern/HighsExtrasApiBinding.h` that remain in Rust.
//!
//! In C++ the extras are a library that is loaded at run time or linked, and
//! its functions are reached through a table of function pointers. In Rust they
//! are ported and built in, so each feature calls the port directly.
use crate::highs_api::highs_external_api::Feature;

/// `HighsExtrasFeatureInfo`: who provides a feature, its version and licence.
#[derive(Clone, Copy, Debug)]
pub struct HighsExtrasFeatureInfo {
    pub provider: &'static str,
    pub version: &'static str,
    pub license: &'static str,
    pub enabled: bool,
}

const __hipo_enabled: bool = true;

// feature details need to be compiled into library for runtime access
pub static extras_feature_info: [HighsExtrasFeatureInfo; 5] = [
    HighsExtrasFeatureInfo { provider: "SuiteSparse AMD", version: "7.12.1+", license: "BSD-3-Clause", enabled: __hipo_enabled },
    // The BLAS subset HiPO uses, ported to Rust from the reference BLAS
    HighsExtrasFeatureInfo { provider: "Reference BLAS (HiGHS Rust port)", version: "3.12.1", license: "BSD-3-Clause", enabled: __hipo_enabled },
    HighsExtrasFeatureInfo { provider: "METIS-GKlib", version: "5.2.1+", license: "Apache-2.0", enabled: __hipo_enabled },
    HighsExtrasFeatureInfo { provider: "SPARSEPAK", version: "unversioned+", license: "MIT", enabled: __hipo_enabled },
    HighsExtrasFeatureInfo { provider: "QDLDL", version: "unversioned+", license: "Apache-2.0", enabled: __hipo_enabled },
];

macro_rules! extras_feature {
    ($ty:ident, $index:expr, $name:expr) => {
        pub struct $ty;
        impl Feature for $ty {
            fn name() -> &'static str {
                $name
            }
            fn get_info() -> Option<&'static HighsExtrasFeatureInfo> {
                Some(&extras_feature_info[$index])
            }
        }
    };
}

extras_feature!(amd, 0, "amd");
extras_feature!(blas, 1, "blas");
extras_feature!(metis, 2, "metis");
extras_feature!(rcm, 3, "rcm");
extras_feature!(qdldl, 4, "qdldl");

impl blas {
    pub fn get_info() -> Option<&'static HighsExtrasFeatureInfo> {
        <blas as Feature>::get_info()
    }
    // Returns the number of threads used by OpenBLAS after setting them, or -1
    // if OpenBLAS is not used: the Rust BLAS is not OpenBLAS.
    pub fn openblas_set_num_threads(num_threads: i32) -> i32 {
        crate::ext::blas::myblas::highs_openblas_set_num_threads(num_threads)
    }
}

// define feature sets
pub type hipo = (amd, blas, metis, rcm, qdldl);
pub type extrasAll = (hipo,);

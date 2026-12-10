//! Port of `highs/HighsExternalDeps.cpp`, `highs/HighsExternalDeps.h`.
use crate::ext::highs_extras_external_deps::{HighsExtrasFeatureInfo, extrasAll};
use crate::highs_api::highs_external_api::Feature;

// zlib is not a dependency of the Rust port (yet), and there is no CUDA.
const __zlib_enabled: bool = false;
const __cuda_enabled: bool = false;
const ZLIB_VERSION: &str = "unknown";

pub static highs_family_info_: [HighsExtrasFeatureInfo; 4] = [
    HighsExtrasFeatureInfo { provider: "pdqsort", version: "git:b1ef26a", license: "Zlib", enabled: true },
    HighsExtrasFeatureInfo { provider: "zstr", version: "1.0.6", license: "MIT", enabled: __zlib_enabled },
    HighsExtrasFeatureInfo { provider: "ZLIB", version: ZLIB_VERSION, license: "Zlib", enabled: __zlib_enabled },
    HighsExtrasFeatureInfo {
        provider: "NVIDIA Driver API",
        version: "runtime",
        license: "N/A (not redistributed)",
        enabled: __cuda_enabled,
    },
];

macro_rules! highs_feature {
    ($ty:ident, $index:expr, $name:expr) => {
        pub struct $ty;
        impl Feature for $ty {
            fn name() -> &'static str {
                $name
            }
            fn get_info() -> Option<&'static HighsExtrasFeatureInfo> {
                Some(&highs_family_info_[$index])
            }
        }
    };
}

highs_feature!(pdqsort, 0, "pdqsort");
highs_feature!(zstr, 1, "zstr");
highs_feature!(zlib, 2, "zlib");
highs_feature!(cuda, 3, "cuda");

// define feature sets
pub type all = (extrasAll, pdqsort, zstr, zlib, cuda);

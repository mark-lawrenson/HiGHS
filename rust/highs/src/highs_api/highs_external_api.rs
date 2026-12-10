//! Port of `highs/HighsExternalApi.cpp`, `highs/HighsExternalApi.h`.
//!
//! Manages access to optional external dependencies. The C++ loads them from a
//! shared library or links them; the Rust port has them built in, which is the
//! C++ without `HIGHS_SHARED_EXTRAS_LIBRARY`.
use std::collections::BTreeSet;
use std::sync::OnceLock;

use crate::ext::highs_extras_external_deps::HighsExtrasFeatureInfo;
use crate::util::stringutil::HighsTextTable;

/// The `HighsExtras` namespace: the features and feature sets.
pub mod highs_extras {
    pub use super::{Feature, FeatureTraits};
    pub use crate::ext::highs_extras_external_deps::{amd, blas, extrasAll, hipo, metis, qdldl, rcm};
    pub use crate::highs_api::highs_external_deps::{all, cuda, pdqsort, zlib, zstr};
}

/// A single feature: `feature_base` with its name.
pub trait Feature {
    fn name() -> &'static str;
    fn get_info() -> Option<&'static HighsExtrasFeatureInfo>;
}

/// `feature_traits`: a feature, or a set of them (`require<...>`, a tuple here).
pub trait FeatureTraits {
    fn is_available() -> bool;
    fn append_notice_rows(table: &mut HighsTextTable<4>);
    fn append_missing_names(names: &mut BTreeSet<String>);
}

impl<F: Feature> FeatureTraits for F {
    fn is_available() -> bool {
        F::get_info().is_some_and(|info| info.enabled)
    }

    fn append_notice_rows(table: &mut HighsTextTable<4>) {
        if Self::is_available() {
            let info = F::get_info().unwrap();
            let row = [F::name().to_string(), info.provider.to_string(), info.version.to_string(), info.license.to_string()];
            table.add_row(row);
        }
    }

    fn append_missing_names(names: &mut BTreeSet<String>) {
        if !Self::is_available() {
            names.insert(F::name().to_string());
        }
    }
}

macro_rules! tuple_traits {
    ($($t:ident),+) => {
        impl<$($t: FeatureTraits),+> FeatureTraits for ($($t,)+) {
            fn is_available() -> bool {
                true $(&& $t::is_available())+
            }
            fn append_notice_rows(table: &mut HighsTextTable<4>) {
                $($t::append_notice_rows(table);)+
            }
            fn append_missing_names(names: &mut BTreeSet<String>) {
                $($t::append_missing_names(names);)+
            }
        }
    };
}
tuple_traits!(A);
tuple_traits!(A, B);
tuple_traits!(A, B, C);
tuple_traits!(A, B, C, D);
tuple_traits!(A, B, C, D, E);

pub struct HighsExternalApi {
    status_: String,
}

impl HighsExternalApi {
    pub fn instance() -> &'static HighsExternalApi {
        static INSTANCE: OnceLock<HighsExternalApi> = OnceLock::new();
        INSTANCE.get_or_init(|| HighsExternalApi { status_: "Extras: Built in".to_string() })
    }

    // unloads but does not allow reloading without reset(): nothing to do
    // when the extras are built in
    pub fn unload() {}
    pub fn reset() {}

    pub fn try_load(directory: &str, search_if_empty: bool) -> bool {
        Self::instance();
        true
    }

    pub fn get_load_status() -> String {
        Self::instance().status_.clone()
    }

    pub fn is_available<F: FeatureTraits>() -> bool {
        Self::try_load("", true);
        F::is_available()
    }

    pub fn third_party_notice_header() -> String {
        "Includes third-party software components, see THIRD_PARTY_NOTICES.md for full details".to_string()
    }

    pub fn get_third_party_notice<F: FeatureTraits>() -> String {
        Self::try_load("", true);
        let headers = ["key".to_string(), "name".to_string(), "version".to_string(), "license".to_string()];
        let mut table = HighsTextTable::<4>::new(headers);
        F::append_notice_rows(&mut table);

        table.sort_rows::<0>(); // sort by key for consistent ordering
        String::from("Third-party components:\n\n") + &table.render("  ")
    }

    pub fn get_missing_features<F: FeatureTraits>() -> String {
        Self::try_load("", true);
        let mut names = BTreeSet::new();
        F::append_missing_names(&mut names);
        names.into_iter().collect::<Vec<_>>().join(", ")
    }
}

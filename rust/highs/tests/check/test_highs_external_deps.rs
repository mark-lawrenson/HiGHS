//! Port of `check/TestHighsExternalDeps.cpp`.
//!
//! `HighsExternalDeps-reload` is not ported: it tests loading the extras as a
//! shared library (`HIGHS_SHARED_EXTRAS_LIBRARY`), and in Rust they are built in.
use highs::highs_api::highs_external_api::{HighsExternalApi, highs_extras};
use highs::util::stringutil::is_substring_case;

// Verifies whether all features are available. If so, checks provider metadata
// for BLAS, otherwise checks for a non-empty missing-features summary
#[test]
fn highs_external_deps() {
    let all_available = HighsExternalApi::is_available::<highs_extras::all>();
    let status = HighsExternalApi::get_load_status();
    assert!(!status.is_empty());

    if all_available {
        assert!(!highs_extras::blas::get_info().unwrap().provider.is_empty());
    } else {
        assert!(!HighsExternalApi::get_missing_features::<highs_extras::all>().is_empty());
    }
}

// Verifies that the notice header points to the full notice document
#[test]
fn highs_external_deps_third_party_notice_header() {
    let header = HighsExternalApi::third_party_notice_header();
    assert!(header.contains("THIRD_PARTY_NOTICES.md"));
}

// Verifies table-style summary for all compiled features
#[test]
fn highs_external_deps_get_third_party_notice_all() {
    let notice = HighsExternalApi::get_third_party_notice::<highs_extras::all>();

    assert!(notice.contains("Third-party components"));
    assert!(notice.contains("key"));
    assert!(notice.contains("license"));

    if HighsExternalApi::is_available::<highs_extras::pdqsort>() {
        assert!(notice.contains("pdqsort"));
    } else {
        assert!(!notice.contains("pdqsort"));
    }
}

// Verifies table-style summary for the HiPO feature set
#[test]
fn highs_external_deps_get_third_party_notice_hipo() {
    let notice = HighsExternalApi::get_third_party_notice::<highs_extras::hipo>();

    assert!(notice.contains("Third-party components"));
    assert!(notice.contains("key"));

    if HighsExternalApi::is_available::<highs_extras::hipo>() {
        assert!(notice.contains("amd"));
        assert!(notice.contains("blas"));
        assert!(notice.contains("metis"));
        assert!(notice.contains("rcm"));
        assert!(notice.contains("qdldl"));
    } else {
        assert!(!notice.contains("amd"));
        assert!(!notice.contains("blas"));
        assert!(!notice.contains("metis"));
        assert!(!notice.contains("rcm"));
        assert!(!notice.contains("qdldl"));
    }
}

// Verifies missing-feature empty for HiPO (if available)
#[test]
fn highs_external_deps_get_missing_features() {
    let missing = HighsExternalApi::get_missing_features::<highs_extras::hipo>();

    if HighsExternalApi::is_available::<highs_extras::hipo>() {
        assert!(missing.is_empty());
    } else {
        assert!(!missing.is_empty());
        assert!(
            missing.contains("amd")
                || missing.contains("blas")
                || missing.contains("metis")
                || missing.contains("rcm")
                || missing.contains("qdldl")
        );
    }
}

// Verifies the case-insensitive substring check used to identify BLAS providers
#[test]
fn highs_external_deps_is_substring_case() {
    assert!(is_substring_case(Some("Apple Accelerate"), Some("apple")));
    assert!(is_substring_case(Some("OpenBLAS"), Some("openblas")));
    assert!(is_substring_case(Some("libopenblas.so"), Some("OPENBLAS")));
    assert!(is_substring_case(Some("OpenBLAS"), Some("OpenBLAS")));
    assert!(is_substring_case(Some("OpenBLAS"), Some("")));
    assert!(!is_substring_case(Some("Intel oneMKL"), Some("openblas")));
    assert!(!is_substring_case(Some("BLAS"), Some("openblas")));
    assert!(!is_substring_case(Some(""), Some("openblas")));
    assert!(!is_substring_case(None, Some("openblas")));
    assert!(!is_substring_case(Some("OpenBLAS"), None));
}

// Verifies that the number of OpenBLAS threads can be set if, and only if,
// OpenBLAS is the BLAS provider. This catches builds where the BLAS metadata
// and HIPO_USES_OPENBLAS disagree
#[test]
fn highs_external_deps_openblas_threads() {
    if !HighsExternalApi::is_available::<highs_extras::blas>() {
        return;
    }

    let using_openblas =
        is_substring_case(Some(highs_extras::blas::get_info().unwrap().provider), Some("openblas"));
    let initial_threads = highs_extras::blas::openblas_set_num_threads(0);

    if using_openblas {
        assert!(initial_threads >= 1);
        assert!(highs_extras::blas::openblas_set_num_threads(1) == 1);
        // querying does not change the number of threads
        assert!(highs_extras::blas::openblas_set_num_threads(0) == 1);
        highs_extras::blas::openblas_set_num_threads(initial_threads);
    } else {
        assert!(initial_threads == -1);
        assert!(highs_extras::blas::openblas_set_num_threads(1) == -1);
    }
}

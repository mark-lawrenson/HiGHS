//! Port of `check/TestHighsVersion.cpp`.
use highs::highs_api::highs::*;
use highs::util::highs_int::HighsInt;

#[test]
fn highs_version() {
    let version = highs::highs_api::highs::highs_version();
    let (major, minor, patch) = (
        highs_version_major(),
        highs_version_minor(),
        highs_version_patch(),
    );
    assert_eq!(major, HIGHS_VERSION_MAJOR as HighsInt);
    assert_eq!(minor, HIGHS_VERSION_MINOR as HighsInt);
    assert_eq!(patch, HIGHS_VERSION_PATCH as HighsInt);
    assert_eq!(highs_githash(), HIGHS_GITHASH);
    assert_eq!(version, format!("{major}.{minor}.{patch}"));
    let h = Highs::new();
    assert_eq!(h.version(), version);
    assert_eq!(h.version_major(), major);
    assert_eq!(h.version_minor(), minor);
    assert_eq!(h.version_patch(), patch);
    assert_eq!(h.githash(), highs_githash());
    assert_eq!(h.compilation_date(), highs_compilation_date());
    assert!(
        h.get_third_party_notice()
            .contains("Third-party components")
    );
}

#[test]
fn sizeof_highs_int() {
    assert_eq!(Highs::new().get_sizeof_highs_int(), if cfg!(feature = "highsint64") { 8 } else { 4 });
}

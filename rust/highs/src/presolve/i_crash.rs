//! Port of `highs/presolve/ICrash.cpp`, `highs/presolve/ICrash.h`.

// A stand-in added by the api thread so that `Highs` can hold an `icrash_info_`;
// the presolve thread owns this file and replaces it with the real struct.
#[derive(Clone, Debug, Default)]
pub struct ICrashInfo {}

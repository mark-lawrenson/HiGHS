//! Port of `highs/util/HighsAvailableMemory.cpp`, `highs/util/HighsAvailableMemory.h`.

// Signatures added by api-checks for TestSolverSelect; the util thread owns this file.

/// Memory that can be used without swapping, in bytes, or negative if unknown
pub fn available_memory_bytes() -> f64 {
    todo!()
}

/// For tests: available_memory_bytes() returns bytes if it is nonnegative,
/// and measures the memory again if it is negative
pub fn set_available_memory_bytes_for_testing(bytes: f64) {
    todo!()
}

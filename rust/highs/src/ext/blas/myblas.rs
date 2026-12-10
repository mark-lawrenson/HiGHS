//! Port of `extern/blas/myblas.cpp`.

// Returns the number of threads used by OpenBLAS after setting them, or -1 if
// OpenBLAS is not used. If num_threads <= 0, the number of threads is not
// changed and is just returned. The Rust port is not OpenBLAS.
pub fn highs_openblas_set_num_threads(num_threads: i32) -> i32 {
    -1
}

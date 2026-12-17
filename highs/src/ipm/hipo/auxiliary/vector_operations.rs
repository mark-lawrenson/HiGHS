//! Port of `highs/ipm/hipo/auxiliary/VectorOperations.cpp`, `highs/ipm/hipo/auxiliary/VectorOperations.h`.

pub fn vector_add(v1: &mut [f64], alpha: f64, v2: &[f64], beta: f64) {
    for i in 0..v1.len() {
        v1[i] = alpha * v1[i] + beta * v2[i];
    }
}
pub fn vector_add_scalar(v1: &mut [f64], alpha: f64) {
    for x in v1 {
        *x += alpha;
    }
}
pub fn vector_divide(v1: &mut [f64], v2: &[f64]) {
    for i in 0..v1.len() {
        v1[i] /= v2[i];
    }
}
pub fn vector_scale(v1: &mut [f64], alpha: f64) {
    for x in v1 {
        *x *= alpha;
    }
}
pub fn dot_prod(v1: &[f64], v2: &[f64]) -> f64 {
    let mut result = 0.;
    for i in 0..v1.len() {
        result += v1[i] * v2[i];
    }
    result
}
pub fn norm2(x: &[f64]) -> f64 {
    dot_prod(x, x).sqrt()
}
pub fn inf_norm(x: &[f64]) -> f64 {
    // Four running maxima break the dependency chain of a single one. Each
    // starts at zero and skips a NaN as the single one does, and the maximum of
    // non-negative numbers does not depend on the order they are visited in.
    let (mut n0, mut n1, mut n2, mut n3) = (0_f64, 0_f64, 0_f64, 0_f64);
    let mut chunks = x.chunks_exact(4);
    for c in &mut chunks {
        n0 = n0.max(c[0].abs());
        n1 = n1.max(c[1].abs());
        n2 = n2.max(c[2].abs());
        n3 = n3.max(c[3].abs());
    }
    for v in chunks.remainder() {
        n0 = n0.max(v.abs());
    }
    n0.max(n1).max(n2.max(n3))
}
pub fn is_nan_vector(x: &[f64]) -> bool {
    x.iter().any(|v| v.is_nan())
}
pub fn is_inf_vector(x: &[f64]) -> bool {
    x.iter().any(|v| v.is_infinite())
}

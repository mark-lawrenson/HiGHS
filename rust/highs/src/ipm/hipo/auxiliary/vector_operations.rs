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
    x.iter().fold(0_f64, |norm, x| norm.max(x.abs()))
}
pub fn is_nan_vector(x: &[f64]) -> bool {
    x.iter().any(|v| v.is_nan())
}
pub fn is_inf_vector(x: &[f64]) -> bool {
    x.iter().any(|v| v.is_infinite())
}

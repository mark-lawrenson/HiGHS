//! Port of `highs/pdlp/hipdlp/linalg.cc`, `highs/pdlp/hipdlp/linalg.hpp`.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0., |s, (x, y)| s + x * y)
}
pub fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}
pub fn subtract(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

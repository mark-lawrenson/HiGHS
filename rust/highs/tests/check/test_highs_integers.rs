//! Port of `check/TestHighsIntegers.cpp`.

use highs::util::highs_integers::HighsIntegers;

const dev_run: bool = false;

#[test]
fn highs_integers() {
    let x1 = 6.4700675;
    let x2 = 0.27425;
    let x3 = 5.68625;

    // simple test case, that requires denominators above 1000, but not
    // well behaved ones as they contain multiple powers of two
    // this should get found by multiplying them by 600 before running
    // the continued fraction algorithm
    let tmp = vec![x1, x2, x3];
    let mut integralscalar = HighsIntegers::integral_scale(&tmp, 1e-6, 1e-9);
    assert!(integralscalar == 400000.0);

    if dev_run {
        println!("integral scalar is {}", integralscalar);
    }

    // stress test the algorithm with a constructed case: 4 fractions with
    // prime denominators just below 1000, whose common denominator needs
    // HighsCDouble to be computed correctly.
    let primes: [i64; 4] = [967, 971, 977, 983];
    let values = vec![
        1.0 / primes[0] as f64,
        2.0 / primes[1] as f64,
        3.0 / primes[2] as f64,
        4.0 / primes[3] as f64,
    ];

    integralscalar = HighsIntegers::integral_scale(&values, 1e-6, 1e-6);

    assert!(integralscalar == (primes[0] * primes[1] * primes[2] * primes[3]) as f64);

    if dev_run {
        println!("integral scalar is {}", integralscalar);
    }
}

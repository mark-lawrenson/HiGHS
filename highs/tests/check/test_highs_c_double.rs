//! Port of `check/TestHighsCDouble.cpp`.

use highs::util::highs_c_double::HighsCDouble;
use highs::util::highs_int::HighsInt;
use highs::util::highs_random::HighsRandom;
use std::hint::black_box;

fn test_ceil(x: HighsCDouble) {
    let ceil_x = x.ceil().to_f64();
    let double_x = x.to_f64();
    assert!(ceil_x >= double_x);
    assert!(x.ceil() >= x);
}

fn test_floor(x: HighsCDouble) {
    let floor_x = x.floor().to_f64();
    let double_x = x.to_f64();
    assert!(floor_x <= double_x);
    assert!(x.floor() <= x);
}

/// `std::pow(10, power)`: the int arguments promote to double and libm's pow
/// is called (f64::powf lowers to it).
fn pow10(power: HighsInt) -> f64 {
    10f64.powf(power as f64)
}

#[test]
fn highs_c_double_ceil() {
    for v in [-1e-34, -1e-32, -1e-30, -1e-23, -1e-12, -1e-1, -0.99, 0.99, 1e-1, 1e-12, 1e-23, 1e-30, 1e-32, 1e-34] {
        test_ceil(HighsCDouble::new(v));
    }

    let mut rand = HighsRandom::default();
    for _k in 0..1000 {
        let man = rand.fraction();
        let power: HighsInt = 2 - rand.integer_sup(5);
        let exp = pow10(power);
        test_ceil(HighsCDouble::new(man * exp));
    }
}

#[test]
fn highs_c_double_division() {
    // see issue #3604: the division did not normalize its operands
    let unnormalized = |value: f64| {
        let mut x = HighsCDouble::new(1e16);
        // value is smaller than half an ulp of 1e16 and ends up in the low part
        x += value;
        x -= 1e16;
        x
    };

    // repeated division of an unnormalized number by a double
    let value = 0.9167;
    let mut x = unnormalized(value);
    assert!(x.to_f64() == value);
    for _k in 0..60 {
        x /= 1.0;
        assert!((x.to_f64() - value).abs() <= 1e-15);
    }

    // division of an unnormalized number by an unnormalized number
    let dividend = 0.375;
    let y = unnormalized(dividend) / unnormalized(value);
    assert!((y.to_f64() - dividend / value).abs() <= 1e-15);
}

#[test]
fn highs_c_double_exact_arithmetic() {
    // the error terms of HighsCDouble require exact two_sum and two_product;
    // the data is read through black_box (volatile in C++) to prevent constant
    // folding.
    let data = black_box([0.71442627431274497, -0.89278752651626225, -100.0, 4.41e18, 0.074961867518904254]);
    let v8 = black_box(data[0]);
    let v10 = black_box(data[1]);
    let lb8 = black_box(data[2]);
    let ub10 = black_box(data[3]);
    let rhs = black_box(data[4]);

    // two_product must give the exact error of the product
    let hi = v10 * ub10;
    let product = HighsCDouble::new(ub10) * v10;
    assert!((product - hi).to_f64() == v10.mul_add(ub10, -hi));

    // the implied bound c10 >= ub10 + (rhs - minact) / v10 of the cut
    // v8 * c8 + v10 * c10 <= rhs with c8 >= lb8 and c10 <= ub10
    let mut minact = HighsCDouble::new(0.0);
    minact += v8 * HighsCDouble::new(lb8);
    minact += v10 * HighsCDouble::new(ub10);
    let implied_bound = (rhs - minact) / v10;
    let bound_tol = 1e-6;
    let bound = (implied_bound + ub10 - bound_tol).to_f64().ceil();
    assert!(bound == -80.0);
}

#[test]
fn highs_c_double_floor() {
    for v in [1e-34, 1e-32, 1e-30, 1e-23, 1e-12, 1e-1, 0.99, -0.99, -1e-1, -1e-12, -1e-23, -1e-30, -1e-32, -1e-34] {
        test_floor(HighsCDouble::new(v));
    }

    let mut rand = HighsRandom::default();
    for _k in 0..1000 {
        let man = rand.fraction();
        let power: HighsInt = 2 - rand.integer_sup(5);
        let exp = pow10(power);
        test_floor(HighsCDouble::new(man * exp));
    }
}

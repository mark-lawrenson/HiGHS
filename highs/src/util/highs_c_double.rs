//! Port of `highs/util/HighsCDouble.h`.
//!
//! A compensated double number achieving roughly quad precision on the
//! supported operations. Every operation is the C++ one, in the same order of
//! floating-point operations: Rust never contracts `a * b + c` into an fma.

use std::cmp::Ordering;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub use libm::ldexp as std_ldexp;

#[inline]
pub fn std_frexp(x: f64) -> (f64, i32) {
    // Native frexp quiets signalling NaNs; libm otherwise preserves them.
    if x.is_nan() {
        return (f64::from_bits(x.to_bits() | (1 << 51)), 0);
    }
    libm::frexp(x)
}

#[test]
fn binary_scaling_preserves_ieee_boundaries() {
    let tiny = f64::from_bits(1);
    assert_eq!(std_frexp(-tiny), (-0.5, -1073));
    assert_eq!(std_ldexp(tiny, 1074), 1.0);
    assert_eq!(std_ldexp(3.0, -1075).to_bits(), 2);
    assert_eq!(std_ldexp(-1.0, -1075).to_bits(), (-0.0f64).to_bits());
    assert_eq!(std_frexp(-0.0).0.to_bits(), (-0.0f64).to_bits());
    assert_eq!(std_frexp(f64::from_bits(0xfff0_0000_0000_0123)).0.to_bits(), 0xfff8_0000_0000_0123);
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HighsCDouble {
    pub hi: f64,
    pub lo: f64,
}

impl HighsCDouble {
    // The following functions are implemented as described in:
    // Rump, Siegfried M. "High precision evaluation of nonlinear functions."
    // Proceedings of. 2005.

    /// performs an exact transformation such that x + y = a + b
    /// and x = double(a + b). The operation uses 6 flops (addition/subtraction).
    #[inline(always)]
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let x = a + b;
        let z = x - a;
        let y = (a - (x - z)) + (b - z);
        (x, y)
    }

    /// splits a 53 bit double precision number into two 26 bit parts
    /// such that x + y = a holds exactly
    #[inline(always)]
    fn split(a: f64) -> (f64, f64) {
        const FACTOR: f64 = ((1 << 27) + 1) as f64;
        let c = FACTOR * a;
        let x = c - (c - a);
        let y = a - x;
        (x, y)
    }

    /// performs an exact transformation such that x + y = a * b
    /// and x = double(a * b).
    #[inline(always)]
    fn two_product(a: f64, b: f64) -> (f64, f64) {
        let x = a * b;
        let (a1, a2) = Self::split(a);
        let (b1, b2) = Self::split(b);
        let y = a2 * b2 - (((x - a1 * b1) - a2 * b1) - a1 * b2);
        (x, y)
    }

    #[inline(always)]
    pub const fn from_parts(hi: f64, lo: f64) -> Self {
        HighsCDouble { hi, lo }
    }

    #[inline(always)]
    pub const fn new(val: f64) -> Self {
        HighsCDouble { hi: val, lo: 0.0 }
    }

    /// `explicit operator double()`
    #[inline(always)]
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    #[inline(always)]
    pub fn renormalize(&mut self) {
        let (h, l) = Self::two_sum(self.hi, self.lo);
        self.hi = h;
        self.lo = l;
    }

    #[inline]
    pub fn abs(self) -> Self {
        if self < 0.0 { -self } else { self }
    }

    pub fn sqrt(self) -> Self {
        let c = (self.hi + self.lo).sqrt();

        // guard against division by zero
        if c == 0.0 {
            return HighsCDouble::new(0.0);
        }

        // calculate precise square root by newton step
        let mut res = self / c;
        res += c;
        // multiplication by 0.5 is exact
        res.hi *= 0.5;
        res.lo *= 0.5;
        res
    }

    pub fn floor(self) -> Self {
        // Treat |x| < 1 as special case, as per (for example)
        // https://github.com/shibatch/tlfloat: see #2041
        let x = self;
        if x.abs() < 1.0 {
            if x == 0.0 || x > 0.0 {
                return HighsCDouble::new(0.0);
            }
            return HighsCDouble::new(-1.0);
        }
        let floor_x = x.to_f64().floor();
        let (hi, lo) = Self::two_sum(floor_x, (x - floor_x).to_f64().floor());
        HighsCDouble { hi, lo }
    }

    pub fn ceil(self) -> Self {
        let x = self;
        if x.abs() < 1.0 {
            if x == 0.0 || x < 0.0 {
                return HighsCDouble::new(0.0);
            }
            return HighsCDouble::new(1.0);
        }
        let ceil_x = x.to_f64().ceil();
        let (hi, lo) = Self::two_sum(ceil_x, (x - ceil_x).to_f64().ceil());
        HighsCDouble { hi, lo }
    }

    #[inline]
    pub fn round(self) -> Self {
        (self + 0.5).floor()
    }

    #[inline]
    pub fn ldexp(self, exp: i32) -> Self {
        HighsCDouble { hi: std_ldexp(self.hi, exp), lo: std_ldexp(self.lo, exp) }
    }

    /// `min(a, b)`: `a < b ? a : b`
    #[inline]
    pub fn min(self, b: Self) -> Self {
        if self < b { self } else { b }
    }

    /// `max(a, b)`: `a > b ? a : b`
    #[inline]
    pub fn max(self, b: Self) -> Self {
        if self > b { self } else { b }
    }
}

impl From<f64> for HighsCDouble {
    #[inline(always)]
    fn from(val: f64) -> Self {
        HighsCDouble::new(val)
    }
}

impl From<HighsCDouble> for f64 {
    #[inline(always)]
    fn from(v: HighsCDouble) -> f64 {
        v.hi + v.lo
    }
}

impl AddAssign<f64> for HighsCDouble {
    #[inline(always)]
    fn add_assign(&mut self, v: f64) {
        let (h, c) = Self::two_sum(v, self.hi);
        self.hi = h;
        self.lo += c;
    }
}

impl AddAssign<HighsCDouble> for HighsCDouble {
    #[inline(always)]
    fn add_assign(&mut self, v: HighsCDouble) {
        *self += v.hi;
        self.lo += v.lo;
    }
}

impl SubAssign<f64> for HighsCDouble {
    #[inline(always)]
    fn sub_assign(&mut self, v: f64) {
        *self += -v;
    }
}

impl SubAssign<HighsCDouble> for HighsCDouble {
    #[inline(always)]
    fn sub_assign(&mut self, v: HighsCDouble) {
        *self -= v.hi;
        self.lo -= v.lo;
    }
}

impl MulAssign<f64> for HighsCDouble {
    #[inline(always)]
    fn mul_assign(&mut self, v: f64) {
        let c = self.lo * v;
        let (h, l) = Self::two_product(self.hi, v);
        self.hi = h;
        self.lo = l;
        *self += c;
    }
}

impl MulAssign<HighsCDouble> for HighsCDouble {
    #[inline(always)]
    fn mul_assign(&mut self, v: HighsCDouble) {
        let c1 = self.hi * v.lo;
        let c2 = self.lo * v.hi;
        let (h, l) = Self::two_product(self.hi, v.hi);
        self.hi = h;
        self.lo = l;
        *self += c1;
        *self += c2;
    }
}

impl DivAssign<f64> for HighsCDouble {
    // the division is accurate for normalized operands only (see issue #3604);
    // renormalizing does not change the value.
    #[inline]
    fn div_assign(&mut self, v: f64) {
        self.renormalize();
        let d = HighsCDouble { hi: self.hi / v, lo: self.lo / v };
        let mut c = d * v - *self;
        c.hi /= v;
        c.lo /= v;
        *self = d - c;
    }
}

impl DivAssign<HighsCDouble> for HighsCDouble {
    #[inline]
    fn div_assign(&mut self, v: HighsCDouble) {
        // renormalize a copy of the divisor (v may refer to *this)
        let mut vn = v;
        vn.renormalize();
        self.renormalize();
        let d = HighsCDouble { hi: self.hi / vn.hi, lo: self.lo / vn.hi };
        let mut c = d * vn - *self;
        c.hi /= vn.hi;
        c.lo /= vn.hi;
        *self = d - c;
    }
}

impl Neg for HighsCDouble {
    type Output = HighsCDouble;
    #[inline(always)]
    fn neg(self) -> HighsCDouble {
        HighsCDouble { hi: -self.hi, lo: -self.lo }
    }
}

impl Add<f64> for HighsCDouble {
    type Output = HighsCDouble;
    #[inline(always)]
    fn add(self, v: f64) -> HighsCDouble {
        let (hi, lo) = Self::two_sum(self.hi, v);
        HighsCDouble { hi, lo: lo + self.lo }
    }
}

impl Add<HighsCDouble> for HighsCDouble {
    type Output = HighsCDouble;
    #[inline(always)]
    fn add(self, v: HighsCDouble) -> HighsCDouble {
        let mut res = self + v.hi;
        res.lo += v.lo;
        res
    }
}

impl Add<HighsCDouble> for f64 {
    type Output = HighsCDouble;
    #[inline(always)]
    fn add(self, b: HighsCDouble) -> HighsCDouble {
        b + self
    }
}

impl Sub<f64> for HighsCDouble {
    type Output = HighsCDouble;
    #[inline(always)]
    fn sub(self, v: f64) -> HighsCDouble {
        let (hi, lo) = Self::two_sum(self.hi, -v);
        HighsCDouble { hi, lo: lo + self.lo }
    }
}

impl Sub<HighsCDouble> for HighsCDouble {
    type Output = HighsCDouble;
    #[inline(always)]
    fn sub(self, v: HighsCDouble) -> HighsCDouble {
        let mut res = self - v.hi;
        res.lo -= v.lo;
        res
    }
}

impl Sub<HighsCDouble> for f64 {
    type Output = HighsCDouble;
    #[inline(always)]
    fn sub(self, b: HighsCDouble) -> HighsCDouble {
        -b + self
    }
}

impl Mul<f64> for HighsCDouble {
    type Output = HighsCDouble;
    #[inline(always)]
    fn mul(self, v: f64) -> HighsCDouble {
        let (hi, lo) = Self::two_product(self.hi, v);
        let mut res = HighsCDouble { hi, lo };
        res += self.lo * v;
        res
    }
}

impl Mul<HighsCDouble> for HighsCDouble {
    type Output = HighsCDouble;
    #[inline(always)]
    fn mul(self, v: HighsCDouble) -> HighsCDouble {
        let mut res = self * v.hi;
        res += self.hi * v.lo;
        res
    }
}

impl Mul<HighsCDouble> for f64 {
    type Output = HighsCDouble;
    #[inline(always)]
    fn mul(self, b: HighsCDouble) -> HighsCDouble {
        b * self
    }
}

impl Div<f64> for HighsCDouble {
    type Output = HighsCDouble;
    #[inline]
    fn div(self, v: f64) -> HighsCDouble {
        let mut res = self;
        res /= v;
        res
    }
}

impl Div<HighsCDouble> for HighsCDouble {
    type Output = HighsCDouble;
    #[inline]
    fn div(self, v: HighsCDouble) -> HighsCDouble {
        let mut res = self;
        res /= v;
        res
    }
}

impl Div<HighsCDouble> for f64 {
    type Output = HighsCDouble;
    #[inline]
    fn div(self, b: HighsCDouble) -> HighsCDouble {
        HighsCDouble::new(self) / b
    }
}

// Comparisons compare double(*this) with double(other), as in C++.
impl PartialEq for HighsCDouble {
    #[inline(always)]
    fn eq(&self, other: &HighsCDouble) -> bool {
        self.to_f64() == other.to_f64()
    }
}

impl PartialEq<f64> for HighsCDouble {
    #[inline(always)]
    fn eq(&self, other: &f64) -> bool {
        self.to_f64() == *other
    }
}

impl PartialEq<HighsCDouble> for f64 {
    #[inline(always)]
    fn eq(&self, other: &HighsCDouble) -> bool {
        *self == other.to_f64()
    }
}

impl PartialOrd for HighsCDouble {
    #[inline(always)]
    fn partial_cmp(&self, other: &HighsCDouble) -> Option<Ordering> {
        self.to_f64().partial_cmp(&other.to_f64())
    }
}

impl PartialOrd<f64> for HighsCDouble {
    #[inline(always)]
    fn partial_cmp(&self, other: &f64) -> Option<Ordering> {
        self.to_f64().partial_cmp(other)
    }
}

impl PartialOrd<HighsCDouble> for f64 {
    #[inline(always)]
    fn partial_cmp(&self, other: &HighsCDouble) -> Option<Ordering> {
        self.partial_cmp(&other.to_f64())
    }
}

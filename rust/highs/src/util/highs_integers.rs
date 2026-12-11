//! Port of `highs/util/HighsIntegers.h`.

use crate::util::highs_c_double::{std_frexp, HighsCDouble};
use crate::util::highs_int::HighsInt;

/// `HighsIntegers`: static helpers on integral values.
pub struct HighsIntegers;

impl HighsIntegers {
    /// `mod(int64_t a, int64_t m)`
    #[inline]
    pub fn mod_i64(a: i64, m: i64) -> i64 {
        let r = a % m;
        r + (r < 0) as i64 * m
    }

    /// `mod(double a, double m)`
    #[inline]
    pub fn mod_f64(a: f64, m: f64) -> f64 {
        (a % m).trunc() + (a < 0.0) as i32 as f64 * m
    }

    #[inline]
    pub fn nearest_integer(x: f64) -> i64 {
        (x + 0.5f64.copysign(x)) as i64
    }

    #[inline]
    pub fn is_integral(x: f64, eps: f64) -> bool {
        let y = (x - x.trunc()).abs();
        y.min(1.0 - y) <= eps
    }

    pub fn modular_inverse(mut a: i64, mut m: i64) -> i64 {
        let mut y: i64 = 0;
        let mut x: i64 = 1;

        if m == 1 {
            return 0;
        }

        a = Self::mod_i64(a, m);

        while a > 1 {
            // compute quotient q = a / m and remainder r = a % m
            let q = a / m;
            let mut r = a - q * m;

            // update (a,m) = (m,r)
            a = m;
            m = r;

            // update x and y of extended euclidean algorithm
            r = x - q * y;
            x = y;
            y = r;
        }

        x
    }

    pub fn gcd(mut a: i64, mut b: i64) -> i64 {
        debug_assert!(a != i64::MIN);
        debug_assert!(b != i64::MIN);

        if a < 0 {
            a = -a;
        }
        if b < 0 {
            b = -b;
        }

        if a == 0 {
            return b;
        }
        if b == 0 {
            return a;
        }

        loop {
            let h = a % b;
            a = b;
            b = h;
            if b == 0 {
                break;
            }
        }

        a
    }

    /// computes a rational approximation with given maximal denominator
    pub fn denominator(mut x: f64, eps: f64, maxdenom: i64) -> i64 {
        let mut ai = x as i64;
        let mut m: [i64; 4] = [ai, 1, 1, 0];

        let mut xi = HighsCDouble::new(x);
        let mut fraction = xi - ai as f64;

        while fraction > eps {
            xi = 1.0 / fraction;
            if xi.to_f64() > (1i64 << 53) as f64 {
                break;
            }

            ai = xi.to_f64() as i64;
            // the C++ computes t before comparing it with maxdenom
            let mut t = m[2].wrapping_mul(ai).wrapping_add(m[3]);
            if t > maxdenom {
                break;
            }

            m[3] = m[2];
            m[2] = t;

            t = m[0].wrapping_mul(ai).wrapping_add(m[1]);
            m[1] = m[0];
            m[0] = t;

            fraction = xi - ai as f64;
        }

        ai = (maxdenom - m[3]) / m[2];
        m[1] += m[0] * ai;
        m[3] += m[2] * ai;

        let x0 = m[0] as f64 / m[2] as f64;
        let x1 = m[1] as f64 / m[3] as f64;
        x = x.abs();
        let err0 = (x - x0).abs();
        let err1 = (x - x1).abs();

        if err0 < err1 {
            return m[2];
        }
        m[3]
    }

    /// Both C++ overloads: `integralScale(const double*, HighsInt, ...)` and
    /// `integralScale(const std::vector<double>&, ...)`.
    pub fn integral_scale(vals: &[f64], deltadown: f64, deltaup: f64) -> f64 {
        let num_vals = vals.len() as HighsInt;
        if num_vals == 0 {
            return 0.0;
        }

        // std::minmax_element by |value|: the first smallest and the last largest
        let mut minval = vals[0];
        let mut maxval = vals[0];
        for &v in &vals[1..] {
            if v.abs() < minval.abs() {
                minval = v;
            }
            if !(v.abs() < maxval.abs()) {
                maxval = v;
            }
        }

        let mut expshift: i32 = 0;

        // to cover many small denominators at once use a denominator of 75 * 2^n
        // with n-3 being large enough so that the smallest value is not below 0.5
        // but ignore tiny values bew deltadown/deltaup.
        if minval < -deltadown || minval > deltaup {
            std_frexp(minval, &mut expshift);
        }
        expshift = (-expshift).max(0) + 3;

        // guard against making the largest value too big which may cause
        // overflows with intermediate gcd values
        let mut exp_max_val: i32 = 0;
        std_frexp(maxval, &mut exp_max_val);
        exp_max_val = exp_max_val.min(32);
        if exp_max_val + expshift > 32 {
            expshift = 32 - exp_max_val;
        }

        let mut denom: u64 = 75u64 << expshift;
        let mut startdenom: i64 = denom as i64;
        // now check if the values are integral and if not compute a common
        // denominator for their remaining fraction
        let mut val = HighsCDouble::new(vals[0]) * startdenom as f64;
        let mut downval = (val + deltaup).floor();
        let mut fraction = val - downval;

        if fraction > deltadown {
            // use a continued fraction algorithm to compute small missing
            // denominators for the remaining fraction
            denom = denom.wrapping_mul(Self::denominator(fraction.to_f64(), deltaup, 1000) as u64);
            val = HighsCDouble::new(vals[0]) * denom as f64;
            downval = (val + deltaup).floor();
            fraction = val - downval;

            // if this is not sufficient for reaching integrality, we stop here
            if fraction > deltadown {
                return 0.0;
            }
        }

        let mut currgcd: u64 = downval.to_f64().abs() as u64;

        for i in 1..num_vals as usize {
            val = HighsCDouble::new(vals[i]) * denom as f64;
            downval = (val + deltaup).floor();
            fraction = val - downval;

            if fraction > deltadown {
                val = HighsCDouble::new(vals[i]) * startdenom as f64;
                fraction = val - val.floor();
                denom = denom.wrapping_mul(Self::denominator(fraction.to_f64(), deltaup, 1000) as u64);
                val = HighsCDouble::new(vals[i]) * denom as f64;
                downval = (val + deltaup).floor();
                fraction = val - downval;

                if fraction > deltadown {
                    return 0.0;
                }
            }

            if currgcd != 1 {
                currgcd = Self::gcd(currgcd as i64, downval.to_f64() as i64) as u64;

                // if the denominator is large, divide by the current gcd to
                // prevent unnecessary overflows
                if denom > u32::MAX as u64 {
                    denom /= currgcd;
                    if startdenom != 1 {
                        startdenom /= Self::gcd(currgcd as i64, startdenom);
                    }
                    currgcd = 1;
                }
            }
        }

        denom as f64 / currgcd as f64
    }
}

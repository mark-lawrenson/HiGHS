//! Port of `highs/util/HighsRandom.h`.

use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::{HighsInt, HighsUInt};

#[derive(Clone, Debug)]
pub struct HighsRandom {
    pub state: u64,
}

impl Default for HighsRandom {
    fn default() -> Self {
        HighsRandom::new(0)
    }
}

const OUTPUTS32: [usize; 31] = [
    0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31,
];
const OUTPUTS64: [usize; 15] = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15];

impl HighsRandom {
    fn draw_uniform_u32(&mut self, sup: u32, nbits: i32) -> u32 {
        // draw uniformly in interval [0,sup) where nbits is the maximal number of
        // bits the results can have; uses all output functions for the same state
        // before advancing the state again.
        debug_assert!(sup as u64 <= 1u64 << nbits);
        loop {
            self.advance();
            let lo = self.state as u32;
            let hi = (self.state >> 32) as u32;
            for &n in OUTPUTS32.iter() {
                let val = (HighsHashHelpers::pair_hash(n, lo, hi) >> (64 - nbits)) as u32;
                if val < sup {
                    return val;
                }
            }
        }
    }

    fn draw_uniform_u64(&mut self, sup: u64, nbits: i32) -> u64 {
        if nbits <= 32 {
            return self.draw_uniform_u32(sup as u32, nbits) as u64;
        }
        loop {
            self.advance();
            let lo = self.state as u32;
            let hi = (self.state >> 32) as u32;
            for &n in OUTPUTS64.iter() {
                let val = (HighsHashHelpers::pair_hash(2 * n, lo, hi) >> (64 - nbits))
                    ^ (HighsHashHelpers::pair_hash(2 * n + 1, lo, hi) >> 32);
                if val < sup {
                    return val;
                }
            }
        }
    }

    pub fn new(seed: HighsUInt) -> Self {
        let mut r = HighsRandom { state: 0 };
        r.initialise(seed);
        r
    }

    /// (Re-)initialise the random number generator
    pub fn initialise(&mut self, seed: HighsUInt) {
        self.state = seed as u64;
        loop {
            self.state =
                HighsHashHelpers::pair_hash(0, self.state as u32, (self.state >> 32) as u32);
            self.state ^= HighsHashHelpers::pair_hash(1, (self.state >> 32) as u32, seed as u32) >> 32;
            if self.state != 0 {
                break;
            }
        }
    }

    #[inline(always)]
    pub fn advance(&mut self) {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
    }

    /// `integer()`: a random integer between 0 and 2147483647
    pub fn integer(&mut self) -> HighsInt {
        self.advance();
        #[cfg(feature = "highsint64")]
        {
            // use 63 bits of the first hash result and use second hash for lower half
            // of bits
            ((HighsHashHelpers::pair_hash(0, self.state as u32, (self.state >> 32) as u32) >> 1)
                ^ (HighsHashHelpers::pair_hash(1, self.state as u32, (self.state >> 32) as u32)
                    >> 32)) as HighsInt
        }
        #[cfg(not(feature = "highsint64"))]
        {
            (HighsHashHelpers::pair_hash(0, self.state as u32, (self.state >> 32) as u32) >> 33)
                as HighsInt
        }
    }

    /// `integer(sup)`: a random integer in [0,sup)
    pub fn integer_sup(&mut self, sup: HighsInt) -> HighsInt {
        if sup <= 1 {
            return 0;
        }
        // let overload resolution select the 32bit or the 64bit version
        #[cfg(not(feature = "highsint64"))]
        {
            let nbits = HighsHashHelpers::log2i_u32((sup - 1) as HighsUInt) + 1;
            self.draw_uniform_u32(sup as HighsUInt, nbits) as HighsInt
        }
        #[cfg(feature = "highsint64")]
        {
            let nbits = HighsHashHelpers::log2i((sup - 1) as HighsUInt) + 1;
            self.draw_uniform_u64(sup as HighsUInt, nbits) as HighsInt
        }
    }

    /// `integer(min, sup)`: a random integer in [min,sup)
    pub fn integer_min_sup(&mut self, min: HighsInt, sup: HighsInt) -> HighsInt {
        min + self.integer_sup(sup - min)
    }

    /// a random fraction in (0, 1)
    pub fn fraction(&mut self) -> f64 {
        self.advance();
        let lo = self.state as u32;
        let hi = (self.state >> 32) as u32;
        let output: u64 = (HighsHashHelpers::pair_hash(0, lo, hi) >> (64 - 52))
            ^ (HighsHashHelpers::pair_hash(1, lo, hi) >> (64 - 26));
        (1 + output) as f64 * 2.2204460492503125e-16
    }

    /// a random fraction in [0, 1]
    pub fn closed_fraction(&mut self) -> f64 {
        self.advance();
        let lo = self.state as u32;
        let hi = (self.state >> 32) as u32;
        let output: u64 = (HighsHashHelpers::pair_hash(0, lo, hi) >> (64 - 53))
            ^ (HighsHashHelpers::pair_hash(1, lo, hi) >> 32);
        output as f64 * 1.1102230246251566e-16
    }

    /// a random real value in the interval [a,b]
    pub fn real(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.closed_fraction()
    }

    /// a random bit
    pub fn bit(&mut self) -> bool {
        self.advance();
        (HighsHashHelpers::pair_hash(0, self.state as u32, (self.state >> 32) as u32) >> 63) != 0
    }

    /// shuffle the first `n` elements of `data`
    pub fn shuffle<T>(&mut self, data: &mut [T], n: HighsInt) {
        let mut i = n;
        while i > 1 {
            let pos = self.integer_sup(i);
            data.swap(pos as usize, (i - 1) as usize);
            i -= 1;
        }
    }
}

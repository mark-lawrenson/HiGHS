//! Port of `extern/metis/GKlib/gk_mkrandom.h`, instantiated as in
//! `libmetis/gklib.c`: GK_MKRANDOM(i, idx_t, idx_t).
use crate::ext::metis::gklib::random::{gk_randint32, gk_randint64};
use crate::ext::metis::metis::idx_t;

/// Returns a random number. As in C++, a 64-bit idx_t takes two draws.
#[inline]
pub fn irand(rng_state: &mut u32) -> idx_t {
    if std::mem::size_of::<idx_t>() <= std::mem::size_of::<i32>() {
        gk_randint32(rng_state) as idx_t
    } else {
        gk_randint64(rng_state) as idx_t
    }
}

/// Returns a random number between [0, max)
#[inline]
pub fn irandInRange(max: idx_t, rng_state: &mut u32) -> idx_t {
    irand(rng_state) % max
}

/// Randomly permutes the elements of an array p[].
/// flag == 1, p[i] = i prior to permutation,
/// flag == 0, p[] is not initialized.
pub fn irandArrayPermute(n: idx_t, p: &mut [idx_t], nshuffles: idx_t, flag: i32, rng_state: &mut u32) {
    if flag == 1 {
        for i in 0..n {
            p[i as usize] = i;
        }
    }

    if n < 10 {
        for _ in 0..n {
            let v = irandInRange(n, rng_state) as usize;
            let u = irandInRange(n, rng_state) as usize;
            p.swap(v, u);
        }
    } else {
        for _ in 0..nshuffles {
            let v = irandInRange(n - 3, rng_state) as usize;
            let u = irandInRange(n - 3, rng_state) as usize;
            p.swap(v, u + 2);
            p.swap(v + 1, u + 3);
            p.swap(v + 2, u);
            p.swap(v + 3, u + 1);
        }
    }
}

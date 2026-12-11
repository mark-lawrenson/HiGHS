//! Port of `extern/metis/GKlib/random.c`.

/// Linear congruential generator, with values from wikipedia
#[inline]
pub fn gk_rand_r(rng_state: &mut u32) -> i32 {
    let result = (rng_state.wrapping_mul(1103515245).wrapping_add(12345) & 0x7fffffff) as i32;
    *rng_state = result as u32;
    result
}

/// generates a random number on [0, 2^64-1]-interval
pub fn gk_randint64(rng_state: &mut u32) -> u64 {
    let piece_1 = (gk_rand_r(rng_state) as u64) << 32;
    let piece_2 = gk_rand_r(rng_state) as u64;
    piece_1 | piece_2
}

/// generates a random number on [0, 2^32-1]-interval
#[inline]
pub fn gk_randint32(rng_state: &mut u32) -> u32 {
    gk_rand_r(rng_state) as u32
}

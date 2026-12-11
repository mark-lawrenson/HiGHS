//! Port of `highs/util/HighsHash.h` and `HighsHash.cpp`.
//!
//! The C++ hashes the object representation of a key (`memcpy` of its bytes),
//! so a key type states its C++ layout through [`HighsHashable`]: `SIZE` and
//! `ALIGN` are `sizeof` and `alignof` of the C++ type, and `write_bytes` writes
//! its bytes as they lie in memory (little endian; padding left zero).
//! A Rust 2-tuple is a `std::pair`; a Rust 3- or 4-tuple is a libstdc++
//! `std::tuple`, which stores its elements in reverse order.

use crate::util::highs_c_double::{std_frexp, std_ldexp};
use crate::util::highs_int::HighsInt;

pub type u8_ = u8;

/// A key that HiGHS hashes. See the module documentation.
pub trait HighsHashable: PartialEq {
    /// `sizeof` of the C++ type.
    const SIZE: usize;
    /// `alignof` of the C++ type.
    const ALIGN: usize;
    /// Writes the C++ object representation into `out[..SIZE]`, which is zero
    /// on entry; padding bytes stay zero.
    fn write_bytes(&self, out: &mut [u8]);
    /// `HighsHashHelpers::hash(val)`.
    #[inline]
    fn highs_hash(&self) -> u64
    where
        Self: Sized,
    {
        HighsHashHelpers::hash(self)
    }
    /// `HighsHashHelpers::equal(a, b)`.
    #[inline]
    fn highs_equal(&self, other: &Self) -> bool {
        self == other
    }
}

macro_rules! hashable_prim {
    ($($t:ty),*) => {$(
        impl HighsHashable for $t {
            const SIZE: usize = std::mem::size_of::<$t>();
            const ALIGN: usize = std::mem::align_of::<$t>();
            #[inline(always)]
            fn write_bytes(&self, out: &mut [u8]) {
                out[..Self::SIZE].copy_from_slice(&self.to_le_bytes());
            }
        }
    )*};
}
hashable_prim!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64, usize, isize);

impl HighsHashable for bool {
    const SIZE: usize = 1;
    const ALIGN: usize = 1;
    #[inline(always)]
    fn write_bytes(&self, out: &mut [u8]) {
        out[0] = *self as u8;
    }
}

const fn round_up(x: usize, a: usize) -> usize {
    (x + a - 1) / a * a
}
const fn max2(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

/// `std::pair<A, B>`: `first` at offset 0, `second` after it, aligned.
impl<A: HighsHashable, B: HighsHashable> HighsHashable for (A, B) {
    const ALIGN: usize = max2(A::ALIGN, B::ALIGN);
    const SIZE: usize = round_up(round_up(A::SIZE, B::ALIGN) + B::SIZE, Self::ALIGN);
    #[inline(always)]
    fn write_bytes(&self, out: &mut [u8]) {
        self.0.write_bytes(&mut out[..A::SIZE]);
        let off = round_up(A::SIZE, B::ALIGN);
        self.1.write_bytes(&mut out[off..off + B::SIZE]);
    }
}

/// libstdc++ `std::tuple<A, B, C>`: `_Tuple_impl<0,A,B,C>` derives from
/// `_Tuple_impl<1,B,C>` before its own head, so the memory order is C, B, A.
impl<A: HighsHashable, B: HighsHashable, C: HighsHashable> HighsHashable for (A, B, C) {
    const ALIGN: usize = max2(A::ALIGN, max2(B::ALIGN, C::ALIGN));
    const SIZE: usize = round_up(
        round_up(round_up(C::SIZE, B::ALIGN) + B::SIZE, A::ALIGN) + A::SIZE,
        Self::ALIGN,
    );
    #[inline(always)]
    fn write_bytes(&self, out: &mut [u8]) {
        self.2.write_bytes(&mut out[..C::SIZE]);
        let off_b = round_up(C::SIZE, B::ALIGN);
        self.1.write_bytes(&mut out[off_b..off_b + B::SIZE]);
        let off_a = round_up(off_b + B::SIZE, A::ALIGN);
        self.0.write_bytes(&mut out[off_a..off_a + A::SIZE]);
    }
}

/// A C array `T[N]`.
impl<T: HighsHashable, const N: usize> HighsHashable for [T; N] {
    const ALIGN: usize = T::ALIGN;
    const SIZE: usize = T::SIZE * N;
    #[inline(always)]
    fn write_bytes(&self, out: &mut [u8]) {
        for (i, x) in self.iter().enumerate() {
            x.write_bytes(&mut out[i * T::SIZE..(i + 1) * T::SIZE]);
        }
    }
}

/// `std::vector<T>`: hashed with `vector_hash`, compared with `memcmp`.
impl<T: HighsHashable> HighsHashable for Vec<T> {
    const SIZE: usize = 0;
    const ALIGN: usize = 1;
    fn write_bytes(&self, _out: &mut [u8]) {
        unreachable!("a vector is hashed with vector_hash")
    }
    #[inline]
    fn highs_hash(&self) -> u64 {
        HighsHashHelpers::vector_hash(self.as_slice())
    }
    fn highs_equal(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        bytes_of_slice(self) == bytes_of_slice(other)
    }
}

/// The object representation of a C++ array of `vals`.
pub fn bytes_of_slice<T: HighsHashable>(vals: &[T]) -> Vec<u8> {
    let mut bytes = vec![0u8; T::SIZE * vals.len()];
    for (i, x) in vals.iter().enumerate() {
        x.write_bytes(&mut bytes[i * T::SIZE..(i + 1) * T::SIZE]);
    }
    bytes
}

pub struct HighsHashHelpers;

#[inline(always)]
fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]])
}

impl HighsHashHelpers {
    pub const c: [u64; 64] = [
        0xc8497d2a400d9551, 0x80c8963be3e4c2f3, 0x042d8680e260ae5b, 0x8a183895eeac1536,
        0xa94e9c75f80ad6de, 0x7e92251dec62835e, 0x07294165cb671455, 0x89b0f6212b0a4292,
        0x31900011b96bf554, 0xa44540f8eee2094f, 0xce7ffd372e4c64fc, 0x51c9d471bfe6a10f,
        0x758c2a674483826f, 0xf91a20abe63f8b02, 0xc2a069024a1fcc6f, 0xd5bb18b70c5dbd59,
        0xd510adac6d1ae289, 0x571d069b23050a79, 0x60873b8872933e06, 0x780481cc19670350,
        0x7a48551760216885, 0xb5d68b918231e6ca, 0xa7e5571699aa5274, 0x7b6d309b2cfdcf01,
        0x04e77c3d474daeff, 0x4dbf099fd7247031, 0x5d70dca901130beb, 0x9f8b5f0df4182499,
        0x293a74c9686092da, 0xd09bdab6840f52b3, 0xc05d47f3ab302263, 0x6b79e62b884b65d6,
        0xa581106fc980c34d, 0xf081b7145ea2293e, 0xfb27243dd7c3f5ad, 0x5211bf8860ea667f,
        0x9455e65cb2385e7f, 0x0dfaf6731b449b33, 0x4ec98b3c6f5e68c7, 0x007bfd4a42ae936b,
        0x65c93061f8674518, 0x640816f17127c5d1, 0x6dd4bab17b7c3a74, 0x34d9268c256fa1ba,
        0x0b4d0c6b5b50d7f4, 0x30aa965bc9fadaff, 0xc0ac1d0c2771404d, 0xc5e64509abb76ef2,
        0xd606b11990624a36, 0x0d3f05d242ce2fb7, 0x469a803cb276fe32, 0xa4a44d177a3e23f4,
        0xb9d9a120dcc1ca03, 0x2e15af8165234a2e, 0x10609ba2720573d4, 0xaa4191b60368d1d5,
        0x333dd2300bc57762, 0xdf6ec48f79fb402f, 0x5ed20fcef1b734fa, 0x4c94924ec8be21ee,
        0x5abe6ad9d131e631, 0xbe10136a522e602d, 0x53671115c340e779, 0x9f392fe43e2144da,
    ];

    /// mersenne prime 2^61 - 1
    #[inline(always)]
    pub const fn M61() -> u64 {
        0x1fffffffffffffff
    }

    /// mersenne prime 2^31 - 1
    #[inline(always)]
    pub const fn M31() -> u64 {
        0x7fffffff
    }

    /// `log2i(uint64_t)`
    #[inline(always)]
    pub fn log2i(n: u64) -> i32 {
        63 - n.leading_zeros() as i32
    }

    /// `log2i(uint32_t)`
    #[inline(always)]
    pub fn log2i_u32(n: u32) -> i32 {
        31 - n.leading_zeros() as i32
    }

    #[inline(always)]
    pub fn popcnt(x: u64) -> i32 {
        x.count_ones() as i32
    }

    /// compute a * b mod 2^61-1
    #[inline]
    pub fn multiply_modM61(a: u64, b: u64) -> u64 {
        let ahi = a >> 32;
        let bhi = b >> 32;
        let alo = a & 0xffffffff;
        let blo = b & 0xffffffff;

        let term_64 = ahi.wrapping_mul(bhi);
        let term_32 = ahi.wrapping_mul(blo).wrapping_add(bhi.wrapping_mul(alo));
        let mut term_0 = alo.wrapping_mul(blo);

        term_0 = (term_0 & Self::M61()).wrapping_add(term_0 >> 61);
        term_0 = term_0.wrapping_add(((term_32 >> 29).wrapping_add(term_32 << 32)) & Self::M61());

        let ab61 = (term_64 << 3) | (term_0 >> 61);

        let mut result = (term_0 & Self::M61()).wrapping_add(ab61);
        if result >= Self::M61() {
            result -= Self::M61();
        }
        result
    }

    pub fn modexp_M61(a: u64, mut e: u64) -> u64 {
        debug_assert!(e > 0);
        let mut result = a;
        while e != 1 {
            result = Self::multiply_modM61(result, result);
            if e & 1 != 0 {
                result = Self::multiply_modM61(result, a);
            }
            e >>= 1;
        }
        result
    }

    /// compute a * b mod 2^31-1
    #[inline]
    pub fn multiply_modM31(a: u32, b: u32) -> u32 {
        let mut result = (a as u64) * (b as u64);
        result = (result >> 31) + (result & Self::M31());
        if result >= Self::M31() {
            result -= Self::M31();
        }
        result as u32
    }

    pub fn modexp_M31(a: u32, mut e: u64) -> u32 {
        debug_assert!(e > 0);
        let mut result = a;
        while e != 1 {
            result = Self::multiply_modM31(result, result);
            if e & 1 != 0 {
                result = Self::multiply_modM31(result, a);
            }
            e >>= 1;
        }
        result
    }

    /// `pair_hash<k>(a, b)`
    #[inline(always)]
    pub fn pair_hash(k: usize, a: u32, b: u32) -> u64 {
        (a as u64)
            .wrapping_add(Self::c[2 * k])
            .wrapping_mul((b as u64).wrapping_add(Self::c[2 * k + 1]))
    }

    pub fn sparse_combine(hash: &mut u64, index: HighsInt, mut value: u64) {
        value = ((value << 1) & Self::M61()) | 1;
        let a = Self::c[(index & 63) as usize] & Self::M61();
        let degree = ((index as i64 as u64) >> 6) + 1;
        *hash = hash.wrapping_add(Self::multiply_modM61(value, Self::modexp_M61(a, degree)));
        *hash = (*hash >> 61) + (*hash & Self::M61());
        if *hash >= Self::M61() {
            *hash -= Self::M61();
        }
        debug_assert!(*hash < Self::M61());
    }

    pub fn sparse_inverse_combine(hash: &mut u64, index: HighsInt, mut value: u64) {
        value = ((value << 1) & Self::M61()) | 1;
        let a = Self::c[(index & 63) as usize] & Self::M61();
        let degree = ((index as i64 as u64) >> 6) + 1;
        *hash = hash
            .wrapping_add(Self::M61() - Self::multiply_modM61(value, Self::modexp_M61(a, degree)));
        *hash = (*hash >> 61) + (*hash & Self::M61());
        if *hash >= Self::M61() {
            *hash -= Self::M61();
        }
        debug_assert!(*hash < Self::M61());
    }

    /// the overload of `sparse_combine` without a value
    pub fn sparse_combine_index(hash: &mut u64, index: HighsInt) {
        let a = Self::c[(index & 63) as usize] & Self::M61();
        let degree = ((index as i64 as u64) >> 6) + 1;
        *hash = hash.wrapping_add(Self::modexp_M61(a, degree));
        *hash = (*hash >> 61) + (*hash & Self::M61());
        if *hash >= Self::M61() {
            *hash -= Self::M61();
        }
        debug_assert!(*hash < Self::M61());
    }

    /// the overload of `sparse_inverse_combine` without a value
    pub fn sparse_inverse_combine_index(hash: &mut u64, index: HighsInt) {
        let a = Self::c[(index & 63) as usize] & Self::M61();
        let degree = ((index as i64 as u64) >> 6) + 1;
        *hash = hash.wrapping_add(Self::M61() - Self::modexp_M61(a, degree));
        *hash = (*hash >> 61) + (*hash & Self::M61());
        if *hash >= Self::M61() {
            *hash -= Self::M61();
        }
        debug_assert!(*hash < Self::M61());
    }

    pub fn sparse_combine32(hash: &mut u32, index: HighsInt, mut value: u64) {
        value = (Self::pair_hash(0, value as u32, (value >> 32) as u32) >> 33) | 1;
        let a = (Self::c[(index & 63) as usize] & Self::M31()) as u32;
        let degree = ((index as i64 as u64) >> 6) + 1;
        let mut result = *hash as u64;
        result += Self::multiply_modM31(value as u32, Self::modexp_M31(a, degree)) as u64;
        result = (result >> 31) + (result & Self::M31());
        if result >= Self::M31() {
            result -= Self::M31();
        }
        debug_assert!(result < Self::M31());
        *hash = result as u32;
    }

    pub fn sparse_inverse_combine32(hash: &mut u32, index: HighsInt, mut value: u64) {
        value = (Self::pair_hash(0, value as u32, (value >> 32) as u32) >> 33) | 1;
        let a = (Self::c[(index & 63) as usize] & Self::M31()) as u32;
        let degree = ((index as i64 as u64) >> 6) + 1;
        let mut result = *hash as u64;
        result +=
            Self::M31() - Self::multiply_modM31(value as u32, Self::modexp_M31(a, degree)) as u64;
        result = (result >> 31) + (result & Self::M31());
        if result >= Self::M31() {
            result -= Self::M31();
        }
        debug_assert!(result < Self::M31());
        *hash = result as u32;
    }

    #[inline(always)]
    pub const fn fibonacci_muliplier() -> u64 {
        0x9e3779b97f4a7c15
    }

    /// `vector_hash(vals, numvals)`
    pub fn vector_hash<T: HighsHashable>(vals: &[T]) -> u64 {
        Self::vector_hash_bytes(&bytes_of_slice(vals))
    }

    /// `vector_hash` on the object representation of the vector.
    pub fn vector_hash_bytes(data: &[u8]) -> u64 {
        // `pair` keeps its bytes between chunks: the last pair of a chunk copies
        // only its remaining bytes, as the C++ memcpy does.
        let mut pair = [0u8; 8];
        let mut hash: u64 = 0;
        let mut k: usize = 0;
        let mut p = 0usize;
        let end = data.len();

        while p != end {
            let num_bytes = (end - p).min(256);
            let num_pairs = (num_bytes + 7) / 8;
            let last_pair_bytes = num_bytes - (num_pairs - 1) * 8;
            let mut chunkhash = [0u64; 2];

            if num_pairs == 32 && hash != 0 {
                if hash >= Self::M61() {
                    hash -= Self::M61();
                }
                hash = Self::multiply_modM61(hash, Self::c[k & 63] & Self::M61());
                k += 1;
            }
            let mut n = num_pairs;
            while n >= 1 {
                let b = if n == 1 { last_pair_bytes } else { 8 };
                pair[..b].copy_from_slice(&data[p..p + b]);
                let w0 = u32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
                let w1 = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]);
                chunkhash[n & 1] = chunkhash[n & 1].wrapping_add(Self::pair_hash(32 - n, w0, w1));
                p += b;
                n -= 1;
            }

            hash = hash.wrapping_add((chunkhash[0] >> 3) ^ (chunkhash[1] >> 32));
        }

        hash.wrapping_mul(Self::fibonacci_muliplier())
    }

    /// `hash(val)`: dispatches on the C++ size of the value.
    #[inline]
    pub fn hash<T: HighsHashable + ?Sized>(val: &T) -> u64
    where
        T: Sized,
    {
        if T::SIZE == 0 {
            return val.highs_hash();
        }
        if T::SIZE > 64 {
            let mut bytes = vec![0u8; T::SIZE];
            val.write_bytes(&mut bytes);
            return Self::vector_hash_bytes(&bytes);
        }
        let mut bytes = [0u8; 64];
        val.write_bytes(&mut bytes[..T::SIZE]);
        Self::hash_object_bytes(&bytes, T::SIZE)
    }

    /// The fixed-size `hash` overloads on `size` bytes (zero-padded to 64).
    #[inline]
    pub fn hash_object_bytes(bytes: &[u8; 64], size: usize) -> u64 {
        let b = |i: usize| word(bytes, i);
        let ph = Self::pair_hash;
        let fib = Self::fibonacci_muliplier();
        match size {
            1..=8 => ph(1, b(0), b(1)) ^ (ph(0, b(0), b(1)) >> 32),
            9..=16 => (ph(0, b(0), b(1)) ^ (ph(1, b(2), b(3)) >> 32)).wrapping_mul(fib),
            17..=24 => (ph(0, b(0), b(1))
                ^ (ph(1, b(2), b(3)).wrapping_add(ph(2, b(4), b(5))) >> 32))
                .wrapping_mul(fib),
            25..=32 => (ph(0, b(0), b(1)).wrapping_add(ph(1, b(2), b(3)))
                ^ (ph(2, b(4), b(5)).wrapping_add(ph(3, b(6), b(7))) >> 32))
                .wrapping_mul(fib),
            33..=40 => (ph(0, b(0), b(1)).wrapping_add(ph(1, b(2), b(3)))
                ^ (ph(2, b(4), b(5)).wrapping_add(ph(3, b(6), b(7))).wrapping_add(ph(4, b(8), b(9)))
                    >> 32))
                .wrapping_mul(fib),
            41..=48 => (ph(0, b(0), b(1)).wrapping_add(ph(1, b(2), b(3))).wrapping_add(ph(2, b(4), b(5)))
                ^ (ph(3, b(6), b(7))
                    .wrapping_add(ph(4, b(8), b(9)))
                    .wrapping_add(ph(5, b(10), b(11)))
                    >> 32))
                .wrapping_mul(fib),
            49..=56 => (ph(0, b(0), b(1)).wrapping_add(ph(1, b(2), b(3))).wrapping_add(ph(2, b(4), b(5)))
                ^ (ph(3, b(6), b(7))
                    .wrapping_add(ph(4, b(8), b(9)))
                    .wrapping_add(ph(5, b(10), b(11)))
                    .wrapping_add(ph(6, b(12), b(13)))
                    >> 32))
                .wrapping_mul(fib),
            57..=64 => (ph(0, b(0), b(1))
                .wrapping_add(ph(1, b(2), b(3)))
                .wrapping_add(ph(2, b(4), b(5)))
                .wrapping_add(ph(3, b(6), b(7)))
                ^ (ph(4, b(8), b(9))
                    .wrapping_add(ph(5, b(10), b(11)))
                    .wrapping_add(ph(6, b(12), b(13)))
                    .wrapping_add(ph(7, b(14), b(15)))
                    >> 32))
                .wrapping_mul(fib),
            _ => unreachable!(),
        }
    }

    /// `equal(a, b)`
    #[inline(always)]
    pub fn equal<T: HighsHashable>(a: &T, b: &T) -> bool {
        a.highs_equal(b)
    }

    #[inline(always)]
    pub const fn golden_ratio_reciprocal() -> f64 {
        0.61803398874989484
    }

    pub fn double_hash_code(val: f64) -> u32 {
        let mut exponent: i32 = 0;
        let hashbits = std_frexp(val * Self::golden_ratio_reciprocal(), &mut exponent);
        let mut hashvalue = (exponent as i16 as u16) as u32;
        // (u16)(i16)double: the conversion of a double to i16 truncates
        hashvalue = (hashvalue << 16) | (double_to_i16(std_ldexp(hashbits, 15)) as u16 as u32);
        hashvalue
    }
}

/// `(i16)x` for a double x in the range of i16 (truncation toward zero).
#[inline(always)]
fn double_to_i16(x: f64) -> i16 {
    // x86-64 converts through a 32-bit int (cvttsd2si) and keeps the low 16 bits
    (x as i32) as i16
}

/// `HighsHasher`
#[derive(Clone, Copy, Default)]
pub struct HighsHasher;
impl HighsHasher {
    #[inline]
    pub fn call<T: HighsHashable>(&self, x: &T) -> u64 {
        HighsHashHelpers::hash(x)
    }
}

/// `HighsVectorHasher`
#[derive(Clone, Copy, Default)]
pub struct HighsVectorHasher;
impl HighsVectorHasher {
    #[inline]
    pub fn call<T: HighsHashable>(&self, vec: &[T]) -> u64 {
        HighsHashHelpers::vector_hash(vec)
    }
}

/// `HighsVectorEqual`
#[derive(Clone, Copy, Default)]
pub struct HighsVectorEqual;
impl HighsVectorEqual {
    #[inline]
    pub fn call<T: PartialEq>(&self, vec1: &[T], vec2: &[T]) -> bool {
        vec1 == vec2
    }
}

/// `HighsHashTableEntry<K, V>`. A set (`V = void` in C++) has `V = ()`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HighsHashTableEntry<K, V = ()> {
    pub key_: K,
    pub value_: V,
}

impl<K, V> HighsHashTableEntry<K, V> {
    #[inline(always)]
    pub fn new(key: K, value: V) -> Self {
        HighsHashTableEntry { key_: key, value_: value }
    }
    #[inline(always)]
    pub fn key(&self) -> &K {
        &self.key_
    }
    #[inline(always)]
    pub fn value(&self) -> &V {
        &self.value_
    }
    #[inline(always)]
    pub fn value_mut(&mut self) -> &mut V {
        &mut self.value_
    }
}

impl<K> From<K> for HighsHashTableEntry<K, ()> {
    #[inline(always)]
    fn from(key: K) -> Self {
        HighsHashTableEntry { key_: key, value_: () }
    }
}

/// `HighsHashTable<K, V>`: robin hood hashing with 7 bits of the hash as
/// metadata. Empty slots hold `Default` values in place of uninitialised memory.
#[derive(Clone, Debug)]
pub struct HighsHashTable<K, V = ()> {
    pub entries: Vec<HighsHashTableEntry<K, V>>,
    pub metadata: Vec<u8>,
    pub tableSizeMask: u64,
    pub numHashShift: u64,
    pub numElements: u64,
}

impl<K: HighsHashable + Default + Clone, V: Default + Clone> Default for HighsHashTable<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: HighsHashable + Default + Clone, V: Default + Clone> HighsHashTable<K, V> {
    pub fn new() -> Self {
        let mut t = HighsHashTable {
            entries: Vec::new(),
            metadata: Vec::new(),
            tableSizeMask: 0,
            numHashShift: 0,
            numElements: 0,
        };
        t.make_empty_table(128);
        t
    }

    pub fn with_capacity(min_capacity: u64) -> Self {
        let init_capacity: u64 =
            1u64 << ((128.0f64).max(8.0 * (min_capacity as f64) / 7.0).log2().ceil() as u64);
        let mut t = HighsHashTable {
            entries: Vec::new(),
            metadata: Vec::new(),
            tableSizeMask: 0,
            numHashShift: 0,
            numElements: 0,
        };
        t.make_empty_table(init_capacity);
        t
    }

    /// The occupied entries in the order of their slots (`begin()`..`end()`).
    pub fn iter(&self) -> impl Iterator<Item = &HighsHashTableEntry<K, V>> {
        self.metadata
            .iter()
            .zip(self.entries.iter())
            .filter(|(m, _)| Self::occupied(**m))
            .map(|(_, e)| e)
    }

    /// Mutable iteration in slot order; the keys must not be changed.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut HighsHashTableEntry<K, V>> {
        self.metadata
            .iter()
            .zip(self.entries.iter_mut())
            .filter(|(m, _)| Self::occupied(**m))
            .map(|(_, e)| e)
    }

    #[inline(always)]
    fn to_metadata(&self, hash: u64) -> u8 {
        ((hash >> self.numHashShift) as u8) | 0x80
    }

    #[inline(always)]
    const fn max_distance() -> u64 {
        127
    }

    fn make_empty_table(&mut self, capacity: u64) {
        self.tableSizeMask = capacity - 1;
        self.numHashShift = (64 - HighsHashHelpers::log2i(capacity)) as u64;
        debug_assert!(capacity == (1u64 << (64 - self.numHashShift)));
        self.numElements = 0;
        self.metadata = vec![0u8; capacity as usize];
        self.entries = vec![HighsHashTableEntry::default(); capacity as usize];
    }

    #[inline(always)]
    fn occupied(meta: u8) -> bool {
        meta & 0x80 != 0
    }

    #[inline(always)]
    fn distance_from_ideal_slot(&self, pos: u64) -> u64 {
        pos.wrapping_sub(self.metadata[pos as usize] as u64) & 0x7f
    }

    fn grow_table(&mut self) {
        let old_entries = std::mem::take(&mut self.entries);
        let old_metadata = std::mem::take(&mut self.metadata);
        let old_capacity = self.tableSizeMask + 1;
        self.make_empty_table(2 * old_capacity);
        for (m, e) in old_metadata.into_iter().zip(old_entries) {
            if Self::occupied(m) {
                self.insert_entry(e);
            }
        }
    }

    fn shrink_table(&mut self) {
        let old_entries = std::mem::take(&mut self.entries);
        let old_metadata = std::mem::take(&mut self.metadata);
        let old_capacity = self.tableSizeMask + 1;
        self.make_empty_table(old_capacity / 2);
        for (m, e) in old_metadata.into_iter().zip(old_entries) {
            if Self::occupied(m) {
                self.insert_entry(e);
            }
        }
    }

    /// returns (found, meta, startPos, maxPos, pos)
    #[inline]
    fn find_position(&self, key: &K) -> (bool, u8, u64, u64, u64) {
        let hash = HighsHashHelpers::hash(key);
        let start_pos = hash >> self.numHashShift;
        let max_pos = (start_pos + Self::max_distance()) & self.tableSizeMask;
        let meta = self.to_metadata(hash);

        let mut pos = start_pos;
        loop {
            let m = self.metadata[pos as usize];
            if !Self::occupied(m) {
                return (false, meta, start_pos, max_pos, pos);
            }
            if m == meta && HighsHashHelpers::equal(key, self.entries[pos as usize].key()) {
                return (true, meta, start_pos, max_pos, pos);
            }
            let current_distance = pos.wrapping_sub(start_pos) & self.tableSizeMask;
            if current_distance > self.distance_from_ideal_slot(pos) {
                return (false, meta, start_pos, max_pos, pos);
            }
            pos = (pos + 1) & self.tableSizeMask;
            if pos == max_pos {
                break;
            }
        }
        (false, meta, start_pos, max_pos, pos)
    }

    pub fn clear(&mut self) {
        if self.numElements != 0 {
            let capacity = self.tableSizeMask + 1;
            if capacity == 128 {
                for i in 0..128 {
                    if Self::occupied(self.metadata[i]) {
                        self.entries[i] = HighsHashTableEntry::default();
                    }
                    self.metadata[i] = 0;
                }
                self.numElements = 0;
            } else {
                self.make_empty_table(128);
            }
        }
    }

    pub fn find(&self, key: &K) -> Option<&V> {
        let (found, _, _, _, pos) = self.find_position(key);
        if found { Some(&self.entries[pos as usize].value_) } else { None }
    }

    pub fn find_mut(&mut self, key: &K) -> Option<&mut V> {
        let (found, _, _, _, pos) = self.find_position(key);
        if found { Some(&mut self.entries[pos as usize].value_) } else { None }
    }

    /// `operator[]`: the value of `key`, inserted as `V::default()` if absent.
    pub fn index_mut(&mut self, key: &K) -> &mut V {
        let (found, mut meta, mut start_pos, mut max_pos, mut pos) = self.find_position(key);
        if found {
            return &mut self.entries[pos as usize].value_;
        }

        if self.numElements == ((self.tableSizeMask + 1) * 7) / 8 || pos == max_pos {
            self.grow_table();
            return self.index_mut(key);
        }

        let insert_location = pos;
        let mut entry = HighsHashTableEntry { key_: key.clone(), value_: V::default() };
        self.numElements += 1;

        loop {
            if !Self::occupied(self.metadata[pos as usize]) {
                self.metadata[pos as usize] = meta;
                self.entries[pos as usize] = entry;
                return &mut self.entries[insert_location as usize].value_;
            }

            let current_distance = pos.wrapping_sub(start_pos) & self.tableSizeMask;
            let distance_of_current_occupant = self.distance_from_ideal_slot(pos);
            if current_distance > distance_of_current_occupant {
                // steal the position
                std::mem::swap(&mut entry, &mut self.entries[pos as usize]);
                std::mem::swap(&mut meta, &mut self.metadata[pos as usize]);
                start_pos = pos.wrapping_sub(distance_of_current_occupant) & self.tableSizeMask;
                max_pos = (start_pos + Self::max_distance()) & self.tableSizeMask;
            }
            pos = (pos + 1) & self.tableSizeMask;
            if pos == max_pos {
                break;
            }
        }

        self.grow_table();
        self.insert_entry(entry);
        self.index_mut(key)
    }

    /// `insert(key, value)`
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> bool {
        self.insert_entry(HighsHashTableEntry { key_: key, value_: value })
    }

    /// `insert(Entry)`
    pub fn insert_entry(&mut self, mut entry: HighsHashTableEntry<K, V>) -> bool {
        let (found, mut meta, mut start_pos, mut max_pos, mut pos) = self.find_position(&entry.key_);
        if found {
            return false;
        }

        if self.numElements == ((self.tableSizeMask + 1) * 7) / 8 || pos == max_pos {
            self.grow_table();
            return self.insert_entry(entry);
        }

        self.numElements += 1;

        loop {
            if !Self::occupied(self.metadata[pos as usize]) {
                self.metadata[pos as usize] = meta;
                self.entries[pos as usize] = entry;
                return true;
            }

            let current_distance = pos.wrapping_sub(start_pos) & self.tableSizeMask;
            let distance_of_current_occupant = self.distance_from_ideal_slot(pos);
            if current_distance > distance_of_current_occupant {
                // steal the position
                std::mem::swap(&mut entry, &mut self.entries[pos as usize]);
                std::mem::swap(&mut meta, &mut self.metadata[pos as usize]);
                start_pos = pos.wrapping_sub(distance_of_current_occupant) & self.tableSizeMask;
                max_pos = (start_pos + Self::max_distance()) & self.tableSizeMask;
            }
            pos = (pos + 1) & self.tableSizeMask;
            if pos == max_pos {
                break;
            }
        }

        self.grow_table();
        self.insert_entry(entry);
        true
    }

    pub fn erase(&mut self, key: &K) -> bool {
        let (found, _, _, _, mut pos) = self.find_position(key);
        if !found {
            return false;
        }
        self.entries[pos as usize] = HighsHashTableEntry::default();
        self.metadata[pos as usize] = 0;

        // retain at least a quarter of slots occupied, otherwise shrink the table
        // if its not at its minimum size already
        self.numElements -= 1;
        let capacity = self.tableSizeMask + 1;
        if capacity != 128 && self.numElements < capacity / 4 {
            self.shrink_table();
            return true;
        }

        // shift elements after pos backwards
        loop {
            let shift = (pos + 1) & self.tableSizeMask;
            if !Self::occupied(self.metadata[shift as usize]) {
                return true;
            }
            let dist = self.distance_from_ideal_slot(shift);
            if dist == 0 {
                return true;
            }
            self.entries[pos as usize] = std::mem::take(&mut self.entries[shift as usize]);
            self.metadata[pos as usize] = self.metadata[shift as usize];
            self.metadata[shift as usize] = 0;
            pos = shift;
        }
    }

    #[inline(always)]
    pub fn size(&self) -> i64 {
        self.numElements as i64
    }
}

impl<K: HighsHashable + Default + Clone> HighsHashTable<K, ()> {
    /// `insert(key)` of a set.
    #[inline]
    pub fn insert_key(&mut self, key: K) -> bool {
        self.insert_entry(HighsHashTableEntry { key_: key, value_: () })
    }

    #[inline]
    pub fn contains(&self, key: &K) -> bool {
        self.find(key).is_some()
    }
}

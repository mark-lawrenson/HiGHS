//! Port of `highs/ipm/basiclu/lu_def.h`.
//!
//! BASICLU partitions one integer and one floating-point store into arrays that
//! alias each other (`pivotcol` shares memory with `colcount_flink`, `pstack` is
//! `work1` reinterpreted). To keep the C's index arithmetic line by line, the port
//! carries such arrays as `P<T>`: a pointer with the number of elements that are
//! valid behind it, indexed with `lu_int` and checked against that length.

use std::ops::{Index, IndexMut};

pub type lu_int = i32;
pub const LU_INT_MAX: lu_int = i32::MAX;

pub const BASICLU_HASH: lu_int = 7743090;

pub const NO_TASK: lu_int = 0;
pub const SINGLETONS: lu_int = 1;
pub const SETUP_BUMP: lu_int = 2;
pub const FACTORIZE_BUMP: lu_int = 3;
pub const BUILD_FACTORS: lu_int = 4;

/// A C pointer into an array: `p[i]` is element `i` after it. `len` is how many
/// elements after it the array has, which every index is checked against.
pub struct P<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> Clone for P<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for P<T> {}

impl<T> Default for P<T> {
    fn default() -> Self {
        Self::null()
    }
}

impl<T> P<T> {
    pub const fn null() -> Self {
        P { ptr: std::ptr::null_mut(), len: 0 }
    }
    /// SAFETY: the caller keeps the slice alive and unmoved while the pointer is used,
    /// as the C caller does with its arrays.
    pub fn of(s: &mut [T]) -> Self {
        P { ptr: s.as_mut_ptr(), len: s.len() }
    }
    /// A pointer to an array that is only read through it.
    pub fn of_const(s: &[T]) -> Self {
        P { ptr: s.as_ptr() as *mut T, len: s.len() }
    }
    pub fn of_opt(s: Option<&mut [T]>) -> Self {
        match s {
            Some(s) => Self::of(s),
            None => Self::null(),
        }
    }
    pub fn is_null(&self) -> bool {
        self.ptr.is_null()
    }
    pub fn len(&self) -> usize {
        self.len
    }
    /// `p + off`
    #[inline]
    pub fn add(self, off: lu_int) -> Self {
        let off = off as usize;
        assert!(off <= self.len, "basiclu pointer offset out of range");
        // SAFETY: off is within the array.
        P { ptr: unsafe { self.ptr.add(off) }, len: self.len - off }
    }
    /// The same memory seen as an array of `U`, as the C does with `(void *)`.
    pub fn cast<U>(self) -> P<U> {
        let bytes = self.len * std::mem::size_of::<T>();
        P { ptr: self.ptr as *mut U, len: bytes / std::mem::size_of::<U>() }
    }
    /// The first `n` elements as a slice.
    pub fn slice<'a>(self, n: lu_int) -> &'a mut [T] {
        let n = n as usize;
        assert!(n <= self.len);
        if n == 0 {
            return &mut [];
        }
        // SAFETY: n elements are valid behind ptr; the slice is used at once.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, n) }
    }
}

impl<T: Copy> P<T> {
    /// memcpy(self, src, n)
    pub fn copy_from(self, src: P<T>, n: lu_int) {
        assert!(n as usize <= self.len && n as usize <= src.len);
        // SAFETY: both ranges are valid; memmove semantics allow overlap.
        unsafe { std::ptr::copy(src.ptr, self.ptr, n as usize) }
    }
    /// Set the first n elements to v (memset to zero in the C).
    pub fn fill(self, v: T, n: lu_int) {
        for x in self.slice(n) {
            *x = v;
        }
    }
}

impl<T> Index<lu_int> for P<T> {
    type Output = T;
    #[inline]
    fn index(&self, i: lu_int) -> &T {
        let i = i as usize;
        if i >= self.len {
            index_fail(i, self.len);
        }
        // SAFETY: checked against len.
        unsafe { &*self.ptr.add(i) }
    }
}

impl<T> IndexMut<lu_int> for P<T> {
    #[inline]
    fn index_mut(&mut self, i: lu_int) -> &mut T {
        let i = i as usize;
        if i >= self.len {
            index_fail(i, self.len);
        }
        // SAFETY: checked against len.
        unsafe { &mut *self.ptr.add(i) }
    }
}

#[cold]
#[inline(never)]
fn index_fail(i: usize, len: usize) -> ! {
    panic!("basiclu index {} out of range {}", i as isize, len)
}

#[inline]
pub fn lu_iswap(mut x: P<lu_int>, i: lu_int, j: lu_int) {
    let t = x[i];
    x[i] = x[j];
    x[j] = t;
}

#[inline]
pub fn lu_fswap(mut x: P<f64>, i: lu_int, j: lu_int) {
    let t = x[i];
    x[i] = x[j];
    x[j] = t;
}

/// `i += d` where `d` is a double expression: C converts `i` to double, adds, and
/// truncates the sum back.
#[inline]
pub fn add_f(i: lu_int, d: f64) -> lu_int {
    (i as f64 + d) as lu_int
}

/// C's `fmax`/`fmin` (NaN loses).
#[inline]
pub fn fmax(a: f64, b: f64) -> f64 {
    a.max(b)
}
#[inline]
pub fn fmin(a: f64, b: f64) -> f64 {
    a.min(b)
}

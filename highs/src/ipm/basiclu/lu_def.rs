//! Port of `highs/ipm/basiclu/lu_def.h`.
//!
//! BASICLU gives several names to the same workspace slots. Borrow the
//! stores for one call and share individual cells, never mutable references.
use std::cell::Cell;

/// `lu_int` is `int64_t` with `HIGHSINT64` and `int` otherwise, as `HighsInt` is.
pub type lu_int = crate::util::highs_int::HighsInt;
pub const LU_INT_MAX: lu_int = lu_int::MAX;

pub const BASICLU_HASH: lu_int = 7743090;

pub const NO_TASK: lu_int = 0;
pub const SINGLETONS: lu_int = 1;
pub const SETUP_BUMP: lu_int = 2;
pub const FACTORIZE_BUMP: lu_int = 3;
pub const BUILD_FACTORS: lu_int = 4;

/// Missing arguments are distinct from present, zero-length arrays.
#[derive(Clone, Copy, Default)]
pub enum View<'a, T> {
    #[default]
    Missing,
    Input(&'a [T]),
    Workspace(&'a [Cell<T>]),
}

impl<'a, T: Copy> View<'a, T> {
    pub fn of(values: &'a mut [T]) -> Self {
        Self::Workspace(Cell::from_mut(values).as_slice_of_cells())
    }

    pub fn of_opt(values: Option<&'a mut [T]>) -> Self {
        values.map_or(Self::Missing, Self::of)
    }

    pub fn is_missing(self) -> bool {
        matches!(self, Self::Missing)
    }

    pub fn tail(self, offset: lu_int) -> Self {
        match self {
            Self::Input(values) => Self::Input(&values[offset as usize..]),
            Self::Workspace(values) => Self::Workspace(&values[offset as usize..]),
            Self::Missing => panic!("missing BASICLU store"),
        }
    }

    #[inline]
    pub fn get(self, i: lu_int) -> T {
        match self {
            Self::Input(values) => values[i as usize],
            Self::Workspace(values) => values[i as usize].get(),
            Self::Missing => panic!("missing BASICLU store"),
        }
    }

    #[inline]
    pub fn set(self, i: lu_int, value: T) {
        let Self::Workspace(values) = self else {
            panic!("expected writable BASICLU store")
        };
        values[i as usize].set(value);
    }

    pub fn copy_from(self, source: Self, n: lu_int) {
        // Compaction may move a range within the same store.
        let original: Vec<_> = (0..n).map(|i| source.get(i)).collect();
        for (i, value) in original.into_iter().enumerate() {
            self.set(i as lu_int, value);
        }
    }

    pub fn fill(self, value: T, n: lu_int) {
        for i in 0..n {
            self.set(i, value);
        }
    }
}

#[inline]
pub fn lu_iswap(x: View<'_, lu_int>, i: lu_int, j: lu_int) {
    let t = x.get(i);
    x.set(i, x.get(j));
    x.set(j, t);
}

#[inline]
pub fn lu_fswap(x: View<'_, f64>, i: lu_int, j: lu_int) {
    let t = x.get(i);
    x.set(i, x.get(j));
    x.set(j, t);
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

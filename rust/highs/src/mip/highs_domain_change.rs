//! Port of `mip/HighsDomainChange.h`.
use crate::util::highs_int::HighsInt;
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(i32)]
pub enum HighsBoundType {
    #[default]
    kLower = 0,
    kUpper = 1,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HighsDomainChange {
    pub boundval: f64,
    pub column: HighsInt,
    pub boundtype: HighsBoundType,
}

impl HighsDomainChange {
    pub const fn new(boundval: f64, column: HighsInt, boundtype: HighsBoundType) -> Self {
        HighsDomainChange { boundval, column, boundtype }
    }
}

impl PartialEq for HighsDomainChange {
    fn eq(&self, other: &Self) -> bool {
        self.boundtype == other.boundtype && self.column == other.column && self.boundval == other.boundval
    }
}

/// The C++ `operator<`: by column, then bound type, then bound value.
impl PartialOrd for HighsDomainChange {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.lt_cpp(other) {
            Some(Ordering::Less)
        } else if other.lt_cpp(self) {
            Some(Ordering::Greater)
        } else {
            Some(Ordering::Equal)
        }
    }
}

impl HighsDomainChange {
    /// `operator<` of the C++.
    #[inline]
    pub fn lt_cpp(&self, other: &Self) -> bool {
        if self.column < other.column {
            return true;
        }
        if other.column < self.column {
            return false;
        }
        if (self.boundtype as HighsInt) < (other.boundtype as HighsInt) {
            return true;
        }
        if (other.boundtype as HighsInt) < (self.boundtype as HighsInt) {
            return false;
        }
        if self.boundval < other.boundval {
            return true;
        }
        false
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsSubstitution {
    pub substcol: HighsInt,
    pub staycol: HighsInt,
    pub scale: f64,
    pub offset: f64,
}

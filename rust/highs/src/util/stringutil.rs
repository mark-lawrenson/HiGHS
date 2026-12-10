//! Port of `highs/util/stringutil.cpp`, `highs/util/stringutil.h`.

// Signatures added by the hipo thread for HighsExternalApi; the util thread
// owns this file and ports the bodies.

pub struct HighsTextTable<const NumCols: usize> {}

impl<const NumCols: usize> HighsTextTable<NumCols> {
    pub fn new(headers: [String; NumCols]) -> Self {
        todo!()
    }
    pub fn add_row(&mut self, row: [String; NumCols]) {
        todo!()
    }
    pub fn render(&self, separator: &str) -> String {
        todo!()
    }
    pub fn sort_rows<const Column: usize>(&mut self) {
        todo!()
    }
}

// check if substring is contained in str, case insensitive
pub fn is_substring_case(str: Option<&str>, substring: Option<&str>) -> bool {
    todo!()
}

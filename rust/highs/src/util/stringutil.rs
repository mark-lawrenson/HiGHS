//! Port of `highs/util/stringutil.cpp`, `highs/util/stringutil.h`.
//!
//! Strings are handled as bytes, as `std::string` does; the character sets are
//! ASCII. Default arguments are explicit (`kDefaultNonChars`).

use crate::util::std_algo;

pub const kDefaultNonChars: &str = "\t\n\x0b\x0c\r ";
pub const kLegalIntegerCharacters: &str = "+-0123456789eE";
pub const kLegalDoubleCharacters: &str = ".+-0123456789eE";

/// `std::string::find_first_not_of(chars, pos)`
fn find_first_not_of(s: &str, chars: &str, pos: usize) -> Option<usize> {
    s.as_bytes().iter().enumerate().skip(pos).find(|(_, c)| !chars.as_bytes().contains(c)).map(|(i, _)| i)
}

/// `std::string::find_first_of(chars, pos)`
fn find_first_of(s: &str, chars: &str, pos: usize) -> Option<usize> {
    s.as_bytes().iter().enumerate().skip(pos).find(|(_, c)| chars.as_bytes().contains(c)).map(|(i, _)| i)
}

/// `std::string::find_last_not_of(chars)`
fn find_last_not_of(s: &str, chars: &str) -> Option<usize> {
    s.as_bytes().iter().rposition(|c| !chars.as_bytes().contains(c))
}

pub fn tolower(str: &mut String) {
    str.make_ascii_lowercase();
}

pub fn toupper(str: &mut String) {
    str.make_ascii_uppercase();
}

pub fn ltrim<'a>(str: &'a mut String, chars: &str) -> &'a mut String {
    match find_first_not_of(str, chars, 0) {
        Some(p) => {
            str.drain(..p);
        }
        None => str.clear(),
    }
    str
}

pub fn rtrim<'a>(str: &'a mut String, chars: &str) -> &'a mut String {
    match find_last_not_of(str, chars) {
        Some(p) => str.truncate(p + 1),
        None => str.clear(),
    }
    str
}

pub fn trim<'a>(str: &'a mut String, chars: &str) -> &'a mut String {
    rtrim(str, chars);
    ltrim(str, chars)
}

/// `joinString(begin, end, separator)`
pub fn join_string<S: AsRef<str>>(items: impl IntoIterator<Item = S>, separator: &str) -> String {
    let mut joined = String::new();
    for it in items {
        if !joined.is_empty() {
            joined += separator;
        }
        joined += it.as_ref();
    }
    joined
}

/// simple class for rendering aligned text table
#[derive(Clone, Debug)]
pub struct HighsTextTable<const NumCols: usize> {
    pub headers_: [String; NumCols],
    pub widths_: [usize; NumCols],
    pub rows_: Vec<[String; NumCols]>,
}

impl<const NumCols: usize> HighsTextTable<NumCols> {
    pub fn new(headers: [String; NumCols]) -> Self {
        let mut t = HighsTextTable { headers_: headers, widths_: [0; NumCols], rows_: Vec::new() };
        t.reset_widths();
        t
    }

    pub fn add_row(&mut self, row: [String; NumCols]) {
        for i in 0..NumCols {
            self.widths_[i] = self.widths_[i].max(row[i].len());
        }
        self.rows_.push(row);
    }

    pub fn clear(&mut self) {
        self.rows_.clear();
        self.reset_widths();
    }

    /// `render(separator = "  ")`
    pub fn render(&self, separator: &str) -> String {
        let mut rendered_table = String::new();
        let row_capacity = self.get_row_capacity(separator);
        rendered_table.reserve((self.rows_.len() + 2) * (row_capacity + 1));

        self.render_row(&mut rendered_table, &self.headers_, separator);
        rendered_table.push('\n');

        // render separator row
        rendered_table.push_str(&"-".repeat(self.widths_[0]));
        for i in 1..NumCols {
            rendered_table += separator;
            rendered_table.push_str(&"-".repeat(self.widths_[i]));
        }

        // render rows
        for row in &self.rows_ {
            rendered_table.push('\n');
            self.render_row(&mut rendered_table, row, separator);
        }

        rendered_table
    }

    pub fn num_columns(&self) -> usize {
        NumCols
    }

    pub fn num_rows(&self) -> usize {
        self.rows_.len()
    }

    /// `sortRows<Column>()`: libstdc++'s std::sort, which is not stable
    pub fn sort_rows<const Column: usize>(&mut self) {
        assert!(Column < NumCols, "Column out of range");
        std_algo::sort_by(&mut self.rows_, |lhs, rhs| lhs[Column] < rhs[Column]);
    }

    fn reset_widths(&mut self) {
        for i in 0..NumCols {
            self.widths_[i] = self.headers_[i].len();
        }
    }

    fn get_row_capacity(&self, separator: &str) -> usize {
        let mut row_capacity: usize = self.widths_.iter().sum();
        if NumCols > 1 {
            row_capacity += (NumCols - 1) * separator.len();
        }
        row_capacity
    }

    fn render_row(&self, out: &mut String, row: &[String; NumCols], separator: &str) {
        for i in 0..NumCols {
            if i != 0 {
                *out += separator;
            }
            *out += &row[i];
            out.push_str(&" ".repeat(self.widths_[i] - row[i].len()));
        }
    }
}

/// `is_empty(char c, chars)`
pub fn is_empty_char(c: u8, chars: &str) -> bool {
    chars.as_bytes().contains(&c)
}

/// `is_empty(std::string& str, chars)`
pub fn is_empty(str: &str, chars: &str) -> bool {
    find_first_not_of(str, chars, 0).is_none()
}

pub fn is_end(str: &str, end: usize, chars: &str) -> bool {
    find_first_not_of(str, chars, end).is_none()
}

pub fn first_word_end(str: &str, start: usize) -> usize {
    let chars = "\t\n\x0b\x0c\r ";
    let Some(next_word_start) = find_first_not_of(str, chars, start) else {
        return str.len();
    };
    match find_first_of(str, chars, next_word_start) {
        Some(e) => e,
        None => str.len(),
    }
}

pub fn first_word(str: &str, start: usize) -> String {
    // If start is (at least) the length of str there is no word
    if start >= str.len() {
        return String::new();
    }
    let chars = "\t\n\x0b\x0c\r ";
    let next_word_start = find_first_not_of(str, chars, start).expect("first_word: no word after start");
    let next_word_end = find_first_of(str, chars, next_word_start).unwrap_or(str.len());
    str[next_word_start..next_word_end].to_string()
}

/// check if substring is contained in str, case insensitive (`strncasecmp`);
/// None stands for a null pointer
pub fn is_substring_case(str: Option<&str>, substring: Option<&str>) -> bool {
    let (Some(str), Some(substring)) = (str, substring) else {
        return false;
    };
    let s = str.as_bytes();
    let sub = substring.as_bytes();
    if sub.is_empty() {
        return true;
    }
    if sub.len() > s.len() {
        return false;
    }
    s.windows(sub.len()).any(|w| w.eq_ignore_ascii_case(sub))
}

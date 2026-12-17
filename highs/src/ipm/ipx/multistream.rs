//! Port of `highs/ipm/ipx/multistream.h`: an ostream that writes to several
//! streams. IPX writes to stdout when `display` is set, and to its logfile.

use std::fs::File;
use std::io::Write;

#[derive(Default)]
pub struct Multistream {
    pub stdout: bool,
    pub file: Option<File>,
}

impl Multistream {
    pub fn clear(&mut self) {
        self.stdout = false;
        self.file = None;
    }
    pub fn write_str(&mut self, s: &str) {
        if self.stdout {
            print!("{s}");
        }
        if let Some(f) = self.file.as_mut() {
            let _ = f.write_all(s.as_bytes());
        }
    }
}

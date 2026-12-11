//! Port of `highs/util/HSet.cpp`, `highs/util/HSet.h` (ported by factor for
//! HEkkPrimal, with util's agreement through the coordinator).
//!
//! The C++ `FILE* log_stream` is the stream debug output goes to; here
//! `output_flag` sends it to stdout, which is where HiGHS passes it.
use crate::util::highs_int::HighsInt;

pub const min_entry: HighsInt = 0;
pub const no_pointer: HighsInt = min_entry - 1;

#[derive(Debug, Clone, Default)]
pub struct HSet {
    count_: HighsInt,
    entry_: Vec<HighsInt>,
    setup_: bool,
    debug_: bool,
    allow_assert_: bool,
    output_flag_: bool,
    max_entry_: HighsInt,
    pointer_: Vec<HighsInt>,
}

impl HSet {
    /// Initialise a set. Neither limit is binding, but more efficient
    /// memory-wise if known in advance. The C++ defaults are
    /// output_flag = false, debug = false, allow_assert = true
    pub fn setup(&mut self, size: HighsInt, max_entry: HighsInt, output_flag: bool, debug: bool, allow_assert: bool) -> bool {
        self.setup_ = false;
        if size <= 0 {
            return false;
        }
        if max_entry < min_entry {
            return false;
        }
        self.max_entry_ = max_entry;
        self.debug_ = debug;
        self.allow_assert_ = allow_assert;
        self.output_flag_ = output_flag;
        self.entry_.resize(size as usize, 0);
        self.pointer_.clear();
        self.pointer_.resize((self.max_entry_ + 1) as usize, no_pointer);
        self.count_ = 0;
        self.setup_ = true;
        true
    }

    /// `setup(size, max_entry)` with the C++ defaults
    pub fn setup_default(&mut self, size: HighsInt, max_entry: HighsInt) -> bool {
        self.setup(size, max_entry, false, false, true)
    }

    pub fn clear(&mut self) {
        if !self.setup_ {
            self.setup_default(1, 0);
        }
        self.pointer_.clear();
        self.pointer_.resize((self.max_entry_ + 1) as usize, no_pointer);
        self.count_ = 0;
        if self.debug_ {
            self.debug();
        }
    }

    pub fn add(&mut self, entry: HighsInt) -> bool {
        if entry < min_entry {
            return false;
        }
        if !self.setup_ {
            self.setup_default(1, entry);
        }
        if entry > self.max_entry_ {
            self.pointer_.resize((entry + 1) as usize, 0);
            for ix in self.max_entry_ + 1..entry {
                self.pointer_[ix as usize] = no_pointer;
            }
            self.max_entry_ = entry;
        } else if self.pointer_[entry as usize] > no_pointer {
            if self.debug_ {
                self.debug();
            }
            return false;
        }
        let mut size = self.entry_.len() as HighsInt;
        if self.count_ == size {
            size += 1;
            self.entry_.resize(size as usize, 0);
        }
        self.pointer_[entry as usize] = self.count_;
        self.entry_[self.count_ as usize] = entry;
        self.count_ += 1;
        if self.debug_ {
            self.debug();
        }
        true
    }

    pub fn remove(&mut self, entry: HighsInt) -> bool {
        if !self.setup_ {
            self.setup_default(1, 0);
            if self.debug_ {
                self.debug();
            }
            return false;
        }
        if entry < min_entry {
            return false;
        }
        if entry > self.max_entry_ {
            return false;
        }
        let pointer = self.pointer_[entry as usize];
        if pointer == no_pointer {
            return false;
        }
        self.pointer_[entry as usize] = no_pointer;
        if pointer < self.count_ - 1 {
            let last_entry = self.entry_[(self.count_ - 1) as usize];
            self.entry_[pointer as usize] = last_entry;
            self.pointer_[last_entry as usize] = pointer;
        }
        self.count_ -= 1;
        if self.debug_ {
            self.debug();
        }
        true
    }

    pub fn in_(&self, entry: HighsInt) -> bool {
        if entry < min_entry {
            return false;
        }
        if entry > self.max_entry_ {
            return false;
        }
        self.pointer_[entry as usize] != no_pointer
    }

    pub fn count(&self) -> HighsInt {
        self.count_
    }

    pub fn entry(&self) -> &Vec<HighsInt> {
        &self.entry_
    }

    pub fn print(&self) {
        if !self.setup_ || !self.output_flag_ {
            return;
        }
        let size = self.entry_.len();
        print!("\nSet({}, {}):\n", size, self.max_entry_);
        print!("Pointers: Pointers|");
        for ix in 0..=self.max_entry_ as usize {
            if self.pointer_[ix] != no_pointer {
                print!(" {:4}", self.pointer_[ix]);
            }
        }
        println!();
        print!("          Entries |");
        for ix in 0..=self.max_entry_ as usize {
            if self.pointer_[ix] != no_pointer {
                print!(" {:4}", ix);
            }
        }
        println!();
        print!("Entries:  Indices |");
        for ix in 0..self.count_ {
            print!(" {:4}", ix);
        }
        println!();
        print!("          Entries |");
        for ix in 0..self.count_ as usize {
            print!(" {:4}", self.entry_[ix]);
        }
        println!();
    }

    pub fn debug(&self) -> bool {
        let fail = |message: String| {
            if self.output_flag_ {
                print!("{message}");
                self.print();
            }
            if self.allow_assert_ {
                panic!("HSet::debug: {message}");
            }
            false
        };
        if !self.setup_ {
            if self.output_flag_ {
                println!("HSet: ERROR setup_ not called");
            }
            if self.allow_assert_ {
                panic!("HSet::debug: setup_ not called");
            }
            return false;
        }
        if self.max_entry_ < min_entry {
            return fail(format!("HSet: ERROR max_entry_ = {} < {}\n", self.max_entry_, min_entry));
        }
        let size = self.entry_.len() as HighsInt;
        if size < self.count_ {
            return fail(format!("HSet: ERROR entry_.size() = {} is less than count_ = {}\n", size, self.count_));
        }
        let mut count: HighsInt = 0;
        for ix in 0..=self.max_entry_ {
            let pointer = self.pointer_[ix as usize];
            if pointer == no_pointer {
                continue;
            }
            if !(pointer >= 0 && pointer < self.count_) {
                return fail(format!("HSet: ERROR pointer_[{}] = {} is not in [0, {}]\n", ix, pointer, self.count_));
            }
            count += 1;
            let entry = self.entry_[pointer as usize];
            if entry != ix {
                return fail(format!("HSet: ERROR entry_[{}] is {}, not {}\n", pointer, entry, ix));
            }
        }
        if count != self.count_ {
            return fail(format!("HSet: ERROR pointer_ has {} pointers, not {}\n", count, self.count_));
        }
        true
    }
}

//! Port of `highs/util/HighsUndoStack.h`.

use std::cell::Cell;

/// Recorded fields must outlive the stack. Cell lets the caller keep
/// changing the same field between saves without aliasing mutable borrows.
#[derive(Default)]
pub struct HighsUndoStack<'a> {
    undo_: Vec<Box<dyn FnOnce() + 'a>>,
}

impl<'a> HighsUndoStack<'a> {
    pub fn set<T: Copy>(&mut self, field: &'a Cell<T>, value: T) {
        self.save(field);
        field.set(value);
    }
    pub fn save<T: Copy>(&mut self, field: &'a Cell<T>) {
        let old = field.get();
        self.undo_.push(Box::new(move || field.set(old)));
    }
    pub fn mark(&self) -> usize {
        self.undo_.len()
    }
    pub fn reset_to(&mut self, mark: usize) {
        while self.undo_.len() > mark {
            self.undo_.pop().unwrap()();
        }
    }
    pub fn reset(&mut self) {
        self.reset_to(0);
    }
}

impl Drop for HighsUndoStack<'_> {
    fn drop(&mut self) {
        self.reset();
    }
}

#[test]
fn reset_to_mark_and_drop() {
    let value = Cell::new(1);
    let flag = Cell::new(false);
    {
        let mut undo = HighsUndoStack::default();
        undo.set(&value, 2);
        let mark = undo.mark();
        undo.save(&flag);
        flag.set(true);
        undo.set(&value, 3);
        undo.set(&value, 4);
        undo.reset_to(mark);
        assert_eq!(value.get(), 2);
        assert!(!flag.get());
    }
    assert_eq!(value.get(), 1);
}

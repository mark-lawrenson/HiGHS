//! Port of `highs/util/HighsDataStack.h`.

#![forbid(unsafe_code)]

use std::any::Any;
use std::sync::Arc;

/// Postsolve bookmarks are byte offsets in the C++ layout. Keep those offsets
/// but share immutable, typed values between independent postsolve cursors.
#[derive(Clone, Debug, Default)]
pub struct HighsDataStack {
    records: Vec<(usize, Arc<dyn Any + Send + Sync>)>,
    cursor: usize,
}

impl HighsDataStack {
    pub fn reset_position(&mut self) {
        self.cursor = self.records.len();
    }

    fn previous<T: 'static>(&mut self) -> &T {
        let value = self.records[self.cursor - 1].1.downcast_ref().expect("wrong postsolve record type");
        self.cursor -= 1;
        value
    }

    pub fn push<T: Copy + Send + Sync + 'static>(&mut self, r: &T) {
        self.records.push((self.get_current_data_size() + size_of::<T>(), Arc::new(*r)));
    }

    pub fn pop<T: Copy + 'static>(&mut self, r: &mut T) {
        *r = *self.previous::<T>();
    }

    /// `push(const std::vector<T>&)`: the elements, then their count as a `size_t`.
    pub fn push_vec<T: Copy + Send + Sync + 'static>(&mut self, r: &[T]) {
        let end = self.get_current_data_size() + size_of_val(r) + size_of::<usize>();
        self.records.push((end, Arc::new(r.to_vec())));
    }

    /// `pop(std::vector<T>&)`.
    pub fn pop_vec<T: Copy + 'static>(&mut self, r: &mut Vec<T>) {
        r.clone_from(self.previous::<Vec<T>>());
    }

    pub fn set_position(&mut self, position: usize) {
        self.cursor = self.records.partition_point(|&(end, _)| end <= position);
    }

    pub fn get_current_data_size(&self) -> usize {
        self.records.last().map_or(0, |record| record.0)
    }
}

#[test]
fn postsolve_can_revisit_a_reduction_by_byte_offset() {
    use crate::presolve::highs_postsolve_stack::LinearTransform;
    let mut stack = HighsDataStack::default();
    stack.reset_position();
    stack.push(&LinearTransform {
        scale: -2.,
        constant: 1.5,
        col: 7,
    });
    let mark = stack.get_current_data_size();
    assert_eq!(mark, size_of::<LinearTransform>());
    stack.push_vec(&[2i32, -4]);
    stack.push_vec::<i32>(&[]);
    stack.push(&true);
    assert_eq!(
        stack.get_current_data_size(),
        mark + 8 + 2 * size_of::<usize>() + 1
    );
    stack.reset_position();
    let mut flag = false;
    stack.pop(&mut flag);
    assert!(flag);
    let mut values = vec![1i32];
    stack.pop_vec(&mut values);
    assert!(values.is_empty());
    stack.pop_vec(&mut values);
    assert_eq!(values, [2, -4]);
    let mut transform = LinearTransform::default();
    stack.pop(&mut transform);
    assert_eq!(
        (transform.scale, transform.constant, transform.col),
        (-2., 1.5, 7)
    );
    let mut copy = stack.clone();
    copy.set_position(mark);
    transform.col = -1;
    copy.pop(&mut transform);
    assert_eq!(transform.col, 7);
}

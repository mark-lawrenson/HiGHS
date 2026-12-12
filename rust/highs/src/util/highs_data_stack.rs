//! Port of `highs/util/HighsDataStack.h`.

use std::any::TypeId;
use std::mem::MaybeUninit;

/// A stack of values stored as their bytes, as the C++ memcpys them.
#[derive(Clone, Debug, Default)]
pub struct HighsDataStack {
    // Padding bytes in reduction structs are not necessarily initialized.
    data: Vec<MaybeUninit<u8>>,
    // Keep byte offsets for postsolve, but never reinterpret an arbitrary
    // offset or a different type as a valid Rust value.
    records: Vec<(usize, TypeId)>,
    cursor: usize,
}

impl HighsDataStack {
    pub fn reset_position(&mut self) {
        self.cursor = self.records.len();
    }

    fn append<T: Copy>(&mut self, r: &[T]) {
        let offset = self.data.len();
        self.data
            .resize(offset + size_of_val(r), MaybeUninit::uninit());
        // SAFETY: the new tail fits the entire slice, including its padding.
        unsafe {
            std::ptr::copy_nonoverlapping(
                r.as_ptr().cast(),
                self.data[offset..].as_mut_ptr(),
                size_of_val(r),
            );
        }
    }

    fn previous<T: 'static>(&mut self) -> &[MaybeUninit<u8>] {
        let (end, ty) = self.records[self.cursor - 1];
        assert_eq!(ty, TypeId::of::<T>());
        self.cursor -= 1;
        let start = if self.cursor == 0 {
            0
        } else {
            self.records[self.cursor - 1].0
        };
        &self.data[start..end]
    }

    pub fn push<T: Copy + Send + Sync + 'static>(&mut self, r: &T) {
        self.append(std::slice::from_ref(r));
        self.records.push((self.data.len(), TypeId::of::<T>()));
    }

    pub fn pop<T: Copy + 'static>(&mut self, r: &mut T) {
        let bytes = self.previous::<T>();
        // SAFETY: previous verified the exact Copy type recorded by push.
        *r = unsafe { bytes.as_ptr().cast::<T>().read_unaligned() };
    }

    /// `push(const std::vector<T>&)`: the elements, then their count as a `size_t`.
    pub fn push_vec<T: Copy + Send + Sync + 'static>(&mut self, r: &[T]) {
        self.append(r);
        self.append(&[r.len()]);
        self.records.push((self.data.len(), TypeId::of::<Vec<T>>()));
    }

    /// `pop(std::vector<T>&)`.
    pub fn pop_vec<T: Copy + 'static>(&mut self, r: &mut Vec<T>) {
        let bytes = self.previous::<Vec<T>>();
        let offset = bytes.len() - size_of::<usize>();
        // SAFETY: push_vec appended a usize after the typed slice.
        let count = unsafe { bytes[offset..].as_ptr().cast::<usize>().read_unaligned() };
        r.clear();
        r.reserve(count);
        // SAFETY: the checked record holds count valid T values and the
        // destination has room for all of them, including any padding.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), r.as_mut_ptr().cast(), offset);
            r.set_len(count);
        }
    }

    pub fn set_position(&mut self, position: usize) {
        self.cursor = self.records.partition_point(|&(end, _)| end <= position);
    }

    pub fn get_current_data_size(&self) -> usize {
        self.data.len()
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

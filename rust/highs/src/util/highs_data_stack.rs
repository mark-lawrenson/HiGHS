//! Port of `highs/util/HighsDataStack.h`.

// Signatures added by the presolve thread (HighsPostsolveStack needs them);
// util owns this file and fills in the bodies.

/// A stack of values stored as their bytes, as the C++ memcpys them.
#[derive(Clone, Debug, Default)]
pub struct HighsDataStack {
    pub data: Vec<u8>,
    pub position: usize,
}

impl HighsDataStack {
    pub fn reset_position(&mut self) {
        todo!()
    }

    /// `push(const T&)` for a trivially copyable `T`.
    pub fn push<T: Copy>(&mut self, r: &T) {
        todo!()
    }

    /// `pop(T&)` for a trivially copyable `T`.
    pub fn pop<T: Copy>(&mut self, r: &mut T) {
        todo!()
    }

    /// `push(const std::vector<T>&)`: the elements, then their count as a `size_t`.
    pub fn push_vec<T: Copy>(&mut self, r: &[T]) {
        todo!()
    }

    /// `pop(std::vector<T>&)`.
    pub fn pop_vec<T: Copy>(&mut self, r: &mut Vec<T>) {
        todo!()
    }

    pub fn set_position(&mut self, position: usize) {
        todo!()
    }

    pub fn get_current_data_size(&self) -> usize {
        todo!()
    }
}

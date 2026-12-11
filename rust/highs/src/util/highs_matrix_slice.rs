//! Port of `highs/util/HighsMatrixSlice.h`.
//!
//! Ported by presolve, its only user, with the coordinator's agreement.
//!
//! Each slice is an iterator over `HighsSliceNonzero`. As in the C++, it holds
//! raw pointers into its owner's arrays, so the owner (HPresolve) can change
//! the matrix while it iterates. Like the C++ range-for, an iterator advances
//! lazily: the links of the current node are read when the next element is
//! asked for, after the loop body ran. `position()` is the C++
//! `iterator::position()`, the node of the element last returned.

use crate::util::highs_int::HighsInt;

/// `HighsSliceNonzero`: the index and value the iterator points at, read when
/// the element is returned.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsSliceNonzero {
    pub index_: HighsInt,
    pub value_: f64,
}

impl HighsSliceNonzero {
    #[inline]
    pub fn index(&self) -> HighsInt {
        self.index_
    }
    #[inline]
    pub fn value(&self) -> f64 {
        self.value_
    }
}

// SAFETY (all slices below): the pointers point into vectors of the slice's
// creator, which are neither reallocated nor freed while the slice is used, as
// in the C++.

#[inline(always)]
unsafe fn rd<T: Copy>(p: *const T, i: HighsInt) -> T {
    *p.add(i as usize)
}

/// `HighsMatrixSlice<HighsEmptySlice>`.
#[derive(Clone, Copy, Debug, Default)]
pub struct HighsEmptySlice;

impl Iterator for HighsEmptySlice {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<HighsSliceNonzero> {
        None
    }
}

/// `HighsMatrixSlice<HighsCompressedSlice>`.
#[derive(Clone, Copy, Debug)]
pub struct HighsCompressedSlice {
    index: *const HighsInt,
    value: *const f64,
    len: HighsInt,
    pos: HighsInt,
}

impl HighsCompressedSlice {
    pub fn new(index: &[HighsInt], value: &[f64], len: HighsInt) -> Self {
        HighsCompressedSlice { index: index.as_ptr(), value: value.as_ptr(), len, pos: 0 }
    }
}

impl Iterator for HighsCompressedSlice {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<HighsSliceNonzero> {
        if self.pos >= self.len {
            return None;
        }
        // SAFETY: see above.
        let nz = unsafe { HighsSliceNonzero { index_: rd(self.index, self.pos), value_: rd(self.value, self.pos) } };
        self.pos += 1;
        Some(nz)
    }
}

/// `HighsMatrixSlice<HighsIndexedSlice>`: indices into dense values.
#[derive(Clone, Copy, Debug)]
pub struct HighsIndexedSlice {
    index: *const HighsInt,
    dense_values: *const f64,
    len: HighsInt,
    pos: HighsInt,
}

impl HighsIndexedSlice {
    pub fn new(index: &[HighsInt], dense_values: &[f64], len: HighsInt) -> Self {
        HighsIndexedSlice { index: index.as_ptr(), dense_values: dense_values.as_ptr(), len, pos: 0 }
    }
}

impl Iterator for HighsIndexedSlice {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<HighsSliceNonzero> {
        if self.pos >= self.len {
            return None;
        }
        // SAFETY: see above.
        let nz = unsafe {
            let i = rd(self.index, self.pos);
            HighsSliceNonzero { index_: i, value_: rd(self.dense_values, i) }
        };
        self.pos += 1;
        Some(nz)
    }
}

/// `HighsMatrixSlice<HighsTripletListSlice>`: a linked list of triplets.
#[derive(Clone, Copy, Debug)]
pub struct HighsTripletListSlice {
    node_index: *const HighsInt,
    node_value: *const f64,
    node_next: *const HighsInt,
    current_node: HighsInt,
    started: bool,
}

impl HighsTripletListSlice {
    pub fn new(node_index: &[HighsInt], node_value: &[f64], node_next: &[HighsInt], head: HighsInt) -> Self {
        HighsTripletListSlice {
            node_index: node_index.as_ptr(),
            node_value: node_value.as_ptr(),
            node_next: node_next.as_ptr(),
            current_node: head,
            started: false,
        }
    }

    pub fn position(&self) -> HighsInt {
        self.current_node
    }
}

impl Iterator for HighsTripletListSlice {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<HighsSliceNonzero> {
        // SAFETY: see above.
        unsafe {
            if self.started {
                if self.current_node == -1 {
                    return None;
                }
                self.current_node = rd(self.node_next, self.current_node);
            }
            self.started = true;
            if self.current_node == -1 {
                return None;
            }
            Some(HighsSliceNonzero {
                index_: rd(self.node_index, self.current_node),
                value_: rd(self.node_value, self.current_node),
            })
        }
    }
}

/// `HighsMatrixSlice<HighsTripletTreeSlicePreOrder>`.
#[derive(Clone, Debug)]
pub struct HighsTripletTreeSlicePreOrder {
    node_index: *const HighsInt,
    node_value: *const f64,
    node_left: *const HighsInt,
    node_right: *const HighsInt,
    stack: Vec<HighsInt>,
    current_node: HighsInt,
    started: bool,
}

impl HighsTripletTreeSlicePreOrder {
    pub fn new(
        node_index: &[HighsInt],
        node_value: &[f64],
        node_left: &[HighsInt],
        node_right: &[HighsInt],
        root: HighsInt,
    ) -> Self {
        let mut stack = Vec::new();
        // avoid allocation if there are no elements
        if root != -1 {
            stack.reserve(16);
            stack.push(-1);
        }
        HighsTripletTreeSlicePreOrder {
            node_index: node_index.as_ptr(),
            node_value: node_value.as_ptr(),
            node_left: node_left.as_ptr(),
            node_right: node_right.as_ptr(),
            stack,
            current_node: root,
            started: false,
        }
    }

    pub fn position(&self) -> HighsInt {
        self.current_node
    }
}

impl Iterator for HighsTripletTreeSlicePreOrder {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<HighsSliceNonzero> {
        // SAFETY: see above.
        unsafe {
            if self.started {
                if self.current_node == -1 {
                    return None;
                }
                let c = self.current_node;
                let l = rd(self.node_left, c);
                let r = rd(self.node_right, c);
                if l != -1 {
                    if r != -1 {
                        self.stack.push(r);
                    }
                    self.current_node = l;
                } else if r != -1 {
                    self.current_node = r;
                } else {
                    self.current_node = self.stack.pop().unwrap();
                }
            }
            self.started = true;
            if self.current_node == -1 {
                return None;
            }
            Some(HighsSliceNonzero {
                index_: rd(self.node_index, self.current_node),
                value_: rd(self.node_value, self.current_node),
            })
        }
    }
}

/// `HighsMatrixSlice<HighsTripletTreeSliceInOrder>`.
#[derive(Clone, Debug)]
pub struct HighsTripletTreeSliceInOrder {
    node_index: *const HighsInt,
    node_value: *const f64,
    node_left: *const HighsInt,
    node_right: *const HighsInt,
    stack: Vec<HighsInt>,
    current_node: HighsInt,
    started: bool,
}

impl HighsTripletTreeSliceInOrder {
    pub fn new(
        node_index: &[HighsInt],
        node_value: &[f64],
        node_left: &[HighsInt],
        node_right: &[HighsInt],
        root: HighsInt,
    ) -> Self {
        let mut s = HighsTripletTreeSliceInOrder {
            node_index: node_index.as_ptr(),
            node_value: node_value.as_ptr(),
            node_left: node_left.as_ptr(),
            node_right: node_right.as_ptr(),
            stack: Vec::new(),
            current_node: root,
            started: false,
        };
        // avoid allocation if there are no elements
        if root == -1 {
            return s;
        }
        s.stack.reserve(16);
        s.stack.push(-1);
        // SAFETY: see above.
        unsafe {
            while rd(s.node_left, s.current_node) != -1 {
                s.stack.push(s.current_node);
                s.current_node = rd(s.node_left, s.current_node);
            }
        }
        s
    }

    pub fn position(&self) -> HighsInt {
        self.current_node
    }
}

impl Iterator for HighsTripletTreeSliceInOrder {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<HighsSliceNonzero> {
        // SAFETY: see above.
        unsafe {
            if self.started {
                if self.current_node == -1 {
                    return None;
                }
                let r = rd(self.node_right, self.current_node);
                if r != -1 {
                    self.current_node = r;
                    while rd(self.node_left, self.current_node) != -1 {
                        self.stack.push(self.current_node);
                        self.current_node = rd(self.node_left, self.current_node);
                    }
                } else {
                    self.current_node = self.stack.pop().unwrap();
                }
            }
            self.started = true;
            if self.current_node == -1 {
                return None;
            }
            Some(HighsSliceNonzero {
                index_: rd(self.node_index, self.current_node),
                value_: rd(self.node_value, self.current_node),
            })
        }
    }
}

/// `HighsMatrixSlice<HighsTripletPositionSlice>`: the triplets at a list of
/// positions.
#[derive(Clone, Copy, Debug)]
pub struct HighsTripletPositionSlice {
    node_index: *const HighsInt,
    node_value: *const f64,
    node_positions: *const HighsInt,
    len: HighsInt,
    pos: HighsInt,
    current_node: HighsInt,
}

impl HighsTripletPositionSlice {
    pub fn new(node_index: &[HighsInt], node_value: &[f64], node_positions: &[HighsInt], len: HighsInt) -> Self {
        HighsTripletPositionSlice {
            node_index: node_index.as_ptr(),
            node_value: node_value.as_ptr(),
            node_positions: node_positions.as_ptr(),
            len,
            pos: 0,
            current_node: 0,
        }
    }

    pub fn position(&self) -> HighsInt {
        self.current_node
    }
}

impl Iterator for HighsTripletPositionSlice {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<HighsSliceNonzero> {
        if self.pos >= self.len {
            return None;
        }
        // SAFETY: see above.
        let nz = unsafe {
            self.current_node = rd(self.node_positions, self.pos);
            HighsSliceNonzero {
                index_: rd(self.node_index, self.current_node),
                value_: rd(self.node_value, self.current_node),
            }
        };
        self.pos += 1;
        Some(nz)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // root 2; 2 -> (0, 4); 0 -> (-, 1); 4 -> (3, 5)
    const LEFT: [HighsInt; 6] = [-1, -1, 0, -1, 3, -1];
    const RIGHT: [HighsInt; 6] = [1, -1, 4, -1, 5, -1];
    const INDEX: [HighsInt; 6] = [0, 10, 20, 30, 40, 50];
    const VALUE: [f64; 6] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5];

    #[test]
    fn tree_orders() {
        let pre: Vec<HighsInt> =
            HighsTripletTreeSlicePreOrder::new(&INDEX, &VALUE, &LEFT, &RIGHT, 2).map(|nz| nz.index()).collect();
        assert_eq!(pre, vec![20, 0, 10, 40, 30, 50]);
        let ino: Vec<f64> =
            HighsTripletTreeSliceInOrder::new(&INDEX, &VALUE, &LEFT, &RIGHT, 2).map(|nz| nz.value()).collect();
        assert_eq!(ino, vec![0.5, 1.5, 2.5, 3.5, 4.5, 5.5]);
        assert_eq!(HighsTripletTreeSliceInOrder::new(&INDEX, &VALUE, &LEFT, &RIGHT, -1).count(), 0);
    }

    #[test]
    fn list_and_positions() {
        let next: [HighsInt; 6] = [-1, 5, -1, 0, -1, 3];
        let l: Vec<HighsInt> = HighsTripletListSlice::new(&INDEX, &VALUE, &next, 1).map(|nz| nz.index()).collect();
        assert_eq!(l, vec![10, 50, 30, 0]);
        let positions = [4, 1];
        let mut it = HighsTripletPositionSlice::new(&INDEX, &VALUE, &positions, 2);
        assert_eq!(it.next().unwrap().index(), 40);
        assert_eq!(it.position(), 4);
        assert_eq!(it.next().unwrap().value(), 1.5);
        assert!(it.next().is_none());
    }
}

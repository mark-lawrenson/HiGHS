//! Port of `highs/util/HighsMatrixSlice.h`.
//!
//! Read-only iterators borrow their storage. A loop that edits the matrix keeps
//! only a cursor and borrows the current links for each step, after the loop body.

use crate::util::highs_int::HighsInt;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HighsSliceNonzero {
    pub index_: HighsInt,
    pub value_: f64,
}

impl HighsSliceNonzero {
    pub fn index(&self) -> HighsInt {
        self.index_
    }
    pub fn value(&self) -> f64 {
        self.value_
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HighsEmptySlice;

impl Iterator for HighsEmptySlice {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<Self::Item> {
        None
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HighsCompressedSlice<'a> {
    index: &'a [HighsInt],
    value: &'a [f64],
}

impl<'a> HighsCompressedSlice<'a> {
    pub fn new(index: &'a [HighsInt], value: &'a [f64], len: HighsInt) -> Self {
        Self { index: &index[..len as usize], value: &value[..len as usize] }
    }
}

impl Iterator for HighsCompressedSlice<'_> {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<Self::Item> {
        Some(HighsSliceNonzero { index_: *self.index.split_off_first()?, value_: *self.value.split_off_first()? })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HighsIndexedSlice<'a> {
    index: &'a [HighsInt],
    dense_values: &'a [f64],
}

impl<'a> HighsIndexedSlice<'a> {
    pub fn new(index: &'a [HighsInt], dense_values: &'a [f64], len: HighsInt) -> Self {
        Self { index: &index[..len as usize], dense_values }
    }
}

impl Iterator for HighsIndexedSlice<'_> {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<Self::Item> {
        let i = *self.index.split_off_first()?;
        Some(HighsSliceNonzero { index_: i, value_: self.dense_values[i as usize] })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ListCursor {
    node: HighsInt,
    started: bool,
}

impl ListCursor {
    pub(crate) fn new(head: HighsInt) -> Self {
        Self { node: head, started: false }
    }

    pub(crate) fn next(&mut self, links: &[HighsInt]) -> Option<usize> {
        if self.started && self.node != -1 {
            self.node = links[self.node as usize];
        }
        self.started = true;
        (self.node != -1).then_some(self.node as usize)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HighsTripletListSlice<'a> {
    index: &'a [HighsInt],
    value: &'a [f64],
    links: &'a [HighsInt],
    cursor: ListCursor,
}

impl<'a> HighsTripletListSlice<'a> {
    pub fn new(index: &'a [HighsInt], value: &'a [f64], links: &'a [HighsInt], head: HighsInt) -> Self {
        Self { index, value, links, cursor: ListCursor::new(head) }
    }

    pub fn position(&self) -> HighsInt {
        self.cursor.node
    }
}

impl Iterator for HighsTripletListSlice<'_> {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<Self::Item> {
        let p = self.cursor.next(self.links)?;
        Some(HighsSliceNonzero { index_: self.index[p], value_: self.value[p] })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PreOrderCursor {
    node: HighsInt,
    started: bool,
    stack: Vec<HighsInt>,
}

impl PreOrderCursor {
    pub(crate) fn new(root: HighsInt) -> Self {
        Self { node: root, started: false, stack: Vec::with_capacity(if root == -1 { 0 } else { 16 }) }
    }

    pub(crate) fn next(&mut self, left: &[HighsInt], right: &[HighsInt]) -> Option<usize> {
        if self.started && self.node != -1 {
            let p = self.node as usize;
            if right[p] != -1 {
                self.stack.push(right[p]);
            }
            self.node = if left[p] != -1 { left[p] } else { self.stack.pop().unwrap_or(-1) };
        }
        self.started = true;
        (self.node != -1).then_some(self.node as usize)
    }
}

#[derive(Clone, Debug)]
pub struct HighsTripletTreeSlicePreOrder<'a> {
    index: &'a [HighsInt],
    value: &'a [f64],
    left: &'a [HighsInt],
    right: &'a [HighsInt],
    cursor: PreOrderCursor,
}

impl<'a> HighsTripletTreeSlicePreOrder<'a> {
    pub fn new(index: &'a [HighsInt], value: &'a [f64], left: &'a [HighsInt], right: &'a [HighsInt], root: HighsInt) -> Self {
        Self { index, value, left, right, cursor: PreOrderCursor::new(root) }
    }

    pub fn position(&self) -> HighsInt {
        self.cursor.node
    }
}

impl Iterator for HighsTripletTreeSlicePreOrder<'_> {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<Self::Item> {
        let p = self.cursor.next(self.left, self.right)?;
        Some(HighsSliceNonzero { index_: self.index[p], value_: self.value[p] })
    }
}

#[derive(Clone, Debug)]
pub struct HighsTripletTreeSliceInOrder<'a> {
    index: &'a [HighsInt],
    value: &'a [f64],
    left: &'a [HighsInt],
    right: &'a [HighsInt],
    stack: Vec<HighsInt>,
    node: HighsInt,
    started: bool,
}

impl<'a> HighsTripletTreeSliceInOrder<'a> {
    pub fn new(index: &'a [HighsInt], value: &'a [f64], left: &'a [HighsInt], right: &'a [HighsInt], root: HighsInt) -> Self {
        let stack = Vec::with_capacity(if root == -1 { 0 } else { 16 });
        let mut it = Self { index, value, left, right, stack, node: root, started: false };
        it.descend();
        it
    }

    fn descend(&mut self) {
        while self.node != -1 && self.left[self.node as usize] != -1 {
            self.stack.push(self.node);
            self.node = self.left[self.node as usize];
        }
    }

    pub fn position(&self) -> HighsInt {
        self.node
    }
}

impl Iterator for HighsTripletTreeSliceInOrder<'_> {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<Self::Item> {
        if self.started && self.node != -1 {
            self.node = self.right[self.node as usize];
            if self.node == -1 {
                self.node = self.stack.pop().unwrap_or(-1);
            } else {
                self.descend();
            }
        }
        self.started = true;
        if self.node == -1 {
            return None;
        }
        let p = self.node as usize;
        Some(HighsSliceNonzero { index_: self.index[p], value_: self.value[p] })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HighsTripletPositionSlice<'a> {
    index: &'a [HighsInt],
    value: &'a [f64],
    positions: &'a [HighsInt],
    node: HighsInt,
}

impl<'a> HighsTripletPositionSlice<'a> {
    pub fn new(index: &'a [HighsInt], value: &'a [f64], positions: &'a [HighsInt], len: HighsInt) -> Self {
        Self { index, value, positions: &positions[..len as usize], node: 0 }
    }

    pub fn position(&self) -> HighsInt {
        self.node
    }
}

impl Iterator for HighsTripletPositionSlice<'_> {
    type Item = HighsSliceNonzero;
    fn next(&mut self) -> Option<Self::Item> {
        self.node = *self.positions.split_off_first()?;
        let p = self.node as usize;
        Some(HighsSliceNonzero { index_: self.index[p], value_: self.value[p] })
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
    fn cursors_follow_links_after_mutation() {
        let mut next = vec![1, -1];
        let mut list = ListCursor::new(0);
        assert_eq!(list.next(&next), Some(0));
        next = vec![2, -1, 1];
        assert_eq!(list.next(&next), Some(2));
        assert_eq!(list.next(&next), Some(1));
        assert_eq!(list.next(&next), None);

        let mut tree = PreOrderCursor::new(2);
        let mut left = LEFT;
        assert_eq!(tree.next(&left, &RIGHT), Some(2));
        left[2] = 1;
        assert_eq!(tree.next(&left, &RIGHT), Some(1));
        assert_eq!(tree.next(&left, &RIGHT), Some(4));
        left[4] = -1;
        assert_eq!(tree.next(&left, &RIGHT), Some(5));
        assert_eq!(tree.next(&left, &RIGHT), None);
    }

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

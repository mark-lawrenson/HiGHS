//! Port of `highs/util/HighsRbTree.h`.
//!
//! The C++ `RbTree<Impl>` is a CRTP base; here it is the trait [`RbTree`],
//! whose required methods are the ones the C++ `Impl` provides (`getRbTreeLinks`,
//! `getKey`) plus access to the root. `CacheMinRbTree<Impl>` is the same trait
//! with `cached_first`/`set_cached_first` implemented: then `first()`, `link`
//! and `unlink` keep the cached minimum, as the C++ subclass does.
//!
//! Overloads: `first(x)` is `first_from(x)`, `last(x)` is `last_from(x)`,
//! `find(key, treeRoot)` is `find_from(key, root)`, and `link(z)` (which
//! searches the parent) is `link_by_key(z)`.

use std::fmt::Debug;

/// An integral link type of a red-black tree (`HighsInt` or `int64_t`): the
/// parent is stored as `p + 1` in the unsigned type of the same width, with
/// the color in the top bit.
pub trait RbLink: Copy + PartialEq + Default + Debug {
    const NO_LINK: Self;
    /// `colorBitPos()`
    const COLOR_BIT_POS: u32;
    /// the value as its unsigned type, zero extended
    fn to_bits(self) -> u64;
    /// the inverse of `to_bits`
    fn from_bits(b: u64) -> Self;
    /// `p + 1` as the unsigned type (`(ParentStorageType)(p + 1)`)
    fn parent_bits(self) -> u64;
    /// `((T)bits) - 1`
    fn from_parent_bits(b: u64) -> Self;
    fn idx(self) -> usize;
}

impl RbLink for i32 {
    const NO_LINK: i32 = -1;
    const COLOR_BIT_POS: u32 = 31;
    #[inline(always)]
    fn to_bits(self) -> u64 {
        self as u32 as u64
    }
    #[inline(always)]
    fn from_bits(b: u64) -> i32 {
        b as u32 as i32
    }
    #[inline(always)]
    fn parent_bits(self) -> u64 {
        self.wrapping_add(1) as u32 as u64
    }
    #[inline(always)]
    fn from_parent_bits(b: u64) -> i32 {
        (b as u32 as i32).wrapping_sub(1)
    }
    #[inline(always)]
    fn idx(self) -> usize {
        self as usize
    }
}

impl RbLink for i64 {
    const NO_LINK: i64 = -1;
    const COLOR_BIT_POS: u32 = 63;
    #[inline(always)]
    fn to_bits(self) -> u64 {
        self as u64
    }
    #[inline(always)]
    fn from_bits(b: u64) -> i64 {
        b as i64
    }
    #[inline(always)]
    fn parent_bits(self) -> u64 {
        self.wrapping_add(1) as u64
    }
    #[inline(always)]
    fn from_parent_bits(b: u64) -> i64 {
        (b as i64).wrapping_sub(1)
    }
    #[inline(always)]
    fn idx(self) -> usize {
        self as usize
    }
}

/// `RbTreeLinks<T>`. `parent_and_color` holds the bits of the C++
/// `ParentStorageType` in a `T` of the same width.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RbTreeLinks<T> {
    pub child: [T; 2],
    pub parent_and_color: T,
}

pub const kLeft: usize = 0;
pub const kRight: usize = 1;

impl<T: RbLink> RbTreeLinks<T> {
    #[inline(always)]
    fn color_bit_mask() -> u64 {
        1u64 << T::COLOR_BIT_POS
    }
    #[inline(always)]
    pub fn get_color(&self) -> bool {
        (self.parent_and_color.to_bits() >> T::COLOR_BIT_POS) != 0
    }
    #[inline(always)]
    pub fn is_black(&self) -> bool {
        !self.get_color()
    }
    #[inline(always)]
    pub fn is_red(&self) -> bool {
        self.get_color()
    }
    #[inline(always)]
    pub fn make_red(&mut self) {
        self.parent_and_color = T::from_bits(self.parent_and_color.to_bits() | Self::color_bit_mask());
    }
    #[inline(always)]
    pub fn make_black(&mut self) {
        self.parent_and_color = T::from_bits(self.parent_and_color.to_bits() & !Self::color_bit_mask());
    }
    #[inline(always)]
    pub fn set_color(&mut self, color: bool) {
        self.make_black();
        self.parent_and_color =
            T::from_bits(self.parent_and_color.to_bits() | ((color as u64) << T::COLOR_BIT_POS));
    }
    #[inline(always)]
    pub fn set_parent(&mut self, p: T) {
        let bits = (Self::color_bit_mask() & self.parent_and_color.to_bits()) | p.parent_bits();
        self.parent_and_color = T::from_bits(bits);
    }
    #[inline(always)]
    pub fn get_parent(&self) -> T {
        T::from_parent_bits(self.parent_and_color.to_bits() & !Self::color_bit_mask())
    }
}

#[inline(always)]
const fn opposite(dir: usize) -> usize {
    1 - dir
}

/// `RbTree<Impl>` (and `CacheMinRbTree<Impl>` when `cached_first` is given).
pub trait RbTree {
    type Key: PartialOrd;
    type Link: RbLink;

    /// the C++ `rootNode` reference
    fn root_node(&self) -> Self::Link;
    fn set_root_node(&mut self, root: Self::Link);
    fn get_rb_tree_links(&self, node: Self::Link) -> &RbTreeLinks<Self::Link>;
    fn get_rb_tree_links_mut(&mut self, node: Self::Link) -> &mut RbTreeLinks<Self::Link>;
    fn get_key(&self, node: Self::Link) -> Self::Key;

    /// `CacheMinRbTree`'s `first_`; None for a plain `RbTree`.
    fn cached_first(&self) -> Option<Self::Link> {
        None
    }
    fn set_cached_first(&mut self, _first: Self::Link) {}

    // ---- private helpers of the C++ class

    #[inline]
    fn rb_is_red(&self, node: Self::Link) -> bool {
        node != Self::Link::NO_LINK && self.get_rb_tree_links(node).is_red()
    }
    #[inline]
    fn rb_is_black(&self, node: Self::Link) -> bool {
        node == Self::Link::NO_LINK || self.get_rb_tree_links(node).is_black()
    }
    #[inline]
    fn rb_make_red(&mut self, node: Self::Link) {
        self.get_rb_tree_links_mut(node).make_red()
    }
    #[inline]
    fn rb_make_black(&mut self, node: Self::Link) {
        self.get_rb_tree_links_mut(node).make_black()
    }
    #[inline]
    fn rb_set_color(&mut self, node: Self::Link, color: u32) {
        self.get_rb_tree_links_mut(node).set_color(color != 0)
    }
    #[inline]
    fn rb_get_color(&self, node: Self::Link) -> u32 {
        self.get_rb_tree_links(node).get_color() as u32
    }
    #[inline]
    fn rb_set_parent(&mut self, node: Self::Link, parent: Self::Link) {
        self.get_rb_tree_links_mut(node).set_parent(parent)
    }
    #[inline]
    fn rb_get_parent(&self, node: Self::Link) -> Self::Link {
        self.get_rb_tree_links(node).get_parent()
    }
    #[inline]
    fn rb_get_child(&self, node: Self::Link, dir: usize) -> Self::Link {
        self.get_rb_tree_links(node).child[dir]
    }
    #[inline]
    fn rb_set_child(&mut self, node: Self::Link, dir: usize, child: Self::Link) {
        self.get_rb_tree_links_mut(node).child[dir] = child
    }

    fn rb_rotate(&mut self, x: Self::Link, dir: usize) {
        let no = Self::Link::NO_LINK;
        let y = self.rb_get_child(x, opposite(dir));
        let y_dir = self.rb_get_child(y, dir);
        self.rb_set_child(x, opposite(dir), y_dir);
        if y_dir != no {
            self.rb_set_parent(y_dir, x);
        }

        let p_x = self.rb_get_parent(x);
        self.rb_set_parent(y, p_x);

        if p_x == no {
            self.set_root_node(y);
        } else {
            let d = ((x != self.rb_get_child(p_x, dir)) as usize) ^ dir;
            self.rb_set_child(p_x, d, y);
        }

        self.rb_set_child(y, dir, x);
        self.rb_set_parent(x, y);
    }

    fn rb_insert_fixup(&mut self, mut z: Self::Link) {
        let no = Self::Link::NO_LINK;
        let mut p_z = self.rb_get_parent(z);
        while self.rb_is_red(p_z) {
            let mut z_grand_parent = self.rb_get_parent(p_z);
            debug_assert!(z_grand_parent != no);

            let dir = (self.rb_get_child(z_grand_parent, kLeft) == p_z) as usize;

            let y = self.rb_get_child(z_grand_parent, dir);
            if self.rb_is_red(y) {
                self.rb_make_black(p_z);
                self.rb_make_black(y);
                self.rb_make_red(z_grand_parent);
                z = z_grand_parent;
            } else {
                if z == self.rb_get_child(p_z, dir) {
                    z = p_z;
                    self.rb_rotate(z, opposite(dir));
                    p_z = self.rb_get_parent(z);
                    z_grand_parent = self.rb_get_parent(p_z);
                    debug_assert!(z_grand_parent != no);
                }

                self.rb_make_black(p_z);
                self.rb_make_red(z_grand_parent);
                self.rb_rotate(z_grand_parent, dir);
            }

            p_z = self.rb_get_parent(z);
        }

        let root = self.root_node();
        self.rb_make_black(root);
    }

    fn rb_transplant(&mut self, u: Self::Link, v: Self::Link, nil_parent: &mut Self::Link) {
        let no = Self::Link::NO_LINK;
        let p = self.rb_get_parent(u);

        if p == no {
            self.set_root_node(v);
        } else {
            let d = (u != self.rb_get_child(p, kLeft)) as usize;
            self.rb_set_child(p, d, v);
        }

        if v == no {
            *nil_parent = p;
        } else {
            self.rb_set_parent(v, p);
        }
    }

    fn rb_delete_fixup(&mut self, mut x: Self::Link, nil_parent: Self::Link) {
        let no = Self::Link::NO_LINK;
        while x != self.root_node() && self.rb_is_black(x) {
            let p = if x == no { nil_parent } else { self.rb_get_parent(x) };
            let dir = (x == self.rb_get_child(p, kLeft)) as usize;
            let mut w = self.rb_get_child(p, dir);
            debug_assert!(w != no);

            if self.rb_is_red(w) {
                self.rb_make_black(w);
                self.rb_make_red(p);
                self.rb_rotate(p, opposite(dir));
                w = self.rb_get_child(p, dir);
                debug_assert!(w != no);
            }

            if self.rb_is_black(self.rb_get_child(w, kLeft)) && self.rb_is_black(self.rb_get_child(w, kRight)) {
                self.rb_make_red(w);
                x = p;
            } else {
                if self.rb_is_black(self.rb_get_child(w, dir)) {
                    let c = self.rb_get_child(w, opposite(dir));
                    self.rb_make_black(c);
                    self.rb_make_red(w);
                    self.rb_rotate(w, dir);
                    w = self.rb_get_child(p, dir);
                }
                let color = self.rb_get_color(p);
                self.rb_set_color(w, color);
                self.rb_make_black(p);
                let c = self.rb_get_child(w, dir);
                self.rb_make_black(c);
                self.rb_rotate(p, opposite(dir));
                x = self.root_node();
            }
        }

        if x != no {
            self.rb_make_black(x);
        }
    }

    // ---- public interface

    fn empty(&self) -> bool {
        self.root_node() == Self::Link::NO_LINK
    }

    /// `first(x)`
    fn first_from(&self, mut x: Self::Link) -> Self::Link {
        let no = Self::Link::NO_LINK;
        if x == no {
            return no;
        }
        loop {
            let l_x = self.rb_get_child(x, kLeft);
            if l_x == no {
                return x;
            }
            x = l_x;
        }
    }

    /// `last(x)`
    fn last_from(&self, mut x: Self::Link) -> Self::Link {
        let no = Self::Link::NO_LINK;
        if x == no {
            return no;
        }
        loop {
            let r_x = self.rb_get_child(x, kRight);
            if r_x == no {
                return x;
            }
            x = r_x;
        }
    }

    /// `first()`: the cached minimum of a `CacheMinRbTree`
    fn first(&self) -> Self::Link {
        match self.cached_first() {
            Some(f) => f,
            None => self.first_from(self.root_node()),
        }
    }

    fn last(&self) -> Self::Link {
        self.last_from(self.root_node())
    }

    fn successor(&self, mut x: Self::Link) -> Self::Link {
        let no = Self::Link::NO_LINK;
        let mut y = self.rb_get_child(x, kRight);
        if y != no {
            return self.first_from(y);
        }
        y = self.rb_get_parent(x);
        while y != no && x == self.rb_get_child(y, kRight) {
            x = y;
            y = self.rb_get_parent(x);
        }
        y
    }

    fn predecessor(&self, mut x: Self::Link) -> Self::Link {
        let no = Self::Link::NO_LINK;
        let mut y = self.rb_get_child(x, kLeft);
        if y != no {
            return self.last_from(y);
        }
        y = self.rb_get_parent(x);
        while y != no && x == self.rb_get_child(y, kLeft) {
            x = y;
            y = self.rb_get_parent(x);
        }
        y
    }

    /// `find(key, treeRoot)`
    fn find_from(&self, key: &Self::Key, tree_root: Self::Link) -> (Self::Link, bool) {
        let no = Self::Link::NO_LINK;
        let mut y = no;
        let mut x = tree_root;
        while x != no {
            let kx = self.get_key(x);
            let cmp = 1 - (kx < *key) as i32 + (*key < kx) as i32;
            match cmp {
                0 => {
                    y = x;
                    x = self.rb_get_child(y, kRight);
                }
                1 => return (x, true),
                _ => {
                    y = x;
                    x = self.rb_get_child(y, kLeft);
                }
            }
        }
        (y, false)
    }

    fn find(&self, key: &Self::Key) -> (Self::Link, bool) {
        self.find_from(key, self.root_node())
    }

    /// `link(z, parent)`
    fn link(&mut self, z: Self::Link, parent: Self::Link) {
        let no = Self::Link::NO_LINK;
        if let Some(first) = self.cached_first() {
            if first == parent && (parent == no || self.get_key(z) < self.get_key(parent)) {
                self.set_cached_first(z);
            }
        }

        self.rb_set_parent(z, parent);
        if parent == no {
            self.set_root_node(z);
        } else {
            let d = (self.get_key(parent) < self.get_key(z)) as usize;
            self.rb_set_child(parent, d, z);
        }

        self.rb_set_child(z, kLeft, no);
        self.rb_set_child(z, kRight, no);
        self.rb_make_red(z);
        self.rb_insert_fixup(z);
    }

    /// `link(z)`: searches the parent, then calls `link(z, parent)`
    fn link_by_key(&mut self, z: Self::Link) {
        let no = Self::Link::NO_LINK;
        let mut y = no;
        let mut x = self.root_node();
        while x != no {
            y = x;
            let d = (self.get_key(x) < self.get_key(z)) as usize;
            x = self.rb_get_child(y, d);
        }
        self.link(z, y);
    }

    fn unlink(&mut self, z: Self::Link) {
        let no = Self::Link::NO_LINK;
        if let Some(first) = self.cached_first() {
            if z == first {
                let s = self.successor(first);
                self.set_cached_first(s);
            }
        }

        let mut nil_parent = no;
        let mut y = z;
        let mut y_was_black = self.rb_is_black(y);
        let x;

        if self.rb_get_child(z, kLeft) == no {
            x = self.rb_get_child(z, kRight);
            self.rb_transplant(z, x, &mut nil_parent);
        } else if self.rb_get_child(z, kRight) == no {
            x = self.rb_get_child(z, kLeft);
            self.rb_transplant(z, x, &mut nil_parent);
        } else {
            y = self.first_from(self.rb_get_child(z, kRight));
            y_was_black = self.rb_is_black(y);
            x = self.rb_get_child(y, kRight);
            if self.rb_get_parent(y) == z {
                if x == no {
                    nil_parent = y;
                } else {
                    self.rb_set_parent(x, y);
                }
            } else {
                let yr = self.rb_get_child(y, kRight);
                self.rb_transplant(y, yr, &mut nil_parent);
                let z_right = self.rb_get_child(z, kRight);
                self.rb_set_child(y, kRight, z_right);
                self.rb_set_parent(z_right, y);
            }
            self.rb_transplant(z, y, &mut nil_parent);
            let z_left = self.rb_get_child(z, kLeft);
            self.rb_set_child(y, kLeft, z_left);
            self.rb_set_parent(z_left, y);
            let color = self.rb_get_color(z);
            self.rb_set_color(y, color);
        }

        if y_was_black {
            self.rb_delete_fixup(x, nil_parent);
        }
    }
}

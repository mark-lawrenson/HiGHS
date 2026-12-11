//! Port of `extern/metis/libmetis/gklib.c`: the routines METIS generates from
//! GKlib's templates. The BLAS and allocation templates are slice operations
//! at their points of use; the priority queue is
//! GK_MKPQUEUE(rpq, rpq_t, rkv_t, real_t, idx_t, rkvmalloc, REAL_MAX, key_gt),
//! a max-heap. The random routines are in `gklib::gk_mkrandom`.
use crate::ext::metis::libmetis::gklib_defs::{rkv_t, rpq_t};
use crate::ext::metis::metis::{REAL_MAX, idx_t, real_t};

pub use crate::ext::metis::gklib::gk_mkrandom::{irand, irandArrayPermute, irandInRange};

#[inline]
fn key_lt(a: real_t, b: real_t) -> bool {
    a > b
}

/// isum(n, x, incx)
#[inline]
pub fn isum(n: idx_t, x: &[idx_t], incx: usize) -> idx_t {
    let mut sum: idx_t = 0;
    for i in 0..n as usize {
        sum = sum.wrapping_add(x[i * incx]);
    }
    sum
}

impl rpq_t {
    /// rpqCreate: creates and initializes a priority queue
    pub fn rpqCreate(maxnodes: usize) -> rpq_t {
        rpq_t { nnodes: 0, maxnodes, heap: vec![rkv_t::default(); maxnodes], locator: vec![-1; maxnodes] }
    }

    /// rpqReset: resets the priority queue
    pub fn rpqReset(&mut self) {
        let mut i = self.nnodes as isize - 1;
        while i >= 0 {
            self.locator[self.heap[i as usize].val as usize] = -1;
            i -= 1;
        }
        self.nnodes = 0;
    }

    /// rpqLength: returns the length of the queue
    pub fn rpqLength(&self) -> usize {
        self.nnodes
    }

    /// rpqInsert: adds an item in the priority queue
    pub fn rpqInsert(&mut self, node: idx_t, key: real_t) -> i32 {
        let heap = &mut self.heap;
        let locator = &mut self.locator;
        let mut i = self.nnodes as isize;
        self.nnodes += 1;
        while i > 0 {
            let j = (i - 1) >> 1;
            if key_lt(key, heap[j as usize].key) {
                heap[i as usize] = heap[j as usize];
                locator[heap[i as usize].val as usize] = i;
                i = j;
            } else {
                break;
            }
        }
        heap[i as usize].key = key;
        heap[i as usize].val = node;
        locator[node as usize] = i;
        0
    }

    /// Moves the hole at i to its place for newkey (filter-up or filter-down)
    /// and stores (newkey, node) there.
    fn place(&mut self, mut i: isize, node: idx_t, newkey: real_t, oldkey: real_t) {
        let heap = &mut self.heap;
        let locator = &mut self.locator;
        if key_lt(newkey, oldkey) {
            // Filter-up
            while i > 0 {
                let j = (i - 1) >> 1;
                if key_lt(newkey, heap[j as usize].key) {
                    heap[i as usize] = heap[j as usize];
                    locator[heap[i as usize].val as usize] = i;
                    i = j;
                } else {
                    break;
                }
            }
        } else {
            // Filter down
            let nnodes = self.nnodes as isize;
            loop {
                let mut j = (i << 1) + 1;
                if j >= nnodes {
                    break;
                }
                if key_lt(heap[j as usize].key, newkey) {
                    if j + 1 < nnodes && key_lt(heap[(j + 1) as usize].key, heap[j as usize].key) {
                        j += 1;
                    }
                    heap[i as usize] = heap[j as usize];
                    locator[heap[i as usize].val as usize] = i;
                    i = j;
                } else if j + 1 < nnodes && key_lt(heap[(j + 1) as usize].key, newkey) {
                    j += 1;
                    heap[i as usize] = heap[j as usize];
                    locator[heap[i as usize].val as usize] = i;
                    i = j;
                } else {
                    break;
                }
            }
        }
        heap[i as usize].key = newkey;
        heap[i as usize].val = node;
        locator[node as usize] = i;
    }

    /// rpqDelete: deletes an item from the priority queue
    pub fn rpqDelete(&mut self, node: idx_t) -> i32 {
        let i = self.locator[node as usize];
        self.locator[node as usize] = -1;

        self.nnodes -= 1;
        if self.nnodes > 0 && self.heap[self.nnodes].val != node {
            let node = self.heap[self.nnodes].val;
            let newkey = self.heap[self.nnodes].key;
            let oldkey = self.heap[i as usize].key;
            self.place(i, node, newkey, oldkey);
        }
        0
    }

    /// rpqUpdate: updates the key value associated with a particular item
    pub fn rpqUpdate(&mut self, node: idx_t, newkey: real_t) {
        let oldkey = self.heap[self.locator[node as usize] as usize].key;
        if !key_lt(newkey, oldkey) && !key_lt(oldkey, newkey) {
            return;
        }
        let i = self.locator[node as usize];
        self.place(i, node, newkey, oldkey);
    }

    /// rpqGetTop: returns the item at the top of the queue and removes it
    pub fn rpqGetTop(&mut self) -> idx_t {
        if self.nnodes == 0 {
            return -1;
        }
        self.nnodes -= 1;

        let heap = &mut self.heap;
        let locator = &mut self.locator;
        let vtx = heap[0].val;
        locator[vtx as usize] = -1;

        let nnodes = self.nnodes as isize;
        let mut i = nnodes;
        if i > 0 {
            let key = heap[i as usize].key;
            let node = heap[i as usize].val;
            i = 0;
            loop {
                let mut j = 2 * i + 1;
                if j >= nnodes {
                    break;
                }
                if key_lt(heap[j as usize].key, key) {
                    if j + 1 < nnodes && key_lt(heap[(j + 1) as usize].key, heap[j as usize].key) {
                        j += 1;
                    }
                    heap[i as usize] = heap[j as usize];
                    locator[heap[i as usize].val as usize] = i;
                    i = j;
                } else if j + 1 < nnodes && key_lt(heap[(j + 1) as usize].key, key) {
                    j += 1;
                    heap[i as usize] = heap[j as usize];
                    locator[heap[i as usize].val as usize] = i;
                    i = j;
                } else {
                    break;
                }
            }
            heap[i as usize].key = key;
            heap[i as usize].val = node;
            locator[node as usize] = i;
        }
        vtx
    }

    /// rpqSeeTopVal: returns the item at the top of the queue, without removing it
    pub fn rpqSeeTopVal(&self) -> idx_t {
        if self.nnodes == 0 { -1 } else { self.heap[0].val }
    }

    /// rpqSeeTopKey: returns the key of the top item
    pub fn rpqSeeTopKey(&self) -> real_t {
        if self.nnodes == 0 { REAL_MAX } else { self.heap[0].key }
    }
}

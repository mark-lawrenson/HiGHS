//! Port of `highs/util/HighsHashTree.h`.
//!
//! A hash array mapped trie: branch nodes take 6 bits of the 64-bit hash per
//! level, inner leaves keep up to 54 entries ordered by 16 bits of the hash,
//! and list leaves hold what collides on all 54 bits at depth 9.
//!
//! The C++ tags pointers with the node type; here `Node` is an enum, and
//! `node_type` gives the C++ numbering, which `find_common` compares. The four
//! inner leaf templates are one `InnerLeaf` with a `size_class`. A branch
//! node keeps its children in a `Vec` in the C++ order (by descending hash
//! chunk). Entries are visited in the C++ order, which decides the search path
//! of the callers.
//!
//! A list leaf keeps its nodes in a `Vec` and its `count` apart from them, as
//! the C++ does: erasing the last node of a list of more than one node only
//! decrements the count and leaves the node in the list.

use crate::util::highs_hash::{HighsHashHelpers, HighsHashTableEntry, HighsHashable};

type Entry<K, V> = HighsHashTableEntry<K, V>;

const K_BITS_PER_LEVEL: i32 = 6;
const K_BRANCH_FACTOR: i32 = 1 << K_BITS_PER_LEVEL;
const K_MAX_DEPTH: i32 = 9;
const K_MIN_LEAF_SIZE: i32 = 6;
const K_LEAF_BURST_THRESHOLD: i32 = 54;

const K_EMPTY: i32 = 0;
const K_LIST_LEAF: i32 = 1;
const K_BRANCH_NODE: i32 = 6;

#[inline(always)]
fn compute_hash<K: HighsHashable>(key: &K) -> u64 {
    HighsHashHelpers::hash(key)
}

#[inline(always)]
fn get_hash_chunk(hash: u64, pos: i32) -> u8 {
    ((hash >> (64 - K_BITS_PER_LEVEL - pos * K_BITS_PER_LEVEL)) & (K_BRANCH_FACTOR as u64 - 1)) as u8
}

#[inline(always)]
fn get_hash_chunks16(hash: u64, pos: i32) -> u16 {
    (hash >> (48 - pos * K_BITS_PER_LEVEL)) as u16
}

#[inline(always)]
fn get_first_chunk16(chunks: u16) -> u8 {
    (chunks >> (16 - K_BITS_PER_LEVEL)) as u8
}

#[inline(always)]
fn occ_set(occ: &mut u64, pos: u8) {
    *occ |= 1u64 << pos;
}

#[inline(always)]
fn occ_flip(occ: &mut u64, pos: u8) {
    *occ ^= 1u64 << pos;
}

#[inline(always)]
fn occ_test(occ: u64, pos: u8) -> bool {
    occ & (1u64 << pos) != 0
}

#[inline(always)]
fn num_set_until(occ: u64, pos: u8) -> i32 {
    HighsHashHelpers::popcnt(occ >> pos)
}

#[inline(always)]
fn num_set(occ: u64) -> i32 {
    HighsHashHelpers::popcnt(occ)
}

#[inline(always)]
const fn entries_to_size_class(num_entries: u32) -> i32 {
    let step = ((K_LEAF_BURST_THRESHOLD - K_MIN_LEAF_SIZE) / 3) as u32;
    1 + ((num_entries + (step - K_MIN_LEAF_SIZE as u32 - 1)) / step) as i32
}

#[inline(always)]
const fn capacity(size_class: i32) -> i32 {
    K_MIN_LEAF_SIZE + (size_class - 1) * (K_LEAF_BURST_THRESHOLD - K_MIN_LEAF_SIZE) / 3
}

/// `InnerLeaf<kSizeClass>`: `hashes` has `capacity() + 1` slots with a 0 after
/// the last entry; `entries` has exactly `size` entries.
#[derive(Clone, Debug)]
struct InnerLeaf<K, V> {
    size_class: i32,
    occupation: u64,
    size: i32,
    hashes: Vec<u16>,
    entries: Vec<Entry<K, V>>,
}

impl<K: HighsHashable, V> InnerLeaf<K, V> {
    fn new(size_class: i32) -> Box<Self> {
        let cap = capacity(size_class) as usize;
        Box::new(InnerLeaf {
            size_class,
            occupation: 0,
            size: 0,
            hashes: vec![0; cap + 1],
            entries: Vec::with_capacity(cap),
        })
    }

    /// The move constructor from another size class
    fn change_size_class(&mut self, size_class: i32) {
        debug_assert!(self.size <= capacity(size_class));
        self.size_class = size_class;
        self.hashes.resize(capacity(size_class) as usize + 1, 0);
    }

    /// Returns the position of the entry with the key and whether it was
    /// inserted
    fn insert_entry(&mut self, full_hash: u64, hash_pos: i32, entry: Entry<K, V>) -> (usize, bool) {
        debug_assert!(self.size < capacity(self.size_class));
        let hash = get_hash_chunks16(full_hash, hash_pos);
        let hash_chunk = get_first_chunk16(hash);

        let mut pos = num_set_until(self.occupation, hash_chunk);

        if occ_test(self.occupation, hash_chunk) {
            // A hash chunk with the same value exists, so start at pos - 1
            pos -= 1;
            while self.hashes[pos as usize] > hash {
                pos += 1;
            }
            if self.find_key(entry.key(), hash, &mut pos) {
                return (pos as usize, false);
            }
        } else {
            occ_set(&mut self.occupation, hash_chunk);
            if pos < self.size {
                while self.hashes[pos as usize] > hash {
                    pos += 1;
                }
            }
        }

        let p = pos as usize;
        let size = self.size as usize;
        if pos < self.size {
            self.hashes.copy_within(p..size, p + 1);
        }
        self.entries.insert(p, entry);
        self.hashes[p] = hash;
        self.size += 1;
        self.hashes[self.size as usize] = 0;
        (p, true)
    }

    fn find_entry(&self, full_hash: u64, hash_pos: i32, key: &K) -> Option<usize> {
        let hash = get_hash_chunks16(full_hash, hash_pos);
        let hash_chunk = get_first_chunk16(hash);
        if !occ_test(self.occupation, hash_chunk) {
            return None;
        }
        let mut pos = num_set_until(self.occupation, hash_chunk) - 1;
        while self.hashes[pos as usize] > hash {
            pos += 1;
        }
        if self.find_key(key, hash, &mut pos) {
            return Some(pos as usize);
        }
        None
    }

    fn erase_entry(&mut self, full_hash: u64, hash_pos: i32, key: &K) -> bool {
        let hash = get_hash_chunks16(full_hash, hash_pos);
        let hash_chunk = get_first_chunk16(hash);
        if !occ_test(self.occupation, hash_chunk) {
            return false;
        }
        let mut start_pos = num_set_until(self.occupation, hash_chunk) - 1;
        while get_first_chunk16(self.hashes[start_pos as usize]) > hash_chunk {
            start_pos += 1;
        }
        let mut pos = start_pos;
        while self.hashes[pos as usize] > hash {
            pos += 1;
        }
        if !self.find_key(key, hash, &mut pos) {
            return false;
        }

        self.size -= 1;
        let p = pos as usize;
        let size = self.size as usize;
        self.entries.remove(p);
        if pos < self.size {
            self.hashes.copy_within(p + 1..size + 1, p);
            if get_first_chunk16(self.hashes[start_pos as usize]) != hash_chunk {
                occ_flip(&mut self.occupation, hash_chunk);
            }
        } else if start_pos == pos {
            occ_flip(&mut self.occupation, hash_chunk);
        }
        self.hashes[size] = 0;
        true
    }

    fn rehash(&mut self, hash_pos: i32) {
        // Reorders the entries by the hashes of the next position, keeping
        // the exact ordering the lookups rely on
        self.occupation = 0;
        for i in 0..self.size as usize {
            self.hashes[i] = get_hash_chunks16(compute_hash(self.entries[i].key()), hash_pos);
            occ_set(&mut self.occupation, get_first_chunk16(self.hashes[i]));
        }

        let mut i: i32 = 0;
        while i < self.size {
            let iu = i as usize;
            let hash_chunk = get_first_chunk16(self.hashes[iu]);
            let mut pos = num_set_until(self.occupation, hash_chunk) - 1;

            if pos > i {
                self.hashes.swap(pos as usize, iu);
                self.entries.swap(pos as usize, iu);
                continue;
            }

            while pos < i && self.hashes[pos as usize] >= self.hashes[iu] {
                pos += 1;
            }

            if pos < i {
                // move entry i to pos, shifting [pos, i) up by one
                self.hashes[pos as usize..=iu].rotate_right(1);
                self.entries[pos as usize..=iu].rotate_right(1);
            }
            i += 1;
        }
    }

    #[inline]
    fn find_key(&self, key: &K, hash: u16, pos: &mut i32) -> bool {
        while *pos != self.size && self.hashes[*pos as usize] == hash {
            if *key == *self.entries[*pos as usize].key() {
                return true;
            }
            *pos += 1;
        }
        false
    }

    #[inline]
    fn past_chunk_end(&self, i: i32, pos: i32) -> bool {
        i >= self.size || get_first_chunk16(self.hashes[i as usize]) as i32 != pos
    }

    #[inline]
    fn advance_past_current_hash(&self, i: &mut i32, pos: i32) {
        let common_hash = self.hashes[*i as usize];
        *i += 1;
        while !self.past_chunk_end(*i, pos) && self.hashes[*i as usize] == common_hash {
            *i += 1;
        }
    }
}

/// `ListLeaf`: the nodes of the list in order, and the C++ `count`
#[derive(Clone, Debug)]
struct ListLeaf<K, V> {
    nodes: Vec<Entry<K, V>>,
    count: i32,
}

impl<K, V> ListLeaf<K, V> {
    fn new(entry: Entry<K, V>) -> Box<Self> {
        Box::new(ListLeaf { nodes: vec![entry], count: 1 })
    }

    /// Puts the entry at the head of the list, as the C++ does when it moves
    /// the first node into a new second node
    fn push_front(&mut self, entry: Entry<K, V>) {
        self.nodes.insert(0, entry);
        self.count += 1;
    }
}

#[derive(Clone, Debug)]
struct BranchNode<K, V> {
    occupation: u64,
    children: Vec<Node<K, V>>,
}

#[derive(Clone, Debug, Default)]
enum Node<K, V> {
    #[default]
    Empty,
    List(Box<ListLeaf<K, V>>),
    Inner(Box<InnerLeaf<K, V>>),
    Branch(Box<BranchNode<K, V>>),
}

impl<K: HighsHashable, V> Node<K, V> {
    /// The C++ `Type`
    #[inline]
    fn node_type(&self) -> i32 {
        match self {
            Node::Empty => K_EMPTY,
            Node::List(_) => K_LIST_LEAF,
            Node::Inner(leaf) => 1 + leaf.size_class,
            Node::Branch(_) => K_BRANCH_NODE,
        }
    }

    fn num_entries_estimate(&self) -> i32 {
        match self {
            Node::Empty => 0,
            Node::List(_) => 1,
            Node::Inner(leaf) => capacity(leaf.size_class),
            Node::Branch(_) => K_BRANCH_FACTOR,
        }
    }

    fn num_entries(&self) -> i32 {
        match self {
            Node::Empty => 0,
            Node::List(leaf) => leaf.count,
            Node::Inner(leaf) => leaf.size,
            Node::Branch(_) => K_BRANCH_FACTOR,
        }
    }
}

fn merge_into_leaf<K: HighsHashable, V>(leaf: &mut InnerLeaf<K, V>, hash_pos: i32, merge_node: Node<K, V>) {
    match merge_node {
        Node::List(merge_leaf) => {
            for entry in merge_leaf.nodes {
                let h = compute_hash(entry.key());
                leaf.insert_entry(h, hash_pos, entry);
            }
        }
        Node::Inner(merge_leaf) => {
            for entry in merge_leaf.entries {
                let h = compute_hash(entry.key());
                leaf.insert_entry(h, hash_pos, entry);
            }
        }
        _ => {}
    }
}

fn find_common_in_leaves<'a, K: HighsHashable, V>(
    leaf1: &'a InnerLeaf<K, V>,
    leaf2: &InnerLeaf<K, V>,
) -> Option<&'a Entry<K, V>> {
    let mut match_mask = leaf1.occupation & leaf2.occupation;
    if match_mask == 0 {
        return None;
    }
    let mut offset1: i32 = -1;
    let mut offset2: i32 = -1;
    while match_mask != 0 {
        let pos = HighsHashHelpers::log2i(match_mask);
        match_mask ^= 1u64 << pos;

        let mut i = num_set_until(leaf1.occupation, pos as u8) + offset1;
        while get_first_chunk16(leaf1.hashes[i as usize]) as i32 != pos {
            i += 1;
            offset1 += 1;
        }
        let mut j = num_set_until(leaf2.occupation, pos as u8) + offset2;
        while get_first_chunk16(leaf2.hashes[j as usize]) as i32 != pos {
            j += 1;
            offset2 += 1;
        }

        loop {
            let h1 = leaf1.hashes[i as usize];
            let h2 = leaf2.hashes[j as usize];
            if h1 > h2 {
                i += 1;
            } else if h2 > h1 {
                j += 1;
            } else {
                let i_save = i;
                let j_save = j;
                leaf1.advance_past_current_hash(&mut i, pos);
                leaf2.advance_past_current_hash(&mut j, pos);
                for ii in i_save..i {
                    for jj in j_save..j {
                        if leaf1.entries[ii as usize].key() == leaf2.entries[jj as usize].key() {
                            return Some(&leaf1.entries[ii as usize]);
                        }
                    }
                }
            }
            if leaf1.past_chunk_end(i, pos) || leaf2.past_chunk_end(j, pos) {
                break;
            }
        }
    }
    None
}

fn find_common_in_leaf<'a, K: HighsHashable, V>(
    leaf: &'a InnerLeaf<K, V>,
    n2: &'a Node<K, V>,
    hash_pos: i32,
) -> Option<&'a Entry<K, V>> {
    match n2 {
        Node::Inner(leaf2) => find_common_in_leaves(leaf, leaf2),
        Node::Branch(branch) => {
            let mut match_mask = branch.occupation & leaf.occupation;
            let mut offset: i32 = -1;
            while match_mask != 0 {
                let pos = HighsHashHelpers::log2i(match_mask);
                match_mask ^= 1u64 << pos;

                let mut i = num_set_until(leaf.occupation, pos as u8) + offset;
                while get_first_chunk16(leaf.hashes[i as usize]) as i32 != pos {
                    i += 1;
                    offset += 1;
                }
                let j = num_set_until(branch.occupation, pos as u8) - 1;
                loop {
                    let key = leaf.entries[i as usize].key();
                    if find_recurse(&branch.children[j as usize], compute_hash(key), hash_pos + 1, key).is_some() {
                        return Some(&leaf.entries[i as usize]);
                    }
                    i += 1;
                    if leaf.past_chunk_end(i, pos) {
                        break;
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// `removeChildFromBranchNode`: the branch's occupation has already lost the
/// child, whose node at `location` is empty
fn remove_child_from_branch_node<K: HighsHashable, V>(
    mut branch: Box<BranchNode<K, V>>,
    location: i32,
    hash_pos: i32,
) -> Node<K, V> {
    let new_num_child = num_set(branch.occupation);

    // Possibly merge all children into one new leaf
    if new_num_child * capacity(1) <= K_LEAF_BURST_THRESHOLD {
        let mut child_entries = 0;
        for i in 0..=new_num_child as usize {
            child_entries += branch.children[i].num_entries_estimate();
            if child_entries > K_LEAF_BURST_THRESHOLD {
                break;
            }
        }

        if child_entries < K_LEAF_BURST_THRESHOLD {
            child_entries = 0;
            for i in 0..=new_num_child as usize {
                child_entries += branch.children[i].num_entries();
            }
            if child_entries < K_LEAF_BURST_THRESHOLD {
                let size_class = entries_to_size_class(child_entries as u32);
                debug_assert!((1..=4).contains(&size_class));
                let mut new_leaf = InnerLeaf::new(size_class);
                for child in std::mem::take(&mut branch.children) {
                    merge_into_leaf(&mut new_leaf, hash_pos, child);
                }
                return Node::Inner(new_leaf);
            }
        }
    }

    branch.children.remove(location as usize);
    Node::Branch(branch)
}

fn insert_recurse<'a, K: HighsHashable, V>(
    insert_node: &'a mut Node<K, V>,
    hash: u64,
    hash_pos: i32,
    entry: Entry<K, V>,
) -> (&'a mut V, bool) {
    let burst = matches!(insert_node, Node::Inner(leaf) if leaf.size_class == 4
        && leaf.size == capacity(4)
        && leaf.find_entry(hash, hash_pos, entry.key()).is_none());
    if burst {
        return burst_leaf(insert_node, hash, hash_pos, entry);
    }
    match insert_node {
        Node::Empty => {
            if hash_pos == K_MAX_DEPTH {
                *insert_node = Node::List(ListLeaf::new(entry));
                let Node::List(leaf) = insert_node else { unreachable!() };
                (leaf.nodes[0].value_mut(), true)
            } else {
                *insert_node = Node::Inner(InnerLeaf::new(1));
                let Node::Inner(leaf) = insert_node else { unreachable!() };
                let (p, inserted) = leaf.insert_entry(hash, hash_pos, entry);
                (leaf.entries[p].value_mut(), inserted)
            }
        }
        Node::List(leaf) => {
            if let Some(i) = leaf.nodes.iter().position(|e| e.key() == entry.key()) {
                return (leaf.nodes[i].value_mut(), false);
            }
            leaf.nodes.push(entry);
            leaf.count += 1;
            (leaf.nodes.last_mut().unwrap().value_mut(), true)
        }
        Node::Inner(leaf) => {
            // insert_into_leaf for size classes 1 to 3; a full leaf of size
            // class 4 with a new key was burst above
            if leaf.size == capacity(leaf.size_class) {
                if let Some(p) = leaf.find_entry(hash, hash_pos, entry.key()) {
                    return (leaf.entries[p].value_mut(), false);
                }
                let sc = leaf.size_class + 1;
                leaf.change_size_class(sc);
            }
            let (p, inserted) = leaf.insert_entry(hash, hash_pos, entry);
            (leaf.entries[p].value_mut(), inserted)
        }
        Node::Branch(branch) => {
            let chunk = get_hash_chunk(hash, hash_pos);
            let mut location = num_set_until(branch.occupation, chunk);
            if occ_test(branch.occupation, chunk) {
                location -= 1;
            } else {
                branch.children.insert(location as usize, Node::Empty);
                occ_set(&mut branch.occupation, chunk);
            }
            insert_recurse(&mut branch.children[location as usize], hash, hash_pos + 1, entry)
        }
    }
}

/// The full leaf of size class 4 in `insert_node` gets a new key: burst it
/// into a branch node
fn burst_leaf<'a, K: HighsHashable, V>(
    insert_node: &'a mut Node<K, V>,
    hash: u64,
    hash_pos: i32,
    entry: Entry<K, V>,
) -> (&'a mut V, bool) {
    // Burst the leaf into a branch node
    let Node::Inner(mut leaf) = std::mem::take(insert_node) else { unreachable!() };
    let mut occupation = leaf.occupation;
    let hash_chunk = get_hash_chunk(hash, hash_pos);
    occ_set(&mut occupation, hash_chunk);
    let branch_size = num_set(occupation);
    let leaf_size = leaf.size;
    let leaf_hashes = std::mem::take(&mut leaf.hashes);
    let child_pos = |h: u16| (num_set_until(occupation, get_first_chunk16(h)) - 1) as usize;

    if hash_pos + 1 == K_MAX_DEPTH {
        let mut children: Vec<Node<K, V>> = (0..branch_size).map(|_| Node::Empty).collect();
        for (i, e) in std::mem::take(&mut leaf.entries).into_iter().enumerate() {
            let pos = child_pos(leaf_hashes[i]);
            match &mut children[pos] {
                Node::Empty => children[pos] = Node::List(ListLeaf::new(e)),
                Node::List(list_leaf) => list_leaf.push_front(e),
                _ => unreachable!(),
            }
        }
        let pos = (num_set_until(occupation, hash_chunk) - 1) as usize;
        match &mut children[pos] {
            Node::Empty => children[pos] = Node::List(ListLeaf::new(entry)),
            Node::List(list_leaf) => list_leaf.push_front(entry),
            _ => unreachable!(),
        }
        *insert_node = Node::Branch(Box::new(BranchNode { occupation, children }));
        let Node::Branch(branch) = insert_node else { unreachable!() };
        let Node::List(list_leaf) = &mut branch.children[pos] else { unreachable!() };
        return (list_leaf.nodes[0].value_mut(), true);
    }

    if branch_size > 1 {
        // the largest bucket can hold at most all items but one per
        // other bucket
        let max_entries_per_leaf = 2 + leaf_size - branch_size;
        let mut children: Vec<Node<K, V>>;
        if max_entries_per_leaf <= capacity(1) {
            children = (0..branch_size).map(|_| Node::Inner(InnerLeaf::new(1))).collect();
            for (i, e) in std::mem::take(&mut leaf.entries).into_iter().enumerate() {
                let pos = child_pos(leaf_hashes[i]);
                let Node::Inner(child) = &mut children[pos] else { unreachable!() };
                let h = compute_hash(e.key());
                child.insert_entry(h, hash_pos + 1, e);
            }
            let pos = (num_set_until(occupation, hash_chunk) - 1) as usize;
            *insert_node = Node::Branch(Box::new(BranchNode { occupation, children }));
            let Node::Branch(branch) = insert_node else { unreachable!() };
            let Node::Inner(child) = &mut branch.children[pos] else { unreachable!() };
            let (p, inserted) = child.insert_entry(hash, hash_pos + 1, entry);
            return (child.entries[p].value_mut(), inserted);
        }
        // many collisions: determine the exact sizes first
        let mut sizes = [0u8; capacity(4) as usize + 1];
        sizes[(num_set_until(occupation, hash_chunk) - 1) as usize] += 1;
        for i in 0..leaf_size as usize {
            sizes[child_pos(leaf_hashes[i])] += 1;
        }
        children = (0..branch_size as usize)
            .map(|i| {
                let sc = entries_to_size_class(sizes[i] as u32);
                debug_assert!((1..=4).contains(&sc));
                Node::Inner(InnerLeaf::new(sc))
            })
            .collect();
        for (i, e) in std::mem::take(&mut leaf.entries).into_iter().enumerate() {
            let pos = child_pos(leaf_hashes[i]);
            let Node::Inner(child) = &mut children[pos] else { unreachable!() };
            let h = compute_hash(e.key());
            child.insert_entry(h, hash_pos + 1, e);
        }
        let pos = (num_set_until(occupation, hash_chunk) - 1) as usize;
        *insert_node = Node::Branch(Box::new(BranchNode { occupation, children }));
        let Node::Branch(branch) = insert_node else { unreachable!() };
        return insert_recurse(&mut branch.children[pos], hash, hash_pos + 1, entry);
    }

    // Extremely unlikely: the new branch node gets only one child, so
    // defer the insertion to the next depth
    leaf.hashes = leaf_hashes;
    leaf.rehash(hash_pos + 1);
    *insert_node = Node::Branch(Box::new(BranchNode { occupation, children: vec![Node::Inner(leaf)] }));
    let Node::Branch(branch) = insert_node else { unreachable!() };
    insert_recurse(&mut branch.children[0], hash, hash_pos + 1, entry)
}

fn erase_recurse<K: HighsHashable, V>(erase_node: &mut Node<K, V>, hash: u64, hash_pos: i32, key: &K) {
    match erase_node {
        Node::Empty => {}
        Node::List(leaf) => {
            if let Some(i) = leaf.nodes.iter().position(|e| e.key() == key) {
                leaf.count -= 1;
                // The C++ moves the next node into the found one, so a found
                // last node stays in the list
                if i + 1 < leaf.nodes.len() {
                    leaf.nodes.remove(i);
                }
            }
            if leaf.count == 0 {
                *erase_node = Node::Empty;
            }
        }
        Node::Inner(leaf) => {
            if leaf.erase_entry(hash, hash_pos, key) {
                if leaf.size_class == 1 {
                    if leaf.size == 0 {
                        *erase_node = Node::Empty;
                    }
                } else if leaf.size == capacity(leaf.size_class - 1) {
                    let sc = leaf.size_class - 1;
                    leaf.change_size_class(sc);
                }
            }
        }
        Node::Branch(branch) => {
            let chunk = get_hash_chunk(hash, hash_pos);
            if !occ_test(branch.occupation, chunk) {
                return;
            }
            let location = num_set_until(branch.occupation, chunk) - 1;
            erase_recurse(&mut branch.children[location as usize], hash, hash_pos + 1, key);
            if !matches!(branch.children[location as usize], Node::Empty) {
                return;
            }
            occ_flip(&mut branch.occupation, chunk);
            let Node::Branch(branch) = std::mem::take(erase_node) else { unreachable!() };
            *erase_node = remove_child_from_branch_node(branch, location, hash_pos);
        }
    }
}

fn find_recurse<'a, K: HighsHashable, V>(
    mut node: &'a Node<K, V>,
    hash: u64,
    mut hash_pos: i32,
    key: &K,
) -> Option<&'a Entry<K, V>> {
    loop {
        match node {
            Node::Empty => return None,
            Node::List(leaf) => return leaf.nodes.iter().find(|e| e.key() == key),
            Node::Inner(leaf) => return leaf.find_entry(hash, hash_pos, key).map(|p| &leaf.entries[p]),
            Node::Branch(branch) => {
                let chunk = get_hash_chunk(hash, hash_pos);
                if !occ_test(branch.occupation, chunk) {
                    return None;
                }
                let location = num_set_until(branch.occupation, chunk) - 1;
                node = &branch.children[location as usize];
                hash_pos += 1;
            }
        }
    }
}

fn find_recurse_mut<'a, K: HighsHashable, V>(
    mut node: &'a mut Node<K, V>,
    hash: u64,
    mut hash_pos: i32,
    key: &K,
) -> Option<&'a mut V> {
    loop {
        match node {
            Node::Empty => return None,
            Node::List(leaf) => return leaf.nodes.iter_mut().find(|e| e.key() == key).map(|e| e.value_mut()),
            Node::Inner(leaf) => {
                return leaf.find_entry(hash, hash_pos, key).map(|p| leaf.entries[p].value_mut());
            }
            Node::Branch(branch) => {
                let chunk = get_hash_chunk(hash, hash_pos);
                if !occ_test(branch.occupation, chunk) {
                    return None;
                }
                let location = num_set_until(branch.occupation, chunk) - 1;
                node = &mut branch.children[location as usize];
                hash_pos += 1;
            }
        }
    }
}

fn find_common_recurse<'a, K: HighsHashable, V>(
    mut n1: &'a Node<K, V>,
    mut n2: &'a Node<K, V>,
    hash_pos: i32,
) -> Option<&'a Entry<K, V>> {
    if n1.node_type() > n2.node_type() {
        std::mem::swap(&mut n1, &mut n2);
    }
    match n1 {
        Node::Empty => None,
        Node::List(leaf) => {
            for e in &leaf.nodes {
                if find_recurse(n2, compute_hash(e.key()), hash_pos, e.key()).is_some() {
                    return Some(e);
                }
            }
            None
        }
        Node::Inner(leaf) => find_common_in_leaf(leaf, n2, hash_pos),
        Node::Branch(branch1) => {
            let Node::Branch(branch2) = n2 else { unreachable!() };
            let mut match_mask = branch1.occupation & branch2.occupation;
            while match_mask != 0 {
                let pos = HighsHashHelpers::log2i(match_mask);
                match_mask ^= 1u64 << pos;
                let location1 = num_set_until(branch1.occupation, pos as u8) - 1;
                let location2 = num_set_until(branch2.occupation, pos as u8) - 1;
                let m = find_common_recurse(
                    &branch1.children[location1 as usize],
                    &branch2.children[location2 as usize],
                    hash_pos + 1,
                );
                if m.is_some() {
                    return m;
                }
            }
            None
        }
    }
}

/// Visits the entries in the C++ order; stops when `f` returns true, and
/// returns whether it did
fn for_each_recurse<K, V, F: FnMut(&K, &V) -> bool>(node: &Node<K, V>, f: &mut F) -> bool {
    match node {
        Node::Empty => false,
        Node::List(leaf) => leaf.nodes.iter().any(|e| f(e.key(), e.value())),
        Node::Inner(leaf) => leaf.entries.iter().any(|e| f(e.key(), e.value())),
        Node::Branch(branch) => branch.children.iter().any(|c| for_each_recurse(c, f)),
    }
}

fn for_each_recurse_mut<K, V, F: FnMut(&K, &mut V) -> bool>(node: &mut Node<K, V>, f: &mut F) -> bool {
    match node {
        Node::Empty => false,
        Node::List(leaf) => leaf.nodes.iter_mut().any(|e| f(&e.key_, &mut e.value_)),
        Node::Inner(leaf) => leaf.entries.iter_mut().any(|e| f(&e.key_, &mut e.value_)),
        Node::Branch(branch) => branch.children.iter_mut().any(|c| for_each_recurse_mut(c, f)),
    }
}

/// `HighsHashTree<K, V>`; a set (`HighsHashTree<K>` in C++) has `V = ()`.
#[derive(Clone, Debug)]
pub struct HighsHashTree<K, V = ()> {
    root: Node<K, V>,
}

impl<K, V> Default for HighsHashTree<K, V> {
    fn default() -> Self {
        HighsHashTree { root: Node::Empty }
    }
}

impl<K: HighsHashable, V> HighsHashTree<K, V> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns whether the key was inserted (false if it was present)
    pub fn insert(&mut self, key: K, value: V) -> bool {
        let hash = compute_hash(&key);
        insert_recurse(&mut self.root, hash, 0, HighsHashTableEntry::new(key, value)).1
    }

    /// The value of the key, inserting `value` if the key is not present, and
    /// whether it was inserted
    pub fn insert_or_get(&mut self, key: K, value: V) -> (&mut V, bool) {
        let hash = compute_hash(&key);
        insert_recurse(&mut self.root, hash, 0, HighsHashTableEntry::new(key, value))
    }

    pub fn erase(&mut self, key: &K) {
        let hash = compute_hash(key);
        erase_recurse(&mut self.root, hash, 0, key);
    }

    pub fn contains(&self, key: &K) -> bool {
        find_recurse(&self.root, compute_hash(key), 0, key).is_some()
    }

    pub fn find(&self, key: &K) -> Option<&V> {
        find_recurse(&self.root, compute_hash(key), 0, key).map(|e| e.value())
    }

    pub fn find_mut(&mut self, key: &K) -> Option<&mut V> {
        let hash = compute_hash(key);
        find_recurse_mut(&mut self.root, hash, 0, key)
    }

    /// An entry whose key is in both trees, from either tree
    pub fn find_common<'a>(&'a self, other: &'a HighsHashTree<K, V>) -> Option<&'a HighsHashTableEntry<K, V>> {
        find_common_recurse(&self.root, &other.root, 0)
    }

    pub fn empty(&self) -> bool {
        matches!(self.root, Node::Empty)
    }

    pub fn clear(&mut self) {
        self.root = Node::Empty;
    }

    /// `for_each` with a function returning void
    pub fn for_each<F: FnMut(&K, &V)>(&self, mut f: F) {
        for_each_recurse(&self.root, &mut |k, v| {
            f(k, v);
            false
        });
    }

    /// `for_each` with a function that can change the values
    pub fn for_each_mut<F: FnMut(&K, &mut V)>(&mut self, mut f: F) {
        for_each_recurse_mut(&mut self.root, &mut |k, v| {
            f(k, v);
            false
        });
    }

    /// `for_each` with a function returning bool: stops at the first entry
    /// for which `f` returns true, and returns whether it did
    pub fn for_each_until<F: FnMut(&K, &V) -> bool>(&self, mut f: F) -> bool {
        for_each_recurse(&self.root, &mut f)
    }

    /// `for_each_until` with a function that can change the values
    pub fn for_each_until_mut<F: FnMut(&K, &mut V) -> bool>(&mut self, mut f: F) -> bool {
        for_each_recurse_mut(&mut self.root, &mut f)
    }
}

#[cfg(test)]
mod tests {
    //! The same operations as this C++ program, compiled with g++ against
    //! HighsHashTree.h, which printed the recorded digests:
    //!
    //! ```cpp
    //! // splitmix64 next(), d = (d ^ x) * 0x100000001b3 (mix)
    //! for (int s = 0; s < 7; ++s) {   // ops {3000, 40000, 120000, 20000 x4}
    //!   // pool: 0..range for range {200, 6000, 200000, 120} and, in scenario
    //!   // 6, 100 (phases of 1000 ops, erase phases only erase); scenario 4: the
    //!   // first 400 keys k >= 0 with hash(k) >> 58 == 0; scenario 5: the first
    //!   // keys k >= 0 up to 6 per value of hash(k) >> 58, 384 in all
    //!   rs = 12345 + s; d = 0xcbf29ce484222325;
    //!   HighsHashTree<int, int> a; HighsHashTree<int> s1, s2;
    //!   for (int op = 0; op < ops[s]; ++op) {
    //!     bool insertPhase = ((op / 5000) % 2) == 0;
    //!     int key = pool[next() % pool.size()]; int r = next() % 10;
    //!     if (!insertPhase) r = (r < 3) ? r : (r < 8 ? 5 : r);
    //!     HighsHashTree<int>& t = (next() & 1) ? s1 : s2;
    //!     if (r <= 4) { mix(a.insert(key, op)); mix(t.insert(key)); }
    //!     else if (r <= 6) { a.erase(key); t.erase(key); }
    //!     else if (r == 7) { auto res = a.insert_or_get(key, op); mix(res.second);
    //!                        if (!res.second) *res.first += 1; mix(*res.first); }
    //!     else if (r == 8) { const int* v = a.find(key); mix(v ? *v : 0xffffffff);
    //!                        mix(t.contains(key)); }
    //!     else { auto* c = s1.find_common(s2); mix(c ? c->key() : 0xfffffffe);
    //!            auto* c2 = s2.find_common(s1); mix(c2 ? c2->key() : 0xfffffffe); }
    //!     if (op % 1000 == 999) {
    //!       a.for_each([&](const int& k, const int& v) { mix(k); mix(v); });
    //!       s1.for_each([&](const int& k) { mix(k); });
    //!       s2.for_each([&](const int& k) { mix(k); });
    //!       int cnt = 0; bool stopped = s1.for_each([&](const int& k) { ++cnt; return cnt == 7; });
    //!       mix(stopped); mix(cnt);
    //!       HighsHashTree<int> copy = s2; copy.for_each([&](const int& k) { mix(k); });
    //!       printf("(%d, %d, 0x%016llxu64),\n", s, op, d);
    //! }}}
    //! ```
    use super::HighsHashTree;

    include!("highs_hash_tree_recorded.rs");

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }
    }

    #[test]
    fn hash_tree_matches_gxx() {
        use crate::util::highs_hash::HighsHashHelpers;
        let ops = [3000usize, 40000, 120000, 20000, 20000, 20000, 20000];
        let range = [200i32, 6000, 200000, 120, 0, 0, 100];
        let mut digests = Vec::new();
        for s in 0..7 {
            let mut pool: Vec<i32> = Vec::new();
            if s < 4 || s == 6 {
                pool.extend(0..range[s]);
            } else if s == 4 {
                // keys whose hashes share their top 6 bits
                let mut k = 0i32;
                while pool.len() < 400 {
                    if HighsHashHelpers::hash(&k) >> 58 == 0 {
                        pool.push(k);
                    }
                    k += 1;
                }
            } else {
                // keys spread evenly over the 64 top chunks
                let mut count = [0; 64];
                let mut k = 0i32;
                while pool.len() < 384 {
                    let c = (HighsHashHelpers::hash(&k) >> 58) as usize;
                    if count[c] < 6 {
                        count[c] += 1;
                        pool.push(k);
                    }
                    k += 1;
                }
            }
            let mut rng = Rng(12345 + s as u64);
            let mut d: u64 = 0xcbf29ce484222325;
            let mut mix = |d: &mut u64, x: u64| *d = (*d ^ x).wrapping_mul(0x100000001b3);
            let mut a: HighsHashTree<i32, i32> = HighsHashTree::new();
            let mut s1: HighsHashTree<i32> = HighsHashTree::new();
            let mut s2: HighsHashTree<i32> = HighsHashTree::new();
            for op in 0..ops[s] {
                let insert_phase = (op / if s == 6 { 1000 } else { 5000 }) % 2 == 0;
                let key = pool[(rng.next() % pool.len() as u64) as usize];
                let mut r = (rng.next() % 10) as i32;
                if !insert_phase {
                    r = if s == 6 {
                        if r < 8 { 5 } else { r }
                    } else if r < 3 {
                        r
                    } else if r < 8 {
                        5
                    } else {
                        r
                    };
                }
                let side = rng.next() & 1 != 0;
                let t = if side { &mut s1 } else { &mut s2 };
                if r <= 4 {
                    mix(&mut d, a.insert(key, op as i32) as u64);
                    mix(&mut d, t.insert(key, ()) as u64);
                } else if r <= 6 {
                    a.erase(&key);
                    t.erase(&key);
                } else if r == 7 {
                    let (v, inserted) = a.insert_or_get(key, op as i32);
                    mix(&mut d, inserted as u64);
                    if !inserted {
                        *v += 1;
                    }
                    let v = *v;
                    mix(&mut d, v as u64);
                } else if r == 8 {
                    let v = a.find(&key).map_or(0xffffffffu64, |v| *v as u64);
                    mix(&mut d, v);
                    mix(&mut d, t.contains(&key) as u64);
                } else {
                    let c = s1.find_common(&s2).map_or(0xfffffffeu64, |e| *e.key() as u64);
                    mix(&mut d, c);
                    let c2 = s2.find_common(&s1).map_or(0xfffffffeu64, |e| *e.key() as u64);
                    mix(&mut d, c2);
                }
                if op % 1000 == 999 {
                    a.for_each(|k, v| {
                        mix(&mut d, *k as u64);
                        mix(&mut d, *v as u64);
                    });
                    s1.for_each(|k, _| mix(&mut d, *k as u64));
                    s2.for_each(|k, _| mix(&mut d, *k as u64));
                    let mut cnt = 0;
                    let stopped = s1.for_each_until(|_, _| {
                        cnt += 1;
                        cnt == 7
                    });
                    mix(&mut d, stopped as u64);
                    mix(&mut d, cnt as u64);
                    let copy = s2.clone();
                    copy.for_each(|k, _| mix(&mut d, *k as u64));
                    digests.push((s, op, d));
                }
            }
        }
        assert_eq!(digests.len(), HASH_TREE_DIGESTS.len());
        for (got, want) in digests.iter().zip(HASH_TREE_DIGESTS) {
            assert_eq!(got, want, "first difference at (scenario, op)");
        }
    }
}

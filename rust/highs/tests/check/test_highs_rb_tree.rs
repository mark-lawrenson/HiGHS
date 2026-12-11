//! Port of `check/TestHighsRbTree.cpp`.

use highs::util::highs_int::HighsInt;
use highs::util::highs_random::HighsRandom;
use highs::util::highs_rb_tree::{RbTree, RbTreeLinks};

#[derive(Clone, Default)]
struct Node {
    key: HighsInt,
    links: RbTreeLinks<HighsInt>,
}

struct MyRbTree {
    root: HighsInt,
    nodes: Vec<Node>,
}

impl RbTree for MyRbTree {
    type Key = HighsInt;
    type Link = HighsInt;
    fn root_node(&self) -> HighsInt {
        self.root
    }
    fn set_root_node(&mut self, root: HighsInt) {
        self.root = root;
    }
    fn get_rb_tree_links(&self, node: HighsInt) -> &RbTreeLinks<HighsInt> {
        &self.nodes[node as usize].links
    }
    fn get_rb_tree_links_mut(&mut self, node: HighsInt) -> &mut RbTreeLinks<HighsInt> {
        &mut self.nodes[node as usize].links
    }
    fn get_key(&self, node: HighsInt) -> HighsInt {
        self.nodes[node as usize].key
    }
}

impl MyRbTree {
    fn new() -> Self {
        MyRbTree { root: -1, nodes: Vec::new() }
    }

    fn insert(&mut self, x: HighsInt) -> bool {
        let p = self.find(&x);
        if p.1 {
            return false;
        }
        let new_node = self.nodes.len() as HighsInt;
        self.nodes.push(Node::default());
        self.nodes.last_mut().unwrap().key = x;
        self.link(new_node, p.0);
        true
    }

    fn erase(&mut self, node: HighsInt) {
        self.unlink(node);
    }

    fn contains(&self, x: HighsInt) -> bool {
        self.find(&x).1
    }
}

fn check_rb_tree(tree: &MyRbTree, expected_keys: &mut [HighsInt], num_expected_keys: HighsInt) {
    let mut keys: Vec<HighsInt> = Vec::with_capacity(num_expected_keys as usize);
    if tree.root != -1 {
        assert!(tree.nodes[tree.root as usize].links.is_black());
    }

    let mut x = tree.first();
    while x != -1 {
        let n = &tree.nodes[x as usize];
        keys.push(n.key);
        if n.links.is_red() {
            let l_child = n.links.child[0];
            let r_child = n.links.child[1];
            if l_child != -1 {
                assert!(tree.nodes[l_child as usize].links.is_black());
            }
            if r_child != -1 {
                assert!(tree.nodes[r_child as usize].links.is_black());
            }
        }
        x = tree.successor(x);
        assert!(keys.len() as HighsInt <= num_expected_keys);
    }

    assert!(keys.len() as HighsInt == num_expected_keys);
    let expected = &mut expected_keys[..num_expected_keys as usize];
    expected.sort();
    assert!(keys.as_slice() == &*expected);
}

#[test]
fn highs_rb_tree() {
    let mut keys: Vec<HighsInt> = (0..1000).collect();

    let mut rand = HighsRandom::default();
    let n = keys.len() as HighsInt;
    rand.shuffle(&mut keys, n);
    let mut rb_tree = MyRbTree::new();

    for i in 0..keys.len() {
        let x = keys[i];
        let inserted = rb_tree.insert(x);
        assert!(inserted);
        check_rb_tree(&rb_tree, &mut keys, (i + 1) as HighsInt);
    }

    // randomly delete half of the elements and check the tree after each deletion
    let mut i = keys.len() - 1;
    while i > keys.len() / 2 {
        let k = rand.integer_sup((i + 1) as HighsInt) as usize;
        keys.swap(k, i);
        let x = keys[i];
        let node = rb_tree.find(&x);
        assert!(node.1);
        rb_tree.erase(node.0);
        check_rb_tree(&rb_tree, &mut keys, i as HighsInt);
        i -= 1;
    }
}

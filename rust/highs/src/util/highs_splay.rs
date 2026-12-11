//! Port of `highs/util/HighsSplay.h`.
//!
//! Top down splay operations on a binary search tree stored in arrays. The C++
//! takes `get_left`/`get_right` lambdas returning `HighsInt&`; here they are the
//! slices `left` and `right` indexed by node, and `get_key` returns the key of
//! a node.

use crate::util::highs_int::HighsInt;

/// The splay operation on `key`: returns the new root, which is the node with
/// the given key if it exists, and otherwise the node traversed last in a
/// binary tree search for the key.
pub fn highs_splay<K: PartialOrd>(
    key: &K,
    mut root: HighsInt,
    left: &mut [HighsInt],
    right: &mut [HighsInt],
    get_key: impl Fn(HighsInt) -> K,
) -> HighsInt {
    if root == -1 {
        return -1;
    }

    // The C++ keeps pointers `lright` and `rleft` to the slot to write next:
    // either the local Nright/Nleft or a right/left child. Here a slot is
    // (node, is_local): node -1 stands for the local variable.
    let mut n_left: HighsInt = -1;
    let mut n_right: HighsInt = -1;
    // lright points into `right` (or at Nright), rleft into `left` (or Nleft)
    let mut lright: HighsInt = -1;
    let mut rleft: HighsInt = -1;

    macro_rules! set_lright {
        ($v:expr) => {{
            let v = $v;
            if lright == -1 { n_right = v } else { right[lright as usize] = v }
        }};
    }
    macro_rules! set_rleft {
        ($v:expr) => {{
            let v = $v;
            if rleft == -1 { n_left = v } else { left[rleft as usize] = v }
        }};
    }

    loop {
        if *key < get_key(root) {
            let l = left[root as usize];
            if l == -1 {
                break;
            }
            if *key < get_key(l) {
                let y = l;
                left[root as usize] = right[y as usize];
                right[y as usize] = root;
                root = y;
                if left[root as usize] == -1 {
                    break;
                }
            }

            set_rleft!(root);
            rleft = root;
            root = left[root as usize];
        } else if *key > get_key(root) {
            let r = right[root as usize];
            if r == -1 {
                break;
            }
            if *key > get_key(r) {
                let y = r;
                right[root as usize] = left[y as usize];
                left[y as usize] = root;
                root = y;
                if right[root as usize] == -1 {
                    break;
                }
            }

            set_lright!(root);
            lright = root;
            root = right[root as usize];
        } else {
            break;
        }
    }

    set_lright!(left[root as usize]);
    set_rleft!(right[root as usize]);
    left[root as usize] = n_right;
    right[root as usize] = n_left;

    root
}

/// Links a new node into the tree rooted at `root`. Equal keys are put to the
/// right subtree.
pub fn highs_splay_link<K: PartialOrd>(
    linknode: HighsInt,
    root: &mut HighsInt,
    left: &mut [HighsInt],
    right: &mut [HighsInt],
    get_key: impl Fn(HighsInt) -> K,
) {
    if *root == -1 {
        left[linknode as usize] = -1;
        right[linknode as usize] = -1;
        *root = linknode;
        return;
    }

    *root = highs_splay(&get_key(linknode), *root, left, right, &get_key);

    let r = *root as usize;
    let ln = linknode as usize;
    if get_key(linknode) < get_key(*root) {
        left[ln] = left[r];
        right[ln] = *root;
        left[r] = -1;
    } else {
        debug_assert!(get_key(linknode) > get_key(*root));
        right[ln] = right[r];
        left[ln] = *root;
        right[r] = -1;
    }

    *root = linknode;
}

/// Unlinks a node from the tree rooted at `root`.
pub fn highs_splay_unlink<K: PartialOrd>(
    unlinknode: HighsInt,
    root: &mut HighsInt,
    left: &mut [HighsInt],
    right: &mut [HighsInt],
    get_key: impl Fn(HighsInt) -> K,
) {
    splay_unlink_impl(unlinknode, root, None, left, right, &get_key)
}

// `root` is either the variable `*root` (when `in_right` is None) or the slot
// `right[in_right]`, as the C++ recursion passes `get_right(root)` by reference.
fn splay_unlink_impl<K: PartialOrd>(
    unlinknode: HighsInt,
    root_var: &mut HighsInt,
    in_right: Option<usize>,
    left: &mut [HighsInt],
    right: &mut [HighsInt],
    get_key: &impl Fn(HighsInt) -> K,
) {
    let cur_root = match in_right {
        None => *root_var,
        Some(p) => right[p],
    };
    debug_assert!(cur_root != -1);
    let new_root = highs_splay(&get_key(unlinknode), cur_root, left, right, get_key);
    match in_right {
        None => *root_var = new_root,
        Some(p) => right[p] = new_root,
    }
    debug_assert!(get_key(new_root) == get_key(unlinknode));

    // in case keys can be equal it might happen that we did not splay the
    // correct node to the top; since equal keys are put to the right subtree,
    // we recurse into that part of the tree
    if new_root != unlinknode {
        splay_unlink_impl(unlinknode, root_var, Some(new_root as usize), left, right, get_key);
        return;
    }

    let u = unlinknode as usize;
    let result = if left[u] == -1 {
        right[u]
    } else {
        let r = highs_splay(&get_key(unlinknode), left[u], left, right, get_key);
        right[r as usize] = right[u];
        r
    };
    match in_right {
        None => *root_var = result,
        Some(p) => right[p] = result,
    }
}

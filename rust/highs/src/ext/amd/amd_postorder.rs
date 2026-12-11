//! Port of `extern/amd/amd_postorder.c`.
use super::amd::amd_int;
use super::amd_internal::EMPTY;
use super::amd_post_tree::Highs_amd_post_tree;

/// Perform a postordering (via depth-first search) of an assembly tree.
pub fn Highs_amd_postorder(
    nn: amd_int,
    Parent: &[amd_int],
    Nv: &[amd_int],
    Fsize: &[amd_int],
    Order: &mut [amd_int],
    Child: &mut [amd_int],
    Sibling: &mut [amd_int],
    Stack: &mut [amd_int],
) {
    let n = nn as usize;
    for j in 0..n {
        Child[j] = EMPTY;
        Sibling[j] = EMPTY;
    }

    // place the children in link lists - bigger elements tend to be last
    for j in (0..n).rev() {
        if Nv[j] > 0 {
            // this is an element
            let parent = Parent[j];
            if parent != EMPTY {
                // place the element in link list of the children its parent
                // bigger elements will tend to be at the end of the list
                Sibling[j] = Child[parent as usize];
                Child[parent as usize] = j as amd_int;
            }
        }
    }

    // place the largest child last in the list of children for each node
    for i in 0..n {
        if Nv[i] > 0 && Child[i] != EMPTY {
            let mut fprev = EMPTY;
            let mut maxfrsize = EMPTY;
            let mut bigfprev = EMPTY;
            let mut bigf = EMPTY;
            let mut f = Child[i];
            while f != EMPTY {
                let frsize = Fsize[f as usize];
                if frsize >= maxfrsize {
                    // this is the biggest seen so far
                    maxfrsize = frsize;
                    bigfprev = fprev;
                    bigf = f;
                }
                fprev = f;
                f = Sibling[f as usize];
            }

            let fnext = Sibling[bigf as usize];

            if fnext != EMPTY {
                // if fnext is EMPTY then bigf is already at the end of list
                if bigfprev == EMPTY {
                    // delete bigf from the element of the list
                    Child[i] = fnext;
                } else {
                    // delete bigf from the middle of the list
                    Sibling[bigfprev as usize] = fnext;
                }

                // put bigf at the end of the list
                Sibling[bigf as usize] = EMPTY;
                Sibling[fprev as usize] = bigf;
            }
        }
    }

    // postorder the assembly tree
    for i in 0..n {
        Order[i] = EMPTY;
    }

    let mut k: amd_int = 0;

    for i in 0..n {
        if Parent[i] == EMPTY && Nv[i] > 0 {
            k = Highs_amd_post_tree(i as amd_int, k, Child, Sibling, Order, Stack);
        }
    }
}

//! Port of `extern/amd/amd_post_tree.c`.
use super::amd::amd_int;
use super::amd_internal::EMPTY;

/// Post-ordering of a supernodal elimination tree (non-recursive).
pub fn Highs_amd_post_tree(
    root: amd_int,
    mut k: amd_int,
    Child: &mut [amd_int],
    Sibling: &[amd_int],
    Order: &mut [amd_int],
    Stack: &mut [amd_int],
) -> amd_int {
    // push root on the stack
    let mut head: amd_int = 0;
    Stack[0] = root;

    while head >= 0 {
        // get head of stack
        let i = Stack[head as usize] as usize;

        if Child[i] != EMPTY {
            // the children of i are not yet ordered
            // push each child onto the stack in reverse order
            let mut f = Child[i];
            while f != EMPTY {
                head += 1;
                f = Sibling[f as usize];
            }
            let mut h = head;
            let mut f = Child[i];
            while f != EMPTY {
                Stack[h as usize] = f;
                h -= 1;
                f = Sibling[f as usize];
            }

            // i has no more children
            Child[i] = EMPTY;
        } else {
            // the children of i (if there were any) are already ordered
            // remove i from the stack and order it
            head -= 1;
            Order[i] = k;
            k += 1;
        }
    }
    k
}

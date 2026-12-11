//! Port of `highs/ipm/basiclu/lu_list.h`: doubly linked lists of elements
//! 0..nelem-1 with list heads nelem..nelem+nlist-1.

use super::lu_def::*;

/// Initialize all lists empty. If min_list is given, set it to max(1, nlist).
#[inline]
pub fn lu_list_init(
    mut flink: P<lu_int>,
    mut blink: P<lu_int>,
    nelem: lu_int,
    nlist: lu_int,
    min_list: Option<&mut lu_int>,
) {
    for i in 0..nelem + nlist {
        flink[i] = i;
        blink[i] = i;
    }
    if let Some(min_list) = min_list {
        *min_list = 1.max(nlist);
    }
}

/// Append elem to the end of list. If list > 0 and min_list is given, update
/// min_list = min(min_list, list).
#[inline]
pub fn lu_list_add(
    elem: lu_int,
    list: lu_int,
    mut flink: P<lu_int>,
    mut blink: P<lu_int>,
    nelem: lu_int,
    min_list: Option<&mut lu_int>,
) {
    debug_assert!(flink[elem] == elem);
    debug_assert!(blink[elem] == elem);

    let temp = blink[nelem + list];
    blink[nelem + list] = elem;
    blink[elem] = temp;
    flink[temp] = elem;
    flink[elem] = nelem + list;
    if list > 0 {
        if let Some(min_list) = min_list {
            if list < *min_list {
                *min_list = list;
            }
        }
    }
}

#[inline]
pub fn lu_list_remove(mut flink: P<lu_int>, mut blink: P<lu_int>, elem: lu_int) {
    flink[blink[elem]] = flink[elem];
    blink[flink[elem]] = blink[elem];
    flink[elem] = elem;
    blink[elem] = elem;
}

#[inline]
pub fn lu_list_move(
    elem: lu_int,
    list: lu_int,
    flink: P<lu_int>,
    blink: P<lu_int>,
    nelem: lu_int,
    min_list: Option<&mut lu_int>,
) {
    lu_list_remove(flink, blink, elem);
    lu_list_add(elem, list, flink, blink, nelem, min_list);
}

/// Swap elements e1 and e2, which must be in lists.
#[inline]
pub fn lu_list_swap(mut flink: P<lu_int>, mut blink: P<lu_int>, e1: lu_int, e2: lu_int) {
    let e1next = flink[e1];
    let e2next = flink[e2];
    let e1prev = blink[e1];
    let e2prev = blink[e2];

    debug_assert!(e1next != e1);
    debug_assert!(e2next != e2);

    if e1next == e2 {
        flink[e2] = e1;
        blink[e1] = e2;
        flink[e1prev] = e2;
        blink[e2] = e1prev;
        flink[e1] = e2next;
        blink[e2next] = e1;
    } else if e2next == e1 {
        flink[e1] = e2;
        blink[e2] = e1;
        flink[e2] = e1next;
        blink[e1next] = e2;
        flink[e2prev] = e1;
        blink[e1] = e2prev;
    } else {
        flink[e2] = e1next;
        blink[e1next] = e2;
        flink[e2prev] = e1;
        blink[e1] = e2prev;
        flink[e1prev] = e2;
        blink[e2] = e1prev;
        flink[e1] = e2next;
        blink[e2next] = e1;
    }
}

//! Port of `highs/ipm/basiclu/lu_list.h`: doubly linked lists of elements
//! 0..nelem-1 with list heads nelem..nelem+nlist-1.

use super::lu_def::*;

/// Initialize all lists empty. If min_list is given, set it to max(1, nlist).
#[inline]
pub fn lu_list_init(
    flink: View<'_, lu_int>,
    blink: View<'_, lu_int>,
    nelem: lu_int,
    nlist: lu_int,
    min_list: Option<&mut lu_int>,
) {
    for i in 0..nelem + nlist {
        flink.set(i, i);
        blink.set(i, i);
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
    flink: View<'_, lu_int>,
    blink: View<'_, lu_int>,
    nelem: lu_int,
    min_list: Option<&mut lu_int>,
) {
    debug_assert!(flink.get(elem) == elem);
    debug_assert!(blink.get(elem) == elem);

    let temp = blink.get(nelem + list);
    blink.set(nelem + list, elem);
    blink.set(elem, temp);
    flink.set(temp, elem);
    flink.set(elem, nelem + list);
    if list > 0 {
        if let Some(min_list) = min_list {
            if list < *min_list {
                *min_list = list;
            }
        }
    }
}

#[inline]
pub fn lu_list_remove(flink: View<'_, lu_int>, blink: View<'_, lu_int>, elem: lu_int) {
    flink.set(blink.get(elem), flink.get(elem));
    blink.set(flink.get(elem), blink.get(elem));
    flink.set(elem, elem);
    blink.set(elem, elem);
}

#[inline]
pub fn lu_list_move(
    elem: lu_int,
    list: lu_int,
    flink: View<'_, lu_int>,
    blink: View<'_, lu_int>,
    nelem: lu_int,
    min_list: Option<&mut lu_int>,
) {
    lu_list_remove(flink, blink, elem);
    lu_list_add(elem, list, flink, blink, nelem, min_list);
}

/// Swap elements e1 and e2, which must be in lists.
#[inline]
pub fn lu_list_swap(flink: View<'_, lu_int>, blink: View<'_, lu_int>, e1: lu_int, e2: lu_int) {
    let e1next = flink.get(e1);
    let e2next = flink.get(e2);
    let e1prev = blink.get(e1);
    let e2prev = blink.get(e2);

    debug_assert!(e1next != e1);
    debug_assert!(e2next != e2);

    if e1next == e2 {
        flink.set(e2, e1);
        blink.set(e1, e2);
        flink.set(e1prev, e2);
        blink.set(e2, e1prev);
        flink.set(e1, e2next);
        blink.set(e2next, e1);
    } else if e2next == e1 {
        flink.set(e1, e2);
        blink.set(e2, e1);
        flink.set(e2, e1next);
        blink.set(e1next, e2);
        flink.set(e2prev, e1);
        blink.set(e1, e2prev);
    } else {
        flink.set(e2, e1next);
        blink.set(e1next, e2);
        flink.set(e2prev, e1);
        blink.set(e1, e2prev);
        flink.set(e1prev, e2);
        blink.set(e2, e1prev);
        flink.set(e1, e2next);
        blink.set(e2next, e1);
    }
}

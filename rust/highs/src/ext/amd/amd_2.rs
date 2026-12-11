//! Port of `extern/amd/amd_2.c`: the approximate minimum degree ordering
//! itself. Debug checks and the long comments are not ported; the code
//! follows the C statement by statement.
use super::amd::*;
use super::amd_internal::{EMPTY, FLIP};
use super::amd_postorder::Highs_amd_postorder;
use std::ffi::c_void;

fn Highs_amd_clear_flag(mut wflg: amd_int, wbig: amd_int, W: &mut [amd_int], n: amd_int) -> amd_int {
    if wflg < 2 || wflg >= wbig {
        for x in 0..n as usize {
            if W[x] != 0 {
                W[x] = 1;
            }
        }
        wflg = 2;
    }
    // at this point, W [0..n-1] < wflg holds
    wflg
}

/// Work done before the stop callback is checked again
const AMD_STOP_CHECK_WORK: amd_int = 100000;

macro_rules! u {
    ($e:expr) => {
        ($e) as usize
    };
}

pub fn Highs_amd_2(
    n: amd_int,
    Pe: &mut [amd_int],
    Iw: &mut [amd_int],
    Len: &mut [amd_int],
    iwlen: amd_int,
    mut pfree: amd_int,
    Nv: &mut [amd_int],
    Next: &mut [amd_int],
    Last: &mut [amd_int],
    Head: &mut [amd_int],
    Elen: &mut [amd_int],
    Degree: &mut [amd_int],
    W: &mut [amd_int],
    Control: Option<&[f64]>,
    Info: Option<&mut [f64]>,
    should_stop: Option<Highs_amd_ShouldStop>,
    stop_data: *mut c_void,
) -> i32 {
    let nn = n as usize;
    let mut deg: amd_int;
    let mut degme: amd_int;
    let mut e: amd_int;
    let mut hash: amd_uint;
    let mut i: amd_int;
    let mut j: amd_int;
    let mut ln: amd_int;
    let mut eln: amd_int;
    let mut nvi: amd_int;
    let mut p: amd_int;

    // initializations
    let mut lnz: f64 = 0.0;
    let mut ndiv: f64 = 0.0;
    let mut nms_lu: f64 = 0.0;
    let mut nms_ldl: f64 = 0.0;
    let mut dmax: f64 = 1.0;
    let mut me: amd_int = EMPTY;

    let mut mindeg: amd_int = 0;
    let mut ncmpa: amd_int = 0;
    let mut nel: amd_int = 0;
    let mut lemax: amd_int = 0;
    let mut work: amd_int = 0;

    // get control parameters
    let (alpha, aggressive) = match Control {
        Some(c) => (c[AMD_DENSE], c[AMD_AGGRESSIVE] != 0.0),
        None => (AMD_DEFAULT_DENSE, AMD_DEFAULT_AGGRESSIVE != 0.0),
    };
    // Note: if alpha is NaN, this is undefined:
    let mut dense: amd_int = if alpha < 0.0 { n - 2 } else { (alpha * (n as f64).sqrt()) as amd_int };
    dense = if 16 > dense { 16 } else { dense };
    dense = if n < dense { n } else { dense };

    // initialize degree lists and eliminate dense and empty rows
    for i in 0..nn {
        Last[i] = EMPTY;
        Head[i] = EMPTY;
        Next[i] = EMPTY;
        // if separate Hhead array is used for hash buckets: Hhead [i] = EMPTY
        Nv[i] = 1;
        W[i] = 1;
        Elen[i] = 0;
        Degree[i] = Len[i];
    }

    // initialize wflg
    let wbig = amd_int_max - n;
    let mut wflg = Highs_amd_clear_flag(0, wbig, W, n);

    // initialize degree lists and eliminate dense and empty rows
    let mut ndense: amd_int = 0;

    for iu in 0..nn {
        deg = Degree[iu];
        if deg == 0 {
            // we have a variable that can be eliminated at once because
            // there is no off-diagonal non-zero in its row.
            Elen[iu] = FLIP(1);
            nel += 1;
            Pe[iu] = EMPTY;
            W[iu] = 0;
        } else if deg > dense {
            // Dense variables are not treated as elements, but as unordered,
            // non-principal variables that have no parent.
            ndense += 1;
            Nv[iu] = 0; // do not postorder this node
            Elen[iu] = EMPTY;
            nel += 1;
            Pe[iu] = EMPTY;
        } else {
            // place i in the degree list corresponding to its degree
            let inext = Head[u!(deg)];
            if inext != EMPTY {
                Last[u!(inext)] = iu as amd_int;
            }
            Next[iu] = inext;
            Head[u!(deg)] = iu as amd_int;
        }
    }

    // WHILE (selecting pivots) DO
    while nel < n {
        if let Some(stop) = should_stop {
            if work >= AMD_STOP_CHECK_WORK {
                work = 0;
                if stop(stop_data) != 0 {
                    return AMD_INTERRUPTED;
                }
            }
        }

        // get pivot of minimum degree
        deg = mindeg;
        while deg < n {
            me = Head[u!(deg)];
            if me != EMPTY {
                break;
            }
            deg += 1;
        }
        mindeg = deg;

        // remove chosen variable from link list
        let inext = Next[u!(me)];
        if inext != EMPTY {
            Last[u!(inext)] = EMPTY;
        }
        Head[u!(deg)] = inext;

        // me represents the elimination of pivots nel to nel+Nv[me]-1.
        // place me itself as the first in this set.
        let elenme = Elen[u!(me)];
        let mut nvpiv = Nv[u!(me)];
        nel += nvpiv;

        // construct new element
        Nv[u!(me)] = -nvpiv;
        degme = 0;

        let pme1: amd_int;
        let pme2: amd_int;
        if elenme == 0 {
            // construct the new element in place
            let p1 = Pe[u!(me)];
            let mut p2 = p1 - 1;
            p = p1;
            while p <= p1 + Len[u!(me)] - 1 {
                i = Iw[u!(p)];
                nvi = Nv[u!(i)];
                if nvi > 0 {
                    // i is a principal variable not yet placed in Lme.
                    // store i in new list
                    degme += nvi;
                    // flag i as being in Lme by negating Nv [i]
                    Nv[u!(i)] = -nvi;
                    p2 += 1;
                    Iw[u!(p2)] = i;

                    // remove variable i from degree list.
                    let ilast = Last[u!(i)];
                    let inext = Next[u!(i)];
                    if inext != EMPTY {
                        Last[u!(inext)] = ilast;
                    }
                    if ilast != EMPTY {
                        Next[u!(ilast)] = inext;
                    } else {
                        // i is at the head of the degree list
                        Head[u!(Degree[u!(i)])] = inext;
                    }
                }
                p += 1;
            }
            pme1 = p1;
            pme2 = p2;
        } else {
            // construct the new element in empty space, Iw [pfree ...]
            p = Pe[u!(me)];
            let mut p1 = pfree;
            let slenme = Len[u!(me)] - elenme;

            let mut knt1: amd_int = 1;
            while knt1 <= elenme + 1 {
                let mut pj: amd_int;
                if knt1 > elenme {
                    // search the supervariables in me.
                    e = me;
                    pj = p;
                    ln = slenme;
                } else {
                    // search the elements in me.
                    e = Iw[u!(p)];
                    p += 1;
                    pj = Pe[u!(e)];
                    ln = Len[u!(e)];
                }

                // search for different supervariables and add them to the
                // new list, compressing when necessary.
                let mut knt2: amd_int = 1;
                while knt2 <= ln {
                    i = Iw[u!(pj)];
                    pj += 1;
                    nvi = Nv[u!(i)];

                    if nvi > 0 {
                        // compress Iw, if necessary
                        if pfree >= iwlen {
                            // prepare for compressing Iw by adjusting pointers
                            // and lengths so that the lists being searched in
                            // the inner and outer loops contain only the
                            // remaining entries.
                            Pe[u!(me)] = p;
                            Len[u!(me)] -= knt1;
                            // check if nothing left of supervariable me
                            if Len[u!(me)] == 0 {
                                Pe[u!(me)] = EMPTY;
                            }
                            Pe[u!(e)] = pj;
                            Len[u!(e)] = ln - knt2;
                            // nothing left of element e
                            if Len[u!(e)] == 0 {
                                Pe[u!(e)] = EMPTY;
                            }

                            ncmpa += 1; // one more garbage collection

                            // store first entry of each object in Pe
                            // FLIP the first entry in each object
                            for j in 0..nn {
                                let pn = Pe[j];
                                if pn >= 0 {
                                    Pe[j] = Iw[u!(pn)];
                                    Iw[u!(pn)] = FLIP(j as amd_int);
                                }
                            }

                            // psrc/pdst point to source/destination
                            let mut psrc: amd_int = 0;
                            let mut pdst: amd_int = 0;
                            let pend = p1 - 1;

                            // while loop:
                            while psrc <= pend {
                                // search for next FLIP'd entry
                                j = FLIP(Iw[u!(psrc)]);
                                psrc += 1;
                                if j >= 0 {
                                    Iw[u!(pdst)] = Pe[u!(j)];
                                    Pe[u!(j)] = pdst;
                                    pdst += 1;
                                    let lenj = Len[u!(j)];
                                    // copy from source to destination
                                    let mut knt3: amd_int = 0;
                                    while knt3 <= lenj - 2 {
                                        Iw[u!(pdst)] = Iw[u!(psrc)];
                                        pdst += 1;
                                        psrc += 1;
                                        knt3 += 1;
                                    }
                                }
                            }

                            // move the new partially-constructed element
                            let pnew = pdst;
                            let mut psrc = p1;
                            while psrc <= pfree - 1 {
                                Iw[u!(pdst)] = Iw[u!(psrc)];
                                pdst += 1;
                                psrc += 1;
                            }
                            p1 = pnew;
                            pfree = pdst;
                            pj = Pe[u!(e)];
                            p = Pe[u!(me)];
                        }

                        // i is a principal variable not yet placed in Lme
                        // store i in new list
                        degme += nvi;
                        // flag i as being in Lme by negating Nv [i]
                        Nv[u!(i)] = -nvi;
                        Iw[u!(pfree)] = i;
                        pfree += 1;

                        // remove variable i from degree link list
                        let ilast = Last[u!(i)];
                        let inext = Next[u!(i)];
                        if inext != EMPTY {
                            Last[u!(inext)] = ilast;
                        }
                        if ilast != EMPTY {
                            Next[u!(ilast)] = inext;
                        } else {
                            // i is at the head of the degree list
                            Head[u!(Degree[u!(i)])] = inext;
                        }
                    }
                    knt2 += 1;
                }

                if e != me {
                    // set tree pointer and flag to indicate element e is
                    // absorbed into new element me (the parent of e is me)
                    Pe[u!(e)] = FLIP(me);
                    W[u!(e)] = 0;
                }
                knt1 += 1;
            }

            pme1 = p1;
            pme2 = pfree - 1;
        }

        // me has now been converted into an element in Iw [pme1..pme2]
        // degme holds the external degree of new element
        Degree[u!(me)] = degme;
        work += 1 + degme;
        Pe[u!(me)] = pme1;
        Len[u!(me)] = pme2 - pme1 + 1;

        // make sure that wflg is not too large.
        Elen[u!(me)] = FLIP(nvpiv + degme);
        // FLIP (Elen (me)) is now the degree of pivot (including diagonal
        // part of pivot element), plus the number of nodes in the element.

        wflg = Highs_amd_clear_flag(wflg, wbig, W, n);

        // compute (W [e] - wflg) = |Le\Lme| for all elements
        let mut pme = pme1;
        while pme <= pme2 {
            i = Iw[u!(pme)];
            eln = Elen[u!(i)];
            if eln > 0 {
                // note that Nv [i] has been negated to denote i in Lme:
                nvi = -Nv[u!(i)];
                let wnvi = wflg - nvi;
                p = Pe[u!(i)];
                while p <= Pe[u!(i)] + eln - 1 {
                    e = Iw[u!(p)];
                    let mut we = W[u!(e)];
                    if we >= wflg {
                        // unabsorbed element e has been seen in this loop
                        we -= nvi;
                    } else if we != 0 {
                        // e is an unabsorbed element
                        // this is the first we have seen e in all of Scan 1
                        we = Degree[u!(e)] + wnvi;
                    }
                    W[u!(e)] = we;
                    p += 1;
                }
            }
            pme += 1;
        }

        // degree update and element absorption
        let mut pme = pme1;
        while pme <= pme2 {
            i = Iw[u!(pme)];
            let iu = u!(i);
            let p1 = Pe[iu];
            let p2 = p1 + Elen[iu] - 1;
            let mut pn = p1;
            hash = 0;
            deg = 0;

            // scan the element list associated with supervariable i
            if aggressive {
                p = p1;
                while p <= p2 {
                    e = Iw[u!(p)];
                    let we = W[u!(e)];
                    if we != 0 {
                        // e is an unabsorbed element
                        // dext = | Le \ Lme |
                        let dext = we - wflg;
                        if dext > 0 {
                            deg += dext;
                            Iw[u!(pn)] = e;
                            pn += 1;
                            hash = hash.wrapping_add(e as amd_uint);
                        } else {
                            // external degree of e is zero, absorb e into me
                            Pe[u!(e)] = FLIP(me);
                            W[u!(e)] = 0;
                        }
                    }
                    p += 1;
                }
            } else {
                p = p1;
                while p <= p2 {
                    e = Iw[u!(p)];
                    let we = W[u!(e)];
                    if we != 0 {
                        // e is an unabsorbed element
                        let dext = we - wflg;
                        deg += dext;
                        Iw[u!(pn)] = e;
                        pn += 1;
                        hash = hash.wrapping_add(e as amd_uint);
                    }
                    p += 1;
                }
            }

            // count the number of elements in i (including me):
            Elen[iu] = pn - p1 + 1;

            // scan the supervariables in the list associated with i
            let p3 = pn;
            let p4 = p1 + Len[iu];
            p = p2 + 1;
            while p < p4 {
                j = Iw[u!(p)];
                let nvj = Nv[u!(j)];
                if nvj > 0 {
                    // j is unabsorbed, and not in Lme.
                    // add to degree and add to new list
                    deg += nvj;
                    Iw[u!(pn)] = j;
                    pn += 1;
                    hash = hash.wrapping_add(j as amd_uint);
                }
                p += 1;
            }

            // update the degree and check for mass elimination
            if Elen[iu] == 1 && p3 == pn {
                // mass elimination
                Pe[iu] = FLIP(me);
                nvi = -Nv[iu];
                degme -= nvi;
                nvpiv += nvi;
                nel += nvi;
                Nv[iu] = 0;
                Elen[iu] = EMPTY;
            } else {
                // update the upper-bound degree of i
                // the following degree does not yet include the size
                // of the current element, which is added later:
                Degree[iu] = if Degree[iu] < deg { Degree[iu] } else { deg };

                // add me to the list for i
                // move first supervariable to end of list
                Iw[u!(pn)] = Iw[u!(p3)];
                // move first element to end of element part of list
                Iw[u!(p3)] = Iw[u!(p1)];
                // add new element, me, to front of list.
                Iw[u!(p1)] = me;
                // store the new length of the list in Len [i]
                Len[iu] = pn - p1 + 1;

                // place in hash bucket
                hash %= n as amd_uint;

                j = Head[u!(hash)];
                if j <= EMPTY {
                    // degree list is empty, hash head is FLIP (j)
                    Next[iu] = FLIP(j);
                    Head[u!(hash)] = FLIP(i);
                } else {
                    // degree list is not empty, use Last [Head [hash]] as
                    // hash head.
                    Next[iu] = Last[u!(j)];
                    Last[u!(j)] = i;
                }

                // if a separate Hhead array is used:
                // Next [i] = Hhead [hash] ; Hhead [hash] = i ;
                Last[iu] = hash as amd_int;
            }
            pme += 1;
        }

        Degree[u!(me)] = degme;

        // Clear the counter array, W [...], by incrementing wflg.
        // make sure that wflg+n does not cause integer overflow
        lemax = if lemax > degme { lemax } else { degme };
        wflg += lemax;
        wflg = Highs_amd_clear_flag(wflg, wbig, W, n);
        // at this point, W [0..n-1] < wflg holds

        // supervariable detection
        let mut pme = pme1;
        while pme <= pme2 {
            i = Iw[u!(pme)];
            if Nv[u!(i)] < 0 {
                // i is a principal variable in Lme
                // examine all hash buckets with 2 or more variables.
                hash = Last[u!(i)] as amd_uint;

                // let i = head of hash bucket, and empty the hash bucket
                j = Head[u!(hash)];
                if j == EMPTY {
                    // hash bucket and degree list are both empty
                    i = EMPTY;
                } else if j < EMPTY {
                    // degree list is empty
                    i = FLIP(j);
                    Head[u!(hash)] = EMPTY;
                } else {
                    // degree list is not empty, restore Last [j] of head j
                    i = Last[u!(j)];
                    Last[u!(j)] = EMPTY;
                }

                // while loop:
                while i != EMPTY && Next[u!(i)] != EMPTY {
                    // this bucket has one or more variables following i.
                    // scan all of them to see if i can absorb any entries
                    // that follow i in hash bucket.  Scatter i into w.
                    ln = Len[u!(i)];
                    eln = Elen[u!(i)];
                    // do not flag the first element in the list (me)
                    p = Pe[u!(i)] + 1;
                    while p <= Pe[u!(i)] + ln - 1 {
                        W[u!(Iw[u!(p)])] = wflg;
                        p += 1;
                    }

                    // scan every other entry j following i in bucket
                    let mut jlast = i;
                    j = Next[u!(i)];

                    // while loop:
                    while j != EMPTY {
                        // check if j and i have identical nonzero pattern
                        // check if i and j have the same Len and Elen
                        let mut ok = (Len[u!(j)] == ln) && (Elen[u!(j)] == eln);
                        // skip the first element in the list (me)
                        p = Pe[u!(j)] + 1;
                        while ok && p <= Pe[u!(j)] + ln - 1 {
                            if W[u!(Iw[u!(p)])] != wflg {
                                ok = false;
                            }
                            p += 1;
                        }
                        if ok {
                            // found it!  j can be absorbed into i
                            Pe[u!(j)] = FLIP(i);
                            // both Nv [i] and Nv [j] are negated since they
                            // are in Lme, and the absolute values of each
                            // are the number of variables in i and j:
                            Nv[u!(i)] += Nv[u!(j)];
                            Nv[u!(j)] = 0;
                            Elen[u!(j)] = EMPTY;
                            // delete j from hash bucket
                            j = Next[u!(j)];
                            Next[u!(jlast)] = j;
                        } else {
                            // j cannot be absorbed into i
                            jlast = j;
                            j = Next[u!(j)];
                        }
                    }

                    // no more variables can be absorbed into i
                    // go to next i in bucket and clear flag array
                    wflg += 1;
                    i = Next[u!(i)];
                }
            }
            pme += 1;
        }

        // restore degree lists and remove nonprincipal supervariables from element.
        p = pme1;
        let nleft = n - nel;
        let mut pme = pme1;
        while pme <= pme2 {
            i = Iw[u!(pme)];
            let iu = u!(i);
            nvi = -Nv[iu];
            if nvi > 0 {
                // i is a principal variable in Lme
                // restore Nv [i] to signify that i is principal
                Nv[iu] = nvi;

                // compute the external degree (add size of current element)
                deg = Degree[iu] + degme - nvi;
                deg = if deg < nleft - nvi { deg } else { nleft - nvi };

                // place the supervariable at the head of the degree list
                let inext = Head[u!(deg)];
                if inext != EMPTY {
                    Last[u!(inext)] = i;
                }
                Next[iu] = inext;
                Last[iu] = EMPTY;
                Head[u!(deg)] = i;

                // save the new degree, and find the minimum degree
                mindeg = if mindeg < deg { mindeg } else { deg };
                Degree[iu] = deg;

                // place the supervariable in the element pattern
                Iw[u!(p)] = i;
                p += 1;
            }
            pme += 1;
        }

        // finalize the new element
        Nv[u!(me)] = nvpiv;
        // save the length of the list for the new element me
        Len[u!(me)] = p - pme1;
        if Len[u!(me)] == 0 {
            // there is nothing left of the current pivot element
            // it is a root of the assembly tree
            Pe[u!(me)] = EMPTY;
            W[u!(me)] = 0;
        }
        if elenme != 0 {
            // element was not constructed in place: deallocate part of
            // it since newly nonprincipal variables may have been removed
            pfree = p;
        }

        // flop count, only when Info is given
        if Info.is_some() {
            let f = nvpiv as f64;
            let r = (degme + ndense) as f64;
            dmax = if dmax > f + r { dmax } else { f + r };

            // number of nonzeros in L (excluding the diagonal)
            let lnzme = f * r + (f - 1.0) * f / 2.0;
            lnz += lnzme;

            // number of divide operations for LDL' and for LU
            ndiv += lnzme;

            // number of multiply-subtract pairs for LU
            let s = f * r * r + r * (f - 1.0) * f + (f - 1.0) * f * (2.0 * f - 1.0) / 6.0;
            nms_lu += s;

            // number of multiply-subtract pairs for LDL'
            nms_ldl += (s + lnzme) / 2.0;
        }
    }

    // DONE SELECTING PIVOTS
    if let Some(info) = Info {
        // count the work to factorize the ndense-by-ndense submatrix
        let f = ndense as f64;
        dmax = if dmax > ndense as f64 { dmax } else { ndense as f64 };

        // number of nonzeros in L (excluding the diagonal)
        let lnzme = (f - 1.0) * f / 2.0;
        lnz += lnzme;

        // number of divide operations for LDL' and for LU
        ndiv += lnzme;

        // number of multiply-subtract pairs for LU
        let s = (f - 1.0) * f * (2.0 * f - 1.0) / 6.0;
        nms_lu += s;

        // number of multiply-subtract pairs for LDL'
        nms_ldl += (s + lnzme) / 2.0;

        // number of nz's in L (excl. diagonal)
        info[AMD_LNZ] = lnz;
        // number of divide ops for LU and LDL'
        info[AMD_NDIV] = ndiv;
        // number of multiply-subtract pairs for LDL'
        info[AMD_NMULTSUBS_LDL] = nms_ldl;
        // number of multiply-subtract pairs for LU
        info[AMD_NMULTSUBS_LU] = nms_lu;
        // number of "dense" rows/columns
        info[AMD_NDENSE] = ndense as f64;
        // largest front is dmax-by-dmax
        info[AMD_DMAX] = dmax;
        // number of garbage collections in AMD
        info[AMD_NCMPA] = ncmpa as f64;
        // successful ordering
        info[AMD_STATUS] = AMD_OK as f64;
    }

    // POST-ORDERING
    for i in 0..nn {
        Pe[i] = FLIP(Pe[i]);
    }
    for i in 0..nn {
        Elen[i] = FLIP(Elen[i]);
    }

    // compress the paths of the variables
    for iu in 0..nn {
        if Nv[iu] == 0 {
            // i is an un-ordered row.  Traverse the tree from i until
            // reaching an element, e.  The element, e, was the principal
            // supervariable of i and all nodes in the path from i to when e
            // was selected as pivot.
            j = Pe[iu];
            if j == EMPTY {
                // Skip a dense variable.  It has no parent.
                continue;
            }

            // while (j is a variable)
            while Nv[u!(j)] == 0 {
                j = Pe[u!(j)];
            }
            e = j;

            // traverse the path again from i to e, and compress the path
            // (all nodes point to e).  Path compression allows this code to
            // compute in O(n) time.
            j = iu as amd_int;
            // while (j is a variable)
            while Nv[u!(j)] == 0 {
                let jnext = Pe[u!(j)];
                Pe[u!(j)] = e;
                j = jnext;
            }
        }
    }

    // postorder the assembly tree
    Highs_amd_postorder(n, Pe, Nv, Elen, W, Head, Next, Last);

    // compute output permutation and inverse permutation
    for k in 0..nn {
        Head[k] = EMPTY;
        Next[k] = EMPTY;
    }
    for eu in 0..nn {
        let k = W[eu];
        if k != EMPTY {
            Head[u!(k)] = eu as amd_int;
        }
    }

    // construct output inverse permutation in Next,
    // and permutation in Last
    nel = 0;
    for k in 0..nn {
        e = Head[k];
        if e == EMPTY {
            break;
        }
        Next[u!(e)] = nel;
        nel += Nv[u!(e)];
    }

    // order non-principal variables (dense, & those merged into supervar's)
    for iu in 0..nn {
        if Nv[iu] == 0 {
            e = Pe[iu];
            if e != EMPTY {
                // This is an unordered variable that was merged
                // into element e via supernode detection or mass
                // elimination of i when e became the pivot element.
                // Place i in order just before e.
                Next[iu] = Next[u!(e)];
                Next[u!(e)] += 1;
            } else {
                // This is a dense unordered variable, with no parent.
                // Place it last in the output order.
                Next[iu] = nel;
                nel += 1;
            }
        }
    }

    for iu in 0..nn {
        let k = Next[iu];
        Last[u!(k)] = iu as amd_int;
    }

    AMD_OK
}

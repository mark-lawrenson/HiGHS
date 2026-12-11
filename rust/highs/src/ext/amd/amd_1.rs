//! Port of `extern/amd/amd_1.c`: constructs A+A' for a sparse matrix A and
//! calls amd_2. The C carves Pe, Nv, Head, Elen, Degree, W and Iw out of S;
//! so does this, with Sp = Nv and Tp = W as in the C.
use super::amd::*;
use super::amd_2::Highs_amd_2;
use std::ffi::c_void;

pub fn Highs_amd_1(
    n: amd_int,
    Ap: &[amd_int],
    Ai: &[amd_int],
    P: &mut [amd_int],
    Pinv: &mut [amd_int],
    Len: &mut [amd_int],
    slen: amd_int,
    S: &mut [amd_int],
    Control: Option<&[f64]>,
    Info: Option<&mut [f64]>,
    should_stop: Option<Highs_amd_ShouldStop>,
    stop_data: *mut c_void,
) -> i32 {
    let nn = n as usize;
    let iwlen = slen - 6 * n;
    let (Pe, s) = S.split_at_mut(nn);
    let (Nv, s) = s.split_at_mut(nn);
    let (Head, s) = s.split_at_mut(nn);
    let (Elen, s) = s.split_at_mut(nn);
    let (Degree, s) = s.split_at_mut(nn);
    let (W, s) = s.split_at_mut(nn);
    let Iw = &mut s[..iwlen as usize];

    // construct the pointers for A+A'
    let mut pfree: amd_int = 0;
    for j in 0..nn {
        Pe[j] = pfree;
        Nv[j] = pfree; // Sp [j]
        pfree += Len[j];
    }

    // construct A+A', in the same order as amd_aat
    {
        let Sp = &mut *Nv;
        let Tp = &mut *W;
        for k in 0..nn {
            let p1 = Ap[k];
            let p2 = Ap[k + 1];
            let mut p = p1;
            while p < p2 {
                let j = Ai[p as usize];
                if j < k as amd_int {
                    let ju = j as usize;
                    Iw[Sp[ju] as usize] = k as amd_int;
                    Sp[ju] += 1;
                    Iw[Sp[k] as usize] = j;
                    Sp[k] += 1;
                    p += 1;
                } else if j == k as amd_int {
                    p += 1;
                    break;
                } else {
                    break;
                }
                let ju = j as usize;
                let pj2 = Ap[ju + 1];
                let mut pj = Tp[ju];
                while pj < pj2 {
                    let i = Ai[pj as usize];
                    if i < k as amd_int {
                        let iu = i as usize;
                        Iw[Sp[iu] as usize] = j;
                        Sp[iu] += 1;
                        Iw[Sp[ju] as usize] = i;
                        Sp[ju] += 1;
                        pj += 1;
                    } else if i == k as amd_int {
                        pj += 1;
                        break;
                    } else {
                        break;
                    }
                }
                Tp[ju] = pj;
            }
            Tp[k] = p;
        }

        // remaining entries below the diagonal
        for j in 0..nn {
            let mut pj = Tp[j];
            while pj < Ap[j + 1] {
                let i = Ai[pj as usize] as usize;
                Iw[Sp[i] as usize] = j as amd_int;
                Sp[i] += 1;
                Iw[Sp[j] as usize] = i as amd_int;
                Sp[j] += 1;
                pj += 1;
            }
        }
    }

    Highs_amd_2(
        n, Pe, Iw, Len, iwlen, pfree, Nv, Pinv, P, Head, Elen, Degree, W, Control, Info, should_stop, stop_data,
    )
}

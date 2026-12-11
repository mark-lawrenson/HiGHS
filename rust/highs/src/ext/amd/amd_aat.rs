//! Port of `extern/amd/amd_aat.c`.
use super::amd::*;
use super::amd_internal::EMPTY;

/// Computes the symmetry of the pattern of A, and determines the column
/// counts of the strictly lower triangular part of A+A'. Tp is workspace.
pub fn Highs_amd_aat(
    n: amd_int,
    Ap: &[amd_int],
    Ai: &[amd_int],
    Len: &mut [amd_int],
    Tp: &mut [amd_int],
    Info: Option<&mut [f64]>,
) -> usize {
    let nn = n as usize;
    let mut Info = Info;
    if let Some(info) = Info.as_deref_mut() {
        for i in 0..AMD_INFO {
            info[i] = EMPTY as f64;
        }
        info[AMD_STATUS] = AMD_OK as f64;
    }

    for k in 0..nn {
        Len[k] = 0;
    }

    let mut nzdiag: amd_int = 0;
    let mut nzboth: amd_int = 0;
    let nz = Ap[nn];

    for k in 0..nn {
        let p1 = Ap[k];
        let p2 = Ap[k + 1];
        let mut p = p1;
        while p < p2 {
            let j = Ai[p as usize];
            if j < k as amd_int {
                Len[j as usize] += 1;
                Len[k] += 1;
                p += 1;
            } else if j == k as amd_int {
                p += 1;
                nzdiag += 1;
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
                    Len[i as usize] += 1;
                    Len[ju] += 1;
                    pj += 1;
                } else if i == k as amd_int {
                    pj += 1;
                    nzboth += 1;
                    break;
                } else {
                    break;
                }
            }
            Tp[ju] = pj;
        }
        Tp[k] = p;
    }

    for j in 0..nn {
        let mut pj = Tp[j];
        while pj < Ap[j + 1] {
            let i = Ai[pj as usize] as usize;
            Len[i] += 1;
            Len[j] += 1;
            pj += 1;
        }
    }

    let sym: f64 = if nz == nzdiag { 1.0 } else { (2.0 * nzboth as f64) / ((nz - nzdiag) as f64) };

    let mut nzaat: usize = 0;
    for k in 0..nn {
        nzaat += Len[k] as usize;
    }

    if let Some(info) = Info {
        info[AMD_STATUS] = AMD_OK as f64;
        info[AMD_N] = n as f64;
        info[AMD_NZ] = nz as f64;
        info[AMD_SYMMETRY] = sym;
        info[AMD_NZDIAG] = nzdiag as f64;
        info[AMD_NZ_A_PLUS_AT] = nzaat as f64;
    }

    nzaat
}

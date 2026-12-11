//! Port of `highs/ipm/ipx/guess_basis.cc`, `highs/ipm/ipx/guess_basis.h`.

use super::control::{textline, Control};
use super::ipx_internal::*;
use super::model::Model;
use super::sparse_matrix::SparseMatrix;
use super::sparse_utils::{augmenting_path, depth_first_search};
use super::utils::sortperm;

const INFINITY: f64 = f64::INFINITY;

#[inline]
fn max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// The pattern of L \ AI[:,j] in pattern[top..m]; returns top.
#[allow(clippy::too_many_arguments)]
fn compute_pattern(
    L: &SparseMatrix,
    AI: &SparseMatrix,
    j: Int,
    rownumber: &[Int],
    pattern: &mut [Int],
    pstack: &mut [Int],
    marked: &mut [Int],
    marker: Int,
) -> Int {
    let m = L.rows();
    let mut top = m;
    for p in AI.begin(j)..AI.end(j) {
        let i = AI.index(p);
        if marked[i as usize] != marker {
            top = depth_first_search(i, &L.colptr_, &L.rowidx_, Some(rownumber), top, pattern, marked, marker, pstack);
        }
    }
    top
}

/// Computes L \ AI[:,j] into lhs and returns the row of the largest entry not
/// yet pivotal, or -1.
fn compute_values(
    L: &SparseMatrix,
    AI: &SparseMatrix,
    j: Int,
    rownumber: &[Int],
    pattern: &[Int],
    top: Int,
    lhs: &mut [f64],
) -> Int {
    let m = L.rows() as usize;
    let (Lp, Li, Lx) = (&L.colptr_, &L.rowidx_, &L.values_);
    for t in top as usize..m {
        lhs[pattern[t] as usize] = 0.0;
    }
    for p in AI.begin(j)..AI.end(j) {
        lhs[AI.index(p) as usize] = AI.value(p);
    }
    let mut lhsmax = 0.0;
    let mut imax: Int = -1;
    for t in top as usize..m {
        let i = pattern[t] as usize;
        let temp = lhs[i];
        let k = rownumber[i];
        if temp != 0.0 {
            if k >= 0 {
                for p in Lp[k as usize] as usize..Lp[k as usize + 1] as usize {
                    lhs[Li[p] as usize] -= Lx[p] * temp;
                }
            } else if temp.abs() > lhsmax {
                lhsmax = temp.abs();
                imax = i as Int;
            }
        }
    }
    imax
}

fn process_free_columns(
    control: &Control,
    model: &Model,
    weights: &[f64],
    basis: &mut Vec<Int>,
    rownumber: &mut [Int],
    active: &mut [i32],
    interrupt: &mut bool,
) {
    let m = model.rows() as usize;
    let n = model.cols() as usize;
    let AI = model.ai();
    let mut pattern = vec![0 as Int; m];
    let mut work = vec![0 as Int; m];
    let mut marked = vec![-1 as Int; m];
    let mut lhs = vec![0.0; m];
    let mut L = SparseMatrix::new(m as Int, 0, 0);
    let mut num_free: Int = 0;

    for j in 0..n + m {
        if weights[j] != INFINITY {
            continue;
        }
        let j = j as Int;
        let top = compute_pattern(&L, AI, j, rownumber, &mut pattern, &mut work, &mut marked, j);
        let imax = compute_values(&L, AI, j, rownumber, &pattern, top, &mut lhs);
        let pivot = if imax >= 0 { lhs[imax as usize] } else { 0.0 };
        if pivot.abs() > kLuDependencyTol {
            debug_assert!(rownumber[imax as usize] == -1);
            rownumber[imax as usize] = basis.len() as Int;
            basis.push(j);
            for t in AI.begin(j)..AI.end(j) {
                let i = AI.index(t) as usize;
                if rownumber[i] < 0 && lhs[i] != 0.0 {
                    L.push_back(i as Int, lhs[i] / pivot);
                }
            }
            L.add_column();
            num_free += 1;
        }
        active[j as usize] = 0;
        *interrupt = control.interrupt_check(-1) != 0;
        if *interrupt {
            return;
        }
    }
    control.debug(1, &format!("{}{}\n", textline("Number of free variables in starting basis:"), num_free));
}

fn process_singletons(
    control: &Control,
    model: &Model,
    weights: &[f64],
    basis: &mut Vec<Int>,
    rownumber: &mut [Int],
    active: &mut [i32],
    interrupt: &mut bool,
) {
    let m = model.rows() as usize;
    let AI = model.ai();
    let AT = model.ait();
    let mut num_singletons: Int = 0;

    for i in 0..m {
        if rownumber[i] >= 0 {
            continue;
        }
        let mut rowmax = 0.0;
        let mut max_singleton = 0.0;
        let mut jsingleton: Int = -1;
        for p in AT.begin(i as Int)..AT.end(i as Int) {
            let j = AT.index(p);
            if active[j as usize] == 0 {
                continue;
            }
            let a = AT.value(p).abs() * weights[j as usize];
            rowmax = max(rowmax, a);
            if a > max_singleton && AI.end(j) == AI.begin(j) + 1 {
                max_singleton = a;
                jsingleton = j;
            }
        }
        if max_singleton > 0.0 && max_singleton >= 0.5 * rowmax {
            rownumber[i] = basis.len() as Int;
            basis.push(jsingleton);
            active[jsingleton as usize] = 0;
            num_singletons += 1;
        }
        *interrupt = control.interrupt_check(-1) != 0;
        if *interrupt {
            return;
        }
    }
    control.debug(1, &format!("{}{}\n", textline("Number of singletons in starting basis:"), num_singletons));
}

fn process_remaining(
    control: &Control,
    model: &Model,
    weights: &[f64],
    basis: &mut Vec<Int>,
    rownumber: &mut [Int],
    active: &mut [i32],
    interrupt: &mut bool,
) {
    let m = model.rows() as usize;
    let n = model.cols() as usize;
    let AI = model.ai();
    let colperm = sortperm((n + m) as Int, Some(weights), true);

    let mut jmatch = vec![-1 as Int; m];
    for i in 0..m {
        if rownumber[i] >= 0 {
            jmatch[i] = -2;
        }
    }
    let mut marked = vec![-1 as Int; n + m];
    let Ap = &AI.colptr_;
    let Ai = &AI.rowidx_;
    let mut cheap: Vec<Int> = Ap[..n + m].to_vec();
    let mut work = vec![0 as Int; m];
    let mut work2 = vec![0 as Int; m + 1];
    let mut work3 = vec![0 as Int; m + 1];
    let mut num_matched: Int = 0;
    let mut num_failed: Int = 0;

    for &j in &colperm {
        if active[j as usize] == 0 {
            continue;
        }
        if weights[j as usize] == 0.0 {
            break;
        }
        let matched =
            augmenting_path(j, Ap, Ai, &mut jmatch, &mut cheap, &mut marked, &mut work, &mut work2, &mut work3);
        if matched {
            basis.push(j);
            num_matched += 1;
        } else {
            num_failed += 1;
        }
        if num_failed >= 10 * (m as Int - basis.len() as Int) {
            break;
        }
        *interrupt = control.interrupt_check(-1) != 0;
        if *interrupt {
            return;
        }
    }
    for i in 0..m {
        if jmatch[i] >= 0 {
            debug_assert!(rownumber[i] < 0);
            rownumber[i] = m as Int;
        }
    }
    control.debug(
        1,
        &format!(
            "{}{}\n{}{}\n",
            textline("Number of other columns matched:"),
            num_matched,
            textline("Number of other columns failed:"),
            num_failed
        ),
    );
}

/// `GuessBasis(control, model, colweights, interrupt)`: m column indices
/// for a starting basis, chosen by the column weights.
pub fn guess_basis(control: &Control, model: &Model, colweights: &[f64], interrupt: &mut bool) -> Vec<Int> {
    let m = model.rows() as usize;
    let n = model.cols() as usize;
    let mut basis: Vec<Int> = vec![];
    let mut rownumber = vec![-1 as Int; m];
    let mut active = vec![1i32; n + m];

    process_free_columns(control, model, colweights, &mut basis, &mut rownumber, &mut active, interrupt);
    if *interrupt {
        return basis;
    }
    process_singletons(control, model, colweights, &mut basis, &mut rownumber, &mut active, interrupt);
    if *interrupt {
        return basis;
    }
    process_remaining(control, model, colweights, &mut basis, &mut rownumber, &mut active, interrupt);
    if *interrupt {
        return basis;
    }
    for i in 0..m {
        if rownumber[i] < 0 {
            basis.push((n + i) as Int);
        }
    }
    debug_assert!(basis.len() == m);
    basis
}

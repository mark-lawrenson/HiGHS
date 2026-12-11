//! Port of `highs/ipm/basiclu/lu_solve_symbolic.c`.

use super::lu_def::*;
use super::lu_dfs::lu_dfs;

/// The nonzero pattern of the solution of a triangular system, in topological
/// order in ilhs[top..m-1]. Return top.
pub fn lu_solve_symbolic(
    m: lu_int,
    begin: P<lu_int>,
    end: P<lu_int>,
    index: P<lu_int>,
    nrhs: lu_int,
    irhs: P<lu_int>,
    ilhs: P<lu_int>,
    pstack: P<lu_int>,
    marked: P<lu_int>,
    M: lu_int,
) -> lu_int {
    let mut top = m;
    for n in 0..nrhs {
        let i = irhs[n];
        if marked[i] != M {
            top = lu_dfs(i, begin, end, index, top, ilhs, pstack, marked, M);
        }
    }
    top
}

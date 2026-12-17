//! Port of `highs/ipm/basiclu/lu_solve_symbolic.c`.

use super::lu_def::*;
use super::lu_dfs::lu_dfs;

/// The nonzero pattern of the solution of a triangular system, in topological
/// order in ilhs[top..m-1]. Return top.
pub fn lu_solve_symbolic(
    m: lu_int,
    begin: View<'_, lu_int>,
    end: View<'_, lu_int>,
    index: View<'_, lu_int>,
    nrhs: lu_int,
    irhs: View<'_, lu_int>,
    ilhs: View<'_, lu_int>,
    pstack: View<'_, lu_int>,
    marked: View<'_, lu_int>,
    M: lu_int,
) -> lu_int {
    let mut top = m;
    for n in 0..nrhs {
        let i = irhs.get(n);
        if marked.get(i) != M {
            top = lu_dfs(i, begin, end, index, top, ilhs, pstack, marked, M);
        }
    }
    top
}

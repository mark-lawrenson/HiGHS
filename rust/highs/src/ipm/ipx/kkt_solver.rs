//! Port of `highs/ipm/ipx/kkt_solver.cc`, `highs/ipm/ipx/kkt_solver.h`.

use super::{ipx_internal::*, iterate::Iterate, timer::Timer};
pub trait KKTSolver {
    fn factorize(&mut self, pt: Option<&mut Iterate>, info: &mut Info) {
        let timer = Timer::default();
        self._factorize(pt, info);
        info.time_kkt_factorize += timer.elapsed();
    }
    fn solve(
        &mut self,
        a: &[f64],
        b: &[f64],
        tol: f64,
        x: &mut [f64],
        y: &mut [f64],
        info: &mut Info,
    ) {
        let timer = Timer::default();
        self._solve(a, b, tol, x, y, info);
        info.time_kkt_solve += timer.elapsed();
    }
    fn _factorize(&mut self, pt: Option<&mut Iterate>, info: &mut Info);
    fn _solve(
        &mut self,
        a: &[f64],
        b: &[f64],
        tol: f64,
        x: &mut [f64],
        y: &mut [f64],
        info: &mut Info,
    );
}

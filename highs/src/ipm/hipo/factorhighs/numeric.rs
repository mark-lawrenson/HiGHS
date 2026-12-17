//! Port of `highs/ipm/hipo/factorhighs/Numeric.cpp`, `Numeric.h`.
//!
//! The C++ keeps pointers to the solver's columns, data and options; here
//! FHsolver passes them to each call (NumCtx), so that moving the solver
//! cannot leave Numeric pointing at old fields. The KKT matrix and its
//! factorisation share the immutable symbolic analysis.
use super::factor_highs_options::FHoptions;
use super::return_values::*;
use super::solve_handler::{SolveCtx, SolveHandler};
use super::symbolic::Symbolic;
use crate::ipm::hipo::auxiliary::int_config::Int;

#[derive(Default)]
pub struct Numeric {
    pub S_: Option<std::sync::Arc<Symbolic>>,
    pub swaps_: Vec<Vec<Int>>,
    pub any_swaps_: Vec<Vec<u8>>,
    pub pivot_2x2_: Vec<Vec<f64>>,
    pub SH_: Option<SolveHandler>,
    pub total_reg_: Vec<f64>,
}

impl Numeric {
    fn s(&self) -> &Symbolic {
        self.S_.as_deref().unwrap()
    }

    fn ctx<'a>(&'a self, sn_columns: &'a [Vec<f64>], options: &'a FHoptions) -> SolveCtx<'a> {
        SolveCtx {
            S: self.s(),
            sn_columns,
            swaps: &self.swaps_,
            any_swaps: &self.any_swaps_,
            pivot_2x2: &self.pivot_2x2_,
            options,
        }
    }

    fn compute_any_swaps(&mut self, options: &FHoptions) {
        let S = self.s();
        let nsn = S.sn() as usize;
        let nb = options.nb;
        let mut any = vec![Vec::new(); nsn];
        for sn in 0..nsn {
            let sn_size = S.sn_start_at(sn as Int + 1) - S.sn_start_at(sn as Int);
            let n_blocks = (sn_size - 1) / nb + 1;
            any[sn] = vec![0u8; n_blocks as usize];
            for j in 0..n_blocks {
                let jb = nb.min(sn_size - nb * j);
                for i in 0..jb {
                    if self.swaps_[sn][(nb * j + i) as usize] != i {
                        any[sn][j as usize] = 1;
                        break;
                    }
                }
            }
        }
        self.any_swaps_ = any;
    }

    pub fn prepare(&mut self, options: &FHoptions) -> Int {
        if self.S_.is_none() {
            return kRetInvalidPointer;
        }
        self.SH_ = Some(SolveHandler::new(self.s()));
        if options.pivoting {
            self.compute_any_swaps(options);
        }
        kRetOk
    }

    fn solve_one(
        &self,
        x: &mut [f64],
        cols: &[Vec<f64>],
        o: &FHoptions,
        f: u8,
        b: u8,
        d: u8,
        perm_in: bool,
        perm_out: bool,
    ) -> Int {
        let Some(sh) = &self.SH_ else { return kRetGeneric };
        let S = self.s();
        let c = self.ctx(cols, o);
        if perm_in {
            permute_vector_inverse_iperm(x, S.iperm());
        }
        if f != 0 {
            sh.forward_solve(&c, x);
        }
        if d != 0 {
            sh.diag_solve(&c, x);
        }
        if b != 0 {
            sh.backward_solve(&c, x);
        }
        if perm_out {
            crate::ipm::hipo::auxiliary::auxiliary::permute_vector(x, S.iperm());
        }
        kRetOk
    }

    fn multiple(&self, x: &mut [f64], k: Int, f: impl Fn(&mut [f64]) -> Int) -> Int {
        let Some(s) = &self.S_ else { return kRetGeneric };
        let n = s.size() as usize;
        if k < 0 || x.len() < n * k as usize {
            return kRetInvalidInput;
        }
        for i in 0..k as usize {
            let status = f(&mut x[i * n..(i + 1) * n]);
            if status != 0 {
                return status;
            }
        }
        kRetOk
    }

    pub fn solve(&self, x: &mut [f64], k: Int, cols: &[Vec<f64>], o: &FHoptions) -> Int {
        self.multiple(x, k, |p| self.solve_one(p, cols, o, 1, 1, 1, true, true))
    }
    pub fn forward_solve(&self, x: &mut [f64], k: Int, cols: &[Vec<f64>], o: &FHoptions) -> Int {
        self.multiple(x, k, |p| self.solve_one(p, cols, o, 1, 0, 0, true, false))
    }
    pub fn diag_solve(&self, x: &mut [f64], k: Int, cols: &[Vec<f64>], o: &FHoptions) -> Int {
        self.multiple(x, k, |p| self.solve_one(p, cols, o, 0, 0, 1, false, false))
    }
    pub fn backward_solve(&self, x: &mut [f64], k: Int, cols: &[Vec<f64>], o: &FHoptions) -> Int {
        self.multiple(x, k, |p| self.solve_one(p, cols, o, 0, 1, 0, false, true))
    }

    pub fn get_reg(&self, reg: &mut [f64]) {
        reg[..self.total_reg_.len()].copy_from_slice(&self.total_reg_);
    }

    pub fn inertia(&self, pos: &mut Int, neg: &mut Int, zero: &mut Int, tol: f64, cols: &[Vec<f64>], o: &FHoptions) {
        if let Some(sh) = &self.SH_ {
            sh.inertia(&self.ctx(cols, o), pos, neg, zero, tol);
        }
    }
}

/// permuteVectorInverse(x, iperm): x[iperm[i]] = old x[i]
fn permute_vector_inverse_iperm(v: &mut [f64], iperm: &[Int]) {
    crate::ipm::hipo::auxiliary::auxiliary::permute_vector_inverse(v, iperm);
}

//! Port of `highs/ipm/basiclu/basiclu_factorize.c`.

use super::basiclu::*;
use super::lu_build_factors::lu_build_factors;
use super::lu_condest::lu_condest;
use super::lu_def::*;
use super::lu_factorize_bump::lu_factorize_bump;
use super::lu_internal::*;
use super::lu_residual_test::lu_residual_test;
use super::lu_setup_bump::lu_setup_bump;
use super::lu_singletons::lu_singletons;

pub fn basiclu_factorize(
    istore: View<'_, lu_int>,
    xstore: View<'_, f64>,
    Li: View<'_, lu_int>,
    Lx: View<'_, f64>,
    Ui: View<'_, lu_int>,
    Ux: View<'_, f64>,
    Wi: View<'_, lu_int>,
    Wx: View<'_, f64>,
    Bbegin: View<'_, lu_int>,
    Bend: View<'_, lu_int>,
    Bi: View<'_, lu_int>,
    Bx: View<'_, f64>,
    c0ntinue: lu_int,
) -> lu_int {
    let mut this = lu::default();
    let mut status = lu_load(&mut this, istore, xstore, Li, Lx, Ui, Ux, Wi, Wx);
    if status != BASICLU_OK {
        return status;
    }
    if Li.is_missing()
        || Lx.is_missing()
        || Ui.is_missing()
        || Ux.is_missing()
        || Wi.is_missing()
        || Wx.is_missing()
        || Bbegin.is_missing()
        || Bend.is_missing()
        || Bi.is_missing()
        || Bx.is_missing()
    {
        status = BASICLU_ERROR_argument_missing;
        return lu_save(&this, istore, xstore, status);
    }
    if c0ntinue == 0 {
        lu_reset(&mut this);
        this.task = SINGLETONS;
    }

    // continue factorization: the C jumps into the sequence of stages
    let start = this.task;
    if !(start == SINGLETONS || start == SETUP_BUMP || start == FACTORIZE_BUMP || start == BUILD_FACTORS) {
        status = BASICLU_ERROR_invalid_call;
        return lu_save(&this, istore, xstore, status);
    }

    'return_to_caller: {
        if start <= SINGLETONS {
            this.task = SINGLETONS;
            status = lu_singletons(&mut this, Bbegin, Bend, Bi, Bx);
            if status != BASICLU_OK {
                break 'return_to_caller;
            }
        }
        if start <= SETUP_BUMP {
            this.task = SETUP_BUMP;
            status = lu_setup_bump(&mut this, Bbegin, Bend, Bi, Bx);
            if status != BASICLU_OK {
                break 'return_to_caller;
            }
        }
        if start <= FACTORIZE_BUMP {
            this.task = FACTORIZE_BUMP;
            status = lu_factorize_bump(&mut this);
            if status != BASICLU_OK {
                break 'return_to_caller;
            }
        }
        this.task = BUILD_FACTORS;
        status = lu_build_factors(&mut this);
        if status != BASICLU_OK {
            break 'return_to_caller;
        }

        // factorization successfully finished
        this.task = NO_TASK;
        this.nupdate = 0; // make factorization valid
        this.ftran_for_update = -1;
        this.btran_for_update = -1;
        this.nfactorize += 1;

        let (mut normL, mut normestLinv) = (0.0, 0.0);
        this.condestL = lu_condest(
            this.m, this.Lbegin, this.Lindex, this.Lvalue, View::Missing, this.p, 0, this.work1,
            Some(&mut normL), Some(&mut normestLinv),
        );
        this.normL = normL;
        this.normestLinv = normestLinv;
        let (mut normU, mut normestUinv) = (0.0, 0.0);
        this.condestU = lu_condest(
            this.m, this.Ubegin, this.Uindex, this.Uvalue, this.row_pivot, this.p, 1, this.work1,
            Some(&mut normU), Some(&mut normestUinv),
        );
        this.normU = normU;
        this.normestUinv = normestUinv;

        // measure numerical stability of the factorization
        lu_residual_test(&mut this, Bbegin, Bend, Bi, Bx);

        // Factor_cost is a deterministic approximation of the time for
        // factorization; update_cost_denom compares it with solves/updates.
        let factor_cost = 0.04 * this.m as f64
            + 0.07 * this.matrix_nz as f64
            + 0.20 * this.bump_nz as f64
            + 0.20 * this.nsearch_pivot as f64
            + 0.008 * this.factor_flops as f64;
        this.update_cost_denom = factor_cost * 250.0;

        if this.rank < this.m {
            status = BASICLU_WARNING_singular_matrix;
        }
    }
    lu_save(&this, istore, xstore, status)
}

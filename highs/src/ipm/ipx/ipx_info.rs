//! Port of `highs/ipm/ipx/ipx_info.h`.

use super::ipx_config::ipxint;

/// Zero-initialized, as `ipx::Info` memsets it.
#[derive(Debug, Default, Clone, Copy)]
pub struct ipx_info {    pub status: ipxint,
    pub status_ipm: ipxint,
    pub status_crossover: ipxint,
    pub errflag: ipxint,

    // dimension of LP model as given by user
    pub num_var: ipxint,
    pub num_constr: ipxint,
    pub num_entries: ipxint,

    // dimension of constraint matrix in solver (including slack columns)
    pub num_rows_solver: ipxint,
    pub num_cols_solver: ipxint,
    pub num_entries_solver: ipxint,
    /// dualized model?
    pub dualized: ipxint,
    /// # columns classified "dense"
    pub dense_cols: ipxint,
    /// centring steps tried?
    pub centring_tried: ipxint,
    /// centring steps successful?
    pub centring_success: ipxint,

    // reductions in IPM
    /// # dependent rows (to eq constr) removed
    pub dependent_rows: ipxint,
    /// # dependent cols (to free vars) removed
    pub dependent_cols: ipxint,
    /// dependent rows inconsistent?
    pub rows_inconsistent: ipxint,
    /// dependent cols inconsistent?
    pub cols_inconsistent: ipxint,
    /// # primal variables dropped to bound
    pub primal_dropped: ipxint,
    /// # dual variables dropped to zero
    pub dual_dropped: ipxint,

    // interior solution
    /// max violation A*x+s=rhs, x-xl=lb, x+xu=ub
    pub abs_presidual: f64,
    /// max violation A'y+zl-zu=obj
    pub abs_dresidual: f64,
    /// relative primal residual
    pub rel_presidual: f64,
    /// relative dual residual
    pub rel_dresidual: f64,
    /// primal objective
    pub pobjval: f64,
    /// dual objective
    pub dobjval: f64,
    /// relative gap between primal and dual obj
    pub rel_objgap: f64,
    /// zl'xl + zu'xu + y'slack
    pub complementarity: f64,
    /// infnorm(x)
    pub normx: f64,
    /// infnorm(y)
    pub normy: f64,
    /// infnorm(zl,zu)
    pub normz: f64,

    // basic solution
    /// (primal) objective
    pub objval: f64,
    /// max violation of lb <= x <= ub
    pub primal_infeas: f64,
    /// max violation of sign condition on (y,z)
    pub dual_infeas: f64,

    // operation counts
    /// # interior point iterations
    pub iter: ipxint,
    /// # linear solver iterations before switch
    pub kktiter1: ipxint,
    /// # linear solver iterations after switch
    pub kktiter2: ipxint,
    /// # basis repairs after crash, < 0 discarded
    pub basis_repairs: ipxint,
    /// # basis updates for starting basis
    pub updates_start: ipxint,
    /// # basis updates in IPM
    pub updates_ipm: ipxint,
    /// # basis updates in crossover
    pub updates_crossover: ipxint,

    // major computation times
    /// total runtime (wallclock)
    pub time_total: f64,
    /// IPM before switch
    pub time_ipm1: f64,
    /// IPM after switch (without starting basis)
    pub time_ipm2: f64,
    /// constructing starting basis
    pub time_starting_basis: f64,
    /// crossover
    pub time_crossover: f64,

    // profiling linear solver
    /// factorize/build precond for KKT matrix
    pub time_kkt_factorize: f64,
    /// linear system solves with KKT matrix
    pub time_kkt_solve: f64,
    /// algorithm "maxvolume"
    pub time_maxvol: f64,
    /// CR method with diag precond
    pub time_cr1: f64,
    /// ... matrix-vector products with AA'
    pub time_cr1_AAt: f64,
    /// ... preconditioner (diag+dense col)
    pub time_cr1_pre: f64,
    /// CR method with basis precond
    pub time_cr2: f64,
    /// ... matrix-vector products with NN'
    pub time_cr2_NNt: f64,
    /// ... solves with B
    pub time_cr2_B: f64,
    /// ... solves with B'
    pub time_cr2_Bt: f64,

    // profiling basis factorization
    /// fraction of FTRAN solutions sparse
    pub ftran_sparse: f64,
    /// fraction of BTRAN solutions sparse
    pub btran_sparse: f64,
    /// all FTRAN operations
    pub time_ftran: f64,
    /// all BTRAN operations
    pub time_btran: f64,
    /// LU factorizations
    pub time_lu_invert: f64,
    /// LU updates
    pub time_lu_update: f64,
    /// geom. mean of LU fill factors
    pub mean_fill: f64,
    /// max LU fill factor
    pub max_fill: f64,
    /// computing row/column counts of inverse(B)
    pub time_symb_invert: f64,

    // analysis of algorithm maxvolume
    /// # basis updates
    pub maxvol_updates: ipxint,
    /// # columns computed but basis not updated
    pub maxvol_skipped: ipxint,
    /// # passes over tableau matrix
    pub maxvol_passes: ipxint,
    /// nnz in tbl matrix computed
    pub tbl_nnz: ipxint,
    /// max entry in tbl matrix computed
    pub tbl_max: f64,
    /// Frobnorm^2 of tbl matrix computed
    pub frobnorm_squared: f64,
    /// max eigenval of transformed normal matrix
    pub lambdamax: f64,
    /// base-2 log of volume(new)/volume(old)
    pub volume_increase: f64,
}

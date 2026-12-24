#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"
#include "ipm/ipx/ipx_status.h"
#include "ipm/ipx/lp_solver.h"
#include "lp_data/HConst.h"
#include "lp_data/HighsCallback.h"
#include "lp_data/HighsLp.h"
#include "lp_data/HighsStatus.h"
#include "parallel/HighsParallel.h"

// Example for using IPX from its C++ interface. The program solves the Netlib
// problem afiro.

#include <cmath>
#include <iostream>

#include "ipm/ipx/lp_solver.h"

const bool dev_run = false;

using Int = ipxint;

constexpr HighsInt num_var = 12;
constexpr HighsInt num_constr = 9;
const double offset = 0;
const double obj[] = {-0.2194, 0.0, 0.0,   0.0,     0.0, 0.0,
                      0.0,     0.0, -0.32, -0.5564, 0.6, -0.48};
const double lb[num_var] = {0.0};
const double ub[] = {80.0,     283.303,  283.303, 312.813, 349.187, INFINITY,
                     INFINITY, INFINITY, 57.201,  500.0,   500.501, 357.501};
// Constraint matrix in CSC format with 0-based indexing.
const HighsInt Ap[] = {0, 2, 6, 10, 14, 18, 20, 22, 24, 26, 28, 30, 32};
const HighsInt Ai[] = {0, 5, 1, 6, 7, 8, 2, 6, 7, 8, 3, 6, 7, 8, 4, 6,
                       7, 8, 1, 2, 2, 3, 2, 4, 0, 6, 0, 5, 2, 5, 5, 7};
const double Ax[] = {-1.0,      0.301,   1.0,   -1.0, 0.301, 1.06,    1.0,
                     -1.0,      0.313,   1.06,  1.0,  -1.0,  0.313,   0.96,
                     1.0,       -1.0,    0.326, 0.86, -1.0,  0.99078, 1.00922,
                     -1.0,      1.01802, -1.0,  1.4,  1.0,   0.109,   -1.0,
                     -0.419111, 1.0,     1.4,   -1.0};
const double rhs[] = {0.0, 80.0, 0.0, 0.0, 0.0, 0.0, 0.0, 44.0, 300.0};
const char constr_type[] = {'<', '<', '=', '<', '<', '=', '<', '<', '<'};

TEST_CASE("test-ipx", "[highs_ipx]") {
  ipx::LpSolver lps;
  ipx::Parameters parameters;
  if (!dev_run) parameters.display = 0;
  parameters.highs_logging = false;
  parameters.timeless_log = false;
  parameters.time_limit = kHighsInf;
  lps.SetParameters(parameters);

  // Solve the LP.
  Int load_status = lps.LoadModel(num_var, offset, obj, lb, ub, num_constr, Ap,
                                  Ai, Ax, rhs, constr_type);
  REQUIRE(load_status == 0);

  highs::parallel::initialize_scheduler();

  // set empty callback to avoid issues
  HighsCallback callback(nullptr);
  lps.SetCallback(&callback);

  Int status = lps.Solve();
  bool is_solved = status == IPX_STATUS_solved;
  REQUIRE(is_solved);

  // Get solver and solution information.
  ipx::Info info = lps.GetInfo();

  // Get the interior solution (available if IPM was started).
  double x[num_var], xl[num_var], xu[num_var], slack[num_constr];
  double y[num_constr], zl[num_var], zu[num_var];
  lps.GetInteriorSolution(x, xl, xu, slack, y, zl, zu);

  REQUIRE(fabs(x[11] - 339.9) < 1.0);
  REQUIRE(fabs(xl[11] - 339.94) < 1.0);
  REQUIRE(fabs(xu[11] - 17.55) < 1.0);
  REQUIRE(fabs(slack[8] - 234.76) < 1.0);
  REQUIRE(fabs(y[8]) < 1.0);
  REQUIRE(fabs(zl[11]) < 1.0);
  REQUIRE(fabs(zu[11]) < 1.0);

  // Get the basic solution (available if crossover terminated without error).
  double ipx_col_value[num_var], ipx_row_value[num_constr];
  double ipx_row_dual[num_constr], ipx_col_dual[num_var];
  Int ipx_row_status[num_constr], ipx_col_status[num_var];
  lps.GetBasicSolution(ipx_col_value, ipx_row_value, ipx_row_dual, ipx_col_dual,
                       ipx_row_status, ipx_col_status);
  REQUIRE(fabs(ipx_col_value[11] - 339.9) < 1);

  (void)(info);  // surpress unused variable.

  // hack to reset scheduler
  Highs h;
  h.resetThreadScheduler(true);
}

TEST_CASE("test-ipx-no-progress", "[highs_ipx]") {
  // HiPO handed IPX this point of an LP with the optimum 78.75. The duals are
  // so large that rounding keeps the dual residual at 0.0078, whatever step IPX
  // takes. Every few iterations the dual step has a medium length, and that
  // made IPX count its bad iterations from zero again, until the time limit
  const double obj[] = {18, -19, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  const double lb[] = {-INFINITY, -3,   6.375, -16,  205.5, 0,
                       0.1796875, -415, -0.25, -204, -187,  -20};
  const double ub[] = {12,        7,    8.875, 32,   209.5, 32,
                       0.1953125, -391, 0.625, -176, -177,  8};
  const Int Ap[] = {0, 12, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36};
  const Int Ai[] = {1,  3,  6, 7,  9,  13, 15, 16, 20, 21, 22, 23,
                    0,  1,  6, 10, 12, 13, 14, 15, 16, 18, 19, 20,
                    21, 23, 3, 4,  6,  8,  10, 13, 17, 19, 22, 24};
  const double Ax[] = {0.09375, 1,     36,  -32, 2,    -40,      320, -128,
                       -0.75,   0.125, -24, -10, -0.5, 0.078125, -20, 0.0625,
                       -3.5,    -40,   -64, 128, 48,   12,       -64, -2,
                       0.0625,  6,     -1,  -1,  -1,   -1,       -1,  -1,
                       -1,      -1,    -1,  -1};
  const double rhs[] = {-1.625,   0.92578125, 0,      0, 0,  0.0625, 0,
                        -236,     0,          14.75,  0, -1, -10.5,  0,
                        -224,     2872,       -800,   0, 36, 0,      -12.03125,
                        1.078125, 0,          -57.75, 0};
  const char constr_type[] = ">====<=====>==><====>>=>=";
  // Every digit counts: rounded to 12 digits the point is no trouble
  const double x[] = {7.3749999999999947,
                      2.9999999999999991,
                      7.375,
                      -4.2476376316544277e-20,
                      205.5,
                      2.0651962762200396e-18,
                      0.1875,
                      -415,
                      -4.3079182709271832e-20,
                      -192,
                      -177,
                      1.160881822910274e-20};
  const double xl[] = {INFINITY,
                       5.9999999999999991,
                       0.99999999999999989,
                       16,
                       2.0578264155224661e-16,
                       2.0651962762200396e-18,
                       0.0078124999999999905,
                       6.5548794888321307e-16,
                       0.25,
                       11.999999999999996,
                       9.9999999999999911,
                       20};
  const double xu[] = {4.6250000000000053,
                       4.0000000000000009,
                       1.5000000000000002,
                       32,
                       4,
                       32,
                       0.0078125000000000104,
                       24,
                       0.625,
                       16.000000000000004,
                       8.7032720538225986e-15,
                       8};
  const double slack[] = {-0.12499999999999997,
                          0,
                          0,
                          0,
                          0,
                          0.0625,
                          0,
                          0,
                          0,
                          0,
                          0,
                          -1,
                          0,
                          0,
                          -32.000000000000007,
                          128.00000000000009,
                          0,
                          0,
                          0,
                          0,
                          -0.50000000000000122,
                          -0.03125000000000009,
                          0,
                          -2.0000000000000018,
                          0};
  const double y[] = {
      7.2078857385410556e-08,  2000907195.816519,       0,
      3.0032857244321465e-09,  2.8155803665907992e-10,  0,
      43783368.277849682,      9941729.7162068635,      4362712288.8183279,
      -155954432.71265349,     -1.5359072373388857e-16, 0,
      -172411358.80973783,     13745267.450317465,      2.8155803666173021e-10,
      -7.0389509160985629e-11, 4756068.8183573978,      2.1623657215394637e-08,
      36452175.898440748,      1.8770535778511883e-10,  1.8019714346840954e-08,
      2.8831542951996157e-07,  -1035226.3956660493,     4.5049285861928071e-09,
      -6.7573928798181034e-10};
  const double zl[] = {0,
                       1.5016428621852095e-09,
                       9.009857173138203e-09,
                       5.6311607331817308e-10,
                       43783368.277849682,
                       4362712288.8183279,
                       1.1532617180788569e-06,
                       13745267.450317465,
                       3.6039428692343172e-08,
                       7.508214310988119e-10,
                       9.0098571728154306e-10,
                       4.5049285865454243e-10};
  const double zu[] = {
      1.9480772266173653e-09, 2.2524642932650955e-09, 6.0065714487061095e-09,
      2.8155803665908985e-10, 2.2524642932616015e-09, 2.8155803665908985e-10,
      1.1532617182324477e-06, 3.7541071554488623e-10, 1.4415771476948534e-08,
      5.631160733137063e-10,  1035226.3956660503,     1.1262321466363594e-09};

  ipx::LpSolver lps;
  ipx::Parameters parameters;
  if (!dev_run) parameters.display = 0;
  parameters.highs_logging = false;
  parameters.time_limit = kHighsInf;
  parameters.dualize = 0;
  parameters.ipm_feasibility_tol = 1e-7;
  parameters.ipm_maxiter = 1000;
  parameters.run_crossover = 0;
  parameters.start_crossover_tol = -1;
  lps.SetParameters(parameters);
  REQUIRE(lps.LoadModel(12, 3, obj, lb, ub, 25, Ap, Ai, Ax, rhs, constr_type) ==
          0);
  REQUIRE(lps.LoadIPMStartingPoint(x, xl, xu, slack, y, zl, zu) == 0);

  highs::parallel::initialize_scheduler();
  HighsCallback callback(nullptr);
  lps.SetCallback(&callback);
  lps.Solve();
  // Where the arithmetic differs IPX may do better than to give up
  const Int status = lps.GetInfo().status_ipm;
  REQUIRE(status != IPX_STATUS_iter_limit);
  REQUIRE(status != IPX_STATUS_primal_infeas);
  REQUIRE(status != IPX_STATUS_dual_infeas);

  Highs h;
  h.resetThreadScheduler(true);
}

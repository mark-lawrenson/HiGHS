#include <cmath>
#include <iostream>
#include <vector>

#include "HCheckConfig.h"
#include "HConfig.h"
#include "Highs.h"
#include "HighsExternalApi.h"
#include "catch.hpp"
#include "io/Filereader.h"
#include "lp_data/HighsSolution.h"
#include "ipm/hipo/factorhighs/DenseFact.h"
#include "ipm/hipo/factorhighs/FactorHighs.h"
#include "ipm/hipo/factorhighs/FactorHighs_c_api.h"
#include "ipm/hipo/factorhighs/ReturnValues.h"
#include "ipm/hipo/ipm/Iterate.h"
#include "ipm/hipo/ipm/LinearSolver.h"
#include "ipm/hipo/ipm/Model.h"
#include "ipm/hipo/ipm/Solver.h"
#include "ipm/hipo/ipm/Status.h"
#include "lp_data/HighsCallback.h"
#include "parallel/HighsParallel.h"
#include "util/stringutil.h"

const bool dev_run = false;

void runHipoTest(
    Highs& highs, const std::string& model, const double expected_obj,
    const HighsModelStatus& expected_model_status = HighsModelStatus::kOptimal,
    const std::string& presolve = kHighsOnString) {
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("timeless_log", kHighsOnString);
  highs.setOptionValue("presolve", presolve);

  std::string filename = std::string(HIGHS_DIR) + "/check/instances/" + model;
  highs.readModel(filename);

  HighsStatus status = highs.run();
  REQUIRE(status == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == expected_model_status);

  if (expected_model_status == HighsModelStatus::kOptimal) {
    const double actual_obj = highs.getObjectiveValue();
    REQUIRE(std::abs(actual_obj - expected_obj) / std::abs(expected_obj) <
            1e-4);
  }
}

TEST_CASE("test-hipo-afiro", "[highs_hipo]") {
  Highs highs;
  runHipoTest(highs, "afiro.mps", -464.753);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-deterministic", "[highs_hipo]") {
  // Test that hipo finds the exact same solution if run twice

  std::string model = "80bau3b.mps";
  const double expected_obj = 9.8722e5;

  HighsInt iter_1, iter_2;
  HighsSolution solution_1, solution_2;

  Highs highs;
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);

  runHipoTest(highs, model, expected_obj);
  solution_1 = highs.getSolution();
  iter_1 = highs.getInfo().ipm_iteration_count;

  runHipoTest(highs, model, expected_obj);
  solution_2 = highs.getSolution();
  iter_2 = highs.getInfo().ipm_iteration_count;

  REQUIRE(iter_1 == iter_2);
  REQUIRE(solution_1.value_valid == solution_2.value_valid);
  REQUIRE(solution_1.dual_valid == solution_2.dual_valid);
  REQUIRE(solution_1.col_value == solution_2.col_value);
  REQUIRE(solution_1.row_value == solution_2.row_value);
  REQUIRE(solution_1.col_dual == solution_2.col_dual);
  REQUIRE(solution_1.row_dual == solution_2.row_dual);
}

TEST_CASE("test-hipo-options", "[highs_hipo]") {
  // test all combinations of options for hipo

  std::string model = "adlittle.mps";
  const double expected_obj = 2.2549e5;
  Highs highs;

  std::vector<std::string> orders = {kHighsChooseString, kHipoMetisString,
                                     kHipoAmdString, kHipoRcmString};
  std::vector<std::string> systems = {kHighsChooseString, kHipoNormalEqString,
                                      kHipoAugmentedString};
  std::vector<std::string> parallels = {kHighsOnString, kHighsOffString,
                                        kHighsChooseString};
  std::vector<std::string> partypes = {kHipoTreeString, kHipoNodeString,
                                       kHipoBothString};

  for (auto& order : orders) {
    highs.setOptionValue(kHipoOrderingString, order);
    for (auto& system : systems) {
      highs.setOptionValue(kHipoSystemString, system);
      for (auto& parallel : parallels) {
        highs.setOptionValue(kParallelString, parallel);
        for (auto& partype : partypes) {
          highs.setOptionValue(kHipoParallelString, partype);
          runHipoTest(highs, model, expected_obj);
        }
      }
    }
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-qp", "[highs_hipo]") {
  Highs highs;
  runHipoTest(highs, "qptestnw.lp", -6.4500);
  runHipoTest(highs, "qjh.lp", -5.2500);
  runHipoTest(highs, "primal1.mps", -3.501296e-2);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-infeas", "[highs_hipo]") {
  const HighsModelStatus expected_status = HighsModelStatus::kInfeasible;
  Highs highs;
  runHipoTest(highs, "bgetam.mps", 0, expected_status, "off");
  runHipoTest(highs, "forest6.mps", 0, expected_status, "off");
  runHipoTest(highs, "klein1.mps", 0, expected_status, "off");
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-empty-row-infeas", "[highs_hipo]") {
  // HiPO removes rows without entries, including those left empty once fixed
  // columns are removed. A removed row must still hold as 0 vs its bounds.
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("presolve", kHighsOffString);

  // 0 >= 2^-12, next to a row that is fine
  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 2;
  lp.col_cost_ = {-1};
  lp.col_lower_ = {0};
  lp.col_upper_ = {3};
  lp.row_lower_ = {0.000244140625, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 23.5};
  lp.a_matrix_.start_ = {0, 1};
  lp.a_matrix_.index_ = {1};
  lp.a_matrix_.value_ = {9};
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);

  // 9 * y <= -10 with y fixed at -1, so the row is empty once y is removed
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {2, 5};
  lp.col_lower_ = {-3, -1};
  lp.col_upper_ = {5, -1};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {-10};
  lp.a_matrix_.start_ = {0, 0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {9};
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);

  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-no-rows-left", "[highs_hipo]") {
  // Once y is removed as fixed, the row 9 * y <= -8 is empty and holds, so
  // HiPO solves a model without rows. The multifrontal factorisation used to
  // crash on its empty normal equations.
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("hipo_factor", kHipoFactorMultifrontal);

  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {2, 5};
  lp.col_lower_ = {-3, -1};
  lp.col_upper_ = {5, -1};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {-8};
  lp.a_matrix_.start_ = {0, 0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {9};
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(highs.getObjectiveValue() + 11) < 1e-6);

  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-unknown-point-feasibility", "[highs_hipo]") {
  // When HiPO stops without a conclusion, the KKT check labels its point.
  // Here x0 + x1 >= 1 is violated by 1e-5, which a relative measure scaled
  // by the bound 1e4 of x1 hides. Only a claim of optimality may keep such
  // a point; an unknown one is not primal feasible.
  HighsOptions options;
  options.output_flag = dev_run;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1e4, 1e4};
  lp.row_lower_ = {1};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  lp.a_matrix_.num_col_ = 2;
  lp.a_matrix_.num_row_ = 1;
  HighsSolution solution;
  solution.col_value = {0.99999, 0};
  solution.row_value = {0.99999};
  solution.col_dual = {0, 0};
  solution.row_dual = {1};
  solution.value_valid = true;
  solution.dual_valid = true;

  HighsInfo info;
  HighsModelStatus model_status = HighsModelStatus::kUnknown;
  lpNoBasisKktCheck(model_status, info, lp, solution, options, "");
  REQUIRE(model_status == HighsModelStatus::kUnknown);
  REQUIRE(info.primal_solution_status == kSolutionStatusInfeasible);

  // The same point within the tolerance is feasible
  solution.col_value = {1 - 1e-8, 0};
  solution.row_value = {1 - 1e-8};
  lpNoBasisKktCheck(model_status, info, lp, solution, options, "");
  REQUIRE(info.primal_solution_status == kSolutionStatusFeasible);
}

// IPX ends imprecise on this LP with a point that is primal feasible and a
// primal-dual objective gap of 15 times the tolerance. As for a claim of
// optimality, the gap may be up to 100 times the tolerance: only the primal
// tolerances are held exactly when the KKT check promotes an unknown point
TEST_CASE("test-ipx-imprecise-gap-optimal", "[highs_hipo]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kIpxString);
  highs.setOptionValue("run_crossover", kHighsOffString);
  highs.setOptionValue("presolve", kHighsOffString);
  REQUIRE(highs.readModel(std::string(HIGHS_DIR) +
                          "/check/instances/ipx-imprecise-gap.mps") ==
          HighsStatus::kOk);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(highs.getInfo().objective_function_value - 0.125) < 1e-6);
  REQUIRE(highs.getInfo().primal_solution_status == kSolutionStatusFeasible);
}

TEST_CASE("test-hipo-near-feasible-infeasible", "[highs_hipo]") {
  // An LP that misses feasibility by about 1e-5. HiPO stalls with growing
  // multipliers and residuals that eventually blow up; the multipliers
  // still certify infeasibility, which IPX alone does not find.
  Highs highs;
  highs.setOptionValue("hipo_system", kHipoNormalEqString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  runHipoTest(highs, "hipo-near-feasible-infeasible.mps", 0,
              HighsModelStatus::kInfeasible, kHighsOffString);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-diverged-dual-feasible", "[highs_hipo]") {
  // A feasible LP with optimum 374.5. After a bad direction, one step blows
  // the dual iterate up to about 1e266, where the dual objective diverges and
  // the dual residuals look small next to the iterate. That is no proof of
  // infeasibility.
  Highs highs;
  highs.setOptionValue("threads", 1);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  runHipoTest(highs, "hipo-diverged-dual-feasible.mps", 374.5,
              HighsModelStatus::kOptimal, kHighsOffString);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-small-row-feasible", "[highs_hipo]") {
  // An LP with optimum 302.5 and the row -512 z = 0. Without crossover HiPO
  // used to stop with z about 4e-8, which violates that row by 2.3e-5: the
  // KKT check divides the residual by the largest active bound, 1952. Every
  // row of the point returned as optimal must hold to the tolerance. With
  // reference BLAS HiPO hands over to IPX, whose point missed the same row by
  // 3.5e-6, since IPX also scales its tolerance by the norm of the bounds.
  Highs highs;
  highs.setOptionValue("threads", 1);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  runHipoTest(highs, "hipo-small-row-violated.mps", 302.5,
              HighsModelStatus::kOptimal, kHighsOffString);
  const HighsLp& lp = highs.getLp();
  const std::vector<double>& x = highs.getSolution().col_value;
  for (HighsInt i = 0; i < lp.num_row_; ++i) {
    double activity = 0, size = 1;
    for (HighsInt j = 0; j < lp.num_col_; ++j)
      for (HighsInt el = lp.a_matrix_.start_[j];
           el < lp.a_matrix_.start_[j + 1]; ++el)
        if (lp.a_matrix_.index_[el] == i) {
          activity += lp.a_matrix_.value_[el] * x[j];
          size = std::max(size, std::abs(lp.a_matrix_.value_[el] * x[j]));
        }
    REQUIRE(activity >= lp.row_lower_[i] - 1e-7 * size);
    REQUIRE(activity <= lp.row_upper_[i] + 1e-7 * size);
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-empty-ranged-row-infeas", "[highs_hipo]") {
  // A ranged row becomes -s = 0 with s in its range, so a ranged row without
  // entries is no empty row to HiPO. Here 2^-14 <= 0 <= 0.3126 cannot hold,
  // but next to the bound 3264 of another row the residual of the point
  // looked small, and without crossover HiPO called the LP optimal.
  Highs highs;
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("hipo_system", kHipoAugmentedString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  runHipoTest(highs, "hipo-empty-ranged-row.mps", 0,
              HighsModelStatus::kInfeasible, kHighsOffString);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-ray-stalls", "[highs_hipo]") {
  // An unbounded LP, maximised, on which HiPO and IPX both stall with the
  // primal residual stuck: their iterates move along no ray. A ray of the LP
  // is found by minimising c^T d over the directions that keep every bound,
  // and the point at which they stall is feasible.
  Highs highs;
  highs.setOptionValue("threads", 1);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  runHipoTest(highs, "hipo-ray-stalls.mps", 0, HighsModelStatus::kUnbounded,
              kHighsOffString);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-elastic-infeasible", "[highs_hipo]") {
  // An LP that misses feasibility by 3.8e-6 in one row. HiPO stalls at a
  // point that is feasible to its own measure, and the multipliers of its
  // iterate certify nothing. The row multipliers of the elastic LP, which
  // minimises the violation of the rows, are a Farkas certificate.
  Highs highs;
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("hipo_system", kHipoAugmentedString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  runHipoTest(highs, "hipo-elastic-infeasible.mps", 0,
              HighsModelStatus::kInfeasible, kHighsOffString);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-elastic-infeasible-equality", "[highs_hipo]") {
  // The LP above, with its violated ranged row written as an equality row
  // and a slack column. The violation lowers the equality row's activity,
  // so the certificate needs the elastic column that lowers it.
  Highs highs;
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("hipo_system", kHipoAugmentedString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  runHipoTest(highs, "hipo-elastic-infeasible-equality.mps", 0,
              HighsModelStatus::kInfeasible, kHighsOffString);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-raised-pivots-infeasible", "[highs_hipo]") {
  // An LP that misses feasibility by 3.8e-6 in one row. Its multipliers grow by
  // that miss divided by the row's pivot in each iteration. With the pivots of
  // the normal equations raised, they grew too slowly to certify infeasibility.
  Highs highs;
  highs.setOptionValue("threads", 1);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  runHipoTest(highs, "hipo-raised-pivots.mps", 0, HighsModelStatus::kInfeasible,
              kHighsOffString);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-presolve-offset-gap", "[highs_hipo]") {
  // Presolve removes a column of this LP and moves about 1445 into the
  // objective offset, where the optimum is 0. Relative to the objective less
  // that offset, a gap of 1e-5 looked like 7e-9.
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("hipo_system", kHipoAugmentedString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  highs.readModel(std::string(HIGHS_DIR) +
                  "/check/instances/hipo-presolve-offset-gap.mps");
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(highs.getObjectiveValue()) < 1e-6);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-ipx-diverged-feasible", "[highs_hipo]") {
  // HiPO reaches the optimum of this feasible LP, of 312.875, and gives its
  // point to IPX for crossover. On reference BLAS, IPX's dual iterate then
  // diverges and IPX called the LP primal infeasible with nothing to prove it
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue(kRunCrossoverString, kHighsOnString);
  for (const std::string system :
       {kHighsChooseString, kHipoAugmentedString, kHipoNormalEqString}) {
    highs.setOptionValue("hipo_system", system);
    highs.readModel(std::string(HIGHS_DIR) +
                    "/check/instances/hipo-ipx-diverged-feasible.mps");
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::abs(highs.getObjectiveValue() - 312.875) < 1e-6);
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-normaleq-stalls", "[highs_hipo]") {
  // Near the optimum of this LP, of 243.5, the normal equations give no
  // usable direction with any factorisation, and HiPO stopped at a point that
  // misses the primal tolerance, with nothing to promote it. The augmented
  // system finishes the solve
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  for (const std::string system : {kHighsChooseString, kHipoNormalEqString}) {
    highs.setOptionValue("hipo_system", system);
    highs.readModel(std::string(HIGHS_DIR) +
                    "/check/instances/hipo-normaleq-stalls.mps");
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::abs(highs.getObjectiveValue() - 243.5) < 1e-6);
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-broken-predictor", "[highs_hipo]") {
  // Near the optimum of this LP, of 140.25, the up-looking factorisation of the
  // normal equations gives a predictor that is finite but broken, with entries
  // up to 1e289. The right-hand side of the corrector is built from it and is
  // nan. HiPO switched the linear solver but solved that same system again, so
  // every solver failed, and it stopped with no answer. Seen on OpenBLAS
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  for (const std::string system : {kHighsChooseString, kHipoNormalEqString}) {
    highs.setOptionValue("hipo_system", system);
    highs.readModel(std::string(HIGHS_DIR) +
                    "/check/instances/hipo-broken-predictor.mps");
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::abs(highs.getObjectiveValue() - 140.25) < 1e-6);
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-invalid-pivot", "[highs_hipo]") {
  // Just past the optimum of this LP, of 283.625, HiPO stagnates on the
  // up-looking factorisation of the augmented system and switches to
  // FactorHighs, which rejects a pivot that is nan. No linear solver is left,
  // and HiPO ended with an error although its best iterate is optimal. Seen on
  // OpenBLAS
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  highs.setOptionValue("hipo_system", kHipoAugmentedString);
  highs.readModel(std::string(HIGHS_DIR) +
                  "/check/instances/hipo-invalid-pivot.mps");
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(highs.getObjectiveValue() - 283.625) < 1e-6);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-scaling-overflow", "[highs_hipo]") {
  // At the optimum of this LP, of 173.875, rounding keeps the gap above its
  // tolerance. HiPO took full steps with mu 100 times smaller in each, past the
  // point where the scaling of a bound overflows, and never stopped. Seen on
  // OpenBLAS
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("ipm_iteration_limit", 1000);
  for (const std::string crossover : {kHighsOnString, kHighsOffString}) {
    highs.setOptionValue(kRunCrossoverString, crossover);
    highs.readModel(std::string(HIGHS_DIR) +
                    "/check/instances/hipo-scaling-overflow.mps");
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::abs(highs.getObjectiveValue() - 173.875) < 1e-6);
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-far-ray", "[highs_hipo]") {
  // This LP is unbounded. HiPO stops at a point of size 1e8, which keeps every
  // row and bound. But the row values it reported were its own, not those of the
  // point, and at that size rounding alone sets them more than the tolerance
  // apart, so HiGHS could only call the LP infeasible or unbounded
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  highs.setOptionValue("hipo_system", kHipoAugmentedString);
  highs.readModel(std::string(HIGHS_DIR) +
                  "/check/instances/hipo-far-ray.mps");
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnbounded);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-blown-direction-step", "[highs_hipo]") {
  // Near the optimum of this LP, of 32.125, one direction blew up and HiPO
  // took almost no step along it. The next, good step looked tiny next to
  // that direction, so HiPO called it stagnation and stopped short of the
  // primal tolerance, with no answer. Seen with 64-bit HighsInt on reference
  // BLAS
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  highs.setOptionValue("hipo_system", kHipoAugmentedString);
  highs.readModel(std::string(HIGHS_DIR) +
                  "/check/instances/hipo-blown-direction-step.mps");
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(highs.getObjectiveValue() - 32.125) < 1e-6);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-blown-direction-no-switch", "[highs_hipo]") {
  // Near the optimum of this LP, of 2279/8, already on the augmented system
  // and FactorHighs, a direction blows up to dx/x of 1.7e119 and HiPO takes
  // almost no step along it. The next step is good, but its direction looks
  // tiny next to the blown one. With nothing left to switch to, HiPO stopped
  // as stagnated, fell back to an earlier iterate that fails the KKT check,
  // and ended with no answer. Seen on reference BLAS at 32 and 64 bits
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  highs.setOptionValue("hipo_system", kHipoAugmentedString);
  highs.readModel(std::string(HIGHS_DIR) +
                  "/check/instances/hipo-blown-direction-no-switch.mps");
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(highs.getObjectiveValue() - 284.875) < 1e-6);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-blown-direction-restarts", "[highs_hipo]") {
  // In each of these LPs a direction blows up, to dx/x of 1e73 or more, and
  // HiPO's step along it damages the iterate. The next direction looks tiny
  // next to it, which HiPO takes as stagnation: it switches the linear solver
  // and goes back to its best iterate, and then solves the LP. Judged by the
  // step taken instead, HiPO went on from the damaged iterate and stopped
  // with no answer, called the LP unbounded, or returned a point that misses
  // a row by 1.6e-4. All three were seen in static builds on reference BLAS,
  // the last also on OpenBLAS; the path depends on the build
  struct Case {
    std::string model;
    std::string system;
    std::string presolve;
    double optimum;
  };
  const std::vector<Case> cases = {
      {"hipo-blown-direction-stall", kHipoNormalEqString, kHighsOffString,
       -57},
      {"hipo-blown-direction-unbounded", kHighsChooseString, kHighsOffString,
       -155},
      {"hipo-blown-direction-infeasible-point", kHighsChooseString,
       kHighsChooseString, -89.125}};
  const double feas_tol = 1e-6;
  for (const Case& c : cases) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("solver", kHipoString);
    highs.setOptionValue("threads", 1);
    highs.setOptionValue("presolve", c.presolve);
    highs.setOptionValue(kRunCrossoverString, kHighsOffString);
    highs.setOptionValue("hipo_system", c.system);
    highs.readModel(std::string(HIGHS_DIR) + "/check/instances/" + c.model +
                    ".mps");
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::abs(highs.getObjectiveValue() - c.optimum) < 1e-6);

    // The point must satisfy every row and bound of the model as read
    const HighsLp& lp = highs.getLp();
    const std::vector<double>& x = highs.getSolution().col_value;
    HighsSparseMatrix a = lp.a_matrix_;
    a.ensureColwise();
    std::vector<double> activity(lp.num_row_, 0.0);
    for (HighsInt j = 0; j < lp.num_col_; ++j) {
      REQUIRE(x[j] >= lp.col_lower_[j] - feas_tol);
      REQUIRE(x[j] <= lp.col_upper_[j] + feas_tol);
      for (HighsInt k = a.start_[j]; k < a.start_[j + 1]; ++k)
        activity[a.index_[k]] += a.value_[k] * x[j];
    }
    for (HighsInt i = 0; i < lp.num_row_; ++i) {
      REQUIRE(activity[i] >= lp.row_lower_[i] - feas_tol);
      REQUIRE(activity[i] <= lp.row_upper_[i] + feas_tol);
    }
    highs.resetThreadScheduler(true);
  }
}

TEST_CASE("test-hipo-step-past-boundary", "[highs_hipo]") {
  // Maximise x subject to -x <= -5 and x >= 5: unbounded. The column and the
  // slack of the row reach their dual bound at almost the same step, and
  // Mehrotra's heuristic asked for a dual step a little past the damped step
  // to the boundary. The slack's dual turned negative and HiPO stopped with
  // an error
  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1};
  lp.col_lower_ = {5};
  lp.col_upper_ = {kHighsInf};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {-5};
  lp.a_matrix_.start_ = {0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {-1};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  highs.setOptionValue("allow_unbounded_or_infeasible", true);
  for (const std::string system :
       {kHipoNormalEqString, kHipoAugmentedString}) {
    highs.setOptionValue("hipo_system", system);
    highs.passModel(lp);
    REQUIRE(highs.run() == HighsStatus::kOk);
    const HighsModelStatus status = highs.getModelStatus();
    REQUIRE((status == HighsModelStatus::kUnbounded ||
             status == HighsModelStatus::kUnboundedOrInfeasible));
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-augmented-restart", "[highs_hipo]") {
  // One free column in 28 rows, with redundant equality rows, so the optimal
  // duals are unbounded. The optimum is x = 3/4 at -12.5, which the stored
  // duals prove. On reference BLAS the normal equations lost the direction
  // near the optimum, and a bad step pushed the duals far along their optimal
  // set. The augmented system stalled at that iterate, and HiPO stopped
  // without an answer
  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 28;
  lp.offset_ = 4;
  lp.col_cost_ = {-22};
  lp.col_lower_ = {-kHighsInf};
  lp.col_upper_ = {kHighsInf};
  lp.row_lower_ = {-kHighsInf, 0.5,  0.0,   -1.0,       -kHighsInf, 0.0,
                   -kHighsInf, -3.0, 0.0,   -1.5,       -0.5,       -6.25,
                   -1.0,       4.5,  0.75,  -kHighsInf, -kHighsInf, -0.25,
                   3.0,        1.25, -1.75, 5.25,       -kHighsInf, -3.0,
                   -kHighsInf, 0.0,  0.25,  -kHighsInf};
  lp.row_upper_ = {0.25,      3.5,       kHighsInf, kHighsInf, 3.0,       0.0,
                   -3.0,      2.5,       kHighsInf, 3.5,       kHighsInf, -2.25,
                   kHighsInf, 4.5,       0.75,      -1.75,     0.5,       0.75,
                   3.0,       kHighsInf, 0.25,      5.25,      0.0,       1.5,
                   -3.75,     2.0,       4.25,      2.5};
  lp.a_matrix_.start_ = {0, 16};
  lp.a_matrix_.index_ = {0,  1,  6,  8,  9,  11, 13, 14,
                         15, 17, 18, 19, 20, 21, 24, 26};
  lp.a_matrix_.value_ = {-1, 4, -6, 4, 2, -5, 6, 1, -3, 1, 4, 5, -1, 7, -5, 3};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  for (const std::string system :
       {kHighsChooseString, kHipoNormalEqString, kHipoAugmentedString}) {
    highs.setOptionValue("hipo_system", system);
    highs.passModel(lp);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::abs(highs.getInfo().objective_function_value + 12.5) < 1e-6);
    REQUIRE(std::abs(highs.getSolution().col_value[0] - 0.75) < 1e-6);
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-augmented-restart-progress", "[highs_hipo]") {
  // A feasibility LP: no costs, and one column in [5, 10] that consistent
  // equality rows fix at 11/2. On reference BLAS the normal equations break
  // down and the augmented system stalls where they left it, with the dual
  // gap at 2.6e-7. Its best iterate beat the one it was given only by
  // rounding, which kept HiPO from starting the augmented system afresh, and
  // it stopped without an answer. Upstream called the LP infeasible
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  for (const std::string system : {kHighsChooseString, kHipoNormalEqString}) {
    highs.setOptionValue("hipo_system", system);
    highs.readModel(std::string(HIGHS_DIR) +
                    "/check/instances/hipo-augmented-restart-progress.mps");
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::abs(highs.getInfo().objective_function_value) < 1e-6);
    REQUIRE(std::abs(highs.getSolution().col_value[0] - 5.5) < 1e-6);
  }
  // Three columns and 34 rows with an optimum of -37 at (35/4, 5/4, -19/8).
  // On reference BLAS the augmented system stalled where the normal
  // equations left it, and HiPO stopped without an answer for the same
  // reason. Upstream called the LP infeasible or unbounded
  highs.setOptionValue("hipo_system", kHighsChooseString);
  highs.readModel(std::string(HIGHS_DIR) +
                  "/check/instances/hipo-augmented-restart-stall.mps");
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(highs.getInfo().objective_function_value + 37) < 1e-6);
  REQUIRE(std::abs(highs.getSolution().col_value[0] - 8.75) < 1e-6);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-presolve-row-scale", "[highs_hipo]") {
  // Ten columns and 35 rows, a maximisation with an optimum of -3563/8.
  // Presolve substitutes a column out of the ranged row c60199, whose side
  // grows from -1.80 to 64.4. HiPO met that row to 3e-8 of its new size,
  // and postsolve left the original row violated by 1.97e-6, 1.1e-6 of its
  // size, with status Optimal on every BLAS
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsChooseString);
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);
  highs.readModel(std::string(HIGHS_DIR) +
                  "/check/instances/hipo-presolve-row-scale.mps");
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(highs.getObjectiveValue() + 445.375) < 1e-6 * 445.375);
  double primal_feasibility_tolerance;
  highs.getOptionValue("primal_feasibility_tolerance",
                       primal_feasibility_tolerance);
  REQUIRE(maxScaledViolation(highs.getLp(), highs.getSolution().col_value) <=
          primal_feasibility_tolerance);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-ipx-gap-stall", "[highs_hipo]") {
  // Four columns and 20 rows, a maximisation with an optimum of 2789/8 at
  // (4, -9/4, 0, -41/8). On reference BLAS HiPO hands crossover a feasible
  // point whose gap IPX cannot close: complementarity is zero and the gap is
  // a dual residual within the tolerance that its steps leave as it is. No
  // stall was counted, and IPX repeated the iterate until the time limit
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("threads", 1);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue(kRunCrossoverString, kHighsOnString);
  highs.setOptionValue("time_limit", 10.0);
  highs.readModel(std::string(HIGHS_DIR) +
                  "/check/instances/hipo-ipx-gap-stall.mps");
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(highs.getInfo().objective_function_value - 348.625) < 1e-6);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-freevar", "[highs_hipo]") {
  const HighsModelStatus expected_status = HighsModelStatus::kOptimal;
  Highs highs;
  runHipoTest(highs, "perold.mps", -9.381e3, expected_status, "on");
  runHipoTest(highs, "perold.mps", -9.381e3, expected_status, "off");
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3369", "[highs_hipo]") {
  // min   x
  // s.t.  x >= 1
  //       . <= 5 (empty row)

  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 2;
  lp.col_cost_ = {1};
  lp.col_lower_ = {-kHighsInf};
  lp.col_upper_ = {+kHighsInf};
  lp.row_lower_ = {1, -kHighsInf};
  lp.row_upper_ = {+kHighsInf, 5};
  lp.a_matrix_.start_ = {0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.setOptionValue("solver", "hipo");
  h.setOptionValue("run_crossover", "off");
  h.setOptionValue("presolve", "off");
  HighsStatus status = h.run();
  REQUIRE(status == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  // hipo used to fail after many iterations and restart with ipx because the
  // slack of the empty row was set incorrectly in the post-processing.
  REQUIRE(h.getInfo().ipm_iteration_count < 10);
}

TEST_CASE("issue-3749", "[highs_hipo]") {
  // max x0 + x1 - x0^2 - x1^2 - x0 x1
  // s.t. x0 + x1 <= 10, 0 <= x <= 10
  // optimum 1/3 at (1/3, 1/3)
  HighsModel model1;
  model1.lp_.num_col_ = 2;
  model1.lp_.num_row_ = 1;
  model1.lp_.col_cost_ = {1, 1};
  model1.lp_.col_lower_ = {0, 0};
  model1.lp_.col_upper_ = {10, 10};
  model1.lp_.row_lower_ = {-kHighsInf};
  model1.lp_.row_upper_ = {10};
  model1.lp_.a_matrix_.start_ = {0, 1, 2};
  model1.lp_.a_matrix_.index_ = {0, 0};
  model1.lp_.a_matrix_.value_ = {1, 1};
  model1.hessian_.dim_ = 2;
  model1.hessian_.format_ = HessianFormat::kTriangular;
  model1.hessian_.start_ = {0, 2, 3};
  model1.hessian_.index_ = {0, 1, 1};
  model1.hessian_.value_ = {-2, -1, -2};

  // max x0 + 2 x1 - 0.5 x2 + 0.5 x'Qx, Q = [-2 -1 0; -1 -3 1; 0 1 -2]
  // s.t. x0 + x1 + x2 <= 3, 0 <= x0, x1 <= 10, x2 = 2
  // optimum -2.5 at (0, 1, 2)
  HighsModel model2;
  model2.lp_.num_col_ = 3;
  model2.lp_.num_row_ = 1;
  model2.lp_.col_cost_ = {1, 2, -0.5};
  model2.lp_.col_lower_ = {0, 0, 2};
  model2.lp_.col_upper_ = {10, 10, 2};
  model2.lp_.row_lower_ = {-kHighsInf};
  model2.lp_.row_upper_ = {3};
  model2.lp_.a_matrix_.start_ = {0, 1, 2, 3};
  model2.lp_.a_matrix_.index_ = {0, 0, 0};
  model2.lp_.a_matrix_.value_ = {1, 1, 1};
  model2.hessian_.dim_ = 3;
  model2.hessian_.format_ = HessianFormat::kTriangular;
  model2.hessian_.start_ = {0, 2, 4, 5};
  model2.hessian_.index_ = {0, 1, 1, 2, 2};
  model2.hessian_.value_ = {-2, -1, -3, 1, -2};

  const std::vector<std::pair<HighsModel, double>> tests = {{model1, 1.0 / 3.0},
                                                            {model2, -2.5}};
  const double tol = 1e-6;

  auto solve = [](const HighsModel& model, HighsSolution& solution, double& obj,
                  HighsInt& iter) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("solver", kHipoString);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("time_limit", 5);
    REQUIRE(h.passModel(model) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    solution = h.getSolution();
    obj = h.getObjectiveValue();
    iter = h.getInfo().ipm_iteration_count;
    h.resetThreadScheduler(true);
  };

  for (const auto& test : tests) {
    HighsModel max_model = test.first;
    max_model.lp_.sense_ = ObjSense::kMaximize;

    HighsModel min_model = test.first;
    min_model.lp_.sense_ = ObjSense::kMinimize;
    for (double& val : min_model.lp_.col_cost_) val = -val;
    for (double& val : min_model.hessian_.value_) val = -val;

    HighsSolution max_sol, min_sol;
    double max_obj, min_obj;
    HighsInt max_iter, min_iter;
    solve(max_model, max_sol, max_obj, max_iter);
    solve(min_model, min_sol, min_obj, min_iter);

    REQUIRE(std::abs(max_obj - test.second) < tol);
    REQUIRE(std::abs(max_obj + min_obj) < tol);
    REQUIRE(max_iter == min_iter);

    // primal values coincide, duals have opposite sign
    for (HighsInt i = 0; i < max_model.lp_.num_col_; ++i) {
      REQUIRE(std::abs(max_sol.col_value[i] - min_sol.col_value[i]) < tol);
      REQUIRE(std::abs(max_sol.col_dual[i] + min_sol.col_dual[i]) < tol);
    }
    for (HighsInt i = 0; i < max_model.lp_.num_row_; ++i) {
      REQUIRE(std::abs(max_sol.row_value[i] - min_sol.row_value[i]) < tol);
      REQUIRE(std::abs(max_sol.row_dual[i] + min_sol.row_dual[i]) < tol);
    }
  }
}

// A stop callback that returns nonzero stops the METIS and AMD orderings,
// which then fail. HiPO uses this for its time limit. The matrix is a grid
// Laplacian, large enough that both orderings check the callback
TEST_CASE("test-hipo-ordering-stop", "[highs_hipo]") {
  if (!HighsExternalApi::isAvailable<HighsExtras::metis>() ||
      !HighsExternalApi::isAvailable<HighsExtras::amd>())
    return;
  // Lower triangle, with the diagonal, in CSC format
  const hipo::Int m = 300;
  const hipo::Int n = m * m;
  std::vector<hipo::Int> ptr = {0};
  std::vector<hipo::Int> rows;
  for (hipo::Int k = 0; k < n; k++) {
    rows.push_back(k);
    if (k % m < m - 1) rows.push_back(k + 1);
    if (k + m < n) rows.push_back(k + m);
    ptr.push_back(static_cast<hipo::Int>(rows.size()));
  }
  const hipo::Int nz = static_cast<hipo::Int>(rows.size());
  std::vector<hipo::Int> perm(n);

  hipo::FHsolver FH;
  REQUIRE(FH.reorderMetis(n, nz, rows.data(), ptr.data(), perm.data(), false,
                          0) == 0);
  REQUIRE(FH.reorderAmd(n, nz, rows.data(), ptr.data(), perm.data(), false) ==
          0);

  FH.setStopCallback([](void*) { return 1; });
  REQUIRE(FH.reorderMetis(n, nz, rows.data(), ptr.data(), perm.data(), false,
                          0) != 0);
  REQUIRE(FH.reorderAmd(n, nz, rows.data(), ptr.data(), perm.data(), false) !=
          0);
}

TEST_CASE("test-hipo-linear-solver", "[highs_hipo]") {
  // problem size
  const HighsInt n = 5;
  const HighsInt nz = 10;

  // define the lower triangle in CSC format, with 0-based indexing
  HighsInt ptr[n + 1] = {0, 3, 5, 8, 9, 10};
  HighsInt rows[nz] = {0, 2, 3, 1, 2, 2, 3, 4, 3, 4};
  double vals[nz] = {5, 3, 4, 3, 2, 9, -1, 1, 8, 1};

  // matrix is spd, so expect all pivots to be positive
  HighsInt signs[n] = {1, 1, 1, 1, 1};

  // rhs and expected solution
  double rhs[n] = {1, 2, 3, 4, 5};
  const double lhs[n] = {0.457627118644068, 1.118644067796610,
                         -0.677966101694915, 0.186440677966102,
                         5.677966101694915};

  // initialise with default number of threads
  const int num_threads = 0;
  int initialise_status = FactorHighs_initialise(num_threads);
  if (initialise_status != 0) return;

  void* S = FactorHighs_symbolic_create();
  void* FH = FactorHighs_create();

  // set options
  const int logging_on = dev_run;
  FactorHighs_setLogging(FH, logging_on);

  const int block_size = 64;
  FactorHighs_setBlockSize(FH, block_size);

  const int pivoting_off = 0;
  FactorHighs_setPivoting(FH, pivoting_off);

  FactorHighs_setRegularisation(FH, 0.0, 0.0);

  const int parallel_tree = 1, parallel_node = 1;
  FactorHighs_setParallel(FH, parallel_tree, parallel_node);

  const int parallel_forward = 1, parallel_backward = 1, parallel_diag = 1;
  FactorHighs_setParallelSolve(FH, parallel_forward, parallel_backward,
                               parallel_diag);

  // compute ordering with metis
  HighsInt perm[n];
  HighsInt metis_status = FactorHighs_reorderMetis(FH, n, nz, rows, ptr, perm);
  REQUIRE(metis_status == 0);

  // perform analyse phase
  HighsInt analyse_status =
      FactorHighs_analyse(FH, S, n, nz, rows, ptr, signs, perm);
  REQUIRE(analyse_status == 0);

  // print extended statistics of symbolic factorisation
  int verbose = 1;
  FactorHighs_symbolic_print(FH, S, verbose);

  // factorise the matrix
  HighsInt factorise_status =
      FactorHighs_factorise(FH, S, n, nz, rows, ptr, vals);
  REQUIRE(factorise_status == 0);

  // compute the inertia of the factorisation
  HighsInt pos, neg, zero;
  double zero_tolerance = 1e-16;
  FactorHighs_inertia(FH, &pos, &neg, &zero, zero_tolerance);

  // triangular solve
  int solve_status = FactorHighs_solve(FH, rhs, 1);
  REQUIRE(solve_status == 0);

  // compute error
  double error = 0.0;
  for (int i = 0; i < n; ++i) error += fabs(rhs[i] - lhs[i]);
  REQUIRE(error < 1e-12);

  // terminate
  FactorHighs_symbolic_destroy(S);
  FactorHighs_destroy(FH);
  FactorHighs_terminate();
}

TEST_CASE("test-hipo-factorise-error", "[highs_hipo]") {
  // HiPO goes on after a pivot that is nan and ends with an error after any
  // other failure, so the two must differ
  const hipo::Int n = 2, nz = 3;
  const hipo::Int ptr[n + 1] = {0, 2, 3}, rows[nz] = {0, 1, 1};
  const hipo::Int signs[n] = {1, 1}, perm[n] = {0, 1};
  const double vals[nz] = {4, 1, 3}, nan_vals[nz] = {4, std::nan(""), 3};
  if (FactorHighs_initialise(1) != 0) return;
  for (const bool parallel : {false, true}) {
    hipo::Symbolic S;
    hipo::FHsolver FH;
    FH.setParallel(parallel, parallel);
    REQUIRE(FH.analyse(S, n, nz, rows, ptr, signs, perm) == hipo::kRetOk);
    REQUIRE(FH.factorise(S, n, nz, rows, ptr, nan_vals) ==
            hipo::kRetInvalidPivot);
    FH.setStopCallback([](void*) -> int { return 1; });
    REQUIRE(FH.factorise(S, n, nz, rows, ptr, nan_vals) == hipo::kRetGeneric);
    FH.setStopCallback(nullptr);
    REQUIRE(FH.factorise(S, n, nz, rows, ptr, vals) == hipo::kRetOk);
  }
  FactorHighs_terminate();
}

TEST_CASE("test-hipo-serial-blas", "[highs_hipo]") {
  // Test that HiPO forces OpenBLAS to run in serial, unless
  // hipo_serial_blas is false
  if (!HighsExternalApi::isAvailable<HighsExtras::blas>() ||
      !is_substring_case(HighsExtras::blas::getInfo()->provider, "openblas"))
    return;

  const int initial_threads = HighsExtras::blas::openblas_set_num_threads(0);

  Highs highs;
  bool hipo_serial_blas;
  highs.getOptionValue("hipo_serial_blas", hipo_serial_blas);
  REQUIRE(hipo_serial_blas);

  // By default, HiPO sets the number of OpenBLAS threads to 1
  const int multiple_threads = HighsExtras::blas::openblas_set_num_threads(2);
  runHipoTest(highs, "afiro.mps", -464.753);
  REQUIRE(HighsExtras::blas::openblas_set_num_threads(0) == 1);

  // OpenBLAS may be limited to a single thread, in which case the opt-out
  // cannot be observed
  if (multiple_threads > 1) {
    // With hipo_serial_blas false, HiPO leaves the number of threads
    // unchanged
    REQUIRE(HighsExtras::blas::openblas_set_num_threads(2) == multiple_threads);
    highs.setOptionValue("hipo_serial_blas", false);
    highs.clearSolver();
    runHipoTest(highs, "afiro.mps", -464.753);
    REQUIRE(HighsExtras::blas::openblas_set_num_threads(0) == multiple_threads);
  }

  HighsExtras::blas::openblas_set_num_threads(initial_threads);
  highs.resetThreadScheduler(true);
}

// A frontal matrix whose diagonal is all NaN, as a diverged iterate can give.
// The pivot search found no column to swap in, swapped with column -1, and
// wrote outside the matrix, the pivot signs and the swaps. The kernel must
// reject the pivot and touch nothing outside its arrays
TEST_CASE("test-hipo-dense-kernel-nan", "[highs_hipo]") {
  const hipo::Int n = 3, pad = 8;
  const double guard = 7.0;
  const hipo::Int guard_int = 5;
  std::vector<double> A(pad + n * n + pad, guard);
  std::vector<hipo::Int> sign(pad + n + pad, guard_int);
  std::vector<hipo::Int> swaps(pad + n + pad, guard_int);
  for (hipo::Int k = 0; k < n * n; ++k) A[pad + k] = std::nan("");
  for (hipo::Int k = 0; k < n; ++k) sign[pad + k] = 1;
  std::vector<double> totalreg(n), pivot_2x2(n);
  hipo::DataCollector data;
  hipo::FHoptions options;
  REQUIRE(hipo::denseFactK('U', n, &A[pad], n, &sign[pad], 1e-8,
                           totalreg.data(), &swaps[pad], pivot_2x2.data(), data,
                           options) == hipo::kRetInvalidPivot);
  for (hipo::Int k = 0; k < pad; ++k) {
    REQUIRE(A[k] == guard);
    REQUIRE(A[pad + n * n + k] == guard);
    REQUIRE(sign[k] == guard_int);
    REQUIRE(sign[pad + n + k] == guard_int);
    REQUIRE(swaps[k] == guard_int);
    REQUIRE(swaps[pad + n + k] == guard_int);
  }
}

// The dense kernel on a small matrix, stored by columns with only its upper
// triangle used. The pivots of D and the regularisation that made them
struct DenseKernelTest {
  std::vector<double> A, totalreg, pivot_2x2;
  std::vector<hipo::Int> sign, swaps;

  DenseKernelTest(const std::vector<double>& matrix,
                  const std::vector<hipo::Int>& signs, double reg_p,
                  double reg_d, bool pivoting = true, double thresh = 1e-8,
                  double reg_d_test = 0.0)
      : A(matrix), sign(signs) {
    const hipo::Int n = signs.size();
    totalreg.assign(n, 0.0);
    pivot_2x2.assign(n, 0.0);
    swaps.assign(n, 0);
    hipo::DataCollector data;
    hipo::FHoptions options;
    options.reg_p = reg_p;
    options.reg_d = reg_d;
    options.reg_d_test = reg_d_test;
    options.pivoting = pivoting;
    REQUIRE(hipo::denseFactK('U', n, A.data(), n, sign.data(), thresh,
                             totalreg.data(), swaps.data(), pivot_2x2.data(),
                             data, options) == hipo::kRetOk);
  }
  // the kernel stores the inverse of a 1x1 pivot
  double pivot(hipo::Int j) const { return 1.0 / A[j + j * sign.size()]; }
};

// The refinement solves the system with the regularisation that the kernel
// reports. The kernel added the static regularisation to a 1x1 pivot twice and
// reported it once, without what it had added to a pivot that was too small
TEST_CASE("test-hipo-dense-kernel-regularises-once", "[highs_hipo]") {
  const double reg = 0.25;
  for (bool pivoting : {true, false}) {
    DenseKernelTest one({2.0}, {1}, reg, reg, pivoting);
    REQUIRE(one.pivot(0) == 2.0 + reg);
    REQUIRE(one.totalreg[0] == reg);
  }
  // a pivot below the threshold is raised to it
  DenseKernelTest small({0.0}, {1}, reg, reg, true, 0.5);
  REQUIRE(small.pivot(0) == 0.5);
  REQUIRE(small.totalreg[0] == 0.5);
}

// The normal equations test a pivot with a larger regularisation than they add,
// so this one is not too small and keeps what was added
TEST_CASE("test-hipo-dense-kernel-pivot-test", "[highs_hipo]") {
  const double reg = 0.25;
  DenseKernelTest kept({0.0}, {1}, reg, reg, true, 0.5, 0.75);
  REQUIRE(kept.pivot(0) == reg);
  REQUIRE(kept.totalreg[0] == reg);
}

// Pivots with positive expected sign take +reg_d and those with negative
// expected sign -reg_p, as FactorHighs.h says. The kernel had them exchanged
TEST_CASE("test-hipo-dense-kernel-regularisation-rule", "[highs_hipo]") {
  const double reg_p = 0.5, reg_d = 0.25;
  for (bool pivoting : {true, false}) {
    DenseKernelTest positive({2.0}, {1}, reg_p, reg_d, pivoting);
    REQUIRE(positive.pivot(0) == 2.0 + reg_d);
    REQUIRE(positive.totalreg[0] == reg_d);

    DenseKernelTest negative({-2.0}, {-1}, reg_p, reg_d, pivoting);
    REQUIRE(negative.pivot(0) == -2.0 - reg_p);
    REQUIRE(negative.totalreg[0] == -reg_p);
  }
}

// A pivot that the search swaps in brings its expected sign along. The kernel
// regularised it by the sign of the column that it replaced
TEST_CASE("test-hipo-dense-kernel-swapped-sign", "[highs_hipo]") {
  // the kernel needs BLAS from here on
  if (FactorHighs_initialise(1) != 0) return;
  const double reg_p = 0.02, reg_d = 0.01;
  // Column 2 is the largest off-diagonal of column 0. Neither diagonal is large
  // enough to be a pivot alone, so columns 0 and 2 make a 2x2 pivot
  DenseKernelTest pair({0.1, 0, 0, 0, 0.05, 0, 100, 0, -0.03}, {1, 1, -1},
                       reg_p, reg_d);
  REQUIRE(pair.swaps[1] == 2);
  REQUIRE(pair.pivot_2x2[0] != 0.0);
  REQUIRE(std::vector<hipo::Int>{1, -1, 1} == pair.sign);
  REQUIRE(pair.totalreg[0] == Approx(reg_d));
  REQUIRE(pair.totalreg[1] == Approx(-reg_p));
  REQUIRE(pair.totalreg[2] == Approx(reg_d));

  // Here -0.05 - 1.5 is large enough alone, so column 1 replaces column 0
  DenseKernelTest alone({0.1, 0, 100, -0.05}, {1, -1}, 1.5, reg_d);
  REQUIRE(alone.swaps[0] == 1);
  REQUIRE(alone.totalreg[0] == Approx(-1.5));
  REQUIRE(alone.pivot(0) == Approx(-1.55));
  FactorHighs_terminate();
}

// The augmented system [-R 1; 1 S] of one free column and one row, solved with
// the regularisation R = 0.5 and S = 0.25 that the factorisation adds
class OneByOneSolver : public hipo::LinearSolver {
 public:
  hipo::Int factorAS(const std::vector<double>&) override { return 0; }
  hipo::Int solveAS(const std::vector<double>& rhs_x,
                    const std::vector<double>& rhs_y,
                    std::vector<double>& lhs_x,
                    std::vector<double>& lhs_y) override {
    const double a = -0.5, d = 0.25, det = a * d - 1.0;
    lhs_x = {(d * rhs_x[0] - rhs_y[0]) / det};
    lhs_y = {(a * rhs_y[0] - rhs_x[0]) / det};
    return 0;
  }
  hipo::Int factorNE(const std::vector<double>&) override { return 1; }
  hipo::Int solveNE(const std::vector<double>&, std::vector<double>&) override {
    return 1;
  }
  void clear() override {}
  hipo::LinearSolverType type() const override {
    return hipo::kFactorHighsType;
  }
  void getReg(std::vector<double>& reg) override { reg = {-0.5, 0.25}; }
};

// An exact solution of the regularised system has no residual. The refinement
// took the primal regularisation with the wrong sign, so it saw one of 2 R dx
TEST_CASE("test-hipo-refinement-primal-regularisation", "[highs_hipo]") {
  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 1;
  lp.col_cost_ = {1.0};
  lp.col_lower_ = {-kHighsInf};
  lp.col_upper_ = {kHighsInf};
  lp.row_lower_ = {1.0};
  lp.row_upper_ = {1.0};
  lp.a_matrix_.num_col_ = 1;
  lp.a_matrix_.num_row_ = 1;
  lp.a_matrix_.start_ = {0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1.0};

  hipo::Model model;
  REQUIRE(model.init(lp, HighsHessian{}) == 0);
  REQUIRE(model.n() == 1);
  REQUIRE(model.m() == 1);
  hipo::Info info;
  hipo::Regularisation regul;
  hipo::Iterate it(model, info, regul);
  it.clearIter();
  it.clearRes();
  it.clearDir();
  it.clearIres();
  it.res.r4 = {3.0};
  it.res.r1 = {5.0};

  OneByOneSolver solver;
  it.getReg(solver, kHipoAugmentedString);
  hipo::NewtonDir& d = it.delta;
  REQUIRE(solver.solveAS(it.res.r4, it.res.r1, d.x, d.y) == 0);
  REQUIRE(std::abs(d.x[0]) > 1.0);
  // the model bounds a free column, and the slacks move with it
  d.xl = d.x;
  d.xu = {-d.x[0]};
  REQUIRE(it.residuals6x6(d) < 1e-14);
  REQUIRE(std::abs(it.ires.r1[0]) < 1e-14);
  REQUIRE(std::abs(it.ires.r4[0]) < 1e-14);
}

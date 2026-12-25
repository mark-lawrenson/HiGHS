#include <algorithm>
#include <atomic>
#include <cstring>
#include <numeric>
#include <random>

#include "HCheckConfig.h"
#include "Highs.h"
#include "SpecialLps.h"
#include "catch.hpp"
#include "mip/HighsBoxSearch.h"
#include "mip/HighsCliqueTable.h"
#include "mip/HighsConflictPool.h"
#include "mip/HighsDynamicRowMatrix.h"
#include "mip/HighsImplications.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsNodeLp.h"
#include "mip/HighsNodeLpHook.h"
#include "mip/HighsSearchControl.h"
#include "mip/HighsTransformedLp.h"
#include "util/HFactor.h"
#include "util/HighsRandom.h"

const bool dev_run = false;
const double double_equal_tolerance = 1e-5;

bool objectiveOk(const double optimal_objective,
                 const double require_optimal_objective,
                 const bool dev_run = false);

bool solutionOk(const std::vector<double> optimal_solution,
                const std::vector<double> require_optimal_solution,
                const double feasibility_tolerance);

void solve(Highs& highs, const HighsModelStatus require_model_status,
           std::string presolve);
void solve(Highs& highs, std::string presolve,
           const HighsModelStatus require_model_status,
           const double require_optimal_objective = 0,
           const double require_iteration_count = -1);
void solve(Highs& highs, std::string presolve,
           const HighsModelStatus require_model_status,
           const std::vector<double> optimal_solution);
void distillationMIP(Highs& highs);
void rowlessMIP(Highs& highs);
void rowlessMIP1(Highs& highs);
void rowlessMIP2(Highs& highs);

TEST_CASE("MIP-distillation", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  distillationMIP(highs);

  highs.resetThreadScheduler(true);
}

// Fails but the cases work separately in
// MIP-rowless-1 and
// MIP-rowless-2 below
// TEST_CASE("MIP-rowless", "[highs_test_mip_solver]") {
//   Highs highs;
//   if (!dev_run) highs.setOptionValue("output_flag", false);
//   rowlessMIP(highs);
// }

TEST_CASE("MIP-rowless-1", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  rowlessMIP1(highs);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-rowless-2", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  rowlessMIP2(highs);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-solution-limit", "[highs_test_mip_solver]") {
  std::string filename;
  filename = std::string(HIGHS_DIR) + "/check/instances/rgn.mps";

  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  highs.readModel(filename);

  highs.setOptionValue("presolve", kHighsOffString);
  if (dev_run) highs.setOptionValue("log_dev_level", 1);

  // Test for kSolutionLimit with mip_max_nodes
  highs.setOptionValue("mip_max_nodes", 0);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kSolutionLimit);
  highs.setOptionValue("mip_max_nodes", kHighsIInf);
  highs.clearSolver();

  // Test for kSolutionLimit with mip_max_leaves
  highs.setOptionValue("mip_max_leaves", 0);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kSolutionLimit);
  highs.setOptionValue("mip_max_leaves", kHighsIInf);
  highs.clearSolver();

  // Test for kSolutionLimit with mip_max_improving_sols
  highs.setOptionValue("mip_max_improving_sols", 1);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kSolutionLimit);
  highs.setOptionValue("mip_max_improving_sols", kHighsIInf);
  highs.clearSolver();

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-integrality", "[highs_test_mip_solver]") {
  std::string filename;
  filename = std::string(HIGHS_DIR) + "/check/instances/avgas.mps";

  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  highs.readModel(filename);
  highs.run();
  highs.readModel(filename);
  const HighsLp& lp = highs.getLp();
  const HighsInfo& info = highs.getInfo();
  vector<HighsVarType> integrality;
  integrality.resize(lp.num_col_);
  HighsInt from_col0 = 0;
  HighsInt to_col0 = 2;
  HighsInt from_col1 = 5;
  HighsInt to_col1 = 7;
  HighsInt num_set_entries = 6;
  vector<HighsInt> set;
  set.push_back(0);
  set.push_back(7);
  set.push_back(1);
  set.push_back(5);
  set.push_back(2);
  set.push_back(6);
  vector<HighsInt> mask;
  mask.assign(lp.num_col_, 0);
  for (HighsInt ix = 0; ix < num_set_entries; ix++) {
    HighsInt iCol = set[ix];
    mask[iCol] = 1;
    integrality[ix] = HighsVarType::kInteger;
  }
  REQUIRE(highs.changeColsIntegrality(from_col0, to_col0, integrality.data()) ==
          HighsStatus::kOk);
  REQUIRE(highs.changeColsIntegrality(from_col1, to_col1, integrality.data()) ==
          HighsStatus::kOk);
  if (dev_run) {
    highs.setOptionValue("log_dev_level", 3);
  } else {
    highs.setOptionValue("output_flag", false);
  }
  if (dev_run) highs.writeModel("");
  highs.run();
  if (dev_run) highs.writeSolution("", kSolutionStylePretty);
  double optimal_objective = info.objective_function_value;
  if (dev_run) printf("Objective = %g\n", optimal_objective);

  // mip_node_count is always int64_t, so the following should be an
  // error depending on whether HIGHSINT64 is set
  HighsInt mip_node_count_int;
  HighsStatus required_return_status = HighsStatus::kError;
#ifdef HIGHSINT64
  required_return_status = HighsStatus::kOk;
#endif
  REQUIRE(highs.getInfoValue("mip_node_count", mip_node_count_int) ==
          required_return_status);
  int64_t mip_node_count;
  REQUIRE(highs.getInfoValue("mip_gap", mip_node_count) == HighsStatus::kError);
  REQUIRE(highs.getInfoValue("mip_node_count", mip_node_count) ==
          HighsStatus::kOk);
  REQUIRE(mip_node_count == 1);

  highs.clearModel();
  if (!dev_run) highs.setOptionValue("output_flag", false);
  highs.readModel(filename);
  REQUIRE(highs.changeColsIntegrality(num_set_entries, set.data(),
                                      integrality.data()) == HighsStatus::kOk);
  if (dev_run) highs.writeModel("");
  highs.run();
  if (dev_run) highs.writeSolution("", kSolutionStylePretty);
  REQUIRE(info.objective_function_value == optimal_objective);

  integrality.assign(lp.num_col_, HighsVarType::kContinuous);
  for (HighsInt ix = 0; ix < num_set_entries; ix++) {
    HighsInt iCol = set[ix];
    integrality[iCol] = HighsVarType::kInteger;
  }

  highs.clearModel();
  if (!dev_run) highs.setOptionValue("output_flag", false);
  highs.readModel(filename);
  REQUIRE(highs.changeColsIntegrality(mask.data(), integrality.data()) ==
          HighsStatus::kOk);
  if (dev_run) highs.writeModel("");
  highs.run();
  if (dev_run) highs.writeSolution("", kSolutionStylePretty);
  if (dev_run) highs.writeSolution("", kSolutionStyleRaw);
  REQUIRE(info.objective_function_value == optimal_objective);

  REQUIRE(info.mip_node_count == 1);
  REQUIRE(fabs(info.mip_dual_bound + 6) < double_equal_tolerance);
  REQUIRE(std::fabs(info.mip_gap) < 1e-12);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-clear-integrality", "[highs_test_mip_solver]") {
  SpecialLps special_lps;
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  special_lps.distillationMip(lp, require_model_status, optimal_objective);
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);
  REQUIRE(highs.getLp().integrality_.size() > 0);
  highs.clearIntegrality();
  REQUIRE(highs.getLp().integrality_.size() == 0);
}

TEST_CASE("MIP-nmck", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {-3, -2, -1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {inf, inf, 1};
  lp.row_lower_ = {-inf, 12};
  lp.row_upper_ = {7, 12};
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 4, 1, 2, 1, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  highs.setOptionValue("highs_debug_level", kHighsDebugLevelCheap);
  if (dev_run) highs.setOptionValue("log_dev_level", 2);
  HighsStatus return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);
  if (dev_run) highs.writeInfo("");
  const HighsInfo& info = highs.getInfo();
  REQUIRE(info.num_primal_infeasibilities == 0);
  REQUIRE(info.max_primal_infeasibility == 0);
  REQUIRE(info.sum_primal_infeasibilities == 0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-maximize", "[highs_test_mip_solver]") {
  SpecialLps special_lps;
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  special_lps.distillationMip(lp, require_model_status, optimal_objective);
  // Add an offset to make sure this is handled correctly
  double offset = -20;
  lp.offset_ = offset;
  optimal_objective += offset;
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  const HighsInfo& info = highs.getInfo();
  const HighsOptions& options = highs.getOptions();
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(std::abs(info.objective_function_value - optimal_objective) <
          double_equal_tolerance);
  REQUIRE(std::abs(info.objective_function_value - info.mip_dual_bound) <=
          options.mip_abs_gap);
  REQUIRE(std::abs(info.mip_gap) <= options.mip_rel_gap);

  // Turn the problem into a maximization
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) lp.col_cost_[iCol] *= -1;
  lp.offset_ *= -1;
  optimal_objective *= -1;
  lp.sense_ = ObjSense::kMaximize;
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(std::abs(info.objective_function_value - optimal_objective) <
          double_equal_tolerance);
  REQUIRE(std::abs(info.objective_function_value - info.mip_dual_bound) <=
          options.mip_abs_gap);
  REQUIRE(std::abs(info.mip_gap) <= options.mip_rel_gap);

  highs.setOptionValue("solve_relaxation", true);
  optimal_objective = -11.2;
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(std::abs(info.objective_function_value - optimal_objective) <
          double_equal_tolerance);
  highs.setOptionValue("solve_relaxation", false);

  // Now test with a larger problem
  const bool use_avgas = true;
  const std::string model = use_avgas ? "avgas" : "dcmulti";
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  highs.readModel(filename);
  optimal_objective = use_avgas ? -6.0 : 188182;
  offset = 0;  // 5;
  optimal_objective += offset;
  lp = highs.getLp();
  lp.offset_ = offset;
  // Turn the model into a maximization MIP
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
    lp.col_cost_[iCol] *= -1;
    if (use_avgas) lp.integrality_.push_back(HighsVarType::kInteger);
  }
  lp.offset_ *= -1;
  optimal_objective *= -1;
  lp.sense_ = ObjSense::kMaximize;
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("mip_rel_gap", 0.0);

  REQUIRE(highs.run() == HighsStatus::kOk);
  if (dev_run) {
    printf("optimal_objective =             %11.4g\n", optimal_objective);
    printf("info.objective_function_value = %11.4g\n",
           info.objective_function_value);
    printf("info.mip_dual_bound =           %11.4g\n", info.mip_dual_bound);
    printf("info.mip_gap =                  %11.4g\n", info.mip_gap);
  }
  REQUIRE(std::abs(info.objective_function_value - optimal_objective) <
          double_equal_tolerance);
  REQUIRE(std::abs(info.objective_function_value - info.mip_dual_bound) <=
          options.mip_abs_gap);
  REQUIRE(std::abs(info.mip_gap) <= options.mip_rel_gap);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-unbounded", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  HighsLp lp;
  HighsStatus return_status;
  HighsModelStatus model_status;
  // One-variable unbounded MIP from SciPy HiGHS MIP wrapper #28
  lp.num_col_ = 1;
  lp.num_row_ = 0;
  lp.col_cost_ = {-1};
  lp.col_lower_ = {0};
  lp.col_upper_ = {inf};
  lp.integrality_ = {HighsVarType::kInteger};

  bool use_presolve = false;
  HighsModelStatus require_model_status;
  for (HighsInt k = 0; k < 2; k++) {
    if (use_presolve) {
      // With use_presolve = true, MIP solver returns
      // HighsModelStatus::kUnboundedOrInfeasible from presolve
      highs.setOptionValue("presolve", kHighsOnString);
      require_model_status = HighsModelStatus::kUnboundedOrInfeasible;
    } else {
      // With use_presolve = false, MIP solver returns
      // HighsModelStatus::kUnbounded, because the all-zeros trivial
      // heuristic finds a feasible point
      //
      // Feasibility jump appears to find one before the all-zeros
      // trivial heuristic
      highs.setOptionValue("presolve", kHighsOffString);
      require_model_status = HighsModelStatus::kUnbounded;
    }
    return_status = highs.passModel(lp);
    REQUIRE(return_status == HighsStatus::kOk);

    return_status = highs.run();
    REQUIRE(return_status == HighsStatus::kOk);

    model_status = highs.getModelStatus();
    REQUIRE(model_status == require_model_status);

    // Second time through loop is with presolve
    use_presolve = true;
  }
  // Two-variable problem that is also primal unbounded as an LP, but
  // primal infeasible as a MIP.
  //
  // min -x subject to x+2y>=1, x>=0; 1/4 <= y <= 3/4; y\in{0,1}
  //
  // First the LP - unbounded
  lp.clear();
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, 0};
  lp.col_lower_ = {0, 0.25};
  lp.col_upper_ = {inf, 0.75};
  lp.row_lower_ = {1};
  lp.row_upper_ = {inf};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1, 2};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  use_presolve = false;
  for (HighsInt k = 0; k < 2; k++) {
    if (use_presolve) {
      // With use_presolve = true, LP solver returns
      // HighsModelStatus::kUnbounded because it solves the LP after
      // presolve has returned
      highs.setOptionValue("presolve", kHighsOnString);
      require_model_status = HighsModelStatus::kUnbounded;
    } else {
      // With use_presolve = false, LP solver returns
      // HighsModelStatus::kUnbounded
      highs.setOptionValue("presolve", kHighsOffString);
      require_model_status = HighsModelStatus::kUnbounded;
    }

    return_status = highs.passModel(lp);
    REQUIRE(return_status == HighsStatus::kOk);

    return_status = highs.run();
    REQUIRE(return_status == HighsStatus::kOk);

    model_status = highs.getModelStatus();
    REQUIRE(model_status == require_model_status);

    // Second time through loop is with presolve
    use_presolve = true;
  }

  // Now as a MIP - infeasible
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  // With(out) presolve, Highs::processedBoundsFindsInfeasibility()
  // performs inward integer rounding of [0.25, 0.75] to [1, 0] so
  // identifes infeasiblility. Hence MIP solver returns
  // HighsModelStatus::kInfeasible

  return_status = highs.passModel(lp);
  REQUIRE(return_status == HighsStatus::kOk);

  return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kInfeasible);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-od", "[highs_test_mip_solver]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 0;
  lp.col_cost_ = {-2};
  lp.col_lower_ = {-inf};
  lp.col_upper_ = {1.5};
  lp.integrality_ = {HighsVarType::kInteger};
  double required_objective_value = -2;
  double required_x0_value = 1;

  const HighsInfo& info = highs.getInfo();
  const HighsSolution& solution = highs.getSolution();

  HighsStatus return_status = highs.passModel(lp);
  REQUIRE(return_status == HighsStatus::kOk);

  if (dev_run) {
    printf("One variable unconstrained MIP: model\n");
    highs.writeModel("");
  }

  return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);

  const HighsInt style = kSolutionStylePretty;
  if (dev_run) {
    printf("One variable unconstrained MIP: solution\n");
    highs.writeSolution("", style);
  }

  HighsModelStatus model_status = highs.getModelStatus();

  REQUIRE(model_status == HighsModelStatus::kOptimal);
  REQUIRE(fabs(info.objective_function_value - required_objective_value) <
          double_equal_tolerance);
  REQUIRE(fabs(solution.col_value[0] - required_x0_value) <
          double_equal_tolerance);

  highs.changeColBounds(0, -2, 2);

  if (dev_run) {
    printf("After changing bounds: model\n");
    highs.writeModel("");
  }

  return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);

  model_status = highs.getModelStatus();

  if (dev_run) {
    printf("After changing bounds: solution\n");
    highs.writeSolution("", style);
  }

  required_objective_value = -4;
  required_x0_value = 2;
  REQUIRE(model_status == HighsModelStatus::kOptimal);
  REQUIRE(fabs(info.objective_function_value - required_objective_value) <
          double_equal_tolerance);
  REQUIRE(fabs(solution.col_value[0] - required_x0_value) <
          double_equal_tolerance);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-infeasible-start", "[highs_test_mip_solver]") {
  HighsSolution sol;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  const HighsModelStatus& model_status = highs.getModelStatus();
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1.5, 1.5};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  const double rhs = 4.0;
  const double delta = 0.99;
  lp.row_lower_ = {rhs - delta, rhs + delta};
  lp.row_upper_ = {rhs - delta, rhs + delta};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 2, 2, 1};

  highs.passModel(lp);

  sol.col_value = {1, 1};
  highs.setSolution(sol);
  //  REQUIRE(highs.setOptionValue("presolve", kHighsOffString) ==
  //  HighsStatus::kOk);
  highs.run();
  REQUIRE(model_status == HighsModelStatus::kInfeasible);

  // Stefan's example
  std::string filename;
  filename = std::string(HIGHS_DIR) + "/check/instances/infeasible-mip1.mps";

  highs.readModel(filename);
  sol.col_value = {75, 0, 275, 300, 300, 0, 0, 0, 50, 0, 0,
                   1,  0, 1,   1,   1,   0, 0, 0, 1,  0, 0};
  highs.setSolution(sol);
  REQUIRE(highs.setOptionValue("presolve", kHighsOffString) ==
          HighsStatus::kOk);
  highs.run();
  REQUIRE(model_status == HighsModelStatus::kInfeasible);

  highs.resetThreadScheduler(true);
}

TEST_CASE("get-integrality", "[highs_test_mip_solver]") {}

TEST_CASE("MIP-bounds", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string test_mps = test_name + ".mps";
  // Introduced due to #1325 observing that LI and UI are needed
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 1, 1, 2, 2, 2};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf,
                   kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  const double rhs = 10.99;
  lp.row_lower_ = {rhs, rhs, rhs};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.a_matrix_.start_ = {0, 1, 2, 3, 4, 5, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {1, 1, 1, 1, 1, 1};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);
  highs.run();
  const double obj0 = highs.getObjectiveValue();
  if (dev_run) printf("Optimum at first run: %g\n", obj0);
  // now write out to MPS and load again
  highs.writeModel(test_mps);
  highs.readModel(test_mps);
  highs.run();
  const double obj1 = highs.getObjectiveValue();
  if (dev_run)
    printf("Optimum at second run (after writing and loading again): %g\n",
           obj1);
  REQUIRE(obj0 == obj1);
  std::remove(test_mps.c_str());

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-get-saved-solutions", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string solution_file = test_name + ".sol";
  const std::string model = "flugpl";
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("mip_improving_solution_save", true);
  highs.setOptionValue("mip_improving_solution_report_sparse", true);
  highs.setOptionValue("mip_improving_solution_file", solution_file);
  highs.readModel(model_file);
  highs.run();
  const std::vector<HighsObjectiveSolution> saved_objective_and_solution =
      highs.getSavedMipSolutions();
  const HighsInt num_saved_solution = saved_objective_and_solution.size();
  REQUIRE(num_saved_solution > 0);
  const HighsInt last_saved_solution = num_saved_solution - 1;
  REQUIRE(saved_objective_and_solution[last_saved_solution].objective ==
          highs.getInfo().objective_function_value);
  for (HighsInt iCol = 0; iCol < highs.getLp().num_col_; iCol++)
    REQUIRE(saved_objective_and_solution[last_saved_solution].col_value[iCol] ==
            highs.getSolution().col_value[iCol]);
  std::remove(solution_file.c_str());

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-objective-target", "[highs_test_mip_solver]") {
  const double egout_optimal_objective = 568.1007;
  const double egout_objective_target = 610;
  std::string filename = std::string(HIGHS_DIR) + "/check/instances/egout.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("objective_target", egout_objective_target);
  highs.readModel(filename);
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kObjectiveTarget);
  REQUIRE(highs.getInfo().objective_function_value > egout_optimal_objective);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-max-offset-test", "[highs_test_mip_solver]") {
  std::string filename = std::string(HIGHS_DIR) + "/check/instances/egout.mps";
  const double offset = 100;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(filename);
  highs.run();
  const double og_optimal_objective = highs.getInfo().objective_function_value;
  HighsLp lp = highs.getLp();
  lp.offset_ = offset;
  highs.passModel(lp);
  highs.run();
  const double offset_optimal_objective =
      highs.getInfo().objective_function_value;
  REQUIRE(objectiveOk(offset + og_optimal_objective, offset_optimal_objective,
                      dev_run));

  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) lp.col_cost_[iCol] *= -1;
  lp.offset_ *= -1;
  lp.sense_ = ObjSense::kMaximize;
  highs.passModel(lp);
  highs.run();
  const double max_offset_optimal_objective =
      highs.getInfo().objective_function_value;
  REQUIRE(objectiveOk(max_offset_optimal_objective, -offset_optimal_objective,
                      dev_run));

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-get-saved-solutions-presolve", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string solution_file = test_name + ".sol";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_improving_solution_save", true);
  highs.setOptionValue("mip_improving_solution_report_sparse", true);
  highs.setOptionValue("mip_improving_solution_file", solution_file);
  // #1724: Add row to the example so that solution is non-zero
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {1};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.num_col_ = 2;
  lp.a_matrix_.num_row_ = 1;
  lp.a_matrix_.start_ = {0, 1, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  highs.passModel(lp);
  highs.run();
  const std::vector<HighsObjectiveSolution> saved_objective_and_solution =
      highs.getSavedMipSolutions();
  const HighsInt num_saved_solution = saved_objective_and_solution.size();
  REQUIRE(num_saved_solution == 1);
  const HighsInt last_saved_solution = num_saved_solution - 1;
  REQUIRE(saved_objective_and_solution[last_saved_solution].objective ==
          highs.getInfo().objective_function_value);
  for (HighsInt iCol = 0; iCol < highs.getLp().num_col_; iCol++)
    REQUIRE(saved_objective_and_solution[last_saved_solution].col_value[iCol] ==
            highs.getSolution().col_value[iCol]);
  std::remove(solution_file.c_str());

  highs.resetThreadScheduler(true);
}

TEST_CASE("IP-infeasible-unbounded", "[highs_test_mip_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  double delta = 0.2;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 0;
  lp.col_cost_ = {-1, 0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  highs.setOptionValue("presolve", kHighsOffString);
  for (HighsInt k = 0; k < 2; k++) {
    for (HighsInt l = 0; l < 2; l++) {
      if (l == 0) {
        // Infeasible
        lp.col_lower_ = {0, delta};
        lp.col_upper_ = {kHighsInf, 1 - delta};
      } else {
        // Unbounded
        lp.col_lower_ = {0, -delta};
        lp.col_upper_ = {kHighsInf, 1 + delta};
      }
      // Solve
      highs.passModel(lp);
      highs.run();
      HighsModelStatus required_model_status;
      if (k == 0) {
        // Presolve off
        if (l == 0) {
          // MIP solver proves infeasiblilty
          required_model_status = HighsModelStatus::kInfeasible;
        } else {
          // Relaxation is unbounded, but origin is feasible
          required_model_status = HighsModelStatus::kUnbounded;
        }
      } else {
        // Presolve on
        if (l == 0) {
          // Inward integer rounding proves infeasiblilty
          required_model_status = HighsModelStatus::kInfeasible;
        } else {
          // Presolve identifies primal infeasible or unbounded
          required_model_status = HighsModelStatus::kUnboundedOrInfeasible;
        }
      }
      if (dev_run)
        printf(
            "For k = %d and l = %d, original bounds on col 1 are [%g, %g]: "
            "model status is \"%s\" and required status is \"%s\"\n",
            int(k), int(l), lp.col_lower_[1], lp.col_upper_[1],
            highs.modelStatusToString(highs.getModelStatus()).c_str(),
            highs.modelStatusToString(required_model_status).c_str());
      REQUIRE(highs.getModelStatus() == required_model_status);
    }
    highs.setOptionValue("presolve", kHighsOnString);
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("IP-with-fract-bounds-no-presolve", "[highs_test_mip_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  // No presolve
  highs.setOptionValue("presolve", kHighsOffString);

  // IP without constraints and fractional bounds on variables
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 0;
  lp.col_cost_ = {1, -2, 3};
  lp.col_lower_ = {2.5, 2.5, 2.5};
  lp.col_upper_ = {6.5, 5.5, 7.5};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger};

  // Solve
  highs.passModel(lp);
  highs.run();

  // Check status and optimal objective value
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(objectiveOk(highs.getInfo().objective_function_value, 2.0, dev_run));

  // Fix an integer variable to a fractional value
  lp.col_upper_[0] = 2.5;

  // Solve again
  highs.passModel(lp);
  highs.run();

  // Infeasible
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);

  highs.resetThreadScheduler(true);
}

/*

TEST_CASE("MIP-2084", "[highs_test_mip_solver]") {
// To be used to debug #2084
  Highs h;
  // No presolve
  h.setOptionValue("output_flag", dev_run);

  // Minimize
  //   3x + y
  // Subject to
  //   47x + 19y = 10000000002226
  //   23x + 57y = 10000000013254
  // General
  //   x y
  // End

  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {3, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {10000000002226, 10000000013254};
  lp.row_upper_ = {10000000002226, 10000000013254};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {47, 23, 19, 57};

  // Solve
  h.passModel(lp);
  h.setOptionValue("presolve", kHighsOffString);
  h.run();
  HighsModelStatus require_model_status = h.getModelStatus();
  if (dev_run)
    printf("Solution is [%24.18g, %24.18g] with status %s\n",
           h.getSolution().col_value[0], h.getSolution().col_value[1],
           h.modelStatusToString(require_model_status).c_str());

  h.clearSolver();

  h.setOptionValue("presolve", "on");
  h.run();
  HighsModelStatus model_status = h.getModelStatus();
  if (dev_run)
    printf("Solution is [%24.18g, %24.18g] with status %s\n",
           h.getSolution().col_value[0], h.getSolution().col_value[1],
           h.modelStatusToString(model_status).c_str());
  REQUIRE(model_status == require_model_status);
}
*/

bool objectiveOk(const double optimal_objective,
                 const double require_optimal_objective, const bool dev_run) {
  double error = std::fabs(optimal_objective - require_optimal_objective) /
                 std::max(1.0, std::fabs(require_optimal_objective));
  bool error_ok = error < 1e-10;
  if (!error_ok && dev_run)
    printf("Objective is %g but require %g (error %g)\n", optimal_objective,
           require_optimal_objective, error);
  return error_ok;
}

bool solutionOk(const std::vector<double> optimal_solution,
                const std::vector<double> require_optimal_solution,
                const double feasibility_tolerance) {
  if (optimal_solution.size() != require_optimal_solution.size()) return false;
  HighsInt num_col = optimal_solution.size();
  for (HighsInt iCol = 0; iCol < num_col; iCol++)
    if (std::fabs(require_optimal_solution[iCol] - optimal_solution[iCol]) >
        feasibility_tolerance)
      return false;
  return true;
}

void solve(Highs& highs, const HighsModelStatus require_model_status,
           std::string presolve) {
  REQUIRE(highs.setOptionValue(kPresolveString, presolve) == HighsStatus::kOk);

  // start from scratch, so that a solution of a previous solve isn't used as a
  // start solution, and the solver data remain available after the solve
  REQUIRE(highs.clearSolver() == HighsStatus::kOk);

  REQUIRE(highs.run() == (require_model_status == HighsModelStatus::kSolveError
                              ? HighsStatus::kError
                              : HighsStatus::kOk));

  REQUIRE(highs.getModelStatus() == require_model_status);

  REQUIRE(highs.resetOptions() == HighsStatus::kOk);

  highs.resetThreadScheduler(true);
}

void solve(Highs& highs, std::string presolve,
           const HighsModelStatus require_model_status,
           const double require_optimal_objective,
           const double require_iteration_count) {
  solve(highs, require_model_status, presolve);
  if (require_model_status == HighsModelStatus::kOptimal)
    REQUIRE(objectiveOk(highs.getInfo().objective_function_value,
                        require_optimal_objective, dev_run));
}

void solve(Highs& highs, std::string presolve,
           const HighsModelStatus require_model_status,
           const std::vector<double> require_optimal_solution) {
  // get the tolerance before solve() resets the options
  const double mip_feasibility_tolerance =
      highs.getOptions().mip_feasibility_tolerance;
  solve(highs, require_model_status, presolve);
  if (require_model_status == HighsModelStatus::kOptimal)
    REQUIRE(solutionOk(highs.getSolution().col_value, require_optimal_solution,
                       mip_feasibility_tolerance));
}

void distillationMIP(Highs& highs) {
  SpecialLps special_lps;
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  special_lps.distillationMip(lp, require_model_status, optimal_objective);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  // Presolve doesn't reduce the LP
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

void rowlessMIP(Highs& highs) {
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  lp.num_col_ = 2;
  lp.num_row_ = 0;
  lp.col_cost_ = {1, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.a_matrix_.start_ = {0, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.sense_ = ObjSense::kMinimize;
  lp.offset_ = 0;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  require_model_status = HighsModelStatus::kOptimal;
  optimal_objective = -1.0;
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  // Presolve reduces the LP to empty
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
}

void rowlessMIP1(Highs& highs) {
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  lp.num_col_ = 2;
  lp.num_row_ = 0;
  lp.col_cost_ = {1, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.a_matrix_.start_ = {0, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.sense_ = ObjSense::kMinimize;
  lp.offset_ = 0;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  require_model_status = HighsModelStatus::kOptimal;
  optimal_objective = -1.0;
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  // Presolve reduces the LP to empty
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  // solve(highs, kHighsOffString, require_model_status, optimal_objective);
}

void rowlessMIP2(Highs& highs) {
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  lp.num_col_ = 2;
  lp.num_row_ = 0;
  lp.col_cost_ = {1, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.a_matrix_.start_ = {0, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.sense_ = ObjSense::kMinimize;
  lp.offset_ = 0;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  require_model_status = HighsModelStatus::kOptimal;
  optimal_objective = -1.0;
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  // Presolve reduces the LP to empty
  // solve(highs, kHighsOnString, require_model_status, optimal_objective);
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2122", "[highs_test_mip_solver]") {
  std::string filename = std::string(HIGHS_DIR) + "/check/instances/2122.lp";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -187612.944194;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2171", "[highs_test_mip_solver]") {
  std::string filename = std::string(HIGHS_DIR) + "/check/instances/2171.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -22375.7585461;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2204", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-2204.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 6.0;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("zi-round-and-shifting-heuristics", "[highs_test_mip_solver]") {
  std::string model_file = std::string(HIGHS_DIR) + "/check/instances/rgn.mps";

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  // Enable both heuristics
  highs.setOptionValue("mip_heuristic_run_zi_round", true);
  highs.setOptionValue("mip_heuristic_run_shifting", true);
  highs.readModel(model_file);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 82.19999924;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("no-analytic-centre", "[highs_test_mip_solver]") {
  // Issue #3761: switching off mip_find_analytic_centre means the analytic
  // centre is not computed
  std::string model_file = std::string(HIGHS_DIR) + "/check/instances/rgn.mps";

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_find_analytic_centre", false);
  highs.readModel(model_file);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 82.19999924;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2290", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-2290.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -1.6666666666;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2409", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {-1, 1};
  lp.col_lower_ = {-kHighsInf, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {0.1, 0.1};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {-1, 1, 1, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 0.1;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  if (dev_run) printf("Testing that presolve reduces the problem to empty\n");
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() ==
          HighsPresolveStatus::kReducedToEmpty);

  if (dev_run)
    printf(
        "\nTesting that with presolve the correct optimal objective is "
        "found\n");
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  highs.clearSolver();
  highs.setOptionValue("output_flag", dev_run);
  if (dev_run)
    printf(
        "\nTesting that without presolve the correct optimal objective is "
        "found\n");
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2432", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {-93, 25, 17};
  lp.col_lower_ = {-100, -100, -100};
  lp.col_upper_ = {120, 10, 0};
  lp.row_lower_ = {3994.5, -4878.3, -4930};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 3, 6, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-89, -0.1, -8.6, -40.7, 77.2, -6.5, -12, -23.7, 72.78};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -3777.57124352;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  if (dev_run) printf("Testing that presolve reduces the problem\n");
  REQUIRE(highs.presolve() == HighsStatus::kOk);
  REQUIRE(highs.getModelPresolveStatus() == HighsPresolveStatus::kReduced);

  if (dev_run)
    printf(
        "\nTesting that with presolve the correct optimal objective is "
        "found\n");
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  highs.clearSolver();
  highs.setOptionValue("output_flag", dev_run);
  if (dev_run)
    printf(
        "\nTesting that without presolve the correct optimal objective is "
        "found\n");
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
}

TEST_CASE("mip-lp-solver-string", "[highs_test_mip_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue(kMipLpSolverString, "fred") == HighsStatus::kError);
  REQUIRE(h.setOptionValue(kMipLpSolverString, kHighsChooseString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipLpSolverString, kSimplexString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipLpSolverString, kIpmString) == HighsStatus::kOk);

#ifdef HIPO
  REQUIRE(h.setOptionValue(kMipLpSolverString, kHipoString) ==
          HighsStatus::kOk);
#else
  REQUIRE(h.setOptionValue(kMipLpSolverString, kHipoString) ==
          HighsStatus::kError);
#endif

  REQUIRE(h.setOptionValue(kMipLpSolverString, kIpxString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipLpSolverString, kPdlpString) ==
          HighsStatus::kError);

  REQUIRE(h.setOptionValue(kMipIpmSolverString, "fred") == HighsStatus::kError);
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kHighsChooseString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kSimplexString) ==
          HighsStatus::kError);
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kIpmString) ==
          HighsStatus::kOk);

#ifdef HIPO
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kHipoString) ==
          HighsStatus::kOk);
#else
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kHipoString) ==
          HighsStatus::kError);
#endif

  REQUIRE(h.setOptionValue(kMipIpmSolverString, kIpxString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kPdlpString) ==
          HighsStatus::kError);
}

TEST_CASE("mip-lp-solver", "[highs_test_mip_solver]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/flugpl.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  const bool just_hipo_test = false;
  if (!just_hipo_test) {
    REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

    REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue(kMipLpSolverString, kIpxString) ==
            HighsStatus::kOk);
    REQUIRE(h.setOptionValue(kMipIpmSolverString, kIpxString) ==
            HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  }
#ifdef HIPO
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipLpSolverString, kHipoString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kMipIpmSolverString, kHipoString) ==
          HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
#endif
}

/*

TEST_CASE("mip-sub-solver-time", "[highs_test_mip_solver]") {
  const std::string model = "flugpl";  //"rgn"; //
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("highs_analysis_level", kHighsAnalysisLevelMipTime);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
}
*/

TEST_CASE("mip-time-limit-in-randomized-rounding", "[highs_test_mip_solver]") {
  // Randomized rounding fixes one integer column after another, and propagates
  // after each. The first row holds all binaries, and two columns without an
  // upper bound, so for each binary that is fixed the whole row is read again.
  // This used to go on until the last binary, long after the time limit
  const HighsInt num_binary = 30000;
  const HighsInt num_cover = 100;
  HighsRandom random(1);
  HighsLp lp;
  lp.num_col_ = num_binary + 2;
  lp.num_row_ = 1 + num_cover;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0};
  auto add_column = [&](const double cost, const double upper,
                        const HighsVarType type, const double value) {
    lp.col_cost_.push_back(cost);
    lp.col_lower_.push_back(0);
    lp.col_upper_.push_back(upper);
    lp.integrality_.push_back(type);
    lp.a_matrix_.index_.push_back(0);
    lp.a_matrix_.value_.push_back(value);
    if (type == HighsVarType::kInteger) {
      lp.a_matrix_.index_.push_back(1 + random.integer(num_cover));
      lp.a_matrix_.value_.push_back(1 + random.integer(9));
    }
    lp.a_matrix_.start_.push_back(
        static_cast<HighsInt>(lp.a_matrix_.index_.size()));
  };
  for (HighsInt iCol = 0; iCol < num_binary; iCol++) {
    const double cost = 1 + random.integer(99);
    add_column(cost, 1, HighsVarType::kInteger, 1 + random.integer(99));
  }
  add_column(0.001, kHighsInf, HighsVarType::kContinuous, 1);
  add_column(0.001, kHighsInf, HighsVarType::kContinuous, -1);
  lp.row_lower_.assign(lp.num_row_, 50);
  lp.row_upper_.assign(lp.num_row_, kHighsInf);
  lp.row_lower_[0] = 0;
  lp.row_upper_[0] = 0;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("time_limit", 1.0);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  highs.run();
  // This leaves 4 s for a slow machine
  REQUIRE(highs.getRunTime() < 5);
  highs.resetThreadScheduler(true);
}

TEST_CASE("get-fixed-lp", "[highs_test_mip_solver]") {
  std::string model = "avgas";
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  HighsLp fixed_lp;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.getFixedLp(fixed_lp) == HighsStatus::kError);

  model = "flugpl";
  model_file = std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.getFixedLp(fixed_lp) == HighsStatus::kError);

  REQUIRE(h.run() == HighsStatus::kOk);
  double mip_optimal_objective = h.getInfo().objective_function_value;
  HighsSolution solution = h.getSolution();

  // Transform the incumbent MIP into the fixed LP
  HighsLp mip = h.getLp();
  std::vector<HighsInt> col_set;
  std::vector<double> fixed_value;
  for (HighsInt iCol = 0; iCol < mip.num_col_; iCol++) {
    if (mip.integrality_[iCol] == HighsVarType::kInteger) {
      col_set.push_back(iCol);
      fixed_value.push_back(solution.col_value[iCol]);
    }
  }
  h.clearIntegrality();
  HighsInt num_set_entries = col_set.size();
  h.changeColsBounds(num_set_entries, col_set.data(), fixed_value.data(),
                     fixed_value.data());
  h.setOptionValue(kPresolveString, kHighsOffString);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(std::abs(h.getInfo().objective_function_value -
                   mip_optimal_objective) < double_equal_tolerance);
  // In calling changeColsBounds, the incumbent solution was always
  // cleared, so there was no information from which to construct an
  // advanced basis. Hence simplex starts from a logical basis and
  // requires a positive number of iterations (#2556)
  //
  // Before code to retain solution if changing the bounds and
  // solution remains feasible
  //
  //  REQUIRE(h.getInfo().simplex_iteration_count > 0);
  REQUIRE(h.getInfo().simplex_iteration_count == 0);

  // Now, passing the MIP solution, there is information from which to
  // construct an advanced basis. In the case of flugpl, this is
  // optimal, so no simplex iterations are required
  h.clearSolver();
  h.setSolution(solution);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(std::abs(h.getInfo().objective_function_value -
                   mip_optimal_objective) < double_equal_tolerance);
  REQUIRE(h.getInfo().simplex_iteration_count == 0);

  // Now re-load the MIP, re-solve, and get the fixed LP
  REQUIRE(h.passModel(mip) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);

  // REQUIRE(h.getInfo().objective_function_value == mip_optimal_objective);
  REQUIRE(objectiveOk(mip_optimal_objective,
                      h.getInfo().objective_function_value, dev_run));

  REQUIRE(h.getFixedLp(fixed_lp) == HighsStatus::kOk);

  REQUIRE(h.passModel(fixed_lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(std::abs(h.getInfo().objective_function_value -
                   mip_optimal_objective) < double_equal_tolerance);

  // Now run from saved solution (without presolve)
  h.clearSolver();
  h.setSolution(solution);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(std::abs(h.getInfo().objective_function_value -
                   mip_optimal_objective) < double_equal_tolerance);
  REQUIRE(h.getInfo().simplex_iteration_count == 0);

  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  // Perturb one of the integer variables for code coverage of
  // warning: makes fixed LP of flugpl infeasible
  std::vector<HighsVarType> integrality = h.getLp().integrality_;
  for (HighsInt iCol = 0; iCol < fixed_lp.num_col_; iCol++) {
    if (integrality[iCol] != HighsVarType::kContinuous) {
      solution.col_value[iCol] -= 0.01;
      break;
    }
  }

  REQUIRE(h.run() == HighsStatus::kOk);
  h.setSolution(solution);

  REQUIRE(h.getFixedLp(fixed_lp) == HighsStatus::kWarning);

  REQUIRE(h.passModel(fixed_lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);

  h.resetThreadScheduler(true);
}

TEST_CASE("get-presolved-mip", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 1, 1};
  lp.col_lower_ = {0, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  lp.row_lower_ = {2, 6, 8};
  lp.row_upper_ = {2, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {1, 1, 1, 1, -1, 2, 1, 3, -1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // Code coverage of highsVarTypeToString for all cases
  HighsLogOptions log_options = h.getOptions().log_options;
  for (HighsInt iVarType = -1;
       iVarType < HighsInt(HighsVarType::kImplicitInteger) + 2; iVarType++)
    highsLogUser(log_options, HighsLogType::kInfo, "Variable type %2d is %s\n",
                 int(iVarType), highsVarTypeToString(iVarType).c_str());
  h.passModel(lp);
  h.presolve();
  // Presolved MIP has an implied integer, so this tests passing such
  HighsLp presolved_lp = h.getPresolvedModel().lp_;
  h.run();
  const double lp_objective_value = h.getObjectiveValue();
  h.passModel(presolved_lp);
  h.run();
  const double presolved_lp_objective_value = h.getObjectiveValue();
  REQUIRE(presolved_lp_objective_value == lp_objective_value);
  h.resetThreadScheduler(true);
}

TEST_CASE("get-fixed-lp-semi", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 3, 1, 2};
  lp.col_lower_ = {0, 0, 1, 1};
  lp.col_upper_ = {1, 1, 3, 5};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kSemiContinuous, HighsVarType::kSemiInteger};
  lp.row_lower_ = {4, 10};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 1, 2, 1, 3, 1, 4, 5, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue(kPresolveString, kHighsOffString);
  // Code coverage of highsVarTypeToString for four main types
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++)
    highsLogUser(h.getOptions().log_options, HighsLogType::kInfo,
                 "Column %d is of type %s\n", int(iCol),
                 highsVarTypeToString(lp.integrality_[iCol]).c_str());
  h.passModel(lp);
  h.run();
  double mip_optimal_objective = h.getInfo().objective_function_value;
  HighsSolution solution = h.getSolution();
  HighsLp fixed_lp;
  REQUIRE(h.getFixedLp(fixed_lp) == HighsStatus::kOk);

  REQUIRE(h.passModel(fixed_lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);

  REQUIRE(h.getInfo().objective_function_value == mip_optimal_objective);
  h.resetThreadScheduler(true);
}

TEST_CASE("row-fixed-lp", "[highs_test_mip_solver]") {
  std::string model = "flugpl";
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  double mip_optimal_objective = h.getInfo().objective_function_value;
  HighsSolution solution = h.getSolution();

  HighsLp lp = h.getLp();
  h.clearIntegrality();
  h.changeRowsBounds(0, lp.num_row_ - 1, solution.row_value.data(),
                     solution.row_value.data());
  h.setOptionValue(kPresolveString, kHighsOffString);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().objective_function_value <=
          mip_optimal_objective + double_equal_tolerance);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-2585", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-2585.lp";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -175.91;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2173", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-2173.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -26770.8075489;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("parallel-mip-determinism", "[highs_test_mip_solver]") {
  std::string filename = std::string(HIGHS_DIR) + "/check/instances/bell5.mps";
  HighsInt num_runs = 6;
  std::vector<HighsInt> lp_iters(num_runs);
  for (HighsInt i = 0; i < num_runs; i++) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_rel_gap", 0);
    highs.setOptionValue("threads", 2);
    highs.setOptionValue("parallel", kHighsOnString);
    if (i % 2 == 0) highs.setOptionValue("mip_search_simulate_concurrency", 1);
    highs.readModel(filename);
    const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
    const double optimal_objective = 8966406.491519;
    solve(highs, kHighsOffString, require_model_status, optimal_objective);
    lp_iters[i] = highs.getInfo().simplex_iteration_count;
    if (i > 0) {
      REQUIRE(lp_iters[i] == lp_iters[0]);
    }
  }
}

TEST_CASE("issue-2957", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 2};
  lp.col_lower_ = {0, 8};
  lp.col_upper_ = {20, 20};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {20.1};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.passModel(lp);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 28.2;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-2975", "[highs_test_mip_solver]") {
  //   min  2*b + 99999*y
  //   s.t. a + b = 10
  //        a - 100*y <= 0
  //        a, b >= 0;  y binary
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsInt a = 0;
  HighsInt b = 1;
  HighsInt y = 2;
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1};
  lp.col_cost_ = {0, 2, 99999};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {10, -kHighsInf};
  lp.row_upper_ = {10, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {a, b, a, y};
  lp.a_matrix_.value_ = {1, 1, 1, -100};
  highs.passModel(lp);
  highs.run();
  REQUIRE(highs.getInfo().objective_function_value == 20);
  REQUIRE(highs.getSolution().col_value[y] == 0.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3118", "[highs_test_mip_solver]") {
  const double M = 1e10;
  //   min    x +   y
  //   s.t.   x + M*y = 1
  //        M*x +   y = 1
  //          x, y binary
  //   Initial "solution" x = y = 1/M
  //
  // This problem is found infeasible in presolve, but the point x = y
  // = 1/M is integer feasible to within the tolerances, so is
  // acccepted as an optimal solution to the problem
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);

  HighsInt x = 0;
  HighsInt y = 1;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_lower_ = {0., 0.};
  lp.col_upper_ = {1., 1.};
  lp.col_cost_ = {1., 1.};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {1., 1.};
  lp.row_upper_ = {1., 1.};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {x, y, x, y};
  lp.a_matrix_.value_ = {1., M, M, 1};
  highs.passModel(lp);

  std::vector<double> solution_values(lp.num_col_, 1 / M);
  highs.setSolution(2, nullptr, solution_values.data());

  // The reduced MIP has bounds [1, 0] on column 1, so the start
  // solution is trivially infeasible in the presolved space
  highs.run();
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(2 / M - highs.getInfo().objective_function_value) < 1e-9);
  if (dev_run) highs.writeSolution("", 1);

  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3118a", "[highs_test_mip_solver]") {
  const double M = 1e10;
  //   max f = x
  //   s.t.    x - M*y  = -1
  //           x       <=  b
  //           x, y integer in [0, 2]x[0, 1]
  //
  // The MIP is not feasible over the integers for any b
  //
  // With initial "solution" x = 0; y = 1/M
  //
  // For b = 0: (0, 1/M) with f = 0 is the only feasible solution of
  // the relaxation, and it's also feasible for the MIP, so claiming
  // it is optimal when presolve identifies infeasibility is clearly
  // justified
  //
  // For b = 1: (1, 2/M) with f = 1 is the optimal solution of the
  // relaxation, and it's also feasible for the MIP. However, claiming
  // that the initial "solution" (0, 1/M) with f = 0 is optimal when
  // presolve identifies infeasibility is still justified, because
  // it's a point that is feasible for a MIP that is deemed infeasible
  // by presolve
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);

  HighsInt x = 0;
  HighsInt y = 1;
  HighsLp lp;
  lp.sense_ = ObjSense::kMaximize;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {2, 1};
  lp.col_cost_ = {1, 0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-1, -kHighsInf};
  lp.row_upper_ = {-1, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 3};
  lp.a_matrix_.index_ = {x, y, x};
  lp.a_matrix_.value_ = {1., -M, 1};

  for (HighsInt k = 0; k < 2; k++) {
    HighsInt b = k == 0 ? 0 : 1;
    lp.row_upper_[1] = b;

    highs.passModel(lp);

    // Solve as MIP
    if (dev_run)
      printf("================\nCase b = %d (MIP)\n================\n", int(b));
    highs.setOptionValue("solve_relaxation", false);
    std::vector<double> solution_values = {0, 1 / M};
    highs.setSolution(2, nullptr, solution_values.data());

    // The reduced MIP has bounds [1, 0] on column 1, so the start
    // solution is trivially infeasible in the presolved space
    highs.run();
    if (dev_run) highs.writeSolution("", 1);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);

    // Solve as LP
    if (dev_run)
      printf("===============\nCase b = %d (LP)\n===============\n", int(b));
    highs.setOptionValue("solve_relaxation", true);
    highs.clearSolver();
    highs.run();
    highs.writeSolution("", 1);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    double lp_objective_value = highs.getInfo().objective_function_value;

    solution_values = highs.getSolution().col_value;
    highs.setSolution(2, nullptr, solution_values.data());

    bool valid, integral, feasible;
    REQUIRE(highs.assessPrimalSolution(valid, integral, feasible) ==
            HighsStatus::kOk);
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-equality-clique-fixing", "[highs_test_mip_solver]") {
  // Regression test: when an equality clique has all but one variable fixed,
  // the last active variable must be fixed before the clique is removed.
  const HighsInt ncols = 5;
  HighsLp lp;
  lp.num_col_ = ncols;
  lp.num_row_ = 0;
  lp.col_cost_.assign(ncols, 0.0);
  lp.col_lower_.assign(ncols, 0.0);
  lp.col_upper_.assign(ncols, 1.0);
  lp.integrality_.assign(ncols, HighsVarType::kInteger);
  lp.a_matrix_.start_.assign(ncols + 1, 0);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsCliqueTable& cliquetable = mipsolver.mipdata_->cliquetable;
  HighsDomain& domain = mipsolver.mipdata_->getDomain();

  // Add equality clique: x0 + x1 + x2 + x3 + x4 = 1
  HighsCliqueTable::CliqueVar clique[] = {
      {0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1}};
  cliquetable.doAddClique(clique, 5, true);

  // Fix x0..x3 = 0 via vertexInfeasible (simulates what cleanupFixed does)
  for (HighsInt i = 0; i < 4; i++) {
    domain.fixCol(i, 0.0);
    cliquetable.vertexInfeasible(domain, i, 1);
  }

  // The last variable x4 must now be fixed to 1
  REQUIRE(domain.isFixed(4));
  REQUIRE(domain.col_lower_[4] == 1.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-equality-clique-fixing-to-zero", "[highs_test_mip_solver]") {
  // Same as above but with val=0 clique entries: the active value is 0.
  // Fixing all but one variable to 1 (inactive) should fix the last to 0.
  const HighsInt ncols = 5;
  HighsLp lp;
  lp.num_col_ = ncols;
  lp.num_row_ = 0;
  lp.col_cost_.assign(ncols, 0.0);
  lp.col_lower_.assign(ncols, 0.0);
  lp.col_upper_.assign(ncols, 1.0);
  lp.integrality_.assign(ncols, HighsVarType::kInteger);
  lp.a_matrix_.start_.assign(ncols + 1, 0);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsCliqueTable& cliquetable = mipsolver.mipdata_->cliquetable;
  HighsDomain& domain = mipsolver.mipdata_->getDomain();

  // Add equality clique with val=0: (1-x0) + (1-x1) + ... + (1-x4) = 1
  HighsCliqueTable::CliqueVar clique[] = {
      {0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}};
  cliquetable.doAddClique(clique, 5, true);

  // Fix x0..x3 = 1 via vertexInfeasible (makes their val=0 entry infeasible)
  for (HighsInt i = 0; i < 4; i++) {
    domain.fixCol(i, 1.0);
    cliquetable.vertexInfeasible(domain, i, 0);
  }

  // The last variable x4 must now be fixed to 0
  REQUIRE(domain.isFixed(4));
  REQUIRE(domain.col_upper_[4] == 0.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("MIP-clique-table-duplicate-size-two-cliques",
          "[highs_test_mip_solver]") {
  // the clique table may contain several size-two cliques on the same edge;
  // removing one of them must not hide the edge of the others
  HighsCliqueTable::CliqueVar edge[] = {{0, 1}, {1, 1}};
  HighsCliqueTable::CliqueVar otherEdge[] = {{0, 1}, {2, 1}};

  // remove the clique added last
  {
    HighsCliqueTable cliquetable(3);
    cliquetable.doAddClique(edge, 2);
    cliquetable.doAddClique(edge, 2);
    REQUIRE(cliquetable.numCliques() == 2);
    cliquetable.removeClique(1);
    REQUIRE(cliquetable.haveCommonClique(edge[0], edge[1]));
    cliquetable.removeClique(0);
    REQUIRE(!cliquetable.haveCommonClique(edge[0], edge[1]));
  }

  // remove the clique added first
  {
    HighsCliqueTable cliquetable(3);
    cliquetable.doAddClique(edge, 2);
    cliquetable.doAddClique(otherEdge, 2);
    cliquetable.doAddClique(edge, 2);
    cliquetable.removeClique(0);
    REQUIRE(cliquetable.haveCommonClique(edge[0], edge[1]));
    REQUIRE(cliquetable.haveCommonClique(otherEdge[0], otherEdge[1]));
    cliquetable.removeClique(2);
    REQUIRE(!cliquetable.haveCommonClique(edge[0], edge[1]));
    REQUIRE(cliquetable.haveCommonClique(otherEdge[0], otherEdge[1]));
  }
}

TEST_CASE("issue-3170", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3170.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -21446579.3647;
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
  highs.setOptionValue("output_flag", dev_run);
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-3171", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3171.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 42215.5250005;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-3262", "[highs_test_mip_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);

  HighsLp lp;
  lp.sense_ = ObjSense::kMinimize;
  lp.num_col_ = 2;
  lp.num_row_ = 3;
  lp.col_lower_ = {-kHighsInf, -kHighsInf};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.col_cost_ = {0., 0.};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {1., -kHighsInf, 1.};
  lp.row_upper_ = {kHighsInf, 307., kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-100., 1., -1., 1., -1.};

  highs.passModel(lp);
  highs.setOptionValue(kPresolveString, kHighsOffString);

  REQUIRE_NOTHROW(highs.run());

  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-2900", "[highs_test_mip_solver]") {
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-2900.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 294856559.369;
  solve(highs, kHighsOffString, require_model_status, optimal_objective);
  highs.setOptionValue("output_flag", dev_run);
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("redcost-fixing-large-bounds", "[highs_test_mip_solver]") {
  // Regression: addRootRedcost must not stall when an integer variable
  // has a finite bound exceeding kHighsIInf (e.g. 1e19 > 9.2e18), and must
  // not cast bounds outside the range of HighsInt (undefined behaviour)
  auto getLurkingBounds = [&](double lower, double upper, double redcost) {
    HighsLp lp;
    lp.num_col_ = 1;
    lp.num_row_ = 0;
    lp.sense_ = ObjSense::kMinimize;
    lp.offset_ = 0;
    lp.col_cost_ = {redcost};
    lp.col_lower_ = {lower};
    lp.col_upper_ = {upper};
    lp.integrality_ = {HighsVarType::kInteger};
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.start_ = {0, 0};

    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.passModel(lp);

    HighsCallback callback(&highs);
    const HighsOptions& options = highs.getOptions();
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, options, lp, solution);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    mipsolver.mipdata_->feastol = 1e-6;
    mipsolver.mipdata_->lower_bound = 0.0;
    mipsolver.mipdata_->setupDomainPropagation();
    mipsolver.mipdata_->integral_cols.push_back(0);

    std::vector<double> lpredcost = {redcost};
    double lpobjective = 0.0;

    mipsolver.mipdata_->redcostfixing.addRootRedcost(mipsolver, lpredcost,
                                                     lpobjective);

    return mipsolver.mipdata_->redcostfixing.getLurkingBounds(
        mipsolver, mipsolver.mipdata_->getDomain());
  };

  // 1. finite bounds: lurking bounds lie between the bounds
  auto lurkingBounds = getLurkingBounds(0.0, 10.0, 1.0);
  REQUIRE(!lurkingBounds.empty());
  for (const auto& lurkingBound : lurkingBounds) {
    REQUIRE(lurkingBound.second.boundtype == HighsBoundType::kUpper);
    REQUIRE(lurkingBound.second.boundval >= 0.0);
    REQUIRE(lurkingBound.second.boundval <= 9.0);
  }
  lurkingBounds = getLurkingBounds(-10.0, 0.0, -1.0);
  REQUIRE(!lurkingBounds.empty());
  for (const auto& lurkingBound : lurkingBounds) {
    REQUIRE(lurkingBound.second.boundtype == HighsBoundType::kLower);
    REQUIRE(lurkingBound.second.boundval >= -9.0);
    REQUIRE(lurkingBound.second.boundval <= 0.0);
  }

  // 2. other bound exceeding kHighsIInf: treated as infinite
  REQUIRE(!getLurkingBounds(0.0, 1e19, 1.0).empty());
  REQUIRE(!getLurkingBounds(-1e19, 0.0, -1.0).empty());

  // 3. bound that cannot be handled (too large for HighsInt or for the
  // integer arithmetic, or infinite): no lurking bounds
  REQUIRE(getLurkingBounds(1e16, 1e19, 1.0).empty());
  REQUIRE(getLurkingBounds(-1e19, -1e16, -1.0).empty());
  REQUIRE(getLurkingBounds(-kHighsInf, 0.0, 1.0).empty());
  REQUIRE(getLurkingBounds(0.0, kHighsInf, -1.0).empty());

  // 4. bound close to kHighsIInf and other bound treated as infinite:
  // lurking bounds stay in the range of HighsInt (none for 64-bit HighsInt,
  // since the bound is too large)
  for (const auto& lurkingBound :
       getLurkingBounds(static_cast<double>(kHighsIInf - 10), 1e19, 1.0))
    REQUIRE(lurkingBound.second.boundval <= static_cast<double>(kHighsIInf));
  for (const auto& lurkingBound :
       getLurkingBounds(-1e19, -static_cast<double>(kHighsIInf - 10), -1.0))
    REQUIRE(lurkingBound.second.boundval >= -static_cast<double>(kHighsIInf));
}

TEST_CASE("pr-3261", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {2, 2};
  lp.col_lower_ = {0, 2};
  lp.col_upper_ = {1, 3};
  lp.row_lower_ = {0};
  lp.row_upper_ = {7};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {2, 2};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kSemiContinuous};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 7.0;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("pr-3260", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0};
  lp.col_lower_ = {0, 0, -3};
  lp.col_upper_ = {0, 1, 0};
  lp.row_lower_ = {-1, -1};
  lp.row_upper_ = {-1, -1};
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 1, 1, 1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 0.0;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("dual-fix-probing-nonzero-cost", "[highs_test_mip_solver]") {
  // Probing x=1 makes rows 0,1 redundant, removing all lower locks on y.
  // Since y has positive cost, dual fix probing fixes y=0 during x=1 probe.
  // Probing x=0 propagates y=2 from rows 0,1,2.  Merging gives y=2-2x
  // substitution, incrementing numReductions.
  //
  // Rows:  x + y >= 1    (lower lock on y)
  //       2x + y >= 2    (lower lock on y)
  //      -2x + y <= 2    (upper lock on y)
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 3;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {0.0, 1.0};
  lp.col_lower_ = {0.0, 0.0};
  lp.col_upper_ = {1.0, 10.0};
  lp.row_lower_ = {1.0, 2.0, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, 2.0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = 2;
  lp.a_matrix_.num_row_ = 3;
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {1.0, 2.0, -2.0, 1.0, 1.0, 1.0};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsDomain& domain = mipsolver.mipdata_->getDomain();
  HighsImplications& implications = mipsolver.mipdata_->implications;

  domain.getDualFixProbingPropagation().recomputeLocks();
  domain.setDualFixProbingActive(true);

  HighsInt numBoundChgs = 0;
  implications.runProbing(0, numBoundChgs);

  domain.setDualFixProbingActive(false);
  domain.propagate();

  REQUIRE(!domain.infeasible());
  // Merging up/down implications yields substitution y = 2 - 2x
  REQUIRE(numBoundChgs > 0);
  REQUIRE(implications.substitutions.size() == 1);
  REQUIRE(implications.substitutions[0].substcol == 1);
  REQUIRE(implications.substitutions[0].staycol == 0);
  REQUIRE(implications.substitutions[0].offset == 2.0);
  REQUIRE(implications.substitutions[0].scale == -2.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-fix-probing-tentative-global-fix", "[highs_test_mip_solver]") {
  // Probing x in either direction forces k=0 via propagation.
  // The tentative clique mechanism should detect this and globally fix k=0.
  //
  // Rows:  x + k + z <= 1   (x=1 forces k+z <= 0 => k=0)
  //       -x + k + z <= 0   (x=0 forces k+z <= 0 => k=0)
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {0.0, 0.0, 0.0};
  lp.col_lower_ = {0.0, 0.0, 0.0};
  lp.col_upper_ = {1.0, 1.0, 1.0};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {1.0, 0.0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = 3;
  lp.a_matrix_.num_row_ = 2;
  // col 0 (x): row 0 coeff 1, row 1 coeff -1
  // col 1 (k): row 0 coeff 1, row 1 coeff 1
  // col 2 (z): row 0 coeff 1, row 1 coeff 1
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {1.0, -1.0, 1.0, 1.0, 1.0, 1.0};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsDomain& domain = mipsolver.mipdata_->getDomain();
  HighsImplications& implications = mipsolver.mipdata_->implications;

  domain.getDualFixProbingPropagation().recomputeLocks();
  domain.setDualFixProbingActive(true);

  HighsInt numBoundChgs = 0;
  implications.runProbing(0, numBoundChgs);

  domain.setDualFixProbingActive(false);
  domain.propagate();

  REQUIRE(!domain.infeasible());
  // k (col 1) globally fixed to 0 by tentative clique mechanism
  REQUIRE(domain.isFixed(1));
  REQUIRE(domain.col_lower_[1] == 0.0);
  REQUIRE(domain.col_upper_[1] == 0.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-fix-probing-tentative-clique-complement",
          "[highs_test_mip_solver]") {
  // Complement case: x=1 fixes k=0 via propagation (safe implication),
  // x=0 fixes k=1 via zero-cost lock removal (unsafe, only tentative).
  // The tentative clique mechanism discovers x + k = 1.
  //
  // Cols: x binary (0), k binary (1, cost 0), y continuous [0,10] (2)
  // Rows: x + k <= 1        (upper lock on k; propagation: x=1 => k=0)
  //       k + y >= 0.5      (lower lock on k; not redundant before zero-cost
  //       fix)
  //
  // x=1: propagation from R0 fixes k=0 (safe).
  // x=0: R0 max activity = 0+1 = 1 <= 1 => RHS redundant, upper lock removed.
  //      All upper locks gone, cost=0 => zero-cost fix k=1 (unsafe).
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {0.0, 0.0, 0.0};
  lp.col_lower_ = {0.0, 0.0, 0.0};
  lp.col_upper_ = {1.0, 1.0, 10.0};
  lp.row_lower_ = {-kHighsInf, 0.5};
  lp.row_upper_ = {1.0, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = 3;
  lp.a_matrix_.num_row_ = 2;
  // col 0 (x): row 0 coeff 1
  // col 1 (k): row 0 coeff 1, row 1 coeff 1
  // col 2 (y): row 1 coeff 1
  lp.a_matrix_.start_ = {0, 1, 3, 4};
  lp.a_matrix_.index_ = {0, 0, 1, 1};
  lp.a_matrix_.value_ = {1.0, 1.0, 1.0, 1.0};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsDomain& domain = mipsolver.mipdata_->getDomain();
  HighsImplications& implications = mipsolver.mipdata_->implications;
  HighsCliqueTable& cliquetable = mipsolver.mipdata_->cliquetable;

  domain.getDualFixProbingPropagation().recomputeLocks();
  domain.setDualFixProbingActive(true);

  HighsInt numBoundChgs = 0;
  implications.runProbing(0, numBoundChgs);

  domain.setDualFixProbingActive(false);
  domain.propagate();

  REQUIRE(!domain.infeasible());
  // k (col 1) substituted by complement of x: k = 1 - x
  const auto* subst = cliquetable.getSubstitution(1);
  REQUIRE(subst != nullptr);
  REQUIRE(subst->substcol == 1);
  REQUIRE(subst->replace.col == 0);
  REQUIRE(subst->replace.val == 0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-fix-probing-tentative-clique-equivalence",
          "[highs_test_mip_solver]") {
  // Equivalence case: x=1 fixes k=1 via propagation (safe implication),
  // x=0 fixes k=0 via zero-cost lock removal (unsafe, only tentative).
  // The tentative clique mechanism discovers x = k.
  //
  // Cols: x binary (0), k binary (1, cost 0), y continuous [0,10] (2)
  // Rows: -x + k >= 0       (lower lock on k; propagation: x=1 => k>=1 => k=1)
  //        k + y <= 10.5    (upper lock on k; not redundant before zero-cost
  //        fix)
  //
  // x=1: propagation from R0 fixes k=1 (safe).
  // x=0: R0 min activity = 0+0 = 0 >= 0 => LHS redundant, lower lock removed.
  //      All lower locks gone, cost=0 => zero-cost fix k=0 (unsafe).
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {0.0, 0.0, 0.0};
  lp.col_lower_ = {0.0, 0.0, 0.0};
  lp.col_upper_ = {1.0, 1.0, 10.0};
  lp.row_lower_ = {0.0, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 10.5};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = 3;
  lp.a_matrix_.num_row_ = 2;
  // col 0 (x): row 0 coeff -1
  // col 1 (k): row 0 coeff 1, row 1 coeff 1
  // col 2 (y): row 1 coeff 1
  lp.a_matrix_.start_ = {0, 1, 3, 4};
  lp.a_matrix_.index_ = {0, 0, 1, 1};
  lp.a_matrix_.value_ = {-1.0, 1.0, 1.0, 1.0};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();

  HighsDomain& domain = mipsolver.mipdata_->getDomain();
  HighsImplications& implications = mipsolver.mipdata_->implications;
  HighsCliqueTable& cliquetable = mipsolver.mipdata_->cliquetable;

  domain.getDualFixProbingPropagation().recomputeLocks();
  domain.setDualFixProbingActive(true);

  HighsInt numBoundChgs = 0;
  implications.runProbing(0, numBoundChgs);

  domain.setDualFixProbingActive(false);
  domain.propagate();

  REQUIRE(!domain.infeasible());
  // k (col 1) substituted by x: k = x
  const auto* subst = cliquetable.getSubstitution(1);
  REQUIRE(subst != nullptr);
  REQUIRE(subst->substcol == 1);
  REQUIRE(subst->replace.col == 0);
  REQUIRE(subst->replace.val == 1);

  highs.resetThreadScheduler(true);
}

TEST_CASE("presolve-free-integer-column", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 2;
  lp.col_cost_ = {-50, 0, 0, -3, 5, 0};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, 0, 0, -3};
  lp.col_upper_ = {9, kHighsInf, kHighsInf, 6, 1, 6};
  lp.row_lower_ = {-kHighsInf, -2};
  lp.row_upper_ = {-6, -2};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 3, 4, 5, 6, 7};
  lp.a_matrix_.index_ = {1, 0, 1, 1, 1, 1, 0};
  lp.a_matrix_.value_ = {-1, -1, -1, -3, 1, 4, -1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kInteger};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -468;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
}

TEST_CASE("issue-3274-1", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 1, 0, 0};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf};
  lp.row_lower_ = {0, 0, -12};
  lp.row_upper_ = {kHighsInf, 0, kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2, 5, 7};
  lp.a_matrix_.index_ = {1, 0, 0, 1, 2, 1, 2};
  lp.a_matrix_.value_ = {1, 1, -1, 1, -68, -1, -1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kInteger};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    solve(highs, presolve, HighsModelStatus::kOptimal, 0.0);
  }
}

TEST_CASE("issue-3274-2", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {1, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {3, 1, kHighsInf};
  lp.row_lower_ = {13, 0};
  lp.row_upper_ = {kHighsInf, 0};
  lp.a_matrix_.start_ = {0, 2, 4, 5};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 1};
  lp.a_matrix_.value_ = {9, 1, 7, -1, -1};
  lp.integrality_ = {HighsVarType::kSemiContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    solve(highs, presolve, HighsModelStatus::kOptimal, 1.0);
  }
}

TEST_CASE("pr-3268", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {0, 0, 0, 0, 0};
  lp.col_lower_ = {-1, -1, -2, 0, 1};
  lp.col_upper_ = {kHighsInf, 0, 0, 1, 2};
  lp.row_lower_ = {-kHighsInf, -4, 2};
  lp.row_upper_ = {-5, -4, 2};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10};
  lp.a_matrix_.index_ = {1, 2, 0, 1, 0, 1, 0, 2, 1, 2};
  lp.a_matrix_.value_ = {2, -2, 1, -6, 3, 2, -1, 1, -2, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kSemiInteger};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  solve(highs, kHighsOnString, HighsModelStatus::kInfeasible);
}

TEST_CASE("issue-3271", "[highs_test_mip_solver]") {
  // LP is
  //
  // min 3z subject to -15.5 <= x; x <= 4.5, y free z = 0; x, y, z all integer
  //
  // During row pass of HPresolve::initialRowAndColPresolve, singleton
  // row -15.5 <= x is removed, giving x \in [-15.5, 4.5] and, since
  // the colunn is empty, x is fixed to 4.5 - unless bound on x is
  // rounded to 4 first.
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {0, 0, 3};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {4.5, kHighsInf, 0};
  lp.row_lower_ = {-15.5};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  solve(highs, kHighsOnString, HighsModelStatus::kOptimal);
}

TEST_CASE("issue-3273", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 1, 0, 0};
  lp.col_lower_ = {0, 0, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1, 1};
  lp.row_lower_ = {0, 0, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, 12};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 3, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-1, -1, 1, 1, 1000, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  std::vector<double> optimal_solution = {1, 11, 1, 1};
  solve(highs, kHighsOffString, require_model_status, optimal_solution);
  highs.setOptionValue("output_flag", dev_run);
  solve(highs, kHighsOnString, require_model_status, optimal_solution);
  highs.setOptionValue("output_flag", dev_run);

  // "Ultimate" optimal solution is
  //
  // (1+2*epsilon, 11+epsilon, 1+epsilon, 1)
  //
  // which has objective 12 + 3*epsilon
  //
  // Have to use epsilon = mip_feasibility_tolerance/2 due to rounding
  // in computing 1 + 2 * epsilon
  double epsilon = 0.5 * highs.getOptions().mip_feasibility_tolerance;
  HighsSolution solution;
  solution.col_value = {1 + 2 * epsilon, 11 + epsilon, 1 + epsilon, 1};
  highs.setSolution(solution);
  highs.setOptionValue(kPresolveString, kHighsOffString);
  REQUIRE(highs.run() == HighsStatus::kOk);

  REQUIRE(highs.getModelStatus() == require_model_status);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dominated-column-double-fixing", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 12;
  lp.num_row_ = 10;
  lp.col_names_ = {"c0", "c1", "c3",  "c4",  "c5", "c6",
                   "c7", "c8", "c10", "c11", "c9", "c2"};
  lp.col_cost_ = {-6, -4, 4, 8, 1, 5, -3, -3, -10, 4, 0, 0};
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, 1);
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf, -kHighsInf,
                   -2,         -kHighsInf, -kHighsInf, -1,         -kHighsInf};
  lp.row_upper_ = {3, -2, 3, 1, 4, -2, -1, 4, -1, 1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 8, 11, 13, 14, 17, 20, 23, 27, 30, 33, 38};
  lp.a_matrix_.index_ = {5, 9, 1, 3, 4, 5, 6, 8, 1, 4, 5, 5, 8,
                         2, 1, 6, 7, 2, 7, 8, 1, 4, 8, 1, 3, 4,
                         9, 4, 5, 6, 1, 8, 9, 4, 6, 7, 8, 9};
  lp.a_matrix_.value_ = {-4, 1,  -1, -4, -3, 1,  -1, 3,  4,  1,  -4, -1, 1,
                         -1, -2, 1,  -1, -2, -1, -4, -1, -4, -2, -3, 1,  -1,
                         -1, 4,  4,  -1, 1,  4,  -1, -2, -1, 1,  3,  1};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  solve(highs, kHighsOffString, HighsModelStatus::kInfeasible);
  highs.setOptionValue("output_flag", dev_run);
  solve(highs, kHighsOnString, HighsModelStatus::kInfeasible);
}

TEST_CASE("implied-integer-bound-rounding", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 6;
  lp.sense_ = ObjSense::kMinimize;
  lp.offset_ = -4;
  lp.col_cost_ = {5, 0, 0, 0, 0, -2.5};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0, -kHighsInf, -kHighsInf, -10};
  lp.col_upper_ = {6, 4.5, 1, 6.25, 10, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf, 40, -30, -kHighsInf, -28.5};
  lp.row_upper_ = {kHighsInf, 2, 40, -30, 0.5, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 3, 7, 10, 13, 15, 19};
  lp.a_matrix_.index_ = {0, 2, 3, 1, 2, 3, 5, 1, 2, 3,
                         2, 3, 5, 1, 3, 1, 2, 3, 5};
  lp.a_matrix_.value_ = {1.5, 7,  1, -1, -1.0 / 3, 2, 0.5, -1.0 / 3, 1,  -5,
                         -1,  -9, 3, 1,  1,        1, -1,  -1,       -20};

  const double optimal_objective = -48401.0 / 1614.0;
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    solve(highs, presolve, HighsModelStatus::kOptimal, optimal_objective);
  }
}

TEST_CASE("implied-row-dual-bound-invalidation", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0, 0, 4, -2};
  lp.col_lower_ = {-kHighsInf, -5, 0, -5, 0, 0};
  lp.col_upper_ = {-10, kHighsInf, kHighsInf, 5, 7, 2};
  lp.row_lower_ = {-13, 11};
  lp.row_upper_ = {kHighsInf, 11};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger, HighsVarType::kInteger};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4, 5, 6, 8, 10};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 1, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {-3, 1, -1, -1, -2, -1, -8, 1, -1, 10};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    solve(highs, presolve, HighsModelStatus::kOptimal, -4.0);
  }
}

/*

TEST_CASE("unresolved-infeasible-or-unbounded", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_.assign(lp.num_col_, 0);
  lp.col_lower_.assign(lp.num_col_, -kHighsInf);
  lp.col_upper_.assign(lp.num_col_, kHighsInf);
  lp.row_lower_ = {0, -19};
  lp.row_upper_ = lp.row_lower_;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {1, 2, 0, 2};
  lp.a_matrix_.value_ = {4, -1, 8, 1};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs highs;
    //    highs.setOptionValue("output_flag", dev_run);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    solve(highs, presolve, HighsModelStatus::kInfeasible);
  }
}
*/

TEST_CASE("implied-equation-unbounded", "[highs_test_mip_solver]") {
  // the MIP is unbounded, since x2 can be decreased and x1 increased without
  // bound. with MIP presolve off, the root LP relaxation is still presolved,
  // and the implied bounds on the row duals then point towards infinite row
  // bounds. such rows must not be identified as implied equations
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 2;
  lp.col_cost_ = {-4, -1, 0, 0, 0, 0, -3, -4};
  lp.col_lower_ = {-kHighsInf, 0, -kHighsInf, 0, 4, 0, 0, -10};
  lp.col_upper_ = {5, kHighsInf, 3, 1, 9, 4, 1, 10};
  lp.row_lower_ = {-19, -1};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger,        HighsVarType::kInteger,
                     HighsVarType::kInteger,        HighsVarType::kInteger,
                     HighsVarType::kSemiContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger,        HighsVarType::kContinuous};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2, 3, 4, 6, 8, 9, 11};
  lp.a_matrix_.index_ = {0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1};
  lp.a_matrix_.value_ = {7, -9, -1, -3, -1, -3, -3, 1, 1, 2, -8};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    highs.clearSolver();
    REQUIRE(highs.setOptionValue(kPresolveString, presolve) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    const HighsModelStatus model_status = highs.getModelStatus();
    REQUIRE((model_status == HighsModelStatus::kUnbounded ||
             model_status == HighsModelStatus::kUnboundedOrInfeasible));
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3389", "[highs_test_mip_solver]") {
  // tol and coeff are powers of 2, so all data below is exact. with y = 1, the
  // rows give 1 <= x <= 2 - 1 / coeff = 2 - tol / 2, and x = 2 - tol / 2 is
  // integral within the MIP feasibility tolerance
  const double tol = 1.0 / (1 << 20);
  const double coeff = 2 / tol;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 4;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {3, 3};
  lp.row_lower_ = {-0.5 * coeff, -kHighsInf, 1, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 0.5 * coeff - 1, kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {-coeff,          -coeff, 1.5 * coeff - 1,
                         1.5 * coeff - 1, 1,      1};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.setOptionValue("mip_feasibility_tolerance", tol) ==
          HighsStatus::kOk);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    highs.clearSolver();
    REQUIRE(highs.setOptionValue(kPresolveString, presolve) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    const double objective = highs.getInfo().objective_function_value;
    REQUIRE((std::fabs(objective - 1) < 1e-8 ||
             std::fabs(objective - (2 - 0.5 * tol)) < 1e-8));
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3389-binding-row", "[highs_test_mip_solver]") {
  // tol and coeff are powers of 2, so all data below is exact. with y = 1,
  // row 0 gives x <= 2 - tol / 2 and row 1 gives x <= 2 - tol / 8. the
  // smallest worst-case bound on x comes from row 0 (coefficient 1), but row 1
  // (coefficient coeff) is the binding row: each row's bound has to be rounded
  // with its own tolerance. x = 2 - tol / 2 is integral within the MIP
  // feasibility tolerance
  const double tol = 1.0 / (1 << 20);
  const double coeff = 2 / tol;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 4;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {3, 3};
  lp.row_lower_ = {-(1 - 0.5 * tol), -coeff * (1 - 0.125 * tol), 1, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {-1, -coeff, 1, coeff, 1, 1};
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.setOptionValue("mip_feasibility_tolerance", tol) ==
          HighsStatus::kOk);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
    highs.clearSolver();
    REQUIRE(highs.setOptionValue(kPresolveString, presolve) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    const double objective = highs.getInfo().objective_function_value;
    REQUIRE((std::fabs(objective - 1) < 1e-8 ||
             std::fabs(objective - (2 - 0.5 * tol)) < 1e-8));
  }
  highs.resetThreadScheduler(true);
}

// unstable: with 64-bit HighsInt, the efficacy check in
// cmirCutGenerationHeuristic fails in debug builds, since flipping the
// complementation of integer variables with large bounds does not restore their
// solution values exactly
// TEST_CASE("large-int-bounds", "[highs_test_mip_solver]") {
//   std::string filename =
//       std::string(HIGHS_DIR) + "/check/instances/large-int-bounds.lp";
//   Highs highs;
//   highs.setOptionValue("output_flag", dev_run);
//   highs.setOptionValue("mip_rel_gap", 0);
//   highs.setOptionValue("mip_abs_gap", 0);
//   highs.readModel(filename);
//   const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
//   const double optimal_objective = 9;
//   solve(highs, kHighsOnString, require_model_status, optimal_objective);
//   highs.resetThreadScheduler(true);
// }

TEST_CASE("issue-3433", "[highs_test_mip_solver]") {
  // conflict analysis used to keep the weaker of two relaxed bounds for the
  // same domain change, which led to a wrong optimal objective for some seeds
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3433.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 19;
  for (HighsInt seed : {11, 15, 124, 127, 267}) {
    // solve resets the options
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("random_seed", seed);
    highs.setOptionValue("parallel", kHighsOffString);
    highs.setOptionValue("mip_rel_gap", 0);
    // the mip solver would otherwise start from the previous solution
    highs.clearSolver();
    solve(highs, kHighsOnString, require_model_status, optimal_objective);
  }
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3451", "[highs_test_mip_solver]") {
  // reduced version of the model in issue 3451. IPX stops with "no progress"
  // before centring when computing the analytic centre, but the KKT check
  // reports the solution as optimal. Fixing columns at bounds of this
  // uncentred point used to make the feasible model infeasible. The same
  // cause led to a wrong optimal objective in issue 3452
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3451.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -135.865250363;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3461", "[highs_test_mip_solver]") {
  // model in issue 3461. A row has a coefficient 1.0000010735453797 among
  // coefficients 1. strengthenInequalities removed residual terms with small
  // reduced cost from the cover search without accounting for their maximum
  // contribution, and derived an invalid coefficient, giving the wrong optimal
  // objective 23138
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3461.mps";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  highs.setOptionValue("mip_abs_gap", 0);
  highs.readModel(filename);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = 21166;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3478", "[highs_test_mip_solver]") {
  // model tolls.lp in issue 3478. HighsLpAggregator dropped coefficients with
  // |val| <= small_matrix_value without accounting for their contribution
  // |val| * bound to the aggregated row, which led to invalid cuts and the
  // wrong optimal objective -6016.354106
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/issue-3478.lp";
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("mip_rel_gap", 0);
  REQUIRE(highs.readModel(filename) == HighsStatus::kOk);
  const HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
  const double optimal_objective = -6254.734457;
  solve(highs, kHighsOnString, require_model_status, optimal_objective);
  highs.resetThreadScheduler(true);
}

TEST_CASE("conflict-pool-sync-empty-conflict", "[highs_test_mip_solver]") {
  // an empty conflict, which can be derived when a proof is violated by the
  // global bounds alone, is stored at the end of the conflict entries and
  // used to be accessed out of range when synchronising the conflict pools of
  // the parallel mip solver
  HighsConflictPool workerPool(10, 100);
  HighsConflictPool globalPool(10, 100);
  HighsDomainChange domchg{1.0, 0, HighsBoundType::kLower};
  workerPool.addConflictFromOtherPool(&domchg, 1);
  workerPool.addConflictFromOtherPool(nullptr, 0);
  REQUIRE(workerPool.getNumConflicts() == 2);

  workerPool.copyConflictsTo(globalPool);
  workerPool.clear();
  REQUIRE(workerPool.getNumConflicts() == 0);
  REQUIRE(globalPool.getNumConflicts() == 2);

  const auto& ranges = globalPool.getConflictRanges();
  REQUIRE(ranges[0].second - ranges[0].first == 1);
  REQUIRE(ranges[1].second - ranges[1].first == 0);
}

TEST_CASE("pseudocost-flush-conflict-weight", "[highs_test_mip_solver]") {
  // the conflict scores of a worker decay with each conflict it analyses, and
  // flushing the worker has to decay the global scores alike: with one worker
  // both must then agree
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 0;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsCallback callback(&highs);
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);

  HighsPseudocost global(mipsolver);
  global.increaseConflictWeight();
  global.increaseConflictScoreUp(0);
  global.removeChanged();
  HighsPseudocost worker(mipsolver);

  // 400 conflicts take the weight past the value at which it is rescaled
  for (HighsInt num_conflicts : {1, 50, 400}) {
    global.syncPseudoCost(worker);
    for (HighsInt i = 0; i < num_conflicts; ++i) {
      worker.increaseConflictWeight();
      worker.increaseConflictScoreDown(1);
    }
    const double score_up = worker.getConflictScoreUp(0);
    const double score_down = worker.getConflictScoreDown(1);
    global.flushPseudoCost(worker);
    REQUIRE(fabs(global.getConflictScoreUp(0) - score_up) <= 1e-9 * score_up);
    REQUIRE(fabs(global.getConflictScoreDown(1) - score_down) <=
            1e-9 * score_down);
  }
}

TEST_CASE("issue-3510", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {0, 0, 0, 0, 0, 1e6};
  lp.col_lower_ = {0, 0, 0, -0.003, -0.003, 0};
  lp.col_upper_ = {1, 1, 1, 0, 0, inf};
  lp.integrality_ = {HighsVarType::kInteger,    HighsVarType::kInteger,
                     HighsVarType::kInteger,    HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {0, -inf, -inf, 0, 0.04};
  lp.row_upper_ = {inf, 0.003, 0.0003, inf, inf};
  lp.a_matrix_.start_ = {0, 4, 8, 9, 11, 15, 16};
  lp.a_matrix_.index_ = {0, 1, 2, 4, 1, 2, 3, 4, 4, 1, 4, 0, 2, 3, 4, 4};
  lp.a_matrix_.value_ = {0.000303,
                         0.00265844244777602,
                         0.0003,
                         0.035,
                         0.00265844244777602,
                         0.0003,
                         0.0003,
                         0.007,
                         0.08,
                         1.0,
                         2.0,
                         1.0,
                         1.0,
                         1.0,
                         -0.04,
                         1.0};
  lp.col_names_ = {"c0", "c1", "c2", "c3", "c4", "c5"};
  lp.row_names_ = {"r0", "r1", "r2", "r3", "r4"};
  std::vector<HighsInt> start_index = {0, 1, 2};
  std::vector<double> start_value = {1, 1, 0};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // Fourier-Motzkin off was necessaary to expose the bug
  REQUIRE(
      h.setOptionValue("presolve_rule_off", 1 << kPresolveRuleFourierMotzkin) ==
      HighsStatus::kOk);
  // First pass uses large coefficient for c5, yielding a large
  // objective in the original space, thus stressing its irrelevance
  // to the reduced problem
  for (HighsInt k = 0; k < 2; k++) {
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setSolution(3, start_index.data(), start_value.data()) ==
            HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getObjectiveValue() == 0);
    lp.col_cost_[5] = 1.0;
  }

  h.resetGlobalScheduler(true);
}

TEST_CASE("issue-3573", "[highs_test_mip_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue(kPresolveString, kHighsOffString);
  double epsilon = 0.5 * h.getOptions().mip_feasibility_tolerance;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {2 + epsilon, 0};
  lp.col_upper_ = {3, 3};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {3};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};

  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  lp.col_lower_[0] = {2};
  lp.col_upper_[0] = {3 - epsilon};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  lp.col_lower_[0] = {2 + 3 * epsilon};
  lp.col_upper_[0] = {3 - 3 * epsilon};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3618", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "Minimize\n obj: x0 + x1\nSubject To\n c1: x0 + x1 >= "
          "2.00000011\nBounds\n 1 <= x0 <= 1.00000007\n 1 <= x1 <= "
          "1.00000005\nEnd\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3726-mip", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "Maximize\nobj: 5 x + 4 y + 3 z\nSubject To\nc1: 2 x + 3 y + z <= "
          "5\nc2: 4 x + y + 2 z <= 11\nc3: 3 x + 4 y + 2 z <= 8\nBounds\nx <= "
          "2\ny <= 2\nz <= 2\n"
          "General\nx y z\nEnd\n");
  fclose(file);

  Highs h;
  std::string text;
  const bool logging = dev_run;
  auto testObjectiveBound = [&](const double objective_bound,
                                const HighsModelStatus require_model_status) {
    h.clearSolver();
    std::string line =
        highsFormatToString("%s %11.4g", text.c_str(), objective_bound);
    if (logging) highsPrintStringAsHeading(line);
    h.setOptionValue("objective_bound", objective_bound);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == require_model_status);
  };

  h.setOptionValue("output_flag", logging);
  const double default_objective_bound = h.getOptions().objective_bound;
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  // objective_bound is designed for LPs, but (see #3726) solving a
  // MIP with optimal objective 13 when objective_bound = -20 results
  // in it being declared infeasible immediately since
  // HighsMipSolver.cpp:206 mipdata_->getDomain().infeasible() is
  // true!
  //
  // Current fix (in #3787) is just to reset objective_bound to
  // kHighsInf if it's been changed when solving a MIP
  //
  // MIP as a minimization has objective f = -5 x - 4 y - 3 z
  //
  // Its optimal objective value is -13
  //
  // However, when objective_bound = -20, solving the MIP (either
  // minimizing f or maximizing -f) results in it being declared
  // infeasible immediately since HighsMipSolver.cpp:206
  // mipdata_->getDomain().infeasible() is true!
  //
  // This is presumably because
  // mipsolver.options_mip_->objective_bound is being used to set
  // upper_limit and optimality_limit (in HighsMipSolverData::init())
  // - hence it's being interpreted in the context of _primal_ bounds!
  //
  // The following code studies the problem as a minimization of f -
  // because it's easier to think about! - and then the original
  // mazimization of -f (see #3726)
  //
  // Note: objective_bound is designed for LPs where, in the dual
  // simplex solver, it's used to terminate if the dual objective
  // satisfies the bound [When the LP is a minimization, dual simplex
  // maximizes the dual objective, so termination occurs when this
  // exceeds the value of objective_bound - which is why the default
  // value of objective_bound is kHighsInf.] The MIP solver uses this
  // to avoid solving LPs to optimality if they won't yield a better
  // primal solution than the incumbent.
  for (HighsInt k = 0; k < 2; k++) {
    h.clearSolver();
    text = k == 0 ? "Solving min MIP with default objective bound of "
                  : "Solving max MIP with default objective bound of ";
    testObjectiveBound(default_objective_bound, HighsModelStatus::kOptimal);
    const double optimal_objective_value = h.getObjectiveValue();
    const double objective_bound = -20;
    HighsModelStatus require_model_status = HighsModelStatus::kOptimal;
    text = k == 0 ? "Solving min MIP with objective bound of "
                  : "Solving max MIP with objective bound of ";
    testObjectiveBound(objective_bound, require_model_status);

    if (k == 1) break;

    // Now negate the objecive and change the sense to maximization
    const HighsLp& lp = h.getLp();
    std::vector<double> cost = lp.col_cost_;
    for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) cost[iCol] *= -1;
    REQUIRE(h.changeColsCost(0, lp.num_col_ - 1, cost.data()) ==
            HighsStatus::kOk);
    REQUIRE(h.changeObjectiveSense(ObjSense::kMaximize) == HighsStatus::kOk);
  }

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3742", "[highs_test_mip_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "Maximize\n obj: + 77 x1 + 59 x2 + 49 x3 + 30 x4 + 39 x5 + 76 x6 + "
          "24 x7\nSubject To\n c1: + 76 x1 + 72 x2 + 22 x3 + 29 x4 + 23 x5 + "
          "75 x6 + 18 x7 <= 157\n c2: + 67 x1 + 27 x2 + 87 x3 + 42 x4 + 86 x5 "
          "+ 39 x6 + 21 x7 <= 184\nBinary\n x1 x2 x3 x4 x5 x6 x7\nEnd\n");

  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue(kPresolveString, kHighsOffString);
  h.setOptionValue("mip_max_nodes", 1);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  // Code coverate for writing objective bound and MIP rel gap
  // whenever a primal solution is available
  h.writeSolution("");
  h.writeSolution("", 1);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3768", "[highs_test_mip_solver]") {
  const std::string model = "3768";
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.resetThreadScheduler(true);
}

TEST_CASE("clique-fixed-to-one", "[highs_test_mip_solver]") {
  // presolve added an equality clique that held a column and its complement
  // (after resolving a substitution) as a wrong equality clique on the other
  // entries, and declared this model infeasible. its optimum, proven by exact
  // SCIP, is 9581/96
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/clique-fixed-to-one.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 9581.0 / 96) <
          1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("strengthen-coefs-fractional-bound", "[highs_test_mip_solver]") {
  // the integer column s48270 in [1, 2] has an implied lower bound of
  // 1.00000075, within the feasibility tolerance of its column bound. presolve
  // strengthened the coefficients of t12882 >= -80 with that bound, which is
  // valid only at integral bounds, cut off the optimum, where s48270 = 2, and
  // declared this model infeasible. it is what the restart of HiGHS was left
  // with on a model of mip-torture (wrong-false-optimal-96ad1462); its optimum
  // without presolve is 239.25
  const std::string model_file =
      std::string(HIGHS_DIR) +
      "/check/instances/strengthen-coefs-fractional-bound.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 239.25) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("implied-bound-cut-infinite-bound", "[highs_test_mip_solver]") {
  // probing finds that a free integer column, which propagation at the root
  // has narrowed to [0, 1], implies an upper bound on a continuous column that
  // has no upper bound. the implied bound cut built from this takes the
  // infinite bound as its big-M and has an infinite coefficient; it used to
  // make the root LP infeasible, so that HiGHS declared this feasible model
  // infeasible, or optimal at 817.5. it is a reduced version of a model of
  // mip-torture (wrong-false-infeasible-db242d40)
  const std::string model_file =
      std::string(HIGHS_DIR) +
      "/check/instances/implied-bound-cut-infinite-bound.mps";
  Highs h;
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  for (HighsInt seed : {0, 1, 3, 4, 7, 8}) {
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
    h.setOptionValue("mip_rel_gap", 0);
    h.setOptionValue("mip_abs_gap", 0);
    h.setOptionValue("threads", 1);
    h.setOptionValue("random_seed", seed);
    h.clearSolver();
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 6305.0 / 6) <
            1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("feasibility-jump-crossed-bounds", "[highs_test_mip_solver]") {
  // Presolve leaves a column with bounds that cross by a rounding error of
  // 1e-13. Feasibility Jump used to call the MIP infeasible because of that.
  // The optimum in exact arithmetic is near (1, 0, 4, 640, 1, 0, 65536, 0).
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {0, 0, 0, 0, 0, 0, -1e-4, 0.08};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {1,         kHighsInf, kHighsInf, 640,
                   kHighsInf, kHighsInf, 65536,     kHighsInf};
  lp.integrality_.assign(8, HighsVarType::kContinuous);
  lp.integrality_[0] = HighsVarType::kInteger;
  lp.integrality_[2] = HighsVarType::kInteger;
  lp.integrality_[4] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf, 1310800, 131720.99999996647,
                   -kHighsInf, 1469190, 918784.0000000447};
  lp.row_upper_ = {-14336.874991414836, kHighsInf, 131720.99999996647,
                   -4963735.998718172,  kHighsInf, 918784.0000000447};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 8, 14, 21, 28, 32};
  lp.a_matrix_.index_ = {0, 1, 4, 6, 7, 0, 2, 6, 0, 2, 3, 4, 5, 6, 0, 2,
                         3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 6, 7, 1, 3, 5, 6};
  lp.a_matrix_.value_ = {-0.875, 512,    -8192,  -0.09375, 0.094, 10,  20,
                         20,     9,      -64,    2,        -384,  -3,  2,
                         -24,    -57344, -24,    -384,     8,     -72, 60000,
                         18432,  -30000, 262144, 14,       8,     6,   -100000,
                         4,      2,      -2,     14};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 6.553599998291) <
          1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("propagation-snap-to-opposite-bound", "[highs_test_mip_solver]") {
  // Propagation gives x2 and x3 lower bounds that are 7e-10 and 2e-11 below
  // their upper bounds. They used to be moved to the upper bounds. The large
  // coefficients of row 3 then leave it violated by at least 1.3e-6, so that
  // the MIP was called infeasible. The optimum is computed in exact arithmetic
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 6;
  lp.col_cost_ = {0, 0, -0.06, -2, 0, 4e-6, 0};
  lp.col_lower_ = {0, -2, -0.09, -5, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, 0, kHighsInf, kHighsInf, kHighsInf, 1, kHighsInf};
  lp.integrality_.assign(7, HighsVarType::kContinuous);
  lp.integrality_[6] = HighsVarType::kInteger;
  lp.row_lower_ = {-kHighsInf,          -17625,    8000, 600366,
                   0.18749999987499999, -kHighsInf};
  lp.row_upper_ = {-1.2499999925, kHighsInf, kHighsInf,
                   600366,        kHighsInf, -7.99998};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 5, 10, 11, 13};
  lp.a_matrix_.index_ = {1, 5, 2, 4, 3, 0, 1, 2, 3, 4, 4, 0, 5};
  lp.a_matrix_.value_ = {-8,    -1.25,   -25000, -12500, -3200, 4, 2000,
                         -8000, -240000, 4,      0.125,  30,    -8};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 5.00270399998002) <
          1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("integral-cut-unbounded-column", "[highs_test_mip_solver]") {
  // Row 1 gives the cut x0 + x2 >= 9, which closes the gap at the root. It used
  // to be rejected since x2 has no lower bound, although its coefficient is
  // exactly integral. Without the cut, each step of 9, -9 and 4 in the integer
  // columns gives another LP solution of the same value, so that branching never
  // raises the dual bound of -45.1875
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 2;
  lp.col_cost_ = {5, -3, 1, -9, -9};
  lp.col_lower_ = {3, 5.8194444444, -kHighsInf, 1, 3};
  lp.col_upper_ = {kHighsInf, 6, 6, 2.5, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf, 23.375};
  lp.row_upper_ = {4.484375, 24.375};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 3, 4, 0, 1, 2};
  lp.a_matrix_.value_ = {-0.5, 1.125, 1.125, 2, 1, 2};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // Presolve solves the model
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  h.setOptionValue("mip_max_nodes", 1000);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 44.875) < 1e-5);
  REQUIRE(std::fabs(h.getInfo().mip_dual_bound + 44.875) < 1e-5);
  h.resetThreadScheduler(true);
}

TEST_CASE("path-mixing-cut-small-coefficient", "[highs_test_mip_solver]") {
  // Columns 3 to 6 are produced in units of 1.3e-9, so they range beyond
  // 1e10. A path mixing cut used to lose their coefficients of 1e-9 or less
  // without a change of its right-hand side. It then cut off the optimum of 75,
  // which is computed in exact arithmetic, and the MIP was solved to 86.75.
  HighsLp lp;
  lp.num_col_ = 13;
  lp.num_row_ = 9;
  lp.col_cost_ = {34, 44, 58, 0, 2.6e-09, 0, 0, 1, 0, 1, 0, 1, 1};
  lp.col_lower_.assign(13, 0);
  lp.col_upper_ = {6,         6,         6,        kHighsInf, kHighsInf,
                   kHighsInf, kHighsInf, 32,       32,        kHighsInf,
                   kHighsInf, kHighsInf, kHighsInf};
  lp.integrality_.assign(13, HighsVarType::kContinuous);
  for (HighsInt i = 0; i < 3; ++i) lp.integrality_[i] = HighsVarType::kInteger;
  lp.row_lower_ = {0, -kHighsInf, 1.5,        -kHighsInf, 4.25,
                   0, 6.5,        -kHighsInf, 6.5};
  lp.row_upper_ = {0, 0, 1.5, 0, 4.25, 0, 6.5, 0, 6.5};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2, 3, 5, 7, 9, 10, 12, 14, 16, 18, 20, 22};
  lp.a_matrix_.index_ = {1, 3, 7, 0, 1, 2, 3, 6, 7, 8, 0,
                         2, 2, 4, 2, 0, 5, 4, 6, 5, 8, 6};
  lp.a_matrix_.value_ = {-7692307692.31,
                         -15384615384.6,
                         -11538461538.5,
                         1.3e-09,
                         1,
                         1.3e-09,
                         1,
                         1.3e-09,
                         1,
                         1.3e-09,
                         -1,
                         1,
                         -1,
                         1,
                         1,
                         -1,
                         1,
                         -1,
                         1,
                         -1,
                         1,
                         -1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 75) < 1e-4);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-scaling-keeps-small-coefficients", "[highs_test_mip_solver]") {
  // min z + 1500 s
  // 1e-6 y + 1000 s - t = 5.5,  y <= 2e7 z,  z binary, s <= 0.02, t <= 10
  // The optimum is 1, with z = 1 and y = 5.5e6. Scaling the first row by its
  // largest coefficient used to push that of y below small_matrix_value. The
  // term was lost, and the MIP was solved to 8.25 without y.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 1500, 0};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {1, kHighsInf, 0.02, 10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {5.5, -kHighsInf};
  lp.row_upper_ = {5.5, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 3, 4, 5};
  lp.a_matrix_.index_ = {1, 0, 1, 0, 0};
  lp.a_matrix_.value_ = {-2e7, 1e-6, 1, 1000, -1};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 0);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 1) < 1e-6);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("domination-small-coefficient-difference",
          "[highs_test_mip_solver]") {
  // min z1 + 0.375 s0
  // 2e-9 y0 - s0 = 2.3,  2e-9 y1 + s0 - s1 = 5.3,  y0 <= 3.5e9 z0,
  // y1 <= 3.5e9 z1,  z0 and z1 binary
  // s0 is at most 4.7, so the second row needs y1 and z1 = 1. The optimum is 1,
  // with z0 = 1, y0 = 1.15e9 and y1 = 2.65e9. Presolve used to take columns as
  // dominated when their coefficients differ by up to 1e-9. It then fixed a
  // column at the wrong bound, and the MIP was solved to 2.7625.
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 1, 0, 0, 0.375, 0};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {1, 1, kHighsInf, kHighsInf, 13.3333333333, 13.3333333333};
  lp.integrality_.assign(6, HighsVarType::kContinuous);
  lp.integrality_[0] = lp.integrality_[1] = HighsVarType::kInteger;
  lp.row_lower_ = {2.3, -kHighsInf, 5.3, -kHighsInf};
  lp.row_upper_ = {2.3, 0, 5.3, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2, 4, 6, 8, 9};
  lp.a_matrix_.index_ = {1, 3, 0, 1, 2, 3, 0, 2, 2};
  lp.a_matrix_.value_ = {-3.5e9, -3.5e9, 2e-9, 1, 2e-9, 1, -1, 1, -1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 1) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-presolve-keeps-cancelled-coefficients",
          "[highs_test_mip_solver]") {
  // min t - z
  // x - 1000 t = 0,  x - 999.999999 t >= 5e-5,  0 <= t <= 100,  z binary
  // The rows give 1e-6 t >= 5e-5, so the optimum is 49, with t = 50 and
  // x = 50000. Substituting t leaves 1 - 0.999999999 = 1e-9 as the coefficient
  // of x in the second row. The coefficient used to be dropped, although x can
  // be 1e5, and the MIP was declared infeasible.
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 1, -1};
  lp.col_lower_ = {-kHighsInf, 0, 0};
  lp.col_upper_ = {kHighsInf, 100, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {0, 5e-5};
  lp.row_upper_ = {0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, -1000, -999.999999};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 49) < 1e-3);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-presolve-drops-cancellation-noise", "[highs_test_mip_solver]") {
  // min x + 0.5 w
  // y0 = 6.6 x,  y1 = 0.19 x,  -380000 y0 - 52 y1 + 2508009.88 x <= 0,
  // x + w >= -5,  x, y0, y1 free,  w binary
  // The third row cancels to zero, so the optimum is -5.5. Its coefficient of
  // x is left with a rounding error of the size of the largest term, which
  // must not count as a coefficient when the smallest term is added last: the
  // row then became the bound x >= 0 or x <= 0.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_ = {1, 0, 0, 0.5};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {0, 0, -kHighsInf, -5};
  lp.row_upper_ = {0, 0, 0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 4, 6, 8, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 2, 1, 2, 3};
  lp.a_matrix_.value_ = {-6.6, -0.19, 2508009.88, 1, 1, -380000, 1, -52, 1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value + 5.5) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-presolve-integer-bound-from-small-coefficient",
          "[highs_test_mip_solver]") {
  // min t
  // x - 3 t = 0,  3 x - 8.9999999 t >= 5e-5,  0 <= t <= 1000,  t integer
  // The rows give 1e-7 t >= 5e-5, so the optimum is t = 500. The coefficient
  // 9 - 8.9999999 has a rounding error that puts the bound at 500.000003, and
  // it used to be rounded up to 501.
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 1};
  lp.col_lower_ = {-kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, 1000};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {0, 5e-5};
  lp.row_upper_ = {0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 3, -3, -8.9999999};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 500) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-strip-without-integral-point", "[highs_test_mip_solver]") {
  // Some nodes have a feasible LP but no integral point in a strip that is
  // unbounded along two integer columns. Strong branching then closes one side
  // of a column after the other, and the LP solution moves along the strip at
  // the same objective: 66,546 times in one node, with 100,637 simplex
  // iterations in all
  HighsLp lp;
  lp.num_col_ = 17;
  lp.num_row_ = 10;
  lp.col_cost_ = {-24, 16,  22, 5,  4,  16, 1,   18, 18,
                  -6,  -38, 2,  41, 17, 31, -27, 12};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, -7, -7.25, 3,          -15,
                   -kHighsInf, -kHighsInf, -1, -9.5,  -kHighsInf, -kHighsInf,
                   -kHighsInf, 3,          -8, -14,   -kHighsInf};
  lp.col_upper_ = {kHighsInf, -2,   kHighsInf, kHighsInf, kHighsInf, -5,
                   kHighsInf, 2.25, 0,         kHighsInf, kHighsInf, kHighsInf,
                   -2,        5,    -2,        kHighsInf, 0};
  lp.integrality_.assign(17, HighsVarType::kContinuous);
  for (HighsInt i = 0; i < 10; ++i) lp.integrality_[i] = HighsVarType::kInteger;
  lp.row_lower_ = {32,  322,   4,    51.25,   34,
                   -22, -31.5, 49.5, -214.75, -kHighsInf};
  lp.row_upper_ = {32,  322,   4,         58.25,   34,
                   -22, -25.5, kHighsInf, -208.75, -60.75};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0,  1,  2,  4,  6,  7,  8,  9,  10,
                         11, 12, 13, 15, 17, 19, 21, 22, 23};
  lp.a_matrix_.index_ = {5, 8, 0, 6, 2, 7, 4, 1, 0, 7, 4, 4,
                         9, 2, 5, 4, 5, 7, 9, 1, 5, 3, 6};
  lp.a_matrix_.value_ = {4, 14, -10, 8,  -6,  -2, 8,  -16, 2,  8,  -14, -12,
                         2, -2, 2,   12, -10, 10, 10, -18, -6, -6, -4};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // The path depends on the number of threads. Presolve solves the model
  h.resetThreadScheduler(true);
  h.setOptionValue("threads", 1);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 1555.26944444) <
          1e-4);
  REQUIRE(h.getInfo().simplex_iteration_count < 20000);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-forcing-row-against-clique", "[highs_test_mip_solver]") {
  // After the root restart a row forces two binaries to 1, while a clique that
  // follows from the optimal point already found allows only one of them. The
  // first fixing moved the bound of the second, which was then fixed at 0, and
  // HiGHS claimed a dual bound of 107
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {2, 5, 7, -5, 4, 2, 5, -5};
  lp.col_lower_ = {0.75, -2.5, 0, 0, -0.25, 0.5, 2, 0};
  lp.col_upper_ = {3.25, 4.5, 1, 1, kHighsInf, 2.5, 11, 1};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.integrality_[6] = HighsVarType::kContinuous;
  lp.row_lower_ = {-13};
  lp.row_upper_ = {-13};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5};
  lp.a_matrix_.index_ = {0, 1, 3, 4, 7};
  lp.a_matrix_.value_ = {-8, -5, -3, 8, -6};

  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
    h.setOptionValue("mip_rel_gap", 0.0);
    h.setOptionValue("mip_abs_gap", 0.0);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 102) < 1e-6);
    REQUIRE(std::fabs(h.getInfo().mip_dual_bound - 102) < 1e-6);
    h.resetThreadScheduler(true);
  }
}

namespace {
// solves the MIP with presolve on and off and checks its optimum. A second
// solve without presolve would hide an error of presolve, so none is allowed
// unless solved_again is true
void checkOptimumOfPresolve(const HighsLp& lp, const double optimum,
                            const bool solved_again = false) {
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 1e-6);
    const bool again = h.getInfo().mip_solved_again == 1;
    REQUIRE(again == (solved_again && presolve == kHighsOnString));
    h.resetThreadScheduler(true);
  }
}
}  // namespace

TEST_CASE("strengthen-coefs-large-coefficient", "[highs_test_mip_solver]") {
  // presolve replaces the coefficient 1e12 by 316.2465. It used to add the
  // difference to 1e12, where doubles are 1.2e-4 apart, and stored
  // 316.24646 in one model and lost the same digits in the activity of the row
  // in the other
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.col_lower_ = {0, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  // min y + 10 b
  // x + 1e12 y >= 316.2465,  x <= 316.2465 b,  x >= 100 b
  // The optimum is 1, with y = 1. It used to be 10: with y = 1 the first row
  // still asked for x >= 4e-5, and so for b = 1.
  lp.col_cost_ = {1, 10, 0};
  lp.col_upper_ = {1, 1, 1000};
  lp.row_lower_ = {316.2465, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 0, 0};
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 2, 1, 2, 1, 2};
  lp.a_matrix_.value_ = {1e12, 1, -316.2465, 1, 100, -1};
  checkOptimumOfPresolve(lp, 1);

  // min -y + 10 w
  // x + 1e12 y <= 1e12,  x + 500 w >= 316.2465,  x + w <= 316.2465
  // The optimum is 0, with x = 316.2465. It used to be 9: with y = 0 the first
  // row cut that x off.
  lp.col_cost_ = {-1, 10, 0};
  lp.col_upper_ = {1, 1, 316.2465};
  lp.row_lower_ = {-kHighsInf, 316.2465, -kHighsInf};
  lp.row_upper_ = {1e12, kHighsInf, 316.2465};
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 2, 1, 2, 1, 2};
  lp.a_matrix_.value_ = {1e12, 1, 500, 1, 1, 1};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("strengthen-inequalities-large-coefficient",
          "[highs_test_mip_solver]") {
  // min 0.1 x - y + z - w
  // x - 1e12 z <= 1e12,  -111.43 <= x + 100 y + 100 w <= 457.306,
  // x + 124.386 z + 25.5 w >= -98.886
  // The optimum is -4, with x = 0, y = 2, z = -1 and w = 1. The knapsack
  // strengthening used to add the difference to 1e12, and ended at -3.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {0.1, -1, 1, -1};
  lp.col_lower_ = {0, 1, -2, -1};
  lp.col_upper_ = {357.306, 2, 0, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf, -111.43, -98.886};
  lp.row_upper_ = {1e12, 457.306, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 8};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 3, 0, 2, 3};
  lp.a_matrix_.value_ = {1, -1e12, 1, 100, 100, 1, 124.386, 25.5};
  checkOptimumOfPresolve(lp, -4);
}

TEST_CASE("round-row-small-coefficient-difference", "[highs_test_mip_solver]") {
  // min -x + 8 y,  0.999999999 x + 5 y <= -19634.999980365
  // Presolve rounds the row to x + 5 y <= -19635. It used to keep 0.999999999,
  // which is only 1e-9 away, and that row cuts off the optimum x = -19635.
  // With presolve off, the setup of the MIP solver rounded the side alike.
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, 8};
  lp.col_lower_ = {-30000, 0};
  lp.col_upper_ = {0, 4};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {-19634.999980365};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {0.999999999, 5};
  checkOptimumOfPresolve(lp, 19635);
}

TEST_CASE("scale-row-to-integers", "[highs_test_mip_solver]") {
  // presolve scales a row and rounds its coefficients to integers. What that
  // changes in the activity depends on the bounds of the columns
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};

  SECTION("negative column") {
    // min -7 x + y,  59250000000000 x - 100 y <= -177750000000000
    // The scale 1/100 is not a double. It used to be infeasible, since the
    // side was rounded to one unit below x = -3.
    lp.col_cost_ = {-7, 1};
    lp.col_lower_ = {-3, -2};
    lp.col_upper_ = {0, 0};
    lp.row_upper_ = {-177750000000000};
    lp.a_matrix_.value_ = {59250000000000, -100};
    checkOptimumOfPresolve(lp, 21);
  }

  SECTION("small difference on a wide column") {
    // min -7 x + 8 y,  3.0000000005 x - 2 y <= -21837.0000036395
    // The difference to 3 used to be ignored, though it counts 3.6e-6 at the
    // optimum x = -7279. It used to end at 50960, with presolve off too: the
    // setup of the MIP solver rounded the side alike.
    lp.col_cost_ = {-7, 8};
    lp.col_lower_ = {-10000, 0};
    lp.col_upper_ = {0, 4};
    lp.row_upper_ = {-21837.0000036395};
    lp.a_matrix_.value_ = {3.0000000005, -2};
    checkOptimumOfPresolve(lp, 50953);
  }

  SECTION("multiple of an integral row on unbounded columns") {
    // 15 x + 21 y - 27 z <= 143 is 3 times 5 x + 7 y - 9 z <= 47.67, so the
    // side can be rounded to 47, although the scale 1/3 is not a double and no
    // column has an upper bound. The row x >= 1 only makes presolve return a
    // reduced model.
    lp.num_col_ = 3;
    lp.num_row_ = 5;
    lp.col_cost_ = {3, 4, 6};
    lp.col_lower_ = {0, 0, 0};
    lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf};
    lp.integrality_.assign(3, HighsVarType::kInteger);
    lp.row_lower_ = {-kHighsInf, 5, 11, 13, 1};
    lp.row_upper_ = {143, kHighsInf, kHighsInf, kHighsInf, kHighsInf};
    lp.a_matrix_.start_ = {0, 3, 6, 9, 12, 13};
    lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0};
    lp.a_matrix_.value_ = {15, 21, -27, 4, -3, 7, -2, 9, 5, 7, 3, -5, 1};

    // 0.5 x + 0.7 y - 0.9 z <= 4.76 gives the same row, although 0.7 and 0.9
    // are not exact as doubles
    for (const bool decimal : {false, true}) {
      if (decimal) {
        lp.row_upper_[0] = 4.76;
        lp.a_matrix_.value_[0] = 0.5;
        lp.a_matrix_.value_[1] = 0.7;
        lp.a_matrix_.value_[2] = -0.9;
      }
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.presolve() == HighsStatus::kOk);
      const std::vector<double>& upper = h.getPresolvedLp().row_upper_;
      REQUIRE(std::count(upper.begin(), upper.end(), 47) == 1);
      h.resetThreadScheduler(true);
    }
  }

  SECTION("integral row beyond the integers of a double") {
    // min -7 x + 10 y + 2 z,  -1e14 y - 480.47 z <= 99999999999519.53
    // Times 100, the side is 9999999999951953. The nearest double is one less,
    // which cut off y = -1 with z = 1. The optimum is -15 and used to be -13.
    lp.num_col_ = 3;
    lp.col_cost_ = {-7, 10, 2};
    lp.col_lower_ = {0, -3, 0};
    lp.col_upper_ = {1, -1, 3};
    lp.integrality_.assign(3, HighsVarType::kInteger);
    lp.row_upper_ = {99999999999519.53};
    lp.a_matrix_.start_ = {0, 2};
    lp.a_matrix_.index_ = {1, 2};
    lp.a_matrix_.value_ = {-1e14, -480.47};
    checkOptimumOfPresolve(lp, -15);
  }

  SECTION("integral row weaker than the original one") {
    // min -8 x - 3 y,  3.0000000015 x + 2 y <= 161408.000001
    // The row used to become 3 x + 2 y <= 161408, which allows points that
    // violate the original one by 8e-5. It used to end at -430414.
    lp.col_cost_ = {-8, -3};
    lp.col_lower_ = {0, 0};
    lp.col_upper_ = {100000, 4};
    lp.row_upper_ = {161408.000001};
    lp.a_matrix_.value_ = {3.0000000015, 2};
    checkOptimumOfPresolve(lp, -430416);
  }
}

TEST_CASE("strengthen-inequalities-tiny-cover-ratio",
          "[highs_test_mip_solver]") {
  // The third row is -x - 1e14 y - 100 z <= 99999999999407.75. All other
  // columns together leave 0.0012 of it to y. The ratio 0.0012 / 1e14 used to
  // be rounded up to 0 instead of 1 as the coefficient of y in a cover
  // inequality, and presolve did not stop.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_ = {-0.01, -1, 5, -1};
  lp.col_lower_ = {0, -2, 1, -1};
  lp.col_upper_ = {392.2488, 0, 3, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_.assign(4, -kHighsInf);
  lp.row_upper_ = {2000457.67904, 998.29664, 99999999999407.75, 7430800};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9, 11};
  lp.a_matrix_.index_ = {0, 2, 3, 0, 1, 2, 0, 1, 2, 1, 2};
  lp.a_matrix_.value_ = {0.8, 1e6,   25.5, 0.8,      100, 392.2488,
                         -1,  -1e14, -100, -7431000, -100};
  checkOptimumOfPresolve(lp, 0.077512);
}

TEST_CASE("strengthen-inequalities-unreachable-cover",
          "[highs_test_mip_solver]") {
  // After the root restart the best activity of a row misses its side by 2.1e-7.
  // The right hand side of a cover inequality was rounded up to 2, though its
  // only member reaches 1, and presolve did not stop.
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 5;
  lp.col_cost_ = {1, 1, 5, 3, 9, 7, 6, 9, 3};
  lp.col_lower_.assign(9, 0);
  lp.col_upper_ = {3, 1, 2, 1, 2, 1, 1, 2, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.row_lower_ = {16, 24, 7.249999999, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 24, kHighsInf, 17.999999997, 29.000014};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 4, 8, 12, 17, 20, 23, 25, 30, 32};
  lp.a_matrix_.index_ = {0, 1, 3, 4, 1, 2, 3, 4, 0, 1, 3, 4, 0, 1, 2, 3,
                         4, 2, 3, 4, 1, 3, 4, 0, 3, 0, 1, 2, 3, 4, 2, 3};
  lp.a_matrix_.value_ = {
      8,  16,         -1,           4,            9.0000000006, 4,
      -6, 8,          -6,           -11.999999,   3,            2.000007,
      6.9999999992,   13.9999999914, 8.999999991, 4.000000001,  -5,
      -3.000000001,   -9.000000003, 7,            5,            8,
      -4, 4,          4,            2,            4,            3,
      9,  9.000007,   5,            6};
  checkOptimumOfPresolve(lp, 37);
}

TEST_CASE("chvatal-gomory-row-weaker", "[highs_test_mip_solver]") {
  // 2.9999994 x + 5 y <= -79995.98402 was rounded to 3 x + 5 y <= -79996.
  // Next to the side, a coefficient of the new row is weaker by less than 1e-9,
  // but x is about -27000, and the new row allowed points that violate the
  // original one by 2.3e-5. It used to end at 26653.
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, -6};
  lp.col_lower_ = {-30000, 0};
  lp.col_upper_ = {0, 4};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {-79995.98402};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {2.9999994, 5};
  checkOptimumOfPresolve(lp, 26649);
}

TEST_CASE("dual-fixing-worst-case-bound-rounding", "[highs_test_mip_solver]") {
  // Dual fixing rounded the bound 3.0000002 of y to 3 in the first model, and
  // 564.99999928 of x to 565 in the second. The points at these bounds miss the
  // row within the tolerance, and a later reduction cut them off. The optimum,
  // on the other side of the bound, had been given up for them.
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};

  // presolve may end at the exact optimum or at a point that is better and
  // feasible within the tolerance
  auto checkRange = [&](const double lower, const double upper) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.setOptionValue("presolve", kHighsOnString) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 0);
    REQUIRE(h.getInfo().objective_function_value > lower - 1e-4);
    REQUIRE(h.getInfo().objective_function_value < upper + 1e-4);
    h.resetThreadScheduler(true);
  };

  // min -9 x + 4 y,  3.0000002 x - 2 y <= -2841.0001894.  It used to be 8522
  lp.col_cost_ = {-9, 4};
  lp.col_lower_ = {-1000, 0};
  lp.col_upper_ = {0, 4};
  lp.row_upper_ = {-2841.0001894};
  lp.a_matrix_.value_ = {3.0000002, -2};
  checkRange(8517, 8521);

  // min -2 x + 6 y,  0.99999991 x - 2 y <= 564.99994843.  It used to be -1126
  lp.col_cost_ = {-2, 6};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1000, 4};
  lp.row_upper_ = {564.99994843};
  lp.a_matrix_.value_ = {0.99999991, -2};
  checkRange(-1130, -1128);
}

TEST_CASE("aggregator-side-rounding", "[highs_test_mip_solver]") {
  // The implied integer test rounded the side of the second row from
  // -36.0000007 to -36. That reset the implied bound on the row dual, which the
  // aggregator had tested before. It then used the missing lower side of the
  // row, and the objective became nan with status optimal.
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  // min 4 x - 9 y,  2 x - 2 y <= 36.0000006,  -2 x + 8 y <= -36.0000007
  lp.col_cost_ = {4, -9};
  lp.col_lower_ = {0, -1};
  lp.col_upper_ = {30, 0};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {36.0000006, -36.0000007};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {2, -2, -2, 8};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("presolve", kHighsOnString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  // the optimum is 69, and 65 is feasible within the tolerance
  REQUIRE(std::isfinite(h.getInfo().objective_function_value));
  REQUIRE(h.getInfo().objective_function_value > 65 - 1e-4);
  REQUIRE(h.getInfo().objective_function_value < 69 + 1e-4);

  h.resetThreadScheduler(true);
}

TEST_CASE("mip-cut-drops-small-coefficient", "[highs_test_mip_solver]") {
  // Written back to the columns of the model, a tableau cut has a coefficient
  // of -9.8e-10. It used to be dropped with an unchanged right hand side, and
  // scaling the cut by 4096 and rounding then made >= 7 of >= 6. That cut off
  // both solutions of value 9, and 10 was called optimal, depending on the seed
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 2;
  lp.col_cost_ = {4, 2, 1, 1, 2, 1, 1, 3, 0};
  lp.col_lower_.assign(9, 0);
  lp.col_upper_ = {2, 1, 1, 1, 1, 1, 1, 1, 9};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.integrality_[8] = HighsVarType::kContinuous;
  lp.row_lower_ = {20.000008, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 8};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 3, 3, 4, 6, 6, 8, 9, 11};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1};
  lp.a_matrix_.value_ = {9, 3, 4, 2, 5, 3, 3, 1, 2, 1, 1};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.resetThreadScheduler(true);
  h.setOptionValue("threads", 1);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  for (HighsInt seed = 0; seed < 20; seed++) {
    h.clearSolver();
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 9) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("strengthen-keeps-side-of-row", "[highs_test_mip_solver]") {
  // Strengthening a row stores new coefficients. One that is rounded down, or
  // dropped because it is negligible, makes the row tighter unless the side
  // allows for it. In small models with other tiny coefficients this cut off
  // the optimum.
  HighsLp lp;
  auto checkRange = [&](const double lower, const double upper) {
    lp.num_col_ = static_cast<HighsInt>(lp.col_cost_.size());
    lp.num_row_ = static_cast<HighsInt>(lp.row_lower_.size());
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.setOptionValue("presolve", kHighsOnString) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 0);
    REQUIRE(h.getInfo().objective_function_value > lower - 1e-4);
    REQUIRE(h.getInfo().objective_function_value < upper + 1e-4);
    h.resetThreadScheduler(true);
  };

  // a coefficient was rounded down. It used to be 25
  lp.col_cost_ = {4, 5, 4, 2, 7, 5, 4, 9, 9};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 1, 1, 1, 1, 4};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.row_lower_ = {-0.8599989998, 14.1300000009, -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, -15.6600009996};
  lp.a_matrix_.start_ = {0, 9, 16, 25};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 3, 4, 5, 7, 8, 0, 1,
      2, 3, 4, 5, 6, 7, 8};
  lp.a_matrix_.value_ = {-5.6399999998, -8.31, 2.080001, 8.92, 3.95, 7.06,
      3.999999, -8.9199999993, 8.57, 6.21, 6.82, 8.8199999991, 0.54,
      0.5600000009, 5.54, -5.6699999992, -11.2799999996, -16.620001, 8.6, 17.84,
      7.9, -4.51, -0.5500000006, -17.8399999986, 17.14};
  checkRange(20, 20);

  // a term was dropped. It used to be 43
  lp.col_cost_ = {5, 7, 8, 7, 7, 3, 8, 5, 5};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 4, 2, 1, 1, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.row_lower_ = {36.9999970028, -kHighsInf, 41.9999940028, 6.7499999958,
      -12.000004};
  lp.row_upper_ = {kHighsInf, 74.2500000056, kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 7, 14, 20, 23, 27};
  lp.a_matrix_.index_ = {1, 2, 3, 4, 5, 6, 8, 1, 2, 3, 4, 5, 6, 8, 2, 3, 4, 5,
      6, 7, 1, 5, 7, 2, 3, 4, 6};
  lp.a_matrix_.value_ = {1, 7.0000000003, 9, 9.0000000007, 1, 1, 9, 2,
      14.0000000006, 18, 18.0000000014, 2, 2, 6, 7.0000000003, 9, 9.0000000007,
      0.999994, 8, 6, -8, 6.0000000008, 0.999999995, 14.0000000006, 18,
      -3.000001, 1.9999999999};
  checkRange(36, 36);

  // a term was dropped. It used to be 42.6
  lp.col_cost_ = {7, 6, 5, 1, 8, 4};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 3, 9};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {-35, 38.5000000004, 10.9804970052, 11.7565000038,
      -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf, 58.500008};
  lp.a_matrix_.start_ = {0, 3, 6, 11, 14, 17};
  lp.a_matrix_.index_ = {2, 4, 5, 2, 4, 5, 0, 1, 2, 3, 5, 2, 4, 5, 0, 4, 5};
  lp.a_matrix_.value_ = {6, -2.000005, -6, 6.0000000004, 3, 5, 7.0000000004, 6,
      4.999997, 1, -0.0029999993, 12.0000000038, 6, 0.001, 4, -4, 9};
  checkRange(36.9999992, 38);
}

TEST_CASE("small-coefficient-magnifies-side-error", "[highs_test_mip_solver]") {
  // A coefficient near 1e-9 divides the rounding error of the side of its row.
  // The bound of an integer column was then moved past an integer, in presolve
  // or in propagation, and the optimum was cut off.
  HighsLp lp;
  auto checkRange = [&](const double lower, const double upper) {
    lp.num_col_ = static_cast<HighsInt>(lp.col_cost_.size());
    lp.num_row_ = static_cast<HighsInt>(lp.row_lower_.size());
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.setOptionValue("presolve", kHighsOnString) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().mip_solved_again == 0);
    REQUIRE(h.getInfo().objective_function_value > lower - 1e-4);
    REQUIRE(h.getInfo().objective_function_value < upper + 1e-4);
    h.resetThreadScheduler(true);
  };

  // it used to be 44
  lp.col_cost_ = {8, 5, 1, 1, 7, 4, 6};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 3, 1, 2, 2, 1, 3};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.row_lower_ = {17, 13.999992, 3};
  lp.row_upper_ = {kHighsInf, kHighsInf, 3};
  lp.a_matrix_.start_ = {0, 6, 11, 16};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 6, 0, 1, 2, 4, 6, 0, 1, 2, 4, 6};
  lp.a_matrix_.value_ = {2, 7, -5.0000000001, 5, -3.000005, 1, 4, 14,
      -10.0000000002, -6.00001, 2, 1, 3, -19.9999999924, 3, 4};
  checkRange(7, 7);

  // it used to be infeasible
  lp.col_cost_ = {8, 5, 8, 4, 8, 8, 5, 3, 4, 5};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 1, 1, 2, 1, 4, 1};
  lp.integrality_.assign(10, HighsVarType::kInteger);
  lp.row_lower_ = {17.4999909992, 10.7500000001, -kHighsInf, 16.9999999993, 17};
  lp.row_upper_ = {kHighsInf, kHighsInf, 11.000000005, kHighsInf, kHighsInf};
  lp.a_matrix_.start_ = {0, 8, 14, 21, 28, 32};
  lp.a_matrix_.index_ = {0, 1, 3, 4, 5, 6, 7, 9, 2, 3, 4, 5, 6, 9, 0, 1, 3, 4,
      6, 7, 8, 2, 4, 5, 6, 7, 8, 9, 0, 5, 8, 9};
  lp.a_matrix_.value_ = {3, 8.9999999996, 2, 3.9999999992, 6, 8, -2.000009, 9,
      2, -7, 5.0000000001, 7, 4, -7, 7.9999999994, 9, -5, 4, 4.000000005, 1, 7,
      -6, 4, 1, 7.9999999993, 4, 6, 1, -8, 9, 8, 9};
  checkRange(40, 40);

  // it used to be infeasible
  lp.col_cost_ = {2, 9, 4, 1, 1, 2, 5, 3, 1, 8};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 4, 1, 1, 1, 1, 1, 1, 1};
  lp.integrality_.assign(10, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -kHighsInf, 258.9999999706, -kHighsInf};
  lp.row_upper_ = {26.0000049962, 59.9999999882, kHighsInf, 0};
  lp.a_matrix_.start_ = {0, 6, 13, 20, 24};
  lp.a_matrix_.index_ = {0, 2, 4, 5, 7, 9, 0, 2, 4, 5, 6, 7, 9, 0, 2, 4, 5, 6,
      7, 9, 1, 4, 7, 8};
  lp.a_matrix_.value_ = {5, 6.9999999991, 6, 1, 8, -8.0000000002, -3,
      20.9999999973, 6, 3, -7, 24, -24.000000001, -8.999999997, 62.9999999919,
      18, 9, -21.000000005, 71.999999991, 7, 8.9999999999, 3, 3.999993,
      4.9999999997};
  checkRange(24, 28);

  // A column with a large term is fixed. The side of its row falls from 54 to
  // 5.4e-9 and keeps the rounding error of its former size. It used to be
  // infeasible. The optimum is 42, and 31 within the tolerance
  lp.col_cost_ = {3, 4, 7, 9, 9, 8, 3};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 2, 4, 3, 1, 1};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.row_lower_ = {-1.79992e-05, -1.79983e-05, -3.59975e-05, -0.0001079949,
      -0.0003239847};
  lp.row_upper_ = {-1.79992e-05, kHighsInf, -3.59975e-05, -0.0001079949,
      -0.0003239847};
  lp.a_matrix_.start_ = {0, 6, 12, 18, 24, 29};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5,
      0, 1, 2, 3, 4, 5, 0, 1, 2, 4, 5};
  lp.a_matrix_.value_ = {9, 3.0000000008, 2, 2, -1.000006, -9, 9.0000000003,
      3.0000000008, 2, 2, -1.0000059998, -9, 18.0000000006, 6.0000000016, -4, 9,
      -2.0000119999, -18, 54.0000000018, 18.0000000048, -12, 27.000009,
      -6.0000360005, -54, 162.0000000054, 54.0000000144, -36, -18.0001080015,
      -162};
  checkRange(31, 42);
}

TEST_CASE("substitution-drops-small-coefficient", "[highs_test_mip_solver]") {
  // Probing substitutes a column in the fifth row. The merged coefficient is
  // 6e-10 on a binary column and was dropped, but the side of the row stayed.
  // Another coefficient of the row is 2.6e-9, and its column had to be 1 to
  // make up for the 6e-10. It used to end as optimal at 29.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  lp.col_cost_ = {6, 9, 8, 4, 4, 4, 1, 6};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {1, 1, 1, 1, 2, 1, 1, 2};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 10.0000069993, 13.000000036, -kHighsInf,
                   77.9999999976};
  lp.row_upper_ = {8.000000012, kHighsInf, kHighsInf, 26.0000029992, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 10, 14, 20, 25};
  lp.a_matrix_.index_ = {0, 1, 2, 4, 0, 2, 3, 4, 5, 6, 0, 1, 2,
                         4, 0, 2, 3, 4, 6, 7, 0, 3, 4, 6, 7};
  lp.a_matrix_.value_ = {6,
                         6,
                         3,
                         1.000000006,
                         -6.999993,
                         2.9999999997,
                         5,
                         8,
                         0.9999999993,
                         0.999999993,
                         7,
                         18,
                         9,
                         3.000000018,
                         7.9999999997,
                         -8,
                         1.999991,
                         5,
                         5,
                         7.9999999995,
                         23.9999999991,
                         5.9999730006,
                         15,
                         14.999999998,
                         23.9999999985};
  checkOptimumOfPresolve(lp, 24);
}

TEST_CASE("tiny-pivot-in-equation", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  SECTION("substitution") {
    // Sparsify leaves -6.62 x1 - 4.3e-10 x2 = -13.24 of the last two rows, and
    // x2 was substituted in the second row with a coefficient of 6e10. The
    // rounding errors made the model infeasible.
    lp.num_col_ = 5;
    lp.num_row_ = 3;
    lp.col_cost_ = {9, 3, 6, 7, 7};
    lp.col_lower_.assign(5, 0);
    lp.col_upper_ = {2, 2, 3, 1, 1};
    lp.row_lower_ = {-kHighsInf, 7.9500000014, -5.29};
    lp.row_upper_ = {10.25, 7.9500000014, -5.29};
    lp.a_matrix_.start_ = {0, 4, 8, 12};
    lp.a_matrix_.index_ = {1, 2, 3, 4, 0, 1, 2, 3, 0, 1, 2, 3};
    lp.a_matrix_.value_ = {0.98,         2.33,         1.14,  5.96,
                           7.54,         6.0100000007, -4.07, 5.48,
                           7.5399999992, -0.61,        -4.07, 5.48};
    lp.integrality_.assign(5, HighsVarType::kInteger);
    checkOptimumOfPresolve(lp, 12);
  }

  SECTION("binary column that fixes all others") {
    // Sparsify leaves 5 x1 + 5 x3 + 9e-10 x6 - 10 x8 = 5.0000000009 of the
    // second and third row. Either value of x1 was taken to fix all others,
    // x6 to 0 or 2, but x6 has to be 1. It used to end as infeasible.
    lp.num_col_ = 9;
    lp.num_row_ = 4;
    lp.col_cost_ = {6, 4, 8, 6, 3, 9, 1, 3, 1};
    lp.col_lower_.assign(9, 0);
    lp.col_upper_ = {1, 1, 1, 1, 4, 1, 2, 1, 1};
    lp.row_lower_ = {1, 2.000000005, 7.000000001, -kHighsInf};
    lp.row_upper_ = {1, 2.000000005, 7.000000001, 3};
    lp.a_matrix_.start_ = {0, 4, 9, 15, 21};
    lp.a_matrix_.index_ = {2, 5, 6, 8, 1, 2, 5, 6, 8, 1, 2,
                           3, 5, 6, 8, 0, 1, 4, 6, 7, 8};
    lp.a_matrix_.value_ = {5.0000000007,
                           -9,
                           1,
                           8,
                           5,
                           10.0000000019,
                           -18,
                           2.000000005,
                           6,
                           5,
                           10.0000000019,
                           5,
                           -18,
                           2.000000001,
                           6,
                           4,
                           2.999999997,
                           4,
                           3,
                           2,
                           -4};
    lp.integrality_.assign(9, HighsVarType::kInteger);
    checkOptimumOfPresolve(lp, 7);
  }
}

TEST_CASE("sparsify-small-coefficient-difference", "[highs_test_mip_solver]") {
  // min 9 x + y + 7 z + 9 w
  // 15.9999999993 x + 13 y + 7.0000000015 z + 16 w  = 60.0000000045
  //             16 x + 14 y +             16 z + 16 w >= 90
  // The optimum is 24, with y = z = 3. Presolve subtracted the first row from
  // the second one to cancel x and w, but kept w with a coefficient of -7e-10.
  // Its bounds then followed from rounding errors, and the optimum became 46.
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {9, 1, 7, 9};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {1, 4, 4, 4};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {60.0000000045, 90};
  lp.row_upper_ = {60.0000000045, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {15.9999999993, 13, 7.0000000015, 16, 16, 14, 16, 16};
  checkOptimumOfPresolve(lp, 24);
}

TEST_CASE("sparsify-large-side", "[highs_test_mip_solver]") {
  // min 7 b + 3 c
  //           1.7 b         - 8.5 d            + 1e7 z =  4.16e12
  // -7e5 a +      b - 7e5 c -   5 d - 0.7291 y +     z = -284003.28095
  //    2 a +    2 b                 +   1.23 y        <=  7.535
  // with a, b, c and d binary. The optimum is 0, with a = 1, y = 4.5 and
  // z = 416000. Presolve subtracted a multiple of the first row from the second
  // one to cancel b and d. The side of the second row became -2.4e12, where
  // doubles are 4.9e-4 apart. y could then not be 4.5, and the optimum became 3
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 3;
  // a, b, c, d, y, z
  lp.col_cost_ = {0, 7, 3, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, 0, 3.5, 415999};
  lp.col_upper_ = {1, 1, 1, 1, 5.5, 416001};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.integrality_[5] = HighsVarType::kContinuous;
  lp.row_lower_ = {4.16e12, -284003.28095, -kHighsInf};
  lp.row_upper_ = {4.16e12, -284003.28095, 7.535};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 9, 12};
  lp.a_matrix_.index_ = {1, 3, 5, 0, 1, 2, 3, 4, 5, 0, 1, 4};
  lp.a_matrix_.value_ = {1.7, -8.5,    1e7, -7e5, 1, -7e5,
                         -5,  -0.7291, 1,   2,    2, 1.23};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("clique-of-row-within-tolerance", "[highs_test_mip_solver]") {
  // min -2 x + 9 y + 8 z
  //  2 u x - (3 + 0.7 u) y +     (1 + 1.7 u) z <= -3 - 0.7 u
  // -4 u x + (6 + 1.4 u) y -     (2 + 2.4 u) z  =  6 + 1.4 u
  // x <= 1, y <= 2, z <= 3, all integer. The optimum is 9 at y = 1. Within the
  // feasibility tolerance x can also be 1, which gives 7. Probing derived x = 0
  // from the small coefficients of x and stored it as a clique. Presolve then
  // removed both rows as redundant within the tolerance and fixed x at 1. The
  // clique moved y to 2, and the optimum became 40.
  for (const double u : {1e-9, 1e-7}) {
    HighsLp lp;
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = {-2, 9, 8};
    lp.col_lower_ = {0, 0, 0};
    lp.col_upper_ = {1, 2, 3};
    lp.integrality_.assign(3, HighsVarType::kInteger);
    lp.row_lower_ = {-kHighsInf, 6 + 1.4 * u};
    lp.row_upper_ = {-3 - 0.7 * u, 6 + 1.4 * u};
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0, 3, 6};
    lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
    lp.a_matrix_.value_ = {2 * u,  -3 - 0.7 * u, 1 + 1.7 * u,
                           -4 * u, 6 + 1.4 * u,  -2 - 2.4 * u};
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(h.getInfo().mip_solved_again == 0);
      REQUIRE(h.getInfo().objective_function_value > 7 - 1e-4);
      REQUIRE(h.getInfo().objective_function_value < 9 + 1e-4);
      h.resetThreadScheduler(true);
    }
  }
}

TEST_CASE("merge-nearly-parallel", "[highs_test_mip_solver]") {
  // Presolve merged two columns or two rows whose coefficients differ by less
  // than 1e-9. The merged row missed by that much, a later step divided the
  // miss by a small coefficient, and both models ended as infeasible.
  HighsLp lp;
  auto checkRange = [&](const double lower, const double upper) {
    lp.num_col_ = static_cast<HighsInt>(lp.col_cost_.size());
    lp.num_row_ = static_cast<HighsInt>(lp.row_lower_.size());
    lp.col_lower_.assign(lp.num_col_, 0);
    lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(h.getInfo().mip_solved_again == 0);
      REQUIRE(h.getInfo().objective_function_value > lower - 1e-4);
      REQUIRE(h.getInfo().objective_function_value < upper + 1e-4);
      h.resetThreadScheduler(true);
    }
  };

  // the first and the last column. The optimum is 9
  lp.col_cost_ = {6, 9, 3, 6};
  lp.col_upper_ = {3, 1, 4, 4};
  lp.row_lower_ = {19.0000000008};
  lp.row_upper_ = {19.0000000008};
  lp.a_matrix_.start_ = {0, 4};
  lp.a_matrix_.index_ = {0, 1, 2, 3};
  lp.a_matrix_.value_ = {15.0000000001, -1e-7, 4, 15.0000000008};
  checkRange(9, 9);

  // the two rows. The optimum is 60, or 29 within the feasibility tolerance
  lp.col_cost_ = {6, 7, 9, 8};
  lp.col_upper_ = {3, 2, 3, 3};
  lp.row_lower_ = {33.0000002988, 99.0000008984};
  lp.row_upper_ = {kHighsInf, 99.0000008984};
  lp.a_matrix_.start_ = {0, 4, 8};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {9e-7,   15.9999999991, 0.9999992, 13.9999999997,
                         2.7e-6, 47.9999999973, 2.9999976, 42.0000000011};
  checkRange(29, 60);
}

TEST_CASE("mip-aggregated-row-drops-small-coefficient",
          "[highs_test_mip_solver]") {
  // Aggregated rows lose coefficients whose terms are at most 1e-9. The cuts
  // from them used to allow nothing for that, and one removed the optimum 50.
  // It used to end at 52, depending on the seed
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {9, 8, 2, 4, 2, 5};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {4, 3, 3, 4, 2, 3};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.row_lower_ = {32.9999949967, 12.2450000049, -kHighsInf, 50.9999980131,
                   -kHighsInf};
  lp.row_upper_ = {kHighsInf, kHighsInf, -4.875, kHighsInf, -3.4099960003};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8, 11, 15, 21};
  lp.a_matrix_.index_ = {0, 2, 3, 5, 2, 3, 4, 5, 0, 4, 5,
                         0, 1, 3, 5, 0, 1, 2, 3, 4, 5};
  lp.a_matrix_.value_ = {7.9999999993,
                         2,
                         0.9999999993,
                         3.0000000002,
                         5.9999999987,
                         3.0000000031,
                         2.3699999993,
                         9.0000000051,
                         -5.5000099998,
                         -7.999998,
                         3.1250000003,
                         6.000000001,
                         6,
                         7.5000010037,
                         4.9999980021,
                         -7.7500000008,
                         3.9999999994,
                         5.17,
                         -2.9999990005,
                         9.0000009993,
                         -5.749999994};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.resetThreadScheduler(true);
  h.setOptionValue("threads", 1);
  h.setOptionValue("presolve", kHighsOffString);
  for (HighsInt seed = 0; seed < 10; seed++) {
    h.clearSolver();
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 50) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-propagate-slightly-violated-cut", "[highs_test_mip_solver]") {
  // The only feasible point is (2, 0, 2, 1, 2, 1). A conflict cut misses it by
  // 3.4e-7, and its coefficient for the second column is 0.113. Propagating the
  // cut used to give x1 >= 3e-6, and so x1 >= 1, and the model was called
  // infeasible, depending on the seed
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {1, 3, 3, 3, 2, 4};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {2, 4, 3, 3, 4, 1};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 18.1600240104, 27.9299919935, -kHighsInf,
                   -kHighsInf};
  lp.row_upper_ = {25.5799910019, kHighsInf, kHighsInf, 18.1599980028,
                   39.4200020188};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 6, 11, 16, 21, 25};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 0, 1, 3, 4, 5, 0, 1,
                         2, 4, 5, 0, 1, 3, 4, 5, 0, 2, 3, 4};
  lp.a_matrix_.value_ = {8.980000007,
                         -1.875002,
                         6.8199999999,
                         7.809998989,
                         -7.125,
                         0.4199919991,
                         6.3500000001,
                         8.7599820024,
                         15.6199999998,
                         -5.499987999,
                         0.8400000084,
                         8.9999959998,
                         17.5199660008,
                         1,
                         5.75,
                         4.6799999999,
                         6.35,
                         8.7599820005,
                         15.6199979996,
                         -5.4999999982,
                         0.8399999996,
                         17.9600010059,
                         -8.06,
                         15.620000007,
                         2};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.resetThreadScheduler(true);
  h.setOptionValue("threads", 1);
  h.setOptionValue("presolve", kHighsOffString);
  for (HighsInt seed = 0; seed < 10; seed++) {
    h.clearSolver();
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 19) < 1e-6);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("implied-bound-rounding-error-small-coefficient",
          "[highs_test_mip_solver]") {
  // Presolve leaves 9.0000000007 x + 1.0000018590972104e-09 y >= 9.0000000007
  // with a side that is a rounding error of 1.8e-15 above the coefficient of x.
  // With x = 1 it used to conclude y >= 1.8e-6, which it rounded to 1, and
  // ended at 28
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 5;
  lp.col_cost_ = {7, 3, 5, 8, 7, 2, 3, 5, 4};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 4, 1, 1, 1, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.row_lower_ = {5, 37.9999980071, 32.999994025, 2.9999950008, 10.0000000006};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 6, 11, 14, 19, 23};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 6, 8, 4, 5, 6, 7, 8, 6,
                         7, 8, 2, 3, 4, 6, 7, 0, 2, 4, 7};
  lp.a_matrix_.value_ = {9.000005,
                         -9,
                         9,
                         9,
                         5,
                         4,
                         8.9999999997,
                         9.0000000007,
                         5.000000007,
                         5.999998,
                         2,
                         15.000000021,
                         17.999994004,
                         6,
                         7,
                         3,
                         4,
                         -1,
                         -3.9999999992,
                         -8.0000000009,
                         4,
                         1.0000000003,
                         9};
  checkOptimumOfPresolve(lp, 24);
}

TEST_CASE("mip-integral-row-side-rounding", "[highs_test_mip_solver]") {
  // The equation has the coefficient 8.0000000005 and the side 39.0000000015.
  // The MIP setup used to round the side to 39 and to keep the coefficient. The
  // root LP then had no feasible point by 1.5e-9, and LP presolve, which
  // divides that by 5e-6, called it infeasible. The search ended at 18
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 5;
  lp.col_cost_ = {2, 2, 1, 7, 5, 1, 8};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {4, 1, 4, 1, 1, 1, 1};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.row_lower_ = {14, 39.0000000015, 5.000005, 7.000015, 39.0000050015};
  lp.row_upper_ = {kHighsInf, 39.0000000015, kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 9, 12, 15, 19};
  lp.a_matrix_.index_ = {0, 3, 4, 5, 6, 0, 2, 5, 6, 1,
                         4, 6, 0, 1, 4, 0, 2, 5, 6};
  lp.a_matrix_.value_ = {8,
                         3,
                         5,
                         8,
                         -3.0000000003,
                         7,
                         8.0000000005,
                         8,
                         3,
                         5.000005,
                         8.9999999993,
                         7,
                         -8,
                         15.000015,
                         26.9999999979,
                         7,
                         8.0000000005,
                         8.000005,
                         3.0000000009};
  checkOptimumOfPresolve(lp, 8);
}

TEST_CASE("mip-fresh-lp-reports-to-worker", "[highs_test_mip_solver]") {
  // HighsSearch::branch solves a node whose integer columns are all fixed on a
  // fresh LP when the LP of the worker has failed. If that LP is unbounded, its
  // feasible point is a solution. In a parallel round it belongs to the worker,
  // and it was written to the shared incumbent
  // objective: min -y
  // columns: x (integer, fixed at 1), y >= 0 (continuous)
  // row: y - x >= 0
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, -1};
  lp.col_lower_ = {1, 0};
  lp.col_upper_ = {1, kHighsInf};
  lp.row_lower_ = {0};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {-1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  HighsProfiling profiling;
  profiling.multi_threaded = false;
  profiling.initialize(mipsolver.timer_, true);
  mipsolver.setProfiling(&profiling);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.epsilon = 1e-9;
  mipdata.rowintegral.assign(lp.num_row_, false);
  highs::parallel::initialize_scheduler(1);
  mipdata.postSolveStack.initializeIndexMaps(lp.num_row_, lp.num_col_);
  mipdata.setupDomainPropagation();
  mipdata.integral_cols = {0};
  mipdata.continuous_cols = {1};

  // two workers in a parallel round
  for (HighsInt i = 0; i < 2; ++i)
    mipdata.workers.emplace_back(mipsolver, &mipdata.getLp(),
                                 &mipdata.getDomain(), &mipdata.getCutPool(),
                                 &mipdata.getConflictPool(),
                                 &mipdata.getPseudoCost());
  HighsMipWorker& worker = mipdata.workers[1];
  HighsLpRelaxation& lprelaxation = mipdata.getLp();
  lprelaxation.setProfiling(&profiling);
  lprelaxation.setMipWorker(worker);
  lprelaxation.loadModel();
  mipsolver.setParallelLock(true);
  REQUIRE(mipdata.parallelLockActive());

  // The LP of the worker is not solved, as after a failure
  HighsSearch& search = *worker.search_ptr_;
  search.createNewNode();
  REQUIRE(search.branch() == HighsSearch::NodeResult::kLpInfeasible);
  REQUIRE(mipdata.unbounded_node_found);

  REQUIRE(worker.solutions_.size() == 1);
  REQUIRE(worker.upper_bound < kHighsInf);
  REQUIRE(mipdata.upper_bound == kHighsInf);
  REQUIRE(mipdata.incumbent.empty());

  mipsolver.setParallelLock(false);
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-orbitope-rounding", "[highs_test_mip_solver]") {
  // An orbitope can move the branching column of a fractional column to another
  // column of its row. Rounding the LP solution took the moved column, so the
  // fractional one kept its value in the point that was offered
  // objective: min -x0 - x1, binary
  // row: 2 x0 + 2 x1 <= 1
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {1};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {2, 2};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  HighsProfiling profiling;
  profiling.multi_threaded = false;
  profiling.initialize(mipsolver.timer_, true);
  mipsolver.setProfiling(&profiling);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.epsilon = 1e-9;
  mipdata.rowintegral.assign(lp.num_row_, false);
  highs::parallel::initialize_scheduler(1);
  mipdata.postSolveStack.initializeIndexMaps(lp.num_row_, lp.num_col_);
  mipdata.setupDomainPropagation();
  mipdata.integral_cols = {0, 1};
  mipdata.uplocks = {1, 1};
  mipdata.downlocks = {0, 0};

  // two workers in a parallel round
  for (HighsInt i = 0; i < 2; ++i)
    mipdata.workers.emplace_back(mipsolver, &mipdata.getLp(),
                                 &mipdata.getDomain(), &mipdata.getCutPool(),
                                 &mipdata.getConflictPool(),
                                 &mipdata.getPseudoCost());
  HighsMipWorker& worker = mipdata.workers[1];
  HighsLpRelaxation& lprelaxation = mipdata.getLp();
  lprelaxation.setProfiling(&profiling);
  lprelaxation.setMipWorker(worker);
  lprelaxation.loadModel();
  mipsolver.setParallelLock(true);
  REQUIRE(mipdata.parallelLockActive());

  // The LP solution has one column at 1/2. In one of the two orders of the
  // orbitope the other column comes first
  for (HighsInt first = 0; first < 2; ++first) {
    HighsOrbitopeMatrix orbitope;
    orbitope.rowLength = 2;
    orbitope.numRows = 1;
    orbitope.numSetPackingRows = 1;
    orbitope.rowIsSetPacking = {HighsOrbitopeMatrix::kRowPacking};
    orbitope.matrix = {first, 1 - first};
    mipdata.symmetries.clear();
    for (HighsInt i = 0; i < 2; ++i) {
      orbitope.columnToRow.insert(i, 0);
      mipdata.symmetries.columnToOrbitope.insert(i, 0);
    }
    mipdata.symmetries.orbitopes.push_back(std::move(orbitope));

    worker.solutions_.clear();
    worker.upper_bound = kHighsInf;
    REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);
    // branching is on the first column of the orbitope
    REQUIRE(lprelaxation.getFractionalIntegers().size() == 1);
    REQUIRE(lprelaxation.getFractionalIntegers()[0].first == first);

    REQUIRE(worker.solutions_.size() == 1);
    for (double value : std::get<0>(worker.solutions_[0]))
      REQUIRE(value == std::round(value));
    REQUIRE(worker.upper_bound == 0);
  }

  mipsolver.setParallelLock(false);
  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-transformed-lp-tightened-bound", "[highs_test_mip_solver]") {
  // The transformed LP measures the distances of the LP solution to the bounds
  // of a column. Cleaning up the variable bounds may tighten those bounds, here
  // from an infinite lower bound of a free integer column to a finite one
  // objective: min x
  // columns: x (free integer), y (binary)
  // row: x >= -5
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {-kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, 1};
  lp.row_lower_ = {-5};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  HighsProfiling profiling;
  profiling.multi_threaded = false;
  profiling.initialize(mipsolver.timer_, true);
  mipsolver.setProfiling(&profiling);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  mipdata.feastol = 1e-6;
  mipdata.epsilon = 1e-9;
  mipdata.rowintegral.assign(lp.num_row_, false);
  highs::parallel::initialize_scheduler(1);
  mipdata.setupDomainPropagation();
  mipdata.integral_cols = {0, 1};

  HighsLpRelaxation& lprelaxation = mipdata.getLp();
  lprelaxation.setProfiling(&profiling);
  lprelaxation.loadModel();
  REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);
  REQUIRE(lprelaxation.getSolution().col_value[0] == -5.0);

  // x >= 100 y - 150 implies x >= -150
  HighsDomain& domain = mipdata.getDomain();
  mipdata.implications.addVLB(0, 1, 100.0, -150.0);
  REQUIRE(domain.col_lower_[0] == -kHighsInf);
  HighsTransformedLp transLp(lprelaxation, mipdata.implications, domain);
  REQUIRE(domain.col_lower_[0] == -150.0);
  REQUIRE(transLp.boundDistance(0) == 145.0);

  // With x = x' - 150 and x' >= 0, the row -x <= 5 is -x' <= -145
  std::vector<double> vals = {-1.0};
  std::vector<double> upper;
  std::vector<double> solval;
  std::vector<HighsInt> inds = {0};
  double rhs = 5.0;
  bool integersPositive = false;
  REQUIRE(transLp.transform(vals, upper, solval, inds, rhs, integersPositive));
  REQUIRE(vals == std::vector<double>{-1.0});
  REQUIRE(solval == std::vector<double>{145.0});
  REQUIRE(rhs == -145.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dynamic-row-matrix-columns", "[highs_test_mip_solver]") {
  // Rows are added, unlinked from the columns and removed at random. Each
  // column has to give the entries of its linked rows, the latest row first
  const HighsInt num_col = 6;
  struct Row {
    HighsInt index;
    std::vector<double> values;
    bool linked;
  };
  std::vector<Row> rows;  // in the order in which they were added
  HighsDynamicRowMatrix matrix(num_col);
  HighsRandom random(1);
  for (HighsInt step = 0; step < 2000; step++) {
    // many rows at first, then few
    const bool add = random.integer(1000) < (step < 1000 ? 700 : 450);
    if (add || rows.empty()) {
      Row row{0, std::vector<double>(num_col), random.integer(8) != 0};
      std::vector<HighsInt> index;
      std::vector<double> value;
      for (HighsInt col = 0; col < num_col; col++) {
        if (random.integer(3) == 0) continue;
        row.values[col] = random.integer(2) ? step + 1 : -step - 1;
        index.push_back(col);
        value.push_back(row.values[col]);
      }
      row.index =
          matrix.addRow(index.data(), value.data(), index.size(), row.linked);
      rows.push_back(row);
    } else {
      const HighsInt k = random.integer(rows.size());
      if (random.integer(2)) {
        matrix.unlinkColumns(rows[k].index);
        rows[k].linked = false;
      } else {
        matrix.removeRow(rows[k].index);
        rows.erase(rows.begin() + k);
      }
    }
    for (HighsInt col = 0; col < num_col; col++) {
      std::vector<std::pair<HighsInt, double>> positive, negative;
      for (auto row = rows.rbegin(); row != rows.rend(); ++row) {
        if (!row->linked || row->values[col] == 0) continue;
        (row->values[col] > 0 ? positive : negative)
            .emplace_back(row->index, row->values[col]);
      }
      std::vector<std::pair<HighsInt, double>> visited;
      const auto visit = [&](HighsInt row, double value) {
        visited.emplace_back(row, value);
        return true;
      };
      matrix.forEachPositiveColumnEntry(col, visit);
      REQUIRE(visited == positive);
      visited.clear();
      matrix.forEachNegativeColumnEntry(col, visit);
      REQUIRE(visited == negative);
    }
  }
}

TEST_CASE("mip-conflict-reason-in-reused-cut-slot", "[highs_test_mip_solver]") {
  // A bound change names the cut that it comes from by the slot of the cut in
  // its pool. The cut can age out while the bound change still stands, and the
  // next cut takes the slot. Conflict analysis then explained x >= 1 with the
  // new cut x + z <= 1, and learned that z = 1 implies x = 1. The point
  // (0, 0, 1) satisfies both cuts
  const HighsInt x = 0;
  const HighsInt y = 1;
  const HighsInt z = 2;
  const std::vector<double> point = {0, 0, 1};
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_.assign(3, 0);
  lp.col_lower_.assign(3, 0);
  lp.col_upper_.assign(3, 1);
  lp.integrality_.assign(3, HighsVarType::kInteger);
  // a redundant row
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {3};
  lp.a_matrix_.num_col_ = 3;
  lp.a_matrix_.num_row_ = 1;
  lp.a_matrix_.start_ = {0, 1, 2, 3};
  lp.a_matrix_.index_ = {0, 0, 0};
  lp.a_matrix_.value_ = {1, 1, 1};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);

  // the domains refer to the pools until they are destroyed
  HighsCutPool cutpool(3, 5, 100, 0);
  HighsConflictPool conflictpool(5, 100);
  HighsCallback callback(&highs);
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, highs.getOptions(), lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();
  mipsolver.mipdata_->nodequeue.setNumCol(3);
  HighsDomain& globaldom = mipsolver.mipdata_->getDomain();
  globaldom.addCutpool(cutpool);
  globaldom.addConflictPool(conflictpool);

  auto addCut = [&](std::vector<HighsInt> inds, std::vector<double> vals,
                    double rhs) {
    return cutpool.addCut(mipsolver, inds.data(), vals.data(), inds.size(),
                          rhs);
  };
  const HighsInt slot = addCut({x, y}, {-1, 1}, 0);

  // the cut y <= x gives x >= 1
  HighsDomain localdom = globaldom;
  localdom.changeBound(HighsBoundType::kLower, z, 1);
  localdom.propagate();
  localdom.changeBound(HighsBoundType::kLower, y, 1);
  localdom.propagate();
  REQUIRE(!localdom.infeasible());
  REQUIRE(localdom.col_lower_[x] == 1);

  while (cutpool.getNumCuts() > 0) cutpool.performAging();
  REQUIRE(addCut({x, z}, {1, 1}, 1) == slot);
  localdom.propagate();
  REQUIRE(localdom.infeasible());

  localdom.conflictAnalysis(conflictpool, globaldom,
                            mipsolver.mipdata_->getPseudoCost());
  REQUIRE(conflictpool.getNumConflicts() > 0);
  // a conflict says that its bound changes cannot all hold
  for (const std::pair<HighsInt, HighsInt>& range :
       conflictpool.getConflictRanges()) {
    bool allHold = true;
    for (HighsInt i = range.first; i < range.second; i++) {
      const HighsDomainChange& domchg =
          conflictpool.getConflictEntryVector()[i];
      allHold = allHold && (domchg.boundtype == HighsBoundType::kLower
                                ? point[domchg.column] >= domchg.boundval
                                : point[domchg.column] <= domchg.boundval);
    }
    REQUIRE(!allHold);
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("variable-bound-of-integer-column", "[highs_test_mip_solver]") {
  // Cut generation replaces an integer column x by its distance to a variable
  // bound c + a y and takes that distance for an integer. Bounds such as
  // x >= 1.5 y were stored as they are, and a cut could then remove the
  // optimum. Both values of the bound have to be integers.
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 1, 1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {9, 1, 9};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {1};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2, 3};
  lp.a_matrix_.index_ = {0, 0, 0};
  lp.a_matrix_.value_ = {1, 1, 1};

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);
  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;

  using VarBound = HighsImplications::VarBound;
  // adds one bound of column col on binary column 1 and returns what is stored
  auto store = [&](const bool upper, const HighsInt col, const double coef,
                   const double constant) {
    HighsMipSolver mipsolver(callback, options, lp, solution);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    mipsolver.mipdata_->feastol = 1e-6;
    mipsolver.mipdata_->setupDomainPropagation();
    HighsImplications& implications = mipsolver.mipdata_->implications;
    const HighsInt row = 0;
    if (upper)
      implications.addVUB(col, 1, coef, constant, row);
    else
      implications.addVLB(col, 1, coef, constant, row);
    std::vector<VarBound> stored;
    (upper ? implications.getVubs(col) : implications.getVlbs(col))
        .for_each([&](HighsInt binCol, const VarBound& bound) {
          REQUIRE(binCol == 1);
          stored.push_back(bound);
        });
    REQUIRE(stored.size() == 1);
    return stored[0];
  };
  auto check = [&](const VarBound& bound, const double coef,
                   const double constant, const HighsInt origin = 0) {
    REQUIRE(bound.coef == coef);
    REQUIRE(bound.constant == constant);
    REQUIRE(bound.origin == origin);
  };

  // an integer constant with a fractional coefficient
  check(store(false, 0, 1.5, 0), 2, 0);
  check(store(false, 0, -1.5, 4), -1, 4);
  check(store(true, 0, 1.5, 4), 1, 4);
  check(store(true, 0, -1.5, 4), -2, 4);
  // both fractional: x <= 4 at y = 0 and x <= 2 at y = 1
  check(store(true, 0, -1.7, 4.5), -2, 4);
  check(store(false, 0, 1.7, 1.5), 2, 2);
  // no finite bound at y = 1
  check(store(true, 0, kHighsInf, 2.5), kHighsInf, 2);
  // rounding errors do not move the bound by a unit. The row does not belong to
  // a bound that allows more than the row
  check(store(true, 0, -2, 5 - 1e-15), -2, 5);
  check(store(true, 0, -2, 5 - 5e-7), -2, 5, -1);
  check(store(false, 0, 2, 5e-7), 2, 0, -1);
  // the bound of a continuous column stays
  check(store(true, 2, -1.7, 4.5), -1.7, 4.5);

  highs.resetThreadScheduler(true);
}

TEST_CASE("variable-bound-cut-removes-optimum", "[highs_test_mip_solver]") {
  // Columns 3 and 5 have no upper bound and get the bounds x3 >= 10/3 x6 and
  // x5 >= 10 x7. A cut that took x3 - 10/3 x6 for an integer removed the
  // optimum, 25, and the solve ended at 26. Probing hides this, since it finds
  // x3 >= 4 x6 and that replaces the fractional bound.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 9;
  lp.col_cost_ = {0, 4, 0, 3, 0, 5, -9, -32};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_.assign(6, kHighsInf);
  lp.col_upper_.resize(8, 1);
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.row_lower_ = {0, 0, 10};
  lp.row_lower_.resize(9, -kHighsInf);
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf, 1, 2, 2, 2, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18};
  lp.a_matrix_.index_ = {3, 6, 5, 7, 0, 2, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0};
  lp.a_matrix_.value_ = {3,  -10, 1,  -10, 1,  1, 1,  -1, 1,
                         -1, 1,   -1, 1,   -1, 1, -1, 1,  -1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("presolve_rule_off", 1 << kPresolveRuleProbing) ==
          HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 25) < 1e-5);
  h.resetThreadScheduler(true);
}

TEST_CASE("long-implication-chain", "[highs_test_mip_solver]") {
  // Fixing a binary column applies its implications, which fix further ones.
  // Each step used to be a call inside the one before, so that a long chain
  // overflowed the stack. A step fixes the next column of the chain and two
  // more that hang off it, so that several columns wait at the depth limit.
  const HighsInt length = 200000;
  const HighsInt ncols = 3 * length;
  HighsLp lp;
  lp.num_col_ = ncols;
  lp.num_row_ = 0;
  lp.col_cost_.assign(ncols, 0.0);
  lp.col_lower_.assign(ncols, 0.0);
  lp.col_upper_.assign(ncols, 1.0);
  lp.integrality_.assign(ncols, HighsVarType::kInteger);
  lp.a_matrix_.start_.assign(ncols + 1, 0);

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.passModel(lp);
  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  mipsolver.mipdata_->feastol = 1e-6;
  mipsolver.mipdata_->setupDomainPropagation();
  HighsCliqueTable& cliquetable = mipsolver.mipdata_->cliquetable;

  // column "from" at 0 forces column "to" to 0
  auto addImplication = [&](const HighsInt from, const HighsInt to) {
    HighsCliqueTable::CliqueVar clique[] = {{from, 0}, {to, 1}};
    cliquetable.doAddClique(clique, 2);
  };
  for (HighsInt i = 0; i != length; ++i) {
    addImplication(3 * i, 3 * i + 1);
    if (i + 1 != length) addImplication(3 * i, 3 * i + 3);
    addImplication(3 * i + 1, 3 * i + 2);
  }

  HighsDomain domain = mipsolver.mipdata_->getDomain();
  domain.changeBound(HighsBoundType::kUpper, 0, 0.0);
  REQUIRE(!domain.infeasible());
  HighsInt numFixed = 0;
  for (HighsInt i = 0; i != ncols; ++i) numFixed += domain.col_upper_[i] == 0.0;
  REQUIRE(numFixed == ncols);

  // Two columns at the end can't both be 0. The conflict is found, and nothing
  // of it is left after backtracking.
  HighsCliqueTable::CliqueVar clique[] = {{ncols - 1, 0}, {ncols - 4, 0}};
  cliquetable.doAddClique(clique, 2);
  domain.backtrack();
  REQUIRE(domain.col_upper_[ncols - 1] == 1.0);
  domain.changeBound(HighsBoundType::kUpper, 0, 0.0);
  REQUIRE(domain.infeasible());
  domain.backtrack();
  REQUIRE(!domain.infeasible());
  domain.changeBound(HighsBoundType::kUpper, 1, 0.0);
  REQUIRE(!domain.infeasible());
  REQUIRE(domain.col_upper_[2] == 0.0);
  REQUIRE(domain.col_upper_[3] == 1.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-start-with-integral-objective", "[highs_test_mip_solver]") {
  // Cover three rows with as few columns as possible. The LP needs 4.3, so a
  // start with 5 columns is optimal as soon as the LP is solved. HiGHS used to
  // take the start before it knew that the objective is integral. The cutoff
  // was then 5 - 1e-6 instead of 4, and it took 16 nodes to reach it
  HighsLp lp;
  lp.num_col_ = 14;
  lp.num_row_ = 3;
  lp.col_cost_.assign(14, 1);
  lp.col_lower_.assign(14, 0);
  lp.col_upper_.assign(14, 1);
  lp.integrality_.assign(14, HighsVarType::kInteger);
  lp.row_lower_ = {128, 102, 140};
  lp.row_upper_.assign(3, kHighsInf);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 14, 28, 42};
  for (HighsInt row = 0; row < 3; row++)
    for (HighsInt col = 0; col < 14; col++)
      lp.a_matrix_.index_.push_back(col);
  lp.a_matrix_.value_ = {13, 9,  21, 12, 36, 33, 35, 29, 18, 11, 36, 6,  29, 32,
                         5,  33, 22, 19, 11, 25, 6,  6,  6,  39, 5,  29, 18, 32,
                         6,  38, 19, 33, 36, 40, 19, 27, 19, 19, 34, 23, 6,  31};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  HighsSolution start;
  start.col_value = {0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1};
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 5) < 1e-6);
  REQUIRE(h.getInfo().mip_node_count <= 1);

  h.resetThreadScheduler(true);
}

TEST_CASE("doubleton-equation-small-coefficient", "[highs_test_mip_solver]") {
  // min y - x,  1.4e-9 x + 0.001 y = 0.0020000014,  x binary,  y <= 4
  // Only x = 1 and y = 2 satisfy the equation. The ratio of the coefficients is
  // 714285.71. Presolve used to take it as an integer, because the row then
  // misses by less than 1e-9, and ended at 2 with x = 0
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 4};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {0.0020000014};
  lp.row_upper_ = {0.0020000014};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1.4e-9, 0.001};
  checkOptimumOfPresolve(lp, 1);
}

TEST_CASE("substitution-leaves-small-coefficient", "[highs_test_mip_solver]") {
  // min z + v + w
  // 2 x + y = 2
  // 4.0000000008 x + 2 y + 1e-4 z + 3 v + 5 w = 12.0002000008
  // x, v, w binary,  y <= 2,  z <= 4
  // The substitution of y leaves 8e-10 x in the second row. Presolve used to
  // drop that term. The row then asked for z >= 2.000008, which was rounded to
  // 3, and the model ended as infeasible. The only solution has x = 1, z = 2
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 1, 1, 1};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 2, 4, 1, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {2, 12.0002000008};
  lp.row_upper_ = {2, 12.0002000008};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 7};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {2, 1, 4.0000000008, 2, 1e-4, 3, 5};
  checkOptimumOfPresolve(lp, 4);
}

TEST_CASE("load-small-coefficient", "[highs_test_mip_solver]") {
  // min z + v + w,  8e-10 x + 1e-4 z + 3 v + 5 w = 8.0002000008
  // x, v, w binary,  z <= 4
  // The coefficient 8e-10 used to be dropped when the model was loaded. The row
  // then asked for z >= 2.000008, which was rounded to 3, and the model ended
  // as infeasible, also without presolve. The only solution has x = 1, z = 2
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 1, 1, 1};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {1, 4, 1, 1};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {8.0002000008};
  lp.row_upper_ = {8.0002000008};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4};
  lp.a_matrix_.index_ = {0, 1, 2, 3};
  lp.a_matrix_.value_ = {8e-10, 1e-4, 3, 5};
  checkOptimumOfPresolve(lp, 4);
}

TEST_CASE("lp-relaxation-small-coefficient", "[highs_test_mip_solver]") {
  // min z
  // 0.6 x + 0.3 y - 1e-10 z <= 1.4999999998
  // 2 x + y - 2 v >= 5
  // 20 x + 10 y + 5e-6 z + 5e-6 w + 14 v = 50.00002
  // x, w <= 2,  y, z <= 3,  v binary
  // The LP relaxation used to drop the coefficient -1e-10 that the MIP keeps.
  // Its first row then missed by 2e-10, which raised the bound on z from 2 to
  // 2.002, and the model ended at 3
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 1, 0, 0};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {2, 3, 3, 2, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 5, 50.00002};
  lp.row_upper_ = {1.4999999998, kHighsInf, 50.00002};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 11};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 4, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {0.6, 0.3, -1e-10, 2, 1, -2, 20, 10, 5e-6, 5e-6, 14};
  checkOptimumOfPresolve(lp, 2);
}

TEST_CASE("simple-probing-small-coefficient", "[highs_test_mip_solver]") {
  // min -x - z,  1e-5 x + 1.0001e-5 y + 1.5e-9 z = 1.00015e-5,  all binary
  // The only solution has x = z = 1. Presolve used to take the row as x + y = 1
  // with z free, because the row misses that by less than 1e-9, and ended at -1
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, 0, -1};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_.assign(3, 1);
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {1.00015e-5};
  lp.row_upper_ = {1.00015e-5};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {1e-5, 1.0001e-5, 1.5e-9};
  checkOptimumOfPresolve(lp, -2);
}

TEST_CASE("scaled-side-rounding-error", "[highs_test_mip_solver]") {
  // min x + y + 3 z
  // w <= z,  2 x + y + 6 z >= 9,  1e-8 x + 1e-6 y + 70 w >= 70.00000101
  // x, y binary,  z, w <= 2
  // With w = 1 the last row asks for x = y = 1. Presolve scales what is left of
  // it by a large factor, and used to round the side past an integer because of
  // its rounding error. It then ended at 6
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 1, 3, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {1, 1, 2, 2};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 9, 70.00000101};
  lp.row_upper_ = {0, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 8};
  lp.a_matrix_.index_ = {2, 3, 0, 1, 2, 0, 1, 3};
  lp.a_matrix_.value_ = {-1, 1, 2, 1, 6, 1e-8, 1e-6, 70};
  checkOptimumOfPresolve(lp, 5);

  // min x,  90 z + 0.8 x = 9000.8,  2.83 a + b + 6000 x = 6000
  // a = b = 0,  x <= 500,  z <= 100,  a, b and z integer
  // The only solution is x = 1 and z = 100. Presolve substitutes x, which
  // leaves an error of 1.5e-8 in the side of the second row. A factor of 100
  // makes the coefficients integral. The side was then not integral within the
  // tolerance, and the model ended as infeasible
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0, 1};
  lp.col_upper_ = {0, 0, 100, 500};
  lp.integrality_[3] = HighsVarType::kContinuous;
  lp.row_lower_ = {9000.8, 6000};
  lp.row_upper_ = {9000.8, 6000};
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {2, 3, 0, 1, 3};
  lp.a_matrix_.value_ = {90, 0.8, 2.83, 1, 6000};
  checkOptimumOfPresolve(lp, 1);
}

TEST_CASE("integral-row-side-rounding-error", "[highs_test_mip_solver]") {
  // min w,  0.7 x + 9000 y = 2475007,  7000 x - 7 u + d t + w = 70005
  // x <= 53,  y <= 930,  u <= 1,  t <= 3,  2 <= w <= 6,  all but x integer
  // The first row holds for x = 10 and y = 275 only, so w = 5 + 7 u - d t.
  // Presolve substitutes x, which leaves an error of 2e-6 in the side of the
  // second row. That is too much for the test whether the side of an integral
  // equation is integral, and the models ended as infeasible
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 0, 0, 1};
  lp.col_lower_ = {0, 0, 0, 0, 2};
  lp.col_upper_ = {53, 930, 1, 3, 6};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[0] = HighsVarType::kContinuous;
  lp.row_lower_ = {2475007, 70005};
  lp.row_upper_ = {2475007, 70005};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 2, 3, 4};
  lp.a_matrix_.value_ = {0.7, 9000, 7000, -7, 2, 1};
  checkOptimumOfPresolve(lp, 3);
  lp.a_matrix_.value_[4] = 2.5;
  checkOptimumOfPresolve(lp, 5);

  // min -b + 3 y,  5.649 a + 0.08 z - 8000 w = -71993.711
  // 2000 z + 0.5 b - 9 y <= 16000,  z <= 200,  w <= 10 integer,  a, b, y binary
  // The rows ask for a = 1, z = 8 and w = 9, which leaves 0.5 b <= 9 y.
  // Presolve substitutes z, with an error of 1e-7 in the side of the second
  // row, and the row became 0.5 b - 0.5000001 y <= -1e-7. That cuts off
  // b = y = 0, and the model ended at 2. The side must be rounded as in b <= y
  lp.col_cost_ = {0, 0, 0, -1, 3};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 200, 10, 1, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[1] = HighsVarType::kContinuous;
  lp.row_lower_ = {-71993.711, -kHighsInf};
  lp.row_upper_ = {-71993.711, 16000};
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 1, 3, 4};
  lp.a_matrix_.value_ = {5.649, 0.08, -8000, 2000, 0.5, -9};
  checkOptimumOfPresolve(lp, 0);

  // min x - 2 y + 5 z,  1.75 x + 3.875 y - 16 z = 122500000000007.75
  // 12 x + 4 z <= 8.4e14,  7e13 <= x <= 7e13 + 5,  y <= 5,  z <= 2,  all
  // integer The only solution is x = 7e13, y = 2 and z = 0. The rounding error
  // of such a side can be more than 0.5. If presolve allowed for all of it,
  // rounding both sides would make a range of the equation, and presolve would
  // not end
  lp.num_col_ = 3;
  lp.col_cost_ = {1, -2, 5};
  lp.col_lower_ = {7e13, 0, 0};
  lp.col_upper_ = {7e13 + 5, 5, 2};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {122500000000007.75, -kHighsInf};
  lp.row_upper_ = {122500000000007.75, 8.4e14};
  lp.a_matrix_.start_ = {0, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 2};
  lp.a_matrix_.value_ = {1.75, 3.875, -16, 12, 4};
  checkOptimumOfPresolve(lp, 7e13 - 4);
}

TEST_CASE("row-missed-by-rounding-error", "[highs_test_mip_solver]") {
  // min c p + d q,  0.7 x + 9000 y = 2475007,  7000 x + p + q = 70005
  // x <= 53,  y <= 930 integer
  // The first row holds for x = 10 and y = 275 only, so p + q = 5. Presolve
  // substitutes x, and then asks for p + q = 5.000004, because the side of the
  // second row was 2.5e10. No test may take that error for a violated row
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.row_lower_ = {2475007, 70005};
  lp.row_upper_ = {2475007, 70005};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {0, 1, 0, 2, 3};
  lp.a_matrix_.value_ = {0.7, 9000, 7000, 1, 1};
  const HighsVarType integer = HighsVarType::kInteger;
  const HighsVarType continuous = HighsVarType::kContinuous;

  // p <= 6 integer and q = 0. It used to end as infeasible, like the next two
  lp.col_cost_ = {0, 0, 1, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {53, 930, 6, 0};
  lp.integrality_ = {continuous, integer, integer, integer};
  checkOptimumOfPresolve(lp, 5);
  // p <= 5 continuous and q = 0
  lp.col_upper_[2] = 5;
  lp.integrality_[2] = continuous;
  checkOptimumOfPresolve(lp, 5);
  // p <= 4 and q <= 1 continuous
  lp.col_upper_ = {53, 930, 4, 1};
  lp.integrality_[3] = continuous;
  checkOptimumOfPresolve(lp, 4);

  // p <= 5 continuous and q binary with a cost of 10. Presolve used to fix q at
  // 1, because q = 0 leaves p = 5.000004, and ended at 10
  lp.col_cost_ = {0, 0, 0, 10};
  lp.col_upper_ = {53, 930, 5, 1};
  lp.integrality_[3] = integer;
  checkOptimumOfPresolve(lp, 0);

  // p <= 5 integer and q <= 3 continuous. Presolve used to round the bound
  // p >= 2.000004 up to 3
  lp.col_cost_ = {0, 0, 1, 0};
  lp.col_upper_ = {53, 930, 5, 3};
  lp.integrality_ = {continuous, integer, integer, continuous};
  checkOptimumOfPresolve(lp, 2);

  // -7 p + q with p binary and 2 <= q <= 6 integer: the side must be integral
  lp.a_matrix_.value_[3] = -7;
  lp.col_cost_ = {0, 0, 0, 1};
  lp.col_lower_[3] = 2;
  lp.col_upper_ = {53, 930, 1, 6};
  lp.integrality_[3] = integer;
  checkOptimumOfPresolve(lp, 5);

  // min y + b,  9e-12 x + 60 y = 60.000000000009,  x, y <= 1,  b binary
  // Only x = y = 1 is feasible. The side is stored as 60.000000000009 less
  // 2e-15, which is 2e-4 of x. The bound of y then used to give x >= 1.00002 or
  // so
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 1, 1};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_.assign(3, 1);
  lp.integrality_ = {continuous, continuous, integer};
  lp.row_lower_ = {60.000000000009};
  lp.row_upper_ = {60.000000000009};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {9e-12, 60};
  checkOptimumOfPresolve(lp, 1);
}

TEST_CASE("doubleton-equation-fixes-both-columns", "[highs_test_mip_solver]") {
  // min x,  0.6 x + 10000 y = 1.8,  6000 x + 0.01 y = 18000,  x <= 3,  y binary
  // The second row fixes x at 3 and y at 0. Presolve used to substitute y all
  // the same. The side of the first row then became 1.8 - 1.8e10 and, with x
  // removed, differed from 0 by the rounding error. Divided by the coefficients
  // that was more than the tolerance, and the model ended as infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {3, 1};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {1.8, 18000};
  lp.row_upper_ = {1.8, 18000};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {0.6, 10000, 6000, 0.01};
  checkOptimumOfPresolve(lp, 3);

  // min x,  0.3 z + 0.6 w = 3,  4 x - 0.02 y = 3.96,  0.08 b + 200 y <= 400
  // 900 z + 0.7 x = 0.7,  x <= 1,  y <= 2,  z <= 2 and w <= 5 integer,  b
  // binary The only solution is x = 1, y = 2 and w = 5. Once w is fixed, an
  // equation gives y its value, but with a rounding error, as 2.0000000004. If
  // presolve took that, then the third row would leave -8e-8 for 0.08 b, and
  // the model would end as infeasible
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 0, 1, 0};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 2, 5, 1, 2};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {3, 3.96, -kHighsInf, 0.7};
  lp.row_upper_ = {3, 3.96, 400, 0.7};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8};
  lp.a_matrix_.index_ = {1, 2, 3, 4, 0, 4, 1, 3};
  lp.a_matrix_.value_ = {0.3, 0.6, 4, -0.02, 0.08, 200, 900, 0.7};
  checkOptimumOfPresolve(lp, 1);

  // min w,  0.9 x + 9000 y = 2475015.3,  7000 x + w = 119005,  x <= 53
  // y <= 930 and 2 <= w <= 6 integer
  // The first row holds for x = 17 and y = 275 only. The value of x has the
  // rounding error of the side, and 7000 x misses by more than the tolerance
  // for it. So the second row must know the error
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, 1};
  lp.col_lower_ = {0, 0, 2};
  lp.col_upper_ = {53, 930, 6};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger,
                     HighsVarType::kInteger};
  lp.row_lower_ = {2475015.3, 119005};
  lp.row_upper_ = {2475015.3, 119005};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 2};
  lp.a_matrix_.value_ = {0.9, 9000, 7000, 1};
  checkOptimumOfPresolve(lp, 5);

  // 5 e + 40 f = 19610,  3 c + 3 d - 8.082 g - 2.822 i = 4090.416
  // -3.746 a + 3.726 b - 0.005 d - 6.316 e + 60 g - 3 h - 10 i = -1839.454
  // a = 681,  700 <= d <= 900,  e <= 3,  b <= 6, c <= 700, -1 <= f <= 900,
  // 1 <= g <= 44, h <= 6 and i <= 1 integer
  // The first row holds for e = 2 and f = 490 only. The rounding error of the
  // second side is divided by 0.005 and rounds the bound of an integer column
  lp.num_col_ = 9;
  lp.num_row_ = 3;
  lp.col_cost_.assign(9, 0);
  lp.col_lower_ = {681, 0, 0, 700, 0, -1, 1, 0, 0};
  lp.col_upper_ = {681, 6, 700, 900, 3, 900, 44, 6, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  for (HighsInt col : {0, 3, 4})
    lp.integrality_[col] = HighsVarType::kContinuous;
  lp.row_lower_ = {19610, -1839.454, 4090.416};
  lp.row_upper_ = {19610, -1839.454, 4090.416};
  lp.a_matrix_.start_ = {0, 2, 9, 13};
  lp.a_matrix_.index_ = {4, 5, 0, 1, 3, 4, 6, 7, 8, 2, 3, 6, 8};
  lp.a_matrix_.value_ = {5,  40,  -3.746, 3.726, -0.005, -6.316, 60,
                         -3, -10, 3,      3,     -8.082, -2.822};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("singleton-row-rounding-error", "[highs_test_mip_solver]") {
  // min w,  y + 40 b = 315,  0.9 x + 9000 y = 2475015.3,  7000 x + w = 119005
  // x <= 53,  y <= 275 integer,  b binary,  2 <= w <= 6 integer
  // The first row fixes y at 275. The second one then gives x the value 17 with
  // the rounding error of its side, and 7000 x misses by more than the
  // tolerance for it. The model used to end as infeasible
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 0, 1};
  lp.col_lower_ = {0, 0, 0, 2};
  lp.col_upper_ = {53, 275, 1, 6};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.integrality_[0] = HighsVarType::kContinuous;
  lp.row_lower_ = {315, 2475015.3, 119005};
  lp.row_upper_ = {315, 2475015.3, 119005};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {1, 2, 0, 1, 0, 3};
  lp.a_matrix_.value_ = {1, 40, 0.9, 9000, 7000, 1};
  checkOptimumOfPresolve(lp, 5);
}

TEST_CASE("propagation-small-coefficient", "[highs_test_mip_solver]") {
  // 1140.12 a + 0.16 x = 1140.232,  -2.1 a - 1.2 b - 2.8 x + 49 y = 43.74
  // 2.7000000006 a + 9e-7 b + 3.6 x - 63 y <= -57.7799990994
  // a, b binary,  x, y <= 1
  // The only solution is a = b = y = 1 and x = 0.7. The rounding error of
  // 1140.232 makes the bound of x 1.4e-12 too large. In the last row that is
  // 6e-6 of b. So propagation used to round the bound of b down to 0, and the
  // model ended as infeasible without presolve
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_.assign(4, 0);
  lp.col_lower_.assign(4, 0);
  lp.col_upper_.assign(4, 1);
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {1140.232, 43.74, -kHighsInf};
  lp.row_upper_ = {1140.232, 43.74, -57.7799990994};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 6, 10};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 2, 3, 0, 1, 2, 3};
  lp.a_matrix_.value_ = {1140.12, 0.16,         -2.1, -1.2, -2.8,
                         49,      2.7000000006, 9e-7, 3.6,  -63};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("implied-bound-small-coefficient", "[highs_test_mip_solver]") {
  // min x,  1.5e-9 x - 870.2 y + 564.3 z + 305.9 w >= 0,  y + z + w >= 3
  // all binary. The second row fixes y, z and w at 1. In doubles the first row
  // then asks for 1.5e-9 x >= 1.1e-13, because its coefficients do not add up
  // to zero. Presolve used to round that bound of x to 1. The optimum is 0
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 0, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_.assign(4, 1);
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {0, 3};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 7};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 1, 2, 3};
  lp.a_matrix_.value_ = {1.5e-9, -870.2, 564.3, 305.9, 1, 1, 1};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("root-lp-implied-bound-small-coefficient",
          "[highs_test_mip_solver]") {
  // min y,  2 x + 2 z + 4 w <= 14,  10 z + 10 w >= 40
  // 4 x + 3.999999999 y + 2 z + 4.0000000015 w = 25.9999999995
  // x, y <= 2,  z, w <= 3
  // The only solution is (2, 2, 3, 1). Presolve of the root LP substitutes w,
  // which leaves 7.5e-10 z in the first row, and a rounding error of 2.7e-15 in
  // its side. It used to conclude z <= 2.9999964, and the MIP was infeasible
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 1, 0, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {2, 2, 3, 3};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 25.9999999995, 40};
  lp.row_upper_ = {14, 25.9999999995, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 7, 9};
  lp.a_matrix_.index_ = {0, 2, 3, 0, 1, 2, 3, 2, 3};
  lp.a_matrix_.value_ = {2, 2, 4, 4, 3.999999999, 2, 4.0000000015, 10, 10};
  checkOptimumOfPresolve(lp, 2);
}

TEST_CASE("mip-integral-row-coefficient-rounding", "[highs_test_mip_solver]") {
  // min z + v + w
  // -3.0000000001 x + 9 w + 14 b + 5 c = 16.9999999998
  // -9 x + 27 w + 42 b + 15.0000002 c <= 51.0000002
  // 80 u - 100 x + 3e-9 z + 40 v - 2 b = -40
  // u, z, w, c <= 2,  x, v <= 3,  b binary
  // The optimum is 2, with u = x = w = 2 and c = 1. The MIP setup used to round
  // the side of the first row to 17 and to keep the coefficient of x. Three
  // times that row and the second one then left 2e-7 c + 3e-10 x <= 2e-7, which
  // the optimum misses. The search ended at 4
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 3;
  // u, x, z, v, w, b, c
  lp.col_cost_ = {0, 0, 1, 1, 1, 0, 0};
  lp.col_lower_.assign(7, 0);
  lp.col_upper_ = {2, 3, 2, 3, 2, 1, 2};
  lp.integrality_.assign(7, HighsVarType::kInteger);
  lp.row_lower_ = {16.9999999998, -kHighsInf, -40};
  lp.row_upper_ = {16.9999999998, 51.0000002, -40};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 8, 13};
  lp.a_matrix_.index_ = {1, 4, 5, 6, 1, 4, 5, 6, 0, 1, 2, 3, 5};
  lp.a_matrix_.value_ = {-3.0000000001, 9,  14,   5,    -9, 27, 42,
                         15.0000002,    80, -100, 3e-9, 40, -2};
  checkOptimumOfPresolve(lp, 2);
}

TEST_CASE("scaled-continuous-column", "[highs_test_mip_solver]") {
  // min k
  // a = 7,  4000 a + 0.01 y = 28000.83,  12 y - 3 z <= -414
  // 8.933 b - 1.75 k + 10 z = 4694.75
  // a, k <= 10 integer,  b binary,  y <= 102,  z <= 534
  // The first two rows give y = 83, and the third one z >= 470 with a rounding
  // error of 7e-10. In the last row, z is a multiple of 1e-4, and presolve
  // scales it to an integer. It used to round the scaled bound up, because the
  // error is then 7e-6, and the model ended at 4
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 1, 0, 0};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {10, 1, 10, 102, 534};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[3] = lp.integrality_[4] = HighsVarType::kContinuous;
  lp.row_lower_ = {7, 28000.83, -kHighsInf, 4694.75};
  lp.row_upper_ = {7, 28000.83, -414, 4694.75};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 3, 5, 8};
  lp.a_matrix_.index_ = {0, 0, 3, 3, 4, 1, 2, 4};
  lp.a_matrix_.value_ = {1, 4000, 0.01, 12, -3, 8.933, -1.75, 10};
  checkOptimumOfPresolve(lp, 3);

  // min k + v - m, with 5 w added to the third row, w + v >= 1 and
  // 2 k + m <= 7,  v, w, m binary
  // The third row now stays, and the bound of z is an implied one. With the
  // error in it, the last row could not be satisfied, and the model ended as
  // infeasible
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  lp.col_cost_ = {0, 0, 1, 0, 1, -1, 0, 0};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {10, 1, 10, 1, 1, 1, 102, 534};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.integrality_[6] = lp.integrality_[7] = HighsVarType::kContinuous;
  lp.row_lower_ = {7, 28000.83, -kHighsInf, 4694.75, 1, -kHighsInf};
  lp.row_upper_ = {7, 28000.83, -414, 4694.75, kHighsInf, 7};
  lp.a_matrix_.start_ = {0, 1, 3, 6, 9, 11, 13};
  lp.a_matrix_.index_ = {0, 0, 6, 3, 6, 7, 1, 2, 7, 3, 4, 2, 5};
  lp.a_matrix_.value_ = {1,     4000, 0.01, 5, 12, -3, 8.933,
                         -1.75, 10,   1,    1, 2,  1};
  checkOptimumOfPresolve(lp, 3);
}

TEST_CASE("propagation-row-misses-by-rounding", "[highs_test_mip_solver]") {
  // min x + w
  // 8 y + 0.01 v >= 0.01,  0.9 x + 0.6 w = 6,  -z + 0.5 v >= -100,  w + v <= 5
  // 0.8 f + 5 w + 0.01 y <= 260,  z - 900 v = -800
  // x <= 4,  f = 300,  w <= 5 integer,  y <= 1,  z <= 500,  v <= 2
  // The only solution is x = w = 4, y = 0, z = 100, v = 1. Presolve leaves a
  // row with a small coefficient that misses its side by a rounding error even
  // with all columns at their best bounds. Propagation used to divide that by
  // the coefficient. The bounds of the column then crossed by more than 1e-6,
  // and the model ended as infeasible
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 6;
  lp.col_cost_ = {1, 0, 1, 0, 0, 0};
  lp.col_lower_ = {0, 300, 0, 0, 0, 0};
  lp.col_upper_ = {4, 300, 5, 1, 500, 2};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.integrality_[3] = lp.integrality_[4] = lp.integrality_[5] =
      HighsVarType::kContinuous;
  lp.row_lower_ = {0.01, 6, -100, -kHighsInf, -kHighsInf, -800};
  lp.row_upper_ = {kHighsInf, 6, kHighsInf, 5, 260, -800};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 11, 13};
  lp.a_matrix_.index_ = {3, 5, 0, 2, 4, 5, 2, 5, 1, 2, 3, 4, 5};
  lp.a_matrix_.value_ = {8, 0.01, 0.9, 0.6,  -1, 0.5, 1,
                         1, 0.8,  5,   0.01, 1,  -900};
  checkOptimumOfPresolve(lp, 8);
}

TEST_CASE("implied-bound-of-integer-column-rounding",
          "[highs_test_mip_solver]") {
  // min x,  5 y + 300000 z >= 3299997,  7 y - 80 x - 1000 z = 4198840
  // 200000 x >= 400000,  x <= 2 integer,  y <= 600000,  z binary
  // The only solution is x = 2, y = 600000 and z = 1. Presolve got the upper
  // bound 1.99999999999272 for x from the equation, and the last row multiplies
  // what is missing by 200000. HiGHS used to end as infeasible
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {2, 600000, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {3299997, 4198840, 400000};
  lp.row_upper_ = {kHighsInf, 4198840, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5, 6};
  lp.a_matrix_.index_ = {1, 2, 0, 1, 2, 0};
  lp.a_matrix_.value_ = {5, 300000, -80, 7, -1000, 200000};
  checkOptimumOfPresolve(lp, 2);
}

TEST_CASE("bound-of-continuous-column-rounding", "[highs_test_mip_solver]") {
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  double optimum;
  SECTION("magnified by another row") {
    // max w,  8e7 x + 0.7 y = 240000007.14,  1000 y + 0.001 w >= 10200.005
    // with x and w integer up to 5 and 0 <= y <= 100. The only solution is
    // x = 3, y = 10.2 and w = 5. The double next to the side of the first row
    // is 1.4e-8 below it, which moves y by 2e-8. The second row multiplies that
    // by 1e6, and the lower bound of w became 6
    lp.num_col_ = 3;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, 0, -1};
    lp.col_lower_ = {0, 0, 0};
    lp.col_upper_ = {5, 100, 5};
    lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                       HighsVarType::kInteger};
    lp.row_lower_ = {240000007.14, 10200.005};
    lp.row_upper_ = {240000007.14, kHighsInf};
    lp.a_matrix_.start_ = {0, 2, 4};
    lp.a_matrix_.index_ = {0, 1, 1, 2};
    lp.a_matrix_.value_ = {8e7, 0.7, 1000, 0.001};
    optimum = -5;
  }
  SECTION("above the tolerance") {
    // min x,  100 x - 0.0007 y = 47944700.0098,  x integer,  -14 <= y <= 1
    // The only solution is x = 479447 and y = -14. The row gives y an upper
    // bound that is 2.8e-6 below -14
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = {1, 0};
    lp.col_lower_ = {0, -14};
    lp.col_upper_ = {kHighsInf, 1};
    lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
    lp.row_lower_ = {47944700.0098};
    lp.row_upper_ = {47944700.0098};
    lp.a_matrix_.start_ = {0, 2};
    lp.a_matrix_.index_ = {0, 1};
    lp.a_matrix_.value_ = {100, -0.0007};
    optimum = 479447;
  }
  // HiGHS used to end as infeasible
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - optimum) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("cut-right-hand-side-rounding", "[highs_test_mip_solver]") {
  // The path separator finds the cut
  //   91.7 x2 - 3 x4 - 1.5 x5 - 0.016 x8 <= -93026.95
  // from rows with terms of 1e9, where doubles are 1.2e-7 apart. The optimum
  // satisfies it with equality, but the rounded cut was too tight for it by
  // 6.4e-7. Divided by 0.016 that is 4e-5, so propagation fixed x8 at 1. HiGHS
  // then ended at another point or as infeasible
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 0, -17, 0, 0, -16, 0, 0};
  lp.col_lower_ = {-959, 0, -1000, 4.75, -46, -kHighsInf, -962, -47, 0};
  lp.col_upper_ = {-957, 6, -999, 10, -45, 963, 99000, 46, 1};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  lp.integrality_[1] = lp.integrality_[3] = HighsVarType::kContinuous;
  lp.row_lower_ = {958056809.358, -80552.75, -4980.751, -kHighsInf};
  lp.row_upper_ = {958056809.358, -80552.75, kHighsInf, -670};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 5, 13, 22, 26};
  lp.a_matrix_.index_ = {0, 2, 4, 5, 8, 1, 2, 3, 4, 5, 6, 7, 8,
                         0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 4, 6, 8};
  lp.a_matrix_.value_ = {-1e6, -56, 1,  0.906, 0.001, -1, 80, -13, -34,
                         -3,   -1,  -3, 1,     1,     -2, 2,  3,   3,
                         1,    3,   1,  1,     49,    -1, 1,  3};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (HighsInt seed = 0; seed != 10; ++seed) {
    h.clearSolver();
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 587417.0 / 52) <
            1e-5);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-row-missed-by-the-tolerance", "[highs_test_mip_solver]") {
  // If the data are rounded to six decimals, a solution can miss a row by
  // exactly the tolerance of 1e-6. In doubles it then seems to miss the row by
  // a little more, and HiGHS used to drop the solution
  HighsLp lp;
  lp.num_row_ = 1;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  auto checkSolution = [&](const std::vector<double>& solution) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getSolution().col_value == solution);
    REQUIRE(h.getInfo().num_primal_infeasibilities == 0);
    REQUIRE(h.getInfo().num_semi_infeasibilities == 0);
    h.resetThreadScheduler(true);
    if (lp.integrality_[0] == HighsVarType::kSemiContinuous) return;
    // The miss is reported as it is, but it is no infeasibility
    REQUIRE(h.getInfo().max_primal_infeasibility > 1e-6);
    // The solution can be the start of the next solve. For the relaxation it is
    // infeasible as before
    bool valid, integral, feasible;
    REQUIRE(h.assessPrimalSolution(valid, integral, feasible) ==
            HighsStatus::kOk);
    REQUIRE(feasible);
    REQUIRE(h.setOptionValue("solve_relaxation", true) == HighsStatus::kOk);
    h.assessPrimalSolution(valid, integral, feasible);
    REQUIRE(!feasible);
  };

  // min x + y,  2.333333 x + 3.666667 y = 13.333333,  x binary,  y <= 3
  lp.num_col_ = 2;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 3};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {13.333333};
  lp.row_upper_ = {13.333333};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {2.333333, 3.666667};
  checkSolution({1, 3});

  // min y,  4 x - 4 y = 0.079996,  x = 0 or 0.02 <= x <= 10,  y binary
  // The MIP solver has the bounds of a semi-continuous variable as rows
  lp.col_cost_ = {0, 1};
  lp.col_lower_ = {0.02, 0};
  lp.col_upper_ = {10, 1};
  lp.integrality_[0] = HighsVarType::kSemiContinuous;
  lp.row_lower_ = {0.079996};
  lp.row_upper_ = {0.079996};
  lp.a_matrix_.value_ = {4, -4};
  checkSolution({0.019999, 0});

  // min 5 x + 6 y,  3.999999 x + y + 9 z >= 13,  x <= 2,  y, z binary
  lp.num_col_ = 3;
  lp.col_cost_ = {5, 6, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {2, 1, 1};
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {13};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 3};
  lp.a_matrix_.index_ = {0, 1, 2};
  lp.a_matrix_.value_ = {3.999999, 1, 9};
  checkSolution({1, 0, 1});
}

TEST_CASE("mip-row-missed-by-rounding-of-large-terms",
          "[highs_test_mip_solver]") {
  // If the terms of a row are large, then a solution can miss the row by more
  // than the tolerance only because its values are rounded to doubles. HiGHS
  // used to drop the solution, although the side of the row can be 0
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;

  // max b,  3.3 y = 90597209841.59999 b,  y >= 0,  b binary
  // With b = 1 every double y misses the row by 4e-6 or more. HiGHS used to
  // return 0
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {0, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_ = {0};
  lp.row_upper_ = {0};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {3.3, -90597209841.59999};
  checkOptimumOfPresolve(lp, 1);

  // The miss is reported as it is, but it is no infeasibility, and the solution
  // can be the start of the next solve
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().max_primal_infeasibility > 1e-6);
  REQUIRE(h.getInfo().num_primal_infeasibilities == 0);
  bool valid, integral, feasible;
  REQUIRE(h.assessPrimalSolution(valid, integral, feasible) ==
          HighsStatus::kOk);
  REQUIRE(feasible);

  // The room is 2^-51 of the sum of the terms, 8e-5 here, and no more. With y
  // six doubles above 27453699952 the row is missed by 7.98e-5, and with y
  // seven doubles above it by 9.24e-5
  HighsSolution solution;
  solution.col_value = {27453699952, 1};
  for (HighsInt step = 1; step <= 7; step++) {
    solution.col_value[0] = std::nextafter(solution.col_value[0], kHighsInf);
    REQUIRE(h.setSolution(solution) == HighsStatus::kOk);
    h.assessPrimalSolution(valid, integral, feasible);
    REQUIRE(integral);
    REQUIRE(feasible == (step <= 6));
  }
  h.resetThreadScheduler(true);

  // min -x0 - x1 - x2 + x3,  x0 to x3 integer
  // Its solution misses the first row by 7.6e-6, the distance of two doubles
  // there. Without presolve, HiGHS found no solution and no end
  lp.num_col_ = 5;
  lp.num_row_ = 5;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_ = {-1, -1, -1, 1, 0};
  lp.col_lower_ = {-393606679, -kHighsInf, 0, -1e9, -14};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, 1e9, 61};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.row_lower_ = {-39486621946.0800798, 146.8653795, -209807.685,
                   -5667936177.6, -1.8};
  lp.row_upper_ = lp.row_lower_;
  lp.row_upper_[4] = kHighsInf;
  lp.a_matrix_.start_ = {0, 3, 5, 7, 8, 9};
  lp.a_matrix_.index_ = {0, 2, 4, 1, 3, 1, 3, 0, 2};
  lp.a_matrix_.value_ = {100.32, 9.12, -0.000006, 0.0000007, -10.75,
                         -0.001, -700, 14.4,      -0.18};
  checkOptimumOfPresolve(lp, 183798984);

  // min 2 x0 + x1 - x2 + 5 x3,  x integer
  // The same with presolve as well. The solution misses the last row by 6.1e-5.
  // Postsolve divides a rounding error by 2e-6, so x3 isn't integral, and the
  // MIP is solved again
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.col_cost_ = {2, 1, -1, 5};
  lp.col_lower_ = {-365706203, -1e7, -kHighsInf, -16};
  lp.col_upper_ = {kHighsInf, 1e7, kHighsInf, kHighsInf};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, 51381159498, 656079623.099968,
                   -371579637504.383874};
  lp.row_upper_ = {-1192872041.299992, kHighsInf, 656079623.099968, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 7};
  lp.a_matrix_.index_ = {1, 2, 0, 2, 2, 3, 2};
  lp.a_matrix_.value_ = {0.0000004, -2, -72, 42, 1.1, 0.000002, -622.999994};
  checkOptimumOfPresolve(lp, -1337848507, true);
}

TEST_CASE("reduced-row-missed-by-rounding-of-large-terms",
          "[highs_test_mip_solver]") {
  // min 3 y,  602.9 x + 0.04 y = -245341870551.1
  // x >= -406936259,  y <= 3,  x and y integer
  // The only solution is x = -406936259, y = 0. In doubles it misses the row by
  // 3e-5, the distance of two doubles there. So the LP of a node ended without
  // a status, and the check in the reduced model refused its point. Without
  // presolve, HiGHS returned infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 3};
  lp.col_lower_ = {-406936259, 0};
  lp.col_upper_ = {kHighsInf, 3};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {-245341870551.1};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {602.9, 0.04};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("unbounded-only-with-feasible-point", "[highs_test_mip_solver]") {
  // max w,  960.0006 x = 55891782132.342,  200 x + 7.4 y <= b
  // 0 <= w,  58220570 <= x <= 58220573,  -7 <= y <= 3,  w and x integer
  // Only x = 58220570, y = -7 can meet the rows. With b = 11644113948.2 it does
  // so exactly, and the model is unbounded. With 5e-6 less the model is
  // infeasible. The point is then accepted all the same, since the row has
  // terms of 1e10, but HiGHS must not conclude from it that the model is
  // unbounded
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, 58220570, -7};
  lp.col_upper_ = {kHighsInf, 58220573, 3};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {55891782132.342, -kHighsInf};
  lp.row_upper_ = {55891782132.342, 11644113948.2};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 1, 3};
  lp.a_matrix_.index_ = {1, 1, 2};
  lp.a_matrix_.value_ = {960.0006, 200, 7.4};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);
  REQUIRE(h.changeRowBounds(1, -kHighsInf, 11644113948.199995) ==
          HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnboundedOrInfeasible);
}

TEST_CASE("node-closed-by-rounding-of-large-terms", "[highs_test_mip_solver]") {
  // min 4 x - y,  x and y integer,  x >= -502096176,  y <= 3
  // 72 x + 0.00004 y = -36150924671.99996,  -85 x + 0.004 y = 42678174960.004
  // The solution is x = -502096176, y = 1. As the sides are rounded to doubles,
  // it seems to miss them by 2e-6. Propagation used to close the root node for
  // that, and HiGHS returned infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {4, -1};
  lp.col_lower_ = {-502096176, 0};
  lp.col_upper_ = {kHighsInf, 3};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  // The other side of each row is missed if its signs are changed
  for (const double sign : {1, -1}) {
    lp.a_matrix_.value_ = {sign * 72, sign * 0.00004, sign * -85, sign * 0.004};
    lp.row_lower_ = {sign * -36150924671.99996, sign * 42678174960.004};
    lp.row_upper_ = lp.row_lower_;
    checkOptimumOfPresolve(lp, -2008384705);
  }
}

TEST_CASE("repair-row-missed-by-the-tolerance", "[highs_test_mip_solver]") {
  // min 5 x + 6 y + c w,  3.999999 x + y + 9 z + w >= 13
  // x <= 2 integer,  y, z binary,  w <= 1 continuous
  // With w = 0, x = z = 1 misses the row by the tolerance of 1e-6 and a
  // rounding error. That is allowed, but w = 1e-6 repairs the row, and that
  // solution is preferred unless it is worse
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 1;
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {2, 1, 1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {13};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4};
  lp.a_matrix_.index_ = {0, 1, 2, 3};
  lp.a_matrix_.value_ = {3.999999, 1, 9, 1};
  const std::vector<double> without_repair = {1, 0, 1, 0};
  for (const double sign : {1.0, -1.0}) {
    lp.sense_ = sign > 0 ? ObjSense::kMinimize : ObjSense::kMaximize;
    for (const double cost : {1.0, 100.0}) {
      lp.col_cost_ = {5 * sign, 6 * sign, 0, cost * sign};
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      const double objective = sign * h.getInfo().objective_function_value;
      if (cost == 1) {
        REQUIRE(h.getInfo().max_primal_infeasibility <= 1e-6);
        REQUIRE(std::fabs(objective - 5.000001) < 1e-9);
      } else {
        // The repair makes the objective worse by 1e-4, so the solution stays
        // as it is
        REQUIRE(h.getInfo().max_primal_infeasibility > 1e-6);
        REQUIRE(h.getSolution().col_value == without_repair);
        REQUIRE(objective == 5);
      }
      h.resetThreadScheduler(true);
    }
  }
}

TEST_CASE("mip-violating-solution-in-hand", "[highs_test_mip_solver]") {
  // 13.0000006 x + 13 y = 13.0000006,  26.0000012 x + 26 y = 26.0000012
  // x binary,  y <= 2
  // The only solution has x = 1. For x = 0 and y = 1 the first row misses by
  // 6e-7, which is within the tolerance, and the second one by 1.2e-6. Presolve
  // removes the second row as a multiple of the first one, so the MIP solver
  // finds that point and keeps it until it has a feasible one
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.row_lower_ = {13.0000006, 26.0000012};
  lp.row_upper_ = {13.0000006, 26.0000012};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {13.0000006, 13, 26.0000012, 26};
  auto addRow = [&](const double lower, const double upper,
                    const std::vector<HighsInt>& index,
                    const std::vector<double>& value) {
    lp.row_lower_.push_back(lower);
    lp.row_upper_.push_back(upper);
    lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), index.begin(),
                               index.end());
    lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), value.begin(),
                               value.end());
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
  };
  const HighsLp two_rows = lp;

  // min 4 x + 14 a + 16 b + 19 c
  // a + 4 b + 8 c >= 5,  14 a + 8 b + 14 c >= 21,  a, b, c binary
  // The optimum is 34, so no solution reaches a target of 32. HiGHS used to say
  // that the violating point of objective 30 does
  lp.col_cost_ = {4, 0, 14, 16, 19};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 2, 1, 1, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  addRow(5, kHighsInf, {2, 3, 4}, {1, 4, 8});
  addRow(21, kHighsInf, {2, 3, 4}, {14, 8, 14});
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("objective_target", 32) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() != HighsModelStatus::kObjectiveTarget);

  // min x + a_0 + 2 a_1 + 3 a_2 + 4 a_3 + 5 a_4 - u - v
  // x + a_i + a_j <= 2 for j = i + 1 modulo 5,  a_0 + ... + a_4 >= 3
  // -3 <= u - v <= 3,  a_i binary,  u, v >= 0 integer
  // There is no solution, since x = 1 leaves room for two of the a_i only.
  // HiGHS used to say that the model is unbounded, because it had a violating
  // point
  lp = two_rows;
  lp.num_col_ = 9;
  lp.num_row_ = 9;
  lp.col_cost_ = {1, 0, 1, 2, 3, 4, 5, -1, -1};
  lp.col_lower_.assign(9, 0);
  lp.col_upper_ = {1, 2, 1, 1, 1, 1, 1, kHighsInf, kHighsInf};
  lp.integrality_.assign(9, HighsVarType::kInteger);
  for (HighsInt i = 0; i < 5; i++)
    addRow(-kHighsInf, 2, {0, 2 + i, 2 + (i + 1) % 5}, {1, 1, 1});
  addRow(3, kHighsInf, {2, 3, 4, 5, 6}, {1, 1, 1, 1, 1});
  addRow(-3, 3, {7, 8}, {1, -1});
  REQUIRE(h.setOptionValue("objective_target", -kHighsInf) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnboundedOrInfeasible);
  h.resetThreadScheduler(true);
}

TEST_CASE("integral-objective-with-large-steps", "[highs_test_mip_solver]") {
  // The objective of each solution is a multiple of a step. The search ends
  // once its lower bound exceeds the last multiple before the incumbent
  HighsLp lp;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  auto solve = [&](const HighsInt max_nodes) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
    REQUIRE(h.setOptionValue("mip_max_nodes", max_nodes) == HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    h.resetThreadScheduler(true);
    return h.getInfo();
  };
  auto checkOptimum = [&](const double optimum) {
    const HighsInfo info = solve(kHighsIInf);
    REQUIRE(info.objective_function_value == optimum);
    REQUIRE(info.mip_dual_bound == optimum);
  };
  // min 1e8 a x,  a x >= side,  x binary
  auto coverModel = [&](const std::vector<double>& a, const double side) {
    lp.num_col_ = a.size();
    lp.num_row_ = 1;
    lp.a_matrix_.start_ = {0, lp.num_col_};
    lp.a_matrix_.index_.clear();
    lp.a_matrix_.value_ = a;
    lp.col_cost_.clear();
    for (HighsInt col = 0; col < lp.num_col_; ++col) {
      lp.a_matrix_.index_.push_back(col);
      lp.col_cost_.push_back(1e8 * a[col]);
    }
    lp.col_lower_.assign(lp.num_col_, 0);
    lp.col_upper_.assign(lp.num_col_, 1);
    lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
    lp.row_lower_ = {side};
    lp.row_upper_ = {kHighsInf};
  };

  // Both models have a solution with a x = side. The LP bounds exceed its
  // objective by more than feastol, but only by a rounding error. HiGHS used to
  // return 1.96e10 as optimal for the first one
  coverModel({90, 13, 60, 45, 62, 78, 82}, 195);
  checkOptimum(1.95e10);
  // The error must not raise the dual bound by a step
  coverModel({81, 33, 42, 37, 92, 70, 17, 66, 70, 25}, 385);
  REQUIRE(solve(1).mip_dual_bound < 3.85e10 + 1);

  // min 2 a + 2 b,  9 a + 8 b + s >= 9.000008,  a + s <= 1
  // b + t >= 0.000008,  a + t <= 1,  a and b binary,  s, t >= 0
  // The optimum is 4 and the bound of the root LP is 2.000002. The search used
  // to end at that bound, which is within feastol of 2 after scaling the
  // objective to steps of 1. So HiGHS returned it as the dual bound
  lp.num_col_ = 4;
  lp.num_row_ = 4;
  lp.a_matrix_.start_ = {0, 3, 5, 7, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 2, 1, 3, 0, 3};
  lp.a_matrix_.value_ = {9, 8, 1, 1, 1, 1, 1, 1, 1};
  lp.col_cost_ = {2, 2, 0, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {1, 1, 9, 9};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous};
  lp.row_lower_ = {9.000008, -kHighsInf, 0.000008, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 1, kHighsInf, 1};
  checkOptimum(4);
}

TEST_CASE("integral-objective-lp-bound-error", "[highs_test_mip_solver]") {
  // max x1 + x2 - 3 x0 - 3 x3,  x1 + x2 - 2 x3 <= 1e5
  // 2 x0 + x1 + x2 + 2 x3 <= 100001 (twice),  2 x1 + (2 + 2e-9) x2 <= 100002
  // -2 x0 + x1 + x2 <= 1e5,  x integer in [0, 1e5]
  // The optimum is 50001 at x1 = 50001. A basis with x2 = 50001 is optimal for
  // the LP within the dual tolerance, although its objective is 5e-5 less.
  // HiGHS used to take that for a proof that 50001 is out of reach, and
  // returned 50000
  HighsLp lp;
  lp.sense_ = ObjSense::kMaximize;
  lp.num_col_ = 4;
  lp.num_row_ = 5;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 7, 11, 13, 16};
  lp.a_matrix_.index_ = {1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {1, 1, -2, 2, 1,           1,  2, 2,
                         1, 1, 2,  2, 2.000000002, -2, 1, 1};
  lp.col_cost_ = {-3, 1, 1, -3};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_.assign(4, 1e5);
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf, 0, -kHighsInf};
  lp.row_upper_ = {1e5, 100001, 100001, 100002, 1e5};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (HighsInt seed = 0; seed < 10; seed++) {
    REQUIRE(h.setOptionValue("random_seed", seed) == HighsStatus::kOk);
    REQUIRE(h.clearSolver() == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().objective_function_value == 50001);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("small-reduced-costs-of-lp-bound", "[highs_test_mip_solver]") {
  // min 5e-7 x0 - 5.6e-7 x1,  x1 - x2 <= 2e6,  x1 + x2 - x0 <= 1e6
  // 0 <= x0 <= 1.5e6,  x1 >= 0,  0 <= x2 <= 1e6,  y binary
  // The optimum is -0.62, with x0 = 1e6 and x1 = 2e6. At x0 = 0 and x1 = 1e6
  // the reduced cost of x0 is -6e-8, which is within the dual tolerance, so
  // the LP was optimal there. HiGHS took its objective for a lower bound, and
  // returned -0.56 as optimal with no gap
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 2;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 3, 5, 5};
  lp.a_matrix_.index_ = {1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {-1, 1, 1, -1, 1};
  lp.col_cost_ = {5e-7, -5.6e-7, 0, 0};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {1.5e6, kHighsInf, 1e6, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kContinuous, HighsVarType::kInteger};
  lp.row_lower_.assign(2, -kHighsInf);
  lp.row_upper_ = {2e6, 1e6};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
    REQUIRE(h.setOptionValue("presolve", presolve) == HighsStatus::kOk);
    REQUIRE(h.clearSolver() == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().objective_function_value == Approx(-0.62));
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("root-lp-infeasible-in-presolve", "[highs_test_mip_solver]") {
  // min x + 2 y + 3 z,  7 x + 14 y + 3 z >= 49
  // 7 x + 13.9999999999 y + 3.000001 z = 48.9999999997
  // x, y, z <= 4 integer
  // The optimum is 7, with x = 1 and y = 3. Presolve of the root LP merges x
  // and y as if y had the coefficient 14 in the second row as well. The rows
  // then leave -1e-6 z >= 3e-10, which gives z <= -3e-4, and the LP was
  // infeasible
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 2, 3};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_.assign(3, 4);
  lp.integrality_.assign(3, HighsVarType::kInteger);
  lp.row_lower_ = {49, 48.9999999997};
  lp.row_upper_ = {kHighsInf, 48.9999999997};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {7, 14, 3, 7, 13.9999999999, 3.000001};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // The root LP has a presolve of its own
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 7) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("restart-reduces-to-violating-solution", "[highs_test_mip_solver]") {
  // The optimum is 3.7499964. Presolve removes a row that the solution of the
  // reduced model misses by 5e-7, stored at a quarter of its size, so the model
  // misses it by 2e-6. That happens after a restart, where HiGHS used to ignore
  // that the solution violates the model. It then ended as optimal at an
  // incumbent of 4.149996, with a bound of 1.749996
  HighsLp lp;
  lp.num_col_ = 9;
  lp.num_row_ = 2;
  lp.col_cost_ = {2, 7, 4, 1, 2, 7, 9, 7, 3};
  lp.col_lower_.assign(9, 0);
  lp.col_upper_ = {3, 1, 1, 1, 1, 1, 1, 1, 1};
  lp.integrality_.assign(8, HighsVarType::kInteger);
  lp.integrality_.push_back(HighsVarType::kContinuous);
  lp.row_lower_ = {7.24999375, 16.7500080001};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 7, 15};
  lp.a_matrix_.index_ = {0, 2, 3, 5, 6, 7, 8, 0, 2, 3, 4, 5, 6, 7, 8};
  lp.a_matrix_.value_ = {-6,         7,  6,  -6, 5, -9, 4.999999,
                         -17.999995, 20.9999999999, 18.0000000002, 2.9999999993,
                         -8,         15, 9,  -5};
  checkOptimumOfPresolve(lp, 3.7499964, true);

  // The bounds are then those from before the restart. The dual bound used to
  // be the zero that presolve sets when it reduces the model to empty
  lp.offset_ = -10;
  Highs h;
  // The callback needs output_flag
  h.setOptionValue("log_to_console", dev_run);
  double largest_dual_bound = -kHighsInf;
  REQUIRE(h.setCallback(
              [&](int, const std::string&, const HighsCallbackOutput* data_out,
                  HighsCallbackInput*, void*) {
                largest_dual_bound =
                    std::max(largest_dual_bound, data_out->mip_dual_bound);
              },
              nullptr) == HighsStatus::kOk);
  REQUIRE(h.startCallback(kCallbackMipLogging) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(largest_dual_bound < -6.2500036 + 1e-6);
}

TEST_CASE("repair-lp-small-coefficient", "[highs_test_mip_solver]") {
  // max x,  5e-10 y - 5e-10 z = 1.25,  x <= 2 integer,  y, z <= 6e10
  // Postsolve leaves y or z 2e-5 past its bound of zero. The LP that repairs the
  // point used to drop both coefficients, so it was infeasible, and the model
  // ended with a solve error
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_ = {2, 6e10, 6e10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {1.25};
  lp.row_upper_ = {1.25};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {1, 2};
  lp.a_matrix_.value_ = {5e-10, -5e-10};
  checkOptimumOfPresolve(lp, 2);
}

TEST_CASE("mip-solve-again-without-presolve", "[highs_test_mip_solver]") {
  // min x,  13.0000006 x + 13 y = 13.0000006,  26.0000012 x + 26 y = 26.0000012
  // x binary,  y <= 2
  // The only solution has x = 1. For x = 0 and y = 1 the first row misses by
  // 6e-7, which is within the tolerance, and the second one by 1.2e-6. Presolve
  // removes the second row as a multiple of the first one. The point then
  // violates the model, and HiGHS used to end with a solve error
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 2};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {13.0000006, 26.0000012};
  lp.row_upper_ = {13.0000006, 26.0000012};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {13.0000006, 13, 26.0000012, 26};
  checkOptimumOfPresolve(lp, 1, true);

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getOptions().presolve == kHighsChooseString);

  // Add a column, to have a feasible solution that is not optimal. If a limit
  // stops the second solve, then the model status is that of the limit
  REQUIRE(h.addCol(1, 0, 1, 0, nullptr, nullptr) == HighsStatus::kOk);
  REQUIRE(h.changeColIntegrality(2, HighsVarType::kInteger) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_max_nodes", 0) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusNone);
  // A feasible start solution is not lost
  HighsSolution start;
  start.col_value = {1, 0, 1};
  h.setOptionValue("mip_improving_solution_save", true);
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().mip_dual_bound <= 1);
  REQUIRE(h.getSolution().col_value == start.col_value);
  REQUIRE(h.getSavedMipSolutions().size() == 1);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-from-start", "[highs_test_mip_solver]") {
  // The two rows of the last test, and
  // min x + 7 a + 12 b + 6 c + 11 d
  // 6 a + 2 b + 6 c + 2 d >= 8,  3 a + 4 b + 3 c + 9 d >= 9
  // 4 a + 6 b + 9 c + d >= 10,  a, b, c, d binary
  // The optimum is 18, and the start solution has 37. The first solve finds
  // better solutions of the reduced model only with x = 0. They violate the
  // model, and HiGHS used to drop them and end as optimal at 37
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 5;
  lp.col_cost_ = {1, 0, 7, 12, 6, 11};
  lp.col_lower_.assign(6, 0);
  lp.col_upper_ = {1, 2, 1, 1, 1, 1};
  lp.integrality_.assign(6, HighsVarType::kInteger);
  lp.row_lower_ = {13.0000006, 26.0000012, 8, 9, 10};
  lp.row_upper_ = {13.0000006, 26.0000012, kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 8, 12, 16};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5};
  lp.a_matrix_.value_ = {13.0000006, 13, 26.0000012, 26, 6, 2, 6, 2,
                         3,          4,  3,          9,  4, 6, 9, 1};
  HighsSolution start;
  start.col_value = {1, 0, 1, 1, 1, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_improving_solution_save", true);
  const std::vector<HighsObjectiveSolution>& saved = h.getSavedMipSolutions();
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 18) < 1e-6);
  // Both solves start from that solution, but only the first one reports it
  REQUIRE(saved.size() >= 2);
  REQUIRE(saved[0].objective == 37);
  REQUIRE(saved[1].objective < 37);

  // If a limit stops the first solve, then its dual bound must be no better
  // than the solutions that it dropped. It used to be 25
  REQUIRE(h.setOptionValue("mip_max_nodes", 3) == HighsStatus::kOk);
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolutionLimit);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  REQUIRE(h.getInfo().objective_function_value == 37);
  REQUIRE(h.getInfo().mip_dual_bound <= 18);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-dropped-solution-ties", "[highs_test_mip_solver]") {
  // The two rows of the last test, and
  // min x + y + 5 a + b + 3 c
  // x - y + 8 a + 7 b + 3 c >= 9,  -2 x + y + 4 a + 5 b + 7 c >= 8
  // a, b, c binary
  // The solution that violates the model, with x = 0 and y = 1, is no better
  // than the optimum of 5. So the model is not solved again
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.col_cost_ = {1, 1, 5, 1, 3};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {1, 2, 1, 1, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.row_lower_ = {13.0000006, 26.0000012, 9, 8};
  lp.row_upper_ = {13.0000006, 26.0000012, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 9, 14};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4};
  lp.a_matrix_.value_ = {13.0000006, 13, 26.0000012, 26, 1, -1, 8,
                         7,          3,  -2,         1,  4, 5,  7};
  Highs h;
  h.setOptionValue("log_to_console", dev_run);
  bool dropped = false;
  h.setCallback([&](int, const std::string& message, const HighsCallbackOutput*,
                    HighsCallbackInput*, void*) {
    if (message.find("untransformed violations") != std::string::npos)
      dropped = true;
  });
  REQUIRE(h.startCallback(kCallbackLogging) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().objective_function_value == 5);
  REQUIRE(dropped);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-after-repair", "[highs_test_mip_solver]") {
  // min x + 10000 s,  13.0000006 x + 13 y = 13.0000006
  // 13000.0006 x + 13000 y + s = 13000.0006,  x binary,  y <= 2,  s <= 10
  // The optimum is 1, with x = 1. Presolve subtracts 1000 times the first row
  // from the second one, which fixes s at 0. Then it takes x = 0 and y = 1,
  // because the first row misses by 6e-7 only. The second row now misses by
  // 6e-4, and s = 0.0006 repairs that at a cost of 6. HiGHS used to end as
  // optimal at 6
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 10000};
  lp.col_lower_.assign(3, 0);
  lp.col_upper_ = {1, 2, 10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {13.0000006, 13000.0006};
  lp.row_upper_ = {13.0000006, 13000.0006};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2};
  lp.a_matrix_.value_ = {13.0000006, 13, 13000.0006, 13000, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().objective_function_value <= 1 + 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-gives-up", "[highs_test_mip_solver]") {
  // min 1.005 x + 1.002 y + 400000 z + 10 s,  x + y + 100000 z >= 1.05
  // 2 a b + s = 729,  x, y, s and the 12 columns b binary,  z <= 1
  // The optimum is 11.202, with y = s = 1 and z = 5e-7. Presolve scales the
  // first row, and the search then finds z = 0 as well, which misses the row by
  // 0.05. The repaired solution is optimal, but clearly worse, so the MIP is
  // solved again. Presolve knows that s = 1, because the other coefficients are
  // even. Without it, the search takes thousands of nodes to find that no
  // solution has s = 0
  HighsLp lp;
  lp.num_col_ = 16;
  lp.num_row_ = 2;
  lp.col_cost_.assign(16, 0);
  lp.col_cost_[0] = 1.005;
  lp.col_cost_[1] = 1.002;
  lp.col_cost_[2] = 400000;
  lp.col_cost_[3] = 10;
  lp.col_lower_.assign(16, 0);
  lp.col_upper_.assign(16, 1);
  lp.integrality_.assign(16, HighsVarType::kInteger);
  lp.integrality_[2] = HighsVarType::kContinuous;
  lp.row_lower_ = {1.05, 729};
  lp.row_upper_ = {kHighsInf, 729};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 16};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  lp.a_matrix_.value_ = {1,  1,   100000, 1,   150, 98,  164, 118,
                         66, 126, 32,     124, 152, 100, 146, 182};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // Several workers explore more nodes before the solve gives up
  REQUIRE(h.setOptionValue("threads", 1) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 11.202) < 1e-6);
  REQUIRE(h.getInfo().mip_gap == 0);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().mip_node_count < 250);

  // min x,  x - 1e6 z >= 0,  2000 x + 1000 z = 0.001  with z = 0,  x <= 2
  // integer and y >= 0 integer in no row
  // This is infeasible, but the LP has the solution x = 5e-7, which is integral
  // within the tolerance. With x = 0 the second row misses its side by 0.001,
  // which ends the first solve with an error. The second solve refuses the
  // solution at every node, and y has no upper bound, so without a limit it
  // never ended
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {2, kHighsInf, 0};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {0, 0.001};
  lp.row_upper_ = {kHighsInf, 0.001};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 2, 0, 2};
  lp.a_matrix_.value_ = {1, -1e6, 2000, 1000};
  REQUIRE(h.setOptionValue("mip_max_nodes", 5000) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kError);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kSolveError);

  // min -x,  45 x - 150 z <= 29.99997,  45 x + 2250 z <= 1710
  // x <= 3 integer,  0.7 <= z <= 4  and y >= 0 integer in no row
  // The optimum is -2. The LP has a solution with x within the tolerance of 3,
  // and x = 3 violates a row by 3e-5. So the same happens, but there is a
  // feasible solution, and HiGHS returns it
  lp.col_cost_ = {-1, 0, 0};
  lp.col_lower_ = {0, 0, 0.7};
  lp.col_upper_ = {3, kHighsInf, 4};
  lp.row_lower_.assign(2, -kHighsInf);
  lp.row_upper_ = {29.99997, 1710};
  lp.a_matrix_.value_ = {45, -150, 45, 2250};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kWarning);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnknown);
  REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusFeasible);
  REQUIRE(h.getInfo().objective_function_value == -2);
  REQUIRE(h.getInfo().mip_dual_bound <= -2);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-solve-again-if-infeasible-in-doubt", "[highs_test_mip_solver]") {
  // min x + s,  a + 1000 x >= 1000,  y + 0.2 z = 300,  50 z + 0.006 x <= 0.006
  // a = 0,  x <= 2,  y <= 300 and z <= 5 integer,  s binary
  // The optimum is 1, with x = 1. Presolve substitutes z, so the side of the
  // last row is -74999.994, and then fixes y at 300. The side is now 6e-12 less
  // than 0.006, which gives x <= 1 - 1.01e-9. The first row misses by 1.01e-6,
  // and HiGHS used to end as infeasible
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 0, 1, 1};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {300, 0, 5, 2, 1};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[3] = HighsVarType::kContinuous;
  lp.row_lower_ = {1000, 300, -kHighsInf};
  lp.row_upper_ = {kHighsInf, 300, 0.006};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {1, 3, 0, 2, 2, 3};
  lp.a_matrix_.value_ = {1, 1000, 1, 0.2, 50, 0.006};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // Several workers explore more nodes before the solve gives up
  REQUIRE(h.setOptionValue("threads", 1) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 1) < 1e-6);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getOptions().presolve == kHighsChooseString);

  // The rounding errors do not shrink with the tolerance
  REQUIRE(h.setOptionValue("mip_feasibility_tolerance", 1e-9) ==
          HighsStatus::kOk);
  REQUIRE(h.clearSolver() == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.setOptionValue("mip_feasibility_tolerance", 1e-6) ==
          HighsStatus::kOk);

  // If a limit stops the second solve before it has a solution, then the MIP is
  // still infeasible
  REQUIRE(h.setOptionValue("mip_max_nodes", 0) == HighsStatus::kOk);
  REQUIRE(h.clearSolver() == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusNone);

  // With a feasible start solution the MIP is not infeasible. The second solve
  // starts from it. Without a better one, it is still taken as optimal
  HighsSolution start;
  start.col_value = {300, 0, 0, 1, 1};
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().objective_function_value == 2);
  REQUIRE(h.getInfo().mip_gap == 0);
  REQUIRE(h.setOptionValue("mip_max_nodes", kHighsIInf) == HighsStatus::kOk);
  REQUIRE(h.setSolution(start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 1) < 1e-6);

  // The start has 5e-7 for a semi-continuous column t in [1, 2], and the row
  // 1000 t + w = 5e-4 holds. For the MIP solver, t is 1 and the row is
  // violated. If the second solve finds nothing, then there is no solution to
  // return
  HighsLp semi = lp;
  semi.num_col_ += 2;
  semi.num_row_ += 1;
  semi.col_cost_.insert(semi.col_cost_.end(), {0, 0});
  semi.col_lower_.insert(semi.col_lower_.end(), {1, 0});
  semi.col_upper_.insert(semi.col_upper_.end(), {2, 5e-4});
  semi.integrality_.push_back(HighsVarType::kSemiContinuous);
  semi.integrality_.push_back(HighsVarType::kContinuous);
  semi.row_lower_.push_back(5e-4);
  semi.row_upper_.push_back(5e-4);
  semi.a_matrix_.start_.push_back(8);
  semi.a_matrix_.index_.insert(semi.a_matrix_.index_.end(), {5, 6});
  semi.a_matrix_.value_.insert(semi.a_matrix_.value_.end(), {1000, 1});
  HighsSolution semi_start = start;
  semi_start.col_value.insert(semi_start.col_value.end(), {5e-7, 0});
  REQUIRE(h.setOptionValue("mip_max_nodes", 0) == HighsStatus::kOk);
  REQUIRE(h.passModel(semi) == HighsStatus::kOk);
  REQUIRE(h.setSolution(semi_start) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().objective_function_value == kHighsInf);
  REQUIRE(h.setOptionValue("mip_max_nodes", kHighsIInf) == HighsStatus::kOk);

  // With 0.1 u + 0.1 v - w in the objective, 3 u + 5 v - 7 w >= 0,
  // -2 u + 9 v - 4 w >= -1 and 6 u - v - 3 w >= -2, the MIP is unbounded, since
  // u, v and w can grow together. Without a solution, HiGHS says that it is
  // infeasible or unbounded. That is a result
  HighsLp ray = lp;
  ray.num_col_ += 3;
  ray.num_row_ += 3;
  ray.col_cost_.insert(ray.col_cost_.end(), {0.1, 0.1, -1});
  ray.col_lower_.insert(ray.col_lower_.end(), 3, 0);
  ray.col_upper_.insert(ray.col_upper_.end(), 3, kHighsInf);
  ray.integrality_.insert(ray.integrality_.end(), 3, HighsVarType::kContinuous);
  ray.row_lower_.insert(ray.row_lower_.end(), {0, -1, -2});
  ray.row_upper_.insert(ray.row_upper_.end(), 3, kHighsInf);
  ray.a_matrix_.start_.insert(ray.a_matrix_.start_.end(), {9, 12, 15});
  ray.a_matrix_.index_.insert(ray.a_matrix_.index_.end(),
                              {5, 6, 7, 5, 6, 7, 5, 6, 7});
  ray.a_matrix_.value_.insert(ray.a_matrix_.value_.end(),
                              {3, 5, -7, -2, 9, -4, 6, -1, -3});
  h.setOptionValue("mip_heuristic_run_feasibility_jump", false);
  REQUIRE(h.passModel(ray) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnboundedOrInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  h.setOptionValue("mip_heuristic_run_feasibility_jump", true);

  // With x <= 0.99 the MIP is infeasible with a larger tolerance as well
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.changeColBounds(3, 0, 0.99) == HighsStatus::kOk);
  REQUIRE(h.clearSolver() == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 0);

  // z >= 100 and 100 z <= 9999.99999, with 10 binary columns in no row. That
  // misses by less than the tolerance of the check. Only presolve finds that
  // the row is violated for any value of the binary columns. So the second
  // solve gives up, and the MIP is infeasible
  HighsLp free;
  free.num_col_ = 11;
  free.num_row_ = 1;
  for (HighsInt col = 0; col < free.num_col_; ++col)
    free.col_cost_.push_back(col + 1);
  free.col_lower_.assign(11, 0);
  free.col_lower_[10] = 100;
  free.col_upper_.assign(11, 1);
  free.col_upper_[10] = kHighsInf;
  free.integrality_.assign(11, HighsVarType::kInteger);
  free.integrality_[10] = HighsVarType::kContinuous;
  free.row_lower_ = {-kHighsInf};
  free.row_upper_ = {9999.99999};
  free.a_matrix_.format_ = MatrixFormat::kRowwise;
  free.a_matrix_.start_ = {0, 1};
  free.a_matrix_.index_ = {10};
  free.a_matrix_.value_ = {100};
  REQUIRE(h.passModel(free) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  REQUIRE(h.getInfo().mip_solved_again == 1);
  REQUIRE(h.getInfo().mip_node_count < 200);

  // min w,  5 b + 2 c + 8 w <= 55,  4 a + 5 b - 5 c - 9 w = -42,
  // 5 a - 8 w <= -32,  a <= 10, b <= 2, c <= 1 and w <= 8 integer
  // The MIP solver finds w = 6, which is optimal, and restarts. Presolve then
  // finds that there is no better solution, and that is not in doubt
  lp.num_col_ = 4;
  lp.col_cost_ = {0, 0, 0, 1};
  lp.col_lower_.assign(4, 0);
  lp.col_upper_ = {10, 2, 1, 8};
  lp.integrality_.assign(4, HighsVarType::kInteger);
  lp.row_lower_ = {-kHighsInf, -42, -kHighsInf};
  lp.row_upper_ = {55, -42, -32};
  lp.a_matrix_.start_ = {0, 3, 7, 9};
  lp.a_matrix_.index_ = {1, 2, 3, 0, 1, 2, 3, 0, 3};
  lp.a_matrix_.value_ = {5, 2, 8, 4, 5, -5, -9, 5, -8};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value == 6);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-infeasible-by-propagation", "[highs_test_mip_solver]") {
  // min j,  x + y <= 9.99995,  x >= 5,  y >= 5,  j binary in no row
  // The row misses by 5e-5. Presolve finds that with a tolerance of 1e-6, but
  // not with 1e-4, so HiGHS used to solve the MIP again without presolve. The
  // bounds of x and y prove that it is infeasible
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 1;
  lp.col_cost_ = {0, 0, 1};
  lp.col_lower_ = {5, 5, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {9.99995};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  auto solve = [&](const HighsLp& model, const HighsInt solved_again,
                   const HighsModelStatus status =
                       HighsModelStatus::kInfeasible) {
    REQUIRE(h.passModel(model) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == status);
    REQUIRE(h.getInfo().mip_solved_again == solved_again);
  };
  SECTION("bounds of the columns") { solve(lp, 0); }
  SECTION("bound that follows from other rows") {
    // Now x >= 5 follows from  x - 5 i >= 0  and  -3 i <= -1  with i integer
    lp.num_col_ = 4;
    lp.num_row_ = 3;
    lp.col_cost_ = {0, 0, 1, 0};
    lp.col_lower_ = {0, 5, 0, 0};
    lp.col_upper_.push_back(9);
    lp.integrality_.push_back(HighsVarType::kInteger);
    lp.row_lower_ = {-kHighsInf, 0, -kHighsInf};
    lp.row_upper_ = {9.99995, kHighsInf, -1};
    lp.a_matrix_.start_ = {0, 2, 4, 5};
    lp.a_matrix_.index_ = {0, 1, 0, 3, 3};
    lp.a_matrix_.value_ = {1, 1, 1, -5, -3};
    solve(lp, 0);
  }
  // The other models are in doubt, as they have a point within the tolerance
  SECTION("miss of the row and of two bounds") {
    // The row misses by 1.5e-6, but x and y may also miss their bounds
    lp.row_upper_[0] = 9.9999985;
    solve(lp, 1);
  }
  SECTION("miss of a bound and of integrality") {
    // x + y <= 5.4,  x >= 5.0000015 integer,  y >= 0
    // x = 5.0000005 misses the bound by 1e-6 and an integer by 5e-7
    lp.col_lower_ = {5.0000015, 0, 0};
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_upper_[0] = 5.4;
    solve(lp, 1);
  }
  SECTION("bound that is much larger than the tolerance") {
    // 3 x >= 6e10 - 1  with x integer,  y <= 2e10,  x - y <= -1.5e-6
    // So x >= 2e10. The doubles next to 2e10 differ by 4e-6, and the miss of
    // 1e-6 that x and y may have must not be lost in rounding. The second solve
    // finds x = y = 2e10, as the row has room for rounding errors of its terms
    lp.num_row_ = 2;
    lp.col_lower_ = {0, 0, 0};
    lp.col_upper_[1] = 2e10;
    lp.integrality_[0] = HighsVarType::kInteger;
    lp.row_lower_ = {6e10 - 1, -kHighsInf};
    lp.row_upper_ = {kHighsInf, -1.5e-6};
    lp.a_matrix_.start_ = {0, 1, 3};
    lp.a_matrix_.index_ = {0, 0, 1};
    lp.a_matrix_.value_ = {3, 1, -1};
    solve(lp, 1, HighsModelStatus::kOptimal);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("integral-row-tiny-coefficient", "[highs_test_mip_solver]") {
  // min x,  100 x + 1e-8 y = 500000000.2
  // x <= 1e7,  19999999 <= y <= 20000001,  x, y integer
  // The only value of x is 5000000. Presolve used to take y as a multiple of
  // 100 x with the factor 0, since 1e-10 is that close to an integer. Then the
  // side had to be a multiple of 100, and the model ended as infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 19999999};
  lp.col_upper_ = {1e7, 20000001};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.row_lower_ = {500000000.2};
  lp.row_upper_ = {500000000.2};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {100, 1e-8};
  checkOptimumOfPresolve(lp, 5000000);
}

TEST_CASE("term-within-rounding-error", "[highs_test_mip_solver]") {
  // min x,  993000 x + 6e-12 y >= 993000.000000000078,  y = 13
  // x <= 1,  y <= 14,  and an integer column in no row
  // The optimum is 1. The doubles next to the side are 1.2e-10 apart, and it is
  // rounded to the value that the row has with y = 14. So presolve took x and y
  // as forced to their upper bounds, and the model ended as infeasible.
  // Propagation did the same without presolve
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {1, 14, 1};
  lp.integrality_ = {HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {993000.000000000078, 13};
  lp.row_upper_ = {kHighsInf, 13};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 3};
  lp.a_matrix_.index_ = {0, 1, 1};
  lp.a_matrix_.value_ = {993000, 6e-12, 1};
  checkOptimumOfPresolve(lp, 1);

  // min y,  x - 2^-35 y = -17 - 82 * 2^-35,  b + 2^-31 x >= 2 - 17 * 2^-31
  // -17 <= x <= 8,  y <= 99 with a row y <= 6050,  b <= 2 integer
  // The optimum is 82, as x >= -17. Presolve substitutes x, and that gives y
  // the coefficient 2^-66 in the second row. That row then seemed to force y to
  // its upper bound. The rounding error of the first side is worth 0.006 of y
  const double a = std::ldexp(1.0, -35);
  const double c = std::ldexp(1.0, -31);
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 1, 0};
  lp.col_lower_ = {-17, 0, 0};
  lp.col_upper_ = {8, 99, 2};
  lp.row_lower_ = {-17 - 82 * a, -kHighsInf, 2 - 17 * c};
  lp.row_upper_ = {-17 - 82 * a, 6050, kHighsInf};
  lp.a_matrix_.start_ = {0, 2, 3, 5};
  lp.a_matrix_.index_ = {0, 1, 1, 0, 2};
  lp.a_matrix_.value_ = {1, -a, 1, c, 1};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().objective_function_value <= 82 + 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("integral-scale-rounds-to-zero", "[highs_test_mip_solver]") {
  // min x - y + 2 z - u
  // x + 1.0000000000015 y + 0.5 z + w = 5,  y + w = 0,  x - z + u >= -4
  // x <= 9,  y <= 1e8,  u <= 5,  all integer,  -3 <= z <= 20,  w free
  // The optimum is -100000003.0006, with y = 1e8. Presolve substitutes w, and
  // y keeps the coefficient 1.5e-12 in the first row. A scale that rounded it
  // to zero made z a multiple of 2, and only y = 0 was left. HiGHS returned -3
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, -1, 2, 0, -1};
  lp.col_lower_ = {0, 0, -3, -kHighsInf, 0};
  lp.col_upper_ = {9, 1e8, 20, kHighsInf, 5};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kContinuous, HighsVarType::kContinuous,
                     HighsVarType::kInteger};
  lp.row_lower_ = {5, 0, -4};
  lp.row_upper_ = {5, 0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 6, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 1, 3, 0, 2, 4};
  lp.a_matrix_.value_ = {1, 1.0000000000015, 0.5, 1, 1, 1, 1, -1, 1};
  checkOptimumOfPresolve(lp, -100000003.0006);

  // min x,  x + 0.999999999999 y + 1.0000000000003 w + z + v = 3
  // y + z = 3,  w + v = 0,  -x + 6 y <= 13
  // x <= 9,  y, w <= 1e6,  all integer,  z, v free
  // The optimum is 0. Presolve substitutes z and v, and y and w keep
  // coefficients of 1e-12 and 3e-13. As the scale rounded both to zero, HiGHS
  // took the residue of the side modulo 0, and crashed
  lp.num_row_ = 4;
  lp.col_cost_ = {1, 0, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, -kHighsInf, -kHighsInf};
  lp.col_upper_ = {9, 1e6, 1e6, kHighsInf, kHighsInf};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                     HighsVarType::kInteger, HighsVarType::kContinuous,
                     HighsVarType::kContinuous};
  lp.row_lower_ = {3, 3, 0, -kHighsInf};
  lp.row_upper_ = {3, 3, 0, 13};
  lp.a_matrix_.start_ = {0, 5, 7, 9, 11};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 1, 3, 2, 4, 0, 1};
  lp.a_matrix_.value_ = {
      1, 0.999999999999, 1.0000000000003, 1, 1, 1, 1, 1, 1, -1, 6};
  checkOptimumOfPresolve(lp, 0);
}

TEST_CASE("mip-scale-up-tiny-coefficient", "[highs_test_mip_solver]") {
  // min x,  0.09 x + 2e-12 y = 0.090000000002,  x binary,  y = 1
  // The optimum is 1. The row was scaled so that the coefficient of the only
  // continuous column is about 1. That multiplied the row by 2^39. The rounding
  // error of the side was then larger than the feasibility tolerance, and
  // without presolve the model ended as infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 0};
  lp.col_lower_ = {0, 1};
  lp.col_upper_ = {1, 1};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kContinuous};
  lp.row_lower_ = {0.090000000002};
  lp.row_upper_ = {0.090000000002};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {0.09, 2e-12};
  checkOptimumOfPresolve(lp, 1);
}

TEST_CASE("mip-repair-lp-violated-after-unscaling", "[highs_test_mip_solver]") {
  // With the integer columns fixed, simplex solves the scaled LP that repairs
  // the point. A row is violated after unscaling, and no pivot is large enough
  // to repair it, so the status is unknown. The point was then dropped, and the
  // MIP was declared infeasible.
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  lp.col_cost_ = {0, 0, 0, 0, -1e-8, 2e-10, -4e-8, 0};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {1, 4, 3, 5, kHighsInf, kHighsInf, 5, 1};
  lp.integrality_.assign(8, HighsVarType::kContinuous);
  for (HighsInt iCol = 0; iCol < 4; iCol++)
    lp.integrality_[iCol] = HighsVarType::kInteger;
  lp.row_lower_ = {200070, -kHighsInf, 19078.9999507, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {kHighsInf, -159691, kHighsInf, -112951.5, 500039.5};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 8, 14, 19, 22};
  lp.a_matrix_.index_ = {1, 3, 6, 0, 1, 2, 3, 5, 1, 2, 3,
                         5, 6, 7, 0, 3, 4, 6, 7, 4, 6, 7};
  lp.a_matrix_.value_ = {8, 40000, 8,     9, 7000, -70000, -40,   9,
                         5, 9,     5,     7, 300,  7,      -9000, -20000,
                         2, 9,     -4000, 2, 8,    5e5};

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusFeasible);
  REQUIRE(h.getInfo().mip_solved_again == 0);
  h.resetThreadScheduler(true);
}

TEST_CASE("mip-saved-solution-not-feasible", "[highs_test_mip_solver]") {
  // While HiGHS has no feasible solution, it saves one that violates the
  // tolerances. A restart whose presolve finds the MIP infeasible,
  // objective_target and an unbounded root LP took it for a feasible solution
  //
  // The MIP is infeasible: no values of the integer columns x0, ..., x4 and x7
  // leave room for the 8e-6 in rows 0 and 2. The user solution is feasible
  // within the tolerances, but x0 + x7 is 3 + 9e-7. Presolve removes x0, and
  // with x0 = 3 - x7 = 0 the solution violates row 0 by 7.2e-6
  //
  // The user solution is offered once. HiGHS solves the MIP again without
  // presolve as it dropped a solution, and then the user solution is feasible.
  // If it were offered again, kOptimal and kObjectiveTarget would be right
  const double inf = kHighsInf;
  const HighsVarType integer = HighsVarType::kInteger;
  const HighsVarType continuous = HighsVarType::kContinuous;
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 5;
  lp.col_cost_ = {8, 5, 3, 7, 2, 2, 2, 0};
  lp.col_lower_.assign(8, 0);
  lp.col_upper_ = {3, 2, 3, 2, 2, 9, 9, 3};
  lp.integrality_ = {integer, integer,    integer,    integer,
                     integer, continuous, continuous, integer};
  lp.row_lower_ = {5.000008, -inf, 31.000008, -inf, 3};
  lp.row_upper_ = {inf, 6, inf, 3, 3};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 4, 10, 16, 21, 23};
  lp.a_matrix_.index_ = {0, 1, 4, 5,        //
                         1, 2, 3, 4, 5, 7,  //
                         0, 1, 2, 3, 4, 6,  //
                         1, 3, 4, 6, 7,     //
                         0, 7};
  lp.a_matrix_.value_ = {7, 3, 3, 1,          //
                         2, 3, 2, 3, 1,  -3,  //
                         2, 1, 3, 9, 2,  1,   //
                         2, 1, 1, 1, -2,      //
                         1, 1};
  std::vector<double> user_solution = {9e-7, 9e-7,       2 - 9e-7,   2 + 9e-7,
                                       9e-7, 5 - 4.6e-6, 7 - 2.7e-6, 3};

  auto check = [&](const double objective_target,
                   const HighsModelStatus model_status) {
    for (HighsInt seed = 0; seed < 4; seed++) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("random_seed", seed);
      h.setOptionValue("objective_target", objective_target);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      std::vector<double> offer = user_solution;
      h.setCallback(
          [](int, const std::string&, const HighsCallbackOutput*,
             HighsCallbackInput* data_in, void* user_data) {
            std::vector<double>& offer =
                *static_cast<std::vector<double>*>(user_data);
            if (offer.empty()) return;
            data_in->user_has_solution = true;
            data_in->user_solution = offer;
            offer.clear();
          },
          &offer);
      h.startCallback(kCallbackMipUserSolution);
      h.run();
      REQUIRE(offer.empty());
      REQUIRE(h.getModelStatus() == model_status);
      if (model_status == HighsModelStatus::kUnboundedOrInfeasible) {
        // The MIP isn't solved again, so the user solution is still saved, and
        // it violates the tolerances
        REQUIRE(h.getSolution().value_valid);
        REQUIRE(h.getInfo().primal_solution_status ==
                kSolutionStatusInfeasible);
      }
    }
  };
  check(-inf, HighsModelStatus::kInfeasible);
  // The objective of the user solution is 44
  check(45, HighsModelStatus::kInfeasible);

  // Add columns z0, z1 and z2 that can grow together, which presolve misses. An
  // LP that is unbounded doesn't show that the MIP is feasible
  lp.num_col_ += 3;
  lp.num_row_ += 3;
  lp.col_cost_.insert(lp.col_cost_.end(), {-1, 0, 0});
  lp.col_lower_.resize(lp.num_col_, 0);
  lp.col_upper_.resize(lp.num_col_, inf);
  lp.integrality_.resize(lp.num_col_, continuous);
  lp.row_lower_.insert(lp.row_lower_.end(), {-2, -3, -4});
  lp.row_upper_.insert(lp.row_upper_.end(), {3, 2, 1});
  lp.a_matrix_.start_.insert(lp.a_matrix_.start_.end(), {26, 29, 32});
  lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(),
                             {8, 9, 10, 8, 9, 10, 8, 9, 10});
  lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(),
                             {1, 1, -2, 2, -1, -1, -1, 2, -1});
  user_solution.resize(lp.num_col_, 0);
  check(-inf, HighsModelStatus::kUnboundedOrInfeasible);

  Highs::resetThreadScheduler(true);
}

TEST_CASE("network-cut-small-demand", "[highs_test_mip_solver]") {
  // a fixed-charge network where three nodes demand 3e-7, less than the
  // feasibility tolerance. a point that leaves them unserved is accepted, and
  // the optimum is then 1467. a cut-set inequality that forces an arc open for
  // such a demand cuts that point off: HiGHS then returned 1962 with presolve
  // and 2080 without
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/network-cut-small-demand.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  for (const std::string& presolve : {kHighsChooseString, kHighsOffString}) {
    h.setOptionValue("presolve", presolve);
    h.setOptionValue("mip_rel_gap", 0);
    h.setOptionValue("mip_abs_gap", 0);
    h.clearSolver();
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 1467) < 1e-3);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("MIP-warm-install", "[highs_test_mip_solver]") {
  // max x + y with x + y <= 2 as the model row; the cut x + y <= 1 lives in
  // the pools of the workers
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1.0, -1.0};
  lp.col_lower_ = {0.0, 0.0};
  lp.col_upper_ = {1.0, 1.0};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {2.0};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1.0, 1.0};
  lp.setMatrixDimensions();

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.setOptionValue("mip_warm_install", true) == HighsStatus::kOk);
  highs.passModel(lp);

  HighsCallback callback(&highs);
  const HighsOptions& options = highs.getOptions();
  HighsSolution solution;
  HighsMipSolver mipsolver(callback, options, lp, solution);
  mipsolver.mipdata_ =
      std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const double feastol = 1e-6;
  mipdata.feastol = feastol;
  mipdata.setupDomainPropagation();
  mipdata.rowintegral = {1};
  mipdata.getLp().loadModel();

  // Two workers, each with its own LP and cut pool, as in a parallel search
  const HighsInt age_limit = options.mip_pool_age_limit;
  for (HighsInt i = 1; i <= 2; i++) {
    mipdata.lps.emplace_back(mipdata.getLp());
    mipdata.domains.emplace_back(mipdata.getDomain());
    mipdata.cutpools.emplace_back(lp.num_col_, age_limit,
                                  options.mip_pool_soft_limit, i);
    mipdata.conflictpools.emplace_back(5 * age_limit,
                                       options.mip_pool_soft_limit);
    mipdata.domains.back().addCutpool(mipdata.cutpools.back());
    mipdata.domains.back().addConflictPool(mipdata.conflictpools.back());
    mipdata.pseudocosts.emplace_back(mipsolver);
    mipdata.workers.emplace_back(
        mipsolver, &mipdata.lps.back(), &mipdata.domains.back(),
        &mipdata.cutpools.back(), &mipdata.conflictpools.back(),
        &mipdata.pseudocosts.back());
    mipdata.lps.back().setMipWorker(mipdata.workers.back());
  }
  HighsLpRelaxation& worker_lp = mipdata.workers[0].getLpRelaxation();
  HighsCutPool& worker_pool = mipdata.workers[0].getCutPool();
  const std::vector<double> violating = {1.0, 1.0};
  const std::vector<double> satisfying = {0.0, 0.0};

  // The first worker finds the cut, from a conflict, and adds it to its LP
  HighsInt cut_index[] = {0, 1};
  double cut_value[] = {1.0, 1.0};
  const HighsInt cut =
      worker_pool.addCut(mipsolver, cut_index, cut_value, 2, 1.0, false, true,
                         true, /* isConflict = */ true);
  REQUIRE(cut >= 0);
  const uint64_t cut_id = worker_pool.getCutId(cut);
  auto separate = [&](HighsCutPool& pool, const std::vector<double>& point,
                      bool thread_safe) {
    HighsCutSet cutset;
    pool.separate(point, mipdata.workers[0].getGlobalDomain(), cutset, feastol,
                  mipdata.cutpools, thread_safe);
    if (cutset.numCuts() > 0) worker_lp.addCuts(cutset);
  };
  separate(worker_pool, violating, false);
  REQUIRE(worker_lp.numRows() == 2);

  const HighsBasisStatus basic = HighsBasisStatus::kBasic;
  const HighsBasisStatus lower = HighsBasisStatus::kLower;
  const HighsBasisStatus upper = HighsBasisStatus::kUpper;
  auto storedBasis = [&](const std::vector<HighsBasisStatus>& row_status) {
    HighsBasis basis;
    basis.valid = true;
    basis.alien = false;
    basis.col_status = {basic, lower};
    basis.row_status = row_status;
    REQUIRE(worker_lp.getLpSolver().setBasis(basis) == HighsStatus::kOk);
    worker_lp.storeBasis();
    return worker_lp.getStoredBasis();
  };

  SECTION("a cut stays in the worker's pool while its LP holds it") {
    const auto parent = storedBasis({basic, upper});
    worker_lp.removeCuts();
    REQUIRE(worker_lp.numRows() == 1);

    mipdata.parallel_lock = true;
    REQUIRE(worker_lp.warmInstall(parent) ==
            HighsLpRelaxation::WarmStart::kFull);
    REQUIRE(worker_lp.numRows() == 2);
    // Points that satisfy the cut age it out of the pool, unless it is in an LP
    for (HighsInt i = 0; i <= age_limit; i++)
      separate(worker_pool, satisfying, false);
    REQUIRE(worker_pool.holdsCut(cut, cut_id));
  }

  SECTION("a cut and its global copy in one LP keep the parent basis") {
    worker_pool.syncCutPool(mipsolver, mipdata.getCutPool());
    REQUIRE(mipdata.getCutPool().cutIsConflict(0));
    separate(mipdata.getCutPool(), violating, true);
    REQUIRE(worker_lp.numRows() == 3);
    // The worker's cut is basic and its global copy is tight
    const auto parent = storedBasis({basic, basic, upper});

    mipdata.parallel_lock = true;
    HighsLpRelaxation& other_lp = mipdata.workers[1].getLpRelaxation();
    REQUIRE(other_lp.warmInstall(parent) ==
            HighsLpRelaxation::WarmStart::kFull);
    const HighsBasis& installed = other_lp.getLpSolver().getBasis();
    REQUIRE(installed.valid);
    REQUIRE(installed.col_status ==
            std::vector<HighsBasisStatus>{basic, lower});
    REQUIRE(installed.row_status ==
            std::vector<HighsBasisStatus>{basic, upper});
  }

  SECTION("an open node keeps its cut when the pool gives the slot away") {
    auto loseCut = [&](const std::vector<double>& point) {
      worker_lp.removeCuts();
      for (HighsInt i = 0; i <= age_limit; i++)
        separate(worker_pool, point, false);
      REQUIRE(!worker_pool.holdsCut(cut, worker_pool.getCutId(cut)));
    };
    const auto first = worker_lp.carryRows(storedBasis({basic, upper}));
    loseCut(satisfying);

    // -x - y <= -1 takes the slot
    double other_value[] = {-1.0, -1.0};
    REQUIRE(worker_pool.addCut(mipsolver, cut_index, other_value, 2, -1.0) ==
            cut);
    separate(worker_pool, satisfying, false);
    REQUIRE(worker_lp.numRows() == 2);
    const auto second = worker_lp.carryRows(storedBasis({basic, upper}));
    loseCut(violating);

    mipdata.parallel_lock = true;
    HighsLpRelaxation& other_lp = mipdata.workers[1].getLpRelaxation();
    for (const double sign : {1.0, -1.0}) {
      other_lp.removeCuts();
      REQUIRE(other_lp.warmInstall(sign > 0 ? first : second) ==
              HighsLpRelaxation::WarmStart::kFull);
      REQUIRE(other_lp.numRows() == 2);
      HighsInt len;
      const HighsInt* inds;
      const double* vals;
      other_lp.getRow(1, len, inds, vals);
      REQUIRE(len == 2);
      REQUIRE(vals[0] == sign);
      REQUIRE(vals[1] == sign);
      REQUIRE(other_lp.rowUpper(1) == sign);
      // Only the first of the two cuts came from a conflict
      REQUIRE(mipdata.workers[1].getCutPool().cutIsConflict(
                  sign > 0 ? 0 : 1) == (sign > 0));
    }
  }

  mipdata.parallel_lock = false;
  highs.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-rounding", "[highs_test_mip_solver]") {
  // x1 = 5.4 t and x2 = 2 x1, with 0 <= t <= 1e9. The double nearest to 5.4 is
  // a little larger, so 60 x2 - 648 t is 4.26e-5 at t = 1e9, although the
  // reduced cost of t, 648 - 5.4 * 120, rounds to zero. The node LP kernel used
  // to take that zero for exact
  const double kMostActivity = 4.263256414560601e-05;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.addVar(0, 1e9);
  h.addVar(-kHighsInf, kHighsInf);
  h.addVar(-kHighsInf, kHighsInf);
  const std::vector<HighsInt> first = {0, 1};
  const std::vector<HighsInt> second = {1, 2};
  const std::vector<HighsInt> last = {0, 2};
  const std::vector<double> first_value = {-5.4, 1};
  const std::vector<double> second_value = {-2, 1};
  const std::vector<double> last_value = {-648, 60};
  h.addRow(0, 0, 2, first.data(), first_value.data());
  h.addRow(0, 0, 2, second.data(), second_value.data());
  HighsBasis basis;
  basis.valid = true;
  basis.alien = false;
  basis.useful = true;
  basis.col_status = {HighsBasisStatus::kLower, HighsBasisStatus::kBasic,
                      HighsBasisStatus::kBasic};
  basis.row_status = {HighsBasisStatus::kLower, HighsBasisStatus::kLower};
  NodeLpHook kernel;

  SECTION("a feasible LP is not infeasible") {
    // feasible at t = 1e9
    h.addRow(2e-5, kHighsInf, 2, last.data(), last_value.data());
    basis.row_status.push_back(HighsBasisStatus::kBasic);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    const bool solved = kernel.solve(h, 1, false);
    REQUIRE(!(solved && h.getModelStatus() == HighsModelStatus::kInfeasible));
  }

  SECTION("the bound is not above the optimum") {
    h.changeColCost(0, 648);
    h.changeColCost(2, -60);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    if (kernel.solve(h, 1, false)) REQUIRE(kernel.bound <= -kMostActivity);
  }

  SECTION("new costs are seen in the same LP version") {
    // The feasibility pump changes the costs alone
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    REQUIRE(kernel.solve(h, 1, false));
    REQUIRE(kernel.bound == 0);
    h.changeColCost(0, -1);
    REQUIRE(kernel.solve(h, 1, false));
    REQUIRE(h.getInfo().objective_function_value == -1e9);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-integral-solution", "[highs_test_mip_solver]") {
  // min 2e8 x0 + 1e9 x1 + 1e8 x2 + 1e8 z,  6 x0 + x1 + z >= 14.5,  x2 >= 0.5
  // x0 + 8 x1 >= 17.5,  y >= x0,  0 <= z <= 1.5,  x and y >= 0 integer
  // The optimum is 2.55e9. The certified bound of a node LP allows for rounding
  // errors of more than the 1e-6 by which a solution has to be better at zero
  // gaps. So a node whose LP solution is an optimal one stayed open, and the
  // search branched on y without end
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 4;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 4, 6, 8};
  lp.a_matrix_.index_ = {0, 1, 4, 2, 0, 1, 0, 3};
  lp.a_matrix_.value_ = {6, 1, 1, 1, 1, 8, -1, 1};
  lp.col_cost_ = {2e8, 1e9, 1e8, 0, 1e8};
  lp.col_lower_.assign(5, 0);
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf, 1.5};
  lp.integrality_.assign(5, HighsVarType::kInteger);
  lp.integrality_[4] = HighsVarType::kContinuous;
  lp.row_lower_ = {14.5, 0.5, 17.5, 0};
  lp.row_upper_.assign(4, kHighsInf);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue("presolve", kHighsOffString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_rel_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_abs_gap", 0.0) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_node_lp_kernel", true) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("mip_max_nodes", 1000) == HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  for (HighsInt seed = 0; seed < 10; seed++) {
    REQUIRE(h.setOptionValue("random_seed", seed) == HighsStatus::kOk);
    REQUIRE(h.clearSolver() == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().objective_function_value == Approx(2.55e9));
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-big-m-integers", "[highs_test_mip_solver]") {
  // Fixed charges: min c'x + f'y with x <= upper y, each such row scaled, and
  // the sum of x at least a demand. The node LP kernel used to return points
  // with y at 1e-16, which the coefficients turn into violations of up to 1e-7
  const std::vector<double> upper = {37, 25, 42, 27, 11, 17, 7, 38, 30, 28};
  const std::vector<double> cost = {3, 1, 9, 5, 5, 4, 0, 1, 4, 2};
  const std::vector<double> charge = {9, 48, 15, 37, 26, 45, 21, 31, 30, 47};
  const std::vector<double> scale = {
      0.015625, 0.03125, 0.015625, 0.015625, 1, 4, 0.015625, 1, 0.125, 0.5};
  const HighsInt num_pair = 10;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  for (HighsInt i = 0; i < num_pair; i++)
    h.addCol(cost[i], 0, upper[i], 0, {}, {});
  for (HighsInt i = 0; i < num_pair; i++) {
    h.addCol(charge[i], 0, 1, 0, {}, {});
    h.changeColIntegrality(num_pair + i, HighsVarType::kInteger);
    const std::vector<HighsInt> index = {i, num_pair + i};
    const std::vector<double> value = {scale[i], -1e8 * scale[i]};
    h.addRow(-kHighsInf, 0, 2, index.data(), value.data());
  }
  const std::vector<HighsInt> all = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::vector<double> four(num_pair, 4.0);
  h.addRow(0, kHighsInf, num_pair, all.data(), four.data());
  for (HighsInt demand = 10; demand <= 260; demand += 5) {
    h.changeRowBounds(num_pair, 4.0 * demand, kHighsInf);
    double objective[2];
    double miss[2] = {0, 0};
    for (const bool kernel : {false, true}) {
      h.clearSolver();
      h.setOptionValue("mip_node_lp_kernel", kernel);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      objective[kernel] = h.getInfo().objective_function_value;
      for (HighsInt i = 0; i < num_pair; i++) {
        const double y = h.getSolution().col_value[num_pair + i];
        miss[kernel] = std::max(miss[kernel], std::fabs(y - std::round(y)));
      }
    }
    REQUIRE(std::fabs(objective[0] - objective[1]) < 1e-6);
    // Without presolve, x = 8 with y = 8e-8 is within the tolerances at a
    // demand of 15, and then both solves may end with it. The kernel must not
    // be the reason that a point needs them
    REQUIRE(miss[1] <= 1e-6);
    if (miss[0] == 0) REQUIRE(miss[1] == 0);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-scaled-tolerance", "[highs_test_mip_solver]") {
  // max y subject to 9 x + y = 5, 0 <= x <= 1 and 0 <= y <= 5.000008. With y at
  // its upper bound x is -8.9e-7. That is within the tolerance of 1e-6, but not
  // once the column of x is scaled, so simplex goes on to x = 0. The node LP
  // kernel used to stop
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // as the MIP solver sets it
  h.setOptionValue("primal_feasibility_tolerance", 1e-6);
  h.addCol(0, 0, 1, 0, {}, {});
  h.addCol(-1, 0, 5.000008, 0, {}, {});
  const std::vector<HighsInt> index = {0, 1};
  const std::vector<double> value = {9, 1};
  h.addRow(5, 5, 2, index.data(), value.data());
  HighsBasis basis;
  basis.valid = true;
  basis.alien = false;
  basis.useful = true;
  basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kUpper};
  basis.row_status = {HighsBasisStatus::kLower};
  REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
  NodeLpHook kernel;
  REQUIRE(kernel.solve(h, 1, false));
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getSolution().col_value[0]) < 1e-9);
  REQUIRE(std::fabs(h.getSolution().col_value[1] - 5) < 1e-9);
  h.resetThreadScheduler(true);
}

TEST_CASE("node-lp-kernel-ray-units", "[highs_test_mip_solver]") {
  // -8 x0 + 86.9 x1 <= 38779238752.1 and x1 >= 446251309, with integers
  // -2 <= x0 <= 0 and x1 >= 0. The point (0, 446251309) has no slack in the
  // first row, and as doubles the row misses it by 4.1e-6. So the LP is
  // infeasible for x0 <= -1, and the proof is x0 >= 5.1e-7, which is within the
  // tolerance of the bound x0 <= 0. The third row is never active, but makes the
  // node LP kernel scale the column of x0. Its proof used to be 64 times this
  // one, which the bound x0 <= 0 seemed to violate: the conflict had no reason,
  // and that closed the whole search
  const double kSide = 38779238752.1;
  const double kLeast = 446251309;
  const double kMiss =
      static_cast<double>(HighsCDouble(86.9) * kLeast - HighsCDouble(kSide)) /
      8;
  REQUIRE(kMiss > 5e-7);
  REQUIRE(kMiss < 6e-7);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 3;
  lp.col_cost_ = {2, 4};
  lp.col_lower_ = {-2, 0};
  lp.col_upper_ = {0, kHighsInf};
  lp.row_lower_ = {-kHighsInf, kLeast, -kHighsInf};
  lp.row_upper_ = {kSide, kHighsInf, 2e8};
  lp.a_matrix_.start_ = {0, 2, 5};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {-8, -800, 86.9, 1, 0.3};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};

  for (const bool kernel : {false, true}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_node_lp_kernel", kernel);
    highs.passModel(lp);

    HighsCallback callback(&highs);
    const HighsOptions& options = highs.getOptions();
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, options, lp, solution);
    HighsProfiling profiling;
    profiling.multi_threaded = false;
    profiling.initialize(mipsolver.timer_, true);
    mipsolver.setProfiling(&profiling);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    HighsMipSolverData& mipdata = *mipsolver.mipdata_;
    mipdata.feastol = 1e-6;
    mipdata.epsilon = 1e-9;
    mipdata.rowintegral.assign(lp.num_row_, false);
    highs::parallel::initialize_scheduler(1);
    mipdata.setupDomainPropagation();
    mipdata.integral_cols = {0, 1};
    mipdata.getPseudoCost() = HighsPseudocost(mipsolver);
    mipdata.nodequeue.setNumCol(lp.num_col_);

    HighsLpRelaxation& lprelaxation = mipdata.getLp();
    lprelaxation.setProfiling(&profiling);
    lprelaxation.loadModel();
    lprelaxation.getLpSolver().setOptionValue("presolve", kHighsOffString);
    REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);

    // The node, whose LP is solved from the basis of the root LP
    HighsDomain& domain = mipdata.getDomain();
    HighsDomain localdom = domain;
    localdom.changeBound({-1.0, 0, HighsBoundType::kUpper});
    REQUIRE(lprelaxation.resolveLp(&localdom) ==
            HighsLpRelaxation::Status::kInfeasible);

    // The proof is -x0 <= -kMiss
    std::vector<HighsInt> inds;
    std::vector<double> vals;
    double rhs;
    REQUIRE(lprelaxation.computeDualInfProof(domain, inds, vals, rhs));
    REQUIRE(inds == std::vector<HighsInt>{0});
    REQUIRE(vals == std::vector<double>{-1});
    REQUIRE(rhs == Approx(-kMiss));

    // The only reason for the conflict is x0 <= -1. A conflict without a reason
    // closes the whole search
    localdom.conflictAnalysis(inds.data(), vals.data(), 1, rhs,
                              mipdata.getConflictPool(), domain,
                              mipdata.getPseudoCost());
    const HighsConflictPool& pool = mipdata.getConflictPool();
    REQUIRE(pool.getNumConflicts() == 1);
    REQUIRE(pool.getConflictRanges()[0].second ==
            pool.getConflictRanges()[0].first + 1);
    const HighsDomainChange& reason =
        pool.getConflictEntryVector()[pool.getConflictRanges()[0].first];
    REQUIRE(reason.column == 0);
    REQUIRE(reason.boundtype == HighsBoundType::kUpper);
    REQUIRE(reason.boundval == -1);
    highs.resetThreadScheduler(true);
  }
}

TEST_CASE("dual-proof-dropped-terms", "[highs_test_mip_solver]") {
  // In the proof of a node LP the coefficient of the column y in [0, 900]
  // cancels to -9.1e-13. Its term is at least -8.2e-10, which is small, but the
  // other coefficients of the proof are 4.9e-4. So a proof that drops the term
  // and keeps its right-hand side is off by 1.7e-6 of them. In both models the
  // points with y = 900 and one of b and d at 1 are feasible, without slack in
  // the proof
  const double kTiny = std::ldexp(1.0, -40);
  const double kSmall = std::ldexp(1.0, -11);
  const double kTop = 900;

  for (const bool kernel : {false, true}) {
    for (const bool infeasible : {false, true}) {
      // Columns y, b, d and w
      HighsLp lp;
      lp.num_col_ = 4;
      lp.col_lower_ = {0, 0, 0, 0};
      lp.col_upper_ = {kTop, 1, 1, 2000};
      lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger,
                         HighsVarType::kInteger, HighsVarType::kContinuous};
      if (infeasible) {
        // y + w + kSmall (b + d) <= 1900 + kSmall and (1 + kTiny) y + w >=
        // 1900 + 900 kTiny. With w eliminated that is b + d <= 1
        lp.num_row_ = 2;
        lp.col_cost_ = {0, 0, 0, 1};
        lp.row_lower_ = {-kHighsInf, kTop + 1000 + kTop * kTiny};
        lp.row_upper_ = {kTop + 1000 + kSmall, kHighsInf};
        lp.a_matrix_.start_ = {0, 2, 3, 4, 6};
        lp.a_matrix_.index_ = {0, 1, 0, 0, 0, 1};
        lp.a_matrix_.value_ = {1, 1 + kTiny, kSmall, kSmall, 1, 1};
      } else {
        // min y + w + kSmall (b + d) for (1 + kTiny) y + w >= 1000. With y at
        // 900 and b + d at 1 the objective is the limit below
        lp.num_row_ = 1;
        lp.col_cost_ = {1, kSmall, kSmall, 1};
        lp.row_lower_ = {1000};
        lp.row_upper_ = {kHighsInf};
        lp.a_matrix_.start_ = {0, 1, 1, 1, 2};
        lp.a_matrix_.index_ = {0, 0};
        lp.a_matrix_.value_ = {1 + kTiny, 1};
      }
      const double limit = 1000 + (kSmall - kTop * kTiny);

      Highs highs;
      highs.setOptionValue("output_flag", dev_run);
      highs.setOptionValue("mip_node_lp_kernel", kernel);
      highs.passModel(lp);

      HighsCallback callback(&highs);
      const HighsOptions& options = highs.getOptions();
      HighsSolution solution;
      HighsMipSolver mipsolver(callback, options, lp, solution);
      HighsProfiling profiling;
      profiling.multi_threaded = false;
      profiling.initialize(mipsolver.timer_, true);
      mipsolver.setProfiling(&profiling);
      mipsolver.mipdata_ = std::unique_ptr<HighsMipSolverData>(
          new HighsMipSolverData(mipsolver));
      HighsMipSolverData& mipdata = *mipsolver.mipdata_;
      mipdata.feastol = 1e-6;
      mipdata.epsilon = 1e-9;
      mipdata.rowintegral.assign(lp.num_row_, false);
      highs::parallel::initialize_scheduler(1);
      mipdata.setupDomainPropagation();
      mipdata.integral_cols = {0, 1, 2};
      mipdata.continuous_cols = {3};
      mipdata.getPseudoCost() = HighsPseudocost(mipsolver);
      mipdata.nodequeue.setNumCol(lp.num_col_);

      HighsLpRelaxation& lprelaxation = mipdata.getLp();
      lprelaxation.setProfiling(&profiling);
      lprelaxation.loadModel();
      lprelaxation.getLpSolver().setOptionValue("presolve", kHighsOffString);
      REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);

      HighsDomain& domain = mipdata.getDomain();
      std::vector<HighsInt> inds;
      std::vector<double> vals;
      double rhs;
      if (infeasible) {
        // The node b = d = 1
        HighsDomain localdom = domain;
        localdom.changeBound({1.0, 1, HighsBoundType::kLower});
        localdom.changeBound({1.0, 2, HighsBoundType::kLower});
        REQUIRE(lprelaxation.resolveLp(&localdom) ==
                HighsLpRelaxation::Status::kInfeasible);
        REQUIRE(lprelaxation.computeDualInfProof(domain, inds, vals, rhs));
      } else {
        REQUIRE(lprelaxation.computeDualProof(domain, limit, inds, vals, rhs,
                                              false));
      }

      // The proof is kSmall (b + d) <= kSmall, or a multiple of it
      REQUIRE(inds == std::vector<HighsInt>{1, 2});
      REQUIRE(vals[0] == vals[1]);
      REQUIRE(vals[0] > 0);
      REQUIRE(rhs >= vals[0] * (1 - 1e-9));
      REQUIRE(rhs <= vals[0] * (1 + 1e-9));
      highs.resetThreadScheduler(true);
    }
  }
}

TEST_CASE("degenerate-dual-proof-dropped-terms", "[highs_test_mip_solver]") {
  // The row is x + b + (1 - kSum) d - kTiny (y_1 + ... + y_n) <= 2 - kSum,
  // times kScale. The term of each y in [0, 900] is at least -8.2e-10 in the
  // row of the tableau for x, and all of them together are at least -kSum =
  // -1.34e-5. That is more than the 1e-5 that the analysis of a conflict leaves
  // for rounding. So a proof that drops the terms and keeps its right-hand side
  // says that x is 0 where b is 1. But the point with x and b at 1, d at 0 and
  // each y at 900 is feasible, without slack in the row
  const HighsInt kNumY = 1 << 14;
  const double kTiny = std::ldexp(1.0, -40);
  const double kScale = std::ldexp(1.0, 14);
  const double kTop = 900;
  const double kSum = kNumY * (kTiny * kTop);

  // Columns x, b, d and then the y
  HighsLp lp;
  lp.num_col_ = 3 + kNumY;
  lp.num_row_ = 1;
  lp.col_cost_.assign(lp.num_col_, 1e-3);
  lp.col_cost_[0] = -1;
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, kTop);
  lp.integrality_.assign(lp.num_col_, HighsVarType::kContinuous);
  for (HighsInt i = 0; i < 3; ++i) {
    lp.col_upper_[i] = 1;
    lp.integrality_[i] = HighsVarType::kInteger;
  }
  // The root LP has x basic, and so has the LP of the node
  lp.col_upper_[0] = 2;
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {kScale * (2 - kSum)};
  lp.a_matrix_.index_.assign(lp.num_col_, 0);
  lp.a_matrix_.value_.assign(lp.num_col_, -kScale * kTiny);
  lp.a_matrix_.value_[0] = kScale;
  lp.a_matrix_.value_[1] = kScale;
  lp.a_matrix_.value_[2] = kScale * (1 - kSum);
  lp.a_matrix_.start_.resize(lp.num_col_ + 1);
  std::iota(lp.a_matrix_.start_.begin(), lp.a_matrix_.start_.end(), 0);

  for (const bool kernel : {false, true}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_node_lp_kernel", kernel);
    highs.passModel(lp);

    HighsCallback callback(&highs);
    const HighsOptions& options = highs.getOptions();
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, options, lp, solution);
    HighsProfiling profiling;
    profiling.multi_threaded = false;
    profiling.initialize(mipsolver.timer_, true);
    mipsolver.setProfiling(&profiling);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    HighsMipSolverData& mipdata = *mipsolver.mipdata_;
    mipdata.feastol = 1e-6;
    mipdata.epsilon = 1e-9;
    mipdata.rowintegral.assign(lp.num_row_, false);
    highs::parallel::initialize_scheduler(1);
    mipdata.setupDomainPropagation();
    // Locks that keep the fractional point of the root LP from being rounded
    mipdata.uplocks.assign(lp.num_col_, 1);
    mipdata.downlocks.assign(lp.num_col_, 1);
    mipdata.integral_cols = {0, 1, 2};
    mipdata.continuous_cols.resize(kNumY);
    std::iota(mipdata.continuous_cols.begin(), mipdata.continuous_cols.end(),
              3);
    mipdata.getPseudoCost() = HighsPseudocost(mipsolver);
    mipdata.nodequeue.setNumCol(lp.num_col_);

    HighsLpRelaxation& lprelaxation = mipdata.getLp();
    lprelaxation.setProfiling(&profiling);
    lprelaxation.loadModel();
    lprelaxation.getLpSolver().setOptionValue("presolve", kHighsOffString);
    REQUIRE(lprelaxation.resolveLp() == HighsLpRelaxation::Status::kOptimal);

    // At the node b = d = 1 the LP has x at 0
    HighsDomain& domain = mipdata.getDomain();
    HighsDomain localdom = domain;
    localdom.changeBound({1.0, 1, HighsBoundType::kLower});
    localdom.changeBound({1.0, 2, HighsBoundType::kLower});
    REQUIRE(lprelaxation.resolveLp(&localdom) ==
            HighsLpRelaxation::Status::kOptimal);
    REQUIRE(lprelaxation.hasNodeLpInverse() == kernel);
    HighsConflictPool& pool = mipdata.getConflictPool();
    REQUIRE(pool.getNumConflicts() == 0);
    lprelaxation.computeBasicDegenerateDuals(kHighsInf, localdom, domain, pool,
                                             mipdata.getPseudoCost(), true);

    // x = 1 needs b = 0 or d = 0. So the conflict names all three columns
    REQUIRE(pool.getNumConflicts() == 1);
    const std::pair<HighsInt, HighsInt> range = pool.getConflictRanges()[0];
    std::set<HighsInt> cols;
    for (HighsInt i = range.first; i < range.second; ++i) {
      const HighsDomainChange& domchg = pool.getConflictEntryVector()[i];
      REQUIRE(domchg.boundtype == HighsBoundType::kLower);
      REQUIRE(domchg.boundval == 1);
      cols.insert(domchg.column);
    }
    REQUIRE(cols == std::set<HighsInt>{0, 1, 2});
    highs.resetThreadScheduler(true);
  }
}

TEST_CASE("node-lp-kernel-nearly-singular", "[highs_test_mip_solver]") {
  // x + y = 8 and x + (1 + delta) y = 8 + 5 delta, so that x = 3 and y = 5. The
  // second pivot is delta. HFactor takes a pivot of at least 1e-10, and the
  // node LP kernel has to hand back the LP below that
  for (const int exponent : {-20, -33, -34, -45}) {
    const double delta = std::ldexp(1.0, exponent);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.addCol(1, 0, 10, 0, {}, {});
    h.addCol(1, 0, 10, 0, {}, {});
    const std::vector<HighsInt> index = {0, 1};
    const std::vector<double> first = {1, 1};
    const std::vector<double> second = {1, 1 + delta};
    h.addRow(8, 8, 2, index.data(), first.data());
    h.addRow(8 + 5 * delta, 8 + 5 * delta, 2, index.data(), second.data());
    HighsBasis basis;
    basis.valid = true;
    basis.alien = false;
    basis.useful = true;
    basis.col_status.assign(2, HighsBasisStatus::kBasic);
    basis.row_status.assign(2, HighsBasisStatus::kLower);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    NodeLpHook kernel;
    REQUIRE(kernel.solve(h, 1, false) == (delta >= 1e-10));
    if (delta >= 1e-10) {
      REQUIRE(h.getSolution().col_value[0] == 3);
      REQUIRE(h.getSolution().col_value[1] == 5);
    }
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("node-lp-kernel-badly-scaled-bases", "[highs_test_mip_solver]") {
  // Small bases with entries from 2^-30 to 2^30, half of them with two columns
  // that are nearly the same. The node LP kernel has its own LU: it has to
  // refuse the bases that HFactor finds singular, and to solve with the others
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  int num_solved = 0;
  int num_refused = 0;
  for (int trial = 0; trial < 4000; trial++) {
    const int m = 2 + below(12);
    const int n = 1 + below(m);
    // The slacks of the first n of these rows are not basic
    std::vector<int> row(m);
    for (int i = 0; i < m; i++) {
      const int k = below(i + 1);
      row[i] = row[k];
      row[k] = i;
    }
    const int spread = below(31);
    auto entry = [&]() {
      const int exponent = below(2 * spread + 1) - spread;
      return std::ldexp(1 + below(8) / 8.0, exponent) * (below(2) ? 1 : -1);
    };
    std::vector<std::vector<double>> column(n, std::vector<double>(m, 0.0));
    for (int j = 0; j < n; j++) {
      for (int e = below(5); e > 0; e--) column[j][below(m)] = entry();
      column[j][row[j]] = entry();
    }
    if (n > 1 && below(2)) {
      column[n - 1] = column[below(n - 1)];
      for (double& v : column[n - 1])
        if (below(2)) v *= 1 + std::ldexp(1.0, -20 - below(25));
    }
    std::vector<int> start = {0};
    std::vector<int> index;
    std::vector<double> value;
    for (const std::vector<double>& entries : column) {
      for (int i = 0; i < m; i++)
        if (entries[i] != 0) {
          index.push_back(i);
          value.push_back(entries[i]);
        }
      start.push_back(static_cast<int>(index.size()));
    }
    std::vector<uint8_t> status(n + m, 1);
    for (int k = 0; k < n; k++) status[n + row[k]] = 0;
    std::vector<double> side(m);
    for (double& v : side) v = below(2001) - 1000;
    const std::vector<double> cost(n, 0.0);
    const std::vector<double> lower(n, 0.0);
    const std::vector<double> upper(n, 1.0);
    nodelp::HighsNodeLp kernel;
    kernel.load(n, m, start, index, value, cost, lower, upper, side, side, 0);

    HighsSparseMatrix matrix;
    matrix.num_col_ = n;
    matrix.num_row_ = m;
    matrix.start_.assign(kernel.cs.begin(), kernel.cs.end());
    matrix.index_.assign(kernel.ci.begin(), kernel.ci.end());
    matrix.value_ = kernel.cv;  // as the kernel scales it
    std::vector<HighsInt> basic;
    for (int j = 0; j < n + m; j++)
      if (status[j]) basic.push_back(j);
    HFactor reference;
    reference.setup(matrix, basic);
    const bool singular = reference.build() != 0;

    REQUIRE(kernel.cold(status.data(), lower.data(), upper.data()) ==
            !singular);
    if (singular) {
      num_refused++;
      continue;
    }
    num_solved++;
    std::vector<double> residual(m);
    double largest = 0;
    for (int i = 0; i < m; i++) {
      residual[i] = -side[i] * kernel.srow[i];
      largest = std::max(largest, std::fabs(residual[i]));
    }
    for (int j = 0; j < n; j++)
      for (int e = kernel.cs[j]; e < kernel.cs[j + 1]; e++) {
        const double term = kernel.cv[e] * kernel.xb[kernel.pos[j]];
        residual[kernel.ci[e]] += term;
        largest = std::max(largest, std::fabs(term));
      }
    for (int k = 0; k < n; k++)
      REQUIRE(std::fabs(residual[row[k]]) <= 1e-12 * largest);
  }
  REQUIRE(num_solved > 1000);
  REQUIRE(num_refused > 1000);
}

TEST_CASE("node-lp-snapshots-same-state", "[highs_test_mip_solver]") {
  // The node LP kernel copies its state for a snapshot only once something is
  // about to change it, and leaves out what follows from the rest. A return to
  // the snapshot still has to bring back every bit
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  struct State {
    std::vector<uint8_t> basic;
    std::vector<uint8_t> status;
    std::vector<int> integers;
    std::vector<double> values;
  };
  int num_free = 0;
  int num_wrong_status = 0;
  auto stateOf = [&](const nodelp::HighsNodeLp& kernel) {
    State s;
    s.integers = {kernel.ver, kernel.nup, kernel.na, kernel.nil};
    s.values = {kernel.z};
    for (int j = 0; j < kernel.N; j++) {
      const bool basic = kernel.pos[j] != kernel.Z;
      s.basic.push_back(basic);
      s.integers.push_back(kernel.pos[j]);
      s.integers.push_back(kernel.mv[j]);
      for (const double v : {kernel.d[j], kernel.lo[j], kernel.up[j]})
        s.values.push_back(v);
      if (!basic) s.values.push_back(kernel.x[j]);
      if (j >= kernel.n) continue;
      s.integers.push_back(kernel.nbp[j] >= 0);
      s.values.push_back(kernel.ul[j]);
      s.values.push_back(kernel.uu[j]);
    }
    for (int p = 0; p < kernel.CAP + kernel.m; p++) {
      if (p < kernel.CAP ? p >= kernel.na : kernel.rowpos[p - kernel.CAP] != p)
        continue;
      s.integers.push_back(kernel.bv[p]);
      for (const double v : {kernel.xb[p], kernel.lb[p], kernel.ub[p],
                             kernel.ptb[p], kernel.inf[p], kernel.w[p]})
        s.values.push_back(v);
    }
    s.status.resize(kernel.N);
    kernel.status(s.status.data());
    for (int j = 0; j < kernel.N; j++) {
      const double lower = kernel.lo[j];
      const double upper = kernel.up[j];
      const bool free = lower == -kHighsInf && upper == kHighsInf;
      // The slack of a row is minus its activity
      const bool at_upper = kernel.x[j] == (j < kernel.n ? upper : lower);
      const int status = s.basic[j]       ? 1
                         : lower == upper ? 0
                         : free           ? 3
                         : at_upper       ? 2
                                          : 0;
      num_free += status == 3;
      num_wrong_status += s.status[j] != status;
    }
    return s;
  };
  int num_return = 0;
  int num_infeasible_return = 0;
  for (int trial = 0; trial < 300; trial++) {
    const int n = 2 + below(20);
    const int m = 1 + below(15);
    std::vector<int> start = {0};
    std::vector<int> index;
    std::vector<double> value;
    std::vector<double> cost;
    std::vector<double> lower;
    std::vector<double> upper;
    auto drawBounds = [&](int j) {
      // The cost of a column never falls towards an infinite bound
      const double zero = below(2) ? 0.0 : -0.0;
      lower[j] = cost[j] > 0 || below(4) ? zero - below(3) : -kHighsInf;
      upper[j] = cost[j] < 0 || below(4) ? 0.3 * below(9) : kHighsInf;
      if (below(5) == 0) lower[j] = upper[j] = below(3) ? zero : 1.0;
    };
    for (int j = 0; j < n; j++) {
      for (int i = 0; i < m; i++)
        if (below(3) == 0) {
          index.push_back(i);
          value.push_back((1 + below(9)) * (below(2) ? 0.5 : -1));
        }
      start.push_back(static_cast<int>(index.size()));
      cost.push_back(below(11) - 5);
      lower.push_back(0);
      upper.push_back(0);
      drawBounds(j);
    }
    std::vector<double> row_lower;
    std::vector<double> row_upper;
    for (int i = 0; i < m; i++) {
      row_lower.push_back(below(2) ? -1 - below(9) : -kHighsInf);
      row_upper.push_back(below(4) ? 1 + below(9) : kHighsInf);
    }
    nodelp::HighsNodeLp kernel;
    kernel.maxup = 8;
    kernel.maxSnaps = 5;
    std::vector<State> kept;  // as they were when the snapshots were made
    auto snapshot = [&]() {
      kernel.snapshot(stateOf(kernel).basic.data());
      if (static_cast<int>(kept.size()) == kernel.maxSnaps)
        kept.erase(kept.begin());
      kept.push_back(stateOf(kernel));
      REQUIRE(kernel.snaps.size() == kept.size());
    };
    auto solve = [&]() {
      const int status = kernel.solve(below(6) ? 100 : below(4));
      if (status == nodelp::kOpt && below(4)) snapshot();
      return status != nodelp::kFail;
    };
    bool ok = true;
    for (int step = 0; ok && step < 60; step++) {
      if (step == 0 || below(20) == 0) {
        if (step == 0 || below(4) == 0) {
          kernel.load(n, m, start, index, value, cost, lower, upper, row_lower,
                      row_upper, 0);
          kept.clear();
        }
        // from the basis of the slacks, or from that of a snapshot
        std::vector<uint8_t> status(n + m, 1);
        std::fill_n(status.begin(), n, 0);
        if (!kept.empty()) status = kept[below(kept.size())].status;
        ok = kernel.cold(status.data(), lower.data(), upper.data());
        if (ok) snapshot();
        ok = ok && solve();
      } else if (below(3) == 0) {
        const State& wanted = kept[below(kept.size())];
        const int k = kernel.find(wanted.basic.data());
        REQUIRE(k >= 0);
        REQUIRE(kernel.restore(k));
        kept.resize(k + 1);
        const State now = stateOf(kernel);
        REQUIRE(now.basic == kept[k].basic);
        REQUIRE(now.integers == kept[k].integers);
        REQUIRE(now.values.size() == kept[k].values.size());
        REQUIRE(std::memcmp(now.values.data(), kept[k].values.data(),
                            now.values.size() * sizeof(double)) == 0);
        num_return++;
        num_infeasible_return += kernel.nil > 0;
      } else if (below(12) == 0) {
        ok = kernel.refactorNow();
      } else {
        for (int k = below(4); k > 0; k--) drawBounds(below(n));
        kernel.setBounds(lower.data(), upper.data());
        ok = solve();
      }
    }
  }
  REQUIRE(num_return > 1000);
  REQUIRE(num_infeasible_return > 10);
  REQUIRE(num_free > 10);
  REQUIRE(num_wrong_status == 0);
}

// For tests of the node LP kernel: min cost'x with rows that ask for more than
// x = 0 gives. The slack basis is dual feasible and not optimal
struct CoveringLp {
  int num_row;
  int num_col;
  std::vector<int> start = {0};
  std::vector<int> index;
  std::vector<double> value;
  std::vector<double> cost;
  std::vector<double> least;
  std::vector<double> lower;
  std::vector<uint8_t> slack_basis;

  explicit CoveringLp(std::mt19937_64& random) {
    auto below = [&](int n) { return static_cast<int>(random() % n); };
    num_row = 80 + below(80);
    num_col = 2 * num_row;
    for (int j = 0; j < num_col; j++) {
      const int first = below(num_row);
      for (int k = 0; k < 6; k++) {
        index.push_back((first + 3 * k) % num_row);
        value.push_back(1 + below(9));
      }
      start.push_back(static_cast<int>(index.size()));
      cost.push_back(1 + below(20));
    }
    for (int i = 0; i < num_row; i++) least.push_back(1 + below(12));
    lower.assign(num_col, 0.0);
    slack_basis.assign(num_col + num_row, 0);
    std::fill(slack_basis.begin() + num_col, slack_basis.end(), 1);
  }
  bool load(nodelp::HighsNodeLp& kernel, const std::vector<double>& costs,
            const std::vector<double>& upper,
            const std::vector<uint8_t>& basis) const {
    kernel.load(num_col, num_row, start, index, value, costs, lower, upper,
                least, std::vector<double>(num_row, kHighsInf), 0.0);
    return kernel.cold(basis.data(), lower.data(), upper.data());
  }
};

TEST_CASE("node-lp-kernel-shifted-costs", "[highs_test_mip_solver]") {
  // The node LP kernel shifts and perturbs costs, those of slacks too. After an
  // INVERT it used to work out the duals as if a basic slack had no cost. So it
  // went on with another LP, and some solves did not end
  std::mt19937_64 random(1);
  int num_basic_slack = 0;
  for (int trial = 0; trial < 50; trial++) {
    const CoveringLp lp(random);
    const std::vector<double> upper(lp.num_col, 1.0);
    nodelp::HighsNodeLp kernel;
    REQUIRE(lp.load(kernel, lp.cost, upper, lp.slack_basis));
    // Slacks that have left the basis are perturbed, and some come back. An
    // optimal basis has its true costs again and shows nothing
    if (kernel.solve(lp.num_row / 4) != nodelp::kIter) continue;
    kernel.perturb();
    if (kernel.solve(lp.num_row / 4) != nodelp::kIter) continue;
    for (int j = lp.num_col; j < lp.num_col + lp.num_row; j++)
      num_basic_slack += kernel.pos[j] != kernel.Z && kernel.c[j] != 0;
    const std::vector<double> updated = kernel.d;
    REQUIRE(kernel.refactorNow());
    for (int j = 0; j < lp.num_col + lp.num_row; j++)
      REQUIRE(std::fabs(kernel.d[j] - updated[j]) < 1e-11);
  }
  INFO(num_basic_slack);
  REQUIRE(num_basic_slack > 100);
}

TEST_CASE("node-lp-kernel-wrong-signs", "[highs_test_mip_solver]") {
  // The root LP of a sub-MIP or a restart starts from a basis that has gone
  // through presolve and can have large dual values of the wrong sign. The node
  // LP kernel has to find a basis without them first. It used to shift the
  // costs instead, and could then take many times the iterations of HiGHS
  std::mt19937_64 random(1);
  int num_wrong = 0;
  for (int trial = 0; trial < 50; trial++) {
    const CoveringLp lp(random);
    const std::vector<double> upper(lp.num_col, kHighsInf);
    nodelp::HighsNodeLp kernel;
    auto objective = [&]() {
      double sum = 0;
      for (int j = 0; j < lp.num_col; j++) sum += lp.cost[j] * kernel.ox[j];
      return sum;
    };
    REQUIRE(lp.load(kernel, lp.cost, upper, lp.slack_basis));
    REQUIRE(kernel.solve() == nodelp::kOpt);
    const double optimum = objective();

    // The optimal basis for other costs
    std::vector<double> other;
    for (int j = 0; j < lp.num_col; j++)
      other.push_back(1 + static_cast<int>(random() % 20));
    REQUIRE(lp.load(kernel, other, upper, lp.slack_basis));
    REQUIRE(kernel.solve() == nodelp::kOpt);
    std::vector<uint8_t> basis(lp.num_col + lp.num_row);
    kernel.status(basis.data());

    const int64_t before = kernel.its;
    REQUIRE(lp.load(kernel, lp.cost, upper, basis));
    num_wrong += kernel.its > before;
    REQUIRE(!kernel.offCost());
    REQUIRE(kernel.solve() == nodelp::kOpt);
    REQUIRE(std::fabs(objective() - optimum) < 1e-9 * optimum);
  }
  REQUIRE(num_wrong > 40);
}

TEST_CASE("node-lp-kernel-time-limit", "[highs_test_mip_solver]") {
  // A solve by the node LP kernel can take thousands of iterations. Once the
  // time is up it has to hand the LP back at the next INVERT
  std::mt19937_64 random(1);
  int num_long = 0;
  for (int trial = 0; trial < 20; trial++) {
    const CoveringLp lp(random);
    const std::vector<HighsInt> start(lp.start.begin(), lp.start.end());
    const std::vector<HighsInt> index(lp.index.begin(), lp.index.end());
    const std::vector<double> upper(lp.num_col, 1.0);
    const std::vector<double> most(lp.num_row, kHighsInf);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    REQUIRE(h.addRows(lp.num_row, lp.least.data(), most.data(), 0, nullptr,
                      nullptr, nullptr) == HighsStatus::kOk);
    REQUIRE(h.addCols(lp.num_col, lp.cost.data(), lp.lower.data(), upper.data(),
                      start.back(), start.data(), index.data(),
                      lp.value.data()) == HighsStatus::kOk);
    HighsBasis basis;
    basis.valid = true;
    basis.alien = false;
    basis.useful = true;
    basis.col_status.assign(lp.num_col, HighsBasisStatus::kLower);
    basis.row_status.assign(lp.num_row, HighsBasisStatus::kBasic);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    NodeLpHook kernel;
    REQUIRE(kernel.solve(h, 1, false));
    if (kernel.K.its < NodeLpHook::kMaxUpdate) continue;

    num_long++;
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    h.setOptionValue("time_limit", 0.0);
    NodeLpHook late;
    REQUIRE(!late.solve(h, 1, false));
  }
  REQUIRE(num_long > 10);
}

TEST_CASE("node-lp-updates-same-bits", "[highs_test_mip_solver]") {
  // The node LP kernel applies its updates column by column. The search path
  // stays the same only if each row gets the bits of its own sum, taken from
  // the first update to the last, and from zero again after a pivot in the row
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  bool few_values = false;
  auto value = [&]() {
    const double sign = below(2) ? 1 : -1;
    // Few values, so that terms cancel, or sizes far apart, so that another
    // order of additions shows
    if (few_values) return sign * (1 + below(3));
    return sign *
           std::ldexp(static_cast<double>(random() >> 11) + 1, below(40) - 72);
  };
  const int max_update = 48;
  for (int trial = 0; trial < 500; trial++) {
    few_values = trial % 4 == 0;
    const int num_row = 1 + (trial < 20 ? trial : below(150));
    nodelp::HighsNodeLp kernel;
    kernel.maxup = max_update;
    kernel.load(0, num_row + max_update, {0}, {}, {}, {}, {}, {},
                std::vector<double>(num_row + max_update, 0.0),
                std::vector<double>(num_row + max_update, 0.0), 0.0);
    kernel.k0 = kernel.na = num_row;
    // rows from here on have no entry, as many do in practice
    const int num_used = 1 + below(num_row);
    std::vector<std::vector<double>> entry;  // by update, then row
    for (int step = 0; step < 6; step++) {
      // Forget some updates, as a return to a snapshot does, and add others
      int num_update = static_cast<int>(entry.size());
      if (step % 2) {
        num_update = below(num_update + 1);
        kernel.clearE(num_update);
        for (size_t e = num_update; e < entry.size(); e++)
          kernel.na -= kernel.etype[e];
        entry.resize(num_update);
        kernel.er.resize(num_update);
        kernel.einv.resize(num_update);
        kernel.etype.resize(num_update);
        kernel.es.resize(num_update + 1);
        kernel.ei.resize(kernel.es.back());
        kernel.ev.resize(kernel.es.back());
        kernel.ers.resize(num_update + 1);
        kernel.eri.resize(kernel.ers.back());
        kernel.erv.resize(kernel.ers.back());
      } else if (num_update == 0) {
        kernel.ers.assign(1, 0);
      }
      for (int more = below(max_update + 1 - num_update); more > 0; more--) {
        const bool joins = below(3) == 0;
        int pivot = below(num_row);
        if (joins) {
          for (int k = below(5); k > 0; k--) {
            kernel.eri.push_back(below(kernel.na));
            kernel.erv.push_back(value());
          }
          pivot = kernel.na++;
        }
        kernel.er.push_back(pivot);
        kernel.einv.push_back(value());
        kernel.etype.push_back(joins);
        kernel.ers.push_back(static_cast<int>(kernel.eri.size()));
        entry.emplace_back(num_row + max_update, 0.0);
        const int one_in = 1 + below(12);
        const bool backwards = below(4) == 0;
        for (int k = 0; k < kernel.na; k++) {
          const int i = backwards ? kernel.na - 1 - k : k;
          if (i == pivot || (i >= num_used && i < num_row)) continue;
          if (below(one_in)) continue;
          entry.back()[i] = value();
          kernel.ei.push_back(i);
          kernel.ev.push_back(entry.back()[i]);
        }
        kernel.es.push_back(static_cast<int>(kernel.ei.size()));
      }
      if (below(4) == 0) {
        // A solve that overflows leaves nothing behind for the next one
        std::vector<double> broken(kernel.na + 8, kHighsInf);
        kernel.applyUpdates(broken.data());
      }
      for (int solve = 0; solve < 2; solve++) {
        std::vector<double> result(kernel.na + 8);
        const int one_in = 1 + below(6);
        for (double& v : result)
          v = below(one_in) == 0 ? value() : below(2) ? 0.0 : -0.0;
        std::vector<double> expected = result;
        std::vector<double> x;
        std::vector<int> first(kernel.na, 0);
        auto current = [&](int i) {
          double sum = 0;
          for (size_t e = first[i]; e < x.size(); e++)
            sum += entry[e][i] * x[e];
          return expected[i] - sum;
        };
        for (size_t e = 0; e < entry.size(); e++) {
          const int pivot = kernel.er[e];
          double v = kernel.etype[e] ? expected[pivot] : current(pivot);
          for (int k = kernel.ers[e]; k < kernel.ers[e + 1]; k++)
            v -= kernel.erv[k] * current(kernel.eri[k]);
          x.push_back(v * kernel.einv[e]);
          expected[pivot] = x.back();
          first[pivot] = static_cast<int>(e) + 1;
        }
        for (int i = 0; i < kernel.na; i++) expected[i] = current(i);
        kernel.applyUpdates(result.data());
        // The values after the last row have to be untouched too
        REQUIRE(std::memcmp(result.data(), expected.data(),
                            result.size() * sizeof(double)) == 0);
      }
    }
  }
}

TEST_CASE("node-lp-inverse-rows-same-bits", "[highs_test_mip_solver]") {
  // The node LP kernel solves for many rows of the basis inverse at a time, and
  // keeps some for the next list. The search path stays the same only if each
  // row has the bits and the order that inverseRow gives, and if densB, which
  // chooses between two paths through the factor, ends at the same value. The
  // clock that ends parallel rounds has to count the same work, too
  std::mt19937_64 random(1);
  auto below = [&](size_t n) { return static_cast<int>(random() % n); };
  int num_path[] = {0, 0};
  for (int trial = 0; trial < 60; trial++) {
    // Few values in columns that overlap, so that sums cancel to zero or to
    // almost zero
    const std::vector<double> values{0.1, 0.2, 0.3, 0.7, 1, 1, 1, 3};
    const int num_row = 1 + below(trial < 10 ? 10 : 150);
    const int num_col = 2 * num_row;
    const int num_var = num_col + num_row;
    std::vector<int> start(1, 0);
    std::vector<int> index;
    std::vector<double> value;
    for (int col = 0; col < num_col; col++) {
      int row = col / 2;
      for (int k = below(4); k >= 0 && row < num_row; k--) {
        index.push_back(row);
        value.push_back(values[below(8)] * (below(2) ? 1 : -1));
        row += 1 + below(below(4) ? 3 : num_row);
      }
      start.push_back(static_cast<int>(index.size()));
    }
    const std::vector<double> lower(num_col, 0.0);
    const std::vector<double> upper(num_col, 1.0);
    nodelp::HighsNodeLp kernel;
    kernel.maxup = 48;
    kernel.load(num_col, num_row, start, index, value, lower, lower, upper,
                std::vector<double>(num_row, -1.0),
                std::vector<double>(num_row, 1.0), 0.0);
    std::vector<uint8_t> basic(num_var, 0);
    std::fill(basic.begin() + num_col, basic.end(), 1);
    REQUIRE(kernel.cold(basic.data(), lower.data(), upper.data()));

    // A nonbasic variable enters at a pivot that is not small
    auto pivot = [&]() {
      const int var = below(num_var);
      if (kernel.pos[var] != kernel.Z) return;
      auto& column = kernel.aq;
      column.nz = 0;
      kernel.addTo(column, var, 1.0);
      kernel.ftran(column, kernel.densA);
      kernel.packSlacks(column, kernel.slackRows(column));
      std::vector<int> choice;
      for (int k = 0; k < column.nz; k++)
        if (std::fabs(column.at(k)) > 0.1) choice.push_back(k);
      if (choice.empty()) {
        column.clear();
        return;
      }
      const int k = choice[below(choice.size())];
      kernel.keep();  // solve() does that before it changes a basis
      kernel.basisChange(column.ix[k], var, 0.0, 0.0, column.at(k), 1.0, true);
    };

    nodelp::InverseRows rows;
    bool regular = true;
    for (int step = 0; step < 60 && regular; step++) {
      // Another basis: by pivots, by a new factor, or an earlier one again
      const int kind = below(8);
      if (kind == 0) {
        regular = kernel.refactorNow();
      } else if (kind == 1) {
        for (int var = 0; var < num_var; var++)
          basic[var] = kernel.pos[var] != kernel.Z;
        kernel.snapshot(basic.data());
      } else if (kind == 2 && !kernel.snaps.empty()) {
        const auto& wanted = kernel.snaps[below(kernel.snaps.size())]->stat;
        regular = kernel.restore(kernel.find(wanted.data()));
      } else {
        for (int k = below(kind == 3 ? num_row : 8); k >= 0 && regular; k--) {
          if (static_cast<int>(kernel.er.size()) == kernel.maxup)
            regular = kernel.refactorNow();
          if (regular) pivot();
        }
      }
      if (!regular || kernel.k0 == 0 || below(4) == 0) continue;

      std::vector<int> list;
      for (int var = 0; var < num_var; var++)
        if (kernel.pos[var] != kernel.Z && below(4)) list.push_back(var);
      std::shuffle(list.begin(), list.end(), random);
      // Costs that send some rows of the list down each path
      kernel.pivotCost =
          (kernel.streamCost * (kernel.SL.size() + kernel.SU.size()) +
           kernel.k0) /
          (kernel.k0 * std::max(kernel.densB, 1e-3) * (0.6 + 0.1 * below(9)));

      const double dens = kernel.densB;
      const int64_t clock = HighsWorkClock::read();
      std::vector<std::vector<std::pair<int, double>>> expected(list.size());
      for (size_t k = 0; k < list.size(); k++) {
        num_path[kernel.useStream(kernel.densB)]++;
        kernel.inverseRow(list[k], [&](int row, double v) {
          expected[k].emplace_back(row, v);
        });
      }
      const double expected_dens = kernel.densB;
      const int64_t expected_work = HighsWorkClock::read() - clock;

      kernel.densB = dens;
      rows.start(list);
      for (const auto& entries : expected) {
        size_t num = 0;
        bool same = true;
        rows.next(kernel).read([&](int row, double v) {
          same = same && num < entries.size() && entries[num].first == row &&
                 std::memcmp(&entries[num].second, &v, sizeof(v)) == 0;
          num++;
          return true;
        });
        REQUIRE((same && num == entries.size()));
      }
      REQUIRE(kernel.densB == expected_dens);
      REQUIRE(HighsWorkClock::read() - clock == 2 * expected_work);
    }
  }
  REQUIRE(std::min(num_path[0], num_path[1]) > 10000);
}

TEST_CASE("node-lp-sparse-right-hand-side-same-bits",
          "[highs_test_mip_solver]") {
  // A dense solve of the node LP kernel goes through L by nonzeros if its
  // right-hand side is sparse. The search path stays the same only if that
  // gives the bits of plain loops over all of L and U
  std::mt19937_64 random(1);
  auto below = [&](int n) { return static_cast<int>(random() % n); };
  bool few_values = false;
  auto value = [&]() {
    // Few values, so that terms cancel, or sizes from 1e-9 to 1, so that
    // products are tiny and still count
    const double sign = below(2) ? 1 : -1;
    if (few_values) return sign * (1 + below(2));
    return sign *
           std::ldexp(static_cast<double>(random() >> 11) + 1, -53 - below(30));
  };
  int num_sparse = 0;
  for (int trial = 0; trial < 500; trial++) {
    few_values = trial % 4 == 0;
    const int num_row =
        trial < 100 ? 1 + trial : 64 * (1 + below(4)) - below(3);
    const int num_joined = below(3);
    const int num_slack = 5;
    const int num_all = num_row + num_joined + num_slack;
    nodelp::HighsNodeLp kernel;
    kernel.load(0, num_all, {0}, {}, {}, {}, {}, {},
                std::vector<double>(num_all, 0.0),
                std::vector<double>(num_all, 0.0), 0.0);
    kernel.k0 = num_row;
    kernel.na = num_row + num_joined;
    const int one_in = 1 + below(num_row);
    kernel.ls.assign(1, 0);
    kernel.us.assign(1, 0);
    for (int t = 0; t < num_row; t++) {
      for (int i = t + 1; i < num_row; i++) {
        if (below(one_in) > 1) continue;
        kernel.li.push_back(i);
        kernel.lv.push_back(value());
        kernel.SL.push_back({i, t, kernel.lv.back()});
        nodelp::HighsNodeLp::setb(kernel.Lm.data(), t);
      }
      for (int i = 0; i < t; i++)
        if (below(one_in) <= 1) kernel.SU.push_back({i, t, value()});
      kernel.ls.push_back(static_cast<int>(kernel.SL.size()));
      kernel.us.push_back(static_cast<int>(kernel.SU.size()));
      kernel.uinv.push_back(std::ldexp(value(), below(30)));
    }
    for (int solve = 0; solve < 8; solve++) {
      nodelp::Vec& v = kernel.aq;
      const int num_entry = below(3) ? below(4) : below(num_row + 1);
      for (int k = 0; k < num_entry; k++) {
        const int p = below(8)   ? below(num_row)
                      : below(2) ? kernel.CAP + below(num_slack)
                                 : below(kernel.na);
        if (v.a[p] == 0) v.ix[v.nz++] = p;
        v.a[p] = value();
      }
      num_sparse += 16 * v.nz < static_cast<int>(kernel.SL.size());
      std::vector<double> expected = v.a;
      for (const auto& e : kernel.SL) expected[e.i] -= e.v * expected[e.t];
      for (size_t k = kernel.SU.size(); k-- > 0;)
        expected[kernel.SU[k].i] -= kernel.SU[k].v * expected[kernel.SU[k].t];
      for (int t = 0; t < num_row; t++) expected[t] *= kernel.uinv[t];
      std::vector<int> index;
      for (int p = 0; p < kernel.na; p++) {
        if (std::fabs(expected[p]) > nodelp::TINY)
          index.push_back(p);
        else
          expected[p] = 0;
      }
      double density = 1e9;  // the solve is dense
      kernel.ftran(v, density);
      REQUIRE(std::memcmp(v.a.data(), expected.data(),
                          expected.size() * sizeof(double)) == 0);
      REQUIRE(std::vector<int>(v.ix.begin(), v.ix.begin() + v.nz) == index);
      // Nothing is left behind for the next solve
      for (const uint64_t word : kernel.B) REQUIRE(word == 0);
      std::fill(v.a.begin(), v.a.end(), 0.0);
      v.nz = v.nk = 0;
    }
  }
  REQUIRE(num_sparse > 1000);
}

TEST_CASE("network-cut-dropped-term", "[highs_test_mip_solver]") {
  // a fixed-charge network of five node pairs a, b. a column x runs from b to a
  // with coefficient 1 at a and -0.9999999991 at b, and has a bound of 1e9.
  // summed over the pair it keeps 9e-10, which is worth 0.9 of the demand of 1.
  // the point with every x = 1e9, z = 999999999.1, f = 0.1, y = 1 and the rest
  // zero is exactly feasible at cost 50. a cut-set inequality that drops the
  // 9e-10 cuts it off: HiGHS then returned 30000
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/network-cut-dropped-term.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_rel_gap", 0);
  h.setOptionValue("mip_abs_gap", 0);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - 50) < 1e-3);
  h.resetThreadScheduler(true);
}

TEST_CASE("box-search-best-point", "[highs_test_mip_solver]") {
  // Knapsacks with 12 columns, small enough to try every point. The boxes fix
  // the first columns at a point that is not the best one
  const HighsInt num_col = 12;
  const HighsInt num_row = 3;
  std::mt19937 random(1);
  const auto draw = [&](HighsInt from, HighsInt to) {
    return from + static_cast<HighsInt>(random() % (to - from + 1));
  };
  HighsInt num_better = 0;
  for (HighsInt k = 0; k < 60; k++) {
    HighsLp lp;
    lp.num_col_ = num_col;
    lp.num_row_ = num_row;
    lp.col_lower_.assign(num_col, 0);
    lp.col_upper_.assign(num_col, 1);
    lp.integrality_.assign(num_col, HighsVarType::kInteger);
    lp.row_lower_.assign(num_row, -kHighsInf);
    lp.row_upper_.assign(num_row, 0);
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    for (HighsInt i = 0; i < num_col; i++) {
      // Costs close to the mean weight, so that bounds are weak
      double cost = -draw(1, 9);
      for (HighsInt r = 0; r < num_row; r++) {
        const HighsInt weight = draw(10, 99);
        lp.a_matrix_.index_.push_back(r);
        lp.a_matrix_.value_.push_back(weight);
        lp.row_upper_[r] += 0.4 * weight;
        cost -= std::floor(weight / 3.0);
      }
      lp.col_cost_.push_back(cost);
      lp.a_matrix_.start_.push_back(
          static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    }
    lp.setMatrixDimensions();
    const auto value = [&](HighsInt set) {
      double objective = 0;
      std::vector<double> activity(num_row, 0);
      for (HighsInt i = 0; i < num_col; i++) {
        if (!(set >> i & 1)) continue;
        objective += lp.col_cost_[i];
        for (HighsInt r = 0; r < num_row; r++)
          activity[r] += lp.a_matrix_.value_[i * num_row + r];
      }
      for (HighsInt r = 0; r < num_row; r++)
        if (activity[r] > lp.row_upper_[r]) return kHighsInf;
      return objective;
    };
    // The point takes the columns in turn while they fit
    HighsInt point = 0;
    for (HighsInt i = 0; i < num_col; i++)
      if (value(point | 1 << i) < kHighsInf) point |= 1 << i;
    const HighsInt num_fixed = draw(0, 6);
    const HighsInt fixed = (1 << num_fixed) - 1;
    double best = value(point);
    for (HighsInt set = 0; set < 1 << num_col; set++)
      if ((set & fixed) == (point & fixed)) best = std::min(best, value(set));
    num_better += best < value(point);

    const HighsBoxModel model(lp, HighsBasis(), 1e-6);
    HighsBranchingCosts costs;
    costs.up.assign(num_col, 1);
    costs.down.assign(num_col, 1);
    costs.numUp.assign(num_col, 0);
    costs.numDown.assign(num_col, 0);
    for (const bool pauses : {false, true}) {
      double found = value(point);
      HighsBox box(model);
      bool open = box.reset(lp.col_lower_, lp.col_upper_, found - 0.5);
      for (HighsInt i = 0; i < num_fixed; i++)
        open = open && box.fix(i, point >> i & 1);
      if (open) {
        HighsBoxSearch search(1e-6);
        std::vector<HighsInt> cols;
        box.extract(search.model().lp, search.model().basis, cols);
        if (cols.empty()) {
          // Propagation has left one point
          found = search.model().lp.offset_;
        } else {
          search.start(cols, costs, found - 0.5);
          HighsInt num_asked = 0;
          HighsBoxSearch::Status status;
          do {
            status = search.advance(
                [&]() { return pauses && ++num_asked % 2 == 1; },
                [&](const std::vector<double>&, double objective) {
                  found = objective;
                  return objective - 0.5;
                });
          } while (status == HighsBoxSearch::Status::kPaused);
          REQUIRE(status == HighsBoxSearch::Status::kFinished);
        }
      }
      REQUIRE(std::fabs(found - best) < 1e-6);
    }
  }
  REQUIRE(num_better > 20);
}

TEST_CASE("box-search-reduced-cost", "[highs_test_mip_solver]") {
  // Twice min -4 x + y with 2 x - 0.125 y <= 1, x binary and y up to 8, and
  // twelve binaries that cost -1 each and of which two can be 1.
  // The LP has both x = 0.5 and costs -6, and each y is 0 with a reduced cost
  // of 0.75. The best point has both x = 0 and costs -2. Below a limit of -1.5
  // the reduced costs keep each y at 6 or less, so each x has to be 0 and
  // nothing is left to branch on. A limit of 5.5 lets y reach 8, and the search
  // has to branch
  const HighsInt num_col = 16;
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = 3;
  lp.col_cost_.assign(num_col, -1);
  lp.col_lower_.assign(num_col, 0);
  lp.col_upper_.assign(num_col, 1);
  lp.integrality_.assign(num_col, HighsVarType::kInteger);
  lp.row_lower_.assign(3, -kHighsInf);
  lp.row_upper_ = {1, 1, 2};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_.resize(num_col + 1);
  std::iota(lp.a_matrix_.start_.begin(), lp.a_matrix_.start_.end(), 0);
  lp.a_matrix_.index_.assign(num_col, 2);
  lp.a_matrix_.value_.assign(num_col, 1);
  for (const HighsInt row : {0, 1}) {
    const HighsInt x = 2 * row;
    const HighsInt y = x + 1;
    lp.col_cost_[x] = -4;
    lp.col_cost_[y] = 1;
    lp.col_upper_[y] = 8;
    lp.a_matrix_.index_[x] = lp.a_matrix_.index_[y] = row;
    lp.a_matrix_.value_[x] = 2;
    lp.a_matrix_.value_[y] = -0.125;
  }
  lp.setMatrixDimensions();
  std::vector<HighsInt> cols(num_col);
  std::iota(cols.begin(), cols.end(), 0);
  HighsBranchingCosts costs;
  costs.up.assign(num_col, 1);
  costs.down.assign(num_col, 1);
  costs.numUp.assign(num_col, 0);
  costs.numDown.assign(num_col, 0);
  for (const bool tightens : {true, false}) {
    HighsBoxSearch search(1e-6);
    search.model().lp = lp;
    search.start(cols, costs, tightens ? -1.5 : 5.5);
    double best = kHighsInf;
    // The search asks before every LP: one, and one more in the tighter box
    HighsInt num_lps = 0;
    const HighsBoxSearch::Status status = search.advance(
        [&]() {
          ++num_lps;
          return false;
        },
        [&](const std::vector<double>&, double objective) {
          best = objective;
          return objective - 0.5;
        });
    REQUIRE(status == HighsBoxSearch::Status::kFinished);
    REQUIRE(std::fabs(best + 2) < 1e-6);
    REQUIRE((num_lps == 2) == tightens);
  }
}

TEST_CASE("mip-lanes", "[highs_test_mip_solver]") {
  // A knapsack model whose tree has rounds with threads to spare
  const HighsInt num_col = 35;
  const HighsInt num_row = 5;
  std::mt19937 random(1);
  std::vector<HighsInt> index(num_col);
  for (HighsInt i = 0; i < num_col; i++) index[i] = i;
  std::vector<double> cost(num_col, 0);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("threads", 4);
  h.setOptionValue("parallel", kHighsOnString);
  h.setOptionValue("mip_rel_gap", 0.0);
  h.setOptionValue("mip_abs_gap", 0.0);
  for (HighsInt i = 0; i < num_col; i++) {
    h.addVar(0, 1);
    h.changeColIntegrality(i, HighsVarType::kInteger);
  }
  for (HighsInt r = 0; r < num_row; r++) {
    std::vector<double> weight;
    double sum = 0;
    for (HighsInt i = 0; i < num_col; i++) {
      weight.push_back(1 + random() % 1000);
      sum += weight.back();
      cost[i] -= weight.back() / num_row;
    }
    h.addRow(-kHighsInf, std::floor(sum / 2), num_col, index.data(),
             weight.data());
  }
  for (HighsInt i = 0; i < num_col; i++)
    h.changeColCost(i, std::floor(cost[i] - random() % 500));

  SECTION("runs repeat, and lanes don't change the optimum") {
    double objective[2][2];
    int64_t nodes[2][2];
    HighsInt iterations[2][2];
    for (const bool lanes : {false, true}) {
      h.setOptionValue("mip_heuristic_run_lanes", lanes);
      for (HighsInt run = 0; run < 2; run++) {
        h.clearSolver();
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        objective[lanes][run] = h.getInfo().objective_function_value;
        nodes[lanes][run] = h.getInfo().mip_node_count;
        iterations[lanes][run] = h.getInfo().simplex_iteration_count;
      }
      REQUIRE(nodes[lanes][0] == nodes[lanes][1]);
      REQUIRE(iterations[lanes][0] == iterations[lanes][1]);
      REQUIRE(objective[lanes][0] == objective[lanes][1]);
    }
    REQUIRE(std::fabs(objective[0][0] - objective[1][0]) < 1e-6);
  }

  SECTION("a callback that throws ends the solve with an error") {
    // Lanes use what the round owns, so it can't unwind before they end
    HighsInt num_call = 0, throw_at = 0;
    h.setCallback(
        [&](int, const std::string&, const HighsCallbackOutput*,
            HighsCallbackInput*, void*) {
          if (++num_call == throw_at) throw std::runtime_error("test");
        },
        nullptr);
    h.startCallback(kCallbackMipInterrupt);
    REQUIRE(h.run() == HighsStatus::kOk);
    const HighsInt num_all = num_call;
    REQUIRE(num_all > 20);
    for (HighsInt part = 1; part < 10; part++) {
      num_call = 0;
      throw_at = part * num_all / 10;
      h.clearSolver();
      REQUIRE(h.run() == HighsStatus::kError);
      REQUIRE(num_call >= throw_at);
    }
    h.stopCallback(kCallbackMipInterrupt);
  }
  h.resetThreadScheduler(true);
}

namespace {

// Counts what it is asked, and refuses or changes what one hook decides
class OneHookPolicy : public HighsSearchPolicy {
 public:
  enum Hook {
    kRootCutRound,
    kRootRestart,
    kNodeCuts,
    kNodeCutRound,
    kHeuristics,
    kSubMipAdded,
    kSubMipRefused,
    kMinReliable,
    kNumHooks
  };
  explicit OneHookPolicy(HighsInt hook) : hook_(hook) {
    for (std::atomic<HighsInt>& num : asked) num = 0;
  }
  // The search stays repeatable, since no answer depends on these
  mutable std::atomic<HighsInt> asked[kNumHooks];

  bool rootCutRound(const View&, HighsInt) const override {
    return !changes(kRootCutRound);
  }
  bool rootRestart(const View&, double) const override {
    return !changes(kRootRestart);
  }
  bool nodeCuts(const View&, HighsInt) const override {
    return !changes(kNodeCuts);
  }
  bool nodeCutRound(const View&, HighsInt) const override {
    return !changes(kNodeCutRound);
  }
  bool heuristics(const View&, bool allowed) const override {
    return changes(kHeuristics) ? !allowed : allowed;
  }
  // Counts a sub-MIP that the search wouldn't start as asked at the first of
  // its two entries, and one that it would start at the second
  bool subMip(const View&, double, bool allowed) const override {
    return changes(allowed ? kSubMipRefused : kSubMipAdded) ? !allowed
                                                            : allowed;
  }
  HighsInt minReliable(const View&, HighsInt num) const override {
    return changes(kMinReliable) ? 1 : num;
  }

 private:
  bool changes(Hook hook) const {
    ++asked[hook];
    return hook == hook_;
  }
  const HighsInt hook_;
};

// Decides at random, by a hash of all that it sees. So the search repeats only
// if nothing of that depends on timing
class HashPolicy : public HighsSearchPolicy {
 public:
  bool rootCutRound(const View& view, HighsInt num_rounds) const override {
    return hash(view, 1, num_rounds) % 8 != 0;
  }
  bool rootRestart(const View& view, double) const override {
    return hash(view, 2, 0) % 2 != 0;
  }
  bool nodeCuts(const View& view, HighsInt depth) const override {
    return hash(view, 3, depth) % 2 != 0;
  }
  bool nodeCutRound(const View& view, HighsInt num_rounds) const override {
    return hash(view, 4, num_rounds) % 2 != 0;
  }
  bool heuristics(const View& view, bool allowed) const override {
    return hash(view, 5, allowed) % 2 != 0;
  }
  bool subMip(const View& view, double, bool allowed) const override {
    return hash(view, 7, allowed) % 2 != 0;
  }
  HighsInt minReliable(const View& view, HighsInt num) const override {
    return static_cast<HighsInt>(hash(view, 6, num) % 100) - 10;
  }

 private:
  static uint64_t hash(const View& view, uint64_t hook, int64_t argument) {
    uint64_t h = hook;
    const auto add = [&](double value) {
      uint64_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      h = (h ^ bits) * 0x9e3779b97f4a7c15u;
      h ^= h >> 32;
    };
    const HighsSearchTelemetry& state = view.state;
    add(argument);
    add(view.submip_level);
    for (const HighsPayoffs* payoffs : {&state.payoffs, &view.own})
      for (const HighsPayoff& part : payoffs->parts)
        for (const double value :
             {double(part.calls), double(part.paid), double(part.streak),
              double(part.lp_iterations), double(part.work), part.gain})
          add(value);
    for (const HighsSearchTelemetry::Bound* bound :
         {&state.lower, &state.upper})
      for (const double value :
           {bound->value, double(bound->num_gains), double(bound->last_gain)})
        add(value);
    for (const int64_t value :
         {state.num_nodes, state.lp_iterations, state.sb_lp_iterations,
          state.path, state.num_rounds, state.work_in_rounds,
          state.wait_in_rounds})
      add(value);
    add(state.root_passes.size());
    return h;
  }
};

struct PolicyRun {
  HighsModelStatus status;
  double objective;
  int64_t nodes;
  int64_t lp_iterations;
  HighsSearchTelemetry telemetry;
};

PolicyRun solveWithPolicy(const std::string& model, HighsInt threads,
                          const HighsSearchPolicy* policy) {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.readModel(std::string(HIGHS_DIR) + "/check/instances/" + model +
                          ".mps") == HighsStatus::kOk);
  highs.setOptionValue("threads", threads);
  highs.setOptionValue("mip_rel_gap", 0.0);
  highs.setOptionValue("mip_abs_gap", 0.0);
  HighsOptions options = highs.getOptions();
  Highs::resetGlobalScheduler(true);
  highs::parallel::initialize_scheduler(threads);
  HighsCallback callback(&highs);
  HighsSolution solution;
  HighsMipSolver solver(callback, options, highs.getLp(), solution);
  HighsProfiling profiling;
  profiling.initialize(solver.timer_, false);
  solver.setProfiling(&profiling);
  solver.search_policy = policy;
  solver.run();
  return {solver.modelstatus_, solver.solution_objective_, solver.node_count_,
          solver.total_lp_iterations_, solver.mipdata_->telemetry};
}

}  // namespace

TEST_CASE("mip-search-policy", "[highs_test_mip_solver]") {
  using Hook = OneHookPolicy::Hook;
  // The model restarts its root, and its search asks at every hook, but never
  // whether to add a sub-MIP
  const std::string model = "lseu";
  const double optimum = 1120;

  SECTION("a policy that changes nothing leaves the path alone") {
    for (const HighsInt threads : {1, 8}) {
      const PolicyRun none = solveWithPolicy(model, threads, nullptr);
      const HighsSearchPolicy nothing;
      const PolicyRun same = solveWithPolicy(model, threads, &nothing);
      REQUIRE(same.nodes == none.nodes);
      REQUIRE(same.lp_iterations == none.lp_iterations);
      REQUIRE(same.objective == none.objective);
    }
  }

  SECTION("each hook changes the search and not the optimum") {
    const PolicyRun none = solveWithPolicy(model, 8, nullptr);
    const PolicyRun noneOfOther = solveWithPolicy("dcmulti", 8, nullptr);
    for (HighsInt hook = 0; hook != Hook::kNumHooks; ++hook) {
      const bool other = hook == Hook::kSubMipAdded;
      const OneHookPolicy policy(hook);
      const PolicyRun run =
          solveWithPolicy(other ? "dcmulti" : model, 8, &policy);
      REQUIRE(policy.asked[hook] > 0);
      REQUIRE(run.lp_iterations != (other ? noneOfOther : none).lp_iterations);
      REQUIRE(run.status == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(run.objective - (other ? 188182 : optimum)) < 1e-6);
      using Payoffs = HighsPayoffs;
      if (hook == Hook::kRootRestart)
        REQUIRE(run.telemetry.root_passes.size() == 1);
      if (hook == Hook::kNodeCuts) {
        REQUIRE(run.telemetry.payoffs[Payoffs::kNodeCuts].calls == 0);
        REQUIRE(run.telemetry.payoffs[Payoffs::kPlungeAfterCuts].calls == 0);
        REQUIRE(run.telemetry.payoffs[Payoffs::kPlungeWithoutCuts].calls > 0);
      }
    }
  }

  SECTION("what a policy sees repeats, whatever the threads do") {
    const HashPolicy policy;
    const PolicyRun first = solveWithPolicy(model, 8, &policy);
    const PolicyRun second = solveWithPolicy(model, 8, &policy);
    REQUIRE(first.status == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(first.objective - optimum) < 1e-6);
    REQUIRE(first.nodes == second.nodes);
    REQUIRE(first.lp_iterations == second.lp_iterations);
    REQUIRE(first.telemetry.num_rounds > 1);
    REQUIRE(first.telemetry.path == second.telemetry.path);
    REQUIRE(first.telemetry.wait_in_rounds == second.telemetry.wait_in_rounds);
  }
  Highs::resetGlobalScheduler(true);
}

TEST_CASE("mip-search-policy-bounds", "[highs_test_mip_solver]") {
  struct Policy : HighsSearchPolicy {
    HighsInt observations = 0;
    bool heuristics(const View&, bool) const override { return true; }
    bool subMip(const View&, double, bool) const override { return true; }
    HighsInt minReliable(const View&, HighsInt) const override {
      return observations;
    }
  } policy;
  const HighsSearchTelemetry state;
  const HighsPayoffs own;
  // Where the search would not run heuristics, a policy can't have sub-MIPs
  // that launch each other without end
  for (HighsInt level = 0; level != 6; ++level) {
    const HighsSearchView view{state, own, level};
    REQUIRE(policy.heuristicsWithinBounds(view, true));
    REQUIRE(policy.heuristicsWithinBounds(view, false) == (level < 3));
    REQUIRE(policy.subMipWithinBounds(view, 0.6, true));
    REQUIRE(policy.subMipWithinBounds(view, 0.6, false) == (level < 3));
  }
  const HighsSearchView view{state, own, 0};
  const auto within = [&](HighsInt asked, HighsInt search) {
    policy.observations = asked;
    return policy.minReliableWithinBounds(view, search);
  };
  REQUIRE(within(-5, 8) == 1);
  REQUIRE(within(20, 8) == 20);
  REQUIRE(within(1000, 8) == 64);
  // An option can set more, and then the search's own number is no change
  REQUIRE(within(100, 100) == 100);
  REQUIRE(within(1000, 100) == 100);
}

TEST_CASE("mip-search-payoffs", "[highs_test_mip_solver]") {
  // The state after a round is as if the calls of its workers had come one
  // after the other, in the order of the workers
  HighsPayoffs state, first, second, serial;
  const auto part = HighsPayoffs::kSubMips;
  const auto call = [&](HighsPayoffs& worker, bool pays, double gain) {
    worker[part].add(pays, gain, 10, 100);
    serial[part].add(pays, gain, 10, 100);
  };
  const auto same = [&]() {
    REQUIRE(state[part].calls == serial[part].calls);
    REQUIRE(state[part].paid == serial[part].paid);
    REQUIRE(state[part].streak == serial[part].streak);
    REQUIRE(state[part].lp_iterations == serial[part].lp_iterations);
    REQUIRE(state[part].work == serial[part].work);
    REQUIRE(state[part].gain == serial[part].gain);
  };
  call(first, true, 2.0);
  call(first, false, 0.0);
  call(second, false, 0.0);
  call(second, false, 0.0);
  state.take(first);
  state.take(second);
  same();
  REQUIRE(state[part].streak == 3);
  // What was taken doesn't count again
  state.take(second);
  same();
  call(first, false, 0.0);
  call(second, true, 1.0);
  call(second, false, 0.0);
  state.take(first);
  state.take(second);
  same();
  REQUIRE(state[part].streak == 1);
}


TEST_CASE("mip-presolve-time-limit", "[highs_test_mip_solver]") {
  // The limit is reached in presolve, so the search must not be set up, which
  // takes long for a large model
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("time_limit", 0.0);
  const double inf = highs.getInfinity();
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {10, 10};
  lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};

  SECTION("setup would find that the model is infeasible") {
    // x - y >= 5 and 2x - 3y <= -9: no row shows it alone, propagation does
    lp.a_matrix_.value_ = {1, -1, 2, -3};
    lp.row_lower_ = {5, -inf};
    lp.row_upper_ = {inf, -9};
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kTimeLimit);
    highs.setOptionValue("time_limit", inf);
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
  }

  SECTION("a start solution is kept") {
    lp.offset_ = 7;
    lp.a_matrix_.value_ = {1, 1, 1, -1};
    lp.row_lower_ = {3, -inf};
    lp.row_upper_ = {inf, 4};
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    HighsSolution start;
    start.col_value = {4, 1};
    REQUIRE(highs.setSolution(start) == HighsStatus::kOk);
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kTimeLimit);
    REQUIRE(highs.getInfo().primal_solution_status == kSolutionStatusFeasible);
    REQUIRE(highs.getInfo().objective_function_value == 12);
    REQUIRE(highs.getSolution().col_value == start.col_value);
  }
  highs.resetThreadScheduler(true);
}

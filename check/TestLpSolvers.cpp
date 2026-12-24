#include <chrono>
#include <fstream>
#include <thread>

#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"
#include "lp_data/HighsSolution.h"

const bool dev_run = false;

void testDualObjective(const std::string model) {
  HighsStatus return_status;

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  highs.readModel(model_file);
  return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);
  double dual_objective;
  return_status = highs.getDualObjectiveValue(dual_objective);
  REQUIRE(return_status == HighsStatus::kOk);
  double primal_objective = highs.getInfo().objective_function_value;
  double relative_primal_dual_gap =
      std::fabs(primal_objective - dual_objective) /
      std::max(1.0, std::fabs(primal_objective));
  REQUIRE(relative_primal_dual_gap < 1e-12);

  highs.resetThreadScheduler(true);
}

TEST_CASE("mip-with-lp-solver", "[highs_lp_solver]") {
  // When solving the relaxation of a MIP. Exposed #1406
  HighsStatus status;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/small_mip.mps";
  status = highs.readModel(filename);
  REQUIRE(status == HighsStatus::kOk);
  highs.setOptionValue("solver", kIpmString);
  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-objective-upper-bound", "[highs_lp_solver]") {
  std::string filename;
  HighsStatus status;
  HighsModelStatus model_status;
  bool bool_status;
  const double min_objective_function_value = -11.6389290663705;
  const double max_objective_function_value = 111.650960689315;
  const double smaller_min_objective_bound = -110.0;
  const double larger_min_objective_bound = -45.876;
  const double use_max_objective_bound = 150.0;
  double save_objective_bound;
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  const HighsInfo& info = highs.getInfo();

  //  status = highs.setOptionValue("log_dev_level",
  //  kHighsLogDevLevelVerbose);
  //  highs.setOptionValue("log_dev_level", 3);
  //  highs.setOptionValue("highs_analysis_level", 4);

  double error;
  filename = std::string(HIGHS_DIR) + "/check/instances/e226.mps";
  status = highs.readModel(filename);
  REQUIRE(status == HighsStatus::kOk);

  auto testHeader = [&](const std::string& text,
                        const double* objective_bound = nullptr) {
    std::string line =
        objective_bound
            ? highsFormatToString("%s %11.4g", text.c_str(), *objective_bound)
            : text;
    if (dev_run) highsPrintStringAsHeading(line);
  };

  // Solve vanilla
  testHeader("Solving vanilla LP");
  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kOptimal);

  error = fabs((info.objective_function_value - min_objective_function_value) /
               min_objective_function_value);
  if (dev_run) printf("\nOptimal objective value error = %g\n", error);
  REQUIRE(error < 1e-14);

  // Set dual objective value upper bound after saving the default value
  status = highs.getOptionValue("objective_bound", save_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  status = highs.setOptionValue("objective_bound", larger_min_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  // Solve again
  testHeader(
      "Solving LP with presolve, and larger dual objective value upper bound "
      "of ",
      &larger_min_objective_bound);
  status = highs.setBasis();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  // Switch off presolve
  status = highs.setOptionValue("presolve", "off");
  REQUIRE(status == HighsStatus::kOk);

  // Solve again
  // This larger dual objective value upper bound is satisfied during phase 2
  testHeader(
      "Solving LP without presolve, and larger dual objective value upper "
      "bound of ",
      &larger_min_objective_bound);
  status = highs.clearSolver();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kObjectiveBound);

  // Solve again
  // This smaller dual objective value upper bound is satisfied at the start of
  // phase 2
  testHeader(
      "Solving LP without presolve, and smaller dual objective value upper "
      "bound of ",
      &smaller_min_objective_bound);
  status = highs.setOptionValue("objective_bound", smaller_min_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  status = highs.setBasis();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kObjectiveBound);

  // Solve as maximization and ensure that the dual objective value upper bound
  // is used
  bool_status =
      highs.changeObjectiveSense(ObjSense::kMaximize) == HighsStatus::kOk;
  REQUIRE(bool_status);

  status = highs.setOptionValue("objective_bound", use_max_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  // Solve again
  testHeader(
      "Solving LP as maximization without presolve, and dual objective value "
      "upper bound of ",
      &use_max_objective_bound);
  status = highs.setBasis();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kObjectiveBound);

  highs.resetThreadScheduler(true);
}

TEST_CASE("blending-lp-ipm", "[highs_lp_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {-8, -10};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {80, 120};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 2, 4};
  highs.passModel(lp);
  highs.setOptionValue("solver", kIpmString);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.run();
  HighsInfo info = highs.getInfo();
  if (dev_run) {
    printf("Num primal infeasibilities = %d\n",
           int(info.num_primal_infeasibilities));
    printf("Max primal infeasibility   = %g\n", info.max_primal_infeasibility);
    printf("Sum primal infeasibilities = %g\n",
           info.sum_primal_infeasibilities);
    printf("Num   dual infeasibilities = %d\n",
           int(info.num_dual_infeasibilities));
    printf("Max   dual infeasibility   = %g\n", info.max_dual_infeasibility);
    printf("Sum   dual infeasibilities = %g\n", info.sum_dual_infeasibilities);
  }
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-objective-max", "[highs_lp_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMaximize;
  lp.offset_ = 10;
  lp.col_cost_ = {8, 10};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {80, 120};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 2, 4};
  highs.passModel(lp);
  highs.run();
  double dual_objective;
  HighsStatus return_status = highs.getDualObjectiveValue(dual_objective);
  REQUIRE(return_status == HighsStatus::kOk);
  double primal_objective = highs.getInfo().objective_function_value;
  double relative_primal_dual_gap =
      std::fabs(primal_objective - dual_objective) /
      std::max(1.0, std::fabs(primal_objective));
  REQUIRE(relative_primal_dual_gap < 1e-12);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-objective", "[highs_lp_solver]") {
  testDualObjective("avgas");
  testDualObjective("adlittle");
  testDualObjective("etamacro");
  testDualObjective("stair");
}

void testStandardForm(const HighsLp& lp) {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsInt sense = HighsInt(lp.sense_);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  //  highs.writeSolution("", kSolutionStylePretty);
  double required_objective_function_value =
      highs.getInfo().objective_function_value;

  HighsInt num_col;
  HighsInt num_row;
  HighsInt num_nz;
  double offset;
  REQUIRE(highs.getStandardFormLp(num_col, num_row, num_nz, offset) ==
          HighsStatus::kOk);

  std::vector<double> cost(num_col);
  std::vector<double> rhs(num_row);
  std::vector<HighsInt> start(num_col + 1);
  std::vector<HighsInt> index(num_nz);
  std::vector<double> value(num_nz);
  REQUIRE(highs.getStandardFormLp(num_col, num_row, num_nz, offset, cost.data(),
                                  rhs.data(), start.data(), index.data(),
                                  value.data()) == HighsStatus::kOk);

  HighsLp standard_form_lp;
  standard_form_lp.num_col_ = num_col;
  standard_form_lp.num_row_ = num_row;
  standard_form_lp.offset_ = offset;
  standard_form_lp.col_cost_ = cost;
  standard_form_lp.col_lower_.assign(num_col, 0);
  standard_form_lp.col_upper_.assign(num_col, kHighsInf);
  standard_form_lp.row_lower_ = rhs;
  standard_form_lp.row_upper_ = rhs;
  standard_form_lp.a_matrix_.start_ = start;
  standard_form_lp.a_matrix_.index_ = index;
  standard_form_lp.a_matrix_.value_ = value;
  REQUIRE(highs.passModel(standard_form_lp) == HighsStatus::kOk);
  // highs.writeModel("");
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  highs.writeSolution("", kSolutionStylePretty);
  double objective_function_value =
      sense * highs.getInfo().objective_function_value;
  double objective_difference =
      std::fabs(objective_function_value - required_objective_function_value) /
      std::max(1.0, std::fabs(required_objective_function_value));
  REQUIRE(objective_difference < 1e-10);
  const bool look_at_presolved_lp = false;
  if (look_at_presolved_lp) {
    // Strange that presolve doesn't convert the constraints
    //
    // Ax-s = b; s >= 0 into Ax >= b
    REQUIRE(highs.passModel(standard_form_lp) == HighsStatus::kOk);
    REQUIRE(highs.presolve() == HighsStatus::kOk);
    HighsLp presolved_lp = highs.getPresolvedLp();
    REQUIRE(highs.passModel(presolved_lp) == HighsStatus::kOk);
    highs.writeModel("");
  }

  highs.resetThreadScheduler(true);
}

void testStandardFormModel(const std::string model) {
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  ;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(model_file);
  HighsLp lp = highs.getLp();
  testStandardForm(lp);

  highs.resetThreadScheduler(true);
}

TEST_CASE("standard-form-mps", "[highs_lp_solver]") {
  testStandardFormModel("avgas");
  testStandardFormModel("afiro");
}

TEST_CASE("standard-form-lp", "[highs_lp_solver]") {
  HighsLp lp;
  lp.offset_ = -0.5;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 1, 1, -1};
  lp.col_lower_ = {1, -kHighsInf, -kHighsInf, -1};
  lp.col_upper_ = {kHighsInf, kHighsInf, 2, 3};
  lp.row_lower_ = {0, 1, -kHighsInf};
  lp.row_upper_ = {4, kHighsInf, 4};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 1, 2, 0, 2};
  lp.a_matrix_.value_ = {1, 1, 1, 1, 1, 1, 1, 1};

  testStandardForm(lp);
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);

  std::vector<HighsInt> index;
  std::vector<double> value;
  // Add a fixed column and a fixed row, and maximize
  highs.passModel(lp);
  index = {0, 1, 2};
  value = {-1, 1, -1};
  REQUIRE(highs.addCol(-2.0, 1.0, 1.0, 3, index.data(), value.data()) ==
          HighsStatus::kOk);
  index = {0, 1, 2, 3};
  value = {-2, -1, 1, 3};
  REQUIRE(highs.addRow(1.0, 1.0, 4, index.data(), value.data()) ==
          HighsStatus::kOk);
  REQUIRE(highs.changeObjectiveSense(ObjSense::kMaximize) == HighsStatus::kOk);
  if (dev_run)
    printf(
        "\nNow test by adding a fixed column and a fixed row, and "
        "maximizing\n");
  testStandardForm(highs.getLp());

  highs.resetThreadScheduler(true);
}

TEST_CASE("standard-form-empty-lp", "[highs_lp_solver]") {
  // Exposed that standard_form_valid_ was not initialised if a model
  // had not been loaded - ie empty or built
  Highs h;
  h.setOptionValue("output_flag", dev_run);

  HighsInt num_col;
  HighsInt num_row;
  HighsInt num_nz;
  double offset;
  REQUIRE(h.getStandardFormLp(num_col, num_row, num_nz, offset) ==
          HighsStatus::kOk);
  REQUIRE(num_col == 0);
  REQUIRE(num_row == 0);
  REQUIRE(num_nz == 0);
}

TEST_CASE("simplex-stats", "[highs_lp_solver]") {
  Highs h;
  const HighsSimplexStats& simplex_stats = h.getSimplexStats();
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(simplex_stats.valid);
  REQUIRE(simplex_stats.iteration_count == 0);
  REQUIRE(simplex_stats.num_invert == 1);
  REQUIRE(simplex_stats.last_invert_num_el > 0);
  REQUIRE(simplex_stats.last_factored_basis_num_el > 0);
  REQUIRE(simplex_stats.col_aq_density == 0);
  REQUIRE(simplex_stats.row_ep_density == 0);
  REQUIRE(simplex_stats.row_ap_density == 0);
  REQUIRE(simplex_stats.row_DSE_density == 0);
  if (dev_run) h.reportSimplexStats(stdout);

  h.clearSolver();
  h.setOptionValue("presolve", kHighsOffString);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(simplex_stats.valid);
  REQUIRE(simplex_stats.iteration_count > 0);
  REQUIRE(simplex_stats.num_invert > 0);
  REQUIRE(simplex_stats.last_invert_num_el > 0);
  REQUIRE(simplex_stats.last_factored_basis_num_el > 0);
  REQUIRE(simplex_stats.col_aq_density > 0);
  REQUIRE(simplex_stats.row_ep_density > 0);
  REQUIRE(simplex_stats.row_ap_density > 0);
  REQUIRE(simplex_stats.row_DSE_density > 0);
  if (dev_run) h.reportSimplexStats(stdout);

  h.resetThreadScheduler(true);
}

TEST_CASE("use_warm_start", "[highs_lp_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  h.run();
  HighsInt required_iteration_count = h.getInfo().simplex_iteration_count;
  h.setOptionValue("use_warm_start", false);
  h.run();
  HighsInt iteration_count = h.getInfo().simplex_iteration_count;
  REQUIRE(iteration_count == required_iteration_count);

  h.resetThreadScheduler(true);
}

bool fileExists(const std::string& file_name) {
  std::ifstream infile(file_name);
  return static_cast<bool>(infile.good());
}

TEST_CASE("highs-files-lp", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string write_solution_file = test_name + ".sol";
  const std::string write_basis_file = test_name + ".bas";
  const std::string write_model_file = test_name + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  h.setOptionValue("solution_file", write_solution_file);
  h.setOptionValue("write_basis_file", write_basis_file);
  h.setOptionValue("write_model_file", write_model_file);

  h.run();

  REQUIRE(fileExists(write_model_file));
  REQUIRE(fileExists(write_solution_file));
  REQUIRE(fileExists(write_basis_file));

  h.setOptionValue("solution_file", "");
  h.setOptionValue("write_basis_file", "");
  h.setOptionValue("write_model_file", "");

  h.setOptionValue("read_basis_file", write_basis_file);

  REQUIRE(h.readModel(write_model_file) == HighsStatus::kOk);

  h.run();

  REQUIRE(h.getInfo().simplex_iteration_count == 0);

  std::remove(write_model_file.c_str());
  std::remove(write_solution_file.c_str());
  std::remove(write_basis_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("highs-files-mip", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string write_solution_file = test_name + ".sol";
  const std::string write_basis_file = test_name + ".bas";
  const std::string write_model_file = test_name + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/flugpl.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  h.setOptionValue("solution_file", write_solution_file);
  h.setOptionValue("write_model_file", write_model_file);

  h.run();

  REQUIRE(fileExists(write_model_file));
  REQUIRE(fileExists(write_solution_file));

  h.setOptionValue("solution_file", "");
  h.setOptionValue("write_model_file", "");

  REQUIRE(h.readModel(write_model_file) == HighsStatus::kOk);
  h.setOptionValue("read_solution_file", write_solution_file);
  HighsStatus run_status = h.run();

  REQUIRE(run_status == HighsStatus::kOk);

  std::remove(write_model_file.c_str());
  std::remove(write_solution_file.c_str());

  h.resetThreadScheduler(true);
}

/*
TEST_CASE("highs-debug-level", "[highs_lp_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";

  h.readModel(model_file);
  h.setOptionValue("solver", kIpmString);
  h.setOptionValue("highs_debug_level",  1);
  h.run();
  h.setOptionValue("highs_debug_level",  2);
  h.run();
  h.setOptionValue("highs_debug_level",  3);
  h.run();
  h.resetThreadScheduler(true);
}
*/
TEST_CASE("solver-string", "[highs_lp_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue(kSolverString, "fred") == HighsStatus::kError);
  REQUIRE(h.setOptionValue(kSolverString, kHighsChooseString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kSolverString, kSimplexString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kSolverString, kIpmString) == HighsStatus::kOk);

#ifdef HIPO
  REQUIRE(h.setOptionValue(kSolverString, kHipoString) == HighsStatus::kOk);
#else
  REQUIRE(h.setOptionValue(kSolverString, kHipoString) == HighsStatus::kError);
#endif
  REQUIRE(h.setOptionValue(kSolverString, kIpxString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kSolverString, kPdlpString) == HighsStatus::kOk);
}

TEST_CASE("choose-lp-solver", "[highs_lp_solver]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(h.setOptionValue(kSolverString, kPdlpString) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getInfo().pdlp_iteration_count > 0);

  REQUIRE(h.setOptionValue(kSolverString, kIpmString) == HighsStatus::kOk);
  // h.setOptionValue("output_flag", true);
  h.run();
  REQUIRE(h.getInfo().ipm_iteration_count > 0);

  h.resetThreadScheduler(true);
}

TEST_CASE("releaseMemory", "[highs_lp_solver]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);

  // First solve
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  double first_objective = h.getInfo().objective_function_value;

  // Release memory and verify we can solve again
  REQUIRE(h.releaseMemory() == HighsStatus::kOk);

  // Second solve on a different model
  std::string model_file2 =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  REQUIRE(h.readModel(model_file2) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  double second_objective = h.getInfo().objective_function_value;

  // Verify objectives are different (different problems)
  REQUIRE(first_objective != second_objective);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-2300", "[highs_lp_solver]") {
  // After presolve, the only dual infeasibility at the start is that
  // of a free nonbasic variable. Dual phase 2 is forced, hands over to
  // dual phase 1 without iterating, and phase 1 must not then use the
  // list of free variables that phase 2 created
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/issue-2300.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  if (dev_run) h.setOptionValue("log_dev_level", 1);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  const double optimal_objective = 4.0735475989e-04;
  REQUIRE(std::fabs(h.getInfo().objective_function_value - optimal_objective) <
          1e-12);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3564", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "min\n obj: +230.9345703125 x12 \nst\n r0: +0.34375 x1 +0.03125 x3 "
          ">= -849.4453125\n r4: +0.015625 x0 +224 x6 = +76.37109375\n r9: "
          "+2.75 x1 +84 x3 -0.0283203125 x6 +72 x12 = -1445.8564453125\n "
          "r17lo: -0.0390625 x0 +452 x3 >= -6094.146484375\n r17up: -0.0390625 "
          "x0 +452 x3 <= -6058.146484375\nbounds\n -2 <= x0\n -inf <= x1 <= "
          "9\n x3 free\n x6 free\n -inf <= x12 <= 39\nend\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("log_dev_level", 1);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3726-lp", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "Maximize\nobj: 5 x + 4 y + 3 z\nSubject To\nc1: 2 x + 3 y + z <= "
          "5\nc2: 4 x + y + 2 z <= 11\nc3: 3 x + 4 y + 2 z <= 8\nBounds\nx <= "
          "10\ny <= 10\nz <= 10\n"
          "End\n");

  fclose(file);

  Highs h;
  std::string text;
  auto testObjectiveBound = [&](const double objective_bound,
                                const HighsModelStatus require_model_status) {
    h.clearSolver();
    std::string line =
        highsFormatToString("%s %11.4g", text.c_str(), objective_bound);
    if (dev_run) highsPrintStringAsHeading(line);
    h.setOptionValue("objective_bound", objective_bound);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == require_model_status);
  };

  h.setOptionValue("output_flag", dev_run);
  //  h.setOptionValue("log_dev_level", 3);
  //  h.setOptionValue("highs_analysis_level", 4);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  const double optimal_objective_value = h.getObjectiveValue();
  const double attainable_objective_bound = 20;
  const double unattainable_objective_bound = 10;
  REQUIRE(attainable_objective_bound > optimal_objective_value);
  REQUIRE(unattainable_objective_bound < optimal_objective_value);

  text = "Solving max LP with attainable objective bound of ";
  testObjectiveBound(attainable_objective_bound,
                     HighsModelStatus::kObjectiveBound);
  text = "Solving max LP with unattainable objective bound of ";
  testObjectiveBound(unattainable_objective_bound, HighsModelStatus::kOptimal);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

const std::vector<std::string> solvers{kPdlpString, kHiPdlpString, kIpxString
#ifdef HIPO
                                       ,
                                       kHipoString
#endif
};

TEST_CASE("issue-3715", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".mps";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "NAME small2\nROWS\n N obj\n E s0\n E s1\n E s2\n E d0\n E d1\n E "
          "d2\n E d3\nCOLUMNS\n    f0_0 obj 9\n    f0_0 s0 1\n    f0_0 d0 1\n  "
          "  f0_1 obj 4\n    f0_1 s0 1\n    f0_1 d1 1\n    f0_2 obj 7\n    "
          "f0_2 s0 1\n    f0_2 d2 1\n    f0_3 obj 1\n    f0_3 s0 1\n    f0_3 "
          "d3 1\n    f1_0 obj 8\n    f1_0 s1 1\n    f1_0 d0 1\n    f1_1 obj "
          "8\n    f1_1 s1 1\n    f1_1 d1 1\n    f1_2 obj 8\n    f1_2 s1 1\n    "
          "f1_2 d2 1\n    f1_3 obj 7\n    f1_3 s1 1\n    f1_3 d3 1\n    f2_0 "
          "obj 8\n    f2_0 s2 1\n    f2_0 d0 1\n    f2_1 obj 4\n    f2_1 s2 "
          "1\n    f2_1 d1 1\n    f2_2 obj 7\n    f2_2 s2 1\n    f2_2 d2 1\n    "
          "f2_3 obj 2\n    f2_3 s2 1\n    f2_3 d3 1\nRHS\n    rhs s0 7267\n    "
          "rhs s1 14623\n    rhs s2 6263\n    rhs d0 7615\n    rhs d1 5870\n   "
          " rhs d2 6327\n    rhs d3 8341\n    rhs obj 147155\nENDATA\n");
  fclose(file);

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("run_crossover", kHighsOffString);
  h.setOptionValue("presolve", kHighsOffString);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  for (auto& solver : solvers) {
    h.setOptionValue("solver", solver);
    std::string line = highsFormatToString("Solving with %s", solver.c_str());
    if (dev_run) highsPrintStringAsHeading(line);
    h.clearSolver();
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  }
  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3756", "[highs_lp_solver]") {
  // An LP passed with mods records left from another model (as the
  // MIP solver's LP relaxation inherits them) must not have them
  // undone when the solve makes mods of its own
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {kHighsInf, 1};
  lp.col_lower_ = {1, 0};
  lp.col_upper_ = {3, 4};
  lp.row_lower_ = {2};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  // Stale infinite cost record for column 1
  lp.mods_.save_inf_cost_variable_index = {1};
  lp.mods_.save_inf_cost_variable_cost = {5};
  lp.mods_.save_inf_cost_variable_lower = {-1};
  lp.mods_.save_inf_cost_variable_upper = {-1};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  const HighsLp& incumbent_lp = h.getLp();
  REQUIRE(incumbent_lp.col_cost_[0] == kHighsInf);
  REQUIRE(incumbent_lp.col_lower_[0] == 1);
  REQUIRE(incumbent_lp.col_upper_[0] == 3);
  REQUIRE(incumbent_lp.col_cost_[1] == 1);
  REQUIRE(incumbent_lp.col_lower_[1] == 0);
  REQUIRE(incumbent_lp.col_upper_[1] == 4);

  h.resetThreadScheduler(true);
}

TEST_CASE("primal-cycling-across-phases", "[highs_lp_solver]") {
  // An unbounded LP: x5 >= x1 with x1 <= 0 lets x5 grow without limit. The
  // dual simplex visits a basis in phase 1, the primal simplex undoes a
  // pivot in its own phase 1, and its first pivot of phase 2 returns to the
  // basis of the dual. Two returns in a row looked like cycling, so the only
  // pivot was taboo and the solve ended with status unknown. Under other
  // costs a return to a basis is no cycling.
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kSimplexString);
  HighsLp lp;
  lp.num_col_ = 8;
  lp.num_row_ = 6;
  lp.col_cost_ = {0, 0, 0, 0, 0, -1, -2, 0};
  lp.col_lower_ = {0, -1, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {0, 0, 0, 0, 0, kHighsInf, 1, 0};
  lp.row_lower_ = {-kHighsInf, 0, 0, 0, 0, -kHighsInf};
  lp.row_upper_ = {0, 0, kHighsInf, kHighsInf, 0, 0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 0, 1, 1, 1, 1, 2, 3, 3};
  lp.a_matrix_.index_ = {2, 2, 3};
  lp.a_matrix_.value_ = {-2, 2, 1};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);

  h.resetThreadScheduler(true);
}

TEST_CASE("primal-ratio-test-large-side", "[highs_lp_solver]") {
  // max x + y,  3 x + 2 y <= 1e12,  x >= 0,  y >= 0
  // The distance of 1e12 to the side doesn't change when the feasibility
  // tolerance is added to it. So the ratio test of the primal simplex solver
  // found no row that limits the step, and HiGHS returned unbounded
  for (const double sign : {1, -1}) {
    HighsLp lp;
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.sense_ = ObjSense::kMaximize;
    lp.col_cost_ = {1, 1};
    lp.col_lower_ = {0, 0};
    lp.col_upper_ = {kHighsInf, kHighsInf};
    lp.row_lower_ = {sign > 0 ? -kHighsInf : -1e12};
    lp.row_upper_ = {sign > 0 ? 1e12 : kHighsInf};
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0, 2};
    lp.a_matrix_.index_ = {0, 1};
    lp.a_matrix_.value_ = {3 * sign, 2 * sign};
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().objective_function_value == Approx(5e11));
  }
}

TEST_CASE("dual-ratio-test-large-cost", "[highs_lp_solver]") {
  // min 1584893192 x,  2.7 x >= 9.2,  x >= 0
  // The dual value of 1.6e9 doesn't change when the feasibility tolerance is
  // added to it, and it exceeds 2.7 times its ratio with 2.7 by one rounding
  // error. So the ratio test of the dual simplex solver found no candidate, and
  // HiGHS returned a solve error
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  REQUIRE(highs.addCol(1584893192, 0, kHighsInf, 0, nullptr, nullptr) ==
          HighsStatus::kOk);
  const HighsInt index = 0;
  const double value = 2.7;
  REQUIRE(highs.addRow(9.2, kHighsInf, 1, &index, &value) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(highs.getInfo().objective_function_value ==
          Approx(1584893192 * 9.2 / 2.7));
}

TEST_CASE("limit-basic-point-feasibility", "[highs_lp_solver]") {
  // At a limit the simplex solver reports its basic point. Its row values
  // say x0 + x1 >= 1 holds, but x gives A*x = 0.99999, as error in the solves
  // can leave them on a large LP. The point is not primal feasible.
  HighsOptions options;
  options.output_flag = dev_run;
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1e4, 1e4};
  lp.row_lower_ = {1};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  lp.a_matrix_.num_col_ = 2;
  lp.a_matrix_.num_row_ = 1;
  HighsBasis basis;
  basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kLower};
  basis.row_status = {HighsBasisStatus::kLower};
  basis.valid = true;
  HighsSolution solution;
  solution.col_value = {0.99999, 0};
  solution.row_value = {1};
  solution.col_dual = {0, 0};
  solution.row_dual = {1};
  solution.value_valid = true;
  solution.dual_valid = true;

  HighsInfo info;
  HighsModelStatus model_status = HighsModelStatus::kIterationLimit;
  lpKktCheck(model_status, info, lp, solution, basis, options, "");
  REQUIRE(model_status == HighsModelStatus::kIterationLimit);
  REQUIRE(info.primal_solution_status == kSolutionStatusInfeasible);

  // The same point within the tolerance is feasible
  solution.col_value = {1 - 1e-8, 0};
  lpKktCheck(model_status, info, lp, solution, basis, options, "");
  REQUIRE(info.primal_solution_status == kSolutionStatusFeasible);
}

TEST_CASE("weak-infeasibility-proof", "[highs_lp_solver]") {
  // The rows x[k+1] = 10 x[k] - 9 multiply any distance of x[0] from 1 by
  // 10^9 at x[9], which is fixed at 1. With x[0] >= 1 + 1e-13 the point of all
  // ones is feasible to 1e-13. At the basis with x[0] nonbasic, x[9] exceeds
  // its bound by 1e-4, and with multipliers of up to 1e9 this gives a
  // "proof" of infeasibility, which must not be believed
  const HighsInt num_row = 9;
  const HighsInt num_col = num_row + 1;
  HighsLp lp;
  lp.num_col_ = num_col;
  lp.num_row_ = num_row;
  lp.col_cost_.assign(num_col, 1);
  lp.col_lower_.assign(num_col, 0);
  lp.col_upper_.assign(num_col, 10);
  lp.col_lower_[num_row] = 1;
  lp.col_upper_[num_row] = 1;
  lp.row_lower_.assign(num_row, -9);
  lp.row_upper_.assign(num_row, -9);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0};
  for (HighsInt iRow = 0; iRow < num_row; iRow++) {
    lp.a_matrix_.index_.push_back(iRow);
    lp.a_matrix_.value_.push_back(-10);
    lp.a_matrix_.index_.push_back(iRow + 1);
    lp.a_matrix_.value_.push_back(1);
    lp.a_matrix_.start_.push_back(2 * (iRow + 1));
  }
  HighsBasis basis;
  basis.col_status.assign(num_col, HighsBasisStatus::kBasic);
  basis.col_status[0] = HighsBasisStatus::kLower;
  basis.row_status.assign(num_row, HighsBasisStatus::kLower);

  auto solve = [&](const double lower, const HighsInt simplex_strategy) {
    lp.col_lower_[0] = lower;
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
    h.setOptionValue("simplex_strategy", simplex_strategy);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    h.run();
    if (h.getModelStatus() == HighsModelStatus::kOptimal)
      REQUIRE(h.getInfo().objective_function_value ==
              Approx(static_cast<double>(num_col)));
    return h.getModelStatus();
  };
  for (const HighsInt simplex_strategy :
       {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
    REQUIRE(solve(1 + 1e-13, simplex_strategy) == HighsModelStatus::kOptimal);
    // Here x[0] would have to violate its bound by 1e-2, so the LP is
    // infeasible, although the multipliers are the same
    REQUIRE(solve(1 + 1e-2, simplex_strategy) == HighsModelStatus::kInfeasible);
  }

  // The first solve is refused without an iteration. If a limit stops the
  // second solve, that is what must be reported
  lp.col_lower_[0] = 1 + 1e-13;
  auto solveAtLimit = [&](const HighsModelStatus limit) {
    Highs h;
    h.setOptionValue("log_to_console", dev_run);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
    h.setOptionValue("simplex_callback_frequency", 1);
    bool solving_again = false;
    h.setCallback([&](int callback_type, const std::string& message,
                      const HighsCallbackOutput* data_out,
                      HighsCallbackInput* data_in, void*) {
      if (callback_type == kCallbackLogging) {
        if (message.find("solve again") == std::string::npos) return;
        solving_again = true;
        // Let the time limit pass between the two solves
        if (limit == HighsModelStatus::kTimeLimit)
          std::this_thread::sleep_for(std::chrono::milliseconds(600));
      } else if (limit == HighsModelStatus::kInterrupt && solving_again) {
        data_in->user_interrupt = true;
      }
    });
    h.startCallback(kCallbackLogging);
    h.startCallback(kCallbackSimplexInterrupt);
    if (limit == HighsModelStatus::kTimeLimit)
      h.setOptionValue("time_limit", 0.5);
    if (limit == HighsModelStatus::kIterationLimit)
      h.setOptionValue("simplex_iteration_limit", 1);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kWarning);
    REQUIRE(solving_again);
    REQUIRE(h.getModelStatus() == limit);
  };
  solveAtLimit(HighsModelStatus::kIterationLimit);
  solveAtLimit(HighsModelStatus::kTimeLimit);
  solveAtLimit(HighsModelStatus::kInterrupt);
}

TEST_CASE("infeasibility-proof-rounded-multipliers", "[highs_lp_solver]") {
  // min t with x0 = 2.5 t, x1 = 55.3 x0, 59.2 x1 - 8184.4 t >= 2.7e-5 and
  // t in [0, 1e8]. In exact arithmetic on the stored coefficients the last
  // row is 3.36e-5 at t = 1e8, so the LP is feasible. At the basis with t
  // nonbasic at zero, the true multipliers of the rows give t a positive
  // coefficient, but the rounded ones a negative coefficient, so that they
  // seem to prove infeasibility
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 1};
  lp.col_lower_ = {-kHighsInf, -kHighsInf, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 1e8};
  lp.row_lower_ = {0, 0, 2.7e-5};
  lp.row_upper_ = {0, 0, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 1, 2};
  lp.a_matrix_.value_ = {1, -2.5, -55.3, 1, 59.2, -8184.4};
  HighsBasis basis;
  basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kBasic,
                      HighsBasisStatus::kLower};
  basis.row_status = {HighsBasisStatus::kLower, HighsBasisStatus::kLower,
                      HighsBasisStatus::kBasic};
  auto requireNotInfeasible = [&]() {
    for (const HighsInt simplex_strategy :
         {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("presolve", kHighsOffString);
      h.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
      h.setOptionValue("simplex_strategy", simplex_strategy);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
      h.run();
      REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
    }
  };
  requireNotInfeasible();
  // The same with the upper bound on t as a row, so that only columns with
  // infinite bounds have rounded coefficients
  lp.num_row_ = 4;
  lp.col_upper_[2] = kHighsInf;
  lp.row_lower_.push_back(-kHighsInf);
  lp.row_upper_.push_back(1e8);
  lp.a_matrix_.start_.push_back(7);
  lp.a_matrix_.index_.push_back(2);
  lp.a_matrix_.value_.push_back(1);
  basis.row_status.push_back(HighsBasisStatus::kBasic);
  requireNotInfeasible();
}

TEST_CASE("infeasibility-proof-perturbed-costs", "[highs_lp_solver]") {
  // The rows x0 - x1 <= -1 and x1 - x0 <= -1 can't both hold, and the cost of
  // x2 makes the LP dual infeasible, so dual simplex passes it to phase 1 of
  // primal simplex. The perturbed costs of phase 1 leave x0 or x1 a small dual
  // value of either sign. If it is within the tolerance phase 1 is optimal, but
  // with an infinite bound it spoiled the proof of infeasibility, and the model
  // status was unknown for about four in ten random seeds
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0, -1};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {-1, -1};
  lp.a_matrix_.start_ = {0, 2, 4, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, -1, -1, 1};
  for (HighsInt seed = 0; seed < 20; ++seed) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("solver", kSimplexString);
    h.setOptionValue("random_seed", seed);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  }
}

TEST_CASE("kkt-check-wrong-result", "[highs_lp_solver]") {
  // A right LP result with a basis is found optimal, and each result that is
  // wrong in one way is not
  HighsOptions options;
  options.output_flag = dev_run;
  // min -x0 - 2x1 + 10 st x0 + x1 <= 4; 0 <= x0, x1 <= 3
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.offset_ = 10;
  lp.col_cost_ = {-1, -2};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {3, 3};
  lp.row_lower_ = {-kHighsInf};
  lp.row_upper_ = {4};
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  lp.a_matrix_.num_col_ = 2;
  lp.a_matrix_.num_row_ = 1;
  HighsBasis basis;
  basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kUpper};
  basis.row_status = {HighsBasisStatus::kUpper};
  basis.valid = true;
  HighsSolution right;
  right.col_value = {1, 3};
  right.row_value = {4};
  right.col_dual = {0, -1};
  right.row_dual = {-1};
  right.value_valid = true;
  right.dual_valid = true;

  HighsInfo info;
  auto check = [&](const HighsSolution& solution,
                   HighsModelStatus model_status) {
    info.invalidate();
    lpKktCheck(model_status, info, lp, solution, basis, options, "");
    return model_status;
  };
  const HighsModelStatus kUnknown = HighsModelStatus::kUnknown;
  const HighsModelStatus kOptimal = HighsModelStatus::kOptimal;
  const HighsModelStatus kLimit = HighsModelStatus::kIterationLimit;

  REQUIRE(check(right, kUnknown) == kOptimal);
  REQUIRE(check(right, kOptimal) == kOptimal);
  REQUIRE(info.objective_function_value == 3);
  REQUIRE(info.primal_dual_objective_error == 0);
  REQUIRE(info.num_complementarity_violations == 0);

  // Column value above its bound, with a zero dual
  HighsSolution wrong = right;
  wrong.col_value[0] = 5;
  REQUIRE(check(wrong, kUnknown) == kUnknown);
  REQUIRE(info.num_primal_infeasibilities == 1);
  REQUIRE(info.max_primal_infeasibility == 2);
  REQUIRE(info.primal_solution_status == kSolutionStatusInfeasible);

  // Row value above its bound
  wrong = right;
  wrong.row_value[0] = 4.5;
  REQUIRE(check(wrong, kUnknown) == kUnknown);
  REQUIRE(info.max_primal_infeasibility == 0.5);
  REQUIRE(info.primal_solution_status == kSolutionStatusInfeasible);

  // Column dual of the wrong sign for a column at its upper bound
  wrong = right;
  wrong.col_dual[1] = 1;
  REQUIRE(check(wrong, kUnknown) == kUnknown);
  REQUIRE(info.num_dual_infeasibilities == 1);
  REQUIRE(info.max_dual_infeasibility == 1);
  REQUIRE(info.dual_solution_status == kSolutionStatusInfeasible);

  // Row dual of the right sign and wrong size, so that only the dual
  // objective is wrong: 10 - 2*4 - 3 = -1 rather than 3
  wrong = right;
  wrong.row_dual[0] = -2;
  REQUIRE(check(wrong, kUnknown) == kUnknown);
  REQUIRE(info.num_primal_infeasibilities == 0);
  REQUIRE(info.num_dual_infeasibilities == 0);
  REQUIRE(info.primal_dual_objective_error > 0.1);

  // Column dual of the right sign for a value strictly between its bounds
  wrong = right;
  wrong.col_value = {2, 2};
  REQUIRE(check(wrong, kUnknown) == kUnknown);
  REQUIRE(info.num_complementarity_violations == 1);
  REQUIRE(info.max_complementarity_violation == 1);

  // At a limit, a row value within its bound and an activity that isn't, then
  // a column value that is wrong already
  wrong = right;
  wrong.col_value[0] = 2;
  REQUIRE(check(right, kLimit) == kLimit);
  REQUIRE(info.primal_solution_status == kSolutionStatusFeasible);
  check(wrong, kLimit);
  REQUIRE(info.num_primal_infeasibilities == 0);
  REQUIRE(info.primal_solution_status == kSolutionStatusInfeasible);
  wrong.col_value[0] = -1;
  check(wrong, kLimit);
  REQUIRE(info.primal_solution_status == kSolutionStatusInfeasible);
}

TEST_CASE("resolve-reordered-matrix", "[highs_lp_solver]") {
  // A change of matrix format and back sorts the entries of each column, often
  // at the same addresses. A solve after it must not use matrix values that
  // the simplex solver has kept in the old order
  HighsRandom random;
  HighsInt num_reordered = 0;
  for (HighsInt k = 0; k < 200; k++) {
    HighsLp lp;
    lp.num_col_ = random.integer(6, 66);
    lp.num_row_ = random.integer(5, 55);
    std::vector<HighsInt> rows(lp.num_row_);
    for (HighsInt iRow = 0; iRow < lp.num_row_; iRow++) rows[iRow] = iRow;
    std::vector<double> activity(lp.num_row_, 0);
    for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
      random.shuffle(rows.data(), lp.num_row_);
      const double x = random.real(0, 5);
      const HighsInt num_nz =
          random.integer(2, std::min(HighsInt{8}, lp.num_row_));
      for (HighsInt iEl = 0; iEl < num_nz; iEl++) {
        const double value = std::pow(10.0, random.real(-2, 3));
        lp.a_matrix_.index_.push_back(rows[iEl]);
        lp.a_matrix_.value_.push_back(value);
        activity[rows[iEl]] += value * x;
      }
      lp.a_matrix_.start_.push_back(
          static_cast<HighsInt>(lp.a_matrix_.index_.size()));
      lp.col_cost_.push_back(random.real(-1, 10));
      lp.col_lower_.push_back(0);
      lp.col_upper_.push_back(10);
    }
    for (const double value : activity) {
      lp.row_lower_.push_back(0.9 * value);
      lp.row_upper_.push_back(kHighsInf);
    }
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("solver", kSimplexString);
    highs.setOptionValue("simplex_scale_strategy",
                         kSimplexScaleStrategyMaxValue);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    // The second solve uses the scaled values kept by the first
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    if (k % 2) {
      highs.ensureRowwise();
      highs.ensureColwise();
    } else {
      highs.setMatrixFormat(MatrixFormat::kRowwise);
      highs.setMatrixFormat(MatrixFormat::kColwise);
    }
    num_reordered += highs.getLp().a_matrix_.index_ != lp.a_matrix_.index_;
    for (HighsInt iCol = 0; iCol < lp.num_col_; iCol += 3) {
      lp.col_upper_[iCol] = 1.5 + iCol % 4;
      highs.changeColBounds(iCol, 0, lp.col_upper_[iCol]);
    }
    highs.run();
    Highs fresh;
    fresh.setOptionValue("output_flag", dev_run);
    fresh.setOptionValue("presolve", kHighsOffString);
    fresh.setOptionValue("solver", kSimplexString);
    REQUIRE(fresh.passModel(lp) == HighsStatus::kOk);
    fresh.run();
    REQUIRE(highs.getModelStatus() == fresh.getModelStatus());
    if (fresh.getModelStatus() != HighsModelStatus::kOptimal) continue;
    const double objective = fresh.getInfo().objective_function_value;
    REQUIRE(std::fabs(highs.getInfo().objective_function_value - objective) <=
            1e-5 * std::max(1.0, std::fabs(objective)));
  }
  REQUIRE(num_reordered == 200);
}

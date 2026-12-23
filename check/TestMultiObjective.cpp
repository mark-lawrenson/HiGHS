#include "Highs.h"
#include "catch.hpp"

const bool dev_run = false;

bool smallDoubleDifference(double v0, double v1) {
  double difference = std::fabs(v0 - v1);
  //  printf("smallDoubleDifference = %g\n", difference);
  return difference < 1e-4;
}

TEST_CASE("multi-objective", "[util]") {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {18, 8, 14};
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {3, 1, 1, 1, 1, 2};
  Highs h;
  h.setOptionValue("output_flag", dev_run);

  for (HighsInt k = 0; k < 2; k++) {
    // Pass 0 is continuous; pass 1 integer
    if (dev_run)
      printf(
          "\n******************\nPass %d: var type is %s\n******************\n",
          int(k), k == 0 ? "continuous" : "integer");
    for (HighsInt l = 0; l < 2; l++) {
      // Pass 0 is with unsigned weights and coefficients
      double obj_mu = l == 0 ? 1 : -1;
      if (dev_run)
        printf(
            "\n******************\nPass %d: objective multiplier is "
            "%g\n******************\n",
            int(l), obj_mu);

      if (k == 0) {
        lp.integrality_.clear();
      } else if (k == 1) {
        lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
      }
      h.passModel(lp);

      h.setOptionValue("blend_multi_objectives", true);

      HighsLinearObjective linear_objective;
      std::vector<HighsLinearObjective> linear_objectives;
      REQUIRE(h.clearLinearObjectives() == HighsStatus::kOk);

      // Begin with an illegal linear objective
      if (dev_run) printf("\nPass illegal linear objective\n");
      linear_objective.weight = -obj_mu;
      linear_objective.offset = -obj_mu;
      linear_objective.coefficients = {obj_mu * 1, obj_mu * 1, obj_mu * 0};
      linear_objective.abs_tolerance = 0.0;
      linear_objective.rel_tolerance = 0.0;
      REQUIRE(h.addLinearObjective(linear_objective) == HighsStatus::kError);
      // Now legalise the linear objective so LP has nonunique optimal
      // solutions on the line joining (2, 6) and (5, 3)
      if (dev_run) printf("\nPass legal linear objective\n");
      linear_objective.coefficients = {obj_mu * 1, obj_mu * 1};
      REQUIRE(h.addLinearObjective(linear_objective) == HighsStatus::kOk);

      REQUIRE(h.run() == HighsStatus::kOk);
      h.writeSolution("", kSolutionStylePretty);
      REQUIRE(smallDoubleDifference(h.getInfo().objective_function_value, -7));
      // Save the linear objective for the next
      linear_objectives.push_back(linear_objective);

      // Add a second linear objective with a very small minimization
      // weight that should push the optimal solution to (2, 6)
      if (dev_run) printf("\nPass second linear objective\n");
      linear_objective.weight = obj_mu * 1e-4;
      linear_objective.offset = 0;
      linear_objective.coefficients = {obj_mu * 1, obj_mu * 0};
      REQUIRE(h.addLinearObjective(linear_objective) == HighsStatus::kOk);

      REQUIRE(h.run() == HighsStatus::kOk);
      h.writeSolution("", kSolutionStylePretty);
      REQUIRE(smallDoubleDifference(h.getSolution().col_value[0], 2));
      REQUIRE(smallDoubleDifference(h.getSolution().col_value[1], 6));
      linear_objectives.push_back(linear_objective);

      if (dev_run) printf("\nClear and pass two linear objectives\n");
      REQUIRE(h.clearLinearObjectives() == HighsStatus::kOk);
      REQUIRE(h.passLinearObjectives(2, linear_objectives.data()) ==
              HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      h.writeSolution("", kSolutionStylePretty);
      REQUIRE(smallDoubleDifference(h.getSolution().col_value[0], 2));
      REQUIRE(smallDoubleDifference(h.getSolution().col_value[1], 6));

      // Set illegal priorities - that can be passed OK since
      // blend_multi_objectives = true
      if (dev_run)
        printf(
            "\nSetting priorities that will be illegal when using "
            "lexicographic "
            "optimization\n");
      linear_objectives[0].priority = 0;
      linear_objectives[1].priority = 0;
      REQUIRE(h.passLinearObjectives(2, linear_objectives.data()) ==
              HighsStatus::kOk);

      // Now test lexicographic optimization
      h.setOptionValue("blend_multi_objectives", false);

      if (dev_run) printf("\nLexicographic using illegal priorities\n");
      REQUIRE(h.run() == HighsStatus::kError);

      if (dev_run)
        printf(
            "\nSetting priorities that are illegal now blend_multi_objectives "
            "= "
            "false\n");
      REQUIRE(h.passLinearObjectives(2, linear_objectives.data()) ==
              HighsStatus::kError);

      if (dev_run)
        printf(
            "\nSetting legal priorities for blend_multi_objectives = false\n");
      linear_objectives[0].priority = 10;
      REQUIRE(h.passLinearObjectives(2, linear_objectives.data()) ==
              HighsStatus::kOk);

      if (dev_run)
        printf("\nLexicographic using existing multi objective data\n");
      REQUIRE(h.run() == HighsStatus::kOk);
      h.writeSolution("", kSolutionStylePretty);
      REQUIRE(smallDoubleDifference(h.getSolution().col_value[0], 2));
      REQUIRE(smallDoubleDifference(h.getSolution().col_value[1], 6));

      // Back to blending
      h.setOptionValue("blend_multi_objectives", true);
      //  h.setOptionValue("output_flag", true);
      REQUIRE(h.clearLinearObjectives() == HighsStatus::kOk);
      linear_objectives[0].coefficients = {obj_mu * 1.0001, obj_mu * 1};
      linear_objectives[0].abs_tolerance = 1e-5;
      linear_objectives[0].rel_tolerance = 0.05;
      linear_objectives[1].weight = obj_mu * 1e-3;
      if (dev_run)
        printf(
            "\nBlending: first solve objective just giving unique optimal "
            "solution\n");
      REQUIRE(h.passLinearObjectives(1, linear_objectives.data()) ==
              HighsStatus::kOk);

      REQUIRE(h.run() == HighsStatus::kOk);
      h.writeSolution("", kSolutionStylePretty);

      REQUIRE(h.passLinearObjectives(2, linear_objectives.data()) ==
              HighsStatus::kOk);

      REQUIRE(h.run() == HighsStatus::kOk);
      h.writeSolution("", kSolutionStylePretty);

      // Back to lexicographic optimization
      h.setOptionValue("blend_multi_objectives", false);

      if (dev_run) printf("\nLexicographic using non-trivial tolerances\n");
      REQUIRE(h.run() == HighsStatus::kOk);
      h.writeSolution("", kSolutionStylePretty);

      if (k == 0) {
        REQUIRE(smallDoubleDifference(h.getSolution().col_value[0], 4.9));
        REQUIRE(smallDoubleDifference(h.getSolution().col_value[1], 3.1));
      } else {
        REQUIRE(smallDoubleDifference(h.getSolution().col_value[0], 5));
        REQUIRE(smallDoubleDifference(h.getSolution().col_value[1], 3));
      }

      linear_objectives[0].abs_tolerance = kHighsInf;

      REQUIRE(h.passLinearObjectives(2, linear_objectives.data()) ==
              HighsStatus::kOk);

      REQUIRE(h.run() == HighsStatus::kOk);
      h.writeSolution("", kSolutionStylePretty);

      //  printf("Solution = [%23.18g, %23.18g]\n",
      //  h.getSolution().col_value[0], h.getSolution().col_value[1]);
      if (k == 0) {
        REQUIRE(smallDoubleDifference(h.getSolution().col_value[0], 1.30069));
        REQUIRE(smallDoubleDifference(h.getSolution().col_value[1], 6.34966));
      } else {
        REQUIRE(smallDoubleDifference(h.getSolution().col_value[0], 2));
        REQUIRE(smallDoubleDifference(h.getSolution().col_value[1], 6));
      }
    }
  }

  h.resetThreadScheduler(true);
}

// Lexicographic optimization adds a row to the model for each objective but
// the last. An exception in the second solve must not leave the row there
TEST_CASE("lexicographic-exception-removes-rows", "[util]") {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 3;
  lp.col_cost_ = {-10, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {18, 8, 14};
  lp.row_names_ = {"r0", "r1", "r2"};
  lp.a_matrix_.start_ = {0, 3, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {3, 1, 1, 1, 1, 2};
  // Maximizing x + y, then x, gives (5, 3)
  HighsLinearObjective objective;
  objective.offset = 0;
  objective.abs_tolerance = 0;
  objective.rel_tolerance = 0;
  std::vector<HighsLinearObjective> objectives(2, objective);
  objectives[0].weight = -1;
  objectives[0].coefficients = {1, 1};
  objectives[0].priority = 2;
  objectives[1].weight = -1;
  objectives[1].coefficients = {1, 0};
  objectives[1].priority = 1;

  struct Throw {
    // Throw from the line that announces the second solve, when the row has
    // just been added, or from the first line of the solve itself
    bool in_solver;
    // Throw std::bad_alloc from this line on, or an int once
    bool out_of_memory;
    HighsInt num_line;
    bool active;
  };
  for (const bool mip : {false, true}) {
    if (mip) lp.integrality_ = {HighsVarType::kInteger, HighsVarType::kInteger};
    for (Throw when :
         {Throw{false, false, 0, true}, Throw{false, true, 0, true},
          Throw{true, false, 0, true}, Throw{true, true, 0, true}}) {
      INFO("mip " << mip << ", in solver " << when.in_solver
                  << ", out of memory " << when.out_of_memory);
      Highs h;
      h.setOptionValue("log_to_console", dev_run);
      h.setOptionValue("presolve", kHighsOffString);
      h.setOptionValue("blend_multi_objectives", false);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.passLinearObjectives(2, objectives.data()) == HighsStatus::kOk);
      h.setCallback(
          [](int callback_type, const std::string& message,
             const HighsCallbackOutput* data_out, HighsCallbackInput* data_in,
             void* user_callback_data) {
            Throw& when = *static_cast<Throw*>(user_callback_data);
            if (!when.active) return;
            // Count from the line of the second solve
            if (when.num_line ||
                message.find("Solving with objective 1") != std::string::npos)
              when.num_line++;
            const HighsInt first_line = when.in_solver ? 2 : 1;
            if (when.num_line < first_line) return;
            if (when.out_of_memory) throw std::bad_alloc();
            if (when.num_line == first_line) throw 1;
          },
          &when);
      h.startCallback(kCallbackLogging);
      if (!when.out_of_memory) {
        REQUIRE_THROWS_AS(h.run(), int);
      } else if (!when.in_solver) {
        REQUIRE_THROWS_AS(h.run(), std::bad_alloc);
      } else {
        REQUIRE(h.run() == HighsStatus::kError);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kMemoryLimit);
      }
      when.active = false;
      REQUIRE(when.num_line > 0);
      REQUIRE(h.getModelStatus() != HighsModelStatus::kOptimal);
      REQUIRE(h.getNumRow() == lp.num_row_);
      REQUIRE(h.getLp().row_lower_ == lp.row_lower_);
      REQUIRE(h.getLp().row_upper_ == lp.row_upper_);
      REQUIRE(h.getLp().row_names_ == lp.row_names_);
      REQUIRE(h.getLp().a_matrix_.start_ == lp.a_matrix_.start_);
      REQUIRE(h.getLp().a_matrix_.index_ == lp.a_matrix_.index_);
      REQUIRE(h.getLp().a_matrix_.value_ == lp.a_matrix_.value_);

      // The same object must still solve with the objectives, and with costs
      // for which the row would cut off the optimal solution (6, 0)
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(smallDoubleDifference(h.getSolution().col_value[0], 5));
      REQUIRE(smallDoubleDifference(h.getSolution().col_value[1], 3));
      REQUIRE(h.clearLinearObjectives() == HighsStatus::kOk);
      REQUIRE(h.changeColsCost(0, 1, lp.col_cost_.data()) == HighsStatus::kOk);
      REQUIRE(h.changeObjectiveSense(ObjSense::kMinimize) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(smallDoubleDifference(h.getInfo().objective_function_value, -60));

      h.resetThreadScheduler(true);
    }
  }
}

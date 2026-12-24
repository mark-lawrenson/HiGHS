/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsMipSolver.h"

#include "lp_data/HighsLpUtils.h"
#include "lp_data/HighsModelUtils.h"
#include "mip/HighsCliqueTable.h"
#include "mip/HighsCutPool.h"
#include "mip/HighsDomain.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsMipWorker.h"
#include "mip/HighsTreeSearch.h"
#include "mip/MipTimer.h"
#include "presolve/HPresolve.h"
#include "presolve/HighsPostsolveStack.h"
#include "presolve/PresolveComponent.h"
#include "util/HighsCDouble.h"
#include "util/HighsLinearSumBounds.h"

using std::fabs;

HighsMipSolver::HighsMipSolver(HighsCallback& callback,
                               const HighsOptions& options, const HighsLp& lp,
                               const HighsSolution& solution, bool submip,
                               HighsInt submip_level)
    : callback_(&callback),
      options_mip_(&options),
      model_(&lp),
      orig_model_(&lp),
      solution_objective_(kHighsInf),
      global_lower_bound_(-kHighsInf),
      submip(submip),
      submip_level(submip_level),
      rootbasis(nullptr),
      pscostinit(nullptr),
      clqtableinit(nullptr),
      implicinit(nullptr),
      search_policy(nullptr) {
  timer_.setPrintfFlag(options_mip_->output_flag, options_mip_->log_to_console);
  assert(!submip || submip_level > 0);
  max_submip_level = 0;
  // Initialise empty terminator
  initialiseTerminator();
  assert(termination_status_ == HighsModelStatus::kNotset);
  if (solution.value_valid) {
#ifndef NDEBUG
    // MIP solver doesn't check row residuals, but they should be OK
    // so validate using assert
    bool valid, integral, feasible;
    assessLpPrimalSolution("For debugging: ", options, lp, solution, valid,
                           integral, feasible);
    assert(valid);
#endif
    // Original comment: "Initial solution can be infeasible, but need
    // to set values for violation and objective"
    //
    // The initial solution shouldn't be infeasible in the original
    // space, since it's tested externally, but logging of
    // infeasibility has been added to
    // HighsMipSolverData::checkAddSolution()
    MipViolation violation;
    HighsCDouble quad_solution_objective_;
    solutionFeasible(orig_model_, solution.col_value, &solution.row_value,
                     violation, quad_solution_objective_);
    violation.copy(bound_violation_, row_violation_, integrality_violation_);
    solution_objective_ = double(quad_solution_objective_);
    solution_ = solution.col_value;
  }
}

HighsMipSolver::~HighsMipSolver() = default;

void HighsMipSolver::run(const bool again) {
  const HighsModelStatus last_status = modelstatus_;
  modelstatus_ = HighsModelStatus::kNotset;
  max_submip_level = std::max(submip_level, max_submip_level);
  // Start the timer local to HighsMipSolver - independent of the
  // timer passed from Highs as a pointer that's used in
  // HighsProfiling
  this->timer_.start();
  improving_solution_file_ = nullptr;
  if (!submip && options_mip_->mip_improving_solution_file != "")
    improving_solution_file_ = fopen(
        options_mip_->mip_improving_solution_file.c_str(), again ? "a" : "w");

  std::unique_ptr<HighsMipSolverData> last_run;
  if (again) {
    last_run = std::move(mipdata_);
    model_ = orig_model_;
    if (!haveFeasibleSolution()) {
      solution_.clear();
      solution_objective_ = kHighsInf;
    }
    last_objective_ = solution_objective_;
    // Do not give up as early if the last run has no result to fall back on
    const int64_t min_nodes =
        last_status == HighsModelStatus::kSolveError ? 1000 : 100;
    max_nodes_without_better_ =
        last_run->num_nodes + std::max(min_nodes, last_run->num_nodes);
    // A restart that solves the model leaves pointers to its own data
    rootbasis = nullptr;
    pscostinit = nullptr;
  }
  mipdata_ = decltype(mipdata_)(new HighsMipSolverData(*this));
  for (HighsInt iLp = 0; iLp < static_cast<HighsInt>(mipdata_->lps.size());
       iLp++)
    mipdata_->lps[iLp].setProfiling(this->profiling_);
  assert(profiling_);
  // The solve time clock shouldn't be running on entry
  assert(!profiling_->running(kSolveTime));
  profiling_->start(kPresolveTime);
  profiling_->start(kMipClockInit);
  mipdata_->init();
  if (last_run) mipdata_->continueCounts(*last_run);
  last_run.reset();
#ifdef HIGHS_DEBUGSOL
  mipdata_->debugSolution.activate();
  bool debugSolActive = false;
  std::swap(mipdata_->debugSolution.debugSolActive, debugSolActive);
#endif
  profiling_->stop(kMipClockInit);
  profiling_->start(kMipClockRunPresolve);
  mipdata_->mergeColumns = !submip && options_mip_->mip_merge_columns;
  presolveKeepingSymmetry(options_mip_->presolve_reduction_limit);
  profiling_->stop(kMipClockRunPresolve);
  profiling_->stop(kPresolveTime);
  if (profiling_->mip_ && !submip)
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - completed presolve\n", timer_.read());
  if (modelstatus_ == HighsModelStatus::kNotset) {
    // Time limit has been reached (in presolve)
    if (mipdata_->presolve_status == HighsPresolveStatus::kTimeout
        // I think this is a legacy timeout check dataing from before there was
        // a timeout in presolve
        //
        // || timer_.read() >= options_mip_->time_limit
    ) {
      modelstatus_ = HighsModelStatus::kTimeLimit;
    } else if (mipdata_->presolve_status == HighsPresolveStatus::kOutOfMemory ||
               mipdata_->presolve_status == HighsPresolveStatus::kException ||
               mipdata_->presolve_status ==
                   HighsPresolveStatus::kMatrixValueError) {
      // Handle failures in presolve
      if (mipdata_->presolve_status == HighsPresolveStatus::kOutOfMemory) {
        modelstatus_ = HighsModelStatus::kMemoryLimit;
      } else {
        modelstatus_ = HighsModelStatus::kPresolveError;
      }
    }
  }
  if (modelstatus_ != HighsModelStatus::kNotset) {
    HighsModelStatus presolveStatus = modelstatus_;
    if (presolveStatus == HighsModelStatus::kInfeasible &&
        solution_objective_ != kHighsInf &&
        bound_violation_ <= options_mip_->mip_feasibility_tolerance &&
        integrality_violation_ <= options_mip_->mip_feasibility_tolerance &&
        row_violation_ <= options_mip_->mip_feasibility_tolerance) {
      // Fix for cases such as #3118(a) when the MIP is found
      // infeasible in presolve, but a start solution is feasible
      // within the tolerances
      presolveStatus = HighsModelStatus::kOptimal;
    }
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "Presolve: %s\n",
                 utilModelStatusToString(presolveStatus).c_str());
    if (modelstatus_ == HighsModelStatus::kOptimal) {
      // Model has been reduced to empty in presolve, so optimality
      // has been deduced
      mipdata_->lower_bound = 0;
      mipdata_->upper_bound = 0;
      double solution_objective = mipdata_->transformNewIntegerFeasibleSolution(
          std::vector<double>(), 0);
      if (solution_objective == kHighsInf) {
        // Solution is not feasible (due to an error in presolve) so
        // don't return a model status of HighsModelStatus::kOptimal!
        modelstatus_ = HighsModelStatus::kSolveError;
      } else {
        // Set solution_objective = -kHighsInf, which ensures that the
        // incumbent is viewed as an improving solution in
        // saveReportMipSolution
        solution_objective = -kHighsInf;
      }
      // Pass solution_objective as new_upper_limit
      mipdata_->saveReportMipSolution(solution_objective);
    }
    cleanupSolve();
    return;
  }

  profiling_->start(kSolveTime);
  if (profiling_->mip_ && !submip)
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - starting  setup\n", timer_.read());
  profiling_->start(kMipClockRunSetup);
#ifdef HIGHS_DEBUGSOL
  mipdata_->debugSolution.debugSolActive = debugSolActive;
#endif
  mipdata_->runSetup();
  profiling_->stop(kMipClockRunSetup);
  if (profiling_->mip_ && !submip)
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - completed setup\n", timer_.read());
  if (mipdata_->getDomain().infeasible()) {
    cleanupSolve();
    return;
  }
  // Initialise master worker.
  mipdata_->workers.emplace_back(
      *this, &mipdata_->getLp(), &mipdata_->getDomain(),
      &mipdata_->getCutPool(), &mipdata_->getConflictPool(),
      &mipdata_->getPseudoCost());

  HighsMipWorker& master_worker = mipdata_->workers[0];

restart:
  if (modelstatus_ == HighsModelStatus::kNotset) {
    // Check limits have not been reached before evaluating root node
    if (mipdata_->checkLimits()) {
      cleanupSolve();
      return;
    }
    // Possibly query existence of an external solution
    if (!submip)
      mipdata_->queryExternalSolution(
          solution_objective_, kExternalMipSolutionQueryOriginAfterSetup);

    // Apply the trivial heuristics
    profiling_->start(kMipClockTrivialHeuristics);
    HighsModelStatus returned_model_status = mipdata_->trivialHeuristics();
    profiling_->stop(kMipClockTrivialHeuristics);
    if (modelstatus_ == HighsModelStatus::kNotset &&
        returned_model_status == HighsModelStatus::kInfeasible) {
      // trivialHeuristics can spot trivial infeasibility, so act on it
      modelstatus_ = returned_model_status;
      cleanupSolve();
      return;
    }
    // Apply the feasibility jump heuristic (if enabled)
    if (options_mip_->mip_heuristic_run_feasibility_jump) {
      profiling_->start(kMipClockFeasibilityJump);
      HighsModelStatus returned_model_status = mipdata_->feasibilityJump();
      profiling_->stop(kMipClockFeasibilityJump);
      if (modelstatus_ == HighsModelStatus::kNotset &&
          returned_model_status == HighsModelStatus::kInfeasible) {
        // feasibilityJump can spot trivial infeasibility, so act on it
        modelstatus_ = returned_model_status;
        cleanupSolve();
        return;
      }
    }
    // End of pre-root-node heuristics
    if (profiling_->mip_ && !submip)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "MIP-Timing: %11.2g - starting evaluate root node\n",
                   timer_.read());
    profiling_->start(kMipClockEvaluateRootNode);
    mipdata_->evaluateRootNode(master_worker);
    profiling_->stop(kMipClockEvaluateRootNode);
    if (this->terminate()) {
      modelstatus_ = this->terminationStatus();
      cleanupSolve();
      return;
    }
    if (profiling_->mip_ && !submip)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "MIP-Timing: %11.2g - completed evaluate root node\n",
                   timer_.read());
    // age 5 times to remove stored but never violated cuts after root
    // separation
    profiling_->start(kMipClockPerformAging0);
    mipdata_->getCutPool().performAging();
    mipdata_->getCutPool().performAging();
    mipdata_->getCutPool().performAging();
    mipdata_->getCutPool().performAging();
    mipdata_->getCutPool().performAging();
    profiling_->stop(kMipClockPerformAging0);
  }
  if (mipdata_->nodequeue.empty() || mipdata_->checkLimits()) {
    cleanupSolve();
    return;
  }

  mipdata_->updateLowerBound(mipdata_->nodequeue.getBestLowerBound());
  mipdata_->printDisplayLine();

  HighsTreeSearch search(*this);
  if (search.run() == HighsTreeSearch::Outcome::kRestart) goto restart;

  cleanupSolve();
}

bool HighsMipSolver::haveFeasibleSolution() const {
  const double tolerance = options_mip_->mip_feasibility_tolerance;
  return solution_objective_ != kHighsInf && bound_violation_ <= tolerance &&
         integrality_violation_ <= tolerance && row_violation_ <= tolerance;
}

HighsModelStatus HighsMipSolver::statusWithRay() const {
  // A solution that misses a row by more than the tolerance, and only has the
  // room for the rounding errors of its large terms, does not show that the
  // model has a feasible point
  bool feasible = haveFeasibleSolution();
  if (feasible) {
    const HighsLp& lp = *orig_model_;
    std::vector<double> row_value;
    calculateRowValuesQuad(lp, solution_, row_value);
    for (HighsInt i = 0; feasible && i != lp.num_row_; ++i)
      feasible =
          mipRowFeasible(lp.row_lower_[i], row_value[i], lp.row_upper_[i],
                         options_mip_->mip_feasibility_tolerance);
  }
  return feasible ? HighsModelStatus::kUnbounded
                  : HighsModelStatus::kUnboundedOrInfeasible;
}

bool HighsMipSolver::improvedOnLastRun() const {
  return haveFeasibleSolution() && solution_objective_ != last_objective_;
}

bool HighsMipSolver::droppedBetterSolution() const {
  return mipdata_->clearlyBetter(mipdata_->dropped_objective - model_->offset_,
                                 mipdata_->upper_bound);
}

bool HighsMipSolver::resultInDoubt() const {
  if (options_mip_->presolve == kHighsOffString || !mipdata_->numDroppedSols)
    return false;
  return modelstatus_ == HighsModelStatus::kSolveError ||
         modelstatus_ == HighsModelStatus::kInfeasible ||
         (modelstatus_ == HighsModelStatus::kOptimal &&
          droppedBetterSolution());
}

// Whether the bounds that the rows imply leave no point, even if each row, each
// bound and each integer value may be missed by the tolerance
static bool propagationProvesInfeasible(const HighsLp& lp,
                                        const double tolerance) {
  const HighsInt max_passes = 20;
  const HighsSparseMatrix& matrix = lp.a_matrix_;
  assert(matrix.isColwise());
  // The tolerance, and the rounding errors of values of this size. The default
  // tolerance alone does not change a double above 2e10
  auto room = [&](const double size) { return tolerance + 1e-14 * size; };
  // The bound of a column that values from `value` on allow. A value of an
  // integer column is within the tolerance of an integer
  auto widestLower = [&](HighsInt col, double value) {
    if (lp.integrality_[col] == HighsVarType::kInteger)
      value = std::ceil(value - room(std::fabs(value)));
    return value - room(std::fabs(value));
  };
  auto widestUpper = [&](HighsInt col, double value) {
    if (lp.integrality_[col] == HighsVarType::kInteger)
      value = std::floor(value + room(std::fabs(value)));
    return value + room(std::fabs(value));
  };
  std::vector<double> lower(lp.num_col_);
  std::vector<double> upper(lp.num_col_);
  for (HighsInt col = 0; col < lp.num_col_; ++col) {
    lower[col] = widestLower(col, lp.col_lower_[col] - tolerance);
    upper[col] = widestUpper(col, lp.col_upper_[col] + tolerance);
    if (lower[col] > upper[col]) return true;
  }
  const std::vector<double> no_lower(lp.num_col_, -kHighsInf);
  const std::vector<double> no_upper(lp.num_col_, kHighsInf);
  const std::vector<HighsInt> no_source(lp.num_col_, -1);
  HighsLinearSumBounds activity;
  activity.setNumSums(lp.num_row_);
  activity.setBoundArrays(lower.data(), upper.data(), no_lower.data(),
                          no_upper.data(), no_source.data(), no_source.data());
  for (HighsInt col = 0; col < lp.num_col_; ++col)
    for (HighsInt el = matrix.start_[col]; el < matrix.start_[col + 1]; ++el)
      activity.add(matrix.index_[el], col, matrix.value_[el]);
  // The largest activity that the upper side of a row allows, and the smallest
  // that its lower side allows, next to an activity of the given size
  auto widestRowUpper = [&](const HighsInt row, const double value) {
    const double side = lp.row_upper_[row];
    return side + room(std::fabs(side) + std::fabs(value));
  };
  auto widestRowLower = [&](const HighsInt row, const double value) {
    const double side = lp.row_lower_[row];
    return side - room(std::fabs(side) + std::fabs(value));
  };
  auto rowInfeasible = [&](const HighsInt row) {
    const double min_activity = activity.getSumLower(row);
    const double max_activity = activity.getSumUpper(row);
    return min_activity > widestRowUpper(row, min_activity) ||
           max_activity < widestRowLower(row, max_activity);
  };
  for (HighsInt row = 0; row < lp.num_row_; ++row)
    if (rowInfeasible(row)) return true;

  bool changed = true;
  for (HighsInt pass = 0; changed && pass < max_passes; ++pass) {
    changed = false;
    for (HighsInt col = 0; col < lp.num_col_; ++col) {
      const HighsInt from_el = matrix.start_[col];
      const HighsInt to_el = matrix.start_[col + 1];
      double new_lower = -kHighsInf;
      double new_upper = kHighsInf;
      for (HighsInt el = from_el; el < to_el; ++el) {
        const HighsInt row = matrix.index_[el];
        const double value = matrix.value_[el];
        const double min_rest = activity.getResidualSumLower(row, col, value);
        const double max_rest = activity.getResidualSumUpper(row, col, value);
        const double at_most =
            (widestRowUpper(row, min_rest) - min_rest) / value;
        const double at_least =
            (widestRowLower(row, max_rest) - max_rest) / value;
        new_lower = std::max(new_lower, std::min(at_least, at_most));
        new_upper = std::min(new_upper, std::max(at_least, at_most));
      }
      new_lower = widestLower(col, new_lower);
      new_upper = widestUpper(col, new_upper);
      if (std::max(new_lower, lower[col]) > std::min(new_upper, upper[col]))
        return true;
      // Leave out small changes
      const double range = upper[col] - lower[col];
      const double min_change =
          range < kHighsInf ? std::max(1e-3 * range, 10 * tolerance) : 0;
      const double old_lower = lower[col];
      const double old_upper = upper[col];
      const bool lower_changed = new_lower > old_lower + min_change;
      const bool upper_changed = new_upper < old_upper - min_change;
      if (lower_changed) {
        lower[col] = new_lower;
        for (HighsInt el = from_el; el < to_el; ++el)
          activity.updatedVarLower(matrix.index_[el], col, matrix.value_[el],
                                   old_lower);
      }
      if (upper_changed) {
        upper[col] = new_upper;
        for (HighsInt el = from_el; el < to_el; ++el)
          activity.updatedVarUpper(matrix.index_[el], col, matrix.value_[el],
                                   old_upper);
      }
      if (!lower_changed && !upper_changed) continue;
      changed = true;
      for (HighsInt el = from_el; el < to_el; ++el)
        if (rowInfeasible(matrix.index_[el])) return true;
    }
  }
  return false;
}

bool HighsMipSolver::infeasibleInDoubt() const {
  assert(!submip && options_mip_->objective_bound == kHighsInf);
  // After a restart, infeasible can mean that there is no better solution
  if (options_mip_->presolve == kHighsOffString ||
      mipdata_->presolve_status != HighsPresolveStatus::kInfeasible ||
      mipdata_->numRestarts > 0)
    return false;
  if (haveFeasibleSolution()) return true;
  // This takes much less time than presolve, and settles most infeasible models
  if (propagationProvesInfeasible(*orig_model_,
                                  options_mip_->mip_feasibility_tolerance))
    return false;
  // Nothing but the status of this presolve is used
  HighsOptions options = *options_mip_;
  options.output_flag = false;
  options.mip_feasibility_tolerance =
      std::max(100 * options.mip_feasibility_tolerance, 1e-4);
  options.time_limit -= timer_.read();
  HighsCallback callback(nullptr);
  HighsMipSolver solver(callback, options, *orig_model_, HighsSolution());
  solver.setProfiling(profiling_);
  timer_.start();
  solver.timer_.start();
  solver.runMipPresolve(options.presolve_reduction_limit);
  timer_.stop();
  // Without the time to finish it, there is no doubt
  return solver.getPresolveStatus() != HighsPresolveStatus::kInfeasible &&
         timer_.read() < options_mip_->time_limit;
}

void HighsMipSolver::cleanupSolve() {
  for (HighsMipWorker& worker : mipdata_->workers) {
    assert(worker.solutions_.empty());
  }
  if (mipdata_->terminatorActive()) {
    if (mipdata_->terminatorTerminated()) {
      // Indicate that this instance has been interrupted
      modelstatus_ = HighsModelStatus::kHighsInterrupt;
    } else if (!submip) {
      // When sub-MIPs call cleanupSolve(), they generally don't have
      // a termination criterion for the whole MIP solver
      //
      // Possibly allow sub-MIPs to terminate if the time limit is
      // reached
      //
      // No other instance has terminated, so terminate
      mipdata_->terminatorTerminate();
    }
  }

  // What the root did if there was no round after it
  if (!mipdata_->workers.empty())
    mipdata_->telemetry.payoffs.take(mipdata_->workers[0].payoffs);
  mipdata_->updateTelemetry();

  // Force a final logging line
  mipdata_->printDisplayLine(kSolutionSourceCleanup);
  // Stop the solve clock - which won't be running if presolve
  // determines the model status
  if (profiling_->running(kSolveTime)) profiling_->stop(kSolveTime);
  // Need to complete the calculation of P-D integral, checking for NO
  // gap change
  mipdata_->updatePrimalDualIntegral(
      mipdata_->lower_bound, mipdata_->lower_bound, mipdata_->upper_bound,
      mipdata_->upper_bound, false);
  profiling_->start(kPostsolveTime);

  if (mipdata_->unbounded_node_found.load(std::memory_order_relaxed) &&
      (modelstatus_ == HighsModelStatus::kNotset ||
       modelstatus_ == HighsModelStatus::kInfeasible)) {
    modelstatus_ = statusWithRay();
    mipdata_->lower_bound = -kHighsInf;
  }

  bool havesolution = solution_objective_ != kHighsInf;
  bool feasible;
  if (havesolution) {
    feasible =
        bound_violation_ <= options_mip_->mip_feasibility_tolerance &&
        integrality_violation_ <= options_mip_->mip_feasibility_tolerance &&
        row_violation_ <= options_mip_->mip_feasibility_tolerance;
    if (feasible && mipdata_->upper_bound == kHighsInf) {
      // Fix for cases such as #3118(a) when the MIP is found
      // infeasible in presolve, but a start solution is feasible
      // within the tolerances
      const bool from_cleanup_solve = true;
      mipdata_->checkAddSolution(from_cleanup_solve);
      if (modelstatus_ == HighsModelStatus::kInfeasible &&
          mipdata_->upper_bound != kHighsInf) {
        mipdata_->lower_bound = mipdata_->upper_bound;
      }
    }
  } else {
    feasible = false;
  }

  dual_bound_ = mipdata_->lower_bound;
  // After an error in the presolve of a restart, the objective function is that
  // of the model before it, and the lower bound has the offset after it
  if (mipdata_->objectiveFunction.isIntegral() &&
      modelstatus_ != HighsModelStatus::kSolveError) {
    double rounded_lower_bound =
        std::ceil(
            (mipdata_->lower_bound - mipdata_->integralObjectiveTolerance()) *
            mipdata_->objectiveFunction.integralScale()) /
        mipdata_->objectiveFunction.integralScale();
    dual_bound_ = std::max(dual_bound_, rounded_lower_bound);
  }
  dual_bound_ += model_->offset_;
  const bool optimal =
      feasible && (modelstatus_ == HighsModelStatus::kNotset ||
                   modelstatus_ == HighsModelStatus::kInfeasible);
  // The lower bound leaves out the part of the reduced model in which a
  // solution was dropped, but the model may have solutions there. They are no
  // better than the dropped one. If that makes it doubtful whether the
  // incumbent is optimal, then solveMip looks for a better one
  if (!submip && options_mip_->presolve != kHighsOffString &&
      !(optimal && droppedBetterSolution()))
    dual_bound_ = std::min(dual_bound_, mipdata_->dropped_objective);
  primal_bound_ = mipdata_->upper_bound + model_->offset_;
  node_count_ = mipdata_->num_nodes;
  total_lp_iterations_ = mipdata_->total_lp_iterations;
  discarded_nodes_ = mipdata_->discarded_nodes;
  discarded_lp_iterations_ = mipdata_->discarded_lp_iterations;
  discarded_heuristic_lp_iterations_ =
      mipdata_->discarded_heuristic_lp_iterations;
  discarded_sepa_lp_iterations_ = mipdata_->discarded_sepa_lp_iterations;
  dual_bound_ = std::min(dual_bound_, primal_bound_);
  primal_dual_integral_ = mipdata_->primal_dual_integral.value;

  // adjust objective sense in case of maximization problem
  if (orig_model_->sense_ == ObjSense::kMaximize) {
    dual_bound_ = -dual_bound_;
    primal_bound_ = -primal_bound_;
  }

  if (optimal)
    modelstatus_ = HighsModelStatus::kOptimal;
  else if (modelstatus_ == HighsModelStatus::kNotset)
    modelstatus_ = HighsModelStatus::kInfeasible;

  profiling_->stop(kPostsolveTime);
  timer_.stop();

  computeGap();

  //
  if (options_mip_->output_flag) {
    // solutionstatus is only used in solvingReport, but depends on
    // values of havesolution and feasible that are local to
    // HighsMipSolver::cleanupSolve
    const std::string solutionstatus =
        havesolution ? (feasible ? "feasible" : "infeasible") : "-";
    solvingReport(solutionstatus);
    mipdata_->telemetry.log(options_mip_->log_options);
  }

  assert(modelstatus_ != HighsModelStatus::kNotset);

  if (improving_solution_file_ != nullptr) fclose(improving_solution_file_);
}

void HighsMipSolver::computeGap() {
  gap_ = fabs(primal_bound_ - dual_bound_);
  if (primal_bound_ == 0.0)
    gap_ = dual_bound_ == 0.0 ? 0.0 : kHighsInf;
  else if (primal_bound_ != kHighsInf)
    gap_ = fabs(primal_bound_ - dual_bound_) / fabs(primal_bound_);
  else
    gap_ = kHighsInf;
}

void HighsMipSolver::returnAfterException() {
  // The exception can have left mipdata_ halfway through any change, so take
  // no bound from it: the incumbent in the original space and
  // global_lower_bound_ are right at all times
  const double tolerance = options_mip_->mip_feasibility_tolerance;
  if (solution_objective_ != kHighsInf &&
      !(bound_violation_ <= tolerance && integrality_violation_ <= tolerance &&
        row_violation_ <= tolerance))
    solution_objective_ = kHighsInf;

  const double sense = static_cast<double>(orig_model_->sense_);
  primal_bound_ = solution_objective_ != kHighsInf ? sense * solution_objective_
                                                   : kHighsInf;
  dual_bound_ = std::min(global_lower_bound_, primal_bound_);
  // As in cleanupSolve, the model may have solutions where presolve led to one
  // that was dropped
  if (mipdata_ && options_mip_->presolve != kHighsOffString)
    dual_bound_ = std::min(dual_bound_, mipdata_->dropped_objective);
  if (orig_model_->sense_ == ObjSense::kMaximize) {
    dual_bound_ = -dual_bound_;
    primal_bound_ = -primal_bound_;
  }
  computeGap();

  node_count_ = mipdata_ ? mipdata_->num_nodes : 0;
  total_lp_iterations_ = mipdata_ ? mipdata_->total_lp_iterations : 0;
  discarded_nodes_ = mipdata_ ? mipdata_->discarded_nodes : 0;
  discarded_lp_iterations_ = mipdata_ ? mipdata_->discarded_lp_iterations : 0;
  discarded_heuristic_lp_iterations_ =
      mipdata_ ? mipdata_->discarded_heuristic_lp_iterations : 0;
  discarded_sepa_lp_iterations_ =
      mipdata_ ? mipdata_->discarded_sepa_lp_iterations : 0;
  primal_dual_integral_ = mipdata_ ? mipdata_->primal_dual_integral.value : 0;

  // Returning the solution allocates
  mipdata_.reset();
}

void HighsMipSolver::solvingReport(const std::string& solutionstatus) const {
  std::array<char, 128> gapString =
      getGapString(gap_, primal_bound_, options_mip_);

  bool timeless_log = options_mip_->timeless_log;
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "\nSolving report\n");
  if (this->orig_model_->model_name_.length())
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "  Model             %s\n",
                 this->orig_model_->model_name_.c_str());
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "  Status            %s\n",
               utilModelStatusToString(modelstatus_).c_str());
  if (modelstatus_ != HighsModelStatus::kSolveError &&
      modelstatus_ != HighsModelStatus::kMemoryLimit &&
      modelstatus_ != HighsModelStatus::kPresolveError) {
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "  Primal bound      %.12g\n"
                 "  Dual bound        %.12g\n"
                 "  Gap               %s\n",
                 primal_bound_, dual_bound_, gapString.data());
    if (!timeless_log)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "  P-D integral      %.2f\n",
                   mipdata_->primal_dual_integral.value);
  }
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "  Solution status   %s\n", solutionstatus.c_str());
  if (solutionstatus != "-") {
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "                    %.12g (objective)\n",
                 solution_objective_);
    if (bound_violation_)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "                    %.12g (variable bound violation)\n",
                   bound_violation_);
    if (row_violation_)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "                    %.12g (constraint bound violation)\n",
                   row_violation_);
    if (integrality_violation_)
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "                    %.12g (integrality violation)\n",
                   integrality_violation_);
  }
  if (!timeless_log) {
    auto callRecord = [&](HighsInt clock) {
      double mip_time = profiling_->read(clock, kMipRecord);
      double submip_time = profiling_->read(clock, kSubMipRecord);
      HighsInt mip_calls = profiling_->numCall(clock, kMipRecord);
      HighsInt submip_calls = profiling_->numCall(clock, kSubMipRecord);
      double total_time = mip_time + submip_time;
      // Only log postsolve if it's written as nonzero
      highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                   "                    %.2f (%s)\n", total_time,
                   profiling_->name[clock].c_str());
      if (mip_calls > 1 || submip_calls > 0) {
        highsLogUser(
            options_mip_->log_options, HighsLogType::kInfo,
            "                        MIP    time [calls] = %.2f [%d]\n",
            mip_time, int(mip_calls));
        if (submip_calls > 0)
          highsLogUser(
              options_mip_->log_options, HighsLogType::kInfo,
              "                        subMIP time [calls] = %.2f [%d]\n",
              submip_time, int(submip_calls));
      }
    };
    double total = timer_.read();
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "  Timing            %.2f\n", total);
    callRecord(kPresolveTime);
    callRecord(kSolveTime);
    callRecord(kPostsolveTime);
  }
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "  Max sub-MIP depth %d\n"
               "  Nodes             %llu\n",
               int(max_submip_level), (long long unsigned)mipdata_->num_nodes);
  if (mipdata_->total_repair_lp) {
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "  Repair LPs        %llu (%llu feasible; %llu iterations)\n",
                 (long long unsigned)mipdata_->total_repair_lp,
                 (long long unsigned)mipdata_->total_repair_lp_feasible,
                 (long long unsigned)mipdata_->total_repair_lp_iterations);
  } else {
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "  Repair LPs        0\n");
  }
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "  LP iterations     %llu\n",
               (long long unsigned)mipdata_->total_lp_iterations);
  if (mipdata_->total_lp_iterations)
    highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
                 "                    %llu (strong br.)\n"
                 "                    %llu (separation)\n"
                 "                    %llu (heuristics)\n",
                 (long long unsigned)mipdata_->sb_lp_iterations,
                 (long long unsigned)mipdata_->sepa_lp_iterations,
                 (long long unsigned)mipdata_->heuristic_lp_iterations);
}

// Only called in Highs::runPresolve and infeasibleInDoubt
void HighsMipSolver::runMipPresolve(const HighsInt presolve_reduction_limit) {
  mipdata_ = decltype(mipdata_)(new HighsMipSolverData(*this));
  mipdata_->init();
  presolveKeepingSymmetry(presolve_reduction_limit);
}

void HighsMipSolver::presolveKeepingSymmetry(
    const HighsInt presolve_reduction_limit) {
  if (mipdata_->runMipPresolve(presolve_reduction_limit)) return;
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "Aggregator loses the symmetry of the model: presolving again "
               "without it\n");
  // Presolve changes the model, clique table, implications and domain, so
  // start from the original model with new data
  model_ = orig_model_;
  const bool merge_columns = mipdata_->mergeColumns;
  mipdata_ = decltype(mipdata_)(new HighsMipSolverData(*this));
  for (HighsLpRelaxation& lp : mipdata_->lps) lp.setProfiling(profiling_);
  mipdata_->init();
  mipdata_->aggregatorLosesSymmetry = true;
  mipdata_->mergeColumns = merge_columns;
  mipdata_->runMipPresolve(presolve_reduction_limit);
}

const HighsLp& HighsMipSolver::getPresolvedModel() const {
  return mipdata_->presolvedModel;
}

HighsPresolveStatus HighsMipSolver::getPresolveStatus() const {
  return mipdata_->presolve_status;
}

presolve::HighsPostsolveStack HighsMipSolver::getPostsolveStack() const {
  return mipdata_->postSolveStack;
}

void HighsMipSolver::callbackGetCutPool() const {
  assert(callback_->user_callback);
  assert(callback_->callbackActive(kCallbackMipGetCutPool));
  callback_->clearHighsCallbackOutput();
  HighsCallbackOutput& data_out = callback_->data_out;

  HighsSparseMatrix cut_matrix;
  mipdata_->getLp().getCutPool(data_out.cutpool_num_col,
                               data_out.cutpool_num_cut, data_out.cutpool_lower,
                               data_out.cutpool_upper, cut_matrix);

  // take ownership
  data_out.cutpool_start = std::move(cut_matrix.start_);
  data_out.cutpool_index = std::move(cut_matrix.index_);
  data_out.cutpool_value = std::move(cut_matrix.value_);

  const bool interrupt = mipdata_->interruptFromCallbackWithData(
      kCallbackMipGetCutPool, solution_objective_, "MIP cut pool");
  assert(!interrupt);
}

std::array<char, 128> getGapString(const double gap_,
                                   const double primal_bound_,
                                   const HighsOptions* options_mip_) {
  std::array<char, 128> gapString = {};
  if (gap_ == kHighsInf)
    std::strcpy(gapString.data(), "inf");
  else {
    auto gapValString = highsGapToString(gap_);
    double gapTol = options_mip_->mip_rel_gap;

    if (options_mip_->mip_abs_gap > options_mip_->mip_feasibility_tolerance) {
      gapTol = primal_bound_ == 0.0
                   ? kHighsInf
                   : std::max(gapTol,
                              options_mip_->mip_abs_gap / fabs(primal_bound_));
    }

    if (gapTol == 0.0)
      std::snprintf(gapString.data(), gapString.size(), "%s%%",
                    gapValString.data());
    else if (gapTol != kHighsInf) {
      auto gapTolString = highsGapToString(gapTol);
      std::snprintf(gapString.data(), gapString.size(),
                    "%s%% (tolerance: %s%%)", gapValString.data(),
                    gapTolString.data());
    } else
      std::snprintf(gapString.data(), gapString.size(), "%s%% (tolerance: inf)",
                    gapValString.data());
  }

  return gapString;
}

bool HighsMipSolver::solutionFeasible(const HighsLp* lp,
                                      const std::vector<double>& col_value,
                                      const std::vector<double>* pass_row_value,
                                      MipViolation& violation,
                                      HighsCDouble& obj) const {
  violation.clear();
  double& bound_violation = violation.bound_violation;
  double& integrality_violation = violation.integrality_violation;
  double& row_violation = violation.row_violation;
  HighsInt& num_bound_violations = violation.num_bound_violations;
  HighsInt& num_integrality_violations = violation.num_integrality_violations;
  HighsInt& num_row_violations = violation.num_row_violations;
  HighsInt& col_of_max_bound_violation = violation.col_of_max_bound_violation;
  HighsInt& col_of_max_integrality_violation =
      violation.col_of_max_integrality_violation;
  HighsInt& row_of_max_row_violation = violation.row_of_max_row_violation;
  assert(bound_violation == 0);
  assert(integrality_violation == 0);
  assert(row_violation == 0);
  assert(num_bound_violations == 0);
  assert(num_integrality_violations == 0);
  assert(num_row_violations == 0);
  assert(col_of_max_bound_violation == -1);
  assert(col_of_max_integrality_violation == -1);
  assert(row_of_max_row_violation == -1);
  const double mip_feasibility_tolerance =
      options_mip_->mip_feasibility_tolerance;

  obj = lp->offset_;

  if (kAllowDeveloperAssert)
    assert(col_value.size() == static_cast<size_t>(lp->num_col_));

  // Lambda to update violation record
  auto updateViolation = [&](double v, HighsInt index, HighsInt& num,
                             double& max_v, HighsInt& max_index) {
    if (v <= 0) return;
    if (v > mip_feasibility_tolerance) num++;
    if (v > max_v) {
      max_v = v;
      max_index = index;
    }
  };

  auto updatePrimalViolation = [&](double value, double lower, double upper,
                                   HighsInt index, HighsInt& num, double& max_v,
                                   HighsInt& max_index) {
    double primal_infeasibility;
    if (value < lower - mip_feasibility_tolerance) {
      primal_infeasibility = lower - value;
    } else if (value > upper + mip_feasibility_tolerance) {
      primal_infeasibility = value - upper;
    } else {
      return;
    }
    updateViolation(primal_infeasibility, index, num, max_v, max_index);
  };

  auto updatePrimalViolationCol = [&](double value, HighsInt index) {
    updatePrimalViolation(value, lp->col_lower_[index], lp->col_upper_[index],
                          index, num_bound_violations, bound_violation,
                          col_of_max_bound_violation);
  };

  auto updatePrimalViolationRow = [&](double value, HighsInt index) {
    updatePrimalViolation(value, lp->row_lower_[index], lp->row_upper_[index],
                          index, num_row_violations, row_violation,
                          row_of_max_row_violation);
  };

  // Check column integrality and feasibility
  for (HighsInt i = 0; i != lp->num_col_; ++i) {
    const double value = col_value[i];
    obj += static_cast<HighsCDouble>(lp->col_cost_[i]) * value;
    if (lp->integrality_[i] == HighsVarType::kInteger)
      updateViolation(fractionality(value), i, num_integrality_violations,
                      integrality_violation, col_of_max_integrality_violation);
    updatePrimalViolationCol(value, i);
  }

  // Check row feasibility if there is a positive number of rows
  //
  // If there are no rows and pass_row_value is nullptr, then
  // row_value_p is also nullptr since row_value is not resized
  if (lp->num_row_ > 0) {
    std::vector<double> row_value;
    if (pass_row_value) {
      if (kAllowDeveloperAssert)
        assert((*pass_row_value).size() == static_cast<size_t>(lp->num_row_));
    } else {
      calculateRowValuesQuad(*lp, col_value, row_value);
    }
    const double* row_value_p =
        pass_row_value ? (*pass_row_value).data() : row_value.data();
    assert(row_value_p);

    std::vector<double> rounding_errors;
    for (HighsInt i = 0; i != lp->num_row_; ++i)
      if (!mipRowFeasible(*lp, col_value, i, row_value_p[i],
                          mip_feasibility_tolerance, rounding_errors))
        updatePrimalViolationRow(row_value_p[i], i);
  }

  const bool feasible = bound_violation <= mip_feasibility_tolerance &&
                        integrality_violation <= mip_feasibility_tolerance &&
                        row_violation <= mip_feasibility_tolerance;
  return feasible;
}

std::vector<HighsModelStatus> HighsMipSolver::initialiseTerminatorRecord(
    HighsInt num_instance) const {
  std::vector<HighsModelStatus> record(num_instance, HighsModelStatus::kNotset);
  return record;
}

void HighsMipSolver::initialiseTerminator(HighsInt num_instance_,
                                          HighsInt my_instance_,
                                          HighsModelStatus* record_) {
  this->termination_status_ = HighsModelStatus::kNotset;
  this->terminator_.clear();
  this->terminator_.initialise(num_instance_, my_instance_, record_);
}

void HighsMipSolver::initialiseTerminator(const HighsMipSolver& mip_solver) {
  this->terminator_.clear();
  if (!mip_solver.mipdata_->terminatorActive()) return;
  assert(mip_solver.mipdata_->terminatorConcurrency() > 0);
  this->initialiseTerminator(mip_solver.mipdata_->terminatorConcurrency(),
                             mip_solver.mipdata_->terminatorMyInstance(),
                             mip_solver.terminator_.record);
}

void HighsMipSolver::setParallelLock(bool lock) const {
  if (!mipdata_->hasMultipleWorkers()) return;
  mipdata_->parallel_lock = lock;
  for (HighsConflictPool& conflictpool : mipdata_->conflictpools) {
    conflictpool.setAgeLock(lock);
  }
}

void HighsMipSolver::setProfiling(HighsProfiling* profiling) {
  assert(profiling);
  this->profiling_ = profiling;
}

void MipViolation::clear() {
  this->bound_violation = 0;
  this->integrality_violation = 0;
  this->row_violation = 0;
  this->num_bound_violations = 0;
  this->num_integrality_violations = 0;
  this->num_row_violations = 0;
  this->col_of_max_bound_violation = -1;
  this->col_of_max_integrality_violation = -1;
  this->row_of_max_row_violation = -1;
}

void MipViolation::copy(double& bound_violation_, double& row_violation_,
                        double& integrality_violation_) const {
  bound_violation_ = this->bound_violation;
  row_violation_ = this->row_violation;
  integrality_violation_ = this->integrality_violation;
}

void MipViolation::log(const HighsLogOptions& log_options,
                       const double objective_value,
                       const std::string& source) const {
  if (*(log_options.log_dev_level) > 0) {
    highsLogDev(log_options, HighsLogType::kWarning,
                "%s with objective %g has untransformed violations:\n",
                source.c_str(), objective_value);
    if (this->num_bound_violations)
      highsLogDev(log_options, HighsLogType::kWarning,
                  "   variable bound   (%d) with max of %.4g in column %d\n",
                  int(this->num_bound_violations), this->bound_violation,
                  int(this->col_of_max_bound_violation));
    if (this->num_row_violations)
      highsLogDev(log_options, HighsLogType::kWarning,
                  "   constraint bound (%d) with max of %.4g in row %d\n",
                  int(this->num_row_violations), this->row_violation,
                  int(this->row_of_max_row_violation));
    if (this->num_integrality_violations)
      highsLogDev(log_options, HighsLogType::kWarning,
                  "   integrality      (%d) with max of %.4g in column %d\n",
                  int(this->num_integrality_violations),
                  this->integrality_violation,
                  int(this->col_of_max_integrality_violation));
  } else {
    highsLogUser(
        log_options, HighsLogType::kWarning,
        "%s with objective %g has untransformed violations: "
        "variable bound = %.4g; constraint bound = %.4g; integrality = %.4g\n",
        source.c_str(), objective_value, this->bound_violation,
        this->row_violation, this->integrality_violation);
  }
}

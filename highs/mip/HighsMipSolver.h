/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef MIP_HIGHS_MIP_SOLVER_H_
#define MIP_HIGHS_MIP_SOLVER_H_

#include "Highs.h"
#include "lp_data/HighsCallback.h"
#include "lp_data/HighsOptions.h"
#include "parallel/HighsParallel.h"

struct HighsMipSolverData;
class HighsCutPool;
struct HighsPseudocostInitialization;
class HighsCliqueTable;
class HighsImplications;
class HighsSearchPolicy;

struct HighsTerminator {
  HighsInt num_instance;
  HighsInt my_instance;
  HighsModelStatus* record;
  void clear();
  void initialise(HighsInt num_instance_, HighsInt my_instance_,
                  HighsModelStatus* record_);
  HighsInt concurrency() const;
  void terminate();
  bool terminated() const;
  HighsModelStatus terminationStatus() const;
  void report(const HighsLogOptions& log_options) const;
};

struct MipViolation {
  double bound_violation;
  double integrality_violation;
  double row_violation;
  HighsInt num_bound_violations;
  HighsInt num_integrality_violations;
  HighsInt num_row_violations;
  HighsInt col_of_max_bound_violation;
  HighsInt col_of_max_integrality_violation;
  HighsInt row_of_max_row_violation;
  void clear();
  void copy(double& bound_violation_, double& row_violation_,
            double& integrality_violation_) const;
  void log(const HighsLogOptions& log_options, const double objective_value,
           const std::string& source) const;
};

class HighsMipSolver {
 public:
  HighsCallback* callback_;
  const HighsOptions* options_mip_;
  const HighsLp* model_;
  const HighsLp* orig_model_;
  HighsModelStatus modelstatus_;
  std::vector<double> solution_;
  double solution_objective_;
  double bound_violation_;
  double integrality_violation_;
  double row_violation_;
  // The best lower bound proven for the whole problem, with the offset of the
  // model it was proven on. mipdata_->lower_bound is that of the current model,
  // and a restart shifts it while presolve changes the model
  double global_lower_bound_;
  // The following are only to return data to HiGHS, and are set in
  // HighsMipSolver::cleanupSolve, or in returnAfterException
  double dual_bound_;
  double primal_bound_;
  double gap_;
  int64_t node_count_;
  int64_t total_lp_iterations_;
  int64_t discarded_nodes_;
  int64_t discarded_lp_iterations_;
  int64_t discarded_heuristic_lp_iterations_;
  int64_t discarded_sepa_lp_iterations_;
  double primal_dual_integral_;

  FILE* improving_solution_file_;
  std::vector<HighsObjectiveSolution> saved_objective_and_solution_;

  bool submip;
  HighsInt submip_level;
  HighsInt max_submip_level;
  const HighsBasis* rootbasis;
  const HighsPseudocostInitialization* pscostinit;
  const HighsCliqueTable* clqtableinit;
  const HighsImplications* implicinit;
  // Changes decisions of the search, or nullptr
  const HighsSearchPolicy* search_policy;

  std::unique_ptr<HighsMipSolverData> mipdata_;

  HighsModelStatus termination_status_;
  HighsTerminator terminator_;

  // With again, continue the time and counts of the last run, and start from
  // its solution if that is feasible. Unless the last run ended with an error,
  // give up after 100 nodes, or as many as it took if that is more, without a
  // better solution. The model status is then kUnknown
  void run(const bool again = false);

  // Sets the data to return to HiGHS after an exception ended run(), and frees
  // the memory of the solve. Allocates nothing
  void returnAfterException();

  HighsInt numCol() const { return model_->num_col_; }

  HighsInt numRow() const { return model_->num_row_; }

  HighsInt numNonzero() const { return model_->a_matrix_.numNz(); }

  const double* colCost() const { return model_->col_cost_.data(); }

  double colCost(HighsInt col) const { return model_->col_cost_[col]; }

  const double* rowLower() const { return model_->row_lower_.data(); }

  double rowLower(HighsInt col) const { return model_->row_lower_[col]; }

  const double* rowUpper() const { return model_->row_upper_.data(); }

  double rowUpper(HighsInt col) const { return model_->row_upper_[col]; }

  const HighsVarType* variableType() const {
    return model_->integrality_.data();
  }

  HighsVarType variableType(HighsInt col) const {
    return model_->integrality_[col];
  }

  // Sets gap_ from primal_bound_ and dual_bound_
  void computeGap();

  bool isColIntegral(const HighsInt col) const {
    return variableType(col) != HighsVarType::kContinuous;
  }

  bool isColInteger(const HighsInt col) const {
    return variableType(col) == HighsVarType::kInteger;
  }

  bool isColContinuous(const HighsInt col) const {
    return variableType(col) == HighsVarType::kContinuous;
  }

  HighsMipSolver(HighsCallback& callback, const HighsOptions& options,
                 const HighsLp& lp, const HighsSolution& solution,
                 bool submip = false, HighsInt submip_level = 0);

  ~HighsMipSolver();

  void setModel(const HighsLp& model) {
    model_ = &model;
    solution_objective_ = kHighsInf;
  }

  mutable HighsTimer timer_;
  HighsProfiling* profiling_ = nullptr;
  // Objective of the last improving solution that was reported
  double reported_objective_ = kHighsInf;
  // Objective of the feasible solution of the last run, and the number of nodes
  // at which this run gives up without a better one
  double last_objective_ = kHighsInf;
  int64_t max_nodes_without_better_ = std::numeric_limits<int64_t>::max();

  void cleanupSolve();
  // Whether there is a solution, and it does not violate the model
  bool haveFeasibleSolution() const;
  // The status of a model whose LP relaxation has a ray that improves the
  // objective
  HighsModelStatus statusWithRay() const;
  // Whether that is better than the solution of the last run
  bool improvedOnLastRun() const;
  // Whether a solution of the reduced model that violates the model was
  // dropped, although it is better than the incumbent by more than the gap
  bool droppedBetterSolution() const;
  // Whether such a solution leaves the model status in doubt. An error is in
  // doubt even if the solution is no better
  bool resultInDoubt() const;
  // Whether presolve found the model infeasible, but that can be a rounding
  // error: there is a feasible solution, or presolve does not find the model
  // infeasible with 100 times the feasibility tolerance, and at least 1e-4
  bool infeasibleInDoubt() const;
  void solvingReport(const std::string& solutionstatus) const;

  void runMipPresolve(const HighsInt presolve_reduction_limit);

  // presolves, again without the aggregator if that loses the symmetry
  void presolveKeepingSymmetry(const HighsInt presolve_reduction_limit);
  const HighsLp& getPresolvedModel() const;
  HighsPresolveStatus getPresolveStatus() const;
  presolve::HighsPostsolveStack getPostsolveStack() const;

  void callbackGetCutPool() const;
  bool solutionFeasible(const HighsLp* lp, const std::vector<double>& col_value,
                        const std::vector<double>* pass_row_value,
                        MipViolation& violation, HighsCDouble& obj) const;

  std::vector<HighsModelStatus> initialiseTerminatorRecord(
      HighsInt num_instance) const;
  void initialiseTerminator(HighsInt num_instance_ = 0,
                            HighsInt my_instance_ = kNoThreadInstance,
                            HighsModelStatus* record_ = nullptr);
  void initialiseTerminator(const HighsMipSolver& mip_solver);
  bool terminate() const {
    return this->termination_status_ != HighsModelStatus::kNotset;
  }
  HighsModelStatus terminationStatus() const {
    return this->termination_status_;
  }
  void setParallelLock(bool lock) const;
  void setProfiling(HighsProfiling* profiling);
  HighsInt getMaxNumWorkers() const {
    if (options_mip_->parallel == kHighsOffString || submip) {
      return 1;
    }
    return highs::parallel::num_threads();
  }
  // Whether tasks of the deterministic search can wait for each other, because
  // each of them gets a thread of its own: no other task may be open in the
  // scheduler, which holds when its first thread is here with no open task
  bool ownThreads() const {
    return !submip && !options_mip_->mip_opportunistic_search &&
           !options_mip_->mip_search_simulate_concurrency &&
           highs::parallel::thread_num() == 0 &&
           HighsTaskExecutor::getThisWorkerDeque()->getCurrentHead() == 0;
  }
};

std::array<char, 128> getGapString(const double gap_,
                                   const double primal_bound_,
                                   const HighsOptions* options_mip_);
#endif

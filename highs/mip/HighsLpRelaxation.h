/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_LP_RELAXATION_H_
#define HIGHS_LP_RELAXATION_H_

#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <utility>

#include "Highs.h"
#include "mip/HighsConflictPool.h"
#include "mip/HighsMipSolver.h"

class HighsDomain;
struct HighsCutCopy;
struct HighsCutSet;
class HighsPseudocost;
class HighsMipWorker;
struct NodeLpHook;

class HighsLpRelaxation {
 public:
  enum class Status {
    kNotSet,
    kOptimal,
    kInfeasible,
    kUnscaledDualFeasible,
    kUnscaledPrimalFeasible,
    kUnscaledInfeasible,
    kUnbounded,
    kError,
  };

 private:
  struct LpRow {
    enum Origin {
      kModel,
      kCutPool,
    };

    Origin origin;
    HighsInt index;
    HighsInt age;
    HighsInt cutpoolindex;
    // Fixed while the row is in the LP, so kept here for the separators,
    // which ask for them once per row and aggregation
    bool integral;
    double maxAbsVal;
    // Unique to the row's content in this process, kept by copies of the
    // LP. With mip_warm_install a cut row takes the id of its pool slot, so
    // every LP that adds the cut gives it the same id; a reused slot gets a
    // new one
    uint64_t id;

    void get(const HighsMipSolver& mipsolver, HighsInt& len,
             const HighsInt*& inds, const double*& vals) const;

    HighsInt getRowLen(const HighsMipSolver& mipsolver) const;

    bool isIntegral(const HighsMipSolver& mipsolver) const;

    double getMaxAbsVal(const HighsMipSolver& mipsolver) const;

    static LpRow cut(HighsInt index, HighsInt cutpoolindex, uint64_t id) {
      return LpRow{kCutPool, index, 0, cutpoolindex, false, 0.0, id};
    }
    static LpRow model(HighsInt index, uint64_t id) {
      return LpRow{kModel, index, 0, -1, false, 0.0, id};
    }
  };

  const HighsMipSolver& mipsolver;
  Highs lpsolver;

  std::vector<LpRow> lprows;

  std::vector<std::pair<HighsInt, double>> fractionalints;
  std::vector<double> dualproofvals;
  std::vector<HighsInt> dualproofinds;
  std::vector<double> dualproofbuffer;
  std::vector<double> colLbBuffer;
  std::vector<double> colUbBuffer;
  HVector row_ep;
  HighsSparseVectorSum row_ap;
  double dualproofrhs;
  bool hasdualproof;
  double objective;
  double objective_bound;
  // A basis stored by storeBasis with the ids of the rows it was taken
  // on. Search keeps checkpoints as HighsBasis, so recoverBasis knows its
  // own by their deleter
  struct Checkpoint : HighsBasis {
    // The model rows come first, with consecutive ids
    uint64_t firstModelRowId = 0;
    std::vector<uint64_t> cutIds;
    // With mip_warm_install: the pool and slot of each cut row
    std::vector<std::pair<HighsInt, HighsInt>> cutSlots;
    // Set by carryRows: a copy of each nonbasic cut row, so that a worker
    // whose pools no longer hold it can add it back, or null
    std::vector<std::shared_ptr<const HighsCutCopy>> carried;
  };
  struct CheckpointDeleter {
    void operator()(Checkpoint* checkpoint) const { delete checkpoint; }
  };
  std::shared_ptr<const HighsBasis> basischeckpoint;
  bool currentbasisstored;
  int64_t numlpiters;
  int64_t lastAgeCall;
  double avgSolveIters;
  int64_t numSolved;
  size_t epochs;
  HighsInt maxNumFractional;
  Status status;
  bool adjustSymBranchingCol;
  bool solved_first_lp;
  // Whether run() is retrying after an error, when selection mustn't
  // choose IPM again
  bool retrying_after_error = false;
  // Iterations of a root LP hand-off, added to the count of the solve that
  // follows it
  HighsInt handoff_iters = 0;
  HighsMipWorker* worker_;
  // What ~Playground() could not throw
  std::exception_ptr restore_exception;
  // The kernel for warm re-solves (mip_node_lp_kernel), the version of the rows
  // that it must hold, and whether it solved the last LP
  std::shared_ptr<NodeLpHook> nodeLp;
  int64_t nodeLpVersion = 0;
  bool nodeLpSolved = false;
  bool inStrongBranching = false;
  bool solveNodeLp();
  // Whether removeWorkerSpecificRows has left this LP, or the LP that this is a
  // copy of, unsolved. The worker of the LP itself solves it when it installs
  // its first node, beside the other workers. The worker of a copy would only
  // take over the basis, and solves it if the node brings no basis of its own
  enum class PendingSolve { kNone, kOriginal, kCopy };
  PendingSolve pendingSolve = PendingSolve::kNone;
  void solvePendingLp();

  void storeDualInfProof();

  void storeDualUBProof();

  bool checkDualProof() const;

 public:
  // The basis inverse, if the node LP kernel solved the last LP
  bool hasNodeLpInverse() const;
  const HighsInt* nodeLpBasicVariables();
  const double* nodeLpEdgeWeights() const;
  // Its rows for a list of basic variables. The kernel solves for them
  // together, so after the start every row has to be read, in the order of the
  // list
  void startNodeLpInverseRows(const std::vector<HighsInt>& vars);
  void nextNodeLpInverseRow(HVector& row_ep);

  // What an objective of the last LP proves as a lower bound: the objective
  // itself, or the bound of the certified duals if the kernel solved the LP
  double certifiedBound(double lpobjective) const;

  // Makes integer columns of a point from the node LP kernel exact integers, if
  // the point can improve on the incumbent
  void roundNodeLpPoint(std::vector<double>& point, double obj) const;

  HighsLpRelaxation(const HighsMipSolver& mip);

  HighsLpRelaxation(const HighsLpRelaxation& other);

  void setProfiling(HighsProfiling* profiling);

  void getCutPool(HighsInt& num_col, HighsInt& num_cut,
                  std::vector<double>& cut_lower,
                  std::vector<double>& cut_upper,
                  HighsSparseMatrix& cut_matrix) const;

  class Playground {
    friend class HighsLpRelaxation;
    HighsLpRelaxation* lp;
    bool iterateStored;
    bool useNodeLpKernel = false;
    HighsBasis basis;

    Playground(HighsLpRelaxation* lp) : lp(lp), iterateStored(false) {}
    void putIterate();
    void getIterate();

   public:
    Playground(Playground&& other)
        : lp(other.lp),
          iterateStored(other.iterateStored),
          useNodeLpKernel(other.useNodeLpKernel),
          basis(other.basis) {
      other.iterateStored = false;
    }

    Playground& operator=(Playground&& other) {
      std::swap(lp, other.lp);
      std::swap(iterateStored, other.iterateStored);
      std::swap(useNodeLpKernel, other.useNodeLpKernel);
      std::swap(basis, other.basis);
      return *this;
    }

    HighsLpRelaxation::Status solveLp(HighsDomain& localdom) {
      if (iterateStored) {
        lp->flushDomain(localdom);
        getIterate();
      } else {
        assert(lp->getLpSolver().getInfo().valid);
        putIterate();
        lp->flushDomain(localdom);
        iterateStored = true;
      }

      lp->inStrongBranching = true;
      const HighsLpRelaxation::Status st = lp->run(false);
      lp->inStrongBranching = false;
      return st;
    }

    Playground(const Playground& other) = delete;
    Playground& operator=(const Playground& other) = delete;

    // Restoring the iterate can run out of memory. Whether an exception is
    // already on its way doesn't say whether this one may be dropped: the task
    // may have been stolen by a thread that waits while its own exception
    // passes. So keep it for rethrowRestoreException()
    ~Playground() {
      if (!iterateStored) return;
      try {
        getIterate();
        lp->run();
        // If desired, here is the place to clear the stored iterate
      } catch (...) {
        lp->restore_exception = std::current_exception();
      }
    }
  };

  Playground playground() { return Playground(this); }

  // To be called once a playground is gone: if its iterate was not restored,
  // the LP solver has no valid one
  void rethrowRestoreException() {
    if (!restore_exception) return;
    std::exception_ptr exception;
    std::swap(exception, restore_exception);
    std::rethrow_exception(exception);
  }

  void loadModel();

  void getRow(HighsInt row, HighsInt& len, const HighsInt*& inds,
              const double*& vals) const {
    if (row < mipsolver.numRow())
      assert(lprows[row].origin == LpRow::Origin::kModel);
    else
      assert(lprows[row].origin == LpRow::Origin::kCutPool);
    lprows[row].get(mipsolver, len, inds, vals);
  }

  bool isRowIntegral(HighsInt row) const {
    assert(row < (HighsInt)lprows.size());
    assert(lprows[row].integral == lprows[row].isIntegral(mipsolver));
    return lprows[row].integral;
  }

  bool isModelRow(HighsInt row) const {
    return lprows[row].origin == LpRow::kModel;
  }

  void setAdjustSymmetricBranchingCol(bool adjustSymBranchingCol) {
    this->adjustSymBranchingCol = adjustSymBranchingCol;
  }

  void resetToGlobalDomain(const HighsDomain& globaldom);

  void computeBasicDegenerateDuals(double threshold, HighsDomain& localdom,
                                   HighsDomain& globaldom,
                                   HighsConflictPool& conflictpol,
                                   HighsPseudocost& pseudocost,
                                   bool getdualproof);

  double getAvgSolveIters() { return avgSolveIters; }

  HighsInt getRowLen(HighsInt row) const {
    return lprows[row].getRowLen(mipsolver);
  }

  double getMaxAbsRowVal(HighsInt row) const {
    assert(lprows[row].maxAbsVal == lprows[row].getMaxAbsVal(mipsolver));
    return lprows[row].maxAbsVal;
  }

  const HighsLp& getLp() const { return lpsolver.getLp(); }

  const HighsSolution& getSolution() const { return lpsolver.getSolution(); }

  // A cut's slack is bounded above by its right-hand side, and below by
  // its minimal activity; a model row's by its sides, or its activity
  // bounds where a side is infinite
  double slackUpper(HighsInt row, const HighsDomain& globaldom) const {
    const double rowupper = rowUpper(row);
    if (rowupper != kHighsInf || lprows[row].origin == LpRow::kCutPool)
      return rowupper;
    return maxRowActivity(row, globaldom);
  }

  double slackLower(HighsInt row, const HighsDomain& globaldom) const {
    if (lprows[row].origin == LpRow::kModel) {
      const double rowlower = rowLower(row);
      if (rowlower != -kHighsInf) return rowlower;
    }
    return minRowActivity(row, globaldom);
  }

  double minRowActivity(HighsInt row, const HighsDomain& globaldom) const;

  double maxRowActivity(HighsInt row, const HighsDomain& globaldom) const;

  double rowLower(HighsInt row) const {
    return lpsolver.getLp().row_lower_[row];
  }

  double rowUpper(HighsInt row) const {
    return lpsolver.getLp().row_upper_[row];
  }

  double colLower(HighsInt col, const HighsDomain& globaldom) const {
    return col < lpsolver.getLp().num_col_
               ? lpsolver.getLp().col_lower_[col]
               : slackLower(col - lpsolver.getLp().num_col_, globaldom);
  }

  double colUpper(HighsInt col, const HighsDomain& globaldom) const {
    return col < lpsolver.getLp().num_col_
               ? lpsolver.getLp().col_upper_[col]
               : slackUpper(col - lpsolver.getLp().num_col_, globaldom);
  }

  bool isColIntegral(HighsInt col) const {
    return col < lpsolver.getLp().num_col_
               ? mipsolver.isColIntegral(col)
               : isRowIntegral(col - lpsolver.getLp().num_col_);
  }

  double solutionValue(HighsInt col) const {
    return col < lpsolver.getLp().num_col_
               ? getSolution().col_value[col]
               : getSolution().row_value[col - lpsolver.getLp().num_col_];
  }

  Status getStatus() const { return status; }

  const HighsInfo& getSolverInfo() const { return lpsolver.getInfo(); }

  int64_t getNumLpIterations() const { return numlpiters; }

  // The bound that the duals of an optimal LP prove, or its objective if they
  // prove it within the tolerance that the search allows for
  double computeObjectiveBound(double lp_objective) const;

  // Whether the objective of the last LP exceeds a limit that the bound which
  // its duals prove does not exceed
  bool objectiveUnproven(double limit) const;

  // Go on from the optimal basis of the last LP for more accurate duals
  Status improveDuals(HighsDomain* domain);

  bool integerFeasible() const {
    if ((status == Status::kOptimal ||
         status == Status::kUnscaledPrimalFeasible) &&
        fractionalints.empty())
      return true;

    return false;
  }

  void setMipWorker(HighsMipWorker& worker) { worker_ = &worker; };

  double computeBestEstimate(const HighsPseudocost& ps) const;

  double computeLPDegneracy(const HighsDomain& localdomain) const;

  static bool scaledOptimal(Status status) {
    switch (status) {
      case Status::kOptimal:
      case Status::kUnscaledDualFeasible:
      case Status::kUnscaledPrimalFeasible:
      case Status::kUnscaledInfeasible:
        return true;
      default:
        return false;
    }
  }

  static bool unscaledPrimalFeasible(Status status) {
    switch (status) {
      case Status::kOptimal:
      case Status::kUnscaledPrimalFeasible:
        return true;
      default:
        return false;
    }
  }

  static bool unscaledDualFeasible(Status status) {
    switch (status) {
      case Status::kOptimal:
      case Status::kUnscaledDualFeasible:
        return true;
      default:
        return false;
    }
  }

  void recoverBasis();

  void setObjectiveLimit(double objlim = kHighsInf);

  void storeBasis();

  // Takes n consecutive row ids, unique in the process
  static uint64_t takeRowIds(uint64_t n);

  // Maps a basis stored on rows with the ids storedIds onto the current LP:
  // a kept row takes its stored status, a new row enters basic, and a
  // removed row drops out. Returns true when the result is a basis: every
  // removed row was basic and as many variables are basic as there are rows
  bool mapBasis(const HighsBasis& stored, const std::vector<uint64_t>& storedIds,
                HighsBasis& out) const;

  // How warmInstall started the LP
  enum class WarmStart { kCold, kPartial, kFull };

  // mip_warm_install: starts the LP from a basis stored by storeBasis,
  // adding the nonbasic cut rows of the basis that the LP lacks from the
  // global pool or this worker's own. kFull when every one could be added,
  // kPartial when some are gone and the basis left without them is repaired,
  // kCold (LP unchanged) when the basis is not a stored checkpoint
  WarmStart warmInstall(const std::shared_ptr<const HighsBasis>& basis);

  // mip_warm_install: a copy of a basis stored by storeBasis, with copies of
  // its nonbasic cut rows that the pools still hold, for a node stashed to
  // the queue. Any other basis is returned as it is
  std::shared_ptr<const HighsBasis> carryRows(
      const std::shared_ptr<const HighsBasis>& basis) const;

  std::shared_ptr<const HighsBasis> getStoredBasis() const {
    return basischeckpoint;
  }

  void setStoredBasis(std::shared_ptr<const HighsBasis> basis) {
    basischeckpoint = std::move(basis);
    currentbasisstored = false;
  }

  const HighsMipSolver& getMipSolver() const { return mipsolver; }

  HighsInt getNumModelRows() const { return mipsolver.numRow(); }

  HighsInt numRows() const { return lpsolver.getNumRow(); }

  HighsInt numCols() const { return lpsolver.getNumCol(); }

  HighsInt numNonzeros() const { return lpsolver.getNumNz(); }

  void addCuts(HighsCutSet& cutset);

  void performAging(bool deleteRows = false);

  void resetAges();

  void notifyCutPoolsLpCopied(HighsInt n);

  void removeObsoleteRows(bool notifyPool = true);

  void removeWorkerSpecificRows();

  void removeCuts(HighsInt ndelcuts, std::vector<HighsInt>& deletemask,
                  bool solve = true);

  // For a node without a basis to start from
  void coldInstall() { solvePendingLp(); }

  void removeCuts();

  void flushDomain(HighsDomain& domain, bool continuous = false);

  void getDualProof(const HighsInt*& inds, const double*& vals, double& rhs,
                    HighsInt& len) {
    inds = dualproofinds.data();
    vals = dualproofvals.data();
    rhs = dualproofrhs;
    len = dualproofinds.size();
  }

  bool computeDualProof(const HighsDomain& globaldomain, double upperbound,
                        std::vector<HighsInt>& inds, std::vector<double>& vals,
                        double& rhs, bool extractCliques = true) const;

  bool computeDualInfProof(const HighsDomain& globaldomain,
                           std::vector<HighsInt>& inds,
                           std::vector<double>& vals, double& rhs) const;

  Status resolveLp(HighsDomain* domain = nullptr);

  Status run(bool resolve_on_error = true);

  bool setupIpm(Highs& ipm, const bool root_handoff,
                const HighsInt simplex_iteration_count);
  void optimizeIpm(Highs& ipm, const bool use_hipo,
                   const std::atomic<bool>* stop_ipm = nullptr);

  Highs& getLpSolver() { return lpsolver; }
  const Highs& getLpSolver() const { return lpsolver; }

  const std::vector<std::pair<HighsInt, double>>& getFractionalIntegers()
      const {
    return fractionalints;
  }

  std::vector<std::pair<HighsInt, double>>& getFractionalIntegers() {
    return fractionalints;
  }

  double getObjective() const { return objective; }

  // What the last LP gives as a lower bound, if it is dual feasible. After
  // strong branching the LP is solved again, and the node LP kernel then has
  // another bound, that of the new duals
  double getObjectiveBound() const {
    return nodeLpSolved ? certifiedBound(objective) : objective_bound;
  }

  void setIterationLimit(HighsInt limit = kHighsIInf) {
    lpsolver.setOptionValue("simplex_iteration_limit", limit);
  }
  void setSolvedFirstLp(const bool solved_first_lp_) {
    this->solved_first_lp = solved_first_lp_;
  }
};

#endif

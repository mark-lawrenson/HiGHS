/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsLpRelaxation.h"

#include <algorithm>
#include <atomic>
#include <numeric>
#include <tuple>

#include "HighsExternalApi.h"
#include "lp_data/HighsSolve.h"  // For useIpm()
#include "mip/HighsCutPool.h"
#include "mip/HighsDomain.h"
#include "mip/HighsMipSolver.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsMipWorker.h"
#include "mip/HighsNodeLpHook.h"
#include "mip/HighsPseudocost.h"
#include "mip/HighsRoundEnd.h"
#include "mip/HighsWorkClock.h"
#include "mip/MipTimer.h"
#include "util/HighsCDouble.h"
#include "util/HighsHash.h"
#include "util/HighsSolverSelect.h"

// Cap on IPM iterations in MIP LP solves. Of 1309 IPM solves on the benchmark
// sets, 3 needed more than this
const HighsInt kMipIpmIterationLimit = 200;

// Ids of LP rows, unique in the process
static std::atomic<uint64_t> nextLpRowId{0};

uint64_t HighsLpRelaxation::takeRowIds(uint64_t n) {
  return nextLpRowId.fetch_add(n, std::memory_order_relaxed);
}

void HighsLpRelaxation::setProfiling(HighsProfiling* profiling) {
  assert(profiling);
  lpsolver.setProfiling(profiling);
}

void HighsLpRelaxation::getCutPool(HighsInt& num_col, HighsInt& num_cut,
                                   std::vector<double>& cut_lower,
                                   std::vector<double>& cut_upper,
                                   HighsSparseMatrix& cut_matrix) const {
  const HighsLp& lp = lpsolver.getLp();
  num_col = lp.num_col_;
  HighsInt num_lp_row = lp.num_row_;
  HighsInt num_model_row = mipsolver.numRow();
  num_cut = num_lp_row - num_model_row;
  cut_lower.resize(num_cut);
  cut_upper.resize(num_cut);
  // Get a map from row index to cut row index
  std::vector<HighsInt> cut_row_index;
  cut_row_index.assign(num_lp_row, -1);
  HighsInt cut_num = 0;
  for (HighsInt iRow = 0; iRow < lp.num_row_; iRow++) {
    if (lprows[iRow].origin != LpRow::Origin::kCutPool) continue;
    cut_row_index[iRow] = cut_num;
    cut_lower[cut_num] = lp.row_lower_[iRow];
    cut_upper[cut_num] = lp.row_upper_[iRow];
    cut_num++;
  }
  assert(cut_num == num_cut);

  cut_matrix.num_col_ = lp.num_col_;
  cut_matrix.num_row_ = num_cut;
  cut_matrix.format_ = MatrixFormat::kRowwise;

  std::vector<HighsInt> cut_matrix_length;
  cut_matrix_length.assign(num_cut, 0);
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
    for (HighsInt iEl = lp.a_matrix_.start_[iCol];
         iEl < lp.a_matrix_.start_[iCol + 1]; iEl++) {
      HighsInt iCut = cut_row_index[lp.a_matrix_.index_[iEl]];
      if (iCut >= 0) cut_matrix_length[iCut]++;
    }
  }
  cut_matrix.start_.resize(num_cut + 1);
  cut_matrix.start_[0] = 0;
  HighsInt num_cut_nz = 0;
  for (HighsInt iCut = 0; iCut < num_cut; iCut++) {
    HighsInt length = cut_matrix_length[iCut];
    cut_matrix_length[iCut] = cut_matrix.start_[iCut];
    num_cut_nz += length;
    cut_matrix.start_[iCut + 1] = num_cut_nz;
  }
  cut_matrix.index_.resize(num_cut_nz);
  cut_matrix.value_.resize(num_cut_nz);
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
    for (HighsInt iEl = lp.a_matrix_.start_[iCol];
         iEl < lp.a_matrix_.start_[iCol + 1]; iEl++) {
      HighsInt iCut = cut_row_index[lp.a_matrix_.index_[iEl]];
      if (iCut >= 0) {
        cut_matrix.index_[cut_matrix_length[iCut]] = iCol;
        cut_matrix.value_[cut_matrix_length[iCut]] = lp.a_matrix_.value_[iEl];
        cut_matrix_length[iCut]++;
      }
    }
  }
}

void HighsLpRelaxation::LpRow::get(const HighsMipSolver& mipsolver,
                                   HighsInt& len, const HighsInt*& inds,
                                   const double*& vals) const {
  switch (origin) {
    case kCutPool:
#ifdef HIGHS_DEBUGSOL
      if (mipsolver.options_mip_->mip_warm_install &&
          !mipsolver.mipdata_->cutpools[cutpoolindex].holdsCut(index, id)) {
        fprintf(stderr, "STALE-LP-ROW pool=%d slot=%d id=%llu current=%llu\n",
                int(cutpoolindex), int(index), (unsigned long long)id,
                (unsigned long long)mipsolver.mipdata_->cutpools[cutpoolindex]
                    .getCutId(index));
        assert(false);
      }
#endif
      mipsolver.mipdata_->cutpools[cutpoolindex].getCut(index, len, inds, vals);
      break;
    case kModel:
      mipsolver.mipdata_->getRow(index, len, inds, vals);
  };
}

HighsInt HighsLpRelaxation::LpRow::getRowLen(
    const HighsMipSolver& mipsolver) const {
  switch (origin) {
    case kCutPool:
      return mipsolver.mipdata_->cutpools[cutpoolindex].getRowLength(index);
    case kModel:
      return mipsolver.mipdata_->ARstart_[index + 1] -
             mipsolver.mipdata_->ARstart_[index];
  };

  assert(false);
  return -1;
}

bool HighsLpRelaxation::LpRow::isIntegral(
    const HighsMipSolver& mipsolver) const {
  switch (origin) {
    case kCutPool:
      return mipsolver.mipdata_->cutpools[cutpoolindex].cutIsIntegral(index);
    case kModel:
      return mipsolver.mipdata_->rowintegral[index];
  };

  assert(false);
  return false;
}

double HighsLpRelaxation::LpRow::getMaxAbsVal(
    const HighsMipSolver& mipsolver) const {
  switch (origin) {
    case kCutPool:
      return mipsolver.mipdata_->cutpools[cutpoolindex].getMaxAbsCutCoef(index);
    case kModel:
      return mipsolver.mipdata_->maxAbsRowCoef[index];
  };

  assert(false);
  return 0.0;
}

double HighsLpRelaxation::minRowActivity(HighsInt row,
                                         const HighsDomain& globaldom) const {
  if (lprows[row].origin == LpRow::kCutPool)
    return globaldom.getMinCutActivity(
        mipsolver.mipdata_->cutpools[lprows[row].cutpoolindex],
        lprows[row].index);
  return globaldom.getMinActivity(lprows[row].index);
}

double HighsLpRelaxation::maxRowActivity(HighsInt row,
                                         const HighsDomain& globaldom) const {
  assert(lprows[row].origin == LpRow::kModel);
  return globaldom.getMaxActivity(lprows[row].index);
}

// Used when creating the instance of HighsMipSolverData in
// HighsMipSolver::run()
//
// Parameter creating_mip_solver_data is false by default, and is only
// set true when the HighsLpRelaxation instance is created as part of
// a new HighsMipSolverData instance
HighsLpRelaxation::HighsLpRelaxation(const HighsMipSolver& mipsolver)
    : mipsolver(mipsolver), worker_(nullptr) {
  lpsolver.setOptionValue("output_flag", false);
  lpsolver.setOptionValue("random_seed", mipsolver.options_mip_->random_seed);
  lpsolver.setOptionValue("simplex_update_limit",
                          mipsolver.options_mip_->simplex_update_limit);
  // Set primal feasibility tolerance for LP solves according to
  // mip_feasibility_tolerance, and smaller tolerance for dual
  // feasibility
  lpsolver.setOptionValue(
      "primal_feasibility_tolerance",
      mipsolver.options_mip_->getMipPrimalFeasibilityTolerance());
  lpsolver.setOptionValue(
      "dual_feasibility_tolerance",
      mipsolver.options_mip_->getMipDualFeasibilityTolerance());
  status = Status::kNotSet;
  numlpiters = 0;
  avgSolveIters = 0;
  numSolved = 0;
  epochs = 0;
  maxNumFractional = 0;
  lastAgeCall = 0;
  objective = -kHighsInf;
  objective_bound = -kHighsInf;
  currentbasisstored = false;
  adjustSymBranchingCol = true;
  solved_first_lp = true;
  row_ep.size = 0;
}

// Used in LP-based primal heuristics (RINS, RENS, tryRoundedPoint,
// randomizedRounding, shifting, feasibilityPump) to create a local LP
// relaxation using the MIP solver's LP relaxation
HighsLpRelaxation::HighsLpRelaxation(const HighsLpRelaxation& other)
    : mipsolver(other.mipsolver),
      lprows(other.lprows),
      fractionalints(other.fractionalints),
      objective(other.objective),
      basischeckpoint(other.basischeckpoint),
      currentbasisstored(other.currentbasisstored),
      adjustSymBranchingCol(other.adjustSymBranchingCol),
      worker_(nullptr),
      pendingSolve(other.pendingSolve == PendingSolve::kNone
                       ? PendingSolve::kNone
                       : PendingSolve::kCopy) {
  lpsolver.setOptionValue("output_flag", false);
  lpsolver.passOptions(other.lpsolver.getOptions());
  lpsolver.passModel(other.lpsolver.getLp());
  lpsolver.setBasis(other.lpsolver.getBasis());
  colLbBuffer.resize(mipsolver.numCol());
  colUbBuffer.resize(mipsolver.numCol());
  status = Status::kNotSet;
  numlpiters = 0;
  avgSolveIters = 0;
  numSolved = 0;
  epochs = 0;
  maxNumFractional = 0;
  lastAgeCall = 0;
  objective = -kHighsInf;
  objective_bound = -kHighsInf;
  solved_first_lp = true;
  row_ep.size = 0;
}

#ifdef HIGHS_NODE_LP_STATS
NodeLpStats gNodeLpStats;
#endif

// Strong branching: the kernel goes back to its snapshot of the node's basis,
// HiGHS to its stored iterate
void HighsLpRelaxation::Playground::putIterate() {
  useNodeLpKernel = lp->mipsolver.options_mip_->mip_node_lp_kernel;
  if (useNodeLpKernel)
    basis = lp->lpsolver.getBasis();
  else
    lp->lpsolver.putIterate();
}

void HighsLpRelaxation::Playground::getIterate() {
  if (useNodeLpKernel)
    lp->lpsolver.setBasis(basis, "HighsLpRelaxation::Playground");
  else
    lp->lpsolver.getIterate();
}

bool HighsLpRelaxation::solveNodeLp() {
  nodeLpSolved = false;
  if (!mipsolver.options_mip_->mip_node_lp_kernel) return false;
  if (lpsolver.getOptions().presolve == kHighsOnString ||
      lpsolver.getOptions().simplex_strategy == kSimplexStrategyPrimal ||
      !lpsolver.getBasis().valid)
    return false;
  // An exception, such as std::bad_alloc, can leave the kernel half changed,
  // and ~Playground solves the LP again while it passes. So the kernel is put
  // back only after a solve that ends
  std::shared_ptr<NodeLpHook> kernel = std::move(nodeLp);
  if (!kernel) kernel = std::make_shared<NodeLpHook>();
  nodeLpSolved = kernel->solve(lpsolver, nodeLpVersion, inStrongBranching);
  nodeLp = std::move(kernel);
  return nodeLpSolved;
}

double HighsLpRelaxation::certifiedBound(double lpobjective) const {
  return nodeLpSolved ? std::min(lpobjective, nodeLp->bound) : lpobjective;
}

// Simplex ends with values from a fresh factor, where an integer column is
// mostly an exact integer. The kernel ends with updated values, which can be a
// few units of rounding off, and a big-M coefficient turns 1e-16 into a visible
// violation of a row. Larger misses are the LP's own and stay.
void HighsLpRelaxation::roundNodeLpPoint(std::vector<double>& point,
                                         const double obj) const {
  if (!nodeLpSolved) return;
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const double upper_bound = mipdata.parallelLockActive() && worker_
                                 ? worker_->upper_bound
                                 : mipdata.upper_bound;
  if (obj >= upper_bound) return;

  std::vector<double> rounded = point;
  // Not over integral_cols, which leaves out the columns fixed since
  for (HighsInt i = 0; i != mipsolver.numCol(); ++i) {
    if (!mipsolver.isColIntegral(i)) continue;
    const double nearest = std::round(point[i]);
    if (std::fabs(point[i] - nearest) <= mipdata.epsilon) rounded[i] = nearest;
  }
  if (rounded == point) return;

  // A continuous column can lean on the error, as x <= M y does: no row may
  // become violated, or more violated than it was
  for (HighsInt i = 0; i != mipsolver.numRow(); ++i) {
    HighsCDouble before = 0.0;
    HighsCDouble after = 0.0;
    for (HighsInt j = mipdata.ARstart_[i]; j != mipdata.ARstart_[i + 1]; ++j) {
      const HighsCDouble value = mipdata.ARvalue_[j];
      before += value * point[mipdata.ARindex_[j]];
      after += value * rounded[mipdata.ARindex_[j]];
    }
    auto violation = [&](const HighsCDouble& activity) {
      double worst = 0.0;
      if (mipsolver.rowLower(i) != -kHighsInf)
        worst = static_cast<double>(mipsolver.rowLower(i) - activity);
      if (mipsolver.rowUpper(i) != kHighsInf)
        worst = std::max(worst,
                         static_cast<double>(activity - mipsolver.rowUpper(i)));
      return worst;
    };
    if (violation(after) > std::max(violation(before), mipdata.epsilon)) return;
  }
  point = std::move(rounded);
}

bool HighsLpRelaxation::hasNodeLpInverse() const {
  return nodeLpSolved && nodeLp->live && nodeLp->version == nodeLpVersion;
}

const HighsInt* HighsLpRelaxation::nodeLpBasicVariables() {
  return nodeLp->basicVariables();
}

const double* HighsLpRelaxation::nodeLpEdgeWeights() const {
  return nodeLp->edgeWeights();
}

void HighsLpRelaxation::startNodeLpInverseRows(
    const std::vector<HighsInt>& vars) {
  nodeLp->rows.start(vars);
}

static void copyInverseRow(const nodelp::InverseRows::Row& row,
                           HVector& row_ep) {
  row_ep.clear();
  row_ep.count = 0;
  row.read([&](int i, double v) {
    row_ep.array[i] = v;
    row_ep.index[row_ep.count++] = i;
    return true;
  });
}

void HighsLpRelaxation::nextNodeLpInverseRow(HVector& row_ep) {
  copyInverseRow(nodeLp->rows.next(nodeLp->K), row_ep);
}

void HighsLpRelaxation::loadModel() {
  nodeLpVersion++;
  HighsLp lpmodel = *mipsolver.model_;
  lpmodel.col_lower_ = worker_ ? worker_->getGlobalDomain().col_lower_
                               : mipsolver.mipdata_->getDomain().col_lower_;
  lpmodel.col_upper_ = worker_ ? worker_->getGlobalDomain().col_upper_
                               : mipsolver.mipdata_->getDomain().col_upper_;
  lpmodel.offset_ = 0;
  lprows.clear();
  lprows.reserve(lpmodel.num_row_);
  const uint64_t firstId = takeRowIds(lpmodel.num_row_);
  for (HighsInt i = 0; i != lpmodel.num_row_; ++i) {
    lprows.push_back(LpRow::model(i, firstId + i));
    lprows.back().integral = lprows.back().isIntegral(mipsolver);
    lprows.back().maxAbsVal = lprows.back().getMaxAbsVal(mipsolver);
  }
  lpmodel.integrality_.clear();
  HighsInt num_col = lpmodel.num_col_;
  lpsolver.clearSolver();
  lpsolver.clearModel();
  mipsolver.mipdata_->passLp(std::move(lpmodel), lpsolver);
  colLbBuffer.resize(num_col);
  colUbBuffer.resize(num_col);
}

void HighsLpRelaxation::resetToGlobalDomain(const HighsDomain& globaldom) {
  solvePendingLp();
  lpsolver.changeColsBounds(0, mipsolver.numCol() - 1,
                            globaldom.col_lower_.data(),
                            globaldom.col_upper_.data());
}

void HighsLpRelaxation::computeBasicDegenerateDuals(
    double threshold, HighsDomain& localdom, HighsDomain& globaldom,
    HighsConflictPool& conflictpool, HighsPseudocost& pseudocost,
    bool getdualproof) {
  const bool nk = hasNodeLpInverse();
  if (!nk && !lpsolver.hasInvert()) return;

  HighsInt k = 0;
  const HighsLp& lp = lpsolver.getLp();
  const HighsBasis& basis = lpsolver.getBasis();
  HighsSolution& solution = const_cast<HighsSolution&>(lpsolver.getSolution());
  for (HighsInt col : mipsolver.mipdata_->integral_cols) {
    if (basis.col_status[col] != HighsBasisStatus::kBasic) continue;
    const double lb = lp.col_lower_[col];
    const double ub = lp.col_upper_[col];
    if (ub - lb < mipsolver.mipdata_->feastol) continue;

    if (solution.col_value[col] - lb < ub - solution.col_value[col]) {
      if (solution.col_value[col] > lb + mipsolver.mipdata_->feastol) continue;

      solution.col_dual[col] = 1.0;
      ++k;
    } else {
      if (solution.col_value[col] < ub - mipsolver.mipdata_->feastol) continue;

      solution.col_dual[col] = -1.0;
      ++k;
    }
  }

  if (k == 0) return;

  const HighsInt num_row = lp.num_row_;
  const HighsInt num_col = lp.num_col_;

  if (row_ep.size < num_row) {
    row_ep.setup(num_row);

    if ((HighsInt)row_ap.values.size() < num_col) {
      row_ap.setDimension(num_col);
      dualproofvals.reserve(num_col);
      dualproofinds.reserve(num_col);
    }
  }

  const HighsInt* basicIndex = nk ? mipsolver.mipdata_->integral_cols.data()
                                  : lpsolver.getBasicVariablesArray();
  auto isMarked = [&](HighsInt var) {
    return var < num_col &&
           (!nk || basis.col_status[var] == HighsBasisStatus::kBasic) &&
           std::fabs(solution.col_dual[var]) == 1.0;
  };

  if (nk) {
    std::vector<HighsInt> vars;
    vars.reserve(k);
    for (HighsInt row = 0; (HighsInt)vars.size() < k; row++)
      if (isMarked(basicIndex[row])) vars.push_back(basicIndex[row]);
    startNodeLpInverseRows(vars);
  }

  for (HighsInt row = 0; k > 0; row++) {
    HighsInt var = basicIndex[row];
    if (!isMarked(var)) continue;

    --k;
    double sign = solution.col_dual[var];
    solution.col_dual[var] = 0.0;
    double degenerateColDual = kHighsInf;
    // Takes in an entry of the row of the inverse, and returns whether the next
    // one can still matter
    auto addEntry = [&](HighsInt iRow, double value) {
      const double lb = lp.row_lower_[iRow];
      const double ub = lp.row_upper_[iRow];
      if (lb == ub) return true;

      double val = -sign * value;
      const double slack = val > 0 ? solution.row_value[iRow] - lb
                                   : ub - solution.row_value[iRow];
      if (slack > mipsolver.mipdata_->feastol)
        degenerateColDual =
            std::min(degenerateColDual, -solution.row_dual[iRow] / val);
      return !(degenerateColDual < threshold);
    };
    if (nk) {
      // Most rows are given up after a few entries, and need no copy
      const nodelp::InverseRows::Row ep = nodeLp->rows.next(nodeLp->K);
      ep.read(addEntry);
      if (degenerateColDual < threshold) continue;
      copyInverseRow(ep, row_ep);
    } else {
      lpsolver.getBasisInverseRowSparse(row, row_ep);
      for (HighsInt i = 0; i < row_ep.count; ++i) {
        const HighsInt iRow = row_ep.index[i];
        if (!addEntry(iRow, row_ep.array[iRow])) break;
      }
      if (degenerateColDual < threshold) continue;
    }

    // The tableau row, of every column for a dual proof, and otherwise of
    // the columns the scan below reads: each column's entry is its own
    // sum, so leaving out fixed columns changes no other entry
    const double eps = mipsolver.mipdata_->epsilon;
    auto computeRowAp = [&](bool fixedCols) {
      row_ap.clear();
      for (HighsInt i = 0; i < row_ep.count; ++i) {
        HighsInt iRow = row_ep.index[i];

        HighsInt len;
        const HighsInt* inds;
        const double* vals;
        getRow(iRow, len, inds, vals);

        if (fixedCols) {
          for (HighsInt j = 0; j < len; ++j)
            row_ap.add(inds[j], row_ep.array[iRow] * vals[j]);
        } else {
          for (HighsInt j = 0; j < len; ++j) {
            const HighsInt col = inds[j];
            if (lp.col_lower_[col] == lp.col_upper_[col]) continue;
            row_ap.add(col, row_ep.array[iRow] * vals[j]);
          }
        }
      }
    };
    computeRowAp(false);
    row_ap.cleanup(
        [eps](HighsInt, double val) { return std::fabs(val) <= eps; });

    for (HighsInt iCol : row_ap.nonzeroinds) {
      if (iCol == var) continue;

      const double lb = lp.col_lower_[iCol];
      const double ub = lp.col_upper_[iCol];
      if (lb == ub) continue;
      const double dual = solution.col_dual[iCol];

      double val = sign * row_ap.getValue(iCol);
      if (val > mipsolver.mipdata_->epsilon) {
        if (solution.col_value[iCol] - lb > mipsolver.mipdata_->feastol) {
          degenerateColDual = std::min(degenerateColDual, -dual / val);
          if (degenerateColDual < threshold) break;
        }
      } else if (val < -mipsolver.mipdata_->epsilon) {
        if (ub - solution.col_value[iCol] > mipsolver.mipdata_->feastol) {
          degenerateColDual = std::min(degenerateColDual, -dual / val);
          if (degenerateColDual < threshold) break;
        }
      }
    }

    if (degenerateColDual < threshold) continue;

    if (degenerateColDual == kHighsInf && getdualproof) {
      computeRowAp(true);

      // small coefficients are dropped. the least value of the term over the
      // range of its column relaxes the right-hand side of the proof below, and
      // there is no proof if that is infinite. as in computeDualProof, only a
      // sum that cancelled is no term
      HighsCDouble droppedActivity = 0.0;
      bool validProof = true;
      row_ap.cleanup([&](HighsInt col, double val) {
        if (std::fabs(val) > eps) return false;
        if (std::fabs(val) > std::numeric_limits<double>::min()) {
          const double bound = sign * val > 0 ? globaldom.col_lower_[col]
                                              : globaldom.col_upper_[col];
          if (std::fabs(bound) == kHighsInf)
            validProof = false;
          else
            droppedActivity += static_cast<HighsCDouble>(sign * val) * bound;
        }
        return true;
      });

      if (!validProof) continue;

      HighsCDouble rhs = -droppedActivity;
      for (HighsInt i = 0; i < row_ep.count; ++i) {
        HighsInt iRow = row_ep.index[i];
        const double lb = lp.row_lower_[iRow];
        const double ub = lp.row_upper_[iRow];

        double val = sign * row_ep.array[iRow];
        if (ub == lb || val > mipsolver.mipdata_->epsilon) {
          rhs += val * ub;
        } else if (val < -mipsolver.mipdata_->epsilon) {
          rhs += val * lb;
        } else {
          rhs += val * solution.row_value[iRow];
        }
      }

      dualproofvals.resize(row_ap.nonzeroinds.size());
      for (HighsInt i = 0; i < (HighsInt)row_ap.nonzeroinds.size(); ++i)
        dualproofvals[i] = sign * row_ap.getValue(row_ap.nonzeroinds[i]);

      HighsDomainChange domchg;
      domchg.column = var;
      if (sign == 1.0) {
        domchg.boundtype = HighsBoundType::kUpper;
        domchg.boundval = lp.col_lower_[var];
      } else {
        domchg.boundtype = HighsBoundType::kLower;
        domchg.boundval = lp.col_upper_[var];
      }

      localdom.conflictAnalyzeReconvergence(
          domchg, row_ap.nonzeroinds.data(), dualproofvals.data(),
          static_cast<HighsInt>(row_ap.nonzeroinds.size()),
          static_cast<double>(rhs), conflictpool, globaldom, pseudocost);

      continue;
    }

    solution.col_dual[var] = sign * double(degenerateColDual);
  }
}

double HighsLpRelaxation::computeBestEstimate(const HighsPseudocost& ps) const {
  HighsCDouble estimate = objective;

  if (!fractionalints.empty()) {
    // because the pseudocost may be zero, we add an offset to the pseudocost so
    // that we always have some part of the estimate depending on the
    // fractionality.

    HighsCDouble increase = 0.0;
    double offset =
        mipsolver.mipdata_->feastol * std::max(std::abs(objective), 1.0) /
        static_cast<double>(mipsolver.mipdata_->integral_cols.size());

    for (const std::pair<HighsInt, double>& f : fractionalints) {
      increase += std::min(ps.getPseudocostUp(f.first, f.second, offset),
                           ps.getPseudocostDown(f.first, f.second, offset));
    }

    estimate += double(increase);
  }

  return static_cast<double>(estimate);
}

double HighsLpRelaxation::computeLPDegneracy(
    const HighsDomain& localdomain) const {
  if (!lpsolver.getSolution().dual_valid || !lpsolver.getBasis().valid) {
    return 1.0;
  }

  double dualFeasTol = lpsolver.getInfo().max_dual_infeasibility;

  const HighsBasis& basis = lpsolver.getBasis();
  const HighsSolution& sol = lpsolver.getSolution();

  HighsInt numFixedRows = 0;
  HighsInt numInequalities = 0;
  HighsInt numBasicEqualities = 0;

  for (HighsInt i = 0; i < numRows(); ++i) {
    if (lpsolver.getLp().row_lower_[i] != lpsolver.getLp().row_upper_[i]) {
      ++numInequalities;

      if (basis.row_status[i] != HighsBasisStatus::kBasic) {
        if (std::abs(sol.row_dual[i]) > dualFeasTol) ++numFixedRows;
      }
    } else
      numBasicEqualities += basis.row_status[i] == HighsBasisStatus::kBasic;
  }

  HighsInt numAlreadyFixedCols = 0;
  HighsInt numFixedCols = 0;
  for (HighsInt i = 0; i < numCols(); ++i) {
    if (basis.col_status[i] != HighsBasisStatus::kBasic) {
      if (std::abs(sol.col_dual[i]) > dualFeasTol)
        ++numFixedCols;
      else if (localdomain.col_lower_[i] == localdomain.col_upper_[i])
        ++numAlreadyFixedCols;
    }
  }

  HighsInt base = numCols() - numAlreadyFixedCols + numInequalities +
                  numBasicEqualities - numRows();

  double degenerateColumnShare =
      base > 0 ? 1.0 - double(numFixedCols + numFixedRows) / base : 0.0;

  double varConsRatio =
      numRows() > 0
          ? double(numCols() + numInequalities + numBasicEqualities -
                   numFixedCols - numFixedRows - numAlreadyFixedCols) /
                numRows()
          : 1.0;
  double fac1 = degenerateColumnShare < 0.8
                    ? 1.0
                    : std::pow(10.0, 10 * (degenerateColumnShare - 0.7));
  double fac2 = varConsRatio < 2.0 ? 1.0 : 10.0 * varConsRatio;

  return fac1 * fac2;
}

void HighsLpRelaxation::addCuts(HighsCutSet& cutset) {
  HighsInt numcuts = cutset.numCuts();
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());
  assert(lpsolver.getLp().num_row_ == (HighsInt)lprows.size());
  if (numcuts > 0) {
    status = Status::kNotSet;
    nodeLpVersion++;
    currentbasisstored = false;
    basischeckpoint.reset();

    lprows.reserve(lprows.size() + numcuts);
    // with mip_warm_install a cut row takes the id of its pool slot, so a
    // cut has the same id in every LP; otherwise every row gets its own
    const bool slotIds = mipsolver.options_mip_->mip_warm_install;
    const uint64_t firstId = slotIds ? 0 : takeRowIds(numcuts);
    for (HighsInt i = 0; i != numcuts; ++i) {
      lprows.push_back(LpRow::cut(
          cutset.cutindices[i], cutset.cutpools[i],
          slotIds ? mipsolver.mipdata_->cutpools[cutset.cutpools[i]].getCutId(
                        cutset.cutindices[i])
                  : firstId + i));
      lprows.back().integral = lprows.back().isIntegral(mipsolver);
      lprows.back().maxAbsVal = lprows.back().getMaxAbsVal(mipsolver);
    }

    bool success =
        lpsolver.addRows(numcuts, cutset.lower_.data(), cutset.upper_.data(),
                         cutset.ARvalue_.size(), cutset.ARstart_.data(),
                         cutset.ARindex_.data(),
                         cutset.ARvalue_.data()) == HighsStatus::kOk;
    assert(success);
    (void)success;
    assert(lpsolver.getLp().num_row_ ==
           (HighsInt)lpsolver.getLp().row_lower_.size());
    cutset.clear();
  }
}

void HighsLpRelaxation::removeObsoleteRows(bool notifyPool) {
  HighsInt nlprows = numRows();
  HighsInt nummodelrows = getNumModelRows();
  std::vector<HighsInt> deletemask;

  HighsInt ndelcuts = 0;
  for (HighsInt i = nummodelrows; i != nlprows; ++i) {
    assert(lprows[i].origin == LpRow::Origin::kCutPool);
    if (lpsolver.getBasis().row_status[i] == HighsBasisStatus::kBasic) {
      if (ndelcuts == 0) deletemask.resize(nlprows);
      ++ndelcuts;
      deletemask[i] = 1;
      if (notifyPool) {
        mipsolver.mipdata_->cutpools[lprows[i].cutpoolindex].lpCutRemoved(
            lprows[i].index, mipsolver.mipdata_->parallelLockActive());
      }
    }
  }

  removeCuts(ndelcuts, deletemask);
}

void HighsLpRelaxation::removeWorkerSpecificRows() {
  HighsInt nlprows = numRows();
  HighsInt nummodelrows = getNumModelRows();
  std::vector<HighsInt> deletemask;

  HighsInt ndelcuts = 0;
  for (HighsInt i = nummodelrows; i != nlprows; ++i) {
    assert(lprows[i].origin == LpRow::Origin::kCutPool);
    if (lprows[i].cutpoolindex > 0) {
      if (ndelcuts == 0) deletemask.resize(nlprows);
      ++ndelcuts;
      deletemask[i] = 1;
    }
  }

  if (ndelcuts > 0) {
    HighsBasis root_basis = mipsolver.mipdata_->firstrootbasis;
    root_basis.row_status.resize(numRows(), HighsBasisStatus::kBasic);
    getLpSolver().setBasis(root_basis);
    pendingSolve = PendingSolve::kOriginal;
  }

  removeCuts(ndelcuts, deletemask, false);
}

// Solves the LP if removeWorkerSpecificRows has put that off
void HighsLpRelaxation::solvePendingLp() {
  if (pendingSolve == PendingSolve::kNone) return;
  const bool isCopy = pendingSolve == PendingSolve::kCopy;
  pendingSolve = PendingSolve::kNone;
  // The clock of the round leaves this solve out, as it is not for a node
  HighsWorkClock::Scope uncounted;
  mipsolver.profiling_->solveCall("LP0", mipsolver.submip);
  if (!solveNodeLp()) lpsolver.optimizeLp();
  if (!isCopy) return;
  // As a copy of the solved LP: it has the basis and nothing else
  const HighsBasis basis = lpsolver.getBasis();
  nodeLp.reset();
  lpsolver.clearSolver();
  lpsolver.setBasis(basis);
}

void HighsLpRelaxation::removeCuts(HighsInt ndelcuts,
                                   std::vector<HighsInt>& deletemask,
                                   const bool solve) {
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());
  if (ndelcuts > 0) {
    HighsBasis basis = lpsolver.getBasis();
    HighsInt nlprows = lpsolver.getNumRow();
    lpsolver.deleteRows(deletemask.data());
    nodeLpVersion++;
    for (HighsInt i = mipsolver.numRow(); i != nlprows; ++i) {
      if (deletemask[i] >= 0) {
        lprows[deletemask[i]] = lprows[i];
        basis.row_status[deletemask[i]] = basis.row_status[i];
      }
    }

    assert(lpsolver.getLp().num_row_ ==
           (HighsInt)lpsolver.getLp().row_lower_.size());

    basis.row_status.resize(basis.row_status.size() - ndelcuts);
    lprows.resize(lprows.size() - ndelcuts);

    assert(lpsolver.getLp().num_row_ == (HighsInt)lprows.size());
    basis.debug_origin_name = "HighsLpRelaxation::removeCuts";
    lpsolver.setBasis(basis);
    if (!solve) return;
    mipsolver.profiling_->solveCall("LP0", mipsolver.submip);
    if (!solveNodeLp()) lpsolver.optimizeLp();
  }
}

void HighsLpRelaxation::removeCuts() {
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());
  HighsInt nlprows = lpsolver.getNumRow();
  HighsInt modelrows = mipsolver.numRow();

  lpsolver.deleteRows(modelrows, nlprows - 1);
  nodeLpVersion++;
  for (HighsInt i = modelrows; i != nlprows; ++i) {
    if (lprows[i].origin == LpRow::Origin::kCutPool) {
      mipsolver.mipdata_->cutpools[lprows[i].cutpoolindex].lpCutRemoved(
          lprows[i].index, mipsolver.mipdata_->parallelLockActive());
    }
  }
  lprows.resize(modelrows);
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());
}

void HighsLpRelaxation::performAging(bool deleteRows) {
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());
  HighsInt agelimit;

  if (lpsolver.getInfo().basis_validity == kBasisValidityInvalid ||
      lpsolver.getInfo().max_dual_infeasibility > mipsolver.mipdata_->feastol ||
      !lpsolver.getSolution().dual_valid)
    return;

  if (deleteRows) {
    agelimit = mipsolver.options_mip_->mip_lp_age_limit;

    ++epochs;
    if (epochs % std::max(agelimit >> 1, HighsInt{2}) != 0)
      agelimit = kHighsIInf;
    else if ((HighsInt)epochs < agelimit)
      agelimit = epochs;
  } else {
    if (lastAgeCall == numlpiters) return;
    agelimit = kHighsIInf;
  }

  lastAgeCall = numlpiters;

  HighsInt nlprows = numRows();
  HighsInt nummodelrows = getNumModelRows();
  std::vector<HighsInt> deletemask;

  HighsInt ndelcuts = 0;
  for (HighsInt i = nummodelrows; i != nlprows; ++i) {
    assert(lprows[i].origin == LpRow::Origin::kCutPool);
    if (lpsolver.getBasis().row_status[i] == HighsBasisStatus::kBasic) {
      lprows[i].age += (deleteRows || lprows[i].age != 0);
      if (lprows[i].age > agelimit) {
        if (ndelcuts == 0) deletemask.resize(nlprows);
        ++ndelcuts;
        deletemask[i] = 1;
        mipsolver.mipdata_->cutpools[lprows[i].cutpoolindex].lpCutRemoved(
            lprows[i].index, mipsolver.mipdata_->parallelLockActive());
      }
    } else if (std::abs(lpsolver.getSolution().row_dual[i]) >
               lpsolver.getOptions().dual_feasibility_tolerance) {
      lprows[i].age = 0;
    }
  }

  removeCuts(ndelcuts, deletemask);
}

void HighsLpRelaxation::resetAges() {
  assert(lpsolver.getLp().num_row_ ==
         (HighsInt)lpsolver.getLp().row_lower_.size());

  if (lpsolver.getInfo().basis_validity == kBasisValidityInvalid ||
      lpsolver.getInfo().max_dual_infeasibility > mipsolver.mipdata_->feastol ||
      !lpsolver.getSolution().dual_valid)
    return;

  HighsInt nlprows = numRows();
  HighsInt nummodelrows = getNumModelRows();

  for (HighsInt i = nummodelrows; i != nlprows; ++i) {
    assert(lprows[i].origin == LpRow::Origin::kCutPool);
    if (lpsolver.getBasis().row_status[i] != HighsBasisStatus::kBasic &&
        std::abs(lpsolver.getSolution().row_dual[i]) >
            lpsolver.getOptions().dual_feasibility_tolerance)
      lprows[i].age = 0;
  }
}

void HighsLpRelaxation::notifyCutPoolsLpCopied(HighsInt n) {
  HighsInt nlprows = numRows();
  HighsInt modelrows = mipsolver.numRow();
  for (HighsInt i = modelrows; i != nlprows; ++i) {
    if (lprows[i].origin == LpRow::Origin::kCutPool) {
      mipsolver.mipdata_->cutpools[lprows[i].cutpoolindex].increaseNumLps(
          lprows[i].index, n);
    }
  }
}

void HighsLpRelaxation::flushDomain(HighsDomain& domain, bool continuous) {
  if (!domain.getChangedCols().empty()) {
    if (&domain == &mipsolver.mipdata_->getDomain()) continuous = true;
    currentbasisstored = false;
    if (!continuous) domain.removeContinuousChangedCols();
    HighsInt numChgCols = domain.getChangedCols().size();
    if (numChgCols == 0) return;
    const HighsInt* chgCols = domain.getChangedCols().data();
    for (HighsInt i = 0; i < numChgCols; ++i) {
      HighsInt col = chgCols[i];
      colLbBuffer[i] = domain.col_lower_[col];
      colUbBuffer[i] = domain.col_upper_[col];
    }

    lpsolver.changeColsBounds(numChgCols, domain.getChangedCols().data(),
                              colLbBuffer.data(), colUbBuffer.data());

    domain.clearChangedCols();
  }
}

bool HighsLpRelaxation::computeDualProof(const HighsDomain& globaldomain,
                                         double upperbound,
                                         std::vector<HighsInt>& inds,
                                         std::vector<double>& vals, double& rhs,
                                         bool extractCliques) const {
#if 0
  const HighsBasis& basis = lpsolver.getBasis();
  const HighsSolution& sol = lpsolver.getSolution();
  HighsCDouble proofRhs = upperbound;
  assert(lpsolver.getInfo().max_dual_infeasibility <=
         mipsolver.mipdata_->feastol);

  proofRhs -= lpsolver.getInfo().objective_function_value;
  inds.clear();
  vals.clear();
  double maxVal = 0.0;
  double maxValGlb = 0.0;
  double sumLocal = 0.0;
  HighsInt numLocalCols = 0;
  const HighsInt numCol = lpsolver.getNumCol();
  for (HighsInt i : mipsolver.mipdata_->integral_cols) {
    if (basis.col_status[i] == HighsBasisStatus::kBasic) continue;

    if (sol.col_dual[i] > kHighsTiny) {
      if (sol.col_value[i] != globaldomain.col_lower_[i]) {
        maxVal = std::max(sol.col_dual[i], maxVal);
        sumLocal += sol.col_dual[i];
        ++numLocalCols;
      }
    } else if (sol.col_dual[i] < -kHighsTiny) {
      if (sol.col_value[i] != globaldomain.col_upper_[i]) {
        maxVal = std::max(-sol.col_dual[i], maxVal);
        sumLocal += -sol.col_dual[i];
        ++numLocalCols;
      }
    } else
      continue;

    proofRhs += sol.col_value[i] * sol.col_dual[i];

    vals.push_back(sol.col_dual[i]);
    inds.push_back(i);
  }

  int expShift;
  std::frexp(maxVal - mipsolver.mipdata_->epsilon, &expShift);
  expShift = -expShift;

  HighsInt len = vals.size();

  double minGlbVal = numLocalCols == 0
                         ? 0.0
                         : std::ldexp(sumLocal / numLocalCols, expShift) -
                               mipsolver.mipdata_->feastol;

  for (HighsInt i = len - 1; i >= 0; --i) {
    HighsInt iCol = inds[i];
    double val = std::ldexp(vals[i], expShift);

    bool remove = false;

    double absVal = std::fabs(val);
    if (absVal <= mipsolver.mipdata_->feastol || globaldomain.isFixed(iCol)) {
      if (vals[i] > 0) {
        if (globaldomain.col_lower_[iCol] == -kHighsInf) return false;
        proofRhs -= vals[i] * globaldomain.col_lower_[iCol];
      } else {
        if (globaldomain.col_upper_[iCol] == kHighsInf) return false;
        proofRhs -= vals[i] * globaldomain.col_upper_[iCol];
      }

      remove = true;
    } else if (absVal < minGlbVal) {
      if (vals[i] > 0)
        remove = sol.col_value[iCol] == globaldomain.col_lower_[iCol];
      else
        remove = sol.col_value[iCol] == globaldomain.col_upper_[iCol];

      if (remove) proofRhs -= vals[i] * sol.col_value[iCol];
    }

    if (remove) {
      --len;
      vals[i] = vals[len];
      inds[i] = inds[len];
    } else {
      vals[i] = val;
    }
  }

  vals.resize(len);
  inds.resize(len);

  rhs = std::ldexp(static_cast<double>(proofRhs), expShift);

  globaldomain.tightenCoefficients(inds.data(), vals.data(), inds.size(), rhs);

  mipsolver.mipdata_->debugSolution.checkCut(inds.data(), vals.data(),
                                             inds.size(), rhs);
  if (extractCliques)
    mipsolver.mipdata_->cliquetable.extractCliquesFromCut(
        mipsolver, inds.data(), vals.data(), inds.size(), rhs);

  return true;
#else
  std::vector<double> row_dual = lpsolver.getSolution().row_dual;

  const HighsLp& lp = lpsolver.getLp();

  assert(std::isfinite(upperbound));
  HighsCDouble upper = upperbound;

  for (HighsInt i = 0; i != lp.num_row_; ++i) {
    // @FlipRowDual row_dual[i] < 0 became row_dual[i] > 0
    if (row_dual[i] > 0) {
      if (lp.row_lower_[i] != -kHighsInf)
        // @FlipRowDual += became -=
        upper -= static_cast<HighsCDouble>(row_dual[i]) * lp.row_lower_[i];
      else
        row_dual[i] = 0;
      // @FlipRowDual row_dual[i] > 0 became row_dual[i] < 0
    } else if (row_dual[i] < 0) {
      if (lp.row_upper_[i] != kHighsInf)
        // @FlipRowDual += became -=
        upper -= static_cast<HighsCDouble>(row_dual[i]) * lp.row_upper_[i];
      else
        row_dual[i] = 0;
    }
  }

  inds.clear();
  vals.clear();
  inds.reserve(lp.num_col_);
  vals.reserve(lp.num_col_);
  for (HighsInt i = 0; i != lp.num_col_; ++i) {
    HighsInt start = lp.a_matrix_.start_[i];
    HighsInt end = lp.a_matrix_.start_[i + 1];

    HighsCDouble exactVal = lp.col_cost_[i];

    for (HighsInt j = start; j != end; ++j) {
      if (row_dual[lp.a_matrix_.index_[j]] == 0) continue;
      // @FlipRowDual += became -=
      exactVal -= static_cast<HighsCDouble>(lp.a_matrix_.value_[j]) *
                  row_dual[lp.a_matrix_.index_[j]];
    }

    double val = static_cast<double>(exactVal);

    // A value this small marks a sum that cancelled, so there is no term. Any
    // other small coefficient relaxes the right-hand side below, however small
    // its term is: all coefficients of a proof can be small, and then an error
    // of 1e-9 removes feasible points when the proof is scaled up.
    if (std::fabs(val) <= std::numeric_limits<double>::min()) continue;

    bool removeValue = std::fabs(val) <= mipsolver.mipdata_->feastol;

    if (!removeValue &&
        (globaldomain.col_lower_[i] == globaldomain.col_upper_[i] ||
         mipsolver.isColContinuous(i))) {
      if (val > 0)
        removeValue =
            lpsolver.getSolution().col_value[i] - globaldomain.col_lower_[i] <=
            mipsolver.mipdata_->feastol;
      else
        removeValue =
            globaldomain.col_upper_[i] - lpsolver.getSolution().col_value[i] <=
            mipsolver.mipdata_->feastol;
    }

    if (removeValue) {
      if (val < 0) {
        if (globaldomain.col_upper_[i] == kHighsInf) return false;
        upper -= exactVal * globaldomain.col_upper_[i];
      } else {
        if (globaldomain.col_lower_[i] == -kHighsInf) return false;

        upper -= exactVal * globaldomain.col_lower_[i];
      }

      continue;
    }

    vals.push_back(val);
    inds.push_back(i);
  }

  rhs = static_cast<double>(upper);
  assert(std::isfinite(rhs));
  globaldomain.tightenCoefficients(inds.data(), vals.data(), inds.size(), rhs);

  mipsolver.mipdata_->debugSolution.checkCut(inds.data(), vals.data(),
                                             inds.size(), rhs);
  if (extractCliques && !mipsolver.mipdata_->parallelLockActive())
    mipsolver.mipdata_->cliquetable.extractCliquesFromCut(
        mipsolver, inds.data(), vals.data(), inds.size(), rhs);

  return true;
#endif
}

void HighsLpRelaxation::storeDualInfProof() {
  assert(lpsolver.getModelStatus() == HighsModelStatus::kInfeasible);
  hasdualproof = false;
  if (lpsolver.getInfo().basis_validity == kBasisValidityInvalid) return;
  HighsInt num_row = lpsolver.getNumRow();
  HighsInt num_col = lpsolver.getNumCol();

  if (row_ep.size < num_row) {
    row_ep.setup(num_row);

    if (static_cast<HighsInt>(row_ap.values.size()) < num_col) {
      row_ap.setDimension(num_col);
      dualproofvals.reserve(num_col);
      dualproofinds.reserve(num_col);
    }
  }

  if (nodeLpSolved) {
    const std::vector<double>& ray = nodeLp->rowMultipliers();
    row_ep.clear();
    row_ep.count = 0;
    for (HighsInt i = 0; i < num_row; i++)
      if (ray[i] != 0) {
        row_ep.array[i] = ray[i];
        row_ep.index[row_ep.count++] = i;
      }
    hasdualproof = true;
  } else
    lpsolver.getDualRaySparse(hasdualproof, row_ep);

  if (!hasdualproof) {
    highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kVerbose,
                "no dual ray stored\n");
    return;
  }

  dualproofinds.clear();
  dualproofvals.clear();
  dualproofrhs = kHighsInf;
  const HighsLp& lp = lpsolver.getLp();

  assert(hasdualproof);

  HighsCDouble upper = 0.0;
  row_ap.clear();

  for (HighsInt i = 0; i < row_ep.count; ++i) {
    HighsInt iRow = row_ep.index[i];
    const double weight = -row_ep.array[iRow];
    if (std::fabs(weight) * getMaxAbsRowVal(iRow) <=
        mipsolver.mipdata_->epsilon)
      continue;
    else if (weight > 0) {
      if (lp.row_upper_[iRow] == kHighsInf) continue;
      upper += static_cast<HighsCDouble>(weight) * lp.row_upper_[iRow];
    } else {
      if (lp.row_lower_[iRow] == -kHighsInf) continue;
      upper += static_cast<HighsCDouble>(weight) * lp.row_lower_[iRow];
    }

    HighsInt len;
    const HighsInt* inds;
    const double* vals;
    getRow(iRow, len, inds, vals);

    for (HighsInt j = 0; j < len; ++j)
      row_ap.add(inds[j], static_cast<HighsCDouble>(weight) * vals[j]);
  }

  const HighsDomain& globaldomain =
      (worker_ && mipsolver.mipdata_->parallelLockActive())
          ? worker_->getGlobalDomain()
          : mipsolver.mipdata_->getDomain();

  for (HighsInt i : row_ap.getNonzeros()) {
    const HighsCDouble exactVal = row_ap.getValue<HighsCDouble>(i);
    double val = static_cast<double>(exactVal);

    // As in computeDualProof, only a sum that cancelled is no term
    if (std::abs(val) <= std::numeric_limits<double>::min()) continue;

    bool removeValue = std::abs(val) <= mipsolver.mipdata_->feastol;

    if (!removeValue &&
        (globaldomain.col_lower_[i] == globaldomain.col_upper_[i] ||
         mipsolver.isColContinuous(i))) {
      // remove continuous entries and globally fixed entries whenever the
      // local LP's bound is not tighter than the global bound
      if (val > 0)
        removeValue = lp.col_lower_[i] - globaldomain.col_lower_[i] <=
                      mipsolver.mipdata_->feastol;
      else
        removeValue = globaldomain.col_upper_[i] - lp.col_upper_[i] <=
                      mipsolver.mipdata_->feastol;
    }

    if (removeValue) {
      if (val < 0) {
        if (globaldomain.col_upper_[i] == kHighsInf) {
          hasdualproof = false;
          return;
        }
        upper -= exactVal * globaldomain.col_upper_[i];
      } else {
        if (globaldomain.col_lower_[i] == -kHighsInf) {
          hasdualproof = false;
          return;
        }
        upper -= exactVal * globaldomain.col_lower_[i];
      }

      continue;
    }

    dualproofvals.push_back(val);
    dualproofinds.push_back(i);
  }

  dualproofrhs = static_cast<double>(upper);
  globaldomain.tightenCoefficients(dualproofinds.data(), dualproofvals.data(),
                                   dualproofinds.size(), dualproofrhs);

  mipsolver.mipdata_->debugSolution.checkCut(
      dualproofinds.data(), dualproofvals.data(), dualproofinds.size(),
      dualproofrhs);

  if (!mipsolver.mipdata_->parallelLockActive()) {
    mipsolver.mipdata_->cliquetable.extractCliquesFromCut(
        mipsolver, dualproofinds.data(), dualproofvals.data(),
        dualproofinds.size(), dualproofrhs);
  }
}

void HighsLpRelaxation::storeDualUBProof() {
  assert(lpsolver.getModelStatus() == HighsModelStatus::kObjectiveBound);

  dualproofinds.clear();
  dualproofvals.clear();

  if (lpsolver.getSolution().dual_valid) {
    bool use_worker_info = worker_ && mipsolver.mipdata_->parallelLockActive();
    hasdualproof =
        computeDualProof(use_worker_info ? worker_->getGlobalDomain()
                                         : mipsolver.mipdata_->getDomain(),
                         use_worker_info ? worker_->upper_limit
                                         : mipsolver.mipdata_->upper_limit,
                         dualproofinds, dualproofvals, dualproofrhs);
  } else {
    hasdualproof = false;
  }

  if (!hasdualproof) dualproofrhs = kHighsInf;
}

bool HighsLpRelaxation::checkDualProof() const {
  if (!hasdualproof) return true;
  if (dualproofrhs == kHighsInf) return false;

  HighsInt len = dualproofinds.size();

  HighsCDouble viol = -dualproofrhs;

  const HighsLp& lp = lpsolver.getLp();

  for (HighsInt i = 0; i != len; ++i) {
    HighsInt col = dualproofinds[i];
    if (dualproofvals[i] > 0) {
      if (lp.col_lower_[col] == -kHighsInf) return false;
      viol += dualproofvals[i] * lp.col_lower_[col];
    } else {
      assert(dualproofvals[i] < 0);
      if (lp.col_upper_[col] == kHighsInf) return false;
      viol += dualproofvals[i] * lp.col_upper_[col];
    }
  }

  return viol > mipsolver.mipdata_->feastol;
}

bool HighsLpRelaxation::computeDualInfProof(const HighsDomain& globaldomain,
                                            std::vector<HighsInt>& inds,
                                            std::vector<double>& vals,
                                            double& rhs) const {
  if (!hasdualproof) return false;

  assert(std::isfinite(dualproofrhs));

  inds = dualproofinds;
  vals = dualproofvals;
  rhs = dualproofrhs;
  return true;
}

void HighsLpRelaxation::storeBasis() {
  if (currentbasisstored || !lpsolver.getBasis().valid) return;
  std::shared_ptr<Checkpoint> checkpoint(new Checkpoint(),
                                         CheckpointDeleter());
  static_cast<HighsBasis&>(*checkpoint) = lpsolver.getBasis();
  const size_t numModelRows = getNumModelRows();
  if (numModelRows > 0) checkpoint->firstModelRowId = lprows[0].id;
  checkpoint->cutIds.reserve(lprows.size() - numModelRows);
  for (size_t k = numModelRows; k != lprows.size(); ++k)
    checkpoint->cutIds.push_back(lprows[k].id);
  if (mipsolver.options_mip_->mip_warm_install) {
    checkpoint->cutSlots.reserve(lprows.size() - numModelRows);
    for (size_t k = numModelRows; k != lprows.size(); ++k)
      checkpoint->cutSlots.emplace_back(lprows[k].cutpoolindex,
                                        lprows[k].index);
  }
  basischeckpoint = std::move(checkpoint);
  currentbasisstored = true;
}

bool HighsLpRelaxation::mapBasis(const HighsBasis& stored,
                                 const std::vector<uint64_t>& storedIds,
                                 HighsBasis& out) const {
  const HighsInt numCol = lpsolver.getLp().num_col_;
  const HighsInt numRow = lprows.size();
  assert(stored.row_status.size() == storedIds.size());
  out.clear();
  out.col_status = stored.col_status;
  out.row_status.assign(numRow, HighsBasisStatus::kBasic);
  bool clean = (HighsInt)stored.col_status.size() == numCol;

  HighsHashTable<uint64_t, HighsInt> storedRow;
  for (size_t i = 0; i != storedIds.size(); ++i) {
    // An LP can hold a worker's cut and its copy in the global pool, which are
    // one row here. Of a basic and a nonbasic row the nonbasic one stays: that
    // drops a row and a basic variable
    if (storedRow.insert(storedIds[i], (HighsInt)i)) continue;
    HighsInt& j = storedRow[storedIds[i]];
    if (stored.row_status[j] == HighsBasisStatus::kBasic) j = i;
  }
  std::vector<uint8_t> kept(storedIds.size(), 0);
  for (HighsInt i = 0; i != numRow; ++i) {
    const HighsInt* j = storedRow.find(lprows[i].id);
    if (j == nullptr) continue;
    out.row_status[i] = stored.row_status[*j];
    kept[*j] = 1;
  }

  for (size_t i = 0; i != storedIds.size(); ++i)
    if (!kept[i] && stored.row_status[i] != HighsBasisStatus::kBasic)
      clean = false;

  HighsInt numBasic = 0;
  for (HighsBasisStatus status : out.col_status)
    numBasic += status == HighsBasisStatus::kBasic;
  for (HighsBasisStatus status : out.row_status)
    numBasic += status == HighsBasisStatus::kBasic;
  clean = clean && numBasic == numRow;

  out.valid = false;
  out.alien = !clean;
  out.useful = true;
  return clean;
}

HighsLpRelaxation::WarmStart HighsLpRelaxation::warmInstall(
    const std::shared_ptr<const HighsBasis>& basis) {
  if (!basis || !std::get_deleter<CheckpointDeleter>(basis)) {
    solvePendingLp();
    return WarmStart::kCold;
  }
  // Its later solves can start from where this one ends
  if (pendingSolve == PendingSolve::kOriginal) solvePendingLp();
  const Checkpoint& stored = static_cast<const Checkpoint&>(*basis);
  const size_t numModelRows = getNumModelRows();
  if (stored.cutSlots.size() != stored.cutIds.size() ||
      stored.row_status.size() != numModelRows + stored.cutIds.size() ||
      (HighsInt)stored.col_status.size() != lpsolver.getNumCol()) {
    solvePendingLp();
    return WarmStart::kCold;
  }

  auto& pools = mipsolver.mipdata_->cutpools;
  const HighsCutPool& global = mipsolver.mipdata_->getCutPool();
  HighsCutPool& ownPool =
      worker_ ? worker_->getCutPool() : mipsolver.mipdata_->getCutPool();
  const HighsInt own = ownPool.index_;
  const bool carried = !stored.carried.empty();
  std::vector<HighsInt> inds;
  std::vector<double> vals;
  const bool threadSafe = mipsolver.mipdata_->parallelLockActive();

  HighsHashTable<uint64_t> inLp;
  for (const LpRow& row : lprows) inLp.insert(row.id);

  // The stored rows' ids, with a cut synced from another worker's pool taking
  // the id of its copy in the global pool
  std::vector<uint64_t> ids(numModelRows);
  std::iota(ids.begin(), ids.end(), stored.firstModelRowId);
  ids.insert(ids.end(), stored.cutIds.begin(), stored.cutIds.end());
  HighsCutSet cutset;
  HighsInt nnz = 0;
  bool missing = false;
  HighsHashTable<uint64_t> tight;
  bool twice = false;
  for (size_t k = numModelRows; k != ids.size(); ++k) {
    const HighsInt pool = stored.cutSlots[k - numModelRows].first;
    HighsInt from = -1;
    HighsInt cut = stored.cutSlots[k - numModelRows].second;
    if (pool == own && pools[own].holdsCut(cut, ids[k])) {
      from = own;
    } else {
      cut = global.findCut(ids[k]);
      if (cut != -1) {
        from = 0;
        ids[k] = global.getCutId(cut);
      }
    }
    if (stored.row_status[k] == HighsBasisStatus::kBasic) continue;
    if (from == -1 && carried && stored.carried[k - numModelRows]) {
      // gone from the pools this worker can read: add the copy to its own
      const HighsCutCopy& copy = *stored.carried[k - numModelRows];
      inds = copy.index;
      vals = copy.value;
      std::pair<HighsInt, HighsInt> duplicate(-1, -1);
      cut = ownPool.addCut(mipsolver, inds.data(), vals.data(), inds.size(),
                           copy.rhs, copy.integral, true, false, false,
                           &duplicate);
      from = own;
      // the copy of a conflict cut needs its slack in propagation again
      if (cut != -1)
        ownPool.setCutIsConflict(cut, copy.conflict);
      else
        std::tie(from, cut) = duplicate;
      if (cut != -1) ids[k] = pools[from].getCutId(cut);
      else from = -1;
    }
    if (from == -1) {
      missing = true;
      continue;
    }
    twice = !tight.insert(ids[k]) || twice;
    if (inLp.find(ids[k])) continue;
    inLp.insert(ids[k]);
    cutset.cutindices.push_back(cut);
    cutset.cutpools.push_back(from);
    nnz += pools[from].getRowLength(cut);
  }

  // a basis without some of its tight rows is no start, and neither is one with
  // two nonbasic copies of a cut: the LP keeps its own
  if (missing || twice) solvePendingLp();
  pendingSolve = PendingSolve::kNone;
  if (missing) return WarmStart::kPartial;

  if (cutset.numCuts() > 0) {
    cutset.resize(nnz);
    HighsInt pos = 0;
    for (HighsInt j = 0; j != cutset.numCuts(); ++j) {
      HighsCutPool& pool = pools[cutset.cutpools[j]];
      HighsInt len;
      const HighsInt* inds;
      const double* vals;
      pool.getCut(cutset.cutindices[j], len, inds, vals);
      cutset.ARstart_[j] = pos;
      std::copy(inds, inds + len, cutset.ARindex_.begin() + pos);
      std::copy(vals, vals + len, cutset.ARvalue_.begin() + pos);
      pos += len;
      cutset.lower_[j] = -kHighsInf;
      cutset.upper_[j] = pool.getRhs()[cutset.cutindices[j]];
      // A worker separates its own pool with thread_safe = false, which ages
      // and deletes every cut not marked as in an LP: only a cut of the global
      // pool can wait for performAging to mark it
      const bool ownCut = own != 0 && cutset.cutpools[j] == own;
      pool.cutAddedToLp(cutset.cutindices[j], threadSafe && !ownCut);
    }
    cutset.ARstart_[cutset.numCuts()] = pos;
    addCuts(cutset);
  }

  HighsBasis mapped;
  const bool clean = mapBasis(stored, ids, mapped);
  assert(clean || twice);
  if (!clean) return WarmStart::kPartial;
  lpsolver.setBasis(mapped, "HighsLpRelaxation::warmInstall");
  return WarmStart::kFull;
}

std::shared_ptr<const HighsBasis> HighsLpRelaxation::carryRows(
    const std::shared_ptr<const HighsBasis>& basis) const {
  if (!basis || !std::get_deleter<CheckpointDeleter>(basis)) return basis;
  const Checkpoint& stored = static_cast<const Checkpoint&>(*basis);
  const size_t numCuts = stored.cutSlots.size();
  if (numCuts != stored.cutIds.size()) return basis;
  const size_t numModelRows = stored.row_status.size() - numCuts;
  std::shared_ptr<Checkpoint> copy(new Checkpoint(stored), CheckpointDeleter());
  copy->carried.resize(numCuts);
  for (size_t i = 0; i != numCuts; ++i) {
    const HighsInt cut = stored.cutSlots[i].second;
    const HighsCutPool& pool =
        mipsolver.mipdata_->cutpools[stored.cutSlots[i].first];
    if (stored.row_status[numModelRows + i] != HighsBasisStatus::kBasic &&
        pool.holdsCut(cut, stored.cutIds[i]))
      copy->carried[i] = pool.copyCut(cut);
  }
  return copy;
}

double HighsLpRelaxation::computeObjectiveBound(
    const double lp_objective) const {
  // The node LP kernel has a certified bound
  if (nodeLpSolved) return certifiedBound(lp_objective);
  const HighsLp& lp = lpsolver.getLp();
  const HighsSolution& solution = lpsolver.getSolution();
  if (!solution.dual_valid) return lp_objective;
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const bool integral = mipdata.objectiveFunction.isIntegral();
  const bool improved =
      lpsolver.getOptions().dual_feasibility_tolerance <= kMinimumKktTolerance;
  // A dual may have the wrong sign by up to the dual tolerance. The objective
  // can then fall by the size of the dual times the distance to the bound that
  // its sign selects, until the dual is too small for the LP solver to improve
  double error = 0.0;
  double size = 0.0;
  auto add = [&](const double dual, const double value, const double bound) {
    size += std::fabs(dual * value);
    if (value == bound || std::fabs(dual) <= kMinimumKktTolerance) return;
    const double distance = std::fabs(value - bound);
    if (distance < kHighsInf || !improved) error += std::fabs(dual) * distance;
  };
  for (HighsInt iCol = 0; iCol != lp.num_col_; ++iCol) {
    const double dual = solution.col_dual[iCol];
    if (dual != 0)
      add(dual, solution.col_value[iCol],
          dual > 0 ? lp.col_lower_[iCol] : lp.col_upper_[iCol]);
  }
  for (HighsInt iRow = 0; iRow != lp.num_row_; ++iRow) {
    const double dual = solution.row_dual[iRow];
    if (dual == 0) continue;
    double bound = dual > 0 ? lp.row_lower_[iRow] : lp.row_upper_[iRow];
    if (std::fabs(bound) == kHighsInf) {
      // The bounds of the columns limit the activity of the row
      HighsInt len;
      const HighsInt* inds;
      const double* vals;
      getRow(iRow, len, inds, vals);
      bound = 0.0;
      for (HighsInt i = 0; i != len; ++i)
        bound +=
            vals[i] * ((dual > 0) == (vals[i] > 0) ? lp.col_lower_[inds[i]]
                                                   : lp.col_upper_[inds[i]]);
    }
    add(dual, solution.row_value[iRow], bound);
  }
  // Large duals also magnify the rounding errors of the model. The next
  // multiple of an integral objective must not be lost to them
  if (integral) error += 1e-15 * size;
  const double tolerance =
      integral ? mipdata.integralObjectiveTolerance()
               : std::max(mipdata.feastol, 1e-9 * std::fabs(lp_objective));
  return error > tolerance ? lp_objective - error : lp_objective;
}

bool HighsLpRelaxation::objectiveUnproven(double limit) const {
  // The node LP kernel would only give the same certified bound again
  if (nodeLpSolved || !unscaledDualFeasible(status) ||
      objective_bound == objective)
    return false;
  // No other LP solution takes the place of a missing bound
  if (objective_bound == -kHighsInf) return true;
  // An integral solution closes the node, because only better ones are of
  // interest then
  if (fractionalints.empty())
    limit = std::min(
        limit, mipsolver.mipdata_->computeNewUpperLimit(objective, 0.0, 0.0));
  return objective > limit && objective_bound <= limit;
}

HighsLpRelaxation::Status HighsLpRelaxation::improveDuals(HighsDomain* domain) {
  const HighsBasis basis = lpsolver.getBasis();
  const double dual_tolerance =
      lpsolver.getOptions().dual_feasibility_tolerance;
  lpsolver.setOptionValue("dual_feasibility_tolerance", kMinimumKktTolerance);
  resolveLp(domain);
  lpsolver.setOptionValue("dual_feasibility_tolerance", dual_tolerance);
  if (status == Status::kError) {
    // No result, such as at an iteration limit, so return to the first one
    lpsolver.setBasis(basis, "HighsLpRelaxation::improveDuals");
    resolveLp(domain);
  }
  return status;
}

void HighsLpRelaxation::recoverBasis() {
  if (basischeckpoint) {
    lpsolver.setBasis(*basischeckpoint, "HighsLpRelaxation::recoverBasis");
    currentbasisstored = true;
  }
}

void HighsLpRelaxation::setObjectiveLimit(double objlim) {
  double offset;
  if (mipsolver.mipdata_->objectiveFunction.isIntegral())
    offset = 0.5 / mipsolver.mipdata_->objectiveFunction.integralScale();
  else
    offset = std::max(1000.0 * mipsolver.mipdata_->feastol,
                      std::abs(objlim) * kHighsTiny);

  lpsolver.setOptionValue("objective_bound", objlim + offset);
}

// Sets up ipm to solve the LP of lpsolver with IPM and crossover, as after
// simplex has reached an iteration limit, and for the hand-off of the
// first root LP (see mip_root_lp_handoff). Returns whether it uses HiPO
bool HighsLpRelaxation::setupIpm(Highs& ipm, const bool root_handoff,
                                 const HighsInt simplex_iteration_count) {
  ipm.setProfiling(mipsolver.profiling_);
  ipm.setOptionValue("output_flag", false);
  // check if only root presolve is allowed
  const bool use_presolve = !mipsolver.options_mip_->mip_root_presolve_only;
  const std::string presolve =
      use_presolve ? kHighsChooseString : kHighsOffString;
  ipm.setOptionValue("presolve", presolve);
  // Determine the solver
  const std::string mip_ipm_solver = mipsolver.options_mip_->mip_ipm_solver;
  // Currently use HiPO by default and take action on failure
  // here. Later pass mip_ipm_solver and take action on failure in
  // solveLp
  bool use_hipo =
      /*
#ifdef HIPO
      // Later use HiPO by default
      mip_ipm_solver == kHighsChooseString ||
#endif
      */
      mip_ipm_solver == kHipoString ||
      // The hand-off of the first root LP uses HiPO by default, when it is
      // in the build: on the energy MIPs that reach the budget it beat IPX
      // on 9 of 10. Asked for HiPO without it, ipm would keep its default
      // solver and could repeat with simplex the LP simplex has given up
      (root_handoff && mip_ipm_solver == kHighsChooseString &&
       HighsExternalApi::isAvailable<HighsExtras::hipo>());
  // Later still, pass mip_ipm_solver and take action on failure in
  // solveLp
  const std::string ipm_solver = use_hipo ? kHipoString : kIpxString;
  ipm.setOptionValue("solver", ipm_solver);
  ipm.setOptionValue("ipm_iteration_limit", kMipIpmIterationLimit);
  mipsolver.mipdata_->passLp(lpsolver.getLp(), ipm);
  // todo @ Julian : If you remove this you can see the looping on
  // istanbul-no-cutoff
  if (!root_handoff)
    ipm.setOptionValue("simplex_iteration_limit", simplex_iteration_count);
  // The hand-off of the first root LP is the one IPM solve here that
  // can be long, so it gets the time the MIP has left
  if (root_handoff)
    ipm.setOptionValue(
        "time_limit",
        std::max(ipm.getRunTime() + mipsolver.options_mip_->time_limit -
                     mipsolver.timer_.read(),
                 0.0));
  return use_hipo;
}

// Solves the LP set up by setupIpm. A stop requested through stop_ipm
// interrupts IPM and skips the IPX fallback
void HighsLpRelaxation::optimizeIpm(Highs& ipm, const bool use_hipo,
                                    const std::atomic<bool>* stop_ipm) {
  const bool ipm_logging = false;
  if (ipm_logging) {
    std::string presolve;
    ipm.getOptionValue("presolve", presolve);
    printf(
        "HighsLpRelaxation::run After lpsolver reached iteration limit, "
        "solving with IPM, using presolve = %s\n",
        presolve.c_str());
    bool output_flag;
    ipm.getOptionValue("output_flag", output_flag);
    assert(output_flag == false);
    (void)output_flag;
    ipm.setOptionValue("output_flag", !mipsolver.submip);
  }
  mipsolver.profiling_->solveCall("LP3", mipsolver.submip);
  ipm.optimizeLp();
  if (ipm_logging) ipm.setOptionValue("output_flag", false);
  if (use_hipo && !ipm.getBasis().valid && !(stop_ipm && *stop_ipm)) {
    // HiPO has failed to get a solution, so try IPX
    highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                "HighsLpRelaxation::run HiPO has failed to get a valid "
                "basis: status = %s Try IPX\n",
                ipm.modelStatusToString(ipm.getModelStatus()).c_str());
    ipm.setOptionValue("solver", kIpxString);
    mipsolver.profiling_->solveCall("LP4", mipsolver.submip);
    ipm.optimizeLp();
  }
}

HighsLpRelaxation::Status HighsLpRelaxation::run(bool resolve_on_error) {
  assert(pendingSolve == PendingSolve::kNone);
  const HighsInfo& info = lpsolver.getInfo();
  const double this_time_limit =
      std::max(lpsolver.getRunTime() + mipsolver.options_mip_->time_limit -
                   mipsolver.timer_.read(),
               0.0);
  lpsolver.setOptionValue("time_limit", this_time_limit);
  // lpsolver.setOptionValue("output_flag", true);
  const bool valid_basis = lpsolver.getBasis().valid;

  if (mipsolver.profiling_->mip_ && !mipsolver.submip &&
      !this->solved_first_lp) {
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - start first LP solve (with%s basis)\n",
                 mipsolver.timer_.read(), valid_basis ? "" : "out");
  }
  // Determine the solver: simplex if there is a basis, otherwise
  // mip_lp_solver, or solver selection if that is "choose"
  std::string solver;
  lpsolver.getOptionValue("solver", solver);
  // Options that selection changes, which other solves of lpsolver, such as
  // after removing cuts, must see unchanged
  const HighsInt ipm_iteration_limit =
      lpsolver.getOptions().ipm_iteration_limit;
  const HighsInt solver_select_strategy =
      lpsolver.getOptions().solver_select_strategy;
  const bool solver_select_require_basis =
      lpsolver.getOptions().solver_select_require_basis;
  std::string use_solver;
  if (valid_basis) {
    use_solver = kSimplexString;
  } else {
    const std::string mip_lp_solver = mipsolver.options_mip_->mip_lp_solver;
    if (useIpm(mip_lp_solver)) {
      bool use_hipo = mip_lp_solver == kHipoString;
      use_solver = use_hipo ? kHipoString : kIpxString;
    } else if (mip_lp_solver == kHighsChooseString && !retrying_after_error &&
               useSolverSelection(
                   mipsolver.options_mip_->solver_select_strategy) &&
               lpsolver.getOptions().simplex_strategy !=
                   kSimplexStrategyPrimal) {
      // Defer the choice of simplex, IPX or HiPO to solveLp, so that it
      // is made using the LP after any presolve by lpsolver. The MIP
      // solver requires a basis. Primal simplex is only set when the
      // MIP solver must have it
      use_solver = kHighsChooseString;
      lpsolver.setOptionValue("solver_select_strategy",
                              mipsolver.options_mip_->solver_select_strategy);
      lpsolver.setOptionValue("solver_select_require_basis", true);
      // LPs with a simplex iteration limit, such as those in heuristics,
      // have a budget that selected IPM must also respect
      lpsolver.setOptionValue(
          "ipm_iteration_limit",
          lpsolver.getOptions().simplex_iteration_limit < kHighsIInf
              ? kMipIpmIterationLimit
              : kHighsIInf);
    } else {
      use_solver = kSimplexString;
    }
  }
  // The first root LP of the MIP, without a basis and without an iteration
  // limit of its own, gets a simplex budget of mip_root_lp_handoff_work
  // synthetic ticks. If simplex reaches it, the iteration limit case below
  // solves the LP with IPM and crossover. The budget is a count, so the
  // choice is deterministic
  const HighsInt simplex_iteration_limit =
      lpsolver.getOptions().simplex_iteration_limit;
  const bool first_root_lp = !solved_first_lp && !mipsolver.submip &&
                             mipsolver.mipdata_->numRestarts == 0;
  const bool root_handoff =
      use_solver == kSimplexString && !valid_basis && first_root_lp &&
      !retrying_after_error && resolve_on_error &&
      mipsolver.options_mip_->mip_root_lp_handoff &&
      mipsolver.options_mip_->mip_lp_solver == kHighsChooseString &&
      simplex_iteration_limit == kHighsIInf &&
      lpsolver.getOptions().simplex_strategy != kSimplexStrategyPrimal;
  const double handoff_work = mipsolver.options_mip_->mip_root_lp_handoff_work;
  // With more than one thread, IPM starts at once on a copy of the LP and
  // runs beside simplex. The budget still decides which answer is used, so
  // the result is that of the serial hand-off. A small LP finishes inside
  // the budget, and starting and stopping IPM beside it costs more than the
  // LP, so it is started only for LPs of kHandoffConcurrentNz nonzeros or
  // more. This changes only when IPM runs, not which answer is used
  const HighsInt kHandoffConcurrentNz = 10000;
  std::unique_ptr<Highs> handoff_ipm;
  std::atomic<bool> stop_ipm{false};
  highs::parallel::TaskGroup handoff_group;
  if (root_handoff) {
    lpsolver.setOptionValue("simplex_work_limit", handoff_work);
    if (highs::parallel::num_threads() > 1 &&
        lpsolver.getLp().a_matrix_.numNz() >= kHandoffConcurrentNz) {
      handoff_ipm.reset(new Highs);
      const bool use_hipo = setupIpm(*handoff_ipm, true, 0);
      handoff_ipm->setCallback(
          [](int, const std::string&, const HighsCallbackOutput*,
             HighsCallbackInput* data_in, void* data) {
            if (*static_cast<std::atomic<bool>*>(data))
              data_in->user_interrupt = true;
          },
          &stop_ipm);
      handoff_ipm->startCallback(kCallbackIpmInterrupt);
      Highs* ipm = handoff_ipm.get();
      handoff_group.spawn([this, ipm, use_hipo, &stop_ipm]() {
        optimizeIpm(*ipm, use_hipo, &stop_ipm);
      });
    }
  }
  HighsStatus callstatus;
  nodeLpSolved = false;
  // Now allowing the use of IPM at the root node
  lpsolver.setOptionValue("solver", use_solver);
  const bool use_choose = use_solver == kHighsChooseString;
  // Selection falls back to simplex itself if IPM fails, in solveLp
  bool use_ipm = useIpm(use_solver);
  bool use_simplex = !use_ipm;
  if (use_ipm) {
    assert(!valid_basis);
    const bool ipm_logging = false;
    if (ipm_logging) {
      std::string presolve;
      lpsolver.getOptionValue("presolve", presolve);
      printf(
          "HighsLpRelaxation::run Solving the root node with IPM, using "
          "presolve = %s\n",
          presolve.c_str());
      bool output_flag;
      lpsolver.getOptionValue("output_flag", output_flag);
      assert(output_flag == false);
      (void)output_flag;
      lpsolver.setOptionValue("output_flag", !mipsolver.submip);
    }
    const bool dump_ipm_lp = false;
    if (dump_ipm_lp && !mipsolver.submip) {
      const std::string file_name = mipsolver.model_->model_name_ + "_root.mps";
      printf("HighsMipSolverData::run Calling lpsolver.writeModel(%s)\n",
             file_name.c_str());
      lpsolver.writeModel(file_name);
      fflush(stdout);
      exit(1);
    }
    mipsolver.profiling_->solveCall("LP1", mipsolver.submip);
    callstatus = lpsolver.optimizeLp();
    if (ipm_logging) lpsolver.setOptionValue("output_flag", false);
    if (callstatus == HighsStatus::kError) {
      highsLogDev(
          mipsolver.options_mip_->log_options, HighsLogType::kInfo,
          "HighsLpRelaxation::run Solver \"%s\" has failed: status = %s, so "
          "use simplex\n",
          use_solver.c_str(),
          lpsolver.modelStatusToString(lpsolver.getModelStatus()).c_str());
      lpsolver.setOptionValue("solver", kSimplexString);
      use_simplex = true;
    }
  }
  if (use_simplex) {
    const bool profiling_submip = mipsolver.profiling_->isSubMip();
    mipsolver.profiling_->setSubMip(mipsolver.submip);
    if (mipsolver.profiling_->running(kSubSolverSubMip))
      printf(
          "HighsLpRelaxation::run Sub-MIP sub-solver clock running on thread "
          "%2d and this is %sMIP\n",
          int(mipsolver.profiling_->myThread()),
          mipsolver.submip ? "sub-" : "");
    mipsolver.profiling_->setSubMip(profiling_submip);
    mipsolver.profiling_->solveCall("LP2", mipsolver.submip);
    const HighsLp& lp = lpsolver.getLp();
    HighsWorkClock::add(
        HighsWorkClock::kLpEntry,
        int64_t{lp.num_col_} + lp.num_row_ + lp.a_matrix_.numNz());
    if (solveNodeLp())
      callstatus = HighsStatus::kOk;
    else {
      NODE_LP_STAT(NodeLpStats::Timer timer);
      callstatus = lpsolver.optimizeLp();
      HighsWorkClock::add(
          HighsWorkClock::kSimplexRow,
          int64_t{std::max(HighsInt{0}, info.simplex_iteration_count)} *
              lp.num_row_);
      NODE_LP_STAT(gNodeLpStats.highs++);
      NODE_LP_STAT(gNodeLpStats.highs_iterations +=
                   std::max(HighsInt{0}, info.simplex_iteration_count));
      NODE_LP_STAT(gNodeLpStats.highs_ticks += timer.read());
    }
  }
  if (root_handoff) {
    // No later solve of this LP, at a node or after a restart, may inherit
    // the budget
    lpsolver.setOptionValue("simplex_work_limit", kHighsInf);
    // Simplex finished inside its budget or failed: the concurrent IPM is
    // not used
    if (handoff_ipm &&
        (callstatus == HighsStatus::kError ||
         lpsolver.getModelStatus() != HighsModelStatus::kIterationLimit)) {
      stop_ipm = true;
      handoff_group.taskWait();
      handoff_ipm.reset();
    }
    highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                "Root LP hand-off: %d rows, %d columns, %d nonzeros, "
                "work limit %.4g, work %.4g, %d iterations, status %s, "
                "%.2fs\n",
                int(lpsolver.getLp().num_row_), int(lpsolver.getLp().num_col_),
                int(lpsolver.getLp().a_matrix_.value_.size()), handoff_work,
                lpsolver.getSimplexWork(), int(info.simplex_iteration_count),
                lpsolver.modelStatusToString(lpsolver.getModelStatus()).c_str(),
                mipsolver.timer_.read());
  }
  if (use_choose)
    highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                "HighsLpRelaxation::run Solver selection: %d IPM and %d "
                "simplex iterations\n",
                int(info.ipm_iteration_count),
                int(info.simplex_iteration_count));
  // Revert the value of lpsolver.options_.solver
  lpsolver.setOptionValue("solver", solver);
  if (use_choose) {
    lpsolver.setOptionValue("solver_select_strategy", solver_select_strategy);
    lpsolver.setOptionValue("solver_select_require_basis",
                            solver_select_require_basis);
    lpsolver.setOptionValue("ipm_iteration_limit", ipm_iteration_limit);
  }
  if (mipsolver.profiling_->mip_ && !mipsolver.submip &&
      !this->solved_first_lp) {
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "MIP-Timing: %11.2g - finish first LP solve\n",
                 mipsolver.timer_.read());
  }
  this->solved_first_lp = true;
  HighsInt itercount = -1;
  if (use_simplex) {
    itercount = std::max(HighsInt{0}, info.simplex_iteration_count);
    // Iteration limits are multiples of the root LP's count, so must not
    // be left at zero if selection chose IPM
    if (use_choose)
      itercount += std::max(HighsInt{0}, info.ipm_iteration_count) +
                   std::max(HighsInt{0}, info.crossover_iteration_count);
    // After a hand-off, the root LP's count is that of the whole solve:
    // the budget, IPM and crossover, as if one solver had done it
    itercount += handoff_iters;
    handoff_iters = 0;
    numlpiters += itercount;
    HighsRoundEnd::publishWorkClock();
  }

  if (callstatus == HighsStatus::kError) {
    lpsolver.clearSolver();
#if 0
    // first try to use the primal simplex solver starting from the last basis
    if (lpsolver.getOptions().simplex_strategy == kSimplexStrategyDual) {
      lpsolver.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
      recoverBasis();
      auto retval = run(resolve_on_error);
      lpsolver.setOptionValue("simplex_strategy", kSimplexStrategyDual);

      return retval;
    }
#endif

    if (resolve_on_error) {
      // still an error: now try to solve with presolve from scratch
      lpsolver.setOptionValue("simplex_strategy", kSimplexStrategyDual);
      lpsolver.setOptionValue("presolve", kHighsOnString);
      retrying_after_error = true;
      auto retval = run(false);
      retrying_after_error = false;
      lpsolver.setOptionValue("presolve", kHighsOffString);

      return retval;
    }

    recoverBasis();

    return Status::kError;
  }

  HighsModelStatus model_status = lpsolver.getModelStatus();
  switch (model_status) {
    case HighsModelStatus::kObjectiveBound:
      ++numSolved;
      if (itercount >= 0)
        avgSolveIters +=
            (itercount - avgSolveIters) / static_cast<double>(numSolved);

      storeDualUBProof();
      return Status::kInfeasible;
    case HighsModelStatus::kInfeasible: {
      if (first_root_lp && lpsolver.getModelPresolveStatus() ==
                               HighsPresolveStatus::kInfeasible) {
        // Rounding errors in the presolve of the LP can be the reason. For the
        // first root LP that would decide the whole MIP, so solve it again
        // without presolve, with the same limits. If that has no result, then
        // the LP is still taken as infeasible
        const double start_time = mipsolver.timer_.read();
        if (root_handoff)
          lpsolver.setOptionValue("simplex_work_limit", handoff_work);
        lpsolver.setOptionValue("presolve", kHighsOffString);
        const Status status_without_presolve = run(false);
        lpsolver.setOptionValue("presolve", kHighsOnString);
        lpsolver.setOptionValue("simplex_work_limit", kHighsInf);
        highsLogDev(
            mipsolver.options_mip_->log_options, HighsLogType::kInfo,
            "Presolve finds the first root LP infeasible: status %s "
            "without presolve, %.2gs\n",
            lpsolver.modelStatusToString(lpsolver.getModelStatus()).c_str(),
            mipsolver.timer_.read() - start_time);
        if (status_without_presolve != Status::kError)
          return status_without_presolve;
        hasdualproof = false;
        return Status::kInfeasible;
      }
      ++numSolved;
      if (itercount >= 0)
        avgSolveIters +=
            (itercount - avgSolveIters) / static_cast<double>(numSolved);

      storeDualInfProof();
      if (true || checkDualProof()) return Status::kInfeasible;
      // /printf("infeasibility proof not valid\n");
      hasdualproof = false;

      // HighsInt scalestrategy = lpsolver.getOptions().simplex_scale_strategy;
      // if (scalestrategy != kSimplexScaleStrategyOff) {
      //   lpsolver.setOptionValue("simplex_scale_strategy",
      //                           kSimplexScaleStrategyOff);
      //   HighsBasis basis = lpsolver.getBasis();
      //   lpsolver.clearSolver();
      //   lpsolver.setBasis(basis);
      //   auto tmp = run(resolve_on_error);
      //   lpsolver.setOptionValue("simplex_scale_strategy", scalestrategy);
      //   if (!scaledOptimal(tmp)) {
      //     lpsolver.clearSolver();
      //     lpsolver.setBasis(basis);
      //   }
      //   return tmp;
      // }
      //
      // // trust the primal simplex result without scaling
      // if (lpsolver.getModelStatus() == HighsModelStatus::kInfeasible)
      //   return Status::kInfeasible;

      // highsLogUser(mipsolver.options_mip_->log_options,
      //                 HighsLogType::kWarning,
      //                 "LP failed to reliably determine infeasibility\n");

      // printf("error: unreliable infeasibilities, modelstatus = %"
      // HIGHSINT_FORMAT " (scaled
      // %" HIGHSINT_FORMAT ")\n",
      //        (HighsInt)lpsolver.getModelStatus(),
      //        (HighsInt)lpsolver.getModelStatus(true));
      return Status::kError;
    }
    case HighsModelStatus::kUnbounded:
      // If unboundedness is detected in the presolved LP, then
      // postsolve cannot be run, so there is no basis. Returning
      // Status::kError as a result yielded #1962, where the root node
      // is unbounded.
      if (info.basis_validity == kBasisValidityInvalid)
        highsLogUser(mipsolver.options_mip_->log_options,
                     HighsLogType::kWarning,
                     "HighsLpRelaxation::run LP is unbounded with no basis, "
                     "but not returning Status::kError\n");
      if (info.primal_solution_status == kSolutionStatusFeasible) {
        if (!mipsolver.mipdata_->parallelLockActive() || !worker_) {
          mipsolver.mipdata_->trySolution(lpsolver.getSolution().col_value,
                                          kSolutionSourceUnbounded);
        } else {
          worker_->trySolution(lpsolver.getSolution().col_value,
                               kSolutionSourceUnbounded);
        }
      }

      return Status::kUnbounded;
    case HighsModelStatus::kUnknown:
      if (info.basis_validity == kBasisValidityInvalid) return Status::kError;
      // fall through
    case HighsModelStatus::kOptimal:
      assert(info.max_primal_infeasibility >= 0);
      assert(info.max_dual_infeasibility >= 0);
      ++numSolved;
      if (itercount >= 0)
        avgSolveIters +=
            (itercount - avgSolveIters) / static_cast<double>(numSolved);
      if (info.max_primal_infeasibility <= mipsolver.mipdata_->feastol &&
          info.max_dual_infeasibility <= mipsolver.mipdata_->feastol)
        return Status::kOptimal;

      if (info.max_primal_infeasibility <= mipsolver.mipdata_->feastol)
        return Status::kUnscaledPrimalFeasible;

      if (info.max_dual_infeasibility <= mipsolver.mipdata_->feastol)
        return Status::kUnscaledDualFeasible;

      if (model_status == HighsModelStatus::kOptimal)
        return Status::kUnscaledInfeasible;

      return Status::kError;
    case HighsModelStatus::kIterationLimit: {
      if (!mipsolver.submip && resolve_on_error) {
        Highs local_ipm;
        if (!handoff_ipm)
          optimizeIpm(local_ipm, setupIpm(local_ipm, root_handoff,
                                          info.simplex_iteration_count));
        // A concurrent hand-off has solved the same LP with the same
        // options, so the result does not depend on the thread count
        if (handoff_ipm) handoff_group.taskWait();
        Highs& ipm = handoff_ipm ? *handoff_ipm : local_ipm;
        if (root_handoff)
          highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                      "Root LP hand-off: IPM %s, %d IPM and %d crossover "
                      "iterations, basis %s, %.2fs\n",
                      ipm.modelStatusToString(ipm.getModelStatus()).c_str(),
                      int(ipm.getInfo().ipm_iteration_count),
                      int(ipm.getInfo().crossover_iteration_count),
                      ipm.getBasis().valid ? "valid" : "invalid",
                      mipsolver.timer_.read());
        if (root_handoff) {
          numlpiters -= itercount;
          handoff_iters =
              itercount +
              std::max(HighsInt{0}, ipm.getInfo().ipm_iteration_count) +
              std::max(HighsInt{0}, ipm.getInfo().crossover_iteration_count);
        }
        lpsolver.setBasis(ipm.getBasis(), "HighsLpRelaxation::run IPM basis");
        handoff_ipm.reset();
        return run(false);
      }

      // printf("error: lpsolver reached iteration limit\n");
      return Status::kError;
    }
    case HighsModelStatus::kTimeLimit:
      return Status::kError;
    default:
      // printf("error: lpsolver stopped with unexpected status %"
      // HIGHSINT_FORMAT "\n",
      //        (HighsInt)model_status);
      highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kWarning,
                   "LP solved to unexpected status: %s\n",
                   lpsolver.modelStatusToString(model_status).c_str());
      return Status::kError;
  }
}

HighsLpRelaxation::Status HighsLpRelaxation::resolveLp(HighsDomain* domain) {
  fractionalints.clear();

  bool solveagain;
  do {
    solveagain = false;
    if (domain) flushDomain(*domain);
    status = run();

    switch (status) {
      case Status::kUnscaledInfeasible:
      case Status::kUnscaledDualFeasible:
      case Status::kUnscaledPrimalFeasible:
      case Status::kOptimal: {
        HighsHashTable<HighsInt, std::pair<double, int>> fracints(
            maxNumFractional);
        std::unique_ptr<HighsHashTable<HighsInt, std::pair<double, int>>>
            roundints;
        const bool symBranchingCol =
            adjustSymBranchingCol &&
            mipsolver.mipdata_->symmetries.columnToOrbitope.size() != 0;
        const HighsSolution& sol = lpsolver.getSolution();

        HighsCDouble objsum = 0;
        bool roundable = true;
        const HighsDomain& globaldom =
            (worker_ && mipsolver.mipdata_->parallelLockActive())
                ? worker_->getGlobalDomain()
                : mipsolver.mipdata_->getDomain();

        for (HighsInt i : mipsolver.mipdata_->integral_cols) {
          // for the fractionality we assume that LP bounds are not violated
          // bounds that are violated by the unscaled LP are indicated by the
          // return status already
          double val = std::max(
              std::min(sol.col_value[i], lpsolver.getLp().col_upper_[i]),
              lpsolver.getLp().col_lower_[i]);

          if (fractionality(val) > mipsolver.mipdata_->feastol) {
            HighsInt col = i;
            roundable = roundable && (mipsolver.mipdata_->uplocks[col] == 0 ||
                                      mipsolver.mipdata_->downlocks[col] == 0);

            const HighsCliqueTable::Substitution* subst =
                mipsolver.mipdata_->cliquetable.getSubstitution(col);
            while (subst != nullptr) {
              if (lpsolver.getLp().col_lower_[subst->replace.col] ==
                  lpsolver.getLp().col_upper_[subst->replace.col]) {
                if (domain) {
                  domain->fixCol(
                      col, subst->replace.weight(lpsolver.getLp().col_lower_));
                  if (domain->infeasible()) {
                    objective = kHighsInf;
                    status = Status::kInfeasible;
                    return status;
                  }
                } else
                  break;
              }

              // Spot cases where a global domain change during the search has
              // led to a clique and the local domain has branched into a state
              // where the clique subst. would be invalid for the local domain.
              // TODO: Turn into assert when search becomes parallel
              if (domain) {
                double replace_val = subst->replace.val == 0 ? 1.0 - val : val;
                double replace_lb = domain->col_lower_[subst->replace.col];
                double replace_ub = domain->col_upper_[subst->replace.col];
                double feastol = mipsolver.mipdata_->feastol;
                if ((replace_val < replace_lb - feastol) ||
                    (replace_val > replace_ub + feastol)) {
                  break;
                }
              }

              col = subst->replace.col;
              if (subst->replace.val == 0) val = 1.0 - val;

              subst = mipsolver.mipdata_->cliquetable.getSubstitution(col);
            }

            if (symBranchingCol) {
              const HighsInt roundCol = col;
              col = mipsolver.mipdata_->symmetries.getBranchingColumn(
                  getLp().col_lower_, getLp().col_upper_, col);
              if (roundable && (roundints || col != roundCol)) {
                if (!roundints) {
                  // Initialise the data structure with previous
                  // entries that require no symmetry
                  roundints.reset(
                      new HighsHashTable<HighsInt, std::pair<double, int>>(
                          maxNumFractional));
                  for (const auto& entry : fracints) {
                    roundints->insert(entry.key(), entry.value());
                  }
                }
                auto& pair = (*roundints)[roundCol];
                pair.first += val;
                pair.second += 1;
              }
            }

            auto& pair = fracints[col];
            pair.first += val;
            pair.second += 1;
          } else {
            if (lpsolver.getBasis().col_status[i] == HighsBasisStatus::kBasic)
              continue;

            const double glb = globaldom.col_lower_[i];
            const double gub = globaldom.col_upper_[i];

            if (std::min(gub - sol.col_value[i], sol.col_value[i] - glb) <=
                mipsolver.mipdata_->feastol)
              continue;

            const auto& matrix = lpsolver.getLp().a_matrix_;
            const HighsInt colStart =
                matrix.start_[i] + (mipsolver.model_->a_matrix_.start_[i + 1] -
                                    mipsolver.model_->a_matrix_.start_[i]);
            const HighsInt colEnd = matrix.start_[i + 1];

            // skip further checks if the column has no entry in any cut
            if (colStart == colEnd) continue;

            for (HighsInt j = colStart; j < colEnd; ++j) {
              HighsInt row = matrix.index_[j];
              assert(row >= mipsolver.numRow());

              // age is already zero, so irrelevant whether we reset it
              if (lprows[row].age == 0) continue;

              // check that row has no slack in the current solution
              if (sol.row_value[row] <
                  getLp().row_upper_[row] - mipsolver.mipdata_->feastol)
                continue;

              lprows[row].age = 0;
            }
          }
        }

        maxNumFractional =
            std::max((HighsInt)fracints.size(), maxNumFractional);

        if (domain && !domain->getChangedCols().empty()) {
          // printf("resolving due to fixings of substituted columns\n");
          solveagain = true;
          continue;
        }

        for (const auto& it : fracints) {
          fractionalints.emplace_back(
              it.key(), it.value().first / (double)it.value().second);
        }

        if (roundable && !fractionalints.empty()) {
          std::vector<double> roundsol = sol.col_value;

          auto roundColumn = [&](HighsInt col, double val) {
            // round based on locks and sign of objective coefficient
            if (mipsolver.mipdata_->uplocks[col] == 0 &&
                (mipsolver.colCost(col) < 0 ||
                 mipsolver.mipdata_->downlocks[col] != 0)) {
              // round up
              roundsol[col] =
                  std::min(std::ceil(val - mipsolver.mipdata_->feastol),
                           lpsolver.getLp().col_upper_[col] == kHighsInf
                               ? kHighsInf
                               : std::floor(lpsolver.getLp().col_upper_[col] +
                                            mipsolver.mipdata_->feastol));
            } else {
              // round down
              roundsol[col] =
                  std::max(std::floor(val + mipsolver.mipdata_->feastol),
                           lpsolver.getLp().col_lower_[col] == -kHighsInf
                               ? -kHighsInf
                               : std::ceil(lpsolver.getLp().col_lower_[col] -
                                           mipsolver.mipdata_->feastol));
            }
          };

          if (roundints) {
            for (const auto& entry : *roundints) {
              roundColumn(entry.key(),
                          entry.value().first /
                              static_cast<double>(entry.value().second));
            }
          } else {
            for (const auto& fracint : fractionalints) {
              roundColumn(fracint.first, fracint.second);
            }
          }

          const auto& cliquesubst =
              mipsolver.mipdata_->cliquetable.getSubstitutions();
          for (HighsInt k = cliquesubst.size() - 1; k >= 0; --k) {
            if (cliquesubst[k].replace.val == 0)
              roundsol[cliquesubst[k].substcol] =
                  1 - roundsol[cliquesubst[k].replace.col];
            else
              roundsol[cliquesubst[k].substcol] =
                  roundsol[cliquesubst[k].replace.col];
          }

          for (HighsInt i = 0; i != mipsolver.numCol(); ++i)
            objsum +=
                static_cast<HighsCDouble>(roundsol[i]) * mipsolver.colCost(i);

          roundNodeLpPoint(roundsol, static_cast<double>(objsum));
          if (!mipsolver.mipdata_->parallelLockActive() || !worker_) {
            mipsolver.mipdata_->addIncumbent(
                roundsol, static_cast<double>(objsum), kSolutionSourceSolveLp);
          } else {
            worker_->addIncumbent(roundsol, static_cast<double>(objsum),
                                  kSolutionSourceSolveLp);
          }
          objsum = 0;
        }

        for (HighsInt i = 0; i != mipsolver.numCol(); ++i)
          objsum += static_cast<HighsCDouble>(sol.col_value[i]) *
                    mipsolver.colCost(i);

        if (fractionalints.empty() && unscaledPrimalFeasible(status))
          roundNodeLpPoint(const_cast<std::vector<double>&>(sol.col_value),
                           static_cast<double>(objsum));

        if (fractionalints.empty() && !unscaledPrimalFeasible(status)) {
          std::vector<double> fixSol = sol.col_value;
          for (HighsInt i = 0; i < mipsolver.numCol(); ++i) {
            if (fixSol[i] < lpsolver.getLp().col_lower_[i])
              fixSol[i] = lpsolver.getLp().col_lower_[i];
            else if (fixSol[i] > lpsolver.getLp().col_upper_[i])
              fixSol[i] = lpsolver.getLp().col_upper_[i];
            else if (mipsolver.isColIntegral(i))
              fixSol[i] = std::round(fixSol[i]);
          }

          if (mipsolver.mipdata_->checkSolution(fixSol)) {
            const_cast<std::vector<double>&>(sol.col_value) = std::move(fixSol);
            if (unscaledDualFeasible(status))
              status = Status::kOptimal;
            else
              status = Status::kUnscaledPrimalFeasible;
          }
        }

        objective = static_cast<double>(objsum);
        objective_bound = unscaledDualFeasible(status)
                              ? computeObjectiveBound(objective)
                              : -kHighsInf;
        break;
      }
      case Status::kInfeasible:
        objective = kHighsInf;
        objective_bound = kHighsInf;
        break;
      default:
        break;
    }
  } while (solveagain);

  return status;
}

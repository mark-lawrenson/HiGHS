/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file presolve/HPresolve.h
 * @brief
 */
#ifndef PRESOLVE_HIGHS_PRESOLVE_H_
#define PRESOLVE_HIGHS_PRESOLVE_H_
#include <algorithm>
#include <cassert>
#include <cmath>
#include <list>
#include <queue>
#include <set>
#include <unordered_map>
#include <vector>

#include "lp_data/HConst.h"
#include "lp_data/HStruct.h"
#include "lp_data/HighsLp.h"
#include "lp_data/HighsOptions.h"
#include "mip/HighsMipSolver.h"
#include "presolve/HPresolveAnalysis.h"
#include "presolve/HPresolveCliqueTable.h"
#include "util/HighsCDouble.h"
#include "util/HighsHash.h"
#include "util/HighsHashTree.h"
#include "util/HighsLinearSumBounds.h"
#include "util/HighsMatrixSlice.h"

namespace presolve {

class HighsPostsolveStack;

class HPresolve {
  // pointer to model and options that where presolved
  HighsLp* model;
  const HighsOptions* options;
  HighsTimer* timer;
  HighsMipSolver* mipsolver = nullptr;
  HPresolveCliqueTable presolveCliqueTable;
  double primal_feastol;
  bool may_require_basis_postsolve_;
  bool may_require_dual_postsolve_;
  std::vector<HighsBool> allow_rule_;

  // triplet storage
  std::vector<double> Avalue;
  // bound on the absolute error of each value, from the rounding of the input
  // and of the reductions that computed the value
  std::vector<double> Aerror;
  // largest absolute value that the sides of each row have had, in the scale of
  // the row. A side keeps the rounding error of its former values, also when a
  // large term has moved to it and left a small one
  std::vector<double> rowMagnitude;
  std::vector<HighsInt> Arow;
  std::vector<HighsInt> Acol;

  // linked list links for column based links for each nonzero
  std::vector<HighsInt> colhead;
  std::vector<HighsInt> Anext;
  std::vector<HighsInt> Aprev;

  // splay tree links for row based iteration and nonzero lookup
  std::vector<HighsInt> rowroot;
  std::vector<HighsInt> ARleft;
  std::vector<HighsInt> ARright;

  // length of rows and columns
  std::vector<HighsInt> rowsize;
  std::vector<HighsInt> rowsizeInteger;
  std::vector<HighsInt> rowsizeImplInt;
  // number of singleton columns in a row
  std::vector<HighsInt> rowsizeSingleton;
  std::vector<HighsInt> colsize;

  // vector to store the nonzero positions of a row
  std::vector<HighsInt> rowpositions;

  // stack to reuse free slots
  std::vector<HighsInt> freeslots;

  // vectors holding implied bounds on primal and dual variables as well as
  // their origins
  std::vector<double> implColLower;
  std::vector<double> implColUpper;
  std::vector<HighsInt> colLowerSource;
  std::vector<HighsInt> colUpperSource;
  std::vector<double> rowDualLower;
  std::vector<double> rowDualUpper;
  std::vector<double> implRowDualLower;
  std::vector<double> implRowDualUpper;
  std::vector<HighsInt> rowDualLowerSource;
  std::vector<HighsInt> rowDualUpperSource;
  std::vector<std::set<HighsInt>> colImplSourceByRow;
  std::vector<std::set<HighsInt>> implRowDualSourceByCol;

  // implied bounds on values of primal and dual rows computed from the bounds
  // of primal and dual variables
  HighsLinearSumBounds impliedRowBounds;
  HighsLinearSumBounds impliedDualRowBounds;

  std::vector<HighsInt> changedRowIndices;
  std::vector<HighsBool> changedRowFlag;
  std::vector<HighsInt> changedColIndices;
  std::vector<HighsBool> changedColFlag;

  std::vector<std::pair<HighsInt, HighsInt>> substitutionOpportunities;

  std::unordered_map<HighsInt,
                     HighsHashTree<std::pair<HighsInt, HighsInt>, double>>
      liftingOpportunities;

  // set with the sizes and indices of equation rows sorted by the size and a
  // vector to access there iterator positions in the set by index for quick
  // removal
  std::set<std::pair<HighsInt, HighsInt>> equations;
  std::vector<std::set<std::pair<HighsInt, HighsInt>>::iterator> eqiters;

  bool shrinkProblemEnabled;
  size_t reductionLimit;
  size_t last_reduction_;
  size_t num_check_limits_;

  // vectors storing singleton rows and columns
  std::vector<HighsInt> singletonRows;
  std::vector<HighsInt> singletonColumns;

  // flags to mark rows/columns as deleted
  std::vector<HighsBool> rowDeleted;
  std::vector<HighsBool> colDeleted;

  // flags to skip repeated single-equation handling (dual fixing) on unchanged
  // rows
  std::vector<HighsBool> singleEquationChecked;

  // HighsHashHelpers::sparse_monomial of each index, computed once for the
  // hashes of parallel row and column detection
  std::vector<std::uint64_t> sparseMonomials;

  std::vector<uint16_t> numProbes;

  int64_t probingContingent;
  HighsInt probingNumDelCol;
  HighsInt numProbed;

  // counters for number of deleted rows and columns
  HighsInt numDeletedRows;
  HighsInt numDeletedCols;

  // number of rows with singleEquationChecked set, so that marking a changed
  // column can skip clearing the flags of its rows when none is set
  HighsInt numSingleEquationChecked;

  // store old problem sizes to compute percentage reductions in
  // presolve loop
  HighsInt oldNumCol;
  HighsInt oldNumRow;
  bool probingEarlyAbort;

  // whether to check that the aggregator does not lose the symmetry of the
  // model, the work spent on that so far, and whether it did
  bool checkAggregatorSymmetry = false;
  int64_t aggregatorSymmetryWork = 0;
  bool aggregatorLostSymmetry_ = false;

  enum class Result {
    kOk,
    kPrimalInfeasible,
    kDualInfeasible,
    kStopped,
    kOutOfMemory,
    kException,
    kSymmetryLost
  };

  struct StatusResult {
   private:
    bool my_flag;
    Result my_result;

   public:
    // clang-format off
    StatusResult(bool flag) : my_flag(flag), my_result(Result::kOk) {};
    // clang-format on
    StatusResult(Result result) : my_result(result) {
      my_flag = (result == Result::kOk);
    };
    explicit operator bool() const { return my_flag; };
    explicit operator Result() const { return my_result; };
  };

  HighsPresolveStatus presolve_status_;
  HPresolveAnalysis analysis_;

  // private functions for different shared functionality and matrix
  // modification

  bool reducedToEmpty() const {
    return numDeletedCols == model->num_col_ &&
           numDeletedRows == model->num_row_;
  }

  bool hasPresolveDataStructures() const { return colDeleted.size() > 0; }

  void chooseRules();

  void link(HighsInt pos);

  void unlink(HighsInt pos);

  void markChangedRow(HighsInt row);

  void markChangedCol(HighsInt col);

  bool resetSingleEquationChecked(HighsInt row);

  double getMaxAbsColVal(HighsInt col) const;

  double getMaxAbsRowVal(HighsInt row) const;

  // whether the row cannot determine a column with this coefficient. A miss of
  // the feasibility tolerance in the row then moves the column by one or more,
  // and substituting the column magnifies the rounding errors of the row
  bool isTinyInRow(HighsInt row, double val) const;

  bool checkUpdateColImpliedBounds(HighsInt row, double* rowLower = nullptr,
                                   double* rowUpper = nullptr) const;

  Result updateColImpliedBounds(HighsInt row, HighsInt col, double val);

  Result updateColImpliedBounds(HighsInt row);

  bool checkUpdateRowDualImpliedBounds(HighsInt col,
                                       double* dualRowLower = nullptr,
                                       double* dualRowUpper = nullptr) const;

  void updateRowDualImpliedBounds(HighsInt row, HighsInt col, double val);

  void updateRowDualImpliedBounds(HighsInt col);

  void resetColImpliedBounds(HighsInt col, HighsInt row = -1);

  void resetRowDualImpliedBounds(HighsInt row, HighsInt col = -1);

  void resetColImpliedBoundsDerivedFromRow(HighsInt row);

  void resetColImpliedBoundsDerivedFromRowSide(HighsInt row, bool isLowerSide,
                                               HighsInt skipCol = -1);

  void resetRowDualImpliedBoundsDerivedFromCol(HighsInt col);

  void resetRowDualImpliedBoundsIfDualSideLost(HighsInt col, bool isLowerBound);

  void matrixNonZeroChanged(HighsInt row, HighsInt col, double oldCoef,
                            double newCoef, bool rowIsDeleted,
                            bool colIsDeleted);

  void changeRowLower(HighsInt row, double newLower,
                      bool skipRowDualUpdate = false);

  void changeRowUpper(HighsInt row, double newUpper,
                      bool skipRowDualUpdate = false);

  void addToRowLower(HighsInt row, const HighsCDouble& delta);

  void addToRowUpper(HighsInt row, const HighsCDouble& delta);

  bool rowCoefficientsIntegral(HighsInt row, double scale) const;

  bool isBinary(HighsInt col) const;

  bool isImpliedFree(HighsInt col) const;

  bool isDualImpliedFree(HighsInt row) const;

  bool isDualImpliedLeq(HighsInt row) const;

  bool isDualImpliedLeq(HighsInt row, double implUpper) const;

  bool isDualImpliedGeq(HighsInt row) const;

  bool isDualImpliedGeq(HighsInt row, double implLower) const;

  void dualImpliedFreeGetRhsAndRowType(HighsInt row, double& rhs,
                                       HighsPostsolveStack::RowType& rowType,
                                       bool relaxRowDualBounds = false);

  bool isEquation(HighsInt row) const;

  // Is the row a cut? After a root restart the cuts of the LP are rows of the
  // model until presolve is done, when they move back to the cut pool. A cut
  // can be valid only because of a row of the model, so no such row may be
  // weakened or removed because of a cut row.
  bool isCutRow(HighsInt row) const;

  // Is the row an equation that holds in the model without its cut rows?
  bool isModelEquation(HighsInt row) const;

  bool isRanged(HighsInt row) const;

  bool isRedundant(HighsInt row, double sumLower, double sumUpper) const;

  bool isRedundant(HighsInt row) const;

  bool yieldsImpliedLowerBound(HighsInt row, double val) const;

  bool yieldsImpliedUpperBound(HighsInt row, double val) const;

  bool isImpliedEquationAtLower(HighsInt row) const;

  bool isImpliedEquationAtLower(HighsInt row, double implDualLower) const;

  bool isImpliedEquationAtUpper(HighsInt row) const;

  bool isImpliedEquationAtUpper(HighsInt row, double implDualUpper) const;

  StatusResult isImpliedIntegral(HighsInt col);

  StatusResult isImpliedInteger(HighsInt col) const;

  StatusResult convertImpliedInteger(HighsInt col, HighsInt row = -1,
                                     bool skipInputChecks = false);

  bool isLowerImplied(HighsInt col) const;

  bool isLowerImplied(HighsInt col, double implLower) const;

  bool isLowerStrictlyImplied(HighsInt col, double* tolerance = nullptr) const;

  bool isUpperImplied(HighsInt col) const;

  bool isUpperImplied(HighsInt col, double implUpper) const;

  bool isUpperStrictlyImplied(HighsInt col, double* tolerance = nullptr) const;

  bool isStrictlyImpliedForDual(HighsInt col, bool isLowerBound) const;

  HighsInt countFillin(HighsInt row);

  void reinsertEquation(HighsInt row);

  void clearLiftingOpportunities(HighsInt row) {
    auto search = liftingOpportunities.find(row);
    if (search != liftingOpportunities.end()) search->second.clear();
  };

#ifndef NDEBUG
  void debugPrintRow(HighsPostsolveStack& postsolve_stack, HighsInt row);
#endif

  HighsInt findNonzero(HighsInt row, HighsInt col);

  bool okSetupErrors();

  bool okFromCSC(const std::vector<double>& Aval,
                 const std::vector<HighsInt>& Aindex,
                 const std::vector<HighsInt>& Astart);

  bool okFromCSR(const std::vector<double>& ARval,
                 const std::vector<HighsInt>& ARindex,
                 const std::vector<HighsInt>& ARstart);

  void toCSC(std::vector<double>& Aval, std::vector<HighsInt>& Aindex,
             std::vector<HighsInt>& Astart);

  void getRowPositions(HighsInt row,
                       std::vector<HighsInt>& myrowpositions) const;

  void storeRow(HighsInt row);

  HighsTripletPositionSlice getStoredRow() const;

  HighsTripletListSlice getColumnVector(HighsInt col) const;

  HighsTripletTreeSlicePreOrder getRowVector(HighsInt row) const;

  HighsTripletTreeSliceInOrder getSortedRowVector(HighsInt row) const;

  void markRowDeleted(HighsInt row);

  void markColDeleted(HighsInt col);

  Result fixColToLower(HighsPostsolveStack& postsolve_stack, HighsInt col);

  Result fixColToUpper(HighsPostsolveStack& postsolve_stack, HighsInt col);

  Result fixColToZero(HighsPostsolveStack& postsolve_stack, HighsInt col);

  Result transformColumn(HighsPostsolveStack& postsolve_stack, HighsInt col,
                         double scale, double constant);

  void scaleRow(HighsInt row, double scale, bool integral = false);

  void scaleStoredRow(HighsInt row, double scale, bool integral = false);

  void substitute(HighsInt row, HighsInt col, double rhs);

  Result changeColUpper(HighsInt col, double newUpper);

  Result changeColLower(HighsInt col, double newLower);

  Result changeColBounds(HighsInt col, double newLower, double newUpper);

  Result checkColBounds(HighsInt col, bool* isFixed = nullptr);

  void changeRowDualUpper(HighsInt row, double newUpper);

  void changeRowDualLower(HighsInt row, double newLower);

  void changeImplColUpper(HighsInt col, double newUpper, HighsInt originRow);

  void changeImplColLower(HighsInt col, double newLower, HighsInt originRow);

  void changeImplRowDualUpper(HighsInt row, double newUpper,
                              HighsInt originCol);

  void changeImplRowDualLower(HighsInt row, double newLower,
                              HighsInt originCol);

  void moveCutsToPool(HighsPostsolveStack& postsolve_stack);

  Result scaleMIP(HighsPostsolveStack& postsolve_stack);

  Result applyConflictGraphSubstitutions(HighsPostsolveStack& postsolve_stack,
                                         HighsInt& numDelCol,
                                         HighsDomain* domain = nullptr);

  Result fastPresolveLoop(HighsPostsolveStack& postsolve_stack);

  Result presolve(HighsPostsolveStack& postsolve_stack);

  Result checkTimeLimit();

  Result checkLimits(HighsPostsolveStack& postsolve_stack);

  void storeCurrentProblemSize();

  double problemSizeReduction() const;

  void computeColBounds(
      HighsInt col, HighsInt boundCol = -1, double boundColValue = -kHighsInf,
      HighsInt boundColCoeffPattern = 0, double* lowerBound = nullptr,
      double* upperBound = nullptr, double* worstCaseLowerBound = nullptr,
      double* worstCaseUpperBound = nullptr, double worstCaseStop = kHighsInf);

  template <typename storageFormat>
  HighsCDouble computeDynamism(const HighsMatrixSlice<storageFormat>& vector) {
    double minAbsCoef = kHighsInf;
    double maxAbsCoef = -kHighsInf;
    for (const auto& nonzero : vector) {
      double absCoef = std::abs(nonzero.value());
      minAbsCoef = std::min(minAbsCoef, absCoef);
      maxAbsCoef = std::max(maxAbsCoef, absCoef);
    }
    return static_cast<HighsCDouble>(maxAbsCoef) /
           static_cast<HighsCDouble>(minAbsCoef);
  }

  bool silentLog() const;

 public:
  // for LP presolve
  void setInput(HighsLp& model_, const HighsOptions& options_,
                const HighsInt presolve_reduction_limit,
                HighsTimer* timer = nullptr);

  // for MIP presolve
  void setInput(HighsMipSolver& mipsolver,
                const HighsInt presolve_reduction_limit);

  bool okSetupPresolveDataStructures();
  void setupSubstitutionOpportunities();

  HighsInt numNonzeros() const { return int(Avalue.size() - freeslots.size()); }

  void shrinkProblem(HighsPostsolveStack& postsolve_stack);

  // set up the data of the MIP solver for the model again, after its rows and
  // columns have been renumbered
  void rebuildMipData(const HighsPostsolveStack& postsolve_stack,
                      const std::vector<HighsInt>& newColIndex,
                      const std::vector<HighsInt>& newRowIndex);

  // merge each class of interchangeable columns into one column. the model has
  // to have its matrix, and the presolve data structures are not updated
  void mergeColumns(HighsPostsolveStack& postsolve_stack);

  // relative error that is assumed for a value that is not computed from other
  // coefficients. it is a multiple of the rounding error of a double, so that a
  // coefficient that is kept although it is close to its error bound is still
  // accurate to a few percent
  static constexpr double kCoefficientError = 1e-14;

  void increaseRowMagnitude(HighsInt row, double value) {
    if (std::abs(value) != kHighsInf)
      rowMagnitude[row] = std::max(rowMagnitude[row], std::abs(value));
  }

  // the largest side that a row has had
  double sideMagnitude(HighsInt row) const {
    double magnitude = rowMagnitude[row];
    if (model->row_lower_[row] != -kHighsInf)
      magnitude = std::max(magnitude, std::abs(model->row_lower_[row]));
    if (model->row_upper_[row] != kHighsInf)
      magnitude = std::max(magnitude, std::abs(model->row_upper_[row]));
    return magnitude;
  }

  // bound on the rounding error of the sides of a row
  double sideError(HighsInt row) const {
    return kHighsTiny * std::max(1.0, sideMagnitude(row));
  }

  // how far a row may miss its sides: the feasibility tolerance, or the
  // rounding error of the sides if that is larger
  double rowTolerance(HighsInt row) const {
    return std::max(primal_feastol, sideError(row));
  }

  // tolerance for rounding a side of a row to an integer after multiplying it
  // by scale, which magnifies the rounding error of the side. it moves a side
  // to the nearest integer at most
  double roundingTolerance(HighsInt row, double scale = 1.0) const {
    return std::min(0.5,
                    std::max(primal_feastol, sideError(row) * std::abs(scale)));
  }

  // a row that gives a column its value passes its rounding error on to the
  // other rows of the column. val is the coefficient of the column in the row
  void passOnSideError(HighsInt row, HighsInt col, double val) {
    const double magnitude = sideMagnitude(row) / val;
    for (const HighsSliceNonzero& nonzero : getColumnVector(col))
      increaseRowMagnitude(nonzero.index(), nonzero.value() * magnitude);
  }

  double relativeError(HighsInt pos) const {
    return pos == -1 ? kCoefficientError : Aerror[pos] / std::abs(Avalue[pos]);
  }

  // whether the coefficient val of column col can be dropped from a row. the
  // sides of an inequality are relaxed for the term, but not those of an
  // equation (row = -1: of the rows that Fourier-Motzkin makes). such a row
  // then misses by the term, and in a MIP a later reduction can divide that by
  // a small coefficient and round the bound of an integer column past an
  // integer. so there only a term within the rounding error of the sides is
  // negligible. half of the bound on that error remains for the sides
  bool isCancelled(double val, HighsInt row, HighsInt col, double error) const {
    double maxTerm = options->small_matrix_value;
    if (mipsolver != nullptr && row == -1)
      maxTerm = kHighsTiny;
    else if (mipsolver != nullptr && isEquation(row))
      maxTerm = std::min(primal_feastol, 0.5 * sideError(row));
    return isCancelled(val, col, error, maxTerm);
  }

  // maxTerm is the largest term val * col that is negligible
  bool isCancelled(double val, HighsInt col, double error,
                   double maxTerm) const;

  // relaxes the sides of a row by what the term val * col can contribute, so
  // that dropping the term does not cut off a point. The row would be too tight
  // by at most small_matrix_value, but if it holds another coefficient of that
  // size, an integer column can have to move by one to make up for it
  void relaxRowForTerm(HighsInt row, HighsInt col, double val, double error);

  void addToMatrix(const HighsInt row, const HighsInt col, const double val) {
    addToMatrix(row, col, val, kCoefficientError * std::abs(val));
  }

  void addToMatrix(const HighsInt row, const HighsInt col, const double val,
                   const double error);

  // replaces the value of an existing nonzero. If the new value is known, use
  // this instead of adding the difference to the old value: the sum has the
  // rounding error of the old value, which can be far larger than the new one.
  // A new value that the reduction chooses does not inherit the error bound of
  // the old one
  void setNonzero(HighsInt pos, double val) {
    setNonzero(pos, val, kCoefficientError * std::abs(val));
  }

  void setNonzero(HighsInt pos, double val, double error);

  // rounds to the nearest double, or to the next one if that is smaller
  static double roundUp(const HighsCDouble& val);

  // replaces nonzeros of a row and shifts the given row side, so that nothing
  // changes for a column at the given bound. Leaves the row alone and returns
  // false if the shifted side cannot be stored accurately.
  struct NonzeroChange {
    HighsInt pos;
    double val;
    double colBound;
  };
  bool replaceNonzeros(HighsInt row, bool isUpper,
                       const std::vector<NonzeroChange>& changes);

  bool addToMatrix(HighsPostsolveStack& postsolve_stack,
                   const std::vector<double>& row_lower,
                   const std::vector<double>& row_upper,
                   const std::vector<std::vector<HighsInt>>& row_indices,
                   const std::vector<std::vector<double>>& row_values,
                   const std::vector<std::vector<double>>& row_errors = {});

  bool addToMatrix(HighsPostsolveStack& postsolve_stack, double row_lower,
                   double row_upper, const std::vector<HighsInt>& row_indices,
                   const std::vector<double>& row_values);

  Result normaliseCliqueRows(HighsPostsolveStack& postsolve_stack);

  Result prepareProbing(HighsPostsolveStack& postsolve_stack, bool& firstCall);

  Result finaliseProbing(HighsPostsolveStack& postsolve_stack, bool firstCall,
                         HighsInt& numVarsFixed, HighsInt& numBndsTightened,
                         HighsInt& numVarsSubstituted,
                         HighsInt& liftedNonZeros);

  std::pair<int64_t, HighsInt> computeProbingScore(HighsInt col) const;

  Result runProbing(HighsPostsolveStack& postsolve_stack);

  Result liftingForProbing(HighsPostsolveStack& postsolve_stack);

  Result dominatedColumns(HighsPostsolveStack& postsolve_stack);

  Result doubletonEq(HighsPostsolveStack& postsolve_stack, HighsInt row,
                     HighsPostsolveStack::RowType rowType);

  Result singletonRow(HighsPostsolveStack& postsolve_stack, HighsInt row);

  Result emptyCol(HighsPostsolveStack& postsolve_stack, HighsInt col);

  Result singletonCol(HighsPostsolveStack& postsolve_stack, HighsInt col,
                      const bool timing = false);

  void substituteFreeCol(HighsPostsolveStack& postsolve_stack, HighsInt row,
                         HighsInt col, bool relaxRowDualBounds = false);

  Result emptyRow(HighsPostsolveStack& postsolve_stack, HighsInt row);

  Result rowPresolve(HighsPostsolveStack& postsolve_stack, HighsInt row);

  Result colPresolve(HighsPostsolveStack& postsolve_stack, HighsInt col,
                     const bool timing = false);

  Result detectDominatedCol(HighsPostsolveStack& postsolve_stack, HighsInt col,
                            bool handleSingletonRows = true);

  void computeLocks(
      HighsInt col, bool considerObjective,
      const std::function<bool(HighsInt, bool, bool)>& lockCallback) const;

  Result dualFixing(HighsPostsolveStack& postsolve_stack, HighsInt col);

  Result singletonColStuffing(HighsPostsolveStack& postsolve_stack,
                              HighsInt col);

  Result zeroCostSingleton(HighsPostsolveStack& postsolve_stack, HighsInt col);

  Result enumerateSolutions(HighsPostsolveStack& postsolve_stack);

  double computeImpliedLowerBound(HighsInt col, HighsInt boundCol = -1,
                                  double boundColValue = kHighsInf,
                                  HighsInt boundColCoeffPattern = 0);

  double computeImpliedUpperBound(HighsInt col, HighsInt boundCol = -1,
                                  double boundColValue = kHighsInf,
                                  HighsInt boundColCoeffPattern = 0);

  // the worst-case bounds alone; once the lower bound is at least stop or
  // the upper bound at most -stop, and not infinite in the direction of
  // the stop, any such value may be returned
  double computeWorstCaseLowerBound(HighsInt col, HighsInt boundCol = -1,
                                    double boundColValue = kHighsInf,
                                    HighsInt boundColCoeffPattern = 0,
                                    double stop = kHighsInf);

  double computeWorstCaseUpperBound(HighsInt col, HighsInt boundCol = -1,
                                    double boundColValue = kHighsInf,
                                    HighsInt boundColCoeffPattern = 0,
                                    double stop = kHighsInf);

  Result checkOriginalModelBounds();

  Result initialRowAndColPresolve(HighsPostsolveStack& postsolve_stack);

  HighsModelStatus run(HighsPostsolveStack& postsolve_stack);

  Result substitute(HighsInt substcol, HighsInt staycol, double offset,
                    double scale, HighsInt row = -1);

  Result removeFixedCol(HighsInt col);

  Result removeFixedCol(HighsInt col, double fixval);

  void unlinkRow(HighsInt row);

  void removeRow(HighsInt row);

  Result removeDependentEquations(HighsPostsolveStack& postsolve_stack);

  Result removeDependentFreeCols(HighsPostsolveStack& postsolve_stack);

  Result aggregator(HighsPostsolveStack& postsolve_stack);

  // the model without the rows and columns deleted so far
  HighsLp getCurrentModel() const;

  // runs the aggregator, and returns kSymmetryLost if the model had
  // interchangeable binary columns before it and has none after it
  Result aggregatorCheckingSymmetry(HighsPostsolveStack& postsolve_stack);

  Result fourierMotzkin(HighsPostsolveStack& postsolve_stack,
                        HighsInt& numColsEliminated);

  Result removeRowSingletons(HighsPostsolveStack& postsolve_stack);

  Result presolveColSingletons(HighsPostsolveStack& postsolve_stack);

  Result presolveChangedRows(HighsPostsolveStack& postsolve_stack);

  Result presolveChangedCols(HighsPostsolveStack& postsolve_stack);

  Result removeDoubletonEquations(HighsPostsolveStack& postsolve_stack);

  Result strengthenInequalities(HighsPostsolveStack& postsolve_stack,
                                HighsInt& num_strengthened);

  Result detectImpliedIntegers();

  Result detectParallelRowsAndCols(HighsPostsolveStack& postsolve_stack);

  template <typename RowStorageFormat>
  Result equalityRowAddition(HighsPostsolveStack& postsolve_stack,
                             HighsInt stayrow, HighsInt removerow, double scale,
                             const HighsMatrixSlice<RowStorageFormat>& vector);

  void extractVarBounds(HighsInt row);

  Result updateCliqueTableFixedCol(HighsInt col, double val);

  Result updateCliqueTableSubstituteCol(HighsInt substCol, HighsInt stayCol,
                                        double offset, double scale);

  void aggregateVarBounds();

  Result sparsify(HighsPostsolveStack& postsolve_stack);

  const HighsPresolveLog& getPresolveLog() const {
    return analysis_.presolve_log_;
  }

  HighsPresolveStatus getPresolveStatus() const { return presolve_status_; }

  /// whether presolve stopped because the aggregator lost all symmetry of the
  /// binary columns. The model must then be presolved again without it.
  bool aggregatorLostSymmetry() const { return aggregatorLostSymmetry_; }

  bool failed() const {
    return presolve_status_ == HighsPresolveStatus::kOutOfMemory ||
           presolve_status_ == HighsPresolveStatus::kException ||
           presolve_status_ == HighsPresolveStatus::kMatrixValueError;
  }

  bool zeroRowActivityFeasible() const;

  HighsInt debugGetCheckCol() const;
  HighsInt debugGetCheckRow() const;

  Result presolveRuleTest(HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestColStuffing(HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestParallelRowsAndCols(
      HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestProbing(HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestEnumeration(HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestFourierMotzkin(HighsPostsolveStack& postsolve_stack);
  Result presolveRuleTestAggregator(HighsPostsolveStack& postsolve_stack);
  Result presolveTestTransformColumn(HighsPostsolveStack& postsolve_stack,
                                     HighsInt col, double scale,
                                     double constant);
  Result presolveTestSubstitute(HighsPostsolveStack& postsolve_stack,
                                HighsInt substcol, HighsInt staycol,
                                double offset, double scale);

  /*
  // Methods defined and used in HPresolveDebug, and only executed if
  // HPresolve::debug is called. This hasn't been used for ages, and
  // this comment is retained in case it's useful in future
  static void debug(const HighsLp& lp, const HighsOptions& options);
  void computeIntermediateMatrix(std::vector<HighsInt>& flagRow,
                                 std::vector<HighsInt>& flagCol,
                                 size_t& numreductions);
  void setReductionLimit(size_t reductionLimit) {
    this->reductionLimit = reductionLimit;
  }
  */
};

}  // namespace presolve
#endif

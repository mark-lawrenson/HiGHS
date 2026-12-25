/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include "mip/HighsTransformedLp.h"

#include "../extern/pdqsort/pdqsort.h"
#include "mip/HighsLpAggregator.h"
#include "mip/HighsMipSolverData.h"
#include "util/HighsCDouble.h"
#include "util/HighsIntegers.h"

HighsTransformedLp::HighsTransformedLp(const HighsLpRelaxation& lprelaxation,
                                       HighsImplications& implications,
                                       const HighsDomain& globaldom)
    : lprelaxation(lprelaxation), globaldom_(globaldom) {
  assert(lprelaxation.scaledOptimal(lprelaxation.getStatus()));
  const HighsMipSolver& mipsolver = implications.mipsolver;
  const HighsSolution& lpSolution = lprelaxation.getLpSolver().getSolution();

  HighsInt numTransformedCol = lprelaxation.numCols() + lprelaxation.numRows();

  boundDist.resize(numTransformedCol);
  simpleLbDist.resize(numTransformedCol);
  simpleUbDist.resize(numTransformedCol);
  lbDist.resize(numTransformedCol);
  ubDist.resize(numTransformedCol);
  bestVlb.resize(numTransformedCol,
                 std::make_pair(-1, HighsImplications::VarBound()));
  bestVub.resize(numTransformedCol,
                 std::make_pair(-1, HighsImplications::VarBound()));
  boundTypes.resize(numTransformedCol);
  vectorsum.setDimension(numTransformedCol);

  for (HighsInt col : mipsolver.mipdata_->continuous_cols) {
    if (!mipsolver.mipdata_->parallelLockActive())
      mipsolver.mipdata_->implications.cleanupVarbounds(col);

    if (globaldom_.infeasible()) return;

    if (globaldom_.isFixed(col)) continue;

    double bestub = globaldom_.col_upper_[col];
    simpleUbDist[col] = bestub - lpSolution.col_value[col];
    if (simpleUbDist[col] <= mipsolver.mipdata_->feastol)
      simpleUbDist[col] = 0.0;
    bestVub[col] = implications.getBestVub(col, lpSolution, bestub, globaldom_);

    double bestlb = globaldom_.col_lower_[col];
    simpleLbDist[col] = lpSolution.col_value[col] - bestlb;
    if (simpleLbDist[col] <= mipsolver.mipdata_->feastol)
      simpleLbDist[col] = 0.0;
    bestVlb[col] = implications.getBestVlb(col, lpSolution, bestlb, globaldom_);

    lbDist[col] = lpSolution.col_value[col] - bestlb;
    if (lbDist[col] <= mipsolver.mipdata_->feastol) lbDist[col] = 0.0;
    ubDist[col] = bestub - lpSolution.col_value[col];
    if (ubDist[col] <= mipsolver.mipdata_->feastol) ubDist[col] = 0.0;

    boundDist[col] = std::min(lbDist[col], ubDist[col]);
  }

  for (HighsInt col : mipsolver.mipdata_->integral_cols) {
    if (!mipsolver.mipdata_->parallelLockActive())
      mipsolver.mipdata_->implications.cleanupVarbounds(col);

    if (globaldom_.infeasible()) return;

    // read the bounds after cleaning up the variable bounds, since the
    // clean-up may tighten them
    double bestub = globaldom_.col_upper_[col];
    double bestlb = globaldom_.col_lower_[col];
    simpleUbDist[col] = bestub - lpSolution.col_value[col];
    if (simpleUbDist[col] <= mipsolver.mipdata_->feastol)
      simpleUbDist[col] = 0.0;

    simpleLbDist[col] = lpSolution.col_value[col] - bestlb;
    if (simpleLbDist[col] <= mipsolver.mipdata_->feastol)
      simpleLbDist[col] = 0.0;
    double simpleBndDist = std::min(simpleLbDist[col], simpleUbDist[col]);
    if (simpleBndDist > 0 &&
        std::fabs(HighsIntegers::nearestInteger(lpSolution.col_value[col]) -
                  lpSolution.col_value[col]) < mipsolver.mipdata_->feastol) {
      bestVub[col] = mipsolver.mipdata_->implications.getBestVub(
          col, lpSolution, bestub, globaldom_);
      bestVlb[col] = mipsolver.mipdata_->implications.getBestVlb(
          col, lpSolution, bestlb, globaldom_);

      lbDist[col] = lpSolution.col_value[col] - bestlb;
      if (lbDist[col] <= mipsolver.mipdata_->feastol) lbDist[col] = 0.0;
      ubDist[col] = bestub - lpSolution.col_value[col];
      if (ubDist[col] <= mipsolver.mipdata_->feastol) ubDist[col] = 0.0;
      boundDist[col] = std::min(lbDist[col], ubDist[col]);
      if (boundDist[col] > simpleBndDist + mipsolver.mipdata_->feastol) {
        lbDist[col] = simpleLbDist[col];
        ubDist[col] = simpleUbDist[col];
        boundDist[col] = simpleBndDist;
        bestVub[col].first = -1;
        bestVlb[col].first = -1;
      }
    } else {
      lbDist[col] = simpleLbDist[col];
      ubDist[col] = simpleUbDist[col];
      boundDist[col] = simpleBndDist;
    }
  }

  // setup information of slackVariables
  HighsInt numLpRow = lprelaxation.numRows();
  HighsInt indexOffset = mipsolver.numCol();
  for (HighsInt row = 0; row != numLpRow; ++row) {
    HighsInt slackIndex = indexOffset + row;
    double bestub = lprelaxation.slackUpper(row, globaldom_);
    double bestlb = lprelaxation.slackLower(row, globaldom_);

    if (bestlb == bestub) continue;

    lbDist[slackIndex] = lpSolution.row_value[row] - bestlb;
    if (lbDist[slackIndex] <= mipsolver.mipdata_->feastol)
      lbDist[slackIndex] = 0.0;
    simpleLbDist[slackIndex] = lbDist[slackIndex];

    ubDist[slackIndex] = bestub - lpSolution.row_value[row];
    if (ubDist[slackIndex] <= mipsolver.mipdata_->feastol)
      ubDist[slackIndex] = 0.0;
    simpleUbDist[slackIndex] = ubDist[slackIndex];

    boundDist[slackIndex] = std::min(lbDist[slackIndex], ubDist[slackIndex]);
  }
}

double HighsTransformedLp::computeLpRowTerms(HighsInt row) const {
  double terms = roundedTerms(1.0, lprelaxation.slackLower(row, globaldom_),
                              lprelaxation.slackUpper(row, globaldom_));
  HighsInt len;
  const HighsInt* inds;
  const double* vals;
  lprelaxation.getRow(row, len, inds, vals);
  for (HighsInt i = 0; i != len; ++i) {
    // rounded when the row is added to an aggregation, and again when the
    // aggregation is transformed
    const double lb = globaldom_.col_lower_[inds[i]];
    const double ub = globaldom_.col_upper_[inds[i]];
    terms += largestTerm(vals[i], lb, ub) + roundedTerms(vals[i], lb, ub);
  }
  return terms;
}

double HighsTransformedLp::getTerms(const HighsLpAggregator& lpAggregator) {
  // Bounds can change during cut generation
  const size_t numBoundChanges = globaldom_.getDomainChangeStack().size();
  if (lpRowTerms.empty() || numBoundChanges != lpRowTermsBoundChanges) {
    lpRowTerms.assign(lprelaxation.numRows(), -1.0);
    lpRowTermsBoundChanges = numBoundChanges;
  }

  double terms = 0.0;
  for (const std::pair<HighsInt, double>& row : lpAggregator.getRows()) {
    double& rowTerms = lpRowTerms[row.first];
    if (rowTerms < 0.0) rowTerms = computeLpRowTerms(row.first);
    terms += std::fabs(row.second) * rowTerms;
  }
  return terms;
}

bool HighsTransformedLp::transform(std::vector<double>& vals,
                                   std::vector<double>& upper,
                                   std::vector<double>& solval,
                                   std::vector<HighsInt>& inds, double& rhs,
                                   bool& integersPositive, bool preferVbds,
                                   bool enforceSameBds) {
  // vector sum should be empty
  assert(vectorsum.getNonzeros().empty());

  HighsCDouble tmpRhs = rhs;

  const HighsMipSolver& mip = lprelaxation.getMipSolver();
  const HighsInt slackOffset = lprelaxation.numCols();

  HighsInt numNz = inds.size();

  auto getLb = [&](HighsInt col) {
    return (col < slackOffset
                ? globaldom_.col_lower_[col]
                : lprelaxation.slackLower(col - slackOffset, globaldom_));
  };

  auto getUb = [&](HighsInt col) {
    return (col < slackOffset
                ? globaldom_.col_upper_[col]
                : lprelaxation.slackUpper(col - slackOffset, globaldom_));
  };

  auto remove = [&](HighsInt position) {
    numNz--;
    inds[position] = inds[numNz];
    vals[position] = vals[numNz];
    inds[numNz] = 0;
    vals[numNz] = 0;
  };

  // With these settings, screen() stores what becomes of most columns
  const bool useStored = integersPositive && !preferVbds && !enforceSameBds;
  if (useStored) refreshScreenTerms();

  HighsInt i = 0;
  while (i < numNz) {
    HighsInt col = inds[i];

    if (useStored) {
      const double val = vals[i];
      const HighsInt k = 2 * col + (val < 0);
      if (screenKinds[k] == ScreenKind::kUnknown) setScreenTerms(col);
      const ScreenKind kind = screenKinds[k];
      if (kind == ScreenKind::kInteger) {
        // shifted or complemented below
        boundTypes[col] = BoundType::kUnused;
        i++;
        continue;
      }
      // a value that is not a number is left to the code below
      if (kind == ScreenKind::kContinuous && std::abs(val) > 0.0) {
        const ScreenTerm& term = screenTerms[k];
        if (term.weight == 0.0) {
          // fixed, or relaxed away
          tmpRhs -= term.constant * val;
          remove(i);
        } else {
          boundTypes[col] =
              val > 0 ? BoundType::kSimpleUb : BoundType::kSimpleLb;
          i++;
        }
        continue;
      }
    }

    double lb = getLb(col);
    double ub = getUb(col);

    if (ub - lb < mip.options_mip_->small_matrix_value) {
      tmpRhs -= std::min(lb, ub) * vals[i];
      remove(i);
      continue;
    }

    if (lb == -kHighsInf && ub == kHighsInf) {
      vectorsum.clear();
      return false;
    }

    // the code below uses the difference between the column upper and lower
    // bounds as the upper bound for the slack from the variable upper bound
    // constraint (upper[j] = ub - lb) and thus assumes that the variable upper
    // bound constraints are tight. this assumption may not be satisfied when
    // new bound changes were derived during cut generation and, therefore, we
    // tighten the best variable upper bound.
    if (bestVub[col].first != -1 &&
        bestVub[col].second.maxValue() > ub + mip.mipdata_->feastol) {
      bool redundant = false;
      bool infeasible = false;
      mip.mipdata_->implications.cleanupVub(col, bestVub[col].first,
                                            bestVub[col].second, ub, redundant,
                                            infeasible, false);
      if (redundant) {
        bestVub[col].first = -1;
        ubDist[col] = simpleUbDist[col];
        boundDist[col] = std::min(lbDist[col], ubDist[col]);
      }
    }

    // the code below uses the difference between the column upper and lower
    // bounds as the upper bound for the slack from the variable lower bound
    // constraint (upper[j] = ub - lb) and thus assumes that the variable lower
    // bound constraints are tight. this assumption may not be satisfied when
    // new bound changes were derived during cut generation and, therefore, we
    // tighten the best variable lower bound.
    if (bestVlb[col].first != -1 &&
        bestVlb[col].second.minValue() < lb - mip.mipdata_->feastol) {
      bool redundant = false;
      bool infeasible = false;
      mip.mipdata_->implications.cleanupVlb(col, bestVlb[col].first,
                                            bestVlb[col].second, lb, redundant,
                                            infeasible, false);
      if (redundant) {
        bestVlb[col].first = -1;
        lbDist[col] = simpleLbDist[col];
        boundDist[col] = std::min(lbDist[col], ubDist[col]);
      }
    }

    // store the old bound type so that we can restore it if the continuous
    // column is relaxed out anyways. This allows to correctly transform and
    // then untransform multiple base rows which is useful to compute cuts based
    // on several transformed base rows. It could otherwise lead to bugs if a
    // column is first transformed with a simple bound and not relaxed but for
    // another base row is transformed and relaxed with a variable bound. Should
    // the non-relaxed column now be untransformed we would wrongly use the
    // variable bound even though this is not the correct way to untransform the
    // column.
    BoundType oldBoundType = boundTypes[col];

    if (enforceSameBds && oldBoundType != BoundType::kUnused) {
      // Don't allow different bound types to be used in stacked
      // transformations unless they're going to be relaxed out
      // This ensures that a single call to untransform remains valid
      if (lprelaxation.isColIntegral(col) &&
          (ub - lb <= 1.5 || boundDist[col] != 0.0 || simpleLbDist[col] == 0 ||
           simpleUbDist[col] == 0)) {
        i++;
        continue;
      }
      if (oldBoundType == BoundType::kSimpleLb ||
          oldBoundType == BoundType::kSimpleUb) {
        if (lbDist[col] < ubDist[col] && vals[i] > 0) {
          boundTypes[col] = BoundType::kSimpleLb;
        } else if (ubDist[col] < lbDist[col] && vals[i] < 0) {
          boundTypes[col] = BoundType::kSimpleUb;
        }
      }
    } else if (lprelaxation.isColIntegral(col)) {
      if (ub - lb <= 1.5 || boundDist[col] != 0.0 || simpleLbDist[col] == 0 ||
          simpleUbDist[col] == 0) {
        // Only stacked rows need to commit to a simple bound here. Otherwise
        // choose it once, after substitutions have changed the coefficients.
        if (!enforceSameBds) {
          boundTypes[col] = BoundType::kUnused;
        } else if (simpleLbDist[col] <
                   simpleUbDist[col] - mip.mipdata_->feastol) {
          boundTypes[col] = BoundType::kSimpleLb;
        } else if (simpleUbDist[col] <
                   simpleLbDist[col] - mip.mipdata_->feastol) {
          boundTypes[col] = BoundType::kSimpleUb;
        } else if (vals[i] > 0) {
          boundTypes[col] = BoundType::kSimpleLb;
        } else {
          boundTypes[col] = BoundType::kSimpleUb;
        }
        i++;
        continue;
      }
      if (bestVlb[col].first == -1 ||
          ubDist[col] < lbDist[col] - mip.mipdata_->feastol) {
        assert(bestVub[col].first != -1);
        boundTypes[col] = BoundType::kVariableUb;
      } else if (bestVub[col].first == -1 ||
                 lbDist[col] < ubDist[col] - mip.mipdata_->feastol) {
        assert(bestVlb[col].first != -1);
        boundTypes[col] = BoundType::kVariableLb;
      } else if (vals[i] > 0) {
        assert(bestVub[col].first != -1);
        boundTypes[col] = BoundType::kVariableUb;
      } else {
        assert(bestVlb[col].first != -1);
        boundTypes[col] = BoundType::kVariableLb;
      }
    } else {
      if (lbDist[col] < ubDist[col] - mip.mipdata_->feastol) {
        if (bestVlb[col].first == -1)
          boundTypes[col] = BoundType::kSimpleLb;
        else if (preferVbds || vals[i] > 0 ||
                 simpleLbDist[col] > lbDist[col] + mip.mipdata_->feastol)
          boundTypes[col] = BoundType::kVariableLb;
        else
          boundTypes[col] = BoundType::kSimpleLb;
      } else if (ubDist[col] < lbDist[col] - mip.mipdata_->feastol) {
        if (bestVub[col].first == -1)
          boundTypes[col] = BoundType::kSimpleUb;
        else if (preferVbds || vals[i] < 0 ||
                 simpleUbDist[col] > ubDist[col] + mip.mipdata_->feastol)
          boundTypes[col] = BoundType::kVariableUb;
        else
          boundTypes[col] = BoundType::kSimpleUb;
      } else if (vals[i] > 0) {
        if (bestVlb[col].first != -1)
          boundTypes[col] = BoundType::kVariableLb;
        else if (preferVbds && bestVub[col].first != -1)
          boundTypes[col] = BoundType::kVariableUb;
        else
          boundTypes[col] = BoundType::kSimpleLb;
      } else {
        if (bestVub[col].first != -1)
          boundTypes[col] = BoundType::kVariableUb;
        else if (preferVbds && bestVlb[col].first != -1)
          boundTypes[col] = BoundType::kVariableLb;
        else
          boundTypes[col] = BoundType::kSimpleUb;
      }
    }

    switch (boundTypes[col]) {
      case BoundType::kSimpleLb:
        if (vals[i] > 0) {
          // relax away using lower bound
          tmpRhs -= lb * vals[i];
          boundTypes[col] = oldBoundType;
          remove(i);
          continue;
        }
        break;
      case BoundType::kSimpleUb:
        if (vals[i] < 0) {
          // relax away using upper bound
          tmpRhs -= ub * vals[i];
          boundTypes[col] = oldBoundType;
          remove(i);
          continue;
        }
        break;
      case BoundType::kVariableLb:
        tmpRhs -= bestVlb[col].second.constant * vals[i];
        vectorsum.add(bestVlb[col].first, vals[i] * bestVlb[col].second.coef);
        if (vals[i] > 0) {
          boundTypes[col] = oldBoundType;
          remove(i);
          continue;
        }
        break;
      case BoundType::kVariableUb:
        tmpRhs -= bestVub[col].second.constant * vals[i];
        vectorsum.add(bestVub[col].first, vals[i] * bestVub[col].second.coef);
        vals[i] = -vals[i];
        if (vals[i] > 0) {
          boundTypes[col] = oldBoundType;
          remove(i);
          continue;
        }
        break;
      case BoundType::kUnused:
        assert(false);
        vectorsum.clear();
        return false;
    }
    // move to next element
    i++;
  }

  if (!vectorsum.getNonzeros().empty()) {
    for (HighsInt i = 0; i != numNz; ++i) {
      if (vals[i] != 0.0) vectorsum.add(inds[i], vals[i]);
    }

    const double epsilon = mip.mipdata_->epsilon;
    auto IsZero = [&](HighsInt col, double val) {
      // Only small coefficients need the bounds for the cancellation test.
      return std::abs(val) <= epsilon &&
             termIsZero(val, getLb(col), getUb(col), epsilon);
    };

    vectorsum.cleanup(IsZero);

    inds = vectorsum.getNonzeros();
    numNz = inds.size();

    vals.resize(numNz);
    for (HighsInt j = 0; j != numNz; ++j) vals[j] = vectorsum.getValue(inds[j]);

    vectorsum.clear();
  } else {
    vals.resize(numNz);
    inds.resize(numNz);
  }

  upper.resize(numNz);
  solval.resize(numNz);

  // Use the caller's original preference for every term, even if an earlier
  // integer coefficient could not be made positive.
  const bool preferPositive = integersPositive;
  for (HighsInt j = 0; j != numNz; ++j) {
    HighsInt col = inds[j];

    if (useStored) {
      const double val = vals[j];
      const HighsInt k = 2 * col + (val < 0);
      const ScreenKind kind = screenKinds[k];
      const ScreenTerm& term = screenTerms[k];
      BoundType& type = boundTypes[col];
      if (kind == ScreenKind::kInteger && std::abs(val) > 0.0 &&
          type != BoundType::kVariableLb && type != BoundType::kVariableUb) {
        type = val > 0 ? BoundType::kSimpleLb : BoundType::kSimpleUb;
        tmpRhs -= term.constant * val;
        vals[j] = std::abs(val);
        upper[j] = term.range;
        solval[j] = term.value;
        continue;
      }
      if (kind == ScreenKind::kContinuous && std::abs(val) > 0.0 &&
          term.weight != 0.0 &&
          type == (val > 0 ? BoundType::kSimpleUb : BoundType::kSimpleLb)) {
        // the slack to the bound that it was not relaxed to
        tmpRhs -= term.constant * val;
        vals[j] = -std::abs(val);
        upper[j] = term.range;
        solval[j] = term.value;
        continue;
      }
    }

    double lb = getLb(col);
    double ub = getUb(col);
    assert(lb != -kHighsInf || ub != kHighsInf);
    upper[j] = ub - lb;

    // Substitutions can introduce integers with a simple bound left over
    // from another row. Keep stacked bounds and variable bounds intact.
    const bool integral = lprelaxation.isColIntegral(col);
    BoundType& type = boundTypes[col];
    if (type == BoundType::kUnused ||
        (!enforceSameBds && integral &&
         (type == BoundType::kSimpleLb || type == BoundType::kSimpleUb))) {
      bool useLower = preferPositive
                          ? (lb != -kHighsInf && vals[j] > 0) || ub == kHighsInf
                          : lbDist[col] < ubDist[col];
      type = useLower ? BoundType::kSimpleLb : BoundType::kSimpleUb;
    }

    switch (type) {
      case BoundType::kSimpleLb: {
        // shift (lower bound)
        assert(lb != -kHighsInf);
        tmpRhs -= lb * vals[j];
        solval[j] = lbDist[col];
        break;
      }
      case BoundType::kSimpleUb: {
        // complement (upper bound)
        assert(ub != kHighsInf);
        tmpRhs -= ub * vals[j];
        vals[j] = -vals[j];
        solval[j] = ubDist[col];
        break;
      }
      case BoundType::kVariableLb: {
        solval[j] = lbDist[col];
        break;
      }
      case BoundType::kVariableUb: {
        solval[j] = ubDist[col];
        break;
      }
      case BoundType::kUnused: {
        assert(false);
        return false;
      }
    }

    // check if all integer-constrained variables have positive coefficients
    if (integral) integersPositive = integersPositive && vals[j] > 0;
  }

  rhs = double(tmpRhs);

  if (numNz == 0 && rhs >= -mip.mipdata_->feastol) return false;

  return true;
}

void HighsTransformedLp::refreshScreenTerms() {
  // The stored terms hold as long as the bounds do not change. Those of slacks
  // of cuts are for one call, since the activity bound of a cut can get lost
  // when the cut pool changes.
  if (screenDomainChanges != globaldom_.getNumDomainChanges()) {
    const size_t dim = boundTypes.size();
    if (!screenTerms) {
      screenTerms.reset(new ScreenTerm[2 * dim]);
      screenVarBounds.reset(new ScreenVarBound[2 * dim]);
      screenSums.resize(dim);
    }
    screenKinds.assign(2 * dim, ScreenKind::kUnknown);
    screenDomainChanges = globaldom_.getNumDomainChanges();
  }
  for (HighsInt col : screenCutSlacks)
    screenKinds[2 * col] = screenKinds[2 * col + 1] = ScreenKind::kUnknown;
  screenCutSlacks.clear();
}

void HighsTransformedLp::setScreenTerms(HighsInt col) {
  const HighsMipSolver& mip = lprelaxation.getMipSolver();
  const double feastol = mip.mipdata_->feastol;
  const double epsilon = mip.mipdata_->epsilon;
  const HighsInt row = col - lprelaxation.numCols();
  const double lb = row < 0 ? globaldom_.col_lower_[col]
                            : lprelaxation.slackLower(row, globaldom_);
  const double ub = row < 0 ? globaldom_.col_upper_[col]
                            : lprelaxation.slackUpper(row, globaldom_);
  const double range = ub - lb;
  ScreenKind* const kinds = &screenKinds[2 * col];
  ScreenTerm* const terms = &screenTerms[2 * col];
  ScreenVarBound* const varBounds = &screenVarBounds[2 * col];
  kinds[0] = kinds[1] = ScreenKind::kOther;
  if (row >= 0 && !lprelaxation.isModelRow(row)) screenCutSlacks.push_back(col);

  if (range < mip.options_mip_->small_matrix_value) {
    kinds[0] = kinds[1] = ScreenKind::kContinuous;
    terms[0] = terms[1] = ScreenTerm{std::min(lb, ub), 0.0, kHighsInf, 0.0};
    return;
  }

  // transform() tightens these variable bounds first
  const bool hasVub = bestVub[col].first != -1;
  const bool hasVlb = bestVlb[col].first != -1;
  if ((hasVub && bestVub[col].second.maxValue() > ub + feastol) ||
      (hasVlb && bestVlb[col].second.minValue() < lb - feastol))
    return;

  if (lb == -kHighsInf && ub == kHighsInf) {
    kinds[0] = kinds[1] = ScreenKind::kFree;
    return;
  }

  if (lprelaxation.isColIntegral(col)) {
    // leave out integers without two finite bounds, those that are replaced by
    // a variable bound, and those with an LP value outside of the bounds by
    // more than rounding
    if (range >= kHighsIInf ||
        std::max(lbDist[col], ubDist[col]) > range + epsilon ||
        (range > 1.5 && boundDist[col] == 0.0 && simpleLbDist[col] != 0 &&
         simpleUbDist[col] != 0))
      return;
    for (HighsInt k = 0; k != 2; ++k) {
      const double value = k == 0 ? lbDist[col] : ubDist[col];
      double fraction = value - std::floor(value);
      if (fraction <= epsilon || fraction >= 1.0 - epsilon) fraction = 0.0;
      kinds[k] = ScreenKind::kInteger;
      terms[k] = ScreenTerm{k == 0 ? lb : ub, value, range, fraction};
    }
    return;
  }

  for (HighsInt k = 0; k != 2; ++k) {
    const bool positive = k == 0;
    bool useUpper = !positive;
    bool useVbd = useUpper ? hasVub : hasVlb;
    if (lbDist[col] < ubDist[col] - feastol) {
      useUpper = false;
      useVbd =
          hasVlb && (positive || simpleLbDist[col] > lbDist[col] + feastol);
    } else if (ubDist[col] < lbDist[col] - feastol) {
      useUpper = true;
      useVbd =
          hasVub && (!positive || simpleUbDist[col] > ubDist[col] + feastol);
    }

    double constant = useUpper ? ub : lb;
    if (useVbd) {
      const auto& vbd = useUpper ? bestVub[col] : bestVlb[col];
      constant = vbd.second.constant;
      varBounds[k] = ScreenVarBound{vbd.first, vbd.second.coef};
      if (screenKinds[2 * vbd.first] == ScreenKind::kUnknown)
        setScreenTerms(vbd.first);
      if (screenKinds[2 * vbd.first] != ScreenKind::kInteger) continue;
    }
    if (std::abs(constant) == kHighsInf) continue;

    if (positive == useUpper) {
      // preprocessBaseInequality() measures the slack from its other bound
      const double value = useUpper ? ubDist[col] : lbDist[col];
      if (range < 2 * value) continue;
      terms[k] = ScreenTerm{constant, value, range, 1.0};
    } else {
      // a slack that raises the activity is relaxed away
      terms[k] = ScreenTerm{constant, 0.0, kHighsInf, 0.0};
    }
    kinds[k] = useVbd ? ScreenKind::kVariable : ScreenKind::kContinuous;
  }
}

// Each cut of HighsCutGeneration is valid for a relaxation of the base row,
//
//   sum_j a_j y_j - sum_k d_k s_k <= b,  0 <= y_j <= u_j integer,  s_k >= 0,
//
// with a, d > 0. If the LP solution is a convex combination of points of that
// set, none of these cuts is violated. To show it, round the fractional y_j
// at random so that each keeps its LP value on average, and scale the s_k with
// the amount by which the row is then exceeded. This gives points of the set
// with the LP solution as their mean if the row is exceeded on average by no
// more than sigma = sum_k d_k s_k at the LP solution.
//
// All y_j are rounded with one uniform random number U: y_j is rounded up if U
// lies in a set of the size of its fraction. In the order of decreasing a_j,
// each takes the set on which the row's activity is the lowest so far, which
// leaves the activity nearly the same for all U.
//
// roundingFits() does this for terms given by coefficient and fraction, and
// returns whether the row, whose activity is by `slack` below its right hand
// side at the LP solution, is exceeded by no more than sigma on average.
static bool roundingFits(std::pair<double, double>* terms, HighsInt numTerms,
                         double slack, double sigma, double maxAbs) {
  // From here on, activity counts from where all terms are rounded down
  double limit = slack;
  double maxCoef = 0.0;
  for (HighsInt i = 0; i != numTerms; ++i) {
    limit += terms[i].first * terms[i].second;
    maxCoef = std::max(maxCoef, terms[i].first);
  }

  // An activity whose extremes differ by the spread exceeds the limit, which is
  // its mean plus slack, on average by at most (spread - slack)^2 / (4 spread)
  auto isFlatEnough = [&](double spread) {
    const double excess = spread - slack;
    return excess <= 0.0 || excess * excess <= 4.0 * spread * sigma;
  };
  if (isFlatEnough(maxCoef)) return true;

  const double maxExcess = sigma + 1e-10 * maxAbs;
  double excess = std::max(0.0, -limit);
  if (excess > maxExcess) return false;

  pdqsort(terms, terms + numTerms,
          [](const std::pair<double, double>& a,
             const std::pair<double, double>& b) { return a.first > b.first; });

  // Parts of the range of U by decreasing activity, so that those which change
  // are at the end
  struct Part {
    double activity;
    double size;
  };
  constexpr HighsInt kMaxParts = 100;
  Part parts[kMaxParts + 1];
  Part raised[kMaxParts + 1];
  parts[0] = {0.0, 1.0};
  HighsInt numParts = 1;

  for (HighsInt i = 0; i != numTerms; ++i) {
    // the spread does not grow beyond the largest coefficient that is left
    const double coef = terms[i].first;
    if (isFlatEnough(
            std::max(coef, parts[0].activity - parts[numParts - 1].activity)))
      return true;
    if (numParts > kMaxParts) return false;

    // take out the lowest parts of the size of the fraction, of the last one
    // only a share, and raise them
    double size = terms[i].second;
    HighsInt numRaised = 0;
    while (size > 1e-14 && numParts != 0) {
      Part& part = parts[numParts - 1];
      const double activity = part.activity + coef;
      const double share = std::min(size, part.size);
      if (activity > limit)
        excess += share * (activity - std::max(part.activity, limit));
      raised[numRaised++] = {activity, share};
      size -= share;
      part.size -= share;
      if (part.size > 1e-14) break;
      --numParts;
    }
    // no part falls again, so what is too much now stays too much
    if (excess > maxExcess) return false;

    // put them back in order
    HighsInt from = numParts;
    HighsInt to = numParts + numRaised;
    const HighsInt end = to;
    for (HighsInt k = 0; k != numRaised;) {
      if (from != 0 && parts[from - 1].activity < raised[k].activity)
        parts[--to] = parts[--from];
      else
        parts[--to] = raised[k++];
    }
    numParts = to;
    for (HighsInt k = to; k != end; ++k) {
      if (numParts != 0 &&
          parts[numParts - 1].activity <= parts[k].activity + 1e-12 * maxAbs)
        parts[numParts - 1].size += parts[k].size;
      else
        parts[numParts++] = parts[k];
    }
  }
  return true;
}

HighsTransformedLp::Screen HighsTransformedLp::screen(
    const std::vector<HighsInt>& inds, const std::vector<double>& vals,
    double rhs) {
  const HighsMipSolver& mip = lprelaxation.getMipSolver();
  const double feastol = mip.mipdata_->feastol;
  const double epsilon = mip.mipdata_->epsilon;
  const HighsInt len = inds.size();

  refreshScreenTerms();
  if (static_cast<HighsInt>(screenPositions.size()) < len) {
    screenPositions.resize(len);
    screenTouched.resize(len);
    screenFractions.resize(len);
  }
  const HighsInt* const cols = inds.data();
  const double* const coefs = vals.data();
  const ScreenKind* const kinds = screenKinds.data();
  const ScreenTerm* const terms = screenTerms.get();
  const ScreenVarBound* const varBounds = screenVarBounds.get();
  double* const sums = screenSums.data();
  HighsInt* const touched = screenTouched.data();
  HighsInt* const positions = screenPositions.data();
  std::pair<double, double>* const fractions = screenFractions.data();

  double b = rhs;             // right hand side of the relaxation
  double size = std::abs(b);  // size of the terms in it
  double sigma = 0.0;
  double maxAbs = 0.0;  // largest coefficient
  double minContribution = kHighsInf;
  double numNz = 0.0;  // number of terms in it
  bool open = false;
  bool isFree = false;

  // continuous columns, whose variable bounds change coefficients of integers
  HighsInt numIntegers = 0;
  HighsInt numTouched = 0;
  for (HighsInt i = 0;;) {
    ScreenKind kind = ScreenKind::kUnknown;
    for (; i != len; ++i) {
      const double val = coefs[i];
      const HighsInt k = 2 * cols[i] + (val < 0);
      kind = kinds[k];
      if (kind == ScreenKind::kInteger) {
        positions[numIntegers++] = i;
        continue;
      }
      if (kind > ScreenKind::kVariable) break;
      if (kind == ScreenKind::kVariable) {
        double& sum = sums[varBounds[k].col];
        touched[numTouched] = varBounds[k].col;
        numTouched += sum == 0.0;
        sum += val * varBounds[k].coef;
      }
      const double absVal = std::abs(val);
      const double constant = val * terms[k].constant;
      b -= constant;
      size += std::abs(constant);
      sigma += absVal * terms[k].value;
      numNz += terms[k].weight;
      maxAbs = std::max(maxAbs, absVal * terms[k].weight);
      minContribution = std::min(minContribution, absVal * terms[k].range);
    }
    if (i == len) break;
    if (kind == ScreenKind::kUnknown) {
      setScreenTerms(cols[i]);
    } else if (kind == ScreenKind::kFree) {
      isFree = true;
      ++i;
    } else {
      open = true;
      break;
    }
  }

  double activity = 0.0;
  double maxActivity = 0.0;
  HighsInt numFractions = 0;
  auto addInteger = [&](HighsInt col, double val) {
    const double absVal = std::abs(val);
    if (absVal <= epsilon) {
      // transform() drops the term if its contribution is small as well
      if (numTouched == 0 || std::abs(terms[2 * col].constant) > 1.0 ||
          std::abs(terms[2 * col + 1].constant) > 1.0)
        open = true;
      return;
    }
    const ScreenTerm& term = terms[2 * col + (val < 0)];
    const double constant = val * term.constant;
    b -= constant;
    size += std::abs(constant);
    activity += absVal * term.value;
    maxActivity += absVal * term.range;
    maxAbs = std::max(maxAbs, absVal);
    minContribution = std::min(minContribution, absVal);
    numNz += 1.0;
    fractions[numFractions].first = absVal;
    fractions[numFractions].second = term.weight;
    numFractions += term.weight != 0.0;
  };

  if (!open) {
    for (HighsInt j = 0; j != numIntegers; ++j) {
      const HighsInt col = cols[positions[j]];
      double val = coefs[positions[j]];
      if (numTouched != 0) {
        val += sums[col];
        sums[col] = 0.0;
      }
      addInteger(col, val);
    }
  }
  for (HighsInt j = 0; j != numTouched; ++j) {
    const HighsInt col = touched[j];
    const double sum = sums[col];
    sums[col] = 0.0;
    if (sum != 0.0) addInteger(col, sum);
  }
  if (open) return Screen::kOpen;
  if (isFree) return Screen::kNoCut;

  // preprocessBaseInequality() scales the row by a power of two such that the
  // largest coefficient is in [0.5, 1), but by at most 1024. The tolerances
  // that it uses then are below within a factor of two, and the row is left to
  // it if a comparison is not clear.
  const double minUnit = std::max(maxAbs, 1.0 / 1024);
  const double maxUnit = 2.0 * minUnit;
  const double error = kHighsTiny * 100 * size;

  // rows that the bounds imply
  if (maxActivity - b <= 0.9 * feastol * minUnit - error) return Screen::kNoCut;
  if (maxActivity - b <= 1.1 * feastol * maxUnit + error) return Screen::kOpen;

  // small coefficients, too many terms and very large ones
  if (minContribution <= 11 * feastol * maxUnit ||
      numNz > 100 + 0.15 * lprelaxation.numCols() ||
      maxActivity >= 0.1 * minUnit * kHighsInvMacheps)
    return Screen::kOpen;

  // determineCover() draws a random number if the right hand side is positive
  const bool draws = b >= 11 * feastol * maxUnit + error;
  if (!draws && b > 9 * feastol * minUnit - error) return Screen::kOpen;

  if (!roundingFits(fractions, numFractions, b - activity, sigma, minUnit))
    return Screen::kOpen;
  return draws ? Screen::kNoCutDraw : Screen::kNoCut;
}

void HighsTransformedLp::setPathTerm(HighsInt col) {
  const HighsMipSolver& mip = lprelaxation.getMipSolver();
  const double feastol = mip.mipdata_->feastol;
  const HighsInt slackOffset = lprelaxation.numCols();
  PathTerm& term = pathTerms[col];
  term = PathTerm{0.0, kHighsInf, 0};

  auto getLb = [&](HighsInt j) {
    return j < slackOffset
               ? globaldom_.col_lower_[j]
               : lprelaxation.slackLower(j - slackOffset, globaldom_);
  };
  auto getUb = [&](HighsInt j) {
    return j < slackOffset
               ? globaldom_.col_upper_[j]
               : lprelaxation.slackUpper(j - slackOffset, globaldom_);
  };

  // the range of what may be subtracted, and the size of the terms in it
  double lower = kHighsInf;
  double upper = -kHighsInf;
  double size = 0.0;
  auto include = [&](double constant, double product) {
    const double value = constant + product;
    const bool finite = std::abs(value) < kHighsInf;
    lower = finite ? std::min(lower, value) : -kHighsInf;
    upper = finite ? std::max(upper, value) : kHighsInf;
    size = std::max(size, std::abs(constant) + std::abs(product));
  };

  // An integer column gets the simple bound that is closer to the LP solution.
  // If none clearly is, that depends on its sign and on the rows before.
  // Returns false if the column may be replaced by a variable bound.
  auto includeInteger = [&](HighsInt j, double constant, double coef) {
    const double lb = getLb(j);
    const double ub = getUb(j);
    if (!lprelaxation.isColIntegral(j) || (lb == -kHighsInf && ub == kHighsInf))
      return false;
    if (ub - lb > 1.5 && boundDist[j] == 0.0 && simpleLbDist[j] != 0 &&
        simpleUbDist[j] != 0)
      return false;
    const bool closerLb = lbDist[j] < ubDist[j];
    if (!closerLb || simpleLbDist[j] >= simpleUbDist[j] - feastol)
      include(constant, coef * ub);
    if (closerLb || simpleUbDist[j] >= simpleLbDist[j] - feastol)
      include(constant, coef * lb);
    return true;
  };

  const double lb = getLb(col);
  const double ub = getUb(col);
  const bool hasVub = bestVub[col].first != -1;
  const bool hasVlb = bestVlb[col].first != -1;
  if (ub - lb < mip.options_mip_->small_matrix_value) {
    // transform() subtracts one of the two bounds
    include(0.0, std::min(lb, ub));
    include(0.0, std::max(lb, ub));
  } else if ((lb == -kHighsInf && ub == kHighsInf) ||
             (hasVub && bestVub[col].second.maxValue() > ub + feastol) ||
             (hasVlb && bestVlb[col].second.minValue() < lb - feastol)) {
    return;
  } else if (lprelaxation.isColIntegral(col)) {
    if (!includeInteger(col, 0.0, 1.0)) return;
  } else {
    // A continuous column gets the closer bound. Of its simple bound and an
    // equally close variable bound, its sign and the rows before decide.
    if (lbDist[col] <= ubDist[col] + feastol) {
      if (!hasVlb || simpleLbDist[col] <= lbDist[col] + feastol)
        include(0.0, lb);
      if (hasVlb) {
        if (!includeInteger(bestVlb[col].first, bestVlb[col].second.constant,
                            bestVlb[col].second.coef))
          return;
        ++term.varBounds;
      }
    }
    if (ubDist[col] <= lbDist[col] + feastol) {
      if (!hasVub || simpleUbDist[col] <= ubDist[col] + feastol)
        include(0.0, ub);
      if (hasVub) {
        if (!includeInteger(bestVub[col].first, bestVub[col].second.constant,
                            bestVub[col].second.coef))
          return;
        ++term.varBounds;
      }
    }
  }

  const double radius = 0.5 * (upper - lower);
  if (!(radius >= 0.0 && radius < kHighsInf)) return;
  term.value = lower + radius;
  // with room for the rounding errors here, in transform() and in the sum over
  // a row
  term.radius = radius + kHighsTiny * 100 * size;
}

bool HighsTransformedLp::boundPathRhs(const std::vector<HighsInt>& inds,
                                      const std::vector<double>& vals,
                                      double rhs, double& lower,
                                      double& upper) {
  // The stored terms hold as long as those of screen()
  if (pathDomainChanges != globaldom_.getNumDomainChanges()) {
    pathTerms.assign(boundTypes.size(), PathTerm{0.0, -1.0, 0});
    pathDomainChanges = globaldom_.getNumDomainChanges();
  }
  for (HighsInt col : pathCutSlacks) pathTerms[col].radius = -1.0;
  pathCutSlacks.clear();

  const HighsInt len = inds.size();
  if (len > 5000) return false;
  const HighsInt slackOffset = lprelaxation.numCols();
  const double epsilon = lprelaxation.getMipSolver().mipdata_->epsilon;
  double value = rhs;
  double error = kHighsTiny * 100 * std::abs(rhs);
  HighsInt numDropped = 0;  // terms that transform() may drop as almost zero
  for (HighsInt i = 0; i != len; ++i) {
    const HighsInt col = inds[i];
    if (pathTerms[col].radius < 0.0) {
      setPathTerm(col);
      if (col >= slackOffset && !lprelaxation.isModelRow(col - slackOffset))
        pathCutSlacks.push_back(col);
    }
    const PathTerm& term = pathTerms[col];
    const double absVal = std::abs(vals[i]);
    value -= vals[i] * term.value;
    error += absVal * term.radius;
    numDropped += term.varBounds + (absVal <= epsilon);
  }
  error += numDropped * epsilon;
  lower = value - error;
  upper = value + error;
  return error < kHighsInf;
}

bool HighsTransformedLp::untransform(std::vector<double>& vals,
                                     std::vector<HighsInt>& inds, double& rhs,
                                     bool integral) {
  HighsCDouble tmpRhs = rhs;
  const HighsMipSolver& mip = lprelaxation.getMipSolver();
  const HighsInt slackOffset = mip.numCol();

  HighsInt numNz = inds.size();

  for (HighsInt i = 0; i != numNz; ++i) {
    if (vals[i] == 0.0) continue;
    HighsInt col = inds[i];

    switch (boundTypes[col]) {
      case BoundType::kVariableLb: {
        tmpRhs += bestVlb[col].second.constant * vals[i];
        vectorsum.add(bestVlb[col].first, -vals[i] * bestVlb[col].second.coef);
        vectorsum.add(col, vals[i]);
        break;
      }
      case BoundType::kVariableUb: {
        tmpRhs -= bestVub[col].second.constant * vals[i];
        vectorsum.add(bestVub[col].first, vals[i] * bestVub[col].second.coef);
        vectorsum.add(col, -vals[i]);
        break;
      }
      case BoundType::kSimpleLb: {
        if (col < slackOffset) {
          tmpRhs += vals[i] * globaldom_.col_lower_[col];
          vectorsum.add(col, vals[i]);
        } else {
          HighsInt row = col - slackOffset;
          tmpRhs += vals[i] * lprelaxation.slackLower(row, globaldom_);

          HighsInt rowlen;
          const HighsInt* rowinds;
          const double* rowvals;
          lprelaxation.getRow(row, rowlen, rowinds, rowvals);

          for (HighsInt j = 0; j != rowlen; ++j)
            vectorsum.add(rowinds[j], vals[i] * rowvals[j]);
        }
        break;
      }
      case BoundType::kSimpleUb: {
        if (col < slackOffset) {
          tmpRhs -= vals[i] * globaldom_.col_upper_[col];
          vectorsum.add(col, -vals[i]);
        } else {
          HighsInt row = col - slackOffset;
          tmpRhs -= vals[i] * lprelaxation.slackUpper(row, globaldom_);
          vals[i] = -vals[i];

          HighsInt rowlen;
          const HighsInt* rowinds;
          const double* rowvals;
          lprelaxation.getRow(row, rowlen, rowinds, rowvals);

          for (HighsInt j = 0; j != rowlen; ++j)
            vectorsum.add(rowinds[j], vals[i] * rowvals[j]);
        }
        break;
      }
      case BoundType::kUnused: {
        assert(false);
        vectorsum.clear();
        return false;
      }
    }
  }

  if (integral) {
    // if the cut is integral, we just round all coefficient values and the
    // right hand side to the nearest integral value, as small deviation
    // only come from numerical errors during resubstitution of slack variables

    auto IsZero = [&](HighsInt col, double val) {
      assert(col < mip.numCol());
      return fabs(val) < 0.5;
    };

    vectorsum.cleanup(IsZero);
    rhs = std::round(double(tmpRhs));
  } else {
    bool abort = false;
    // A dropped coefficient relaxes the right hand side, however small its term
    // is: postprocessing can scale the cut by thousands and round the right
    // hand side down, which turns an error of 1e-9 into a whole unit.
    auto IsZero = [&](HighsInt col, double val) {
      assert(col < mip.numCol());
      double absval = std::abs(val);
      if (absval <= std::numeric_limits<double>::min()) return true;

      if (absval <= mip.mipdata_->feastol) {
        if (val > 0) {
          if (globaldom_.col_lower_[col] == -kHighsInf)
            abort = true;
          else
            tmpRhs -= val * globaldom_.col_lower_[col];
        } else {
          if (globaldom_.col_upper_[col] == kHighsInf)
            abort = true;
          else
            tmpRhs -= val * globaldom_.col_upper_[col];
        }
        return true;
      }
      return false;
    };

    vectorsum.cleanup(IsZero);
    if (abort) {
      vectorsum.clear();
      return false;
    }
    rhs = double(tmpRhs);
  }

  inds = vectorsum.getNonzeros();
  numNz = inds.size();
  vals.resize(numNz);

  if (integral)
    for (HighsInt i = 0; i != numNz; ++i)
      vals[i] = std::round(vectorsum.getValue(inds[i]));
  else
    for (HighsInt i = 0; i != numNz; ++i) vals[i] = vectorsum.getValue(inds[i]);
  vectorsum.clear();

  return true;
}

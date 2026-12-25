/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include "mip/HighsLpAggregator.h"

#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipSolverData.h"

HighsLpAggregator::HighsLpAggregator(const HighsLpRelaxation& lprelaxation)
    : lprelaxation(lprelaxation), dropped(0.0), droppedNegated(0.0) {
  vectorsum.setDimension(lprelaxation.getLp().num_row_ +
                         lprelaxation.getLp().num_col_);
}

void HighsLpAggregator::addRow(HighsInt row, double weight) {
  HighsInt len;
  const double* vals;
  const HighsInt* inds;
  lprelaxation.getRow(row, len, inds, vals);

  // Record first touches in row order without branching on each column, in
  // scratch, and append them to the nonzeros afterwards.
  if (touched.size() < size_t(len)) touched.resize(len);
  HighsInt* first = touched.data();
  size_t count = 0;
  for (HighsInt i = 0; i != len; ++i) {
    const HighsInt col = inds[i];
    HighsCDouble& sum = vectorsum.values[col];
    first[count] = col;
    count += (sum == 0.0);
    // An untouched sum has both parts zero, so adding the first term is
    // equivalent to assigning it.
    sum += weight * vals[i];
    // Keep cancellations marked, as in HighsSparseVectorSum::add.
    if (sum == 0.0) sum = (std::numeric_limits<double>::min)();
  }
  vectorsum.nonzeroinds.insert(vectorsum.nonzeroinds.end(), first,
                               first + count);

  vectorsum.add(lprelaxation.getLp().num_col_ + row, -weight);
  rows.emplace_back(row, weight);
}

void HighsLpAggregator::getCurrentAggregation(std::vector<HighsInt>& inds,
                                              std::vector<double>& vals,
                                              double& rhs, bool negate) {
  const double droptol =
      lprelaxation.getMipSolver().options_mip_->small_matrix_value;
  const HighsDomain& domain = lprelaxation.getMipSolver().mipdata_->getDomain();
  const HighsInt numCol = lprelaxation.numCols();
  const double cancelled = std::numeric_limits<double>::min();
  // termIsZero is false for values above both droptol and the smallest normal
  // double, so only smaller ones need the call.
  const double maxZero = std::max(droptol, cancelled);
  const double sign = negate ? -1.0 : 1.0;
  HighsInt len = vectorsum.nonzeroinds.size();
  vals.resize(len);
  HighsCDouble* const sums = vectorsum.values.data();
  HighsInt* const cols = vectorsum.nonzeroinds.data();
  double* const coefs = vals.data();
  // Backwards, so that the last entry, which fills the gap of a dropped one, is
  // done already
  for (HighsInt i = len - 1; i >= 0; --i) {
    const HighsInt col = cols[i];
    const double val = static_cast<double>(sums[col]);
    const double absVal = std::abs(val);
    coefs[i] = sign * val;
    // only drop values for columns and not for slack variables of rows as the
    // former are the only ones which might be subject to numerical error. The
    // values for row slack variables are exact copies of the weights used
    // (assuming that separators only add each row once). Also all the
    // separators will only allow rows that do have meaningful coefficient
    // contributions with the used weight
    if (absVal > maxZero || col >= numCol) continue;
    // A value this small marks a sum that cancelled, so there is no term.
    // Otherwise termIsZero keeps the term unless both bounds are finite. It
    // also keeps a sum that is not a number.
    if (!(absVal <= cancelled)) {
      const double lb = domain.col_lower_[col];
      const double ub = domain.col_upper_[col];
      if (!termIsZero(val, lb, ub, droptol)) continue;
      dropped += std::max(0.0, -std::min(val * lb, val * ub));
      droppedNegated += std::max(0.0, std::max(val * lb, val * ub));
    }
    sums[col] = 0.0;
    --len;
    cols[i] = cols[len];
    coefs[i] = coefs[len];
  }
  vectorsum.nonzeroinds.resize(len);
  vals.resize(len);
  inds = vectorsum.nonzeroinds;
  // The entries are gone for later calls, so both sides are kept until clear()
  rhs = negate ? droppedNegated : dropped;
}

void HighsLpAggregator::clear() {
  vectorsum.clear();
  dropped = 0.0;
  droppedNegated = 0.0;
  rows.clear();
}

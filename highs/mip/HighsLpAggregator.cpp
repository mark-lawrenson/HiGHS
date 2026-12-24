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
  // termIsZero is false for values above both droptol and the smallest normal
  // double, so only smaller ones need the call.
  const double maxZero = std::max(droptol, std::numeric_limits<double>::min());
  vectorsum.cleanup([&](const HighsInt col, const double val) {
    // only drop values for columns and not for slack variables of rows as the
    // former are the only ones which might be subject to numerical error. The
    // values for row slack variables are exact copies of the weights used
    // (assuming that separators only add each row once). Also all the
    // separators will only allow rows that do have meaningful coefficient
    // contributions with the used weight
    if (col >= numCol || std::abs(val) > maxZero ||
        !termIsZero(val, domain.col_lower_[col], domain.col_upper_[col],
                    droptol))
      return false;
    // A value this small marks a sum that cancelled, so there is no term.
    // Otherwise termIsZero keeps the term unless both bounds are finite.
    if (std::abs(val) > std::numeric_limits<double>::min()) {
      const double atLower = val * domain.col_lower_[col];
      const double atUpper = val * domain.col_upper_[col];
      dropped += std::max(0.0, -std::min(atLower, atUpper));
      droppedNegated += std::max(0.0, std::max(atLower, atUpper));
    }
    return true;
  });
  // The entries are gone for later calls, so both sides are kept until clear()
  rhs = negate ? droppedNegated : dropped;

  inds = vectorsum.getNonzeros();
  HighsInt len = inds.size();
  vals.resize(len);

  if (negate)
    for (HighsInt i = 0; i != len; ++i) vals[i] = -vectorsum.getValue(inds[i]);
  else
    for (HighsInt i = 0; i != len; ++i) vals[i] = vectorsum.getValue(inds[i]);
}

void HighsLpAggregator::clear() {
  vectorsum.clear();
  dropped = 0.0;
  droppedNegated = 0.0;
  rows.clear();
}

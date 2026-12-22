/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "presolve/HPresolve.h"

namespace presolve {

// Models over time often limit what happens in one period on differences of
// cumulative variables, where x_i,t says that i has happened by period t:
//
//    sum_i a_i (x_i,t - x_i,t-1) <= u_t.
//
// No single row bounds the x_i,t of one period, so propagation, probing and
// cover cuts see no knapsack. In the sum of the rows of the first periods all
// but the positive entries of the last row cancel:
//
//    sum_i a_i x_i,t <= u_1 + ... + u_t.
//
// This adds these sums as new rows. They are implied by the rows of the model:
// the LP relaxation is the same, and no reduction has to be undone.
//
// It must run before any other reduction, since these scale rows one by one,
// after which equal coefficients of two rows need not be equal.
HPresolve::Result HPresolve::addTelescopedRows(
    HighsPostsolveStack& postsolve_stack) {
  // least number of positive entries of a row of a chain
  const HighsInt minSize = 3;
  // limit on the number of nonzeros looked at
  const size_t maxWork = 100000 + 100 * static_cast<size_t>(numNonzeros());
  size_t work = 0;

  // 1 for a row a^T x <= u, -1 for a row a^T x >= l, which is read as
  // -a^T x <= -l, and 0 for a row that is not used
  std::vector<int8_t> sign(model->num_row_, 0);
  std::vector<HighsInt> numPositive(model->num_row_, 0);
  for (HighsInt row = 0; row != model->num_row_; ++row) {
    if (rowDeleted[row] || rowsize[row] < minSize) continue;
    const bool hasLower = model->row_lower_[row] != -kHighsInf;
    const bool hasUpper = model->row_upper_[row] != kHighsInf;
    if (hasLower == hasUpper) continue;
    const int8_t rowSign = hasUpper ? 1 : -1;
    bool allInteger = true;
    for (const HighsSliceNonzero& nz : getRowVector(row)) {
      allInteger = allInteger &&
                   model->integrality_[nz.index()] == HighsVarType::kInteger;
      if (rowSign * nz.value() > 0) ++numPositive[row];
    }
    if (allInteger && numPositive[row] >= minSize) sign[row] = rowSign;
  }

  // the successors of a row are the rows whose negative entries are exactly
  // the positive entries of the row, with the opposite sign
  std::vector<std::vector<HighsInt>> successors(model->num_row_);
  std::vector<double> negative(model->num_col_, 0.0);
  for (HighsInt row = 0; row != model->num_row_; ++row) {
    const HighsInt numNegative = rowsize[row] - numPositive[row];
    if (sign[row] == 0 || numNegative < minSize) continue;
    HighsInt shortestCol = -1;
    for (const HighsSliceNonzero& nz : getRowVector(row)) {
      const double coef = sign[row] * nz.value();
      if (coef > 0) continue;
      negative[nz.index()] = -coef;
      if (shortestCol == -1 || colsize[nz.index()] < colsize[shortestCol])
        shortestCol = nz.index();
    }
    work += rowsize[row] + colsize[shortestCol];
    for (const HighsSliceNonzero& colNz : getColumnVector(shortestCol)) {
      const HighsInt other = colNz.index();
      if (sign[other] == 0 || numPositive[other] != numNegative ||
          sign[other] * colNz.value() != negative[shortestCol])
        continue;
      work += rowsize[other];
      bool cancels = true;
      for (const HighsSliceNonzero& nz : getRowVector(other)) {
        const double coef = sign[other] * nz.value();
        cancels = cancels && (coef < 0 || coef == negative[nz.index()]);
      }
      if (cancels) {
        successors[other].push_back(row);
        break;
      }
    }
    for (const HighsSliceNonzero& nz : getRowVector(row))
      negative[nz.index()] = 0.0;
    if (work > maxWork) return Result::kOk;
  }

  // follow the chains from the rows without negative entries
  std::vector<double> rowUpper;
  std::vector<std::vector<HighsInt>> rowIndex;
  std::vector<std::vector<double>> rowValue;
  std::vector<std::pair<HighsInt, double>> open;
  for (HighsInt start = 0; start != model->num_row_; ++start) {
    if (sign[start] == 0 || numPositive[start] != rowsize[start]) continue;
    open.emplace_back(start, sign[start] == 1 ? model->row_upper_[start]
                                              : -model->row_lower_[start]);
    while (!open.empty()) {
      const std::pair<HighsInt, double> sum = open.back();
      open.pop_back();
      for (HighsInt row : successors[sum.first]) {
        // the right-hand side is rounded up if it is not the exact sum
        const HighsCDouble exactUpper =
            static_cast<HighsCDouble>(sum.second) +
            (sign[row] == 1 ? model->row_upper_[row] : -model->row_lower_[row]);
        double upper = static_cast<double>(exactUpper);
        if (static_cast<double>(exactUpper - upper) > 0.0)
          upper = std::nextafter(upper, kHighsInf);
        if (!std::isfinite(upper)) continue;
        open.emplace_back(row, upper);

        std::vector<HighsInt> index;
        std::vector<double> value;
        double maxActivity = 0.0;
        for (const HighsSliceNonzero& nz : getRowVector(row)) {
          const double coef = sign[row] * nz.value();
          if (coef < 0) continue;
          index.push_back(nz.index());
          value.push_back(coef);
          maxActivity += coef * model->col_upper_[nz.index()];
        }
        // the column bounds may already imply the sum
        if (maxActivity <= upper) continue;
        rowUpper.push_back(upper);
        rowIndex.push_back(std::move(index));
        rowValue.push_back(std::move(value));
      }
    }
  }
  if (rowIndex.empty()) return Result::kOk;

  highsLogDev(options->log_options, HighsLogType::kInfo,
              "Added %" HIGHSINT_FORMAT " telescoped rows\n",
              static_cast<HighsInt>(rowIndex.size()));
  if (!addToMatrix(postsolve_stack,
                   std::vector<double>(rowUpper.size(), -kHighsInf), rowUpper,
                   rowIndex, rowValue))
    return Result::kOutOfMemory;
  return Result::kOk;
}

}  // namespace presolve

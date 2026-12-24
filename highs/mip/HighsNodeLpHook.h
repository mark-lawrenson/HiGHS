/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsNodeLpHook.h
 * @brief Solves warm LPs of the MIP search with HighsNodeLp
 *
 * The Highs instance stays the owner of the LP. The kernel copies the LP when
 * its rows or costs change, takes column bounds by difference, and writes
 * solution, basis, status and info back.
 *
 * No claim of the kernel is trusted. Each result is certified from the LP that
 * the Highs instance holds, and a result that fails is not written: HiGHS then
 * solves the LP from the same starting basis.
 *
 * HIGHS_NODE_LP_STATS adds counters and fault injection, for tests only.
 */
#ifndef HIGHS_NODE_LP_HOOK_H_
#define HIGHS_NODE_LP_HOOK_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "Highs.h"
#include "mip/HighsNodeLp.h"
#include "mip/HighsNodeLpRows.h"
#include "util/HighsCDouble.h"

#ifdef HIGHS_NODE_LP_STATS
#include "mip/HighsNodeLpStats.h"
#define NODE_LP_STAT(statement) statement
#else
#define NODE_LP_STAT(statement)
#endif

struct NodeLpHook {
  nodelp::HighsNodeLp K;
  nodelp::InverseRows rows;  // of the basis inverse in K
  int64_t version = -1;
  // the kernel stands at the basis that the Highs instance holds
  bool live = false;
  // of the last certified result: a lower bound on the LP's optimum
  double bound = -kHighsInf;

  // Updates between refactorisations, and snapshots kept
  static constexpr int kMaxUpdate = 48;
  static constexpr int kMaxSnapshot = 40;
  // Bytes kept for them, with their factors. Every LP of every worker and
  // sub-MIP has a kernel, so this bounds what they take together
  static constexpr size_t kMaxStoreBytes = size_t{512} << 20;
  // A longer solve goes to HiGHS, which starts again. The root LPs of sub-MIPs
  // can need several thousand iterations in both
  static constexpr HighsInt kMaxIteration = 10000;

  NodeLpHook() {
    K.maxup = kMaxUpdate;
    K.maxSnaps = kMaxSnapshot;
    K.maxStoreBytes = kMaxStoreBytes;
  }

  const HighsInt* basicVariables();
  const double* edgeWeights() const { return basic_weight_.data(); }
  // The certified row multipliers: duals, or the ray of an infeasible LP in
  // units of its infeasible basic variable
  const std::vector<double>& rowMultipliers() const { return y_; }

  // Returns false if HiGHS has to solve this LP. If branching is true, the
  // final basis is not worth a snapshot
  bool solve(Highs& highs, int64_t lp_version, bool branching);

 private:
  enum class Certificate { kOk, kPrimal, kDual, kGap, kBound, kRay, kBasis };

  std::vector<double> cost_, row_activity_, y_, d_;
  std::vector<double> spread_;  // of each d_j: |c_j| + sum_i |a_ij y_i|
  std::vector<uint8_t> flags_, stat_, now_;
  // of the kernel's final basis, columns and then rows
  std::vector<HighsBasisStatus> claim_;
  std::vector<HighsInt> basic_variable_;
  std::vector<double> basic_weight_;
  double max_primal_infeasibility_ = 0;
  double max_dual_infeasibility_ = 0;
  double objective_ = 0;

  void load(const HighsLp& lp);
  static void setFlags(const HighsBasis& basis, std::vector<uint8_t>& flags);
  Certificate certify(const Highs& highs, int status, bool branching);
  static double reducedCostError(const HighsLp& lp, HighsInt j, double spread);
  static double largestBound(const HighsLp& lp, HighsInt j);
  Certificate certifyRay(const HighsLp& lp, double primal_tolerance);

  // certify takes columns and rows in blocks of this many. In a block, terms
  // and tests are worked out side by side, in loops without branches that the
  // compiler vectorises. A sum is still taken term by term, and a block in
  // which some test fails or some maximum grows is gone through one by one
  static constexpr HighsInt kBlock = 64;

  // A test as a mask, since only masks of the width of a double can be joined
  // for several columns at once
  static uint64_t mask(const bool test) { return test ? ~uint64_t{0} : 0; }

  // A sum in the order of its terms, with what the additions round off
  struct Sum {
    double value;
    double lost = 0;
    double magnitude;
    explicit Sum(const double start)
        : value(start), magnitude(std::fabs(start)) {}
    void add(const double term) {
      // Exact, whichever of the two is larger
      const double sum = value + term;
      const double moved = sum - value;
      lost += (value - (sum - moved)) + (term - moved);
      value = sum;
      magnitude += std::fabs(term);
    }
  };

  static bool atClaims(HighsInt num, const HighsBasisStatus* claim,
                       const double* value, const double* lower,
                       const double* upper, double tolerance);
  static bool columnTerms(HighsInt num, const HighsInt* start, const double* d,
                          const double* spread, const double* lower,
                          const double* upper, double dropped, double* term,
                          double* charge);
  static void infeasibilities(HighsInt num, const double* value,
                              const double* multiplier, const double* lower,
                              const double* upper, double tolerance,
                              double& primal, double& dual, double& finite);
};

inline void NodeLpHook::load(const HighsLp& lp) {
  const HighsSparseMatrix& a = lp.a_matrix_;
  const HighsInt num_nz = a.start_[lp.num_col_];
  const std::vector<int> start(a.start_.begin(),
                               a.start_.begin() + lp.num_col_ + 1);
  const std::vector<int> index(a.index_.begin(), a.index_.begin() + num_nz);
  const std::vector<double> value(a.value_.begin(), a.value_.begin() + num_nz);
  K.load(lp.num_col_, lp.num_row_, start, index, value, lp.col_cost_,
         lp.col_lower_, lp.col_upper_, lp.row_lower_, lp.row_upper_,
         lp.offset_);
  cost_ = lp.col_cost_;
  live = false;
}

inline void NodeLpHook::setFlags(const HighsBasis& basis,
                                 std::vector<uint8_t>& flags) {
  const size_t n = basis.col_status.size();
  const size_t m = basis.row_status.size();
  flags.resize(n + m);
  // A byte can alias the basis: with these pointers the loops are vectorised
  uint8_t* flag = flags.data();
  const HighsBasisStatus* col_status = basis.col_status.data();
  const HighsBasisStatus* row_status = basis.row_status.data();
  for (size_t j = 0; j < n; j++)
    flag[j] = col_status[j] == HighsBasisStatus::kBasic;
  for (size_t i = 0; i < m; i++)
    flag[n + i] = row_status[i] == HighsBasisStatus::kBasic;
}

inline const HighsInt* NodeLpHook::basicVariables() {
  basic_variable_.clear();
  basic_weight_.clear();
  for (int p = 0; p < K.na; p++) {
    basic_variable_.push_back(K.bv[p]);
    basic_weight_.push_back(K.w[p]);
  }
  for (int i = 0; i < K.m; i++) {
    if (K.rowpos[i] < K.CAP) continue;
    basic_variable_.push_back(K.n + i);
    basic_weight_.push_back(K.w[K.CAP + i]);
  }
  return basic_variable_.data();
}

// The rounding error of d_j = c_j - sum_i a_ij y_i, if spread is
// |c_j| + sum_i |a_ij y_i|: up to a unit of rounding, 1.11e-16, of that for
// each operation
inline double NodeLpHook::reducedCostError(const HighsLp& lp, const HighsInt j,
                                           const double spread) {
  const std::vector<HighsInt>& start = lp.a_matrix_.start_;
  return 1.2e-16 * (start[j + 1] - start[j] + 2) * spread;
}

// What an error in d_j is multiplied by in a bound. The larger bound covers a
// d_j of the wrong sign. An infinite bound is the caller's to deal with.
inline double NodeLpHook::largestBound(const HighsLp& lp, const HighsInt j) {
  double largest = 0;
  if (lp.col_lower_[j] > -kHighsInf) largest = std::fabs(lp.col_lower_[j]);
  if (lp.col_upper_[j] < kHighsInf)
    largest = std::max(largest, std::fabs(lp.col_upper_[j]));
  return largest;
}

// Checks the ray of an infeasible claim. For any row multipliers y, with
// d = -A'y, the sum of min(y_i r_i) over the row sides and min(d_j x_j) over
// the column bounds is at most zero if the LP is feasible, so a positive gap
// proves that it is not. As in HEkk::proofOfPrimalInfeasibility, products are
// exact, the rounding of the terms is charged, and the gap has to survive
// moving each side and bound by a small multiple of the feasibility tolerance,
// since huge multipliers come from a nearly singular basis.
//
// The multipliers are rounded too, which can hide a small d_j of a column with
// a large bound. So the gap is also charged for the rounding of every d_j. On
// an infinite bound no charge is enough: a ray that needs one proves nothing.
//
// The ray of the kernel is in its scaled units. It is taken in units of the
// infeasible basic variable, whose multiplier is then one, as in the ray of the
// simplex solver: the tolerances here are absolute, and so are those of the
// conflict that HighsLpRelaxation derives from the multipliers.
inline NodeLpHook::Certificate NodeLpHook::certifyRay(
    const HighsLp& lp, const double primal_tolerance) {
  const HighsInt n = lp.num_col_;
  const HighsInt m = lp.num_row_;
  const HighsSparseMatrix& a = lp.a_matrix_;
  HighsCDouble gap = 0;
  double size = 0;       // of the multipliers used
  double terms = 0;      // sizes of the terms, for their rounding
  double cancelled = 0;  // error of the d_j, times the bounds
  auto add = [&](const double multiplier, const double side) {
    const HighsCDouble term = static_cast<HighsCDouble>(multiplier) * side;
    gap += term;
    size += std::fabs(multiplier);
    terms += std::fabs(static_cast<double>(term));
  };
  for (HighsInt i = 0; i < m; i++) {
    y_[i] = -K.ray[i] * K.rayUnit;
    if (y_[i] == 0) continue;
    const double side = y_[i] > 0 ? lp.row_lower_[i] : lp.row_upper_[i];
    if (std::fabs(side) >= kHighsInf)
      y_[i] = 0;
    else
      add(y_[i], side);
  }
  for (HighsInt j = 0; j < n; j++) {
    HighsCDouble sum = 0;
    double spread = 0;
    for (HighsInt el = a.start_[j]; el < a.start_[j + 1]; el++) {
      const HighsCDouble term =
          static_cast<HighsCDouble>(a.value_[el]) * y_[a.index_[el]];
      sum -= term;
      spread += std::fabs(static_cast<double>(term));
    }
    cancelled += reducedCostError(lp, j, spread) * largestBound(lp, j);
    const double d = static_cast<double>(sum);
    if (d == 0) continue;
    const double side = d > 0 ? lp.col_lower_[j] : lp.col_upper_[j];
    if (std::fabs(side) >= kHighsInf) return Certificate::kRay;
    add(d, side);
  }
  const double proven =
      static_cast<double>(gap) - kHighsMacheps * terms - cancelled;
  const double required = primal_tolerance * std::max(1.0, 1e-3 * size);
  return proven > required ? Certificate::kOk : Certificate::kRay;
}

// A nonbasic variable must have the bound that its status names and, if there
// are values, be at it
inline bool NodeLpHook::atClaims(const HighsInt num,
                                 const HighsBasisStatus* claim,
                                 const double* value, const double* lower,
                                 const double* upper, const double tolerance) {
  static const double kZero[kBlock] = {};
  // Finite, so that no value is at an infinite bound
  const double kLargest = std::numeric_limits<double>::max();
  const double limit = value ? std::min(tolerance, kLargest) : kLargest;
  for (HighsInt first = 0; first < num; first += kBlock) {
    const HighsInt size = std::min(num - first, HighsInt{kBlock});
    const HighsBasisStatus* status = claim + first;
    const double* x = value ? value + first : kZero;
    // Where a variable has to be, by HighsBasisStatus: a basic one anywhere
    const double* const side[] = {lower + first, x, upper + first, kZero,
                                  kZero};
    uint64_t wrong = 0;
    for (HighsInt k = 0; k < size; k++)
      wrong |= mask(
          !(std::fabs(x[k] - side[static_cast<int>(status[k])][k]) <= limit));
    if (!wrong) continue;
    // A basic variable without a finite value is not for this test to refuse
    for (HighsInt k = 0; k < size; k++) {
      if (status[k] == HighsBasisStatus::kBasic) continue;
      const double bound = side[static_cast<int>(status[k])][k];
      if (std::fabs(bound) >= kHighsInf) return false;
      if (value && !(std::fabs(x[k] - bound) <= tolerance)) return false;
    }
  }
  return true;
}

// For a block of columns, term is min(d_j x_j) over the bounds, or zero if the
// bound is infinite, and charge the error of d_j times the larger bound.
// Returns whether a multiplier on an infinite bound is larger than dropped
inline bool NodeLpHook::columnTerms(const HighsInt num, const HighsInt* start,
                                    const double* d, const double* spread,
                                    const double* lower, const double* upper,
                                    const double dropped, double* term,
                                    double* charge) {
  uint64_t larger = 0;
  for (HighsInt k = 0; k < num; k++) {
    // as reducedCostError and largestBound
    const double error = 1.2e-16 * (start[k + 1] - start[k] + 2) * spread[k];
    const bool has_lower = !(lower[k] <= -kHighsInf);
    const bool has_upper = !(upper[k] >= kHighsInf);
    const double low = has_lower ? lower[k] : 0;
    const double up = has_upper ? upper[k] : 0;
    const double low_size = std::fabs(low);
    const double up_size = std::fabs(up);
    charge[k] = error * (low_size < up_size ? up_size : low_size);
    term[k] = d[k] * (d[k] > 0 ? low : up);
    larger |= mask((!has_lower & (d[k] + error > dropped)) |
                   (!has_upper & (error - d[k] > dropped)));
  }
  return larger != 0;
}

// Raises primal to the largest violation of a bound or side, and dual to the
// largest multiplier of a variable that is away from the bound of its sign.
// finite is spoiled by a value that is infinite or NaN
inline void NodeLpHook::infeasibilities(const HighsInt num, const double* value,
                                        const double* multiplier,
                                        const double* lower,
                                        const double* upper,
                                        const double tolerance, double& primal,
                                        double& dual, double& finite) {
  for (HighsInt first = 0; first < num; first += kBlock) {
    const HighsInt end = std::min(num, first + kBlock);
    const double worst_primal = primal;
    const double worst_dual = dual;
    uint64_t violated = 0;
    uint64_t away = 0;
    for (HighsInt j = first; j < end; j++) {
      const double under = lower[j] - value[j];
      const double over = value[j] - upper[j];
      // One of the two is infinite or NaN if the value is
      violated |= mask(!(under <= worst_primal) | !(over <= worst_primal));
      away |= mask(((multiplier[j] > worst_dual) & (under < -tolerance)) |
                   ((multiplier[j] < -worst_dual) & (over < -tolerance)));
    }
    if (violated)
      for (HighsInt j = first; j < end; j++) {
        finite += 0 * value[j];
        primal = std::max({primal, lower[j] - value[j], value[j] - upper[j]});
      }
    if (away)
      for (HighsInt j = first; j < end; j++)
        if (multiplier[j] > 0 ? value[j] - lower[j] > tolerance
                              : upper[j] - value[j] > tolerance)
          dual = std::max(dual, std::fabs(multiplier[j]));
  }
}

// Checks the claim of the kernel against the LP of the Highs instance. Uses of
// the kernel: its column values and row duals, or its ray. Everything else,
// reduced costs, activities, objective and bound, is recomputed here.
//
// For any row multipliers y, with d = c - A'y,
//   bound(y) = offset + sum_i min(y_i r_i) + sum_j min(d_j x_j)
// over the row sides and column bounds is a lower bound on the LP's optimum.
//
// Rounding makes the bound a little too good in two ways, and both are charged.
// The sum over rows and columns is compensated, so what it loses is a few units
// of rounding of the sum of its terms' sizes. The error of a computed d_j is
// larger than that when its terms cancel: up to (terms + 1) units of rounding
// of |c_j| + sum_i |a_ij y_i|, and a bound of x_j multiplies it. Whatever the
// sign of the error, it costs no more than that times the larger bound.
//
// Written so that a NaN fails: each test is of the form !(value <= limit).
inline NodeLpHook::Certificate NodeLpHook::certify(const Highs& highs,
                                                   const int status,
                                                   const bool branching) {
  const HighsLp& lp = highs.model_.lp_;
  const HighsOptions& options = highs.options_;
  const HighsInt n = lp.num_col_;
  const HighsInt m = lp.num_row_;
  const HighsSparseMatrix& a = lp.a_matrix_;
  const bool optimal = status == nodelp::kOpt;
  const double primal_tolerance = options.primal_feasibility_tolerance;
  const double dual_tolerance = options.dual_feasibility_tolerance;

  HighsInt num_basic = 0;
  for (const HighsBasisStatus claim : claim_)
    num_basic += claim == HighsBasisStatus::kBasic;
  if (num_basic != m) return Certificate::kBasis;

  const double* col_lower = lp.col_lower_.data();
  const double* col_upper = lp.col_upper_.data();
  const double* row_lower = lp.row_lower_.data();
  const double* row_upper = lp.row_upper_.data();
  const double at_bound = primal_tolerance * (1 + 1e-7);
  y_.resize(m);
  if (status == nodelp::kInfeas) {
    if (!atClaims(n, claim_.data(), nullptr, col_lower, col_upper, at_bound) ||
        !atClaims(m, claim_.data() + n, nullptr, row_lower, row_upper,
                  at_bound))
      return Certificate::kBasis;
    return certifyRay(lp, primal_tolerance);
  }
  // A multiplier on an infinite bound is dropped, so it must be negligible
  Sum sum(lp.offset_);
  double cancelled = 0;  // error of the reduced costs, times the bounds
  double dropped = 0;
  const double* row_dual = K.od.data() + n;
  double* y = y_.data();
  for (HighsInt i = 0; i < m; i++) {
    const double yi = row_dual[i];
    y[i] = yi;
    if (yi == 0) continue;
    const double side = yi > 0 ? row_lower[i] : row_upper[i];
    if (std::fabs(side) >= kHighsInf) {
      if (!(std::fabs(yi) <= dual_tolerance)) return Certificate::kDual;
      dropped = std::max(dropped, std::fabs(yi));
      y[i] = 0;
    } else {
      sum.add(yi * side);
    }
  }

  // Reduced costs, activities and objective from the matrix. The entries of a
  // column are counted up to zero.
  // A column fixed at zero adds nothing to the bound or its error, and it
  // passes every test. The search reads its reduced cost only at the optimum of
  // a node
  const bool all_duals = optimal && !branching;
  d_.resize(n);
  spread_.resize(n);
  if (optimal) row_activity_.assign(m, 0.0);
  const double* x = K.ox.data();
  const double* cost = lp.col_cost_.data();
  const HighsInt* start = a.start_.data();
  const HighsInt* a_index = a.index_.data();
  const double* a_value = a.value_.data();
  double* d = d_.data();
  double* spread = spread_.data();
  double* activity = row_activity_.data();
  double objective = lp.offset_;
  std::ptrdiff_t begin = start[0];
  for (HighsInt j = 0; j < n; j++) {
    const std::ptrdiff_t end = start[j + 1];
    if (!all_duals && col_lower[j] == 0 && col_upper[j] == 0 &&
        (!optimal || x[j] == 0)) {
      d[j] = 0;
      spread[j] = 0;
      begin = end;
      continue;
    }
    const HighsInt* index = a_index + end;
    const double* value = a_value + end;
    double dj = cost[j];
    double size = std::fabs(dj);
    if (optimal && x[j] != 0) {
      const double xj = x[j];
      objective += dj * xj;
      for (std::ptrdiff_t el = begin - end; el < 0; el++) {
        const HighsInt i = index[el];
        const double aij = value[el];
        const double product = aij * y[i];
        dj -= product;
        size += std::fabs(product);
        activity[i] += aij * xj;
      }
    } else {
      for (std::ptrdiff_t el = begin - end; el < 0; el++) {
        const double product = value[el] * y[index[el]];
        dj -= product;
        size += std::fabs(product);
      }
    }
    d[j] = dj;
    spread[j] = size;
    begin = end;
  }

  double primal = 0;
  double dual = 0;
  double finite = 0;  // stays zero unless a value is infinite or NaN
  for (HighsInt first = 0; first < n; first += kBlock) {
    const HighsInt num = std::min(n - first, HighsInt{kBlock});
    const double* lower = col_lower + first;
    const double* upper = col_upper + first;
    double term[kBlock];
    double charge[kBlock];
    if (columnTerms(num, start + first, d + first, spread + first, lower, upper,
                    dropped, term, charge))
      for (HighsInt k = 0; k < num; k++) {
        const HighsInt j = first + k;
        // On an infinite bound the error counts as a dropped multiplier
        const double error = reducedCostError(lp, j, spread[j]);
        if (lower[k] <= -kHighsInf) dropped = std::max(dropped, d[j] + error);
        if (upper[k] >= kHighsInf) dropped = std::max(dropped, error - d[j]);
      }
    // A d_j that is infinite or NaN spoils the sum
    for (HighsInt k = 0; k < num; k++) {
      sum.add(term[k]);
      cancelled += charge[k];
    }
    if (!atClaims(num, claim_.data() + first, optimal ? x + first : nullptr,
                  lower, upper, at_bound))
      return Certificate::kBasis;
    if (optimal)
      infeasibilities(num, x + first, d + first, lower, upper, primal_tolerance,
                      primal, dual, finite);
  }
  if (!atClaims(m, claim_.data() + n, optimal ? activity : nullptr, row_lower,
                row_upper, at_bound))
    return Certificate::kBasis;
  if (optimal)
    infeasibilities(m, activity, y, row_lower, row_upper, primal_tolerance,
                    primal, dual, finite);
  // Rounding in the sum, so that the bound is on the safe side
  const double lower = sum.value + sum.lost - 1e-15 * sum.magnitude;
  // A unit of rounding is 1.11e-16. The gap of an optimal solution is judged
  // before this charge, which is no fault of the solution
  const double proven = lower - cancelled;
  NODE_LP_STAT(gNodeLpStats.margins(status, primal, dual, dropped,
                                    objective - lower, lower,
                                    options.objective_bound, sum.magnitude, 1));
  if (!(finite == 0) || !std::isfinite(proven)) return Certificate::kDual;
  if (!(dropped <= dual_tolerance)) return Certificate::kDual;
  if (!optimal) {
    if (!(proven > options.objective_bound)) return Certificate::kBound;
  } else {
    // The tolerance is as in HEkkDual, whose test is on scaled values
    if (!(primal <= primal_tolerance * (1 + 1e-7))) return Certificate::kPrimal;
    if (!(dual <= 10 * dual_tolerance)) return Certificate::kDual;
    if (!(objective - lower <=
          0.5 * primal_tolerance * std::max(1.0, 1e-3 * std::fabs(objective))))
      return Certificate::kGap;
  }
  bound = optimal ? std::min(proven, objective) : proven;
  objective_ = objective;
  max_primal_infeasibility_ = primal;
  max_dual_infeasibility_ = dual;
  return Certificate::kOk;
}

inline bool NodeLpHook::solve(Highs& highs, const int64_t lp_version,
                              const bool branching) {
  HighsLp& lp = highs.model_.lp_;
  HighsBasis& basis = highs.basis_;
  const HighsInt n = lp.num_col_;
  const HighsInt m = lp.num_row_;
  if (!basis.valid || m == 0 || lp.sense_ != ObjSense::kMinimize ||
      (HighsInt)basis.col_status.size() != n ||
      (HighsInt)basis.row_status.size() != m)
    return false;
  NODE_LP_STAT(NodeLpStats::Timer timer);
  // The clock of the LP solver runs here too, so that a long solve keeps to the
  // time limit and HiGHS knows how much is left if it solves the LP again. It
  // stops at every way out, an exception included
  struct Clock {
    Highs& highs_;
    nodelp::HighsNodeLp& K_;
    Clock(Highs& highs, nodelp::HighsNodeLp& K) : highs_(highs), K_(K) {
      K.outOfTime = [&highs]() {
        return highs.timer_.read() > highs.options_.time_limit;
      };
      highs.timer_.start();
    }
    ~Clock() {
      highs_.timer_.stop();
      K_.outOfTime = nullptr;
    }
  } clock(highs, K);
  // Highs::addRows can leave the LP row-wise. Separators and dual proofs read
  // it column-wise, which a solve by HiGHS would ensure
  lp.ensureColwise();
  // Costs with the same bits need no comparison of the values
  if (version != lp_version || K.n != n || K.m != m ||
      (std::memcmp(cost_.data(), lp.col_cost_.data(), n * sizeof(double)) &&
       cost_ != lp.col_cost_)) {
    load(lp);
    HighsWorkClock::add(HighsWorkClock::kNodeLpLoadEntry,
                        int64_t{n} + m + lp.a_matrix_.numNz());
    version = lp_version;
    NODE_LP_STAT(gNodeLpStats.load++);
  }
  setFlags(basis, flags_);
  K.cutoff = highs.options_.objective_bound < kHighsInf
                 ? highs.options_.objective_bound
                 : nodelp::INF;
  const int64_t iteration0 = K.its;
  bool ok = true;
  if (live && flags_ == now_) {
    K.setBounds(lp.col_lower_.data(), lp.col_upper_.data());
    NODE_LP_STAT(gNodeLpStats.hot++);
  } else {
    const int snapshot = K.find(flags_.data());
    if (snapshot >= 0) {
      ok = K.restore(snapshot);
      if (ok) K.setBounds(lp.col_lower_.data(), lp.col_upper_.data());
      NODE_LP_STAT(gNodeLpStats.restored++);
    } else {
      stat_.resize(n + m);
      for (HighsInt j = 0; j < n; j++) stat_[j] = (uint8_t)basis.col_status[j];
      for (HighsInt i = 0; i < m; i++)
        stat_[n + i] = (uint8_t)basis.row_status[i];
      ok = K.cold(stat_.data(), lp.col_lower_.data(), lp.col_upper_.data(),
                  kMaxIteration);
      if (ok) K.snapshot(flags_.data());
      NODE_LP_STAT(gNodeLpStats.cold++);
    }
  }
  live = false;

  const HighsInt limit = highs.options_.simplex_iteration_limit;
  int status = nodelp::kFail;
  Certificate certificate = Certificate::kOk;
  for (int pass = 0; ok; pass++) {
    status = K.solve(pass == 0 ? std::min(limit, HighsInt{kMaxIteration})
                               : HighsInt{kMaxIteration});
    if (status == nodelp::kIter && (pass > 0 || limit > kMaxIteration)) {
      NODE_LP_STAT(gNodeLpStats.capped++);
      ok = false;
    }
    if (status == nodelp::kFail) {
      NODE_LP_STAT(gNodeLpStats.numerical++);
      ok = false;
    }
    if (!ok) break;
    claim_.resize(n + m);
    K.status(reinterpret_cast<uint8_t*>(claim_.data()));
    if (status == nodelp::kIter) break;
    NODE_LP_STAT(gNodeLpStats.corrupt(K, status, claim_));
    NODE_LP_STAT(NodeLpStats::Timer certify_timer);
    certificate = certify(highs, status, branching);
    NODE_LP_STAT(gNodeLpStats.certify_ticks += certify_timer.read());
    NODE_LP_STAT(if (gNodeLpStats.injectedNow()) {
      gNodeLpStats.injected_refused += certificate != Certificate::kOk;
      gNodeLpStats.injected_accepted[status] += certificate == Certificate::kOk;
      if (gNodeLpStats.fault == 'x') certificate = Certificate::kGap;
    });
    // The kernel's own row activities say whether its factor is still good
    uint64_t drifted = 0;
    if (certificate == Certificate::kOk && status == nodelp::kOpt)
      for (HighsInt i = 0; i < m; i++)
        drifted |= mask(std::fabs(row_activity_[i] - K.ox[n + i]) > 1e-7);
    if (certificate == Certificate::kOk && !drifted) break;
    // Fresh factor and values, then on from there; the second time it must do
    if (pass == 0 && K.nup > 0 NODE_LP_STAT(&&!gNodeLpStats.injectedNow())) {
      NODE_LP_STAT(gNodeLpStats.retry++);
      ok = K.refactorNow();
      if (ok) continue;
    }
    if (certificate == Certificate::kOk) break;
    NODE_LP_STAT(gNodeLpStats.refused[(int)certificate]++);
    ok = false;
  }
  // The kernel has invalidated what the simplex solver knew about the basis
  highs.ekk_instance_.updateStatus(LpAction::kNewBasis);
  if (!ok) {
    // Nothing of the kernel's state is reused after a failure
    version = -1;
    NODE_LP_STAT(gNodeLpStats.lost_iterations += K.its - iteration0);
    NODE_LP_STAT(gNodeLpStats.handed_back++);
    NODE_LP_STAT(gNodeLpStats.ticks += timer.read());
    return false;
  }

  const bool optimal = status == nodelp::kOpt;
  const bool infeasible = status == nodelp::kInfeas;
  HighsSolution& solution = highs.solution_;
  solution.value_valid = true;
  solution.dual_valid = !infeasible;
  solution.col_value.resize(n);
  solution.col_dual.resize(n);
  solution.row_value.resize(m);
  solution.row_dual.resize(m);
  if (status == nodelp::kIter) {
    // Nothing is certified, and only the basis is of use to the caller
    solution.value_valid = false;
    solution.dual_valid = false;
    bound = -kHighsInf;
  } else if (!infeasible) {
    std::copy_n(K.ox.begin(), n, solution.col_value.begin());
    std::copy_n(optimal ? row_activity_.data() : K.ox.data() + n, m,
                solution.row_value.begin());
    solution.row_dual = y_;
    solution.col_dual.swap(d_);
    for (int p = 0; p < K.na; p++)
      if (K.bv[p] < n) solution.col_dual[K.bv[p]] = 0;
  }
  std::copy(claim_.begin(), claim_.begin() + n, basis.col_status.begin());
  std::copy(claim_.begin() + n, claim_.end(), basis.row_status.begin());
  basis.valid = true;
  basis.alien = false;
  basis.useful = true;
  basis.was_alien = false;
  setFlags(basis, now_);
  live = true;
  if (optimal && !branching) K.snapshot(now_.data());

  HighsInfo& info = highs.info_;
  info.valid = true;
  info.simplex_iteration_count = (HighsInt)(K.its - iteration0);
  info.ipm_iteration_count = 0;
  info.crossover_iteration_count = 0;
  info.pdlp_iteration_count = 0;
  info.qp_iteration_count = 0;
  info.basis_validity = kBasisValidityValid;
  info.primal_solution_status =
      optimal ? kSolutionStatusFeasible : kSolutionStatusInfeasible;
  info.dual_solution_status = optimal || status == nodelp::kCut
                                  ? kSolutionStatusFeasible
                                  : kSolutionStatusNone;
  info.objective_function_value = optimal ? objective_ : bound;
  info.max_primal_infeasibility =
      optimal ? max_primal_infeasibility_ : kHighsInf;
  info.sum_primal_infeasibilities = info.max_primal_infeasibility;
  info.num_primal_infeasibilities = info.max_primal_infeasibility >
                                    highs.options_.primal_feasibility_tolerance;
  info.max_dual_infeasibility = optimal ? max_dual_infeasibility_ : 0;
  info.sum_dual_infeasibilities = info.max_dual_infeasibility;
  info.num_dual_infeasibilities =
      info.max_dual_infeasibility > highs.options_.dual_feasibility_tolerance;
  highs.model_status_ = optimal      ? HighsModelStatus::kOptimal
                        : infeasible ? HighsModelStatus::kInfeasible
                        : status == nodelp::kCut
                            ? HighsModelStatus::kObjectiveBound
                            : HighsModelStatus::kIterationLimit;
  NODE_LP_STAT(gNodeLpStats.solved[status]++);
  NODE_LP_STAT(gNodeLpStats.iterations += K.its - iteration0);
  NODE_LP_STAT(gNodeLpStats.ticks += timer.read());
  return true;
}
#endif

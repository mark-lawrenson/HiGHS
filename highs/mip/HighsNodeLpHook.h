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

#include <cmath>
#include <vector>

#include "Highs.h"
#include "mip/HighsNodeLp.h"

#ifdef HIGHS_NODE_LP_STATS
#include "mip/HighsNodeLpStats.h"
#define NODE_LP_STAT(statement) statement
#else
#define NODE_LP_STAT(statement)
#endif

struct NodeLpHook {
  nodelp::HighsNodeLp K;
  int64_t version = -1;
  // the kernel stands at the basis that the Highs instance holds
  bool live = false;
  // of the last certified result: a lower bound on the LP's optimum
  double bound = -kHighsInf;

  // Updates between refactorisations, and snapshots kept
  static constexpr int kMaxUpdate = 48;
  static constexpr int kMaxSnapshot = 40;
  // The kernel is for short re-solves: a longer one goes to HiGHS
  static constexpr HighsInt kMaxIteration = 2000;

  NodeLpHook() {
    K.maxup = kMaxUpdate;
    K.maxSnaps = kMaxSnapshot;
  }

  const HighsInt* basicVariables();
  const double* edgeWeights() const { return basic_weight_.data(); }
  // The certified row multipliers: duals, or the ray of an infeasible LP
  const std::vector<double>& rowMultipliers() const { return y_; }

  // Returns false if HiGHS has to solve this LP. If branching is true, the
  // final basis is not worth a snapshot
  bool solve(Highs& highs, int64_t lp_version, bool branching);

 private:
  enum class Certificate { kOk, kPrimal, kDual, kGap, kBound, kRay, kBasis };

  std::vector<double> cost_, row_activity_, y_, d_;
  std::vector<uint8_t> flags_, stat_, now_;
  // of the kernel's final basis, columns and then rows
  std::vector<HighsBasisStatus> claim_;
  std::vector<HighsInt> basic_variable_;
  std::vector<double> basic_weight_;
  double max_primal_infeasibility_ = 0;
  double max_dual_infeasibility_ = 0;
  double objective_ = 0;

  void load(const HighsLp& lp);
  void claimBasis();
  static void setFlags(const HighsBasis& basis, std::vector<uint8_t>& flags);
  Certificate certify(const Highs& highs, int status);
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
  for (size_t j = 0; j < n; j++)
    flags[j] = basis.col_status[j] == HighsBasisStatus::kBasic;
  for (size_t i = 0; i < m; i++)
    flags[n + i] = basis.row_status[i] == HighsBasisStatus::kBasic;
}

inline void NodeLpHook::claimBasis() {
  const HighsInt num_tot = K.n + K.m;
  claim_.resize(num_tot);
  for (HighsInt j = 0; j < num_tot; j++) {
    // The kernel's slack of a row is minus its activity
    const int upper_move = j < K.n ? -1 : 1;
    claim_[j] = K.pos[j] != K.Z         ? HighsBasisStatus::kBasic
                : K.lo[j] == K.up[j]    ? HighsBasisStatus::kLower
                : K.mv[j] == 2          ? HighsBasisStatus::kZero
                : K.mv[j] == upper_move ? HighsBasisStatus::kUpper
                                        : HighsBasisStatus::kLower;
  }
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

// Checks the claim of the kernel against the LP of the Highs instance. Uses of
// the kernel: its column values and row duals, or its ray. Everything else,
// reduced costs, activities, objective and bound, is recomputed here.
//
// For any row multipliers y, with d = c - A'y,
//   bound(y) = offset + sum_i min(y_i r_i) + sum_j min(d_j x_j)
// over the row sides and column bounds is a lower bound on the LP's optimum.
// With c = 0, a positive bound proves that the LP is infeasible.
//
// Written so that a NaN fails: each test is of the form !(value <= limit).
inline NodeLpHook::Certificate NodeLpHook::certify(const Highs& highs,
                                                   const int status) {
  const HighsLp& lp = highs.model_.lp_;
  const HighsOptions& options = highs.options_;
  const HighsInt n = lp.num_col_;
  const HighsInt m = lp.num_row_;
  const HighsSparseMatrix& a = lp.a_matrix_;
  const bool optimal = status == nodelp::kOpt;
  const bool ray = status == nodelp::kInfeas;
  const double primal_tolerance = options.primal_feasibility_tolerance;
  const double dual_tolerance = options.dual_feasibility_tolerance;

  HighsInt num_basic = 0;
  for (const HighsBasisStatus claim : claim_)
    num_basic += claim == HighsBasisStatus::kBasic;
  if (num_basic != m) return Certificate::kBasis;
  // A nonbasic variable must have the bound that its status names and, in an
  // optimal solution, be at it
  auto atClaim = [&](const HighsBasisStatus claim, const double value,
                     const double lower_bound, const double upper_bound) {
    double side = 0;
    if (claim == HighsBasisStatus::kBasic) return true;
    if (claim == HighsBasisStatus::kLower) side = lower_bound;
    if (claim == HighsBasisStatus::kUpper) side = upper_bound;
    if (std::fabs(side) >= kHighsInf) return false;
    return !optimal || std::fabs(value - side) <= primal_tolerance * (1 + 1e-7);
  };

  y_.resize(m);
  double scale = 1;
  if (ray) {
    scale = 0;
    for (HighsInt i = 0; i < m; i++) {
      y_[i] = -K.ray[i];
      scale = std::max(scale, std::fabs(y_[i]));
    }
    if (!(scale > 0) || !std::isfinite(scale)) return Certificate::kRay;
  } else {
    for (HighsInt i = 0; i < m; i++) y_[i] = K.od[n + i];
  }
  // A multiplier on an infinite bound is dropped, so it must be negligible
  const double dropped_limit = ray ? 1e-9 * scale : dual_tolerance;

  double lower = ray ? 0 : lp.offset_;
  double magnitude = std::fabs(lower);
  double dropped = 0;
  auto add = [&](const double multiplier, const double side) {
    if (std::fabs(side) >= kHighsInf) {
      dropped = std::max(dropped, std::fabs(multiplier));
      return false;
    }
    const double term = multiplier * side;
    lower += term;
    magnitude += std::fabs(term);
    return true;
  };
  for (HighsInt i = 0; i < m; i++) {
    if (y_[i] == 0) continue;
    if (!add(y_[i], y_[i] > 0 ? lp.row_lower_[i] : lp.row_upper_[i])) {
      if (!(std::fabs(y_[i]) <= dropped_limit)) return Certificate::kDual;
      y_[i] = 0;
    }
  }

  d_.resize(n);
  const double* x = K.ox.data();
  double objective = lp.offset_;
  double primal = 0;
  double dual = 0;
  double finite = 0;  // stays zero unless a value is infinite or NaN
  if (optimal) row_activity_.assign(m, 0.0);
  for (HighsInt j = 0; j < n; j++) {
    double d = ray ? 0 : lp.col_cost_[j];
    if (optimal && x[j] != 0) {
      const double xj = x[j];
      for (HighsInt el = a.start_[j]; el < a.start_[j + 1]; el++) {
        d -= a.value_[el] * y_[a.index_[el]];
        row_activity_[a.index_[el]] += a.value_[el] * xj;
      }
      objective += lp.col_cost_[j] * xj;
    } else {
      for (HighsInt el = a.start_[j]; el < a.start_[j + 1]; el++)
        d -= a.value_[el] * y_[a.index_[el]];
    }
    finite += 0 * d;
    if (d != 0) add(d, d > 0 ? lp.col_lower_[j] : lp.col_upper_[j]);
    if (optimal) {
      finite += 0 * x[j];
      primal =
          std::max({primal, lp.col_lower_[j] - x[j], x[j] - lp.col_upper_[j]});
      if (d > 0 ? x[j] - lp.col_lower_[j] > primal_tolerance
                : lp.col_upper_[j] - x[j] > primal_tolerance)
        dual = std::max(dual, std::fabs(d));
    }
    d_[j] = d;
    if (!atClaim(claim_[j], x[j], lp.col_lower_[j], lp.col_upper_[j]))
      return Certificate::kBasis;
  }
  for (HighsInt i = 0; i < m; i++)
    if (!atClaim(claim_[n + i], optimal ? row_activity_[i] : 0,
                 lp.row_lower_[i], lp.row_upper_[i]))
      return Certificate::kBasis;
  if (optimal) {
    for (HighsInt i = 0; i < m; i++) {
      const double activity = row_activity_[i];
      finite += 0 * activity;
      primal = std::max(
          {primal, lp.row_lower_[i] - activity, activity - lp.row_upper_[i]});
      if (y_[i] > 0 ? activity - lp.row_lower_[i] > primal_tolerance
                    : lp.row_upper_[i] - activity > primal_tolerance)
        dual = std::max(dual, std::fabs(y_[i]));
    }
  }
  // Rounding in the sums, so that the bound is on the safe side
  const double rounding = 1e-15 * magnitude;
  lower -= rounding;
  NODE_LP_STAT(gNodeLpStats.margins(status, primal, dual, dropped / scale,
                                    objective - lower, lower,
                                    options.objective_bound, magnitude, scale));
  if (!(finite == 0) || !std::isfinite(lower)) return Certificate::kDual;
  if (!(dropped <= dropped_limit)) return Certificate::kDual;
  if (ray)
    // Each unit of the ray may gain a tolerance of primal infeasibility
    return lower > 1e-9 * std::max(scale, magnitude) ? Certificate::kOk
                                                     : Certificate::kRay;
  if (!optimal) {
    if (!(lower > options.objective_bound)) return Certificate::kBound;
  } else {
    // The tolerance is as in HEkkDual, whose test is on scaled values
    if (!(primal <= primal_tolerance * (1 + 1e-7))) return Certificate::kPrimal;
    if (!(dual <= 10 * dual_tolerance)) return Certificate::kDual;
    if (!(objective - lower <=
          0.5 * primal_tolerance * std::max(1.0, 1e-3 * std::fabs(objective))))
      return Certificate::kGap;
    lower = std::min(lower, objective);
  }
  bound = lower;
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
  // Highs::addRows can leave the LP row-wise. Separators and dual proofs read
  // it column-wise, which a solve by HiGHS would ensure
  lp.ensureColwise();
  if (version != lp_version || K.n != n || K.m != m || cost_ != lp.col_cost_) {
    load(lp);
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
      ok = K.cold(stat_.data(), lp.col_lower_.data(), lp.col_upper_.data());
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
    claimBasis();
    if (status == nodelp::kIter) break;
    NODE_LP_STAT(gNodeLpStats.corrupt(K, status, claim_));
    NODE_LP_STAT(NodeLpStats::Timer certify_timer);
    certificate = certify(highs, status);
    NODE_LP_STAT(gNodeLpStats.certify_ticks += certify_timer.read());
    NODE_LP_STAT(if (gNodeLpStats.injectedNow()) {
      gNodeLpStats.injected_refused += certificate != Certificate::kOk;
      gNodeLpStats.injected_accepted[status] += certificate == Certificate::kOk;
      if (gNodeLpStats.fault == 'x') certificate = Certificate::kGap;
    });
    // The kernel's own row activities say whether its factor is still good
    double residual = 0;
    if (certificate == Certificate::kOk && status == nodelp::kOpt)
      for (HighsInt i = 0; i < m; i++)
        residual =
            std::max(residual, std::fabs(row_activity_[i] - K.ox[n + i]));
    if (certificate == Certificate::kOk && residual <= 1e-7) break;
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
  now_.resize(n + m);
  for (HighsInt j = 0; j < n + m; j++) now_[j] = K.pos[j] != K.Z;
  if (status == nodelp::kIter) {
    // Nothing is certified, and only the basis is of use to the caller
    solution.value_valid = false;
    solution.dual_valid = false;
    bound = -kHighsInf;
  } else if (!infeasible) {
    for (HighsInt j = 0; j < n; j++) {
      solution.col_value[j] = K.ox[j];
      solution.col_dual[j] = now_[j] ? 0 : d_[j];
    }
    for (HighsInt i = 0; i < m; i++) {
      solution.row_value[i] = optimal ? row_activity_[i] : K.ox[n + i];
      solution.row_dual[i] = y_[i];
    }
  }
  std::copy(claim_.begin(), claim_.begin() + n, basis.col_status.begin());
  std::copy(claim_.begin() + n, claim_.end(), basis.row_status.begin());
  basis.valid = true;
  basis.alien = false;
  basis.useful = true;
  basis.was_alien = false;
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

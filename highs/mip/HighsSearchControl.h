/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsSearchControl.h
 * @brief What the MIP search measures about itself while it runs, and the
 * decisions that a policy can change because of it
 */
#ifndef MIP_HIGHS_SEARCH_CONTROL_H_
#define MIP_HIGHS_SEARCH_CONTROL_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "io/HighsIO.h"
#include "lp_data/HConst.h"
#include "mip/HighsWorkClock.h"

// What the calls of one part of the search have cost and brought so far.
//
// Work is that of HighsWorkClock, so two runs of one search count the same. Its
// prices were fitted with the node LP kernel on (mip_node_lp_kernel), and it is
// off by default. So a policy that weighs LP work against other work has to say
// on which build it was tuned.
struct HighsPayoff {
  int64_t calls = 0;
  int64_t paid = 0;    // calls that brought anything
  int64_t streak = 0;  // calls since the last one that did
  int64_t lp_iterations = 0;
  int64_t work = 0;
  double gain = 0.0;

  void add(bool pays, double gained, int64_t iterations, int64_t worked) {
    ++calls;
    paid += pays;
    streak = pays ? 0 : streak + 1;
    lp_iterations += iterations;
    work += worked;
    gain += gained;
  }

  // Adds calls that came after those counted here
  void add(const HighsPayoff& later) {
    calls += later.calls;
    paid += later.paid;
    streak = later.paid ? later.streak : streak + later.streak;
    lp_iterations += later.lp_iterations;
    work += later.work;
    gain += later.gain;
  }
};

struct HighsPayoffs {
  enum Part {
    kRootCuts,         // a cut round of the root; gains objective of its LP
    kNodeCuts,         // the cut rounds of a queued node; the same of its LP
    kSubMips,          // a sub-MIP; gains objective of the incumbent
    kPlungeAfterCuts,  // a plunge from a queued node that was allowed cuts,
                       // without its heuristics; gains the share of the node's
                       // tree weight that it closes
    kPlungeWithoutCuts,
    kNumParts
  };
  std::array<HighsPayoff, kNumParts> parts;

  HighsPayoff& operator[](Part part) { return parts[part]; }
  const HighsPayoff& operator[](Part part) const { return parts[part]; }

  void clear() { parts.fill(HighsPayoff()); }

  // Adds calls that came after those counted here, and clears them there
  void take(HighsPayoffs& later) {
    for (size_t i = 0; i != parts.size(); ++i) parts[i].add(later.parts[i]);
    later.clear();
  }
};

// The state of one MIP search. A sub-MIP has one of its own, which starts
// empty. The main thread writes it between parallel rounds, so the workers can
// read it during a round. What they do themselves goes to
// HighsMipWorker::payoffs until the round ends.
class HighsSearchTelemetry {
 public:
  struct Bound {
    double value;       // of the original model, to be minimised
    int64_t num_gains;  // from one update to the next
    int64_t last_gain;  // the critical path at that time
  };
  // The start of a root node: the first, or one after a restart
  struct RootPass {
    int64_t path;
    int64_t num_nodes;
    int64_t lp_iterations;
    HighsInt num_integer_cols;
  };

  HighsPayoffs payoffs;
  Bound lower{-kHighsInf, 0, 0};
  Bound upper{kHighsInf, 0, 0};
  std::vector<RootPass> root_passes;

  // Of the search as in HighsMipSolverData, at the last update
  int64_t num_nodes = 0;
  int64_t lp_iterations = 0;
  int64_t sb_lp_iterations = 0;

  // Work on the critical path: that of the main thread, and of the longest
  // worker of each round
  int64_t path = 0;
  // Of the rounds, and over all threads
  int64_t num_rounds = 0;
  int64_t work_in_rounds = 0;
  int64_t wait_in_rounds = 0;

  HighsSearchTelemetry() : main_clock_(HighsWorkClock::read()) {}

  // On the main thread, outside of rounds
  void update(double lower_bound, double upper_bound) {
    const int64_t clock = HighsWorkClock::read();
    path += clock - main_clock_;
    main_clock_ = clock;
    if (lower_bound > lower.value + tolerance(lower.value))
      gained(lower, lower_bound);
    if (upper_bound < upper.value - tolerance(upper.value))
      gained(upper, upper_bound);
  }

  // Work of others that the main thread has waited for
  void addToPath(int64_t work) { path += work; }

  // A round, by the clocks at which its workers finished, one for each thread
  void addRound(const std::vector<int64_t>& finish) {
    const int64_t longest = *std::max_element(finish.begin(), finish.end());
    ++num_rounds;
    addToPath(longest);
    for (const int64_t work : finish) {
      work_in_rounds += work;
      wait_in_rounds += longest - work;
    }
  }

  void log(const HighsLogOptions& log_options) const {
    const auto seconds = [](int64_t work) { return 1e-12 * work; };
    highsLogDev(log_options, HighsLogType::kInfo,
                "\nSearch telemetry, in counted seconds\n"
                "  Path %.6f; rounds %lld, work in them %.6f, waiting %.6f\n"
                "  Dual bound: %lld gains, the last at %.6f\n"
                "  Primal bound: %lld gains, the last at %.6f\n",
                seconds(path), (long long)num_rounds, seconds(work_in_rounds),
                seconds(wait_in_rounds), (long long)lower.num_gains,
                seconds(lower.last_gain), (long long)upper.num_gains,
                seconds(upper.last_gain));
    for (const RootPass& pass : root_passes)
      highsLogDev(log_options, HighsLogType::kInfo,
                  "  Root at %.6f: %lld nodes, %lld LP iterations, %d integer "
                  "columns\n",
                  seconds(pass.path), (long long)pass.num_nodes,
                  (long long)pass.lp_iterations, int(pass.num_integer_cols));
    static const char* const names[HighsPayoffs::kNumParts] = {
        "Root cut rounds", "Node cuts", "Sub-MIPs", "Plunges after cuts",
        "Plunges without"};
    for (HighsInt i = 0; i != HighsPayoffs::kNumParts; ++i) {
      const HighsPayoff& part = payoffs.parts[i];
      highsLogDev(log_options, HighsLogType::kInfo,
                  "  %-18s %lld calls, %lld paid, streak %lld, %lld LP "
                  "iterations, work %.6f, gain %.12g\n",
                  names[i], (long long)part.calls, (long long)part.paid,
                  (long long)part.streak, (long long)part.lp_iterations,
                  seconds(part.work), part.gain);
    }
  }

 private:
  int64_t main_clock_;  // up to where it is in the path

  // A restart moves the bounds to another offset and back, which rounds them
  static double tolerance(double value) {
    return std::fabs(value) == kHighsInf
               ? 0.0
               : 1e-9 * std::max(1.0, std::fabs(value));
  }

  void gained(Bound& bound, double value) {
    bound.value = value;
    ++bound.num_gains;
    bound.last_gain = path;
  }
};

// All that a policy may decide from: the state as the last round left it, and
// what the worker that asks has done since. It never holds what another worker
// is doing, because how far that has come depends on timing.
struct HighsSearchView {
  const HighsSearchTelemetry& state;
  const HighsPayoffs& own;
  HighsInt submip_level;  // 0 in the main MIP

  HighsPayoff payoff(HighsPayoffs::Part part) const {
    HighsPayoff sum = state.payoffs[part];
    sum.add(own[part]);
    return sum;
  }
};

// Changes decisions of the MIP search while it runs. Without one the search
// takes its own.
//
// The workers of a round ask the same object at the same time, and the search
// stays repeatable only if the answers do. So a policy has no state and decides
// from its arguments alone.
//
// The functions that return true by default are asked only if the search would
// go on, so a policy can end something early but never make it endless. The
// other three have bounds that no policy can lift.
//
// A sub-MIP asks the policy of its parent, with its own state. It asks all but
// minReliable, since it does no strong branching, and rootRestart only after
// its first root LP. Lanes ask nothing.
class HighsSearchPolicy {
 public:
  using View = HighsSearchView;

  // Where the search would not run heuristics or a sub-MIP, a policy can still
  // have them if the sub-MIP is no deeper than this level
  static constexpr HighsInt kMaxAddedSubMipLevel = 3;
  // The range of minReliable, whose upper end is that of the search if higher
  static constexpr HighsInt kLeastReliable = 1;
  static constexpr HighsInt kMostReliable = 64;

  virtual ~HighsSearchPolicy() = default;

  // Whether the root goes on to another cut round after this many
  virtual bool rootCutRound(const View&, HighsInt /*num_rounds*/) const {
    return true;
  }

  // Whether the root starts again, with this percentage of integer columns
  // inactive. A restart that the cut rounds of the main MIP ask for has to pass
  // once more at the end of the root. Restarts of the tree ask nothing.
  virtual bool rootRestart(const View&, double /*fixing_rate*/) const {
    return true;
  }

  // Whether a node from the queue, which the worker has evaluated, gets cuts
  virtual bool nodeCuts(const View&, HighsInt /*depth*/) const { return true; }

  // Whether it gets another cut round after this many
  virtual bool nodeCutRound(const View&, HighsInt /*num_rounds*/) const {
    return true;
  }

  // Whether heuristics run now. The search would decide as given. In the tree
  // it is asked at most once for each worker and round, about all heuristics of
  // the worker's first node: the roundings, and RENS or RINS. At a root with an
  // incumbent it is asked before root reduced cost and again before RENS, but
  // not if lanes take their place. A root without an incumbent doesn't ask: it
  // runs both.
  virtual bool heuristics(const View&, bool allowed) const { return allowed; }

  // Whether RENS or RINS solves a sub-MIP or only dives, once it has fixed this
  // share of the integer columns. Below 0.1 it always dives. The search would
  // decide as given: a sub-MIP starts none of its own after it has found a
  // better solution or one of its own has returned. If the sub-MIP turns out
  // infeasible, the call fixes about half as much and asks again.
  virtual bool subMip(const View&, double /*fixing_rate*/, bool allowed) const {
    return allowed;
  }

  // How many observations make a pseudocost reliable at this branching. The
  // search would take the given number. It isn't asked where the search has
  // stopped strong branching, at its budget or in a degenerate LP.
  virtual HighsInt minReliable(const View&, HighsInt num_observations) const {
    return num_observations;
  }

  // The answers within their bounds
  bool heuristicsWithinBounds(const View& view, bool allowed) const {
    return heuristics(view, allowed) && (allowed || canAddSubMip(view));
  }
  bool subMipWithinBounds(const View& view, double fixing_rate,
                          bool allowed) const {
    return subMip(view, fixing_rate, allowed) &&
           (allowed || canAddSubMip(view));
  }
  HighsInt minReliableWithinBounds(const View& view,
                                   HighsInt num_observations) const {
    return std::max(
        HighsInt{kLeastReliable},
        std::min(minReliable(view, num_observations),
                 std::max(HighsInt{kMostReliable}, num_observations)));
  }

 private:
  static bool canAddSubMip(const View& view) {
    return view.submip_level < kMaxAddedSubMipLevel;
  }
};

#endif

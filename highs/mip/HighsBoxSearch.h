/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_BOX_SEARCH_H_
#define HIGHS_BOX_SEARCH_H_

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "mip/HighsBox.h"
#include "mip/HighsNodeLp.h"
#include "mip/HighsWorkClock.h"

// What branching has cost so far, for each column of the full model: the mean
// gain of the LP objective for a unit step, and how often it was seen
struct HighsBranchingCosts {
  std::vector<double> up, down, numUp, numDown;
  double average = 0.0;
};

// Searches a box for better points: depth first, with propagation and the node
// LP kernel. It is no sub-MIP. There is no presolve and no cut loop, so that a
// box costs little more than its LPs, and the search can stop after any of them
// and go on later, in another round and on another thread.
//
// Nothing here is certified. A wrong LP result loses a box or yields a point
// that the caller has to refuse, so the caller checks every point.
class HighsBoxSearch {
 public:
  enum class Status { kPaused, kFinished, kFailed };

  explicit HighsBoxSearch(double feastol) : model_(feastol), box_(model_) {}

  // The caller writes the next box here with HighsBox::extract and calls start
  HighsBoxModel& model() { return model_; }

  // Begins with the box in model(), whose columns are `cols` in the full model.
  // Points of interest cost at most limit, the offset of the box included.
  void start(const std::vector<HighsInt>& cols,
             const HighsBranchingCosts& costs, double limit) {
    HighsLp& lp = model_.lp;
    const HighsInt n = lp.num_col_;
    if (lp.num_row_ == 0) {
      // No row can bind, but the kernel needs one
      lp.num_row_ = lp.a_matrix_.num_row_ = 1;
      lp.row_lower_.assign(1, -kHighsInf);
      lp.row_upper_.assign(1, kHighsInf);
      model_.basis.row_status.assign(1, HighsBasisStatus::kBasic);
    }
    model_.addRowwise();
    up_.resize(n);
    down_.resize(n);
    for (HighsInt c = 0; c != n; ++c) {
      up_[c] = {costs.up[cols[c]], costs.numUp[cols[c]]};
      down_[c] = {costs.down[cols[c]], costs.numDown[cols[c]]};
    }
    average_cost_ = costs.average;
    num_gains_ = 0.0;
    limit_ = limit - lp.offset_;
    levels_.clear();
    parent_ = -kHighsInf;
    solving_ = false;
    num_starts_ = num_rounds_ = 0;
    open_ = box_.reset(lp.col_lower_, lp.col_upper_, limit_);
    if (!open_) return;
    // A kernel that has solved other LPs remembers random numbers and densities
    // from them, and the search has to depend on the box alone
    kernel_.reset(new nodelp::HighsNodeLp());
    kernel_->maxSnaps = 1;
    const HighsSparseMatrix& a = lp.a_matrix_;
    // The kernel counts in int, whatever HighsInt is
    kernel_->load(n, lp.num_row_,
                  std::vector<int>(a.start_.begin(), a.start_.end()),
                  std::vector<int>(a.index_.begin(), a.index_.end()), a.value_,
                  lp.col_cost_, box_.lower(), box_.upper(), lp.row_lower_,
                  lp.row_upper_, 0.0);
    HighsWorkClock::add(HighsWorkClock::kNodeLpLoadEntry,
                        int64_t{n} + lp.num_row_ + lp.a_matrix_.numNz());
  }

  // Goes on until the box is searched, pause() returns true or the LPs fail.
  // pause() is asked before every node and every kSlice LP iterations. Where a
  // search was paused doesn't show in what it does afterwards. found(point,
  // objective) is told every better point, in the columns of the box and with
  // its offset, and returns the limit from then on.
  template <class Pause, class Found>
  Status advance(Pause&& pause, Found&& found) {
    while (open_) {
      if (pause()) return Status::kPaused;
      switch (step()) {
        case Step::kGoOn:
          break;
        case Step::kFailed:
          open_ = false;
          return Status::kFailed;
        case Step::kPoint:
          point_.assign(kernel_->ox.begin(),
                        kernel_->ox.begin() + model_.lp.num_col_);
          limit_ =
              found(point_, objective_ + model_.lp.offset_) - model_.lp.offset_;
          box_.setObjLimit(limit_);
          open_ = backtrack();
          break;
        case Step::kPruned:
          open_ = backtrack();
          break;
        case Step::kBranch:
          levels_.push_back(
              {box_.mark(), column_, value_, objective_, up_first_, false});
          open_ = enter(levels_.back()) || backtrack();
          break;
      }
    }
    return Status::kFinished;
  }

 private:
  enum class Step { kGoOn, kFailed, kPoint, kPruned, kBranch };
  struct Cost {
    double mean, count;
  };
  struct Level {
    size_t mark;
    HighsInt col;
    double value;      // of the column in the LP of the parent
    double objective;  // of the parent
    bool up;           // the child that is searched now
    bool last;         // both children have been taken
  };

  // Starts the kernel from the basis of the box, and from the slacks if there
  // is none or it was tried before
  bool startKernel() {
    const HighsInt n = model_.lp.num_col_, m = model_.lp.num_row_;
    status_.assign(n + m, 0);
    if (num_starts_++ == 0 && model_.basis.valid) {
      for (HighsInt c = 0; c != n; ++c)
        status_[c] = static_cast<uint8_t>(model_.basis.col_status[c]);
      for (HighsInt r = 0; r != m; ++r)
        status_[n + r] = static_cast<uint8_t>(model_.basis.row_status[r]);
      // A part of a larger basis can have too few or too many basic variables
      HighsInt basic = 0;
      for (const uint8_t s : status_) basic += s == 1;
      for (HighsInt r = 0; r != m && basic < m; ++r)
        if (status_[n + r] != 1) status_[n + r] = 1, ++basic;
      for (HighsInt c = n; c-- != 0 && basic > m;)
        if (status_[c] == 1) status_[c] = 0, --basic;
      if (kernel_->cold(status_.data(), box_.lower().data(),
                        box_.upper().data()))
        return true;
      status_.assign(n + m, 0);
    }
    std::fill(status_.begin() + n, status_.end(), 1);
    return kernel_->cold(status_.data(), box_.lower().data(),
                         box_.upper().data());
  }

  // At most kSlice LP iterations of the current node, and what follows from the
  // LP once it is solved
  Step step() {
    if (!solving_) {
      HighsWorkClock::add(HighsWorkClock::kBoxLpSize,
                          model_.lp.num_col_ + model_.lp.num_row_);
      num_slices_ = 0;
      solving_ = true;
      if (num_starts_ != 0)
        kernel_->setBounds(box_.lower().data(), box_.upper().data());
      else if (!startKernel())
        return Step::kFailed;
    }
    kernel_->cutoff = limit_;
    const int status = kernel_->solve(kSlice);
    if (status == nodelp::kIter && ++num_slices_ != kMaxSlices)
      return Step::kGoOn;
    if (status == nodelp::kIter || status == nodelp::kFail) {
      num_slices_ = 0;
      return num_starts_ != kMaxStarts && startKernel() ? Step::kGoOn
                                                        : Step::kFailed;
    }
    solving_ = false;
    if (status != nodelp::kOpt) {
      // The cutoff is a lower bound on what the child costs
      learn(limit_);
      num_rounds_ = 0;
      return Step::kPruned;
    }
    objective_ = 0.0;
    for (HighsInt c = 0; c != model_.lp.num_col_; ++c)
      objective_ += model_.lp.col_cost_[c] * kernel_->ox[c];
    learn(objective_);
    if (objective_ > limit_ || !tightenByReducedCost()) {
      num_rounds_ = 0;
      return Step::kPruned;
    }
    if (num_rounds_ != kMaxRounds && !pointInBounds()) {
      ++num_rounds_;
      return Step::kGoOn;
    }
    num_rounds_ = 0;
    return chooseColumn() ? Step::kBranch : Step::kPoint;
  }

  bool pointInBounds() const {
    const HighsInt n = model_.lp.num_col_;
    for (HighsInt c = 0; c != n; ++c)
      if (kernel_->ox[c] < box_.lower(c) - model_.feastol ||
          kernel_->ox[c] > box_.upper(c) + model_.feastol)
        return false;
    return true;
  }

  // A nonbasic integer column can't move further than the gap allows
  bool tightenByReducedCost() {
    const double gap = limit_ - objective_;
    for (HighsInt c = 0; c != model_.lp.num_col_; ++c) {
      if (!box_.isInteger(c) || box_.isFixed(c) ||
          kernel_->pos[c] != kernel_->Z)
        continue;
      // The kernel's output has no reduced costs of columns
      const double shift =
          kernel_->offCost() ? kernel_->c[c] - kernel_->c0[c] : 0.0;
      const double d = (kernel_->d[c] - shift) / kernel_->scol[c];
      if (std::fabs(d) < 1e-7) continue;
      const double room = std::floor(gap / std::fabs(d) + model_.feastol);
      if (room >= box_.upper(c) - box_.lower(c)) continue;
      const bool atLower = d > 0;
      if (std::fabs(kernel_->ox[c] -
                    (atLower ? box_.lower(c) : box_.upper(c))) > model_.feastol)
        continue;
      if (!(atLower ? box_.restrict(c, -kHighsInf, box_.lower(c) + room)
                    : box_.restrict(c, box_.upper(c) - room, kHighsInf)))
        return false;
    }
    return true;
  }

  // The column with the largest product of expected gains, and the side that is
  // expected to cost less. False if the LP solution is integral.
  bool chooseColumn() {
    double bestScore = -1.0;
    for (HighsInt c = 0; c != model_.lp.num_col_; ++c) {
      if (!box_.isInteger(c) || box_.isFixed(c)) continue;
      const double x = kernel_->ox[c];
      const double part = x - std::floor(x);
      if (part <= model_.feastol || part >= 1.0 - model_.feastol) continue;
      const double down = expected(down_[c]) * part;
      const double up = expected(up_[c]) * (1.0 - part);
      const double score = std::max(down, 1e-6) * std::max(up, 1e-6) *
                           (1.0 + 1e-3 * std::min(part, 1.0 - part));
      if (score > bestScore) {
        bestScore = score;
        column_ = c;
        value_ = x;
        up_first_ = std::fabs(up - down) > 0.05 * std::max(up, down)
                        ? up < down
                        : part > 0.5;
      }
    }
    return bestScore >= 0.0;
  }

  double expected(const Cost& cost) const {
    // The average of all columns counts as one observation
    return (cost.mean * cost.count + average_cost_) / (cost.count + 1.0);
  }

  // The LP of a child that was just entered costs this much, or more
  void learn(double objective) {
    if (parent_ == -kHighsInf || levels_.empty()) return;
    const Level& level = levels_.back();
    const double part = level.value - std::floor(level.value);
    const double distance = level.up ? 1.0 - part : part;
    const double gain = std::max(0.0, objective - level.objective) / distance;
    Cost& cost = (level.up ? up_ : down_)[level.col];
    cost.count += 1.0;
    cost.mean += (gain - cost.mean) / cost.count;
    num_gains_ += 1.0;
    average_cost_ += (gain - average_cost_) / std::min(num_gains_ + 100.0, 1e4);
    parent_ = -kHighsInf;
  }

  bool enter(Level& level) {
    parent_ = level.objective;
    return level.up
               ? box_.restrict(level.col, std::ceil(level.value), kHighsInf)
               : box_.restrict(level.col, -kHighsInf, std::floor(level.value));
  }

  // Goes to the next child that is open. False if there is none.
  bool backtrack() {
    while (!levels_.empty()) {
      Level& level = levels_.back();
      box_.undo(level.mark);
      if (level.last || level.objective > limit_) {
        levels_.pop_back();
        continue;
      }
      level.up = !level.up;
      level.last = true;
      if (enter(level)) return true;
    }
    return false;
  }

  static constexpr int kSlice = 100;     // LP iterations
  static constexpr int kMaxSlices = 50;  // of one LP before a new start
  static constexpr int kMaxStarts = 20;  // of the kernel for one box
  static constexpr int kMaxRounds = 5;   // of reduced cost fixing at a node

  HighsBoxModel model_;
  HighsBox box_;
  std::unique_ptr<nodelp::HighsNodeLp> kernel_;
  std::vector<uint8_t> status_;
  std::vector<Cost> up_, down_;
  double average_cost_ = 0.0, num_gains_ = 0.0;
  std::vector<Level> levels_;
  std::vector<double> point_;
  bool open_ = false, solving_ = false;
  int num_starts_ = 0, num_slices_ = 0, num_rounds_ = 0;
  double limit_ = kHighsInf, objective_ = 0.0, parent_ = -kHighsInf;
  HighsInt column_ = -1;
  double value_ = 0.0;
  bool up_first_ = false;
};

#endif

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_LANE_H_
#define HIGHS_LANE_H_

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "mip/HighsBox.h"
#include "mip/HighsBoxSearch.h"
#include "mip/HighsWorkClock.h"
#include "util/HighsRandom.h"

// Searches boxes around the best known point, one after another. What it does
// follows from what begin() gets and from its own work alone, never from time
// or from when it is paused, so points can be judged by the clock at which they
// were found.
class HighsLane {
 public:
  struct Inputs {
    std::vector<double> point;         // the best known one
    double limit;                      // what better ones cost at most
    std::vector<double> lower, upper;  // bounds that hold for all of them
    HighsBranchingCosts costs;
    std::vector<std::vector<double>> lp_points;  // of the relaxation
  };

  // Which columns a box leaves free: any, some that are close to each other in
  // the graph of rows and columns, first those that differ between the point
  // and one of the relaxation, or first those that are fractional in one of the
  // relaxation. A box of the last kind fixes the others where the relaxation
  // has them, not at the point, which can be far from every better one.
  enum Kind { kRandom, kBall, kDifferent, kFractional, kNumKinds };

  // The share of the integer columns that boxes of a kind leave free, and
  // whether one was too large to be searched
  struct Sizes {
    double share[kNumKinds] = {0.15, 0.15, 0.15, 0.15};
    bool stopped[kNumKinds] = {false, false, false, false};
  };

  // A box may take as much work as boxCap, in picoseconds
  HighsLane(const HighsBoxModel& model, int64_t boxCap)
      : model_(model),
        box_(model),
        search_(model.feastol),
        box_cap_(boxCap),
        col_mark_(model.lp.num_col_, 0),
        col_visit_(model.lp.num_col_, 0),
        row_visit_(model.lp.num_row_, 0) {}

  // Turns to other inputs. Nothing of what the lane did before matters then.
  void begin(std::shared_ptr<const Inputs> inputs, HighsUInt seed,
             const Sizes& sizes) {
    inputs_ = std::move(inputs);
    sizes_ = sizes;
    random_.initialise(seed);
    point_ = inputs_->point;
    limit_ = inputs_->limit;
    drawing_ = searching_ = gained_ = false;
    num_quiet_ = 0;
    collectFree(box_.reset(inputs_->lower, inputs_->upper, limit_));
  }

  // Whether nothing is left to do
  bool done() const { return done_; }

  const Sizes& sizes() const { return sizes_; }

  // Works until pause() returns true or nothing is left to do. found(point,
  // objective) is told of every better point and returns the new limit, or
  // anything above the objective if it refuses the point. boxEnd() is called
  // after every box.
  template <class Pause, class Found, class BoxEnd>
  void run(Pause&& pause, Found&& found, BoxEnd&& boxEnd) {
    while (!done_) {
      if (!searching_) {
        if (!drawing_) {
          if (pause()) return;
          chooseColumns();
          drawing_ = true;
        }
        if (!fixColumns(pause)) return;
        drawing_ = false;
        box_.settle();
        box_.extract(search_.model().lp, search_.model().basis, cols_);
        if (cols_.empty()) {
          // Propagation has fixed all columns: the box is one point
          box_.complete(cols_, std::vector<double>(), full_);
          offer(objective(full_), found);
          endBox(true);
          boxEnd();
          continue;
        }
        search_.start(cols_, inputs_->costs, limit_);
        searching_ = true;
        paused_at_ = HighsWorkClock::read();
        box_end_ = paused_at_ + box_cap_;
      }
      // The clock of the thread may be another one after a pause
      box_end_ += HighsWorkClock::read() - paused_at_;
      bool capped = false;
      const HighsBoxSearch::Status status = search_.advance(
          [&]() {
            capped = HighsWorkClock::read() >= box_end_;
            return capped || pause();
          },
          [&](const std::vector<double>& part, double obj) {
            box_.complete(cols_, part, full_);
            offer(obj, found);
            return limit_;
          });
      if (status == HighsBoxSearch::Status::kPaused && !capped) {
        paused_at_ = HighsWorkClock::read();
        return;
      }
      searching_ = false;
      endBox(status == HighsBoxSearch::Status::kFinished);
      boxEnd();
    }
  }

 private:
  static constexpr double kGrow = 1.25;       // while all boxes are searched
  static constexpr double kGrowLater = 1.05;  // after one that was too large
  static constexpr double kShrink = 0.8;
  static constexpr double kMinShare = 0.02, kMaxShare = 0.9;
  static constexpr int kMaxQuiet = 100;  // boxes without a better point

  void collectFree(bool open) {
    free_.clear();
    for (HighsInt c = 0; c != model_.lp.num_col_; ++c)
      if (box_.isInteger(c) && !box_.isFixed(c)) free_.push_back(c);
    done_ = !open || free_.empty();
  }

  double objective(const std::vector<double>& x) const {
    double sum = 0.0;
    for (HighsInt c = 0; c != model_.lp.num_col_; ++c)
      sum += model_.lp.col_cost_[c] * x[c];
    return sum;
  }

  template <class Found>
  void offer(double obj, Found&& found) {
    if (obj > limit_) return;
    for (HighsInt c = 0; c != model_.lp.num_col_; ++c)
      if (box_.isInteger(c)) full_[c] = std::round(full_[c]);
    const double limit = found(full_, obj);
    if (limit > obj) return;
    limit_ = limit;
    point_ = full_;
    gained_ = true;
  }

  void endBox(bool finished) {
    if (gained_) {
      gained_ = false;
      num_quiet_ = 0;
      collectFree(box_.lowerObjLimit(limit_));
      return;
    }
    if (++num_quiet_ >= kMaxQuiet) done_ = true;
    double& share = sizes_.share[kind_];
    bool& stopped = sizes_.stopped[kind_];
    if (!finished) stopped = true;
    share *= !finished ? kShrink : stopped ? kGrowLater : kGrow;
    share = std::min(double{kMaxShare}, std::max(double{kMinShare}, share));
  }

  // Begins the next box: how many columns it leaves free, and which of them are
  // fixed last
  void chooseColumns() {
    const std::vector<std::vector<double>>& points = inputs_->lp_points;
    kind_ = static_cast<Kind>(
        random_.integer(points.empty() ? kDifferent : kNumKinds));
    box_.clear();
    box_.setObjLimit(limit_);
    const HighsInt size = static_cast<HighsInt>(free_.size());
    num_wanted_ = std::max<HighsInt>(
        1, static_cast<HighsInt>(sizes_.share[kind_] * size));
    order_ = free_;
    next_ = 0;
    num_first_ = size;
    center_ = &point_;
    if (kind_ != kRandom) {
      ++mark_;
      if (kind_ == kBall)
        markBall(num_wanted_);
      else
        markByRelaxation(
            points[random_.integer(static_cast<HighsInt>(points.size()))]);
      num_first_ = static_cast<HighsInt>(
          std::partition(order_.begin(), order_.end(),
                         [&](HighsInt c) { return col_mark_[c] != mark_; }) -
          order_.begin());
    }
    HighsWorkClock::add(HighsWorkClock::kBoxEntry, size / 2);
  }

  // Fixes columns at the center until few enough are free: those that come
  // first in random order, then the others. pause() is asked every millisecond
  // of work. Returns false if it wants to stop; the next call goes on from there.
  template <class Pause>
  bool fixColumns(Pause&& pause) {
    const HighsInt size = static_cast<HighsInt>(order_.size());
    int64_t ask = HighsWorkClock::read() + 1000000000;
    for (; next_ != size && box_.numFree() > num_wanted_; ++next_) {
      if (HighsWorkClock::read() >= ask) {
        if (pause()) return false;
        ask = HighsWorkClock::read() + 1000000000;
      }
      const HighsInt end = next_ < num_first_ ? num_first_ : size;
      std::swap(order_[next_], order_[next_ + random_.integer(end - next_)]);
      const HighsInt c = order_[next_];
      if (!box_.isFixed(c)) box_.fix(c, std::round((*center_)[c]));
    }
    return true;
  }

  // Marks the columns that a point of the relaxation wants to leave free, and
  // makes it the center of the box if they are its fractional ones
  void markByRelaxation(const std::vector<double>& relaxed) {
    const bool fractional = kind_ == kFractional;
    if (fractional) center_ = &relaxed;
    for (HighsInt c : free_) {
      const double value = fractional ? std::round(relaxed[c]) : point_[c];
      if (std::fabs(relaxed[c] - value) > (fractional ? model_.feastol : 0.1))
        col_mark_[c] = mark_;
    }
  }

  // Marks integer columns that are close to a random one in the graph of rows
  // and columns, nearest first, until there are enough. Dense rows connect
  // nothing.
  void markBall(HighsInt numWanted) {
    ++visit_;
    const HighsInt dense = std::max<HighsInt>(20, model_.lp.num_col_ / 5);
    queue_.clear();
    int64_t work = 0;
    HighsInt numFound = 0;
    for (size_t q = 0; numFound != numWanted; ++q) {
      if (q == queue_.size()) {
        // Another component
        HighsInt tries = 0, c;
        do {
          c = free_[random_.integer(static_cast<HighsInt>(free_.size()))];
        } while (col_visit_[c] == visit_ && ++tries != 50);
        if (col_visit_[c] == visit_) break;
        col_visit_[c] = visit_;
        queue_.push_back(c);
      }
      const HighsInt c = queue_[q];
      if (box_.isInteger(c) && !box_.isFixed(c)) {
        col_mark_[c] = mark_;
        ++numFound;
      }
      const size_t first = queue_.size();
      const HighsSparseMatrix& a = model_.lp.a_matrix_;
      for (HighsInt p = a.start_[c]; p != a.start_[c + 1]; ++p) {
        const HighsInt r = a.index_[p];
        const HighsInt start = model_.ARstart[r], end = model_.ARstart[r + 1];
        if (row_visit_[r] == visit_ || end - start > dense) continue;
        row_visit_[r] = visit_;
        work += end - start;
        for (HighsInt e = start; e != end; ++e) {
          const HighsInt k = model_.ARindex[e];
          if (col_visit_[k] == visit_) continue;
          col_visit_[k] = visit_;
          queue_.push_back(k);
        }
      }
      random_.shuffle(queue_.data() + first,
                      static_cast<HighsInt>(queue_.size() - first));
    }
    HighsWorkClock::add(HighsWorkClock::kBallEntry, work);
  }

  const HighsBoxModel& model_;
  HighsBox box_;
  HighsBoxSearch search_;
  const int64_t box_cap_;
  std::shared_ptr<const Inputs> inputs_;
  Sizes sizes_;
  HighsRandom random_;
  std::vector<double> point_, full_;  // the best one, and one of the full model
  // The point at whose values the box that is drawn fixes columns
  const std::vector<double>* center_ = nullptr;
  double limit_ = kHighsInf;
  bool done_ = true, drawing_ = false, searching_ = false, gained_ = false;
  Kind kind_ = kRandom;
  // The box that is drawn: columns it may leave free, columns that are fixed
  // first, and the next one in the order
  HighsInt num_wanted_ = 0, num_first_ = 0, next_ = 0;
  int num_quiet_ = 0;
  int64_t box_end_ = 0, paused_at_ = 0;
  // Free integer columns, the order in which a box fixes them, the columns that
  // stay free in it, and those met while a ball grows
  std::vector<HighsInt> free_, order_, cols_, queue_;
  // Stamps, so that nothing has to be cleared
  std::vector<int64_t> col_mark_, col_visit_, row_visit_;
  int64_t mark_ = 0, visit_ = 0;
};

#endif

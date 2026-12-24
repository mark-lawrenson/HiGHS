/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_LANES_H_
#define HIGHS_LANES_H_

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "mip/HighsLane.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsMipWorker.h"
#include "mip/HighsPseudocost.h"
#include "mip/HighsRoundEnd.h"
#include "mip/HighsWorkClock.h"
#include "parallel/HighsParallel.h"

// What the threads of a parallel round do while they have no worker: each has a
// lane, which searches small boxes around the incumbent. The cut rounds of the
// root have lanes too, on the threads that it leaves idle.
//
// Counted work alone decides which points count. A lane has a clock that runs
// on its own work. A round offers it the time from the finish of its worker, or
// from the start if it has none, to the finish of the longest one. The offers
// add up to the lane's due, and a point counts once the due has passed the
// clock at which it was found. So a lane has to come as far as its due before
// the round can end. It runs a little ahead, which makes it rare that anyone
// waits for it, and rests when it is further ahead than that.
//
// Some windows are too short to offer a lane anything. In a small model all of
// them can be, and waking the threads each time would take longer than its own
// work does. So lanes stay closed while windows are that short on average.
//
// When the best known point is better than the best one of a lane that counts,
// the lane goes back to its due and begins again there. What it did beyond its
// due is dropped.
//
// During a round a lane reads the presolved model and what the main thread
// copied before it. It writes nothing but its own data; only the first lane
// also makes the copy of the model that all of them read.
class HighsLanes {
 public:
  HighsLanes(HighsMipSolver& mipsolver, HighsInt numLanes)
      : mipsolver_(mipsolver),
        mipdata_(*mipsolver.mipdata_),
        lanes_(numLanes),
        lp_points_(numLanes),
        root_began_(HighsWorkClock::read()) {}

  // Before a round, on the main thread. Returns whether a window of average
  // length offers lanes work, and any of those from first to end - 1, which can
  // run in it, has something to do.
  bool open(HighsInt first, HighsInt end, double share = kShareOfRound) {
    share_ = share;
    // What the root did before its first window counts as one
    if (num_windows_ == 0) count(HighsWorkClock::read() - root_began_);
    if (offer(work_in_windows_ / num_windows_) == 0 || !turn()) return false;
    bool awake = false;
    for (Lane& lane : lanes_) lane.start = -1;
    for (HighsInt i = first; i != end; ++i) {
      const Lane& lane = lanes_[i];
      // A lane that has nothing left to do can have found that out ahead of its
      // due, in some runs only. So it is asleep once its due has come as far.
      awake |= lane.begin || !lane.search->done() || lane.clock > lane.due;
    }
    return awake;
  }

  // The LP point of a worker at its first node in the round, or of the root
  // before one of its cut rounds
  void notePoint(HighsInt i, const std::vector<double>& point) {
    // An LP that was solved again without success can have lost its point
    if (static_cast<HighsInt>(point.size()) >= mipsolver_.numCol())
      lp_points_[i].assign(point.begin(), point.begin() + mipsolver_.numCol());
  }

  // Runs a lane on this thread, whose worker, if it had one, has finished. It
  // returns once the round is over and the lane has reached its due, or when it
  // has nothing left to do.
  void run(HighsInt i, HighsRoundEnd& roundEnd) {
    Lane& lane = lanes_[i];
    lane.start = roundEnd.finishOf(i);
    if (!lane.begin && lane.search->done()) return;
    HighsWorkClock::Scope scope(true);
    {
      // The first lane makes the model. With std::call_once the others would
      // wait for ever if it ran out of memory: glibc has that fault before 2.34
      std::lock_guard<std::mutex> lock(model_mutex_);
      if (!model_) {
        HighsWorkClock::Scope apart;  // no lane is charged for it
        HighsLp lp = *mipsolver_.model_;
        lp.offset_ = 0.0;
        model_.reset(new HighsBoxModel(std::move(lp), mipdata_.firstrootbasis,
                                       mipdata_.feastol));
      }
    }
    if (!lane.search)
      lane.search.reset(new HighsLane(*model_, kSmallestCap << (i % 4)));
    const int64_t before = lane.clock;
    if (lane.begin) {
      lane.begin = false;
      const HighsUInt seed = mipsolver_.options_mip_->random_seed;
      lane.search->begin(inputs_, seed + HighsUInt{1009} * num_inputs_ + i,
                         lane.sizes);
    }
    const auto clock = [&]() { return before + HighsWorkClock::read(); };
    // How far the lane has to come if the longest worker finishes at this clock
    const auto target = [&](int64_t longest) {
      return lane.due + offer(longest - lane.start);
    };
    HighsSplitDeque* deque = HighsTaskExecutor::getThisWorkerDeque();
    Forecast forecast(roundEnd);
    lane.search->run(
        [&]() -> bool {
          const int64_t longest = roundEnd.longest();
          if (longest >= 0) return clock() >= target(longest) || searchEnds();
          const int64_t now = clock();
          // An idle thread takes tasks that workers have spawned
          HighsWorkClock::Scope apart;
          deque->yield();
          if (now >= target(forecast.longest()) + kLead)
            while (roundEnd.longest() < 0 &&
                   now >= target(forecast.longest())) {
              roundEnd.rest(std::chrono::milliseconds(1));
              deque->yield();
            }
          return false;
        },
        [&](const std::vector<double>& point, double objective) -> double {
          if (!mipdata_.checkSolution(point)) return kHighsInf;
          lane.points.push_back({clock(), objective, point});
          return limitFor(objective);
        },
        [&]() { lane.box_ends.push_back({clock(), lane.search->sizes()}); });
    lane.clock = clock();
  }

  // After every window, with lanes or without: the clock at which its longest
  // worker finished
  void count(int64_t longest) {
    work_in_windows_ += longest;
    ++num_windows_;
  }

  // After a round whose longest worker finished at this clock, on the main
  // thread. The best point that counts and that the original model accepts
  // becomes the incumbent.
  void close(int64_t longest) {
    std::vector<const Point*> found;
    for (Lane& lane : lanes_) {
      if (lane.start >= 0) lane.due += offer(longest - lane.start);
      size_t k = 0;
      while (k != lane.box_ends.size() && lane.box_ends[k].clock <= lane.due)
        ++k;
      if (k != 0) {
        lane.sizes = lane.box_ends[k - 1].sizes;
        lane.box_ends.erase(lane.box_ends.begin(), lane.box_ends.begin() + k);
      }
      k = 0;
      while (k != lane.points.size() && lane.points[k].clock <= lane.due) ++k;
      if (k == 0) continue;
      lane.best = std::move(lane.points[k - 1]);
      lane.points.erase(lane.points.begin(), lane.points.begin() + k);
      found.push_back(&lane.best);
    }
    std::stable_sort(found.begin(), found.end(),
                     [](const Point* a, const Point* b) {
                       return a->objective < b->objective;
                     });
    for (const Point* point : found) {
      if (!gains(point->objective)) return;
      // Checked first, because trySolution would solve LPs to repair the point
      const std::pair<bool, double> checked =
          mipdata_.workers[0].transformNewIntegerFeasibleSolution(point->x);
      if (!checked.first || !gains(checked.second)) continue;
      mipdata_.trySolution(point->x, kSolutionSourceSubMip);
      return;
    }
  }

  // Does work() on the main thread, outside of the rounds of the tree search,
  // with lanes on `num` other threads, if there are any, which have to be free.
  // Returns whether they have brought a better incumbent.
  bool beside(HighsInt num, const std::function<void()>& work) {
    if (!open(1, 1 + std::max(HighsInt{0}, num), kShareOfRoot)) {
      const int64_t before = HighsWorkClock::read();
      work();
      count(HighsWorkClock::read() - before);
      return false;
    }
    HighsRoundEnd roundEnd(1, 1, 1 + num);
    highs::parallel::TaskGroup tg;
    for (HighsInt i = 1; i <= num; ++i)
      tg.spawn([this, i, &roundEnd]() {
        roundEnd.start();
        run(i, roundEnd);
      });
    {
      HighsRoundEnd::Participation participation(roundEnd, 0);
      work();
    }
    tg.taskWait();
    count(roundEnd.longest());
    mipdata_.telemetry.addToPath(roundEnd.longest());
    const double old = mipdata_.upper_bound;
    close(roundEnd.longest());
    return mipdata_.upper_bound < old;
  }

 private:
  // The work that a box may take, in picoseconds: this in the first lane, and
  // twice, four and eight times as much in the next ones, since some models
  // need small boxes and others large ones
  static constexpr int64_t kSmallestCap = 5000000000;

  // A lane that is this far ahead of what the round can hold it to so far rests
  // until it no longer is, and leaves the cache and the processor's power to
  // the workers. When a lane works depends on time, but never what it does.
  static constexpr int64_t kLead = 10000000000;

  // The share of a window that a lane is held to. Work is not counted equally
  // well everywhere: for the same counted work a lane can take 1.4 times as
  // long as the longest worker of a round, and 2.3 times as long as the main
  // thread at the root. With these shares it still arrives in time.
  static constexpr double kShareOfRound = 0.5;
  static constexpr double kShareOfRoot = 0.35;

  struct Point {
    int64_t clock = 0;  // of the lane when it was found
    double objective = kHighsInf;
    std::vector<double> x;
    Point() = default;
    Point(int64_t clock, double objective, const std::vector<double>& x)
        : clock(clock), objective(objective), x(x) {}
  };
  struct BoxEnd {
    int64_t clock;
    HighsLane::Sizes sizes;
  };
  struct Lane {
    std::unique_ptr<HighsLane> search;
    bool begin = false;         // with the inputs, before anything else
    int64_t clock = 0;          // how far the lane has come
    int64_t due = 0;            // how far it counts
    int64_t start = -1;         // in the current round, or -1
    Point best;                 // of those that count, or where it began
    HighsLane::Sizes sizes;     // after the last box that counts
    std::vector<Point> points;  // beyond the due, or not looked at yet
    std::vector<BoxEnd> box_ends;
  };

  // Where the longest worker would finish if the round ended now, or later: as
  // far as the workers have published, and as much as they can have done since
  class Forecast {
   public:
    explicit Forecast(const HighsRoundEnd& roundEnd) : roundEnd_(roundEnd) {}

    int64_t longest() {
      const int64_t published = roundEnd_.furthest();
      const auto now = std::chrono::steady_clock::now();
      if (published != published_) since_ = now;
      published_ = published;
      const int64_t nanoseconds =
          std::chrono::duration_cast<std::chrono::nanoseconds>(now - since_)
              .count();
      // No machine is expected to do more than four counted seconds in one
      return published + 4000 * nanoseconds;
    }

   private:
    const HighsRoundEnd& roundEnd_;
    int64_t published_ = -1;
    std::chrono::steady_clock::time_point since_;
  };

  // How much further a lane is held to after a window of counted time
  int64_t offer(int64_t window) const {
    return std::max(int64_t{0}, static_cast<int64_t>(share_ * window - 2e8));
  }

  bool searchEnds() const {
    return mipdata_.worker_clock_stop.load(std::memory_order_relaxed) !=
           std::numeric_limits<int64_t>::max();
  }

  // A smaller gain than this can be one within the tolerances
  static double leastGain(double objective) {
    return 1e-5 * std::max(1.0, std::fabs(objective));
  }
  double limitFor(double objective) const {
    return std::min(mipdata_.computeNewUpperLimit(objective, 0.0, 0.0),
                    objective - leastGain(objective));
  }
  bool gains(double objective) const {
    const double known = mipdata_.upper_bound;
    return known == kHighsInf || objective <= known - 0.99 * leastGain(known);
  }

  // Turns the lanes whose best point is worse than the incumbent to it. False
  // if there is none.
  bool turn() {
    if (mipdata_.incumbent.empty() || mipdata_.upper_limit == kHighsInf)
      return false;
    double objective = 0.0;
    for (HighsInt c = 0; c != mipsolver_.numCol(); ++c)
      objective += mipsolver_.colCost(c) * mipdata_.incumbent[c];
    const double tol = 1e-9 * std::max(1.0, std::fabs(objective));
    bool copied = false;
    for (Lane& lane : lanes_) {
      if (lane.best.objective <= objective + tol) continue;
      if (!copied) copyInputs(objective);
      copied = true;
      lane.begin = true;
      lane.clock = lane.due;
      lane.best.objective = objective;
      lane.points.clear();
      lane.box_ends.clear();
    }
    return true;
  }

  void copyInputs(double objective) {
    std::shared_ptr<HighsLane::Inputs> in =
        std::make_shared<HighsLane::Inputs>();
    in->point = mipdata_.incumbent;
    in->limit = std::min(mipdata_.upper_limit, limitFor(objective));
    in->lower = mipdata_.getDomain().col_lower_;
    in->upper = mipdata_.getDomain().col_upper_;
    const HighsPseudocostInitialization costs(mipdata_.getPseudoCost(), 1);
    in->costs.up = costs.pseudocostup;
    in->costs.down = costs.pseudocostdown;
    in->costs.numUp.assign(costs.nsamplesup.begin(), costs.nsamplesup.end());
    in->costs.numDown.assign(costs.nsamplesdown.begin(),
                             costs.nsamplesdown.end());
    in->costs.average = costs.cost_total;
    for (const std::vector<double>& p : lp_points_)
      if (!p.empty()) in->lp_points.push_back(p);
    inputs_ = in;
    ++num_inputs_;
  }

  HighsMipSolver& mipsolver_;
  HighsMipSolverData& mipdata_;
  std::vector<Lane> lanes_;
  std::vector<std::vector<double>> lp_points_;  // the last one of each worker
  // What lanes begin with
  std::shared_ptr<const HighsLane::Inputs> inputs_;
  HighsInt num_inputs_ = 0;
  double share_ = 0.0;  // in the current round
  // Counted work: of the main thread when the root began, and of all windows
  // so far
  const int64_t root_began_;
  int64_t work_in_windows_ = 0;
  int64_t num_windows_ = 0;
  std::mutex model_mutex_;  // while the first lane makes the model
  std::unique_ptr<HighsBoxModel> model_;
};

#endif

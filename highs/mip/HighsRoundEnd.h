/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_ROUND_END_H_
#define HIGHS_ROUND_END_H_

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>

#include "mip/HighsWorkClock.h"
#include "parallel/HighsSchedulerConstants.h"
#include "util/HighsInt.h"

// Decides when the workers of a deterministic parallel round stop, from their
// work clocks alone, so that the decisions do not depend on timing.
//
// A worker's clock only grows. Events are ordered by (clock, worker). A worker
// that asks about a stamp is told whether numToEnd others finished before it.
// If their published clocks leave that open, it sleeps until they settle it.
// A stamp is never past the clock of the worker that asks, so the unfinished
// worker that is first in the order always gets its answer at once. So some
// worker can always run and no round hangs, provided that each worker has a
// thread of its own, which start() ensures. A task without a worker takes part
// in start() alone.
class HighsRoundEnd {
 public:
  HighsRoundEnd(HighsInt numWorkers, HighsInt numToEnd, HighsInt numTasks)
      : numWorkers_(numWorkers),
        numToEnd_(numToEnd),
        numTasks_(numTasks),
        slots_(new Slot[numWorkers]) {}

  // Every task of the round calls this first. It returns once all of them have,
  // so no thread can take a second one: at a sync inside its own worker it
  // would otherwise run another one on top, which could then wait for the clock
  // of the worker underneath. Since all wait for all, nothing may throw between
  // the first spawn and this call. A spawn doesn't: the deque holds the task,
  // and nothing is allocated.
  void start() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (++numStarted_ == numTasks_)
      changed_.notify_all();
    else
      changed_.wait(lock, [&] { return numStarted_ == numTasks_; });
  }

  // A worker's part in a round, on the thread that runs the worker. The work
  // clock starts at zero, and the finish is reported however the worker ends,
  // as others may wait for it.
  class Participation {
   public:
    Participation(HighsRoundEnd& roundEnd, HighsInt worker)
        : roundEnd_(roundEnd), worker_(worker) {
      current() = this;
      roundEnd_.start();
    }
    ~Participation() {
      current() = nullptr;
      roundEnd_.finish(worker_, HighsWorkClock::read());
    }
    Participation(const Participation&) = delete;
    Participation& operator=(const Participation&) = delete;

   private:
    friend class HighsRoundEnd;
    HighsWorkClock::Scope clock_;
    HighsRoundEnd& roundEnd_;
    const HighsInt worker_;
  };

  // Lets others see how far the worker on this thread has come, from any depth
  // of its search. Nothing happens on a thread that has no part in a round.
  static void publishWorkClock() {
    if (const Participation* part = current())
      part->roundEnd_.publish(part->worker_, HighsWorkClock::read());
  }

  // Publishes that the worker's clock has reached the given value
  void publish(HighsInt worker, int64_t clock) {
    slots_[worker].clock.store(clock);
    wakeSleepers();
  }

  // Publishes that the worker has finished at the given clock
  void finish(HighsInt worker, int64_t clock) {
    slots_[worker].finish.store(clock);
    wakeSleepers();
    if (longest() < 0) return;
    // As in wakeSleepers, for those in rest()
    { std::lock_guard<std::mutex> lock(mutex_); }
    over_.notify_all();
  }

  // The clock at which a worker finished, once it has, and 0 for a task
  // without a worker
  int64_t finishOf(HighsInt task) const {
    return task < numWorkers_ ? slots_[task].finish.load() : 0;
  }

  // The clock at which the longest worker finished, or -1 before all have
  int64_t longest() const {
    int64_t longest = 0;
    for (HighsInt i = 0; i < numWorkers_; ++i) {
      const int64_t finish = slots_[i].finish.load();
      if (finish < 0) return -1;
      longest = std::max(longest, finish);
    }
    return longest;
  }

  // The furthest clock that a worker has published
  int64_t furthest() const {
    int64_t furthest = 0;
    for (HighsInt i = 0; i < numWorkers_; ++i)
      furthest =
          std::max({furthest, slots_[i].clock.load(), slots_[i].finish.load()});
    return furthest;
  }

  // Sleeps until all workers have finished, but not for longer than this
  void rest(std::chrono::milliseconds time) {
    std::unique_lock<std::mutex> lock(mutex_);
    over_.wait_for(lock, time, [&] { return longest() >= 0; });
  }

  // Whether numToEnd other workers finished before (stamp, worker). The stamp
  // must not exceed the clock that the worker has published.
  bool endedBefore(HighsInt worker, int64_t stamp) {
    Answer answer = query(worker, stamp);
    if (answer == Answer::kOpen) {
      std::unique_lock<std::mutex> lock(mutex_);
      // Pairs with wakeSleepers: either the publisher sees this sleeper, or
      // the query below sees what was published
      ++numSleepers_;
      changed_.wait(lock, [&] {
        answer = query(worker, stamp);
        return answer != Answer::kOpen;
      });
      --numSleepers_;
    }
    return answer == Answer::kYes;
  }

 private:
  enum class Answer { kNo, kYes, kOpen };

  static Participation*& current() {
    static thread_local Participation* current = nullptr;
    return current;
  }

  // Padded so that no two workers' clocks share a cache line
  struct Slot {
    std::atomic<int64_t> clock{0};
    std::atomic<int64_t> finish{-1};
    char padding[HighsSchedulerConstants::kCacheLineSize -
                 2 * sizeof(std::atomic<int64_t>)];
  };

  Answer query(HighsInt worker, int64_t stamp) const {
    HighsInt numFinished = 0;
    HighsInt numOpen = 0;
    for (HighsInt i = 0; i < numWorkers_; ++i) {
      if (i == worker) continue;
      const auto before = [&](int64_t clock) {
        return clock < stamp || (clock == stamp && i < worker);
      };
      // Read the clock first: a worker that finishes in between is then seen
      // as finished, not as past the stamp
      const int64_t clock = slots_[i].clock.load();
      const int64_t finish = slots_[i].finish.load();
      if (finish >= 0)
        numFinished += before(finish);
      else
        numOpen += before(clock);
    }
    if (numFinished >= numToEnd_) return Answer::kYes;
    return numFinished + numOpen < numToEnd_ ? Answer::kNo : Answer::kOpen;
  }

  void wakeSleepers() {
    if (numSleepers_.load() == 0) return;
    // Taking the mutex keeps the notification from falling between a
    // sleeper's query and its wait
    { std::lock_guard<std::mutex> lock(mutex_); }
    changed_.notify_all();
  }

  const HighsInt numWorkers_;
  const HighsInt numToEnd_;
  const HighsInt numTasks_;
  std::unique_ptr<Slot[]> slots_;
  std::mutex mutex_;
  std::condition_variable changed_, over_;
  HighsInt numStarted_ = 0;
  std::atomic<HighsInt> numSleepers_{0};
};

#endif

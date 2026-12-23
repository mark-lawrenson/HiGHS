/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_WORK_CLOCK_H_
#define HIGHS_WORK_CLOCK_H_

#include <cstdint>

// A clock that runs on counted work, so that two runs of one search read the
// same. Each thread has its own. It counts where the MIP search spends most of
// its time, and follows seconds more closely than LP iterations, whose cost
// differs several times between the workers of a parallel round.
//
// Work belongs to the worker that uses its result. Nothing that is counted may
// run in a task that another thread can take, unless that task hands the work
// it read back with its result and the worker adds it when it takes the result.
class HighsWorkClock {
  struct Clock {
    int64_t work;
    bool lane;
  };

 public:
  enum Cost {
    kNodeLpIteration,    // iteration of the node LP kernel
    kNodeLpDenseEntry,   // factor entry met in a solve over all of them
    kNodeLpSparseEntry,  // nonzero of a sparse solve or pivotal row
    kNodeLpUpdateEntry,  // entry of the updates since the last factor
    kNodeLpFactorRow,    // row of a basis that is factorised
    kNodeLpLoadEntry,    // nonzero, column or row loaded into the kernel
    kLpEntry,            // nonzero, column or row of an LP that is solved
    kSimplexRow,         // row, for each iteration outside the kernel
    kSeparationEntry,    // LP nonzero, for each round of separation
    kPropagatedEntry,    // nonzero of a propagated row or cut
    kBoundChangeEntry,   // nonzero of a column whose bound changes
    kConflict,           // conflict that is propagated
    kExplanation,        // bound change that conflict analysis explains
    kBoxEntry,           // nonzero of a row that a box propagates
    kBoxLpSize,          // column or row, for each LP of a box
    kBallEntry,          // nonzero met while a box is chosen
    kNumCosts
  };

  static void add(Cost cost, int64_t count) {
    Clock& c = clock();
    c.work += picoseconds(c.lane, cost) * count;
  }

  // The work of this thread in picoseconds
  static int64_t read() { return clock().work; }

  // The clock starts at zero for a worker of a parallel round. A thread that
  // waits inside a worker may start another one on top of it, so the clock is
  // set back afterwards.
  class Scope {
   public:
    explicit Scope(bool lane = false) : outer_(clock()) {
      clock().work = 0;
      clock().lane = lane;
    }
    ~Scope() { clock() = outer_; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

   private:
    const Clock outer_;
  };

 private:
  static Clock& clock() {
    static thread_local Clock clock = {0, false};
    return clock;
  }

  // Picoseconds a unit. The first column was fitted once to times of the
  // parallel search on 17 models, the second to times of lanes, whose LPs are
  // small enough to stay in the cache. They are the same for every model and
  // machine: a poor fit makes threads wait longer for each other, but the
  // search stays repeatable.
  static int64_t picoseconds(bool lane, Cost cost) {
    static const int64_t table[kNumCosts][2] = {
        {4367210, 2600000},  // kNodeLpIteration
        {3770, 1000},        // kNodeLpDenseEntry
        {3770, 7000},        // kNodeLpSparseEntry
        {990, 780},          // kNodeLpUpdateEntry
        {224840, 251000},    // kNodeLpFactorRow
        {115700, 3000},      // kNodeLpLoadEntry
        {9890, 0},           // kLpEntry
        {102400, 0},         // kSimplexRow
        {905870, 0},         // kSeparationEntry
        {62730, 0},          // kPropagatedEntry
        {90800, 0},          // kBoundChangeEntry
        {88620, 0},          // kConflict
        {2235430, 0},        // kExplanation
        {0, 6500},           // kBoxEntry
        {0, 3300},           // kBoxLpSize
        {0, 46000},          // kBallEntry
    };
    return table[cost][lane];
  }
};

#endif

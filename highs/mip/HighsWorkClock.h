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
 public:
  // Picoseconds a unit, fitted once to times of the parallel search on 17
  // models. They are the same for every model and machine: a poor fit makes
  // workers wait longer for each other, but the search stays repeatable.
  enum Cost : int64_t {
    kNodeLpIteration = 4367210,  // iteration of the node LP kernel
    kNodeLpDenseEntry = 3770,    // factor entry met in a solve over all of them
    kNodeLpSparseEntry = 3770,   // nonzero of a sparse solve or pivotal row
    kNodeLpUpdateEntry = 990,    // entry of the updates since the last factor
    kNodeLpFactorRow = 224840,   // row of a basis that is factorised
    kNodeLpLoadEntry = 115700,  // nonzero, column or row loaded into the kernel
    kLpEntry = 9890,       // nonzero, column or row of an LP that is solved
    kSimplexRow = 102400,  // row, for each iteration outside the kernel
    kSeparationEntry = 905870,  // LP nonzero, for each round of separation
    kPropagatedEntry = 62730,   // nonzero of a propagated row or cut
    kBoundChangeEntry = 90800,  // nonzero of a column whose bound changes
    kConflict = 88620,          // conflict that is propagated
    kExplanation = 2235430      // bound change that conflict analysis explains
  };

  static void add(Cost cost, int64_t count) { work() += cost * count; }

  // The work of this thread in picoseconds
  static int64_t read() { return work(); }

  // The clock starts at zero for a worker of a parallel round. A thread that
  // waits inside a worker may start another one on top of it, so the clock is
  // set back afterwards.
  class Scope {
   public:
    Scope() : outer_(work()) { work() = 0; }
    ~Scope() { work() = outer_; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

   private:
    const int64_t outer_;
  };

 private:
  static int64_t& work() {
    static thread_local int64_t work = 0;
    return work;
  }
};

#endif

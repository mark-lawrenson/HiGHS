/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsTreeSearch.h
 * @brief The tree search of the MIP solver, from the root node to the end of
 * the search or the next restart
 */
#ifndef MIP_HIGHS_TREE_SEARCH_H_
#define MIP_HIGHS_TREE_SEARCH_H_

#include <vector>

#include "mip/HighsMipSolver.h"

struct HighsMipSolverData;

// Owns the workers, the choice of their nodes, the rounds they run in and what
// is synchronised between rounds. The node queue, the global domain, the pools
// and the incumbent are borrowed from HighsMipSolverData, which also stores the
// workers' data: other parts of the MIP solver read it there.
class HighsTreeSearch {
 public:
  enum class Outcome { kFinished, kRestart };

  explicit HighsTreeSearch(HighsMipSolver& mipsolver);

  Outcome run();

 private:
  HighsMipSolver& mipsolver;
  HighsMipSolverData* const mipdata_;
  const HighsOptions* const options_mip_;
  HighsProfiling* const profiling_;
  const bool submip;

  template <class F>
  void runTask(F&& f, highs::parallel::TaskGroup& tg, bool parallel_lock,
               bool force_serial, const std::vector<HighsInt>& indices);
};

#endif

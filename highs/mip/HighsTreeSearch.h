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
#include "util/HighsCDouble.h"

class HighsMipWorker;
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

  // Workers. The master worker has the global data to itself until there are
  // more workers, and then gets copies like the others.
  HighsMipWorker& master_worker;
  const HighsInt max_num_workers;
  HighsInt num_workers = 1;
  highs::parallel::TaskGroup tg;

  template <class F>
  void runTask(F&& f, bool parallel_lock, bool force_serial,
               const std::vector<HighsInt>& indices);
  // The workers of an earlier search live until the next one starts: whether
  // there are several is visible to the root node in between.
  void destroyOldWorkers();
  void createNewWorkers(HighsInt num_new_workers);
  void constructAdditionalWorkerData(HighsMipWorker& worker);
  bool moreWorkersWanted() const;
  void addWorkers();

  // The clock of the longest worker in a round that had lanes, or -1
  int64_t longestWorkerOfLanes = -1;

  // The clocks at which the workers of the last round finished, and 0 for a
  // thread without one
  std::vector<int64_t> finish;

  // What workers and the global data tell each other between rounds
  void syncSolutions();
  void syncPools(std::vector<HighsInt>& indices);
  void syncGlobalDomain(std::vector<HighsInt>& indices);
  void doResetWorkerDomain(HighsInt i);
  void resetGlobalDomain(bool force, bool resetWorkers);
  void syncGlobalPseudoCost();
  void resetWorkerPseudoCosts(std::vector<HighsInt>& indices);
  void syncSepaStats(HighsMipWorker& worker);

  // Restarts. Each worker votes at the end of a round on its own estimate of
  // the tree's size; the values of the last check are updated between rounds.
  enum class RestartVote { kNoCheck, kNoHugeTree, kHugeTree, kWouldRestart };
  HighsInt numHugeTreeEstim = 0;
  int64_t numNodesLastCheck;
  int64_t nextCheck;
  double treeweightLastCheck = 0.0;
  double upperLimLastCheck;
  double lowerBoundLastCheck;

  RestartVote checkRestart(const HighsMipWorker& worker,
                           HighsInt numWorkerVotes,
                           HighsCDouble currTreeWeight);
  void performRestart();
  bool checkWorkerRestartVotes(const std::vector<RestartVote>& votes);

  // The choice of nodes: from the node queue to each worker's preparedNodes
  int64_t lastLbLeave = 0;
  int64_t numQueueLeaves = 0;

  bool nodesInstalled() const;
  void getSearchIndicesWithNoNodes(std::vector<HighsInt>& indices,
                                   std::vector<RestartVote>& restarts);
  void prepareNodes(const std::vector<HighsInt>& indices);

  // A round: each worker takes its preparedNodes in turn, and leaves the open
  // nodes in its processedNodes. When a round ends early is decided inside
  // processNodes, from what the workers of that round have done.

  // Maximum node processing budget for each worker in a batch during parallel
  static constexpr HighsInt kMaxNodesPerWorker = 100;
  const HighsInt maxNodesPerWorkerLim;

  bool evaluateNode(HighsInt i);
  void assignEarlyTermination(HighsMipWorker& worker);
  bool pruneNode(const HighsInt i, bool& infeasible);
  // Returns whether the node was allowed cuts
  bool separateAndStoreBasis(const HighsInt i, bool& infeasible);
  bool backtrackPlunge(HighsInt i);
  bool runHeuristics(const HighsInt i, bool& infeasible);
  bool dive(HighsInt i, HighsInt nodeLim);
  void processNodes(const std::vector<HighsInt>& indices,
                    std::vector<RestartVote>& restarts,
                    std::vector<HighsInt>& stallNodes,
                    const bool skip_separation, const HighsInt nodeLim,
                    const HighsInt plungeLimit, double avgiter);

  // Between rounds. Both return false when the search is over. endRound hands
  // the workers' buffered nodes, statistics and solutions to the global data
  // and checks the limits, and syncRound shares cuts, conflicts and bounds.
  int64_t numStallNodes = 0;

  bool endRound(std::vector<HighsInt>& search_indices,
                std::vector<HighsInt>& stallNodesPerWorker);
  bool syncRound(std::vector<HighsInt>& search_indices);
};

#endif

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsTreeSearch.h"

#include <atomic>
#include <memory>
#include <numeric>

#include "mip/HighsCliqueTable.h"
#include "mip/HighsCutPool.h"
#include "mip/HighsDomain.h"
#include "mip/HighsImplications.h"
#include "mip/HighsLanes.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipSolverData.h"
#include "mip/HighsMipWorker.h"
#include "mip/HighsPseudocost.h"
#include "mip/HighsRoundEnd.h"
#include "mip/HighsSearch.h"
#include "mip/HighsSeparation.h"
#include "mip/HighsWorkClock.h"
#include "mip/MipTimer.h"
#include "util/HighsCDouble.h"
#include "util/HighsIntegers.h"

HighsTreeSearch::HighsTreeSearch(HighsMipSolver& mipsolver)
    : mipsolver(mipsolver),
      mipdata_(mipsolver.mipdata_.get()),
      options_mip_(mipsolver.options_mip_),
      profiling_(mipsolver.profiling_),
      submip(mipsolver.submip),
      master_worker(mipsolver.mipdata_->workers[0]),
      max_num_workers(mipsolver.getMaxNumWorkers()),
      numNodesLastCheck(mipdata_->num_nodes),
      nextCheck(mipdata_->num_nodes),
      upperLimLastCheck(mipdata_->upper_limit),
      lowerBoundLastCheck(mipdata_->lower_bound),
      maxNodesPerWorkerLim(max_num_workers > 1 ? kMaxNodesPerWorker : 10000) {}

template <class F>
void HighsTreeSearch::runTask(F&& f, bool parallel_lock, bool force_serial,
                              const std::vector<HighsInt>& indices) {
  if (indices.empty()) return;
  mipsolver.setParallelLock(parallel_lock);
  const bool spawn_tasks = !force_serial && indices.size() > 1 &&
                           !options_mip_->mip_search_simulate_concurrency;
  for (HighsInt i : indices) {
    if (spawn_tasks) {
      tg.spawn([&f, i] { f(i); });
    } else {
      f(i);
    }
  }
  if (spawn_tasks) {
    tg.taskWait();
  }
  mipsolver.setParallelLock(false);
}

void HighsTreeSearch::destroyOldWorkers() {
  if (mipdata_->workers.size() <= 1) return;
  while (mipdata_->domains.size() > 1) {
    mipdata_->domains.pop_back();
  }
  while (mipdata_->lps.size() > 1) {
    mipdata_->lps.pop_back();
  }
  while (mipdata_->pseudocosts.size() > 1) {
    mipdata_->pseudocosts.pop_back();
  }
  while (mipdata_->workers.size() > 1) {
    mipdata_->workers.pop_back();
  }
  while (mipdata_->cutpools.size() > 1) {
    mipdata_->cutpools.pop_back();
  }
  while (mipdata_->conflictpools.size() > 1) {
    mipdata_->conflictpools.pop_back();
  }
}

void HighsTreeSearch::createNewWorkers(HighsInt num_new_workers) {
  if (num_new_workers <= 0) return;
  // Remove all cuts from non-global pool for copied LP
  mipdata_->lps.emplace_back(mipdata_->getLp());
  // Have to set the global sub-solver call time pointer here for
  // new worker 0, since
  // HighsLpRelaxation::removeWorkerSpecificRows(); solves an LP
  mipdata_->lps.back().setProfiling(profiling_);
  mipdata_->lps.back().removeWorkerSpecificRows();
  for (HighsInt i = 0; i != num_new_workers; ++i) {
    if (i != 0) {
      mipdata_->lps.emplace_back(mipdata_->lps.back());
      mipdata_->lps.back().setProfiling(profiling_);
    }
    mipdata_->domains.emplace_back(mipdata_->getDomain());
    mipdata_->cutpools.emplace_back(
        mipsolver.numCol(), options_mip_->mip_pool_age_limit,
        options_mip_->mip_pool_soft_limit, mipdata_->cutpools.size());
    mipdata_->conflictpools.emplace_back(5 * options_mip_->mip_pool_age_limit,
                                         options_mip_->mip_pool_soft_limit);
    mipdata_->domains.back().addCutpool(mipdata_->cutpools.back());
    assert(mipdata_->domains.back().getDomainChangeStack().empty());
    mipdata_->domains.back().addConflictPool(mipdata_->conflictpools.back());
    mipdata_->pseudocosts.emplace_back(mipsolver);
    mipdata_->workers.emplace_back(
        mipsolver, &mipdata_->lps.back(), &mipdata_->domains.back(),
        &mipdata_->cutpools.back(), &mipdata_->conflictpools.back(),
        &mipdata_->pseudocosts.back());
    mipdata_->lps.back().setMipWorker(mipdata_->workers.back());
    mipdata_->lps.back().notifyCutPoolsLpCopied(1);
    mipdata_->workers.back().randgen.initialise(options_mip_->random_seed +
                                                mipdata_->workers.size() - 1);
    mipdata_->debugSolution.registerDomain(
        mipdata_->workers.back().search_ptr_->getLocalDomain());
  }
}

// Use case: Change pointers in master worker to local copies of global info
void HighsTreeSearch::constructAdditionalWorkerData(HighsMipWorker& worker) {
  assert(mipdata_->cutpools.size() == 1 && mipdata_->conflictpools.size() == 1);
  assert(&worker == &mipdata_->workers[0]);
  mipdata_->cutpools.emplace_back(mipsolver.numCol(),
                                  options_mip_->mip_pool_age_limit,
                                  options_mip_->mip_pool_soft_limit, 1);
  worker.setCutPool(&mipdata_->cutpools.back());
  mipdata_->conflictpools.emplace_back(5 * options_mip_->mip_pool_age_limit,
                                       options_mip_->mip_pool_soft_limit);
  worker.setConflictPool(&mipdata_->conflictpools.back());
  mipdata_->domains.emplace_back(mipdata_->getDomain());
  worker.setGlobalDomain(&mipdata_->domains.back());
  worker.getGlobalDomain().addCutpool(worker.getCutPool());
  assert(worker.getGlobalDomain().getDomainChangeStack().empty());
  worker.getGlobalDomain().addConflictPool(worker.getConflictPool());
  mipdata_->pseudocosts.emplace_back(mipsolver);
  worker.setPseudocost(&mipdata_->pseudocosts.back());
  worker.getLpRelaxation().setMipWorker(worker);
  worker.resetSearch();
  worker.resetSepa();
}

bool HighsTreeSearch::moreWorkersWanted() const {
  return num_workers < max_num_workers &&
         mipdata_->nodequeue.numNodes() > num_workers;
}

void HighsTreeSearch::addWorkers() {
  HighsInt new_max_num_workers = std::min(
      static_cast<HighsInt>(mipdata_->nodequeue.numNodes()), max_num_workers);
  mipdata_->getPseudoCost().removeChanged();
  if (num_workers == 1) {
    constructAdditionalWorkerData(master_worker);
  }
  createNewWorkers(new_max_num_workers - num_workers);
  num_workers = new_max_num_workers;
}

void HighsTreeSearch::syncSolutions() {
  // Note: Upper bound / limit of workers updated via addIncumbent
  for (HighsMipWorker& worker : mipdata_->workers) {
    for (auto& sol : worker.solutions_) {
      mipdata_->addIncumbent(std::get<0>(sol), std::get<1>(sol),
                             std::get<2>(sol));
    }
    worker.solutions_.clear();
  }
}

void HighsTreeSearch::syncPools(std::vector<HighsInt>& indices) {
  if (!mipdata_->hasMultipleWorkers() || mipdata_->parallelLockActive()) return;
  // The workers' domains keep their bounds here, so that they can be told of
  // all changes of the conflict pool at the end, beside each other. The global
  // domain is told at once: cliques of a synced cut can change its bounds.
  HighsConflictPool& conflictpool = mipdata_->getConflictPool();
  std::vector<const HighsDomain*> workerDomains;
  for (const HighsMipWorker& worker : mipdata_->workers) {
    workerDomains.push_back(&worker.getGlobalDomain());
    workerDomains.push_back(&worker.search_ptr_->getLocalDomain());
  }
  HighsConflictPool::Deferral deferral(conflictpool, workerDomains);
  for (const HighsInt i : indices) {
    mipdata_->workers[i].getConflictPool().copyConflictsTo(conflictpool);
    mipdata_->workers[i].getCutPool().syncCutPool(mipsolver,
                                                  mipdata_->getCutPool());
  }
  mipdata_->getCutPool().performAging();
  // Apply the age resets that the workers buffered while the pool was locked
  conflictpool.performAging(true);

  std::vector<HighsInt> workerIndices(mipdata_->workers.size());
  std::iota(workerIndices.begin(), workerIndices.end(), 0);
  auto updateWorkerDomains = [&](HighsInt i) {
    const HighsMipWorker& worker = mipdata_->workers[i];
    worker.getConflictPool().clear();
    conflictpool.tellDeferred(worker.getGlobalDomain());
    conflictpool.tellDeferred(worker.search_ptr_->getLocalDomain());
  };
  runTask(updateWorkerDomains, false, false, workerIndices);
}

void HighsTreeSearch::syncGlobalDomain(std::vector<HighsInt>& indices) {
  if (!mipdata_->hasMultipleWorkers()) return;
  for (const HighsInt i : indices) {
    HighsMipWorker& worker = mipdata_->workers[i];
    const auto& domchgstack = worker.getGlobalDomain().getDomainChangeStack();
    for (const HighsDomainChange& domchg : domchgstack) {
      if ((domchg.boundtype == HighsBoundType::kLower &&
           domchg.boundval > mipdata_->getDomain().col_lower_[domchg.column]) ||
          (domchg.boundtype == HighsBoundType::kUpper &&
           domchg.boundval < mipdata_->getDomain().col_upper_[domchg.column])) {
        mipdata_->getDomain().changeBound(domchg,
                                          HighsDomain::Reason::unspecified());
      }
    }
  }
}

void HighsTreeSearch::doResetWorkerDomain(HighsInt i) {
  // Any thread can take this task, so its work is not counted on the clock of
  // the one that does
  HighsWorkClock::Scope uncounted;
  HighsMipWorker& worker = mipdata_->workers[i];
  for (const HighsDomainChange& domchg :
       mipdata_->getDomain().getDomainChangeStack()) {
    worker.getGlobalDomain().changeBound(domchg,
                                         HighsDomain::Reason::unspecified());
    if (worker.getGlobalDomain().infeasible()) {
      return;
    }
  }
#ifndef NDEBUG
  for (HighsInt col = 0; col < mipsolver.numCol(); ++col) {
    assert(mipdata_->getDomain().col_lower_[col] ==
           worker.getGlobalDomain().col_lower_[col]);
    assert(mipdata_->getDomain().col_upper_[col] ==
           worker.getGlobalDomain().col_upper_[col]);
  }
#endif
  worker.getGlobalDomain().setDomainChangeStack(
      std::vector<HighsDomainChange>());
  worker.search_ptr_->resetLocalDomain();
  worker.getGlobalDomain().clearChangedCols();
}

void HighsTreeSearch::resetGlobalDomain(bool force, bool resetWorkers) {
  // if global propagation found bound changes, we update the domain
  if (!mipdata_->getDomain().getChangedCols().empty() || force) {
    profiling_->start(kMipClockUpdateLocalDomain);
    highsLogDev(options_mip_->log_options, HighsLogType::kInfo,
                "added %" HIGHSINT_FORMAT " global bound changes\n",
                (HighsInt)mipdata_->getDomain().getChangedCols().size());
    mipdata_->cliquetable.cleanupFixed(mipdata_->getDomain());
    if (mipdata_->hasMultipleWorkers() && resetWorkers) {
      // Sync worker domains here. cleanupFixed might have found extra changes
      std::vector<HighsInt> indices(num_workers);
      std::iota(indices.begin(), indices.end(), 0);
      runTask([&](HighsInt i) { doResetWorkerDomain(i); }, false, false,
              indices);
    }
    for (const HighsInt col : mipdata_->getDomain().getChangedCols())
      mipdata_->implications.cleanupVarbounds(col);

    mipdata_->getDomain().setDomainChangeStack(
        std::vector<HighsDomainChange>());
    if (!mipdata_->hasMultipleWorkers())
      master_worker.search_ptr_->resetLocalDomain();
    mipdata_->getDomain().clearChangedCols();
    mipdata_->removeFixedIndices();
    profiling_->stop(kMipClockUpdateLocalDomain);
  }
}

void HighsTreeSearch::syncGlobalPseudoCost() {
  if (!mipdata_->hasMultipleWorkers()) return;
  for (HighsMipWorker& worker : mipdata_->workers) {
    mipdata_->getPseudoCost().flushPseudoCost(worker.getPseudocost());
  }
}

void HighsTreeSearch::resetWorkerPseudoCosts(std::vector<HighsInt>& indices) {
  if (!mipdata_->hasMultipleWorkers()) return;
  auto doResetWorkerPseudoCost = [&](HighsInt i) -> void {
    mipdata_->getPseudoCost().syncPseudoCost(
        mipdata_->workers[i].getPseudocost());
  };
  runTask(doResetWorkerPseudoCost, false, false, indices);
}

void HighsTreeSearch::syncSepaStats(HighsMipWorker& worker) {
  mipdata_->cliquetable.getNumNeighbourhoodQueries() +=
      worker.getNumNeighbourhoodQueries();
  mipdata_->sepa_lp_iterations += worker.getSepaLpIterations();
  mipdata_->total_lp_iterations += worker.getSepaLpIterations();
  worker.resetSepaStats();
}

HighsTreeSearch::RestartVote HighsTreeSearch::checkRestart(
    const HighsMipWorker& worker, HighsInt numWorkerVotes,
    HighsCDouble currTreeWeight) {
  int64_t nNodes = worker.search_ptr_->nnodes + mipdata_->num_nodes;
  const HighsInt incumbentRule = options_mip_->mip_restart_tree_incumbent_rule;
  const bool incumbentAllows =
      incumbentRule == 0 ||
      (incumbentRule == 1) == (worker.upper_limit != kHighsInf);
  if (!submip && nNodes >= nextCheck && options_mip_->mip_allow_restart &&
      incumbentAllows) {
    const HighsInt nTreeRestarts =
        mipdata_->numRestarts - mipdata_->numRestartsRoot;
    const HighsCDouble treeWeight =
        currTreeWeight + mipdata_->pruned_treeweight;
    double currNodeEstim =
        numNodesLastCheck - mipdata_->num_nodes_before_run +
        (nNodes - numNodesLastCheck) * double(1.0 - treeWeight) /
            std::max(double(treeWeight - treeweightLastCheck),
                     mipdata_->epsilon);
    // printf(
    //     "nTreeRestarts: %d, numNodesThisRun: %ld, numNodesLastCheck: %ld,
    //     " "currNodeEstim: %g, " "prunedTreeWeightDelta: %g,
    //     numHugeTreeEstim: %d, numLeavesThisRun:
    //     "
    //     "%ld\n",
    //     nTreeRestarts, mipdata_->num_nodes -
    //     mipdata_->num_nodes_before_run, numNodesLastCheck -
    //     mipdata_->num_nodes_before_run, currNodeEstim, 100.0 *
    //     double(mipdata_->pruned_treeweight - treeweightLastCheck),
    //     numHugeTreeEstim,
    //     mipdata_->num_leaves - mipdata_->num_leaves_before_run);

    bool doRestart = false;

    double activeIntegerRatio =
        1.0 - mipdata_->percentageInactiveIntegers() / 100.0;
    activeIntegerRatio *= activeIntegerRatio;
    bool hugeTree = false;

    if (!doRestart) {
      double gapReduction = 1.0;
      if (worker.upper_limit != kHighsInf) {
        double oldGap = upperLimLastCheck - lowerBoundLastCheck;
        double newGap = worker.upper_limit - mipdata_->lower_bound;
        gapReduction = oldGap / newGap;
      }

      if (gapReduction <
              1.0 + (options_mip_->mip_restart_tree_gap_reduction /
                     activeIntegerRatio) &&
          currNodeEstim >= activeIntegerRatio *
                               options_mip_->mip_restart_tree_size_factor *
                               (nNodes - mipdata_->num_nodes_before_run)) {
        hugeTree = true;
      } else {
        numWorkerVotes = -kHighsIInf;
      }

      int64_t minHugeTreeOffset =
          (mipdata_->num_leaves + worker.search_ptr_->nleaves -
           mipdata_->num_leaves_before_run) /
          1000;
      int64_t minHugeTreeEstim = HighsIntegers::nearestInteger(
          activeIntegerRatio *
          (options_mip_->mip_restart_tree_min_estimates + minHugeTreeOffset) *
          std::pow(options_mip_->mip_restart_tree_growth, nTreeRestarts));

      doRestart = numHugeTreeEstim + numWorkerVotes >= minHugeTreeEstim;
    }

    if (doRestart) return RestartVote::kWouldRestart;
    if (hugeTree) return RestartVote::kHugeTree;
    return RestartVote::kNoHugeTree;
  }
  return RestartVote::kNoCheck;
}

void HighsTreeSearch::performRestart() {
  highsLogUser(options_mip_->log_options, HighsLogType::kInfo,
               "\nRestarting search from the root node\n");
  mipdata_->performRestart();
  profiling_->stop(kMipClockSearch);
}

bool HighsTreeSearch::checkWorkerRestartVotes(
    const std::vector<RestartVote>& votes) {
  HighsInt numVoters = 0;
  HighsInt numHugeTreeVotes = 0;
  HighsInt numRestartVotes = 0;
  for (const RestartVote vote : votes) {
    if (vote != RestartVote::kNoCheck) {
      ++numVoters;
      if (vote == RestartVote::kWouldRestart) {
        numRestartVotes++;
      } else if (vote == RestartVote::kHugeTree) {
        numHugeTreeVotes++;
      }
    }
  }
  bool forcedRestart = false;
  if (options_mip_->mip_allow_restart && numVoters >= 2 &&
      numRestartVotes / static_cast<double>(numVoters) >= 0.25) {
    forcedRestart = true;
  }
  // Force a restart if enough individual workers vote for it
  if (forcedRestart) {
    performRestart();
    return true;
  }
  // Using joint information after workers are synced, query a restart
  const RestartVote vote =
      checkRestart(master_worker, (numRestartVotes + numHugeTreeVotes + 2) / 2,
                   master_worker.search_ptr_->treeweight);
  if (vote == RestartVote::kWouldRestart) {
    performRestart();
    return true;
  }

  // Update the appropriate values in case of no restart
  if (vote == RestartVote::kHugeTree) {
    nextCheck = mipdata_->num_nodes + 100;
    numHugeTreeEstim += (numRestartVotes + numHugeTreeVotes + 2) / 2;
  } else if (vote == RestartVote::kNoHugeTree) {
    numHugeTreeEstim = 0;
    treeweightLastCheck = static_cast<double>(mipdata_->pruned_treeweight);
    numNodesLastCheck = mipdata_->num_nodes;
    upperLimLastCheck = mipdata_->upper_limit;
    lowerBoundLastCheck = mipdata_->lower_bound;
  }
  return false;
}

bool HighsTreeSearch::nodesInstalled() const {
  for (const HighsMipWorker& worker : mipdata_->workers) {
    if (worker.search_ptr_->hasNode()) return true;
  }
  return false;
}

void HighsTreeSearch::getSearchIndicesWithNoNodes(
    std::vector<HighsInt>& indices, std::vector<RestartVote>& restarts) {
  indices.clear();
  std::fill(restarts.begin(), restarts.end(), RestartVote::kNoCheck);
  const HighsInt num_search_workers = std::min(
      num_workers, static_cast<HighsInt>(mipdata_->nodequeue.numActiveNodes()));

  for (HighsInt i = 0; i < num_search_workers; i++) {
    assert(!mipdata_->workers[i].search_ptr_->hasNode());
    indices.emplace_back(i);
    mipdata_->workers[i].setAllowHeuristics(true);
  }
}

void HighsTreeSearch::prepareNodes(const std::vector<HighsInt>& indices) {
  // The deterministic search prepares up to mip_search_prepared_nodes per
  // worker as the queue holds enough, so that a worker whose plunges end
  // early moves on instead of waiting at the sync. Opportunistic search,
  // whose rounds need not wait for the slowest worker, prepares up to
  // eight. A node a worker does not reach goes back to the queue.
  const bool opportunistic = options_mip_->mip_opportunistic_search &&
                             !options_mip_->mip_search_simulate_concurrency;
  constexpr size_t kMaxNodesPerWorkerPrepared = 8;
  const HighsInt numNodesPerWorker =
      !opportunistic
          ? (indices.size() > 1
                 ? static_cast<HighsInt>(std::max(
                       size_t{1},
                       std::min(static_cast<size_t>(
                                    options_mip_->mip_search_prepared_nodes),
                                static_cast<size_t>(
                                    mipdata_->nodequeue.numActiveNodes()) /
                                    indices.size())))
                 : 1)
      : indices.size() > 1
          ? static_cast<HighsInt>(std::max(
                size_t{1},
                std::min(kMaxNodesPerWorkerPrepared,
                         static_cast<size_t>(
                             mipdata_->nodequeue.numActiveNodes()) /
                             indices.size())))
          : 1;
  for (HighsInt j = 0; j != numNodesPerWorker; j++) {
    for (const HighsInt i : indices) {
      if ((indices.size() == 1 && numQueueLeaves - lastLbLeave >= 10) ||
          (indices.size() > 1 && i == 0 && j == 0)) {
        mipdata_->workers[i].preparedNodes.push_back(
            std::move(mipdata_->nodequeue.popBestBoundNode()));
        lastLbLeave = numQueueLeaves;
      } else {
        HighsInt bestBoundNodeStackSize =
            mipdata_->nodequeue.getBestBoundDomchgStackSize();
        double bestBoundNodeLb = mipdata_->nodequeue.getBestLowerBound();
        mipdata_->workers[i].preparedNodes.push_back(
            std::move(mipdata_->nodequeue.popBestNode()));
        HighsNodeQueue::OpenNode& nextNode =
            mipdata_->workers[i].preparedNodes.back();
        if (nextNode.lower_bound == bestBoundNodeLb &&
            static_cast<HighsInt>(nextNode.domchgstack.size()) ==
                bestBoundNodeStackSize)
          lastLbLeave = numQueueLeaves;
      }
      ++numQueueLeaves;
    }
  }
}

bool HighsTreeSearch::evaluateNode(HighsInt i) {
  if (!mipdata_->parallelLockActive())
    profiling_->start(kMipClockEvaluateNode1);
  HighsMipWorker& worker = mipdata_->workers[i];
  if (worker.search_ptr_->evaluateNode() ==
      HighsSearch::NodeResult::kSubOptimal) {
    worker.search_ptr_->stashCurrentNode();
    if (!mipdata_->parallelLockActive())
      profiling_->stop(kMipClockEvaluateNode1);
    return true;
  }
  if (!mipdata_->parallelLockActive()) profiling_->stop(kMipClockEvaluateNode1);
  return false;
}

void HighsTreeSearch::assignEarlyTermination(HighsMipWorker& worker) {
  if (worker.getGlobalDomain().infeasible() ||
      mipdata_->lower_bound > worker.getOptimalityLimit()) {
    mipdata_->updateWorkerEarlyTermination(worker);
  }
}

bool HighsTreeSearch::pruneNode(const HighsInt i, bool& infeasible) {
  assert(infeasible == false);
  if (!mipdata_->parallelLockActive())
    profiling_->start(kMipClockNodePrunedLoop);
  bool pruned = false;
  if (mipdata_->workers[i].search_ptr_->currentNodePruned()) {
    mipdata_->workers[i].search_ptr_->backtrack();
    mipdata_->workers[i].getGlobalDomain().propagate();
    pruned = true;
    ++mipdata_->workers[i].search_ptr_->getLocalNodes();
    ++mipdata_->workers[i].search_ptr_->getLocalLeaves();
    if (mipdata_->workers[i].getGlobalDomain().infeasible()) {
      assignEarlyTermination(mipdata_->workers[i]);
      infeasible = true;
    }
  }
  if (!mipdata_->parallelLockActive())
    profiling_->stop(kMipClockNodePrunedLoop);
  return pruned;
}

bool HighsTreeSearch::separateAndStoreBasis(const HighsInt i,
                                            bool& infeasible) {
  HighsMipWorker& worker = mipdata_->workers[i];
  const HighsSearchPolicy* const policy = mipsolver.search_policy;
  const bool allowCuts =
      options_mip_->mip_allow_cut_separation_at_nodes &&
      (!policy || policy->nodeCuts(worker.searchView(),
                                   worker.search_ptr_->getCurrentDepth()));
  if (allowCuts) {
    if (!mipdata_->parallelLockActive())
      profiling_->start(kMipClockNodeSearchSeparation);
    worker.sepa_ptr_->separate(worker.search_ptr_->getLocalDomain());
    if (!mipdata_->parallelLockActive())
      profiling_->stop(kMipClockNodeSearchSeparation);
  } else {
    worker.getCutPool().performAging();
  }

  if (worker.getGlobalDomain().infeasible()) {
    worker.search_ptr_->cutoffNode();
    worker.search_ptr_->stashOpenNodes();
    assignEarlyTermination(worker);
    infeasible = true;
    return allowCuts;
  }

  if (worker.getLpRelaxation().getStatus() !=
          HighsLpRelaxation::Status::kError &&
      worker.getLpRelaxation().getStatus() !=
          HighsLpRelaxation::Status::kNotSet)
    worker.getLpRelaxation().storeBasis();

  std::shared_ptr<const HighsBasis> basis =
      worker.getLpRelaxation().getStoredBasis();
  if (!basis || !isBasisConsistent(worker.getLpRelaxation().getLp(), *basis)) {
    HighsBasis b = mipdata_->firstrootbasis;
    b.row_status.resize(worker.getLpRelaxation().numRows(),
                        HighsBasisStatus::kBasic);
    basis = std::make_shared<const HighsBasis>(std::move(b));
    worker.getLpRelaxation().setStoredBasis(basis);
  }
  return allowCuts;
}

bool HighsTreeSearch::backtrackPlunge(HighsInt i) {
  if (!mipdata_->parallelLockActive())
    profiling_->start(kMipClockBacktrackPlunge);
  HighsMipWorker& worker = mipdata_->workers[i];
  const bool backtrack_plunge = worker.search_ptr_->backtrackPlunge();
  if (!mipdata_->parallelLockActive())
    profiling_->stop(kMipClockBacktrackPlunge);

  if (!backtrack_plunge) return true;

  assert(worker.search_ptr_->hasNode());

  if (worker.getConflictPool().getNumConflicts() >
      options_mip_->mip_pool_soft_limit) {
    worker.getConflictPool().performAging();
  }
  return false;
}

bool HighsTreeSearch::runHeuristics(const HighsInt i, bool& infeasible) {
  HighsMipWorker& worker = mipdata_->workers[i];
  if (!mipdata_->parallelLockActive())
    profiling_->start(kMipClockDiveEvaluateNode);
  const HighsSearch::NodeResult evaluate_node_result =
      worker.search_ptr_->evaluateNode();
  if (!mipdata_->parallelLockActive())
    profiling_->stop(kMipClockDiveEvaluateNode);

  if (evaluate_node_result == HighsSearch::NodeResult::kSubOptimal) {
    return true;
  }

  if (worker.search_ptr_->currentNodePruned()) {
    ++worker.search_ptr_->getLocalLeaves();
    return false;
  }

  if (!mipdata_->parallelLockActive())
    profiling_->start(kMipClockDivePrimalHeuristics);
  if (mipdata_->incumbent.empty()) {
    if (!mipdata_->parallelLockActive())
      profiling_->start(kMipClockDiveRandomizedRounding);
    mipdata_->heuristics.randomizedRounding(
        worker, worker.getLpRelaxation().getLpSolver().getSolution().col_value);
    if (!mipdata_->parallelLockActive())
      profiling_->stop(kMipClockDiveRandomizedRounding);
  }
  if (mipdata_->incumbent.empty()) {
    if (options_mip_->mip_heuristic_run_rens) {
      if (!mipdata_->parallelLockActive()) profiling_->start(kMipClockDiveRens);
      mipdata_->heuristics.RENS(
          worker,
          worker.getLpRelaxation().getLpSolver().getSolution().col_value);
      if (!mipdata_->parallelLockActive()) profiling_->stop(kMipClockDiveRens);
    }
  } else {
    if (options_mip_->mip_heuristic_run_rins) {
      if (!mipdata_->parallelLockActive()) profiling_->start(kMipClockDiveRins);
      mipdata_->heuristics.RINS(
          worker,
          worker.getLpRelaxation().getLpSolver().getSolution().col_value);
      if (!mipdata_->parallelLockActive()) profiling_->stop(kMipClockDiveRins);
    }
  }

  if (!mipdata_->parallelLockActive())
    profiling_->stop(kMipClockDivePrimalHeuristics);

  if (worker.getGlobalDomain().infeasible()) infeasible = true;
  return false;
}

bool HighsTreeSearch::dive(HighsInt i, HighsInt nodeLim) {
  HighsMipWorker& worker = mipdata_->workers[i];
  const int64_t diveNodeLim = nodeLim == kHighsIInf
                                  ? std::numeric_limits<int64_t>::max()
                                  : worker.search_ptr_->nnodes + nodeLim;
  if (!worker.search_ptr_->currentNodePruned()) {
    if (!mipdata_->parallelLockActive()) profiling_->start(kMipClockTheDive);
    const HighsSearch::NodeResult search_dive_result =
        worker.search_ptr_->dive(diveNodeLim);
    if (!mipdata_->parallelLockActive()) profiling_->stop(kMipClockTheDive);
    if (search_dive_result == HighsSearch::NodeResult::kSubOptimal) {
      return true;
    }
    worker.search_ptr_->getLocalLeaves()++;
  }
  return nodeLim != kHighsIInf && worker.search_ptr_->nnodes >= diveNodeLim;
}

void HighsTreeSearch::processNodes(const std::vector<HighsInt>& indices,
                                   std::vector<RestartVote>& restarts,
                                   std::vector<HighsInt>& stallNodes,
                                   const bool skip_separation,
                                   const HighsInt nodeLim,
                                   const HighsInt plungeLimit, double avgiter) {
  // Workers that have used up their nodes for the current round. With
  // opportunistic search, once half of the round's workers (and at least
  // four) are done, the others stop at their next node or dive instead of
  // being waited for; their remaining prepared nodes go back to the queue.
  // When a round ends then depends on timing, so node counts are not
  // repeatable between runs with several threads.
  std::atomic<HighsInt> numWorkersDone{0};
  const HighsInt numWorkersToEndRound =
      indices.size() > 1 && options_mip_->mip_opportunistic_search &&
              !options_mip_->mip_search_simulate_concurrency
          ? std::max(HighsInt{4}, static_cast<HighsInt>(indices.size()) / 2)
          : kHighsIInf;
  // The deterministic search ends its rounds in the same way, but judges who
  // is done by work clocks. A worker asks who had finished a little before
  // its own clock, which the others have mostly passed, so that it seldom
  // waits for an answer. Workers wait for each other, so each needs a thread
  // of its own.
  const HighsInt numWorkersInRound = static_cast<HighsInt>(indices.size());
  const HighsInt numFinishedToEndRound =
      std::max(HighsInt{4}, numWorkersInRound / 2);
  const bool ownThreads = mipsolver.ownThreads();
  const bool endsEarly = ownThreads &&
                         numWorkersInRound > numFinishedToEndRound &&
                         options_mip_->mip_search_early_round_end;
  // With lanes every thread gets a task, in which a lane follows the worker, if
  // there is one. So no task is left that could end up on top of another one.
  HighsLanes* const lanes = mipdata_->lanes.get();
  const bool withLanes = ownThreads && lanes && numWorkersInRound > 0 &&
                         lanes->open(0, max_num_workers);
  const HighsInt numTasks = withLanes ? max_num_workers : numWorkersInRound;
  std::unique_ptr<HighsRoundEnd> roundEnd;
  if (endsEarly || withLanes)
    roundEnd.reset(
        new HighsRoundEnd(numWorkersInRound, numFinishedToEndRound, numTasks));
  const int64_t lookBehind = 1000000000;  // a millisecond of counted work
  auto processWorkerNodes = [&](const HighsInt i) {
    HighsMipWorker& worker = mipdata_->workers[i];
    auto roundOver = [&]() -> bool {
      if (endsEarly) {
        HighsRoundEnd::publishWorkClock();
        const int64_t clock = HighsWorkClock::read();
        const int64_t stamp = clock - clock / 16 - lookBehind;
        return stamp > 0 && roundEnd->endedBefore(i, stamp);
      }
      return numWorkersDone.load(std::memory_order_relaxed) >=
             numWorkersToEndRound;
    };
    worker.prepNodeIdx = 0;
    int64_t total_nodes_explored = 0;
    bool considerHeuristics = true;
    bool stop = false;
    while (worker.prepNodeIdx != worker.preparedNodes.size()) {
      int64_t nodes_explored = 0;
      int64_t lastLocalNodeCount = worker.search_ptr_->getLocalNodes();
      // The payoff of the plunge, which leaves out its heuristics
      const HighsInt depth = worker.preparedNodes[worker.prepNodeIdx].depth;
      HighsPayoffs::Part plunge = HighsPayoffs::kNumParts;
      int64_t plungeWork = -HighsWorkClock::read();
      int64_t plungeLpIters = 0;
      HighsCDouble plungeWeight = 0.0;
      const auto countPlunge = [&](int sign) {
        plungeLpIters +=
            sign * (worker.search_ptr_->getLocalLpIterations() +
                    worker.payoffs[HighsPayoffs::kNodeCuts].lp_iterations);
        plungeWeight += sign * worker.search_ptr_->treeweight;
      };
      countPlunge(-1);
      worker.search_ptr_->installNode(
          std::move(worker.preparedNodes[worker.prepNodeIdx]));
      ++worker.prepNodeIdx;
      if (worker.search_ptr_->getCurrentEstimate() >= worker.upper_limit) {
        stallNodes[i]++;
      }
      if (!skip_separation) {
        evaluateNode(i);
        assignEarlyTermination(worker);
        if (pruneNode(i, stop)) {
          total_nodes_explored++;
          if (worker.early_termination) stop = true;
          if (stop || total_nodes_explored >= nodeLim || roundOver()) break;
          continue;
        }
        if (stop || worker.search_ptr_->checkLimits()) {
          stop = true;
          break;
        };
        if (!mipdata_->parallelLockActive()) mipdata_->printDisplayLine();
        plunge = separateAndStoreBasis(i, stop)
                     ? HighsPayoffs::kPlungeAfterCuts
                     : HighsPayoffs::kPlungeWithoutCuts;
        if (stop) break;
      }
      if (withLanes && considerHeuristics &&
          HighsLpRelaxation::scaledOptimal(
              worker.getLpRelaxation().getStatus()))
        lanes->notePoint(i, worker.getLpRelaxation().getSolution().col_value);
      worker.getConflictPool().performAging();
      HighsInt iterlimit = 10 * std::max(avgiter, mipdata_->avgrootlpiters);
      iterlimit = std::max(
          {HighsInt{10000}, iterlimit,
           static_cast<HighsInt>((3 * mipdata_->firstrootlpiters) / 2)});
      worker.getLpRelaxation().setIterationLimit(iterlimit);
      while (true) {
        if (considerHeuristics &&
            (skip_separation || nodeLim == maxNodesPerWorkerLim) &&
            worker.getAllowHeuristics() &&
            mipdata_->moreHeuristicsAllowed(worker)) {
          const int64_t clock = HighsWorkClock::read();
          const bool suboptimal = runHeuristics(i, stop);
          plungeWork -= HighsWorkClock::read() - clock;
          if (suboptimal || stop) break;
        }
        considerHeuristics = false;
        if (worker.getGlobalDomain().infeasible()) {
          stop = true;
          break;
        }
        if (dive(i, nodeLim)) break;
        if (worker.search_ptr_->checkLimits(
                worker.search_ptr_->getLocalNodes())) {
          stop = true;
          break;
        }

        nodes_explored +=
            worker.search_ptr_->getLocalNodes() - lastLocalNodeCount;
        lastLocalNodeCount = worker.search_ptr_->getLocalNodes();
        if (nodes_explored >= plungeLimit || roundOver()) break;
        if (backtrackPlunge(i)) break;
        if (!mipdata_->parallelLockActive()) {
          countPlunge(1);
          worker.search_ptr_->flushStatistics(mipsolver);
          countPlunge(-1);
          mipdata_->printDisplayLine();
          lastLocalNodeCount = 0;
        }
      }
      nodes_explored +=
          worker.search_ptr_->getLocalNodes() - lastLocalNodeCount;
      lastLocalNodeCount = worker.search_ptr_->getLocalNodes();
      total_nodes_explored += nodes_explored;
      assignEarlyTermination(worker);
      if (worker.early_termination) stop = true;
      worker.search_ptr_->stashOpenNodes();
      if (plunge != HighsPayoffs::kNumParts) {
        countPlunge(1);
        // Of the weight of the node, which is 2^(1 - depth)
        const double share =
            std::ldexp(static_cast<double>(plungeWeight), depth - 1);
        worker.payoffs[plunge].add(share > 0.0, share, plungeLpIters,
                                   plungeWork + HighsWorkClock::read());
      }
      if (total_nodes_explored >= nodeLim || stop || roundOver()) {
        break;
      }
    }
    if (worker.search_ptr_->hasNode()) {
      worker.search_ptr_->stashOpenNodes();
    }
    for (size_t j = worker.prepNodeIdx; j != worker.preparedNodes.size(); j++) {
      worker.processedNodes.emplace_back(std::move(worker.preparedNodes[j]),
                                         worker.search_ptr_->countTreeWeight);
    }
    worker.preparedNodes.clear();
    worker.prepNodeIdx = 0;
    if (nodeLim == maxNodesPerWorkerLim) {
      // Need to spoof tree weight
      HighsCDouble currTreeWeight = worker.search_ptr_->treeweight;
      for (auto& node_treeweight_pair : worker.processedNodes) {
        if (node_treeweight_pair.second &&
            node_treeweight_pair.first.lower_bound > worker.optimality_limit) {
          currTreeWeight +=
              std::ldexp(1.0, 1 - node_treeweight_pair.first.depth);
        }
      }
      restarts[i] = checkRestart(worker, 1, currTreeWeight);
    }
    numWorkersDone.fetch_add(1, std::memory_order_relaxed);
  };
  finish.assign(max_num_workers, 0);
  if (!roundEnd) {
    runTask(
        [&](const HighsInt i) {
          // A sub-MIP has one worker, whose work is that of the worker that
          // solves the sub-MIP
          if (submip) return processWorkerNodes(i);
          HighsWorkClock::Scope clock;
          processWorkerNodes(i);
          finish[i] = HighsWorkClock::read();
        },
        true, false, indices);
    if (lanes) lanes->count(*std::max_element(finish.begin(), finish.end()));
    return;
  }

  // This thread takes the first worker itself rather than sync, so the others
  // are all stolen
  auto takePart = [&](const HighsInt i) {
    if (i < numWorkersInRound) {
      HighsRoundEnd::Participation participation(*roundEnd, i);
      processWorkerNodes(i);
    } else {
      roundEnd->start();
    }
    // The worker has left its work clock, so nothing that a lane does changes
    // when the round ends
    if (withLanes) lanes->run(i, *roundEnd);
  };
#ifndef NDEBUG
  for (const HighsInt i : indices) assert(i == indices[i]);
#endif
  mipsolver.setParallelLock(true);
  // A group of this scope: an exception from takePart(0) must wait here for the
  // other tasks, which use roundEnd and takePart
  highs::parallel::TaskGroup others;
  for (HighsInt i = 1; i < numTasks; ++i)
    others.spawn([&takePart, i] { takePart(i); });
  takePart(0);
  others.taskWait();
  mipsolver.setParallelLock(false);
  for (HighsInt i = 0; i != numWorkersInRound; ++i)
    finish[i] = roundEnd->finishOf(i);
  if (lanes) lanes->count(roundEnd->longest());
  if (withLanes) longestWorkerOfLanes = roundEnd->longest();
}

bool HighsTreeSearch::endRound(std::vector<HighsInt>& search_indices,
                               std::vector<HighsInt>& stallNodesPerWorker) {
  // Check if one worker sent an early global termination signal
  const int64_t stop =
      mipdata_->worker_clock_stop.load(std::memory_order_relaxed);
  HighsInt early_terminated_worker = -1;
  if (stop != std::numeric_limits<int64_t>::max()) {
    for (const HighsInt i : search_indices) {
      if (mipdata_->workers[i].early_termination &&
          mipdata_->workers[i].early_termination_clock == stop) {
        early_terminated_worker = i;
        break;
      }
    }
    assert(early_terminated_worker != -1);
    if (early_terminated_worker == -1) {
      mipdata_->worker_clock_stop.store(std::numeric_limits<int64_t>::max(),
                                        std::memory_order_relaxed);
      for (const HighsInt i : search_indices) {
        mipdata_->workers[i].early_termination = false;
      }
    } else {
      // Clear all buffered solve information from workers that are not
      // the earliest to terminate
      for (const HighsInt i : search_indices) {
        if (i == early_terminated_worker) continue;
        HighsMipWorker& worker = mipdata_->workers[i];
        worker.processedNodes.clear();
        // Record the work about to be cleared, with heuristic and separation
        // LP iterations also in the LP total, as when they are flushed
        mipdata_->discarded_nodes += worker.search_ptr_->getLocalNodes();
        mipdata_->discarded_lp_iterations +=
            worker.search_ptr_->getLocalLpIterations() +
            worker.getHeurLpIterations() + worker.getSepaLpIterations();
        mipdata_->discarded_heuristic_lp_iterations +=
            worker.search_ptr_->getLocalHeuristicLpIterations() +
            worker.getHeurLpIterations();
        mipdata_->discarded_sepa_lp_iterations += worker.getSepaLpIterations();
        worker.payoffs.clear();
        worker.search_ptr_->resetStatistics();
        worker.resetHeurStats();
        worker.resetSepaStats();
        worker.solutions_.clear();
      }
      search_indices.clear();
      search_indices.emplace_back(early_terminated_worker);
    }
  }

  // If one worker ended the search, the round counts only up to there: how far
  // the others came depends on timing. A sub-MIP's worker has no clock of its
  // own, and its work is in that of the main thread.
  if (early_terminated_worker == -1)
    mipdata_->telemetry.addRound(finish);
  else if (!submip)
    mipdata_->telemetry.addToPath(stop);

  // Sync statistics, check infeasibility, and flush nodes from worker queues
  bool infeasible = false;
  for (const HighsInt i : search_indices) {
    HighsMipWorker& worker = mipdata_->workers[i];
    if (worker.getGlobalDomain().infeasible()) {
      infeasible = true;
    }
    profiling_->start(kMipClockOpenNodesToQueue0);
    assert(!worker.search_ptr_->hasNode());
    for (auto& node_treeweight_pair : worker.processedNodes) {
      HighsNodeQueue::OpenNode& node = node_treeweight_pair.first;
      double tmpTreeWeight = mipdata_->nodequeue.emplaceNode(
          std::move(node.domchgstack), std::move(node.branchings),
          node.lower_bound, node.estimate, node.depth,
          std::move(node.warmBasis));
      if (node_treeweight_pair.second) {
        worker.search_ptr_->treeweight += tmpTreeWeight;
      }
    }
    worker.processedNodes.clear();
    profiling_->stop(kMipClockOpenNodesToQueue0);
    worker.search_ptr_->flushStatistics(mipsolver);
    syncSepaStats(worker);
    mipdata_->heuristics.flushStatistics(mipsolver, worker);
    mipdata_->telemetry.payoffs.take(worker.payoffs);
  }

  if (infeasible) {
    mipdata_->nodequeue.clear();
    mipdata_->pruned_treeweight = 1.0;
    mipdata_->updateLowerBound(std::min(kHighsInf, mipdata_->upper_bound));
    return false;
  }

  syncSolutions();
  if (longestWorkerOfLanes >= 0 && early_terminated_worker == -1)
    mipdata_->lanes->close(longestWorkerOfLanes);
  longestWorkerOfLanes = -1;

  if (early_terminated_worker == -1) {
    mipdata_->updateLowerBound(std::min(
        mipdata_->upper_bound, mipdata_->nodequeue.getBestLowerBound()));
  }

  if (mipdata_->checkLimits() || early_terminated_worker != -1) {
    mipdata_->printDisplayLine();
    return false;
  }

  for (const HighsInt i : search_indices) {
    if (stallNodesPerWorker[i] == 0) {
      numStallNodes = 0;
    } else {
      numStallNodes += stallNodesPerWorker[i];
    }
    stallNodesPerWorker[i] = 0;
    if (options_mip_->mip_max_stall_nodes != kHighsIInf &&
        numStallNodes >=
            std::max(HighsInt{1}, options_mip_->mip_max_stall_nodes)) {
      mipsolver.modelstatus_ = HighsModelStatus::kSolutionLimit;
      return false;
    }
  }

  return true;
}

bool HighsTreeSearch::syncRound(std::vector<HighsInt>& search_indices) {
  // Sync global information
  profiling_->start(kMipClockDomainPropagate);
  syncPools(search_indices);
  syncGlobalDomain(search_indices);
  mipdata_->getDomain().propagate();
  profiling_->stop(kMipClockDomainPropagate);

  profiling_->start(kMipClockPruneInfeasibleNodes);
  mipdata_->pruned_treeweight += mipdata_->nodequeue.pruneInfeasibleNodes(
      mipdata_->getDomain(), mipdata_->feastol);
  profiling_->stop(kMipClockPruneInfeasibleNodes);

  if (mipdata_->getDomain().infeasible()) {
    mipdata_->nodequeue.clear();
    mipdata_->pruned_treeweight = 1.0;
    mipdata_->updateLowerBound(std::min(kHighsInf, mipdata_->upper_bound));
    mipdata_->printDisplayLine();
    return false;
  }

  mipdata_->updateLowerBound(
      std::min(mipdata_->upper_bound, mipdata_->nodequeue.getBestLowerBound()));
  mipdata_->printDisplayLine();

  if (mipdata_->nodequeue.empty()) return false;

  // Reset global domain and sync worker's global domains.
  resetGlobalDomain(moreWorkersWanted(), mipdata_->hasMultipleWorkers());

  bool infeasible = false;
  for (HighsMipWorker& worker : mipdata_->workers) {
    if (worker.getGlobalDomain().infeasible()) {
      infeasible = true;
      break;
    }
  }
  if (infeasible) {
    mipdata_->nodequeue.clear();
    mipdata_->pruned_treeweight = 1.0;
    mipdata_->updateLowerBound(std::min(kHighsInf, mipdata_->upper_bound));
    mipdata_->printDisplayLine();
    return false;
  }

  return true;
}

HighsTreeSearch::Outcome HighsTreeSearch::run() {
  master_worker.resetSearch();
  master_worker.resetSepa();
  master_worker.upper_bound = mipdata_->upper_bound;
  master_worker.upper_limit = mipdata_->upper_limit;
  master_worker.optimality_limit = mipdata_->optimality_limit;
  destroyOldWorkers();
  mipdata_->debugSolution.registerDomain(
      master_worker.search_ptr_->getLocalDomain());

  profiling_->start(kMipClockSearch);

  // Main solve loop
  std::vector<HighsInt> search_indices(1, 0);
  search_indices.reserve(max_num_workers);
  std::vector<RestartVote> workerRestartVotes(max_num_workers,
                                              RestartVote::kNoCheck);
  std::vector<HighsInt> stallNodesPerWorker(max_num_workers);
  bool root_node = true;  // Don't separate the root node again
  HighsInt nodeLim = max_num_workers > 1 ? 1 : maxNodesPerWorkerLim;  // ramp-up
  while (!mipdata_->nodequeue.empty()) {
    // Possibly query existence of an external solution
    if (!submip) {
      mipdata_->queryExternalSolution(
          mipsolver.solution_objective_,
          kExternalMipSolutionQueryOriginBeforeDive);
      if (mipdata_->nodequeue.empty()) {
        // The solution has pruned every node. Those pruned as suboptimal
        // within the gap still limit the dual bound
        mipdata_->updateLowerBound(std::min(
            mipdata_->upper_bound, mipdata_->nodequeue.getBestLowerBound()));
        break;
      }
    }

    // Update global pseudo-cost with worker information
    syncGlobalPseudoCost();

    // Get new candidate worker search indices
    getSearchIndicesWithNoNodes(search_indices, workerRestartVotes);

    // Only update worker's pseudo-costs that have been assigned a node
    resetWorkerPseudoCosts(search_indices);

    // Assign nodes to workers
    if (root_node) {
      master_worker.preparedNodes.push_back(
          std::move(mipdata_->nodequeue.popBestBoundNode()));
    } else {
      prepareNodes(search_indices);
    }

    if (nodeLim != maxNodesPerWorkerLim) {
      if (num_workers >= max_num_workers) {
        nodeLim = std::max(HighsInt{20}, 2 * nodeLim);
      }
      if (nodeLim >= maxNodesPerWorkerLim) {
        nodeLim = maxNodesPerWorkerLim;
      }
    }

    // Process nodes (separation / heuristics / dives)
    processNodes(search_indices, workerRestartVotes, stallNodesPerWorker,
                 root_node, nodeLim, 100, mipdata_->getLp().getAvgSolveIters());

    root_node = false;

    if (!endRound(search_indices, stallNodesPerWorker)) break;

    assert(!nodesInstalled());

    if (!syncRound(search_indices)) break;
    mipdata_->updateTelemetry();

    if (nodeLim == maxNodesPerWorkerLim &&
        checkWorkerRestartVotes(workerRestartVotes))
      return Outcome::kRestart;

    if (moreWorkersWanted()) addWorkers();
  }
  syncSolutions();
  profiling_->stop(kMipClockSearch);

  return Outcome::kFinished;
}

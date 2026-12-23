/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#ifndef HIGHS_NODE_QUEUE_H_
#define HIGHS_NODE_QUEUE_H_

#include <cassert>
#include <functional>
#include <memory>
#include <queue>
#include <vector>

#include "lp_data/HConst.h"
#include "lp_data/HStruct.h"
#include "mip/HighsDomainChange.h"
#include "util/HighsCDouble.h"
#include "util/HighsRbTree.h"

class HighsDomain;
class HighsLpRelaxation;

class HighsNodeQueue {
 public:
  // The open nodes that change one bound of a column, in no particular order
  struct BoundNodes {
    struct Entry {
      double boundval;
      int64_t node;
      int64_t linkId;
    };
    // Entries of nodes that left the queue stay until the vector is full
    std::vector<Entry> entries;
    int64_t numNodes = 0;
    // No open node has a tighter bound: an upper limit of the lower bounds in
    // colLowerNodes, and a lower limit of the upper bounds in colUpperNodes
    double tightest;

    explicit BoundNodes(double loosest) : tightest(loosest) {}
  };

  struct OpenNode {
    std::vector<HighsDomainChange> domchgstack;
    std::vector<HighsInt> branchings;
    double lower_bound;
    double estimate;
    HighsInt depth;
    // mip_warm_install: the basis the node's LP starts from, null otherwise
    std::shared_ptr<const HighsBasis> warmBasis;
    highs::RbTreeLinks<int64_t> lowerLinks;
    highs::RbTreeLinks<int64_t> hybridEstimLinks;

    OpenNode()
        : domchgstack(),
          branchings(),
          lower_bound(-kHighsInf),
          estimate(-kHighsInf),
          depth(0),
          lowerLinks(),
          hybridEstimLinks() {}

    OpenNode(std::vector<HighsDomainChange>&& domchgstack,
             std::vector<HighsInt>&& branchings, double lower_bound,
             double estimate, HighsInt depth,
             std::shared_ptr<const HighsBasis> warmBasis = nullptr)
        : domchgstack(std::move(domchgstack)),
          branchings(std::move(branchings)),
          lower_bound(lower_bound),
          estimate(estimate),
          depth(depth),
          warmBasis(std::move(warmBasis)),
          lowerLinks(),
          hybridEstimLinks() {}

    OpenNode& operator=(OpenNode&& other) = default;
    OpenNode(OpenNode&&) = default;

    OpenNode& operator=(const OpenNode& other) = delete;
    OpenNode(const OpenNode&) = delete;
  };

  void checkGlobalBounds(HighsInt col, double lb, double ub, double feastol,
                         HighsCDouble& treeweight);

 private:
  class NodeLowerRbTree;
  class NodeHybridEstimRbTree;
  class SuboptimalNodeRbTree;

  std::vector<OpenNode> nodes;
  std::priority_queue<int64_t, std::vector<int64_t>, std::greater<int64_t>>
      freeslots;

  std::vector<BoundNodes> colLowerNodes;
  std::vector<BoundNodes> colUpperNodes;
  // By position in nodes: a number that is new each time a node is linked, or
  // -1 for a free position. Tells the entries of open nodes from older ones.
  std::vector<int64_t> linkIds;
  int64_t numLinked = 0;
  int64_t lowerRoot = -1;
  int64_t lowerMin = -1;
  int64_t hybridEstimRoot = -1;
  int64_t hybridEstimMin = -1;
  int64_t suboptimalRoot = -1;
  int64_t suboptimalMin = -1;
  int64_t numSuboptimal = 0;
  double optimality_limit = kHighsInf;
  HighsInt numCol = 0;

  void link_estim(int64_t node);

  void unlink_estim(int64_t node);

  void link_lower(int64_t node);

  void unlink_lower(int64_t node);

  void link_suboptimal(int64_t node);

  void unlink_suboptimal(int64_t node);

  bool isOpen(const BoundNodes::Entry& entry) const {
    return linkIds[entry.node] == entry.linkId;
  }

  void link_domchgs(int64_t node);

  void unlink_domchgs(int64_t node);

  template <class F>
  bool allTighten(BoundNodes& boundNodes, int64_t numOpen, F&& isTighter);

  double link(int64_t node);

  void unlink(int64_t node);

 public:
  void setOptimalityLimit(double optimality_limit) {
    this->optimality_limit = optimality_limit;
  }

  double performBounding(double upper_limit);

  void setNumCol(HighsInt numcol);

  double emplaceNode(std::vector<HighsDomainChange>&& domchgs,
                     std::vector<HighsInt>&& branchings, double lower_bound,
                     double estimate, HighsInt depth,
                     std::shared_ptr<const HighsBasis> warmBasis = nullptr);

  OpenNode&& popBestNode();

  OpenNode&& popBestBoundNode();

  int64_t numNodesUp(HighsInt col) const { return colLowerNodes[col].numNodes; }

  int64_t numNodesDown(HighsInt col) const {
    return colUpperNodes[col].numNodes;
  }

  double pruneInfeasibleNodes(HighsDomain& globaldomain, double feastol);

  double pruneNode(int64_t nodeId);

  double getBestLowerBound() const;

  HighsInt getBestBoundDomchgStackSize() const;

  void clear();

  int64_t numNodes() const { return nodes.size() - freeslots.size(); }

  int64_t numActiveNodes() const {
    return nodes.size() - freeslots.size() - numSuboptimal;
  }

  bool empty() const { return numActiveNodes() == 0; }
};

#endif

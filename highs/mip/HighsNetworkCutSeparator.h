/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsNetworkCutSeparator.h
 * @brief Directed cut-set inequalities on a fixed-charge network embedded in
 * the model, separated at the root by maximum flow
 */

#ifndef MIP_HIGHS_NETWORK_CUT_SEPARATOR_H_
#define MIP_HIGHS_NETWORK_CUT_SEPARATOR_H_

#include <string>
#include <vector>

#include "mip/HighsSeparator.h"

const std::string kNetworkSepaString = "Separation: Network cut-set";

/// Finds flow conservation rows (all coefficients of one magnitude) and
/// variable upper bound rows x <= u y on integer y once, on the presolved
/// model. At the root it takes, for each demand (or supply) node, a minimum
/// cut of the network whose arc capacities are min(u, d) y* in the LP
/// solution. Each cut's node set gives an aggregated row from which the
/// inequality sum_y min(cap_y, D) / D y >= 1 is derived exactly, so a cut is
/// valid whatever rows the detector missed. Does nothing when no network is
/// found, at nodes, and in sub-MIPs, and stops for the rest of the root after
/// a round that finds no violated cut. The first round adds its cuts only if
/// they can close most of the gap (see worthwhile); otherwise the separator
/// stops there without having changed anything.
class HighsNetworkCutSeparator : public HighsSeparator {
 public:
  HighsNetworkCutSeparator(const HighsMipSolver& mipsolver)
      : HighsSeparator(mipsolver, kNetworkSepaString) {}

  void separateLpSolution(HighsLpRelaxation& lpRelaxation,
                          HighsLpAggregator& lpAggregator,
                          HighsTransformedLp& transLp,
                          HighsCutPool& cutpool) override;

 private:
  struct Vub {
    HighsInt y;    // integer column
    double u;      // x <= u y
    HighsInt row;  // the bound row
    double a;      // coefficient of x in that row
    double b;      // |coefficient of y| in that row
  };
  struct Arc {
    HighsInt col;
    HighsInt tail;  // node id, or outside
    HighsInt head;
    HighsInt vub;  // index into vubs, or -1
  };

  struct Cut {
    std::vector<HighsInt> inds;
    std::vector<double> vals;
    bool integral;
  };

  void detect(const HighsMipSolver& mipsolver);
  bool cutFromSet(const HighsMipSolver& mipsolver,
                  const std::vector<HighsInt>& nodeSet, int flip,
                  const std::vector<double>& x, std::vector<Cut>& cuts);
  /// Whether the cuts are worth their change of the search path. A cut set
  /// raises the bound only at a node the LP serves with too little fixed
  /// charge, and only through the arcs' integer columns. So most of the nodes
  /// tested must have given a new violated cut, and most of the LP's
  /// fractional integers must be on arcs of the network.
  bool worthwhile(const HighsMipSolver& mipsolver,
                  const HighsLpRelaxation& lpRelaxation, HighsInt numTargets,
                  HighsInt numShort) const;

  bool detected = false;
  bool found = false;
  bool firstRound = true;
  HighsInt numNodes = 0;
  std::vector<HighsInt> nodeRow;   // node id -> row
  std::vector<int> orient;         // node id -> +1 / -1
  std::vector<double> scale;       // node id -> coefficient magnitude
  std::vector<double> demand;      // node id -> oriented right-hand side
  std::vector<bool> isEquation;    // node id
  std::vector<HighsInt> vubOfCol;  // column -> index into vubs, or -1
  std::vector<Vub> vubs;
  std::vector<Arc> arcs;
  HighsInt rotation[2] = {0, 0};

  // workspace
  std::vector<double> agg;
  std::vector<HighsInt> touched;
};

#endif

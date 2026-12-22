/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsNetworkCutSeparator.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "mip/HighsCutPool.h"
#include "mip/HighsDomain.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipSolverData.h"

namespace {

constexpr HighsInt kOutside = -2;
constexpr double kFlowEps = 1e-9;
constexpr double kInfCap = 1e30;

// Dinic's maximum flow with double capacities, stopped once the flow reaches
// a limit.
struct MaxFlow {
  std::vector<HighsInt> first, next, to;
  std::vector<double> cap;
  std::vector<HighsInt> level, iter, queue, stack;

  void reset(HighsInt n) {
    first.assign(n, -1);
    next.clear();
    to.clear();
    cap.clear();
  }
  HighsInt addEdge(HighsInt u, HighsInt v, double c) {
    HighsInt e = to.size();
    to.push_back(v);
    cap.push_back(c);
    next.push_back(first[u]);
    first[u] = e;
    to.push_back(u);
    cap.push_back(0.0);
    next.push_back(first[v]);
    first[v] = e + 1;
    return e;
  }
  bool bfs(HighsInt s, HighsInt t) {
    level.assign(first.size(), -1);
    queue.clear();
    queue.push_back(s);
    level[s] = 0;
    for (size_t k = 0; k < queue.size(); ++k) {
      HighsInt u = queue[k];
      for (HighsInt e = first[u]; e != -1; e = next[e])
        if (cap[e] > kFlowEps && level[to[e]] < 0) {
          level[to[e]] = level[u] + 1;
          queue.push_back(to[e]);
        }
    }
    return level[t] >= 0;
  }
  double run(HighsInt s, HighsInt t, double limit) {
    double flow = 0.0;
    while (flow < limit - kFlowEps && bfs(s, t)) {
      iter = first;
      // iterative depth-first search; stack holds the edges of the path
      stack.clear();
      HighsInt u = s;
      while (flow < limit - kFlowEps) {
        if (u == t) {
          double push = limit - flow;
          for (HighsInt e : stack) push = std::min(push, cap[e]);
          for (HighsInt e : stack) {
            cap[e] -= push;
            cap[e ^ 1] += push;
          }
          flow += push;
          // restart from the first saturated edge
          size_t k = 0;
          while (k < stack.size() && cap[stack[k]] > kFlowEps) ++k;
          stack.resize(k);
          u = k == 0 ? s : to[stack[k - 1]];
          continue;
        }
        HighsInt& e = iter[u];
        while (e != -1 && !(cap[e] > kFlowEps && level[to[e]] == level[u] + 1))
          e = next[e];
        if (e != -1) {
          stack.push_back(e);
          u = to[e];
          continue;
        }
        // dead end
        level[u] = -1;
        if (stack.empty()) break;
        HighsInt back = stack.back();
        stack.pop_back();
        u = to[back ^ 1];
        iter[u] = next[iter[u]];
      }
    }
    return flow;
  }
};

}  // namespace

void HighsNetworkCutSeparator::detect(const HighsMipSolver& mipsolver) {
  detected = true;
  found = false;
  const HighsLp& model = *mipsolver.model_;
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const HighsDomain& dom = mipsolver.mipdata_->getDomain();
  const HighsInt m = model.num_row_;
  const HighsInt n = model.num_col_;
  if (m == 0 || n == 0 || !model.a_matrix_.isColwise()) return;
  if ((HighsInt)mipdata.ARstart_.size() != m + 1) return;
  auto isInt = [&](HighsInt j) {
    return model.integrality_[j] != HighsVarType::kContinuous;
  };
  const std::vector<double>& rl = model.row_lower_;
  const std::vector<double>& ru = model.row_upper_;

  // Node rows: every coefficient of one magnitude; equations, or one-sided
  // rows oriented to read >= rhs.
  std::vector<bool> cand(m, false);
  std::vector<double> rowScale(m, 1.0);
  std::vector<int> forced(m, 0);
  for (HighsInt i = 0; i < m; ++i) {
    HighsInt start = mipdata.ARstart_[i], end = mipdata.ARstart_[i + 1];
    if (end - start < 2) continue;
    double amin = kHighsInf, amax = 0.0;
    for (HighsInt k = start; k < end; ++k) {
      double a = std::fabs(mipdata.ARvalue_[k]);
      amin = std::min(amin, a);
      amax = std::max(amax, a);
    }
    if (amax > amin * (1 + 1e-9)) continue;
    bool eq = rl[i] == ru[i];
    bool ge = rl[i] > -kHighsInf && ru[i] == kHighsInf;
    bool le = ru[i] < kHighsInf && rl[i] == -kHighsInf;
    if (!(eq || ge || le)) continue;
    cand[i] = true;
    rowScale[i] = amax;
    forced[i] = eq ? 0 : (ge ? 1 : -1);
  }

  // Orientations: a column in two node rows wants opposite oriented signs.
  // Union-find with parity; a contradiction marks the column bad.
  std::vector<HighsInt> parent(m), parity(m, 0);
  std::vector<int> fixv(forced);
  for (HighsInt i = 0; i < m; ++i) parent[i] = i;
  auto find = [&](HighsInt i, HighsInt& p) {
    // returns root and the parity of i relative to it, compressing the path
    HighsInt r = i;
    p = 0;
    while (parent[r] != r) {
      p ^= parity[r];
      r = parent[r];
    }
    HighsInt pi = p;
    HighsInt v = i;
    while (parent[v] != v) {
      HighsInt nextv = parent[v];
      HighsInt pv = parity[v];
      parent[v] = r;
      parity[v] = pi;
      pi ^= pv;
      v = nextv;
    }
    return r;
  };
  const HighsSparseMatrix& A = model.a_matrix_;
  std::vector<bool> badCol(n, false);
  for (HighsInt j = 0; j < n; ++j) {
    HighsInt cnt = 0, i1 = -1, i2 = -1;
    double v1 = 0, v2 = 0;
    for (HighsInt k = A.start_[j]; k < A.start_[j + 1]; ++k) {
      HighsInt i = A.index_[k];
      if (!cand[i]) continue;
      if (cnt == 0) {
        i1 = i;
        v1 = A.value_[k];
      } else if (cnt == 1) {
        i2 = i;
        v2 = A.value_[k];
      }
      ++cnt;
    }
    if (cnt > 2) {
      badCol[j] = true;
      continue;
    }
    if (cnt != 2) continue;
    HighsInt want = ((v1 > 0) == (v2 > 0)) ? 1 : 0;
    HighsInt p1, p2;
    HighsInt r1 = find(i1, p1), r2 = find(i2, p2);
    if (r1 == r2) {
      if ((p1 ^ p2) != want) badCol[j] = true;
      continue;
    }
    HighsInt np2 = p1 ^ want ^ p2;
    int f1 = fixv[r1], f2 = fixv[r2];
    if (f1 != 0 && f2 != 0 && f2 != f1 * (np2 ? -1 : 1)) {
      badCol[j] = true;
      continue;
    }
    parent[r2] = r1;
    parity[r2] = np2;
    if (f1 == 0 && f2 != 0) fixv[r1] = f2 * (np2 ? -1 : 1);
  }
  std::vector<int> o(m, 0);
  for (HighsInt i = 0; i < m; ++i) {
    if (!cand[i]) continue;
    HighsInt p;
    HighsInt r = find(i, p);
    o[i] = (fixv[r] != 0 ? fixv[r] : 1) * (p ? -1 : 1);
    if (forced[i] != 0 && o[i] != forced[i]) {
      cand[i] = false;
      o[i] = 0;
    }
  }

  // Variable upper bound rows: sum_k a_k x_k - b y <= 0, y integer, all
  // columns nonnegative.
  vubOfCol.assign(n, -1);
  vubs.clear();
  for (HighsInt i = 0; i < m; ++i) {
    if (cand[i]) continue;
    HighsInt start = mipdata.ARstart_[i], end = mipdata.ARstart_[i + 1];
    if (end - start < 2) continue;
    for (int sgn : {1, -1}) {
      double rhs = sgn > 0 ? ru[i] : -rl[i];
      if (rhs == kHighsInf || std::fabs(rhs) > 1e-12) continue;
      HighsInt numNeg = 0, y = -1;
      double b = 0;
      bool ok = true;
      for (HighsInt k = start; k < end; ++k) {
        HighsInt j = mipdata.ARindex_[k];
        double v = sgn * mipdata.ARvalue_[k];
        if (dom.col_lower_[j] < 0) ok = false;
        if (v < 0) {
          ++numNeg;
          y = j;
          b = -v;
        }
      }
      if (!ok || numNeg != 1 || !isInt(y)) continue;
      for (HighsInt k = start; k < end; ++k) {
        HighsInt j = mipdata.ARindex_[k];
        if (j == y) continue;
        double a = sgn * mipdata.ARvalue_[k];
        double u = b / a;
        HighsInt& v = vubOfCol[j];
        if (v == -1 || u < vubs[v].u) {
          v = vubs.size();
          vubs.push_back(Vub{y, u, i, a, b});
        }
      }
    }
  }

  // Nodes and arcs
  std::vector<HighsInt> nodeOfRow(m, -1);
  nodeRow.clear();
  orient.clear();
  scale.clear();
  demand.clear();
  isEquation.clear();
  bool anyDemand = false;
  for (HighsInt i = 0; i < m; ++i) {
    if (!cand[i]) continue;
    nodeOfRow[i] = nodeRow.size();
    nodeRow.push_back(i);
    orient.push_back(o[i]);
    scale.push_back(rowScale[i]);
    double d = (o[i] > 0 ? rl[i] : -ru[i]) / rowScale[i];
    demand.push_back(d);
    isEquation.push_back(rl[i] == ru[i]);
    if (std::fabs(d) > 1e-9) anyDemand = true;
  }
  numNodes = nodeRow.size();
  arcs.clear();
  HighsInt internalVub = 0;
  for (HighsInt j = 0; j < n; ++j) {
    if (badCol[j]) continue;
    HighsInt tail = kOutside, head = kOutside;
    bool inNet = false;
    for (HighsInt k = A.start_[j]; k < A.start_[j + 1]; ++k) {
      HighsInt i = A.index_[k];
      if (!cand[i]) continue;
      inNet = true;
      if (o[i] * A.value_[k] > 0)
        head = nodeOfRow[i];
      else
        tail = nodeOfRow[i];
    }
    if (!inNet) continue;
    arcs.push_back(Arc{j, tail, head, vubOfCol[j]});
    if (tail >= 0 && head >= 0 && vubOfCol[j] != -1) ++internalVub;
  }
  found = numNodes >= 5 && internalVub >= 5 && anyDemand;
  highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
              "Network cut-set separator: %s, %d node rows, %d arcs, %d "
              "fixed-charge arcs inside\n",
              found ? "network found" : "no network", (int)numNodes,
              (int)arcs.size(), (int)internalVub);
  if (found) {
    agg.assign(n, 0.0);
    touched.clear();
  }
}

bool HighsNetworkCutSeparator::cutFromSet(const HighsMipSolver& mipsolver,
                                          const std::vector<HighsInt>& nodeSet,
                                          int flip,
                                          const std::vector<double>& x,
                                          std::vector<Cut>& cuts) {
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const HighsDomain& dom = mipsolver.mipdata_->getDomain();
  const HighsLp& model = *mipsolver.model_;
  if (flip < 0)
    for (HighsInt v : nodeSet)
      if (!isEquation[v]) return false;
  double B = 0.0;
  // How far D moves when every row and bound used is violated by one unit
  double slack = 0.0;
  for (HighsInt v : nodeSet) {
    HighsInt i = nodeRow[v];
    double w = flip * orient[v];
    B += flip * demand[v];
    slack += 1.0 / scale[v];
    for (HighsInt k = mipdata.ARstart_[i]; k < mipdata.ARstart_[i + 1]; ++k) {
      HighsInt j = mipdata.ARindex_[k];
      if (agg[j] == 0.0) touched.push_back(j);
      // Divide rather than multiply by 1 / scale: a coefficient equal to the
      // scale of its row then gives exactly 1, and a flow between two nodes of
      // the set cancels to exactly zero
      agg[j] += w * (mipdata.ARvalue_[k] / scale[v]);
      if (agg[j] == 0.0) agg[j] = 1e-300;  // keep it marked as touched
    }
  }
  // inflow >= D; inflow of each integer y bounded by ycap[y] * y
  double D = B;
  bool ok = true;
  std::vector<std::pair<HighsInt, double>> ycap;      // (column, capacity)
  std::vector<std::pair<HighsInt, double>> groupMax;  // (vub index, max c/a)
  std::vector<double> groupSum;
  for (HighsInt j : touched) {
    double c = agg[j];
    agg[j] = 0.0;
    if (!ok || std::fabs(c) <= 1e-300) continue;
    slack += std::fabs(c);
    // The coefficients of a node row may differ by 1e-9, so a flow inside the
    // set can keep a small coefficient. Its bound can be large enough for the
    // term to serve the demand, so it counts like any other. Taken at its own
    // bound it needs no integer column in the cut.
    if (c > 0 && c <= 1e-9 && dom.col_upper_[j] < kHighsInf) {
      D -= c * dom.col_upper_[j];
      continue;
    }
    if (c < 0) {
      if (dom.col_lower_[j] == -kHighsInf) {
        ok = false;
        continue;
      }
      D += -c * dom.col_lower_[j];
      continue;
    }
    HighsInt vi = vubOfCol[j];
    if (vi != -1) {
      // group by the bound row and its y
      size_t g = 0;
      while (g < groupMax.size() &&
             !(vubs[groupMax[g].first].row == vubs[vi].row &&
               vubs[groupMax[g].first].y == vubs[vi].y))
        ++g;
      if (g == groupMax.size()) {
        groupMax.emplace_back(vi, 0.0);
        groupSum.push_back(0.0);
      }
      groupMax[g].second = std::max(groupMax[g].second, c / vubs[vi].a);
      groupSum[g] += c * vubs[vi].u;
      continue;
    }
    if (model.integrality_[j] != HighsVarType::kContinuous &&
        dom.col_upper_[j] < kHighsInf && dom.col_lower_[j] >= 0) {
      ycap.emplace_back(j, c);
      continue;
    }
    if (dom.col_upper_[j] == kHighsInf) {
      ok = false;
      continue;
    }
    D -= c * dom.col_upper_[j];
  }
  touched.clear();
  if (!ok) return false;
  for (size_t g = 0; g < groupMax.size(); ++g) {
    const Vub& v = vubs[groupMax[g].first];
    slack += groupMax[g].second;
    ycap.emplace_back(v.y, std::min(groupMax[g].second * v.b, groupSum[g]));
  }
  // A point with every y at zero may miss D by the feasibility tolerance of
  // each row and bound and still count as feasible, so D has to be well above
  // that.
  if (D <= mipdata.feastol * std::max(10.0 * slack, std::fabs(B)) ||
      ycap.empty())
    return false;
  std::sort(ycap.begin(), ycap.end());
  std::vector<HighsInt> inds;
  std::vector<double> vals;
  double lhs = 0.0;
  bool integral = true;
  for (size_t k = 0; k < ycap.size(); ++k) {
    if (!inds.empty() && inds.back() == ycap[k].first) {
      vals.back() -= ycap[k].second;  // accumulate capacity, scaled below
      continue;
    }
    inds.push_back(ycap[k].first);
    vals.push_back(-ycap[k].second);
  }
  for (size_t k = 0; k < inds.size(); ++k) {
    double coef = std::min(-vals[k], D) / D;
    if (coef < 1e-6) return false;
    if (coef != 1.0) integral = false;
    vals[k] = -coef;
    lhs += coef * x[inds[k]];
  }
  if (lhs >= 1.0 - 1e-4) return false;
  cuts.push_back(Cut{std::move(inds), std::move(vals), integral});
  return true;
}

bool HighsNetworkCutSeparator::worthwhile(const HighsMipSolver& mipsolver,
                                          const HighsLpRelaxation& lpRelaxation,
                                          HighsInt numTargets,
                                          HighsInt numShort) const {
  const HighsLp& model = *mipsolver.model_;
  std::vector<bool> onArc(model.num_col_, false);
  for (const Arc& a : arcs) {
    if (a.vub != -1)
      onArc[vubs[a.vub].y] = true;
    else if (model.integrality_[a.col] != HighsVarType::kContinuous)
      onArc[a.col] = true;
  }
  const auto& fractional = lpRelaxation.getFractionalIntegers();
  HighsInt numOnArc = 0;
  for (const auto& f : fractional) numOnArc += onArc[f.first];
  const bool open = numShort > 0 && 2 * numShort >= numTargets &&
                    2 * numOnArc >= (HighsInt)fractional.size();
  highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
              "Network cut-set separator: gate %s, %d of %d nodes short, %d of "
              "%d fractional integers on arcs\n",
              open ? "open" : "shut", (int)numShort, (int)numTargets,
              (int)numOnArc, (int)fractional.size());
  return open;
}

void HighsNetworkCutSeparator::separateLpSolution(
    HighsLpRelaxation& lpRelaxation, HighsLpAggregator& lpAggregator,
    HighsTransformedLp& transLp, HighsCutPool& cutpool) {
  const HighsMipSolver& mipsolver = lpRelaxation.getMipSolver();
  // Root only, and not in sub-MIPs. The root separates with its own
  // HighsSeparation, whose first call comes before the root LP solution is
  // stored; an instance first called later belongs to a node search and stays
  // off.
  if (!detected) {
    if (mipsolver.submip || !mipsolver.mipdata_->rootlpsol.empty()) {
      detected = true;
      found = false;
      return;
    }
    detect(mipsolver);
  }
  if (!found) return;

  const HighsDomain& dom = mipsolver.mipdata_->getDomain();
  const HighsLp& model = *mipsolver.model_;
  const std::vector<double>& x = lpRelaxation.getSolution().col_value;
  if ((HighsInt)x.size() < model.num_col_) return;
  const HighsInt SS = numNodes, OUT = numNodes + 1;
  const HighsInt numArcs = arcs.size();
  // bounded work per call: at most about 2e7 arc visits per direction
  const HighsInt maxTargets = std::max<HighsInt>(
      10, std::min<HighsInt>(
              300, HighsInt(2e7 / std::max<HighsInt>(1, numArcs + numNodes))));

  MaxFlow mf;
  std::vector<Cut> cuts;
  HighsInt numTargets = 0;
  HighsInt numShort = 0;
  std::set<std::vector<HighsInt>> seen;
  std::vector<HighsInt> nodeSet;
  std::vector<char> mark;
  for (int flip : {1, -1}) {
    std::vector<HighsInt> targets;
    for (HighsInt v = 0; v < numNodes; ++v) {
      if (flip > 0 && demand[v] > 1e-9) targets.push_back(v);
      if (flip < 0 && demand[v] < -1e-9 && isEquation[v]) targets.push_back(v);
    }
    if (targets.empty()) continue;
    mf.reset(numNodes + 2);
    std::vector<HighsInt> arcEdge(numArcs);
    for (HighsInt k = 0; k < numArcs; ++k) {
      HighsInt from = flip > 0 ? arcs[k].tail : arcs[k].head;
      HighsInt to = flip > 0 ? arcs[k].head : arcs[k].tail;
      if (from == kOutside) from = OUT;
      if (to == kOutside) to = OUT;
      arcEdge[k] = from == to ? -1 : mf.addEdge(from, to, 0.0);
    }
    mf.addEdge(SS, OUT, kInfCap);
    for (HighsInt v = 0; v < numNodes; ++v) {
      bool src =
          flip > 0 ? demand[v] < -1e-9 : (demand[v] > 1e-9 || !isEquation[v]);
      if (src) mf.addEdge(SS, v, kInfCap);
    }
    const std::vector<double> zeroCap = mf.cap;

    HighsInt& rot = rotation[flip > 0 ? 0 : 1];
    HighsInt count = std::min<HighsInt>(maxTargets, targets.size());
    numTargets += count;
    for (HighsInt q = 0; q < count; ++q) {
      HighsInt t = targets[(rot + q) % targets.size()];
      double d = std::fabs(demand[t]);
      mf.cap = zeroCap;
      for (HighsInt k = 0; k < numArcs; ++k) {
        if (arcEdge[k] < 0) continue;
        const Arc& a = arcs[k];
        double c;
        if (a.vub != -1)
          c = std::min(vubs[a.vub].u, d) * std::max(x[vubs[a.vub].y], 0.0);
        else if (model.integrality_[a.col] != HighsVarType::kContinuous &&
                 dom.col_upper_[a.col] < kHighsInf)
          c = std::min(1.0, d) * std::max(x[a.col], 0.0);
        else if (dom.col_upper_[a.col] < kHighsInf)
          c = std::min(dom.col_upper_[a.col], d);
        else
          c = kInfCap;
        mf.cap[arcEdge[k]] = c >= kInfCap ? kInfCap : c / d;
      }
      double flow = mf.run(SS, t, 1.0);
      if (flow >= 1.0 - 1e-6) continue;
      const size_t numCutsBefore = cuts.size();
      // front cut: nodes not reachable from SS; back cut: nodes reaching t
      for (int side = 0; side < 2; ++side) {
        mark.assign(numNodes + 2, 0);
        std::vector<HighsInt>& qu = mf.queue;
        qu.clear();
        HighsInt start = side == 0 ? SS : t;
        qu.push_back(start);
        mark[start] = 1;
        for (size_t h = 0; h < qu.size(); ++h) {
          HighsInt u = qu[h];
          for (HighsInt e = mf.first[u]; e != -1; e = mf.next[e]) {
            HighsInt w = mf.to[e];
            double residual = side == 0 ? mf.cap[e] : mf.cap[e ^ 1];
            if (residual > kFlowEps && !mark[w]) {
              mark[w] = 1;
              qu.push_back(w);
            }
          }
        }
        nodeSet.clear();
        for (HighsInt v = 0; v < numNodes; ++v)
          if ((side == 0) != (mark[v] != 0)) nodeSet.push_back(v);
        if (nodeSet.empty() ||
            !std::binary_search(nodeSet.begin(), nodeSet.end(), t))
          continue;
        std::vector<HighsInt> key(nodeSet);
        key.push_back(flip);
        if (!seen.insert(std::move(key)).second) continue;
        cutFromSet(mipsolver, nodeSet, flip, x, cuts);
      }
      if (cuts.size() > numCutsBefore) ++numShort;
    }
    rot = (rot + count) % targets.size();
  }
  if (firstRound) {
    firstRound = false;
    if (!worthwhile(mipsolver, lpRelaxation, numTargets, numShort)) {
      found = false;
      return;
    }
  }
  for (Cut& cut : cuts)
    cutpool.addCut(mipsolver, cut.inds.data(), cut.vals.data(), cut.inds.size(),
                   -1.0, cut.integral);
  highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
              "Network cut-set separator: added %d cuts\n", (int)cuts.size());
  // A round without a violated cut set ends the separator for this root:
  // later rounds repeat the same maximum flows on a nearly unchanged LP.
  if (cuts.empty()) found = false;
}

// Counters and fault injection for HighsNodeLpHook, for tests only: compiled in
// with -DHIGHS_NODE_LP_STATS. Not part of a release or a timed build.
//
// NODE_LP_FAULT=<kind>:<period> spoils the claim of every period-th solve that
// the kind applies to:
//   refuse  the certificate is ignored and the solve handed back
//   dual    a row dual of an optimal or objective bound claim is wrong
//   drift   the same by 1e-4 of the largest dual
//   ray     an infeasibility claim has a wrong Farkas ray
//   basis   a basic and a nonbasic variable exchange their status
//   status  the claimed model status is another one
//   primal  a column value of an optimal claim is wrong
#ifndef HIGHS_NODE_LP_STATS_H_
#define HIGHS_NODE_LP_STATS_H_
#include <x86intrin.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct NodeLpStats {
  typedef std::atomic<long> Count;
  struct Timer {
    unsigned long long start = __rdtsc();
    long read() const { return (long)(__rdtsc() - start); }
  };
  Timer total;
  Count load{0}, hot{0}, restored{0}, cold{0}, capped{0}, numerical{0},
      retry{0}, handed_back{0}, iterations{0}, lost_iterations{0}, ticks{0},
      certify_ticks{0}, highs{0}, highs_iterations{0}, highs_ticks{0};
  Count solved[5] = {}, refused[8] = {};
  Count injected{0}, injected_refused{0}, eligible{0};
  Count injected_accepted[5] = {};  // by claimed status
  // log10 of each margin, from 1e-16 to 1e3
  Count primal_hist[20] = {}, dual_hist[20] = {}, gap_hist[20] = {},
        ray_hist[20] = {}, dropped_hist[20] = {}, cut_hist[20] = {};
  char fault = 0;
  long period = 0;

  NodeLpStats() {
    if (const char* f = getenv("NODE_LP_FAULT")) {
      const char* names[] = {"refuse", "dual",   "ray",   "basis",
                             "status", "primal", "drift", nullptr};
      const char* codes = "xdrbspe";
      for (int k = 0; names[k]; k++)
        if (!strncmp(f, names[k], strlen(names[k]))) fault = codes[k];
      period = strchr(f, ':') ? atol(strchr(f, ':') + 1) : 1;
    }
  }
  static void put(Count* hist, double v) {
    int k = v > 0 ? (int)std::floor(std::log10(v)) + 17 : 0;
    hist[k < 0 ? 0 : k > 19 ? 19 : k]++;
  }
  void margins(int status, double primal, double dual, double dropped,
               double gap, double lower, double limit, double magnitude,
               double scale) {
    if (injectedNow()) return;
    put(dropped_hist, dropped);
    if (status == 0) {
      put(primal_hist, primal);
      put(dual_hist, dual);
      put(gap_hist, gap);
    } else if (status == 1)
      put(ray_hist, lower / std::max(scale, magnitude));
    else
      put(cut_hist, lower - limit);
  }
  static bool& injectedNow() {
    static thread_local bool injected = false;
    return injected;
  }
  bool hit() {
    injectedNow() = eligible++ % period == 0;
    if (injectedNow()) injected++;
    return injectedNow();
  }
  ~NodeLpStats() {
    if (!getenv("NODE_LP_STATS")) return;
    const double t = total.read() / 100.0;
    fprintf(stderr,
            "NODELP opt %ld inf %ld cut %ld iter %ld | iterations %ld hot %ld "
            "restored %ld cold %ld load %ld retry %ld | handed_back %ld "
            "lost_iterations %ld capped %ld numerical %ld primal %ld dual %ld "
            "gap %ld bound %ld ray %ld basis %ld | highs %ld "
            "highs_iterations %ld | time%% kernel %.3f certify %.3f highs "
            "%.3f\n",
            solved[0].load(), solved[1].load(), solved[2].load(),
            solved[4].load(), iterations.load(), hot.load(), restored.load(),
            cold.load(), load.load(), retry.load(), handed_back.load(),
            lost_iterations.load(), capped.load(), numerical.load(),
            refused[1].load(), refused[2].load(), refused[3].load(),
            refused[4].load(), refused[5].load(), refused[6].load(),
            highs.load(), highs_iterations.load(), ticks / t, certify_ticks / t,
            highs_ticks / t);
    if (fault)
      fprintf(stderr,
              "NODELP fault %c injected %ld refused %ld accepted opt %ld inf "
              "%ld cut %ld\n",
              fault, injected.load(), injected_refused.load(),
              injected_accepted[0].load(), injected_accepted[1].load(),
              injected_accepted[2].load());
    auto hist = [](const char* name, const Count* h) {
      fprintf(stderr, "NODELP hist %-8s", name);
      for (int k = 0; k < 20; k++) fprintf(stderr, " %ld", h[k].load());
      fprintf(stderr, "\n");
    };
    hist("primal", primal_hist);
    hist("dual", dual_hist);
    hist("gap", gap_hist);
    hist("cut", cut_hist);
    hist("ray", ray_hist);
    hist("dropped", dropped_hist);
  }
  // K: outputs only are spoiled, so that the kernel's own state stays good
  template <class Kernel, class Statuses>
  void corrupt(Kernel& K, int& status, Statuses& claim) {
    injectedNow() = false;
    if (!fault) return;
    const int n = K.n, m = K.m;
    const auto basic = HighsBasisStatus::kBasic;
    if (fault == 'x') {
      hit();
    } else if ((fault == 'd' || fault == 'e') && status != 1) {
      // on a row away from its sides, where a wrong dual costs bound
      double big = 1;
      for (int i = 0; i < m; i++) big = std::max(big, std::fabs(K.od[n + i]));
      for (int i = 0; i < m; i++) {
        if (claim[n + i] != basic) continue;
        const int p = K.pos[n + i];
        const double room =
            std::min(K.xb[p] - K.lb[p], K.ub[p] - K.xb[p]) / K.srow[i];
        if (!(room > 0.1)) continue;
        if (hit()) K.od[n + i] += (fault == 'd' ? 0.1 : 1e-4) * big;
        return;
      }
    } else if (fault == 'r' && status == 1) {
      if (hit())
        for (int i = 0; i < m; i++) K.ray[i] = -K.ray[i];
    } else if (fault == 'b' && status == 0) {
      int in = -1, out = -1;
      for (int j = 0; j < n; j++) {
        if (claim[j] != basic) in = j;
        const int p = K.pos[j];
        if (p != K.Z &&
            std::min(K.xb[p] - K.lb[p], K.ub[p] - K.xb[p]) * K.scol[j] > 1e-4)
          out = j;
      }
      if (in >= 0 && out >= 0 && hit()) std::swap(claim[in], claim[out]);
    } else if (fault == 's') {
      if (hit()) {
        if (status != 1) K.ray.assign(m, 0.0);
        if (status != 1 && m) K.ray[0] = 1;
        if (status == 1) K.output(false, 0);
        status = status == 0 ? (injected & 1 ? 1 : 2) : 0;
      }
    } else if (fault == 'p' && status == 0) {
      for (int j = 0; j < n; j++)
        if (claim[j] == basic) {
          if (hit()) K.ox[j] += 1;
          return;
        }
    }
  }
};
extern NodeLpStats gNodeLpStats;
#endif

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsNodeLp.h
 * @brief Dual simplex kernel for the short warm LP re-solves of the MIP search
 *
 * - The LU factor of the active rows is fixed between refactorisations and
 *   numbered in pivot order. Basis changes are product-form columns on the
 *   active rows, read by row in BTRAN.
 * - Rows whose own slack is basic never enter factor or updates; a slack that
 *   leaves adds its row as a short row list.
 * - PRICE scans active columns only: rows of the matrix keep nonbasic, nonfixed
 *   columns in front.
 * - Snapshots let a sibling or a strong-branching LP start from the parent's
 *   factor, updates and weights. Updates are append-only between
 *   refactorisations, so going back is a truncation.
 *
 * Positions: 0..na-1 are the active basic variables (pivot order, then rows
 * that joined since the refactorisation), CAP+i is the basic slack of row i.
 *
 * Nothing here is trusted: HighsNodeLpHook certifies each result against the LP
 * that the Highs instance holds.
 */
#ifndef HIGHS_NODE_LP_H_
#define HIGHS_NODE_LP_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

#include "mip/HighsWorkClock.h"
#include "mip/HighsNodeLu.h"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace nodelp {
static const double INF = std::numeric_limits<double>::infinity();
static const double TINY = 1e-14, MARK = 1e-50;
enum Status { kOpt = 0, kInfeas = 1, kCut = 2, kFail = 3, kIter = 4 };

struct Vec {
  std::vector<double> a;
  std::vector<int> ix;
  std::vector<double> sl;  // aq and bf: the values on the slack rows, which are
                           // listed in ix[nk..nz) and zero in a
  int nz = 0, nk = 0;  // nk: leading entries of ix that are active positions
  void init(int size) {
    a.assign(size, 0.0);
    ix.assign(size + 1, 0);
    nz = nk = 0;
  }
  void clear() {
    double* p = a.data();
    const int* q = ix.data();
    const int num = sl.empty() ? nz : nk;
    for (int k = 0; k < num; k++) p[q[k]] = 0;
    nz = nk = 0;
  }
  double at(int k) const { return k < nk ? a[ix[k]] : sl[k - nk]; }
};

class HighsNodeLp {
 public:
  int m = 0, n = 0, N = 0, CAP = 0,
      Z = 0;  // Z: a position that always holds zero
  // A x + s = 0
  std::vector<int> cs, ci, rs, ri, ract, c2r, r2c;
  std::vector<double> cv, rv, c, c0, lo, up, x, d, scol, srow, pt, wfl, ul, uu;
  std::vector<int8_t> mv;
  std::vector<int> pos, nbl, nbp;
  int nnb = 0;
  double offset = 0, cutoff = INF, z = 0, dtol = 1e-7;
  bool perturbed = false;
  std::function<bool()> outOfTime;  // asked at every INVERT: a solve then fails
  // basis by position
  std::vector<int> bv, rowOf, rowpos;
  std::vector<double> xb, lb, ub, w, inf, ptb;
  std::vector<uint8_t> inl;
  std::vector<int> il;
  int nil = 0, na = 0, k0 = 0;
  // factor of the active rows, fixed, in pivot order
  NodeLu lu;
  std::vector<int> us, ui, urs, uri, ls, li, lrs, lri, lcols, lrows;
  std::vector<double> uv, uinv, urv, lv, lrv;
  std::vector<uint64_t> B, B2, Lm, Rm;
  // the same factor as one stream of entries in pivot order: a solve is one
  // loop, with no branch per column
  struct Ent {
    int i, t;
    double v;
  };
  std::vector<Ent> SL, SU;
  double streamCost = 1.6, pivotCost = 45;
  bool useStream(double dens) const {
    return streamCost * (SL.size() + SU.size()) + k0 < pivotCost * dens * k0;
  }
  // A dense solve goes through all of L and U, and each subtraction from a
  // pivot waits for the one before. So once a factor has seen a few solves,
  // pivots that don't need each other go two at a time, each in a register. The
  // terms of a pivot keep their order, and the result has the same bits. FTRAN
  // keeps the stream for U, where most pivots have one term and nothing to wait
  // for
  struct Two {
    double v[2];
    int t[2];
  };
  struct Pair {
    int p[2], num;  // positions, the second Z if there is none, and terms
  };
  struct Pass {
    int uses = 0, num = 0;
    Room<Pair> pair;
    Room<Two> two;
  };
  enum { kFtranL, kBtranU, kBtranL, kPasses };
  enum { kPairUses = 10 };  // before the pairs are worth making
  Pass passes[kPasses];
  template <class F>
  static void sortBy(F&& key, int keys, int num, const int* from, int* to,
                     int* count) {  // stable
    std::fill_n(count, keys + 1, 0);
    for (int k = 0; k < num; k++) count[key(from[k]) + 1]++;
    for (int k = 0; k < keys; k++) count[k + 1] += count[k];
    for (int k = 0; k < num; k++) to[count[key(from[k])]++] = from[k];
  }
  // The terms of pivot p are start[p] to start[p + 1] - 1, each value(e, p)
  // times the value at index[e]. If Down, pivots and terms go from the first
  // one on, else from the last one back
  template <bool Down, class F>
  void makePass(Pass& pass, const int* start, const int* index, F&& value) {
    int *level = tmpi.data(), *found = level + k0, *sorted = found + k0,
        *count = sorted + k0;
    auto terms = [=](int p) { return start[p + 1] - start[p]; };
    int num = 0, most = 0, depth = 0;
    for (int s = 0; s < k0; s++) {
      const int p = Down ? s : k0 - 1 - s;
      int l = 0;
      for (int e = start[p]; e < start[p + 1]; e++)
        l = std::max(l, level[index[e]] + 1);
      level[p] = l;
      found[num] = p;
      num += l > 0;
      most = std::max(most, terms(p));
      depth = std::max(depth, l);
    }
    // A pivot needs only those of lower levels. In a level those with most
    // terms come first, so that the two of a pair have about as many
    sortBy([=](int p) { return most - terms(p); }, most, num, found, sorted,
           count);
    sortBy([=](int p) { return level[p]; }, depth + 1, num, sorted, found,
           count);
    Pair* pair = pass.pair.need(num);
    Two* two = pass.two.need(start[k0]);
    pass.num = 0;
    for (int k = 0; k < num;) {
      const int p = found[k++];
      const int q = k < num && level[found[k]] == level[p] ? found[k++] : Z;
      const int np = terms(p), nq = q == Z ? 0 : terms(q);
      pair[pass.num++] = {{p, q}, np};
      auto lane = [&](int h, int r) {
        int e = Down ? start[r] : start[r + 1] - 1;
        for (int s = 0; s < terms(r); s++, e += Down ? 1 : -1) {
          two[s].v[h] = value(e, r);
          two[s].t[h] = index[e];
        }
      };
      lane(0, p);
      if (nq) lane(1, q);
      for (int s = nq; s < np; s++) {
        two[s].v[1] = 0;
        two[s].t[1] = Z;
      }
      two += np;
    }
  }
  // false: the caller has to go through the stream
  bool byPairs(int which, double* a) {
    Pass& pass = passes[which];
    if (pass.uses < kPairUses) {
      if (++pass.uses < kPairUses) return false;
      const double *l = lv.data(), *lr = lrv.data(), *u = uv.data(),
                   *inv = uinv.data();
      if (which == kFtranL)
        makePass<true>(pass, lrs.data(), lri.data(),
                       [=](int e, int) { return lr[e]; });
      else if (which == kBtranU)
        makePass<true>(pass, us.data(), ui.data(),
                       [=](int e, int p) { return u[e] * inv[p]; });
      else
        makePass<false>(pass, ls.data(), li.data(),
                        [=](int e, int) { return l[e]; });
    }
    const Two* t = pass.two.data();
    for (const Pair *q = pass.pair.data(), *z_ = q + pass.num; q < z_; q++) {
      double x = a[q->p[0]], y = a[q->p[1]];
      for (const Two* end = t + q->num; t < end; t++) {
        x -= t->v[0] * a[t->t[0]];
        y -= t->v[1] * a[t->t[1]];
      }
      a[q->p[0]] = x;
      a[q->p[1]] = y;
    }
    return true;
  }
  // slack-row entries of each active column
  std::vector<int> ss, se, si;
  std::vector<int> sc;     // position of an entry's column, as factored
  bool plainSums = false;  // sums on the slack rows need no MARK
  std::vector<double> sv;
  int stop_ = 0;
  // product-form updates
  std::vector<int> er, es, ei, ers, eri;
  std::vector<uint8_t> etype;
  std::vector<double> ev, einv, erv, g;
  std::vector<int> oss, ose,
      ostop;  // undo log of the slack-row lists, one entry per update
  std::vector<double> Estore;
  double* E = nullptr;  // by row, for BTRAN
  int S_ = 64;          // row stride
  size_t Erows = 0;
  int nup = 0, maxup = 64;
  double etaDense = 0.15;
  void growE(int rows) {
    if ((size_t)rows <= Erows) return;
    Erows = rows + rows / 4 + 64;
    Estore.assign(Erows * S_ + 8, 0.0);
    E = aligned(Estore.data());
  }
  static double* aligned(double* p) {
    return (double*)(((uintptr_t)p + 63) & ~(uintptr_t)63);
  }
  // The same updates by column, for the dense FTRAN. A row gets a slot when an
  // update first has an entry in it, and a column has a value for each slot in
  // use by then. Many rows never get one, so the columns are short and full.
  // They are made when a solve needs them.
  struct Column {
    double inv;      // 1 / pivot
    int pos, slot;   // of the pivot
    int from, to;    // entries in eri of the row that joined, if one did
    int slots;       // in use after this update. Slot 0 is for rows without one
    int first, end;  // values in colVal, none if ei and ev do with less work
  };
  std::vector<Column> cols;
  std::vector<int> slotOf, posOf;  // slot by position and position by slot
  int nslot = 1;
  std::unique_ptr<double[]> colStore;
  std::vector<double> sumStore;
  double *colVal = nullptr, *sums = nullptr;  // sums: zero between solves
  size_t colSize = 0;
  void packUpdates() {
    const size_t most = ((size_t)k0 + maxup + 8) * maxup + 8;
    if (cols.empty() && colSize < most) {
      colSize = most + most / 4;
      colStore.reset(new double[colSize]);
      colVal = aligned(colStore.get());
    }
    int *so = slotOf.data(), *po = posOf.data();
    int num = nslot, end = cols.empty() ? 0 : cols.back().end;
    for (int e = (int)cols.size(); e < (int)er.size(); e++) {
      const int first = end, slot = so[er[e]];
      double* v = colVal + first;
      std::fill_n(v, num, 0.0);
      for (int q = es[e]; q < es[e + 1]; q++) {
        const int p = ei[q];
        int s = so[p];
        if (s == 0) {
          so[p] = s = num++;
          po[s] = p;
        }
        v[s] = ev[q];
      }
      if (4 * (es[e + 1] - es[e]) >= num) {
        end += (num + 7) & ~7;
        std::fill(v + num, colVal + end, 0.0);
      }
      cols.push_back(
          {einv[e], er[e], slot, ers[e], ers[e + 1], num, first, end});
    }
    nslot = num;
  }
  void unpackUpdates(int keep) {  // forget all but the first ones
    if ((int)cols.size() <= keep) return;
    cols.resize(keep);
    const int slots = keep ? cols.back().slots : 1;
    while (nslot > slots) slotOf[posOf[--nslot]] = 0;
  }
  // y += x * v. num is a multiple of eight, and y and v are aligned
  static void addColumn(double* y, const double* v, int num, double x) {
#if defined(__GNUC__)
#if defined(__AVX__)
    typedef double Lanes __attribute__((vector_size(32), may_alias));
#else
    typedef double Lanes __attribute__((vector_size(16), may_alias));
#endif
    const int width = sizeof(Lanes) / sizeof(double);
#pragma GCC unroll 2
    for (int k = 0; k < num; k += 8)
      for (int l = k; l < k + 8; l += width)
        *(Lanes*)(y + l) += *(const Lanes*)(v + l) * x;
#else
    for (int k = 0; k < num; k++) y[k] += v[k] * x;
#endif
  }
  // Apply the updates to a. The terms of a row are summed up from the first
  // update to the last, from zero again after its own pivot, and subtracted at
  // once. Terms that are zero can be left out: a sum starts at 0.0, so it is
  // never -0.0, and adding a zero of either sign keeps its bits.
  void applyUpdates(double* a) {
    if (cols.size() < er.size()) packUpdates();
    double* s = sums;
    const int *so = slotOf.data(), *po = posOf.data();
    for (size_t e = 0; e < cols.size(); e++) {
      const Column& c = cols[e];
      double x = a[c.pos] - s[c.slot];
      for (int q = c.from; q < c.to; q++)
        x -= erv[q] * (a[eri[q]] - s[so[eri[q]]]);
      x *= c.inv;
      a[c.pos] = x;
      s[c.slot] = 0;
      if (x == 0) continue;
      if (c.first < c.end)
        addColumn(s, colVal + c.first, c.end - c.first, x);
      else
        for (int q = es[e]; q < es[e + 1]; q++) s[so[ei[q]]] += ev[q] * x;
    }
#pragma GCC unroll 4
    for (int k = 1; k < nslot; k++) {
      a[po[k]] -= s[k];
      s[k] = 0;
    }
    // Slot 0 and the padding are zero already, unless this solve overflowed.
    // That must not spoil later ones
    s[0] = 0;
    std::fill_n(s + nslot, 8, 0.0);
  }
  // work
  Vec rho, aq, tau, bf;
  std::vector<int> sbuf, tl, tj, tmpi;
  std::vector<double> acc, tv, ta, batch, ox, od, tmpw;
  int nt = 0;
  struct Cand {
    double a, dj, range;
    int j;
  };
  std::vector<Cand> cand;      // those that the step may pass, by group
  std::vector<double> ca, cd;  // all candidates, field by field
  std::vector<int> cj, at, grpv;
  int64_t its = 0;  // pivots, over all solves
  double densA = 0.1, densT = 0.1, densB = 0.1, denseCut = 0.2;
  uint64_t rng = 88172645463325252ull;

  static void setb(uint64_t* b, int s) { b[s >> 6] |= uint64_t{1} << (s & 63); }
  double rnd() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (rng >> 11) * (1.0 / 9007199254740992.0);
  }

  // Geometric scaling by powers of two, only when the entries are spread as
  // HiGHS's test has it
  template <class Int>
  void newScales(const std::vector<Int>& st, const std::vector<Int>& idx,
                 const std::vector<double>& val) {
    scol.assign(n, 1.0);
    srow.assign(m, 1.0);
    const int nz = (int)st[n];
    double mn = INF, mx = 0;
    for (int k = 0; k < nz; k++) {
      const double v = std::fabs(val[k]);
      if (v > 0) {
        mn = std::min(mn, v);
        mx = std::max(mx, v);
      }
    }
    if (mn >= 0.2 && mx <= 5) return;
    std::vector<double> lo1(m), hi1(m);
    for (int pass = 0; pass < 4; pass++) {
      std::fill(lo1.begin(), lo1.end(), INF);
      std::fill(hi1.begin(), hi1.end(), 0.0);
      for (int j = 0; j < n; j++)
        for (Int k = st[j]; k < st[j + 1]; k++) {
          const double v = std::fabs(val[k]) * scol[j];
          lo1[idx[k]] = std::min(lo1[idx[k]], v);
          hi1[idx[k]] = std::max(hi1[idx[k]], v);
        }
      for (int i = 0; i < m; i++)
        srow[i] = hi1[i] > 0 ? 1.0 / std::sqrt(lo1[i] * hi1[i]) : 1.0;
      for (int j = 0; j < n; j++) {
        double a = INF, b = 0;
        for (Int k = st[j]; k < st[j + 1]; k++) {
          const double v = std::fabs(val[k]) * srow[idx[k]];
          a = std::min(a, v);
          b = std::max(b, v);
        }
        scol[j] = b > 0 ? 1.0 / std::sqrt(a * b) : 1.0;
      }
    }
    for (int i = 0; i < m; i++)
      srow[i] = std::exp2(std::round(std::log2(srow[i])));
    for (int j = 0; j < n; j++) {
      double b = 0;
      for (Int k = st[j]; k < st[j + 1]; k++)
        b = std::max(b, std::fabs(val[k]) * srow[idx[k]]);
      scol[j] = b > 0 ? std::exp2(std::round(std::log2(1.0 / b))) : 1.0;
    }
  }
  template <class Int = int>
  void load(int nc, int nr, const std::vector<Int>& st,
            const std::vector<Int>& idx, const std::vector<double>& val,
            const std::vector<double>& cost, const std::vector<double>& cl,
            const std::vector<double>& cu, const std::vector<double>& rl,
            const std::vector<double>& ru, double off) {
    clearE(0);
    n = nc;
    m = nr;
    N = n + m;
    offset = off;
    CAP = m + maxup + 8;
    Z = CAP - 1;
    cs.assign(st.begin(), st.begin() + n + 1);
    const int nz = cs[n];
    newScales(st, idx, val);
    // One pass counts the entries of the rows, the next one scales them and
    // puts them in place
    ci.resize(nz);
    rs.assign(m + 1, 0);
    double least = INF;
    for (int k = 0; k < nz; k++) {
      const int i = (int)idx[k];
      const double v = std::fabs(val[k]);
      ci[k] = i;
      rs[i + 1]++;
      least = v > 0 && v < least ? v : least;
    }
    for (int i = 0; i < m; i++) rs[i + 1] += rs[i];
    cv.resize(nz);
    ri.resize(nz + 4);  // price() reads up to four entries too many
    rv.resize(nz + 4);
    c2r.resize(nz);
    r2c.resize(nz);
    ract.assign(rs.begin(), rs.end() - 1);  // for now the next place in a row
    wfl.assign(N, 1.0);
    for (int j = 0; j < n; j++) {
      double q = 0;
      for (int k = cs[j]; k < cs[j + 1]; k++) {
        const int i = ci[k], p = ract[i]++;
        const double v = val[k] * (scol[j] * srow[i]);
        cv[k] = v;
        ri[p] = j;
        rv[p] = v;
        c2r[k] = p;
        r2c[p] = k;
        q += v * v;
      }
      if (q > 0) wfl[j] = 1.0 / q;
    }
    std::copy(rs.begin(), rs.end() - 1, ract.begin());
    // at most the smallest nonzero entry
    for (const std::vector<double>* scale : {&scol, &srow})
      if (!scale->empty())
        least *= *std::min_element(scale->begin(), scale->end());
    plainSums = least > 1e-19;
    ul = cl;
    uu = cu;
    c.assign(N, 0.0);
    for (int j = 0; j < n; j++) c[j] = cost[j] * scol[j];
    c0 = c;
    lo.resize(N);
    up.resize(N);
    // Within the tolerance in the units of the LP and, as in HEkk, after
    // scaling. With the first alone, a basic variable of a column with large
    // entries could end further outside its bounds than HEkk leaves it
    pt.resize(N);
    for (int j = 0; j < n; j++) {
      lo[j] = cl[j] / scol[j];
      up[j] = cu[j] / scol[j];
      pt[j] = 1e-6 * std::min(1.0, 1.0 / scol[j]);
    }
    for (int i = 0; i < m; i++) {
      lo[n + i] = -ru[i] * srow[i];
      up[n + i] = -rl[i] * srow[i];
      pt[n + i] = 1e-6 * std::min(1.0, srow[i]);
      // from the slack to the activity: exact, since srow is a power of two
      scol.push_back(-1.0 / srow[i]);
    }
    x.assign(N, 0.0);
    d.assign(N, 0.0);
    mv.assign(N, 0);
    pos.assign(N, Z);
    nbl.assign(n, 0);
    nbp.assign(n, -1);
    nnb = 0;
    const int sz = CAP + m;
    bv.assign(sz, -1);
    rowOf.assign(sz, 0);
    rowpos.assign(m, 0);
    xb.assign(sz, 0.0);
    lb.assign(sz, 0.0);
    ub.assign(sz, 0.0);
    w.assign(sz, 1.0);
    inf.assign(sz, 0.0);
    ptb.assign(sz, 1e-6);
    inl.assign(sz, 0);
    il.assign(sz + 1, 0);
    nil = 0;
    na = k0 = 0;
    for (int i = 0; i < m; i++) rowOf[CAP + i] = i;
    B.assign(CAP / 64 + 2, 0);
    B2 = B;
    Lm = B;
    Rm = B;
    rho.init(sz);
    aq.init(sz);
    tau.init(sz);
    bf.init(sz);
    aq.sl.assign(m + 1, 0.0);
    bf.sl = aq.sl;
    // slackRows lists at most each row that was loaded and each entry
    sbuf.resize(std::max<size_t>(2 * sz + 2, (size_t)m + nz + 1));
    tmpi.assign(4 * sz + 8, 0);
    acc.assign(n + 1, 0.0);
    tl.resize(nz + 4);
    tv.resize(nz + 4);
    tj.assign(N + 1, 0);
    ta.assign(N + 1, 0.0);
    cand.resize(N + 1);
    ca.resize(N + 1);
    cd.resize(N + 1);
    cj.resize(N + 1);
    at.resize(N + 1);
    grpv.resize(N + 2);
    ox.assign(N, 0.0);
    od.assign(N, 0.0);
    tmpw.assign(N, 1.0);
    ss.assign(CAP, 0);
    se.assign(CAP, 0);
    cols.clear();
    nslot = 1;
    slotOf.assign(CAP, 0);
    posOf.assign(CAP, 0);
    sumStore.assign(CAP + 16, 0.0);
    sums = aligned(sumStore.data());
    const int stride = (maxup + 7) / 8 * 8;
    if (stride != S_) Erows = 0;
    S_ = stride;
    g.assign(S_ + 8, 0.0);
    er.clear();
    es.assign(1, 0);
    ei.clear();
    lu.setup(m);
    perturbed = false;
    drop(0);
    ver = 0;
    born.resize(maxup + 8);
  }

  // ---------------------------------------------------------------- active
  // columns in front of each row
  void swapRow(int a, int b) {
    if (a == b) return;
    std::swap(ri[a], ri[b]);
    std::swap(rv[a], rv[b]);
    std::swap(r2c[a], r2c[b]);
    c2r[r2c[a]] = a;
    c2r[r2c[b]] = b;
  }
  void activate(int j) {
    if (nbp[j] >= 0) return;
    nbp[j] = nnb;
    nbl[nnb++] = j;
    for (int k = cs[j]; k < cs[j + 1]; k++) swapRow(c2r[k], ract[ci[k]]++);
  }
  void deactivate(int j) {
    const int q = nbp[j];
    if (q < 0) return;
    nbl[q] = nbl[--nnb];
    nbp[nbl[q]] = q;
    nbp[j] = -1;
    for (int k = cs[j]; k < cs[j + 1]; k++) swapRow(c2r[k], --ract[ci[k]]);
  }
  void setActive(int j) {
    if (j < n) {
      if (pos[j] == Z && mv[j] != 0)
        activate(j);
      else
        deactivate(j);
    }
  }

  // ---------------------------------------------------------------- factor
  // The columns cols[0..k) are basic, in this order, on the rows rows[0..k),
  // which have NodeLu::kOpen in rowpos. The slacks of all other rows are basic
  // and in place. Overwrites cols
  bool refactor(int k, int* cols, const int* rows) {
    clearE(0);
    if (!snaps.empty() && snaps.back()->ver == ver) {
      store.emplace_back(ver, std::unique_ptr<Factor>(new Factor()));
      swapFactor(*store.back().second);
      if (!pool.empty()) {
        swapFactor(*pool.back());
        pool.pop_back();
      }
    }
    er.clear();  // E is empty, which load() has to see if this fails
    ver = ++vers;
    HighsWorkClock::add(HighsWorkClock::kNodeLpFactorRow, m);
    us.resize(k + 1);
    ls.resize(k + 1);
    uinv.resize(k);
    ss.resize(CAP);
    se.resize(CAP);
    if ((int)si.size() < cs[n] + 1024) {
      si.resize(cs[n] + 1024);
      sv.resize(si.size());
    }
    int* rc = tmpi.data();
    if (!lu.build(cs.data(), ci.data(), cv.data(), k, cols, rows, rowpos.data(),
                  CAP, si.data(), sv.data(),
                  {rowOf.data(), bv.data(), uinv.data(), ls.data(), us.data(),
                   ss.data(), se.data()},
                  rc))
      return false;
    for (int q = 0; q < nil; q++) inl[il[q]] = 0;
    nil = 0;
    na = k0 = k;
    stop_ = lu.num_s;
    for (Pass& pass : passes) pass.uses = 0;
    for (int p = 0; p < k; p++) place(p, bv[p]);
    // L by row and as a stream; rc has the entries in each row
    const int nl = lu.num_l;
    li.assign(lu.li.data(), lu.li.data() + nl);
    lv.assign(lu.lv.data(), lu.lv.data() + nl);
    lrs.resize(k + 1);
    lri.resize(nl);
    lrv.resize(nl);
    SL.resize(nl);
    lcols.clear();
    lrows.clear();
    Lm.assign(CAP / 64 + 2, 0);
    Rm.assign(CAP / 64 + 2, 0);
    int sum = 0;
    for (int p = 0; p < k; p++) {
      const int num = rc[p];
      lrs[p] = rc[p] = sum;
      sum += num;
      if (num) {
        setb(Rm.data(), p);
        lrows.push_back(p);
      }
    }
    lrs[k] = sum;
    for (int t = 0; t < k; t++) {
      if (ls[t] == ls[t + 1]) continue;
      setb(Lm.data(), t);
      lcols.push_back(t);
      for (int e = ls[t]; e < ls[t + 1]; e++) {
        const int p = li[e], q = rc[p]++;
        const double v = lv[e];
        lri[q] = t;
        lrv[q] = v;
        SL[e] = {p, t, v};
      }
    }
    // the same for U
    const int nu = lu.num_u;
    ui.assign(lu.ui.data(), lu.ui.data() + nu);
    uv.assign(lu.uv.data(), lu.uv.data() + nu);
    urs.resize(k + 1);
    uri.resize(nu);
    urv.resize(nu);
    SU.resize(nu);
    std::fill_n(rc, k, 0);
    for (int e = 0; e < nu; e++) rc[ui[e]]++;
    sum = 0;
    for (int p = 0; p < k; p++) {
      const int num = rc[p];
      urs[p] = rc[p] = sum;
      sum += num;
    }
    urs[k] = sum;
    for (int t = 0; t < k; t++)
      for (int e = us[t]; e < us[t + 1]; e++) {
        const int p = ui[e], q = rc[p]++;
        const double v = uv[e];
        uri[q] = t;
        urv[q] = v;
        SU[e] = {p, t, v * uinv[t]};
      }
    growE(k0 + maxup + 2);
    er.clear();
    es.assign(1, 0);
    ei.clear();
    ev.clear();
    ers.assign(1, 0);
    eri.clear();
    erv.clear();
    einv.clear();
    etype.clear();
    oss.clear();
    ose.clear();
    ostop.clear();
    // four at a time: what is too much belongs to the columns that follow
    sc.resize(stop_ + 3);
    for (int p = 0; p < k; p++)
      for (int e = ss[p]; e < se[p]; e += 4) std::fill_n(&sc[e], 4, p);
    nup = 0;

    return true;
  }
  void place(int p, int v) {
    bv[p] = v;
    pos[v] = p;
    lb[p] = lo[v];
    ub[p] = up[v];
    ptb[p] = pt[v];
  }
  // factor of the basis in force. Slacks that are basic in active positions
  // take their rows back; the other slack rows stay as they are
  bool refactorBasis() {
    if (outOfTime && outOfTime()) return false;
    keep();
    int *cols = sbuf.data(), *rows = cols + CAP;
    int k = 0, num = 0;
    for (int p = 0; p < na; p++) {
      const int v = bv[p];
      tmpw[v] = w[p];
      if (v < n) {
        cols[k++] = v;
        continue;
      }
      const int i = v - n;
      rowpos[i] = CAP + i;
      place(CAP + i, v);
      w[CAP + i] = w[p];
    }
    for (int p = 0; p < na; p++) {
      const int i = rowOf[p];
      if (rowpos[i] >= CAP) continue;
      rowpos[i] = NodeLu::kOpen;
      rows[num++] = i;
    }
    if (k != num || !refactor(k, cols, rows)) return false;
    for (int p = 0; p < na; p++) w[p] = tmpw[bv[p]];
    return true;
  }
  bool refactorNow() {
    if (!refactorBasis()) return false;
    computeDuals();
    for (int j = 0; j < N; j++)
      if (pos[j] == Z) {
        x[j] = side(j);
        setActive(j);
      }
    computePrimal();
    return true;
  }

  // solve with the factor and the updates; right-hand side by position in v,
  // result in place
  void ftran(Vec& v, double& dens) {
    double* a = v.a.data();
    int* ix = v.ix.data();
    int* sb = sbuf.data();
    int ns = 0, nk = 0;
    const bool dense = useStream(dens);
    // A column of A meets few columns of L, however dense the result gets. So L
    // goes by nonzeros in a dense solve too if the right-hand side is sparse.
    // Only zeros are left out then, no tiny values: that has the stream's bits
    const bool sparseL = !dense || 16 * (size_t)v.nz < SL.size();
    uint64_t* b = B.data();
    if (sparseL) {
      for (int k = 0; k < v.nz; k++) {
        const int p = ix[k];
        if (p >= CAP)
          sb[ns++] = p;
        else if (p < k0)
          setb(b, p);
      }
    } else
      for (int k = 0; k < v.nz; k++)
        if (ix[k] >= CAP) sb[ns++] = ix[k];
    const int nw = (k0 >> 6) + 1;
    if (sparseL) {
      const double drop = dense ? 0 : TINY;
      for (int wd = 0; wd < nw; wd++) {
        uint64_t done = 0;
        for (;;) {
          const uint64_t q = b[wd] & Lm[wd] & ~done;
          if (!q) break;
          const int s = __builtin_ctzll(q);
          done |= (uint64_t{2} << s) - 1;
          const int t = wd * 64 + s;
          const double xv = a[t];
          if (std::fabs(xv) <= drop) continue;
          for (int e = ls[t]; e < ls[t + 1]; e++) {
            const int i = li[e];
            a[i] -= lv[e] * xv;
            setb(b, i);
          }
        }
      }
    }
    if (!dense) {
      for (int wd = nw - 1; wd >= 0; wd--)
        while (b[wd]) {
          const int s = 63 - __builtin_clzll(b[wd]);
          b[wd] &= ~(uint64_t{1} << s);
          const int t = wd * 64 + s;
          double xv = a[t];
          if (std::fabs(xv) <= TINY) {
            a[t] = 0;
            continue;
          }
          xv *= uinv[t];
          a[t] = xv;
          ix[nk++] = t;
          for (int e = us[t]; e < us[t + 1]; e++) {
            const int i = ui[e];
            a[i] -= uv[e] * xv;
            setb(b, i);
          }
        }
    } else {
      int end = k0;  // the values from here to k0 are zero
      if (sparseL) {
        int wd = nw;
        while (wd && !b[wd - 1]) wd--;
        end = wd ? 64 * wd - __builtin_clzll(b[wd - 1]) : 0;
        std::fill_n(b, wd, 0);
      } else if (!byPairs(kFtranL, a))
        for (const Ent& e : SL) a[e.i] -= e.v * a[e.t];
      for (int k = us[end] - 1; k >= 0; k--) a[SU[k].i] -= SU[k].v * a[SU[k].t];
      const double* un = uinv.data();
#pragma GCC ivdep
      for (int t = 0; t < end; t++) a[t] *= un[t];
    }
    const int ne = (int)er.size();
    const bool denseUpdates =
        dense && ne && (double)ei.size() > etaDense * na * ne;
    if (dense)
      HighsWorkClock::add(HighsWorkClock::kNodeLpDenseEntry,
                          SL.size() + SU.size() + k0 + na);
    HighsWorkClock::add(HighsWorkClock::kNodeLpUpdateEntry,
                        denseUpdates ? int64_t{na} * ne : (int64_t)ei.size());
    if (denseUpdates)
      applyUpdates(a);
    else
      for (int e = 0; e < ne; e++) {
        const int r = er[e];
        double xr = a[r];
        if (etype[e]) {
          for (int q = ers[e]; q < ers[e + 1]; q++) xr -= erv[q] * a[eri[q]];
          if (std::fabs(xr) <= TINY) {
            a[r] = 0;
            continue;
          }
          if (!dense) ix[nk++] = r;
        } else if (std::fabs(xr) <= TINY)
          continue;
        xr *= einv[e];
        a[r] = xr;
        if (dense)
          for (int q = es[e]; q < es[e + 1]; q++) a[ei[q]] -= ev[q] * xr;
        else
          for (int q = es[e]; q < es[e + 1]; q++) {
            const int i = ei[q];
            double t = a[i];
            ix[nk] = i;
            nk += t == 0;
            t -= ev[q] * xr;
            a[i] = t == 0 ? MARK : t;
          }
      }
    int k2 = 0;
    if (dense)
      k2 = listNonzeros(a, na, ix);
    else
      for (int k = 0; k < nk; k++) {
        const int p = ix[k];
        if (std::fabs(a[p]) > TINY)
          ix[k2++] = p;
        else
          a[p] = 0;
      }
    v.nk = v.nz = k2;
    nsl = ns;
    HighsWorkClock::add(HighsWorkClock::kNodeLpSparseEntry, k2);
    dens += 0.1 * (k2 / (na + 1.0) - dens);
  }
  int nsl = 0;  // slack-row entries that were loaded, listed in sbuf
  // Subtracts the columns at the active positions of v, times their values, on
  // the slack rows. Lists the rows in sbuf, first those that were loaded, then
  // the others as they are first touched, and returns how many it has listed.
  //
  // With plainSums an exact zero needs no MARK: the next term would round it
  // away, because a term is above 1e-33. That term lists its row once more.
  int slackRows(Vec& v) {
    return plainSums ? slackRows<true>(v) : slackRows<false>(v);
  }
  template <bool Plain>
  int slackRows(Vec& v) {
    double* a = v.a.data();
    const int *ix = v.ix.data(), *row = si.data();
    const double* val = sv.data();
    int* sb = sbuf.data();
    size_t ns = nsl;
    for (int k = 0; k < v.nk; k++) {
      const int p = ix[k];
      const double f = -a[p];  // t + s * -x has the bits of t - s * x
      for (int e = ss[p], z_ = se[p]; e < z_; e++) {
        const int i = row[e];
        sb[ns] = i;
        uint64_t bits;  // no zero is negative here
        std::memcpy(&bits, a + i, 8);
        ns += bits == 0;
        const double t = a[i] + val[e] * f;
        a[i] = Plain || t != 0 ? t : MARK;
      }
    }
    return (int)ns;
  }
  // Moves the values on the first num rows in sbuf from v.a to v.sl, without
  // the tiny ones, and lists their rows in v.ix. A row that comes again is zero
  // by then
  void packSlacks(Vec& v, int num) {
    double *a = v.a.data(), *sl = v.sl.data();
    int* ix = v.ix.data() + v.nk;
    const int* sb = sbuf.data();
    size_t nz = 0;
    for (int k = 0; k < num; k++) {
      const int i = sb[k];
      const double t = a[i];
      a[i] = 0;
      ix[nz] = i;
      sl[nz] = t;
      nz += std::fabs(t) > TINY;
    }
    v.nz = v.nk + (int)nz;
  }
  // zeroes the values of a[0..num) with |value| <= TINY and lists the other
  // positions in ascending order; returns how many. ix has room for num
  static int listNonzeros(double* a, int num, int* ix) {
    size_t nz = 0;
    int p = 0;
#if defined(__SSE2__)
    // four values at a time, without a branch on them: the places of the set
    // bits of the comparison, and how many are set
    alignas(16) static const int place[16][4] = {
        {0, 0, 0, 0}, {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, 0, 0},
        {2, 0, 0, 0}, {0, 2, 0, 0}, {1, 2, 0, 0}, {0, 1, 2, 0},
        {3, 0, 0, 0}, {0, 3, 0, 0}, {1, 3, 0, 0}, {0, 1, 3, 0},
        {2, 3, 0, 0}, {0, 2, 3, 0}, {1, 2, 3, 0}, {0, 1, 2, 3}};
    static const size_t count[16] = {0, 1, 1, 2, 1, 2, 2, 3,
                                     1, 2, 2, 3, 2, 3, 3, 4};
    __m128i first = _mm_setzero_si128();
    for (; p + 4 <= num; p += 4) {
#if defined(__AVX2__)
      const __m256d v = _mm256_loadu_pd(a + p);
      const __m256d keep =
          _mm256_cmp_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.0), v),
                        _mm256_set1_pd(TINY), _CMP_GT_OQ);
      _mm256_storeu_pd(a + p, _mm256_and_pd(v, keep));
      const size_t bits = _mm256_movemask_pd(keep);
#else
      const __m128d sign = _mm_set1_pd(-0.0), tiny = _mm_set1_pd(TINY);
      const __m128d v = _mm_loadu_pd(a + p), w = _mm_loadu_pd(a + p + 2);
      const __m128d keepv = _mm_cmpgt_pd(_mm_andnot_pd(sign, v), tiny);
      const __m128d keepw = _mm_cmpgt_pd(_mm_andnot_pd(sign, w), tiny);
      _mm_storeu_pd(a + p, _mm_and_pd(v, keepv));
      _mm_storeu_pd(a + p + 2, _mm_and_pd(w, keepw));
      const size_t bits = _mm_movemask_ps(
          _mm_shuffle_ps(_mm_castpd_ps(keepv), _mm_castpd_ps(keepw), 0x88));
#endif
      // nz <= p, so all four stay inside ix, also those that don't count
      _mm_storeu_si128(
          (__m128i*)(ix + nz),
          _mm_add_epi32(first, _mm_load_si128((const __m128i*)place[bits])));
      nz += count[bits];
      first = _mm_add_epi32(first, _mm_set1_epi32(4));
    }
#endif
    for (; p < num; p++) {
      const bool keep = std::fabs(a[p]) > TINY;
      ix[nz] = p;
      nz += keep;
      if (!keep) a[p] = 0;
    }
    return (int)nz;
  }

  // What btran does before the factor: the right-hand side for row p of B^{-1}
  // and the first num updates, from the last one back. The result is in rho.a,
  // at the positions rho.ix[0..returned value)
  int btranUpdates(int p, int num) {
    double* a = rho.a.data();
    int* ix = rho.ix.data();
    int nk = 0;
    if (p >= CAP) {
      const int i = p - CAP;
      for (int q = ract[i]; q < rs[i + 1]; q++) {
        const int l = pos[ri[q]];
        if (l != Z) {
          a[l] = -rv[q];
          ix[nk++] = l;
        }
      }
    } else {
      a[p] = 1;
      ix[nk++] = p;
    }
    if (num == 0) return nk;
    // Whole blocks of eight updates: a loop that ends anywhere costs a branch
    // miss. What the blocks add to the sums from e on is never read
    double* G = aligned(g.data());
    const int blocks = (num + 7) & ~7;
    for (int k = 0; k < nk; k++)
      addColumn(G, E + (size_t)ix[k] * S_, blocks, a[ix[k]]);
    for (int e = num - 1; e >= 0; e--) {
      const int r = er[e], before = (e + 7) & ~7;
      const double old = a[r], s = G[e];
      if (old == 0 && s == 0) continue;
      double nw = (old - s) * einv[e];
      if (std::fabs(nw) <= TINY) nw = 0;
      ix[nk] = r;
      nk += old == 0;
      a[r] = nw == 0 ? MARK : nw;
      addColumn(G, E + (size_t)r * S_, before, nw - old);
      if (etype[e] && nw != 0)
        for (int q = ers[e]; q < ers[e + 1]; q++) {
          const int l = eri[q];
          const double dv = -erv[q] * nw;
          double t = a[l];
          ix[nk] = l;
          nk += t == 0;
          t += dv;
          a[l] = t == 0 ? MARK : t;
          addColumn(G, E + (size_t)l * S_, before, dv);
        }
    }
    std::fill_n(G, blocks, 0.0);
    return nk;
  }
  // The work of a btran whose updates leave nk positions. The search reads the
  // clock, so InverseRows counts each row as if it were solved alone
  void countBtran(int nk, bool dense) const {
    HighsWorkClock::add(HighsWorkClock::kNodeLpUpdateEntry,
                        int64_t{nk} * (int64_t)er.size());
    if (dense)
      HighsWorkClock::add(HighsWorkClock::kNodeLpDenseEntry,
                          SL.size() + SU.size() + k0);
  }
  // row p of B^{-1} by position (= by row); returns its squared norm
  double btran(int p) {
    double* a = rho.a.data();
    int* ix = rho.ix.data();
    uint64_t *b = B.data(), *b2 = B2.data();
    const bool S = p >= CAP;
    const int nk = btranUpdates(p, (int)er.size());
    // joined rows are final; the others go through the factor
    int out = 0;
    double nrm = 0;
    const bool dense = useStream(densB);
    countBtran(nk, dense);
    int start = k0;
    for (int k = 0; k < nk; k++) {
      const int l = ix[k];
      if (l >= k0) {
        const double v = a[l];
        if (std::fabs(v) > TINY) {
          sbuf[out++] = l;
          nrm += v * v;
        } else
          a[l] = 0;
        continue;
      }
      if (dense)
        start = std::min(start, l);
      else
        setb(b, l);
    }
    const int nw = (k0 >> 6) + 1;
    int kk = 0;
    if (!dense) {
      for (int wd = 0; wd < nw; wd++)
        while (b[wd]) {
          const int t = wd * 64 + __builtin_ctzll(b[wd]);
          b[wd] &= b[wd] - 1;
          double yv = a[t];
          if (std::fabs(yv) <= TINY) {
            a[t] = 0;
            continue;
          }
          yv *= uinv[t];
          a[t] = yv;
          setb(b2, t);
          for (int e = urs[t]; e < urs[t + 1]; e++) {
            const int i = uri[e];
            a[i] -= urv[e] * yv;
            setb(b, i);
          }
        }
      for (int wd = nw - 1; wd >= 0; wd--) {
        uint64_t done = 0;
        for (;;) {
          const uint64_t q = b2[wd] & Rm[wd] & ~done;
          if (!q) break;
          const int s = 63 - __builtin_clzll(q);
          done |= ~((uint64_t{1} << s) - 1);
          const int t = wd * 64 + s;
          const double yv = a[t];
          for (int e = lrs[t]; e < lrs[t + 1]; e++) {
            const int i = lri[e];
            a[i] -= lrv[e] * yv;
            setb(b2, i);
          }
        }
      }
      for (int wd = 0; wd < nw; wd++) {
        uint64_t q = b2[wd];
        b2[wd] = 0;
        while (q) {
          const int t = wd * 64 + __builtin_ctzll(q);
          q &= q - 1;
          const double v = a[t];
          if (std::fabs(v) > TINY) {
            ix[kk++] = t;
            nrm += v * v;
          } else
            a[t] = 0;
        }
      }
    } else {
      const double* un = uinv.data();
#pragma GCC ivdep
      for (int t = start; t < k0; t++) a[t] *= un[t];
      const Ent* p = SU.data();
      if (!byPairs(kBtranU, a))
        for (const Ent *e = p + us[start], *z_ = p + SU.size(); e < z_; e++)
          a[e->t] -= e->v * a[e->i];
      p = SL.data();
      if (!byPairs(kBtranL, a))
        for (const Ent* e = p + SL.size(); e != p;) {  // L can be empty
          e--;
          a[e->t] -= e->v * a[e->i];
        }
#if defined(__SSE2__)
      kk = listNonzeros(a, k0, ix);
#pragma GCC unroll 4
      for (int k = 0; k < kk; k++) {
        const double v = a[ix[k]];
        nrm += v * v;
      }
#else
      // without vectors, listing and summing in one loop is quicker
      for (int t = 0; t < k0; t++) {
        const double v = a[t];
        const bool keep = std::fabs(v) > TINY;
        ix[kk] = t;
        kk += keep;
        if (keep)
          nrm += v * v;
        else
          a[t] = 0;
      }
#endif
    }
    for (int k = 0; k < out; k++) ix[kk++] = sbuf[k];
    rho.nk = kk;
    densB += 0.1 * (kk / (na + 1.0) - densB);
    if (S) {
      a[p] = 1;
      ix[kk++] = p;
      nrm += 1;
    }
    rho.nz = kk;
    return nrm;
  }

  // the variable at position r gives way to the one whose column is in aq;
  // returns the position of the new variable
  int updateFactor(int r, double alpha) {
    const double* a = aq.a.data();
    const int* ix = aq.ix.data();
    const int e = (int)er.size();
    int np = r;
    if (r >= CAP) {
      const int i = r - CAP;
      np = na++;
      for (int q = ract[i]; q < rs[i + 1]; q++) {
        const int l = pos[ri[q]];
        if (l == Z) continue;
        eri.push_back(l);
        erv.push_back(rv[q]);
        int s = ss[l], t = --se[l];
        for (; s <= t; s++)
          if (si[s] == r) {
            std::swap(si[s], si[t]);
            std::swap(sv[s], sv[t]);
            break;
          }
      }
      rowpos[i] = np;
      rowOf[np] = i;
      etype.push_back(1);
      inf[r] = 0;
      oss.push_back(0);
      ose.push_back(0);
    } else {
      etype.push_back(0);
      oss.push_back(ss[r]);
      ose.push_back(se[r]);
    }
    ostop.push_back(stop_);
    ers.push_back((int)eri.size());
    er.push_back(np);
    born[e] = ++births;
    einv.push_back(1.0 / alpha);
    for (int k = 0; k < aq.nk; k++) {
      const int p = ix[k];
      if (p == r) continue;
      ei.push_back(p);
      ev.push_back(a[p]);
      E[(size_t)p * S_ + e] = a[p];
    }
    es.push_back((int)ei.size());
    nup++;
    return np;
  }
  // ---------------------------------------------------------------- snapshots
  struct Factor {
    std::vector<int> us, ui, urs, uri, ls, li, lrs, lri, lcols, lrows, ss, se,
        si, sc, er, es, ei, ers, eri, oss, ose, ostop, rowOf;
    std::vector<double> uv, uinv, urv, lv, lrv, sv, ev, einv, erv;
    std::vector<uint64_t> Lm, Rm;
    std::vector<Ent> SL, SU;
    Pass passes[kPasses];
    std::vector<uint8_t> etype;
    int k0 = 0, na = 0, nup = 0, stop_ = 0;
    size_t bytes() const {
      size_t sum = 0;
      for (const auto* v :
           {&us, &ui, &urs, &uri, &ls, &li, &lrs, &lri, &lcols, &lrows, &ss,
            &se, &si, &sc, &er, &es, &ei, &ers, &eri, &oss, &ose, &ostop,
            &rowOf})
        sum += v->capacity() * sizeof(int);
      for (const auto* v : {&uv, &uinv, &urv, &lv, &lrv, &sv, &ev, &einv, &erv})
        sum += v->capacity() * sizeof(double);
      for (const Pass& pass : passes)
        sum += pass.pair.bytes() + pass.two.bytes();
      return sum + (SL.capacity() + SU.capacity()) * sizeof(Ent);
    }
  };
  // a column before its bounds change
  struct Change {
    int j;
    int8_t mv;
    double x, d, l, u;
  };
  // The rest of the state follows from this: the bounds from the changes since,
  // xb from x, and the slacks that are basic in place from the factor
  struct Snap {
    int ver, nup, na;
    bool feasible, copied;
    double z;
    std::vector<uint8_t> stat;  // 1 if basic
    std::vector<int> pos, bv;
    std::vector<int8_t> mv;
    std::vector<double> x, d, w;
    std::vector<Change> log;  // until the next snapshot
    size_t bytes() const {
      return stat.capacity() + mv.capacity() +
             (pos.capacity() + bv.capacity()) * sizeof(int) +
             (x.capacity() + d.capacity() + w.capacity()) * sizeof(double) +
             log.capacity() * sizeof(Change);
    }
  };
  std::vector<std::unique_ptr<Snap>> snaps, freeSnaps;
  std::vector<std::pair<int, std::unique_ptr<Factor>>> store;
  std::vector<std::unique_ptr<Factor>> pool;
  int ver = 0, vers = 0;
  // The updates are numbered as they are made, over all factors. born has the
  // last number given at each place. In a factor that came back from the store
  // the update there can be older, but not younger
  std::vector<int64_t> born;
  int64_t births = 0;
  int maxSnaps = 1000000;
  size_t maxStoreBytes = std::numeric_limits<size_t>::max();  // of all four
  double shiftTol = 1e-9;
  void swapFactor(Factor& f) {
    us.swap(f.us);
    ui.swap(f.ui);
    urs.swap(f.urs);
    uri.swap(f.uri);
    ls.swap(f.ls);
    li.swap(f.li);
    lrs.swap(f.lrs);
    lri.swap(f.lri);
    lcols.swap(f.lcols);
    lrows.swap(f.lrows);
    ss.swap(f.ss);
    se.swap(f.se);
    si.swap(f.si);
    sc.swap(f.sc);
    er.swap(f.er);
    es.swap(f.es);
    ei.swap(f.ei);
    ers.swap(f.ers);
    eri.swap(f.eri);
    oss.swap(f.oss);
    ose.swap(f.ose);
    ostop.swap(f.ostop);
    uv.swap(f.uv);
    uinv.swap(f.uinv);
    urv.swap(f.urv);
    lv.swap(f.lv);
    lrv.swap(f.lrv);
    sv.swap(f.sv);
    ev.swap(f.ev);
    einv.swap(f.einv);
    erv.swap(f.erv);
    Lm.swap(f.Lm);
    Rm.swap(f.Rm);
    SL.swap(f.SL);
    SU.swap(f.SU);
    std::swap(passes, f.passes);
    etype.swap(f.etype);
    std::swap(k0, f.k0);
    std::swap(na, f.na);
    std::swap(nup, f.nup);
    std::swap(stop_, f.stop_);
    if (f.rowOf.size() != (size_t)CAP) f.rowOf.resize(CAP);
    std::swap_ranges(f.rowOf.begin(), f.rowOf.end(), rowOf.begin());
  }
  void clearE(int from_) {
    unpackUpdates(from_);
    if (Erows)
      for (int e = from_; e < (int)er.size(); e++)
        for (int q = es[e]; q < es[e + 1]; q++) E[(size_t)ei[q] * S_ + e] = 0;
  }
  // Statuses as HighsBasisStatus. A nonbasic variable that is fixed has mv = 0,
  // and the slack of a row is minus its activity
  void status(uint8_t* st) const {
    // For loops that are vectorised: no members, which a byte can alias, and
    // the positions apart from the bytes
    const int* at = pos.data();
    const int8_t* move = mv.data();
    const int none = Z, first = n, num = N;
    for (int j = 0; j < first; j++)
      st[j] = move[j] == 2 ? 3 : move[j] == -1 ? 2 : 0;
    for (int j = first; j < num; j++)
      st[j] = move[j] == 2 ? 3 : move[j] == 1 ? 2 : 0;
    for (int j = 0; j < num; j++) {
      const uint8_t nonbasic = st[j];
      st[j] = at[j] != none ? 1 : nonbasic;
    }
  }
  void drop(size_t k) {  // keep k snapshots
    while (snaps.size() > k) {
      freeSnaps.push_back(std::move(snaps.back()));
      snaps.pop_back();
    }
    while (!store.empty() &&
           (snaps.empty() || store.back().first > snaps.back()->ver)) {
      if (pool.size() < 4) pool.push_back(std::move(store.back().second));
      store.pop_back();
    }
  }
  size_t storeBytes() const {
    size_t sum = 0;
    for (const auto& f : store) sum += f.second->bytes();
    for (const auto& s : snaps) sum += s->bytes();
    for (const auto& s : freeSnaps) sum += s->bytes();
    for (const auto& f : pool) sum += f->bytes();
    return sum;
  }
  void snapshot(const uint8_t* stat) {
    // The oldest goes when there are too many, or when they and their factors
    // take too much and nothing kept for reuse is left to free. A factor goes
    // with its last snapshot; the newest one stays
    while ((!pool.empty() || freeSnaps.size() > 1) &&
           storeBytes() > maxStoreBytes) {
      if (!pool.empty())
        pool.pop_back();
      else
        freeSnaps.pop_back();
    }
    while ((int)snaps.size() >= maxSnaps ||
           (snaps.size() > 1 && storeBytes() > maxStoreBytes)) {
      if (freeSnaps.empty()) freeSnaps.push_back(std::move(snaps.front()));
      snaps.erase(snaps.begin());
      while (!store.empty() && store.front().first < snaps.front()->ver)
        store.erase(store.begin());
    }
    std::unique_ptr<Snap> q;
    if (freeSnaps.empty())
      q.reset(new Snap());
    else {
      q = std::move(freeSnaps.back());
      freeSnaps.pop_back();
    }
    Snap& s = *q;
    s.ver = ver;
    s.nup = nup;
    s.na = na;
    s.z = z;
    s.feasible = nil == 0;
    s.copied = false;
    s.stat.assign(stat, stat + N);
    s.log.clear();
    for (int p = 0; p < na; p++) x[bv[p]] = xb[p];
    for (int i = 0; i < m; i++) {
      const double basic = xb[CAP + i], nonbasic = x[n + i];
      x[n + i] = rowpos[i] >= CAP ? basic : nonbasic;
    }
    snaps.push_back(std::move(q));
  }
  // A new snapshot is only a mark. The state is copied when it is about to
  // change: whatever changes the basis, duals or weights calls this first. New
  // bounds alone do not, since the log has all that hot() changes. About half
  // of the marks never need a copy: the search goes back further, or the next
  // LP ends at the same basis, and then find() returns the later snapshot
  void keep() {
    if (snaps.empty() || snaps.back()->copied) return;
    Snap& s = *snaps.back();
    s.copied = true;
    s.pos = pos;
    s.mv = mv;
    s.x = x;
    s.d = d;
    s.bv.assign(bv.begin(), bv.begin() + na);
    s.w.assign(w.begin(), w.begin() + na);
    s.w.insert(s.w.end(), w.begin() + CAP, w.end());
    for (size_t e = s.log.size(); e-- > 0;) {
      const Change& q = s.log[e];
      s.mv[q.j] = q.mv;
      s.x[q.j] = q.x;
      s.d[q.j] = q.d;
    }
  }
  void logBounds(int j) {
    if (!snaps.empty())
      snaps.back()->log.push_back({j, mv[j], x[j], d[j], ul[j], uu[j]});
  }
  int find(const uint8_t* stat) const {
    int k = (int)snaps.size() - 1;
    while (k >= 0 && std::memcmp(snaps[k]->stat.data(), stat, N)) k--;
    return k;
  }
  // false: the stored factor does not fit the snapshot, and the kernel has to
  // be loaded again
  bool restore(int k) {
    if (k + 1 == (int)snaps.size()) keep();
    const Snap& s = *snaps[k];
    if (!s.copied) return false;  // find() returns the later one instead
    for (int q = (int)snaps.size() - 1; q >= k; q--) {
      std::vector<Change>& log = snaps[q]->log;
      for (; !log.empty(); log.pop_back()) {
        const int j = log.back().j;
        ul[j] = log.back().l;
        uu[j] = log.back().u;
        lo[j] = ul[j] / scol[j];
        up[j] = uu[j] / scol[j];
      }
    }
    drop(k + 1);
    if (s.ver != ver) {
      clearE(0);
      Factor& f =
          *store.back().second;  // the newest stored factor is this snapshot's
      swapFactor(f);
      if (pool.size() < 4) pool.push_back(std::move(store.back().second));
      store.pop_back();
      ver = s.ver;
      for (int i = 0; i < m; i++) rowpos[i] = CAP + i;
      for (int p = 0; p < na; p++) rowpos[rowOf[p]] = p;
      growE(k0 + maxup + 2);
      for (int e = 0; e < s.nup; e++)
        for (int q = es[e]; q < es[e + 1]; q++)
          E[(size_t)ei[q] * S_ + e] = ev[q];
    } else
      clearE(s.nup);
    for (int e = (int)er.size() - 1; e >= s.nup; e--) {
      const int np = er[e];
      ss[np] = oss[e];
      se[np] = ose[e];
      stop_ = ostop[e];
      if (etype[e]) {
        rowpos[rowOf[np]] = CAP + rowOf[np];
        na--;
        for (int q = ers[e]; q < ers[e + 1]; q++) se[eri[q]]++;
      }
    }
    if ((int)er.size() > s.nup) {
      er.resize(s.nup);
      einv.resize(s.nup);
      etype.resize(s.nup);
      oss.resize(s.nup);
      ose.resize(s.nup);
      ostop.resize(s.nup);
      es.resize(s.nup + 1);
      ei.resize(es.back());
      ev.resize(es.back());
      ers.resize(s.nup + 1);
      eri.resize(ers.back());
      erv.resize(ers.back());
    }
    nup = s.nup;
    if (na != s.na) return false;
    if (perturbed || shifted > 0) {
      c = c0;
      perturbed = false;
      shifted = 0;
    }
    pos = s.pos;
    mv = s.mv;
    x = s.x;
    d = s.d;
    std::copy(s.w.begin(), s.w.begin() + na, w.begin());
    std::copy(s.w.begin() + na, s.w.end(), w.begin() + CAP);
    z = s.z;
    for (int q = 0; q < nil; q++) inl[il[q]] = 0;
    nil = 0;
    for (int p = 0; p < na; p++) {
      const int v = s.bv[p];
      place(p, v);
      xb[p] = x[v];
      inf[p] = 0;
    }
    std::copy(x.begin() + n, x.end(), xb.begin() + CAP);
    std::fill(inf.begin() + CAP, inf.end(), 0.0);
    if (!s.feasible) {
      for (int p = 0; p < na; p++) setInf(p);
      for (int i = 0; i < m; i++)
        if (rowpos[i] >= CAP) setInf(CAP + i);
    }
    for (int j = 0; j < n; j++) {
      const bool basic = pos[j] != Z, fixed = mv[j] == 0, active = nbp[j] >= 0;
      if (active == (basic | fixed)) setActive(j);
    }
    return true;
  }
  // bounds by difference with the ones in force
  void setBounds(const double* L, const double* U) {
    chg.clear();
    nl_.clear();
    nu_.clear();
    for (int first = 0; first < n; first += 64) {
      const int last = std::min(first + 64, n);
      const size_t size = (last - first) * sizeof(double);
      if (!std::memcmp(&ul[first], L + first, size) &&
          !std::memcmp(&uu[first], U + first, size))
        continue;
      for (int j = first; j < last; j++)
        if (ul[j] != L[j] || uu[j] != U[j]) {
          logBounds(j);
          chg.push_back(j);
          nl_.push_back(L[j]);
          nu_.push_back(U[j]);
          ul[j] = L[j];
          uu[j] = U[j];
        }
    }
    hot((int)chg.size(), chg.data(), nl_.data(), nu_.data());
  }
  std::vector<int> chg;
  std::vector<double> nl_, nu_;

  // slack-row entries of the column that enters at position p
  void newColumn(int p, int q) {
    ss[p] = stop_;
    if (q < n) {
      if (stop_ + cs[q + 1] - cs[q] > (int)si.size()) {
        si.resize(2 * si.size());
        sv.resize(si.size());
      }
      for (int k = cs[q]; k < cs[q + 1]; k++) {
        const int l = rowpos[ci[k]];
        if (l >= CAP) {
          si[stop_] = l;
          sv[stop_++] = cv[k];
        }
      }
    }
    se[p] = stop_;
  }
  void addTo(Vec& v, int j, double f) {  // v += f * column j
    double* a = v.a.data();
    int* ix = v.ix.data();
    int nz = v.nz;
    if (j < n) {
      for (int e = cs[j]; e < cs[j + 1]; e++) {
        const int i = rowpos[ci[e]];
        double t = a[i];
        ix[nz] = i;
        nz += t == 0;
        t += cv[e] * f;
        a[i] = t == 0 ? MARK : t;
      }
    } else {
      const int i = rowpos[j - n];
      double t = a[i];
      ix[nz] = i;
      nz += t == 0;
      t += f;
      a[i] = t == 0 ? MARK : t;
    }
    v.nz = nz;
  }

  // ---------------------------------------------------------------- values
  // from scratch
  double side(int j) {
    const double l = lo[j], u = up[j];
    if (l == u) {
      mv[j] = 0;
      return l;
    }
    const bool fl = l > -INF, fu = u < INF;
    if (fl && fu) {
      if (d[j] > dtol)
        mv[j] = 1;
      else if (d[j] < -dtol)
        mv[j] = -1;
      else if (mv[j] != -1)
        mv[j] = 1;
      return mv[j] == 1 ? l : u;
    }
    if (fl) {
      mv[j] = 1;
      if (d[j] < -dtol) shift(j);
      return l;
    }
    if (fu) {
      mv[j] = -1;
      if (d[j] > dtol) shift(j);
      return u;
    }
    mv[j] = 2;
    if (std::fabs(d[j]) > dtol) shift(j);
    return 0;
  }
  double shifted = 0;
  void shift(int j) {
    c[j] -= d[j];
    d[j] = 0;
    perturbed = true;
  }
  void setInf(int p) {
    const double v = xb[p], q = std::max(lb[p] - v, v - ub[p]);
    const double f = q > ptb[p] ? q * q : 0;
    inf[p] = f;
    if (f > 0 && !inl[p]) {
      inl[p] = 1;
      il[nil++] = p;
    }
  }
  // The same for the positions at(0..num-1), without a branch on what is
  // infeasible, which can't be foreseen
  template <class At>
  void setInfs(int num, At at) {
    const double *x_ = xb.data(), *l_ = lb.data(), *u_ = ub.data(),
                 *tol = ptb.data();
    double* f_ = inf.data();
    uint8_t* listed = inl.data();
    int* list = il.data();
    size_t end = nil;
    for (int k = 0; k < num; k++) {
      const int p = at(k);
      const double v = x_[p], q = std::max(l_[p] - v, v - u_[p]), qq = q * q;
      const double f = q > tol[p] ? qq : 0;
      const bool out = f > 0;
      f_[p] = f;
      list[end] = p;
      end += out & !listed[p];
      listed[p] |= out;
    }
    nil = (int)end;
  }
  void computePrimal() {
    double* a = aq.a.data();
    // First lists, without a branch on what is basic or zero, then the loops
    int* list = tj.data();
    const int *at = pos.data(), *row = rowpos.data(), none = Z, end = n;
    const double* value = x.data();
    size_t num = 0;
    for (int j = 0; j < end; j++) {
      list[num] = j;
      num += (at[j] == none) & (value[j] != 0);
    }
    for (size_t t = 0; t < num; t++) {
      const int j = list[t];
      const double v = value[j];
      for (int k = cs[j]; k < cs[j + 1]; k++) a[row[ci[k]]] -= cv[k] * v;
    }
    for (int p = 0; p < na; p++) {
      const int j = n + rowOf[p];
      if (at[j] == none) a[p] -= value[j];
    }
    int* ix = aq.ix.data();
    num = 0;
    for (int i = 0; i < m; i++) {
      ix[num] = row[i];
      num += a[row[i]] != 0;
    }
    aq.nz = (int)num;
    double dn = 1;
    ftran(aq, dn);
    slackRows(aq);
    for (int k = 0; k < nil; k++) inl[il[k]] = 0;
    nil = 0;
    std::copy_n(a, na, xb.data());
    setInfs(na, [](int p) { return p; });
    num = 0;
    for (int i = 0; i < m; i++) {
      list[num] = CAP + i;
      num += row[i] >= CAP;
    }
    for (size_t t = 0; t < num; t++) {
      const double v = a[list[t]];
      xb[list[t]] = std::fabs(v) > TINY ? v : 0.0;
    }
    setInfs((int)num, [=](int k) { return list[k]; });
    std::fill_n(a + CAP, m, 0.0);
    aq.clear();
    // Terms that are zero don't change the sum, and most are
    const double* dual = d.data();
    double* term = ta.data();
    num = 0;
    for (int j = 0; j < N; j++) {
      const double t = dual[j] * value[j];
      term[num] = t;
      num += (at[j] == none) & (t != 0);
    }
    z = offset;
    for (size_t t = 0; t < num; t++) z += term[t];
  }
  void computeDuals() {
    // The dual value of a row whose slack is basic in place is the cost of that
    // slack. That is zero until a shift or a perturbation changes it
    for (int j = 0; j < n; j++) d[j] = c[j];
    for (int i = 0; i < m; i++) {
      const double cost = c[n + i];
      const bool inPlace = rowpos[i] >= CAP;
      d[n + i] = inPlace ? 0 : cost;
      if (!inPlace || cost == 0) continue;
      for (int q = rs[i]; q < rs[i + 1]; q++) d[ri[q]] -= rv[q] * cost;
    }
    double* y = tau.a.data();
    for (int p = 0; p < na; p++) y[p] = d[bv[p]];
    for (int e = (int)er.size() - 1; e >= 0; e--) {
      double s = y[er[e]];
      for (int q = es[e]; q < es[e + 1]; q++) s -= ev[q] * y[ei[q]];
      s *= einv[e];
      y[er[e]] = s;
      if (etype[e])
        for (int q = ers[e]; q < ers[e + 1]; q++) y[eri[q]] -= erv[q] * s;
    }
    for (int t = 0; t < k0; t++) {
      double v = y[t];
      if (v == 0) continue;
      v *= uinv[t];
      y[t] = v;
      for (int e = urs[t]; e < urs[t + 1]; e++) y[uri[e]] -= urv[e] * v;
    }
    for (int s = (int)lrows.size() - 1; s >= 0; s--) {
      const int t = lrows[s];
      const double v = y[t];
      if (v != 0)
        for (int e = lrs[t]; e < lrs[t + 1]; e++) y[lri[e]] -= lrv[e] * v;
    }
    for (int p = 0; p < na; p++) {
      const double v = y[p];
      y[p] = 0;
      if (v == 0) continue;
      const int i = rowOf[p];
      d[n + i] = c[n + i] - v;
      for (int q = rs[i]; q < rs[i + 1]; q++) d[ri[q]] -= rv[q] * v;
    }
    for (int p = 0; p < na; p++) d[bv[p]] = 0;
  }
  // ------------------------------------------------- weights from scratch
  // The weight of a basic variable is the squared norm of its row of B^{-1},
  // added up from the last pivot to the first. Rows that pass much the same
  // pivots form a group. A group follows the pattern of U and L once, and lists
  // for each pivot what is subtracted there, in the order of the pass. Then
  // kRun of its rows at a time are solved side by side, and the values of a
  // pivot stay in registers until they are final.
  // No weight depends on the groups: a row reads no values of another one, and
  // where only others have entries it subtracts and adds zeros.
#if defined(__GNUC__) && defined(__AVX__)
  typedef double Lanes __attribute__((vector_size(32), may_alias));
#elif defined(__GNUC__)
  typedef double Lanes __attribute__((vector_size(16), may_alias));
#else
  typedef double Lanes;
#endif
  enum : int {
    kRegs = 8,
    kRun = kRegs * sizeof(Lanes) / sizeof(double),
    kGroup = 64
  };
  struct Term {  // v times the values from at on
    double v;
    int64_t at;
  };
  struct Stop {              // a pivot in the pass through U or L
    int t, from;             // from: where its values are before the pass
    const Term *term, *end;  // what is subtracted from them
  };
  struct WeightRow {
    int p, begin, end;  // position, and its right-hand side in rhs
    int place[2];       // of the first pivot in U and of the last one in L
  };
  std::vector<WeightRow> todo, todo2, ones;
  std::vector<Term> rhs, terms;
  std::vector<Stop> stops;
  std::vector<int> last;  // pivot that a pivot reaches in U
  std::vector<int> placeU, placeL, slot, fillU, fillL;

  // Gives the pivots in B, and those that they reach up through U or down
  // through L, the slots from num on, and returns the end of the slots. The
  // terms of a pivot begin at begin, and the next one goes to fill. U leaves
  // its pivots in B for L, which clears them
  template <bool Up>
  int reach(int num, const int* start, const int* index, const double* value,
            const int* begin, int* fill, Term* term) {
    uint64_t* b = B.data();
    const int nw = (k0 >> 6) + 1;
    for (int k = 0; k < nw; k++) {
      const int wd = Up ? k : nw - 1 - k;
      uint64_t left = b[wd];
      while (left) {
        const int s = Up ? __builtin_ctzll(left) : 63 - __builtin_clzll(left);
        left ^= uint64_t{1} << s;
        const int t = wd * 64 + s, at = kRun * num;
        if (Up) slot[t] = num;
        stops[num++] = {t, kRun * slot[t], term + begin[t], term + fill[t]};
        fill[t] = begin[t];
        for (int e = start[t]; e < start[t + 1]; e++) {
          const int i = index[e];
          const uint64_t bit = uint64_t{1} << (i & 63);
          left |= (i >> 6) == wd ? bit : 0;
          b[i >> 6] |= bit;
          term[fill[i]++] = {value[e], at};
        }
      }
      if (!Up) b[wd] = 0;
    }
    return num;
  }
  void weightGroup(const WeightRow* r, int num) {
    for (int q = 0; q < num; q++)
      for (int k = r[q].begin; k < r[q].end; k++)
        setb(B.data(), (int)rhs[k].at);
    // slot 0 stays zero
    const int nu = reach<true>(1, urs.data(), uri.data(), urv.data(), us.data(),
                               fillU.data(), terms.data());
    const int end = reach<false>(nu, lrs.data(), lri.data(), lrv.data(),
                                 ls.data(), fillL.data(), &terms[urs[k0]]);
    const size_t size = (size_t)kRun * end + 8;
    if (batch.size() < size) batch.resize(size + size / 2);
    double* A = aligned(batch.data());
    const Stop* stop = stops.data();
    for (int first = 0; first < num; first += kRun) {
      const int nb = std::min<int>(kRun, num - first);
      std::fill_n(A, kRun * nu, 0.0);
      for (int l = 0; l < nb; l++)
        for (int k = r[first + l].begin; k < r[first + l].end; k++)
          A[kRun * slot[rhs[k].at] + l] = rhs[k].v;
      Lanes sum[kRegs] = {};
      for (int s = 1; s < end; s++) {
        const Stop& p = stop[s];
        const Lanes* from = (const Lanes*)(A + p.from);
        Lanes *to = (Lanes*)(A + kRun * s), x[kRegs];
        for (int h = 0; h < kRegs; h++) x[h] = from[h];
        for (const Term* e = p.term; e < p.end; e++) {
          const Lanes* y = (const Lanes*)(A + e->at);
          const double v = e->v;
          for (int h = 0; h < kRegs; h++) x[h] -= y[h] * v;
        }
        if (s < nu) {
          const double f = uinv[p.t];
          for (int h = 0; h < kRegs; h++) to[h] = x[h] * f;
        } else
          for (int h = 0; h < kRegs; h++) {
            to[h] = x[h];
            sum[h] += x[h] * x[h];
          }
      }
      const double* norm = (const double*)sum;
      for (int l = 0; l < nb; l++) {
        const int p = r[first + l].p;
        w[p] = norm[l] + (p >= CAP ? 1.0 : 0.0);
      }
    }
    for (int s = 1; s < nu; s++) slot[stops[s].t] = 0;
  }
  // Numbers the pivots so that each is followed by those below it in a forest.
  // The parent of a pivot is a later one, or an earlier one, or -1
  void number(const int* parent, bool later, int* size, int* place) {
    std::fill_n(size, k0, 1);
    for (int s = 0; s < k0; s++) {
      const int t = later ? s : k0 - 1 - s;
      if (parent[t] >= 0) size[parent[t]] += size[t];
    }
    int roots = 0;
    for (int s = 0; s < k0; s++) {
      const int t = later ? k0 - 1 - s : s;
      int& next = parent[t] >= 0 ? size[parent[t]] : roots;
      place[t] = next;
      next += size[t];
      size[t] = place[t] + 1;  // from now on the next free place below t
    }
  }
  void sortTodo(int by) {  // stable
    int* count = tmpi.data();
    std::fill_n(count, k0 + 1, 0);
    for (const WeightRow& r : todo) count[r.place[by] + 1]++;
    for (int t = 0; t < k0; t++) count[t + 1] += count[t];
    todo2.resize(todo.size());
    for (const WeightRow& r : todo) todo2[count[r.place[by]]++] = r;
    todo.swap(todo2);
  }
  // squared row norms of B^{-1} right after a refactorisation
  void freshWeights() {
    // Rows that end in the same pivot of U have the way through L in common.
    // Among them, those from the same part of U are next to each other
    last.resize(CAP);
    placeU.resize(k0);
    placeL.resize(k0);
    int *parent = tmpi.data(), *size = parent + k0;
    for (int t = 0; t < k0; t++)
      parent[t] = lrs[t] < lrs[t + 1] ? lri[lrs[t + 1] - 1] : -1;
    number(parent, false, size, placeL.data());
    for (int t = k0 - 1; t >= 0; t--) {
      parent[t] = urs[t] < urs[t + 1] ? uri[urs[t]] : -1;
      int end = t;
      for (int e = urs[t]; e < urs[t + 1]; e++)
        end = std::max(end, last[uri[e]]);
      last[t] = end;
    }
    number(parent, true, size, placeU.data());

    todo.clear();
    ones.clear();
    rhs.resize(k0 + stop_ + 1);
    int num = 0;
    for (int p = 0; p < k0; p++) {
      if (urs[p] == urs[p + 1] && lrs[p] == lrs[p + 1]) {
        w[p] = uinv[p] * uinv[p];
        continue;
      }
      todo.push_back({p, num, num + 1, {placeU[p], placeL[last[p]]}});
      rhs[num++] = {1.0, p};
    }
    last[Z] = 0;  // for the nonbasic columns
    for (int i = 0; i < m; i++) {
      if (rowpos[i] < CAP) continue;
      const int begin = num;
      int first = Z, end = 0;
      for (int q = ract[i]; q < rs[i + 1]; q++) {
        const int t = pos[ri[q]];
        rhs[num] = {-rv[q], t};
        num += t != Z;
        first = std::min(first, t);
        end = std::max(end, last[t]);
      }
      if (num == begin)
        w[CAP + i] = 1;
      else if (num == begin + 1)
        ones.push_back({CAP + i, begin, num, {0, 0}});
      else
        todo.push_back({CAP + i, begin, num, {placeU[first], placeL[end]}});
    }
    sortTodo(0);
    sortTodo(1);

    slot.assign(k0, 0);
    fillU = us;
    fillL = ls;
    terms.resize(urs[k0] + lrs[k0] + 1);
    stops.resize(2 * k0 + 1);
    for (size_t k = 0; k < todo.size(); k += kGroup)
      weightGroup(&todo[k], (int)std::min<size_t>(kGroup, todo.size() - k));
    // slack rows with one basic column need no solve
    for (const WeightRow& r : ones) {
      const Term& e = rhs[r.begin];
      w[r.p] = 1 + e.v * e.v * w[e.at];
    }
  }

  // ---------------------------------------------------------------- starts
  // The largest dual value of the wrong sign at an infinite bound, where no
  // change of side cures it
  double worstDual() const {
    double most = 0;
    for (int j = 0; j < N; j++) {
      if (pos[j] != Z) continue;
      if (lo[j] == -INF) most = std::max(most, d[j]);
      if (up[j] == INF) most = std::max(most, -d[j]);
    }
    return most;
  }
  // The bounds of all positions again, after a change of lo and up. Those of a
  // row have the bounds of its slack even while that is not basic
  void setPositionBounds() {
    for (int p = 0; p < na; p++) {
      lb[p] = lo[bv[p]];
      ub[p] = up[bv[p]];
    }
    for (int i = 0; i < m; i++) {
      lb[CAP + i] = lo[n + i];
      ub[CAP + i] = up[n + i];
    }
  }
  // Leads from a basis with large wrong signs to one without any. A sub-MIP or
  // a restart brings one, taken through presolve. A shift of the costs hides
  // the signs too, but then the dual simplex solves another LP and the way back
  // from its optimum is long. As in HEkkDual, solve the LP with every finite
  // bound at zero and every infinite one 1 away, or 1000 for a free column. All
  // signs are right at its optimum if any basis has them so
  bool phase1(int itlim) {
    const std::vector<double> lower = lo, upper = up;
    const std::vector<int8_t> sides = mv;
    const double offset0 = offset, cutoff0 = cutoff;
    for (int j = 0; j < N; j++) {
      const bool below = lower[j] == -INF, above = upper[j] == INF;
      lo[j] = !below ? 0 : above ? -1000 : -1;
      up[j] = !above ? 0 : below ? 1000 : 1;
    }
    offset = 0;
    cutoff = INF;
    setPositionBounds();
    for (int j = 0; j < N; j++)
      if (pos[j] == Z) x[j] = side(j);
    for (int j = 0; j < n; j++) setActive(j);
    computePrimal();
    freshWeights();
    const int status = solve(itlim);

    lo = lower;
    up = upper;
    offset = offset0;
    cutoff = cutoff0;
    for (int j = 0; j < N; j++)
      if (pos[j] == Z && sides[j] != 0) mv[j] = sides[j];
    setPositionBounds();
    if (status != kOpt || !refactorBasis()) return false;
    computeDuals();
    return true;
  }
  // stat as HighsBasisStatus: 0 lower, 1 basic, 2 upper; rows in terms of their
  // activity
  bool cold(const uint8_t* stat, const double* cl, const double* cu,
            int itlim = 100000) {
    keep();
    for (int j = 0; j < n; j++) {
      // bits, since a zero can change its sign
      if (std::memcmp(&ul[j], &cl[j], sizeof(double)) ||
          std::memcmp(&uu[j], &cu[j], sizeof(double)))
        logBounds(j);
      ul[j] = cl[j];
      uu[j] = cu[j];
      lo[j] = cl[j] / scol[j];
      up[j] = cu[j] / scol[j];
    }
    if (perturbed || shifted > 0) {
      c = c0;
      perturbed = false;
      shifted = 0;
    }
    int *cols = sbuf.data(), *rows = cols + CAP;
    int k = 0, num = 0;
    for (int j = 0; j < n; j++) {
      pos[j] = Z;
      if (stat[j] == 1) {
        if (k == m) return false;
        cols[k++] = j;
        mv[j] = 0;
      } else
        mv[j] = stat[j] == 2 ? -1 : 1;
    }
    for (int i = 0; i < m; i++) {
      const int j = n + i;
      if (stat[j] == 1) {
        rowpos[i] = CAP + i;
        place(CAP + i, j);
        mv[j] = 0;
      } else {
        rowpos[i] = NodeLu::kOpen;
        rows[num++] = i;
        pos[j] = Z;
        mv[j] = stat[j] == 2 ? 1 : -1;
        inf[CAP + i] = 0;
      }
    }
    if (k != num || !refactor(k, cols, rows)) return false;

    computeDuals();
    // Phase 1 where HiGHS has it. It keeps the weights
    const bool wrongSigns = worstDual() > std::sqrt(dtol);
    if (wrongSigns && !phase1(itlim)) return false;
    for (int j = 0; j < N; j++)
      if (pos[j] == Z) x[j] = side(j);
    for (int j = 0; j < n; j++) setActive(j);
    computePrimal();

    if (!wrongSigns) freshWeights();

    return true;
  }
  void hot(int nc, const int* idx, const double* nl, const double* nu) {
    bf.nz = 0;
    for (int k = 0; k < nc; k++) {
      const int j = idx[k];
      const bool wasFixed = pos[j] == Z && nbp[j] < 0;
      lo[j] = nl[k] / scol[j];
      up[j] = nu[k] / scol[j];
      const int p = pos[j];
      if (p != Z) {
        lb[p] = lo[j];
        ub[p] = up[j];
        setInf(p);
        continue;
      }
      if (wasFixed) d[j] = freshDual(j, c[j]);  // PRICE skips fixed columns
      const double nx = side(j), dx = nx - x[j];
      setActive(j);
      if (dx == 0) continue;
      z += d[j] * dx;
      x[j] = nx;
      addTo(bf, j, -dx);
    }
    if (bf.nz) movePrimal();
  }
  void movePrimal() {  // by the columns loaded in bf
    ftran(bf, densA);
    packSlacks(bf, slackRows(bf));
    for (int k = 0; k < bf.nz; k++) {
      const int p = bf.ix[k];
      xb[p] += bf.at(k);
      setInf(p);
    }
    bf.clear();
  }

  int chooseRow() {
    // Local pointers, as a store to a byte may alias anything: through the
    // vectors the compiler would load all their pointers again for each row
    const double *f = inf.data(), *wt = w.data();
    int* list = il.data();
    uint8_t* in = inl.data();
    double bn = 0, bd = 1;
    int br = -1, k = 0;
    for (int t = 0; t < nil; t++) {
      const int p = list[t];
      const double v = f[p];
      list[k] = p;  // no branch on v: which rows leave the list looks random
      k += v > 0;
      in[p] = v > 0;
      // A branch, for few rows are better than all before them. With v in place
      // of f[p] AVX2 builds blend, and each comparison waits for the last one
      if (v * bd > bn * wt[p]) {
        bn = f[p];
        bd = wt[p];
        br = p;
      }
    }
    nil = k;
    return br;
  }
  // four entries of a row times x, as columns and values of terms
  static void fourTerms(const int* col, const double* val, double x, int* to,
                        double* term) {
#if defined(__SSE2__)
    _mm_storeu_si128((__m128i*)to, _mm_loadu_si128((const __m128i*)col));
#if defined(__AVX2__)
    _mm256_storeu_pd(term,
                     _mm256_mul_pd(_mm256_loadu_pd(val), _mm256_set1_pd(x)));
#else
    const __m128d f = _mm_set1_pd(x);
    _mm_storeu_pd(term, _mm_mul_pd(_mm_loadu_pd(val), f));
    _mm_storeu_pd(term + 2, _mm_mul_pd(_mm_loadu_pd(val + 2), f));
#endif
#else
    for (int k = 0; k < 4; k++) {
      to[k] = col[k];
      term[k] = val[k] * x;
    }
#endif
  }
  // pivotal row on the active columns and the nonbasic slacks
  void price() {
    const double* a = rho.a.data();
    const int *ix = rho.ix.data(), *row = rowOf.data();
    int* to = tl.data();
    double* term = tv.data();
    {
      // The terms of all rows, in the order of rho. The next row overwrites
      // what is copied beyond a row's active entries, so a short row takes no
      // branch on its length
      const int *col = ri.data(), *st = rs.data(), *en = ract.data();
      const double* val = rv.data();
      for (const int *q = ix, *z_ = ix + rho.nz; q < z_; q++) {
        const int p = *q, i = row[p];
        const double x = a[p];
        const size_t b = st[i], len = (unsigned)(en[i] - st[i]);
        fourTerms(col + b, val + b, x, to, term);
        for (size_t e = 4; e < len; e += 4)
          fourTerms(col + b + e, val + b + e, x, to + e, term + e);
        to += len;
        term += len;
      }
    }
    const size_t work = to - tl.data();
    HighsWorkClock::add(HighsWorkClock::kNodeLpSparseEntry,
                        (int64_t)work + rho.nz);
    const bool list = (long)work < nnb / 2;
    to = tl.data();
    term = tv.data();
    double *y = acc.data(), *va = ta.data();
    if (list && !plainSums) {
      for (size_t k = 0; k < work; k++) {
        const double t = y[to[k]] + term[k];
        y[to[k]] = t == 0 ? MARK : t;
      }
    } else {
#pragma GCC unroll 4
      for (size_t k = 0; k < work; k++) y[to[k]] += term[k];
    }
    // Few terms: their columns in the order of the first term of each. The
    // other terms of a column find the zero that the first one leaves
    const int* from = list ? to : nbl.data();
    const size_t num = list ? work : nnb;
    int* jx = tj.data();
    size_t nz = 0;
#pragma GCC unroll 4
    for (size_t k = 0; k < num; k++) {
      const size_t j = from[k];
      const double v = y[j];
      y[j] = 0;
      jx[nz] = (int)j;
      va[nz] = v;
      nz += std::fabs(v) > TINY;
    }
    // The slack of an active row is nonbasic, at Z, or at an active position,
    // below Z. The row of a leaving slack comes after rho.nk: that is basic
    const int *at = pos.data(), nk = rho.nk;
    const unsigned zero = Z;
    const size_t slack = n;
    for (int k = 0; k < nk; k++) {
      const int p = ix[k];
      const size_t j = slack + row[p];
      jx[nz] = (int)j;
      va[nz] = a[p];
      nz += (unsigned)at[j] >= zero;
    }
    nt = (int)nz;
  }
  // steepest-edge solve on rho, on the slack rows only where aq is nonzero;
  // then primal values and weights
  void dseAndUpdate(int r, double alpha, double thp, double wr) {
    const bool dense = useStream(densT);  // as ftran decides
    std::swap(rho, tau);
    ftran(tau, densT);
    double* t = tau.a.data();
    const double *a = aq.a.data(), *sl = aq.sl.data();
    const int* ix = aq.ix.data();
    long byCol = 0, byRow = 0;
    for (int k = 0; k < tau.nk; k++) byCol += se[tau.ix[k]] - ss[tau.ix[k]];
    for (int k = aq.nk; k < aq.nz; k++) {
      const int i = ix[k] - CAP;
      byRow += rs[i + 1] - ract[i];
    }

    const double kai = -2.0 / alpha, nw = wr / (alpha * alpha);
    auto upd = [&](int p, double v, double tp) {
      xb[p] -= thp * v;
      w[p] = std::max(w[p] + v * (nw * v + kai * tp), wfl[bv[p]]);
      setInf(p);
    };
    for (int k = 0; k < aq.nk; k++) upd(ix[k], a[ix[k]], t[ix[k]]);
    if (byRow <= byCol) {
      for (int k = aq.nk; k < aq.nz; k++) {
        const int p = ix[k], i = p - CAP;
        double v = t[p];
        for (int e = ract[i]; e < rs[i + 1]; e++) v -= rv[e] * t[pos[ri[e]]];
        upd(p, sl[k - aq.nk], v);
      }
      for (int k = 0; k < nsl; k++) t[sbuf[k]] = 0;
    } else {
      // zeroing all slack rows costs less than a list of the rows, unless the
      // columns have few entries
      const bool list = !plainSums || m > 4 * byCol;
      int num = 0;
      if (list)
        num = slackRows(tau);
      else
        slackSums(tau, dense && stop_ + 10 * (long)er.size() <
                                    byCol + 10 * (long)tau.nk);
      for (int k = aq.nk; k < aq.nz; k++) {
        const double v = t[ix[k]];
        upd(ix[k], sl[k - aq.nk], std::fabs(v) > TINY ? v : 0.0);
      }
      if (!list) std::fill(t + CAP, t + CAP + m, 0.0);
      for (int k = 0; k < num; k++) t[sbuf[k]] = 0;
    }
    tau.clear();
  }
  // The sums of slackRows(v) without the list of their rows, if plainSums. The
  // caller knows the rows it reads and zeroes all slack rows in the end.
  //
  // stream: the columns as factored in one loop over their entries, with no
  // branch per column. For a v from the dense loops of ftran, which list the
  // positions in ascending order and leave exact zeros on the others. Rows that
  // left the slack rows get sums too, which nobody reads.
  void slackSums(Vec& v, bool stream) {
    double* a = v.a.data();
    const int *row = si.data(), *col = sc.data();
    const double* val = sv.data();
    auto column = [&](int p) {
      const double f = -a[p];  // t + s * -x has the bits of t - s * x
      for (int e = ss[p], z_ = se[p]; e < z_; e++) a[row[e]] += val[e] * f;
    };
    if (!stream) {
      for (int k = 0; k < v.nk; k++) column(v.ix[k]);
      return;
    }
    auto run = [&](int p, int q) {  // the columns at p..q-1
      if (p == q) return;
      const int z_ = se[q - 1];
#pragma GCC unroll 4
      for (int e = ss[p]; e < z_; e++) a[row[e]] -= val[e] * a[col[e]];
    };
    // the positions with another column since the factorisation, in order
    uint64_t* b = B.data();
    for (const int r : er)
      if (r < k0) setb(b, r);
    int p = 0;
    for (int wd = 0; wd <= k0 >> 6; wd++)
      while (b[wd]) {
        const int r = wd * 64 + __builtin_ctzll(b[wd]);
        b[wd] &= b[wd] - 1;
        run(p, r);
        column(r);
        p = r + 1;
      }
    run(p, k0);
    for (p = k0; p < na; p++) column(p);
  }
  void basisChange(int r, int q, double bound, double thp, double alpha,
                   double wr, bool atLower) {
    const int p = bv[r];
    const int np = updateFactor(r, alpha);
    x[p] = bound;
    pos[p] = Z;
    mv[p] = lo[p] == up[p] ? 0 : atLower ? 1 : -1;
    place(np, q);
    mv[q] = 0;
    xb[np] = x[q] + thp;
    w[np] = wr / (alpha * alpha);
    setInf(np);
    newColumn(np, q);
    setActive(p);
    setActive(q);
    aq.clear();
  }

  double freshDual(int j, double cj) const {
    double v = cj;
    for (int e = cs[j]; e < cs[j + 1]; e++)
      v += cv[e] * (d[n + ci[e]] - c[n + ci[e]]);
    return v;
  }
  // valid bound for the true costs from the current duals
  bool offCost() const {
    return perturbed || shifted > shiftTol;
  }  // the costs in force are not the true ones
  double trueBound() {
    double s = offset;
    if (!offCost()) {
      for (int k = 0; k < nnb; k++) s += d[nbl[k]] * x[nbl[k]];
      for (int j = n; j < N; j++) s += pos[j] == Z ? d[j] * x[j] : 0.0;
      for (int j = 0; j < n; j++)
        if (pos[j] == Z && nbp[j] < 0 && x[j] != 0)
          s += freshDual(j, c[j]) * x[j];
      return s;
    }
    for (int j = 0; j < N; j++) {
      double dj = d[j];
      if (j < n && pos[j] == Z && nbp[j] < 0) continue;
      dj -= c[j] - c0[j];
      if (std::fabs(dj) < 1e-13) continue;
      s += dj * (dj > 0 ? lo[j] : up[j]);
    }
    for (int j = 0; j < n; j++)
      if (pos[j] == Z && nbp[j] < 0 && x[j] != 0)
        s += freshDual(j, c0[j]) * x[j];
    return s;
  }
  void perturb() {
    perturbed = true;
    double big = 0;
    for (int j = 0; j < n; j++) big = std::max(big, std::fabs(c0[j]));
    const double base = 5e-7 * (big > 100 ? std::sqrt(std::sqrt(big)) : 1.0);
    for (int j = 0; j < N; j++) {
      if (pos[j] != Z || mv[j] == 0 || mv[j] == 2) continue;
      const double e =
          (1 + std::fabs(c0[j])) * base * (1 + rnd()) * (j < n ? 1.0 : 1e-1);
      c[j] += mv[j] * e;
      d[j] += mv[j] * e;
      z += mv[j] * e * x[j];
    }
  }

  int solve(int itlim = 100000) {
    int it = 0, stall = 0, cleanups = 0;
    double nextCheck = cutoff;
    for (;;) {
      if (nup >= maxup) {
        if (!refactorNow()) return kFail;
      }
      HighsWorkClock::add(HighsWorkClock::kNodeLpIteration, 1);
      if (it++ > itlim) {
        output(false, 0);
        return kIter;
      }

      int r;
      double wr = 0;
      for (;;) {
        r = chooseRow();

        if (r < 0) break;
        keep();
        wr = btran(r);

        const double old = w[r];
        w[r] = wr;
        if (old >= 0.25 * wr) break;
        rho.clear();
      }
      if (r < 0) {
        if (perturbed || shifted > shiftTol) {
          if (++cleanups > 8) return kFail;
          const int s = primal();
          if (s == 1) {
            stall = 0;
            continue;
          }
          if (s < 0) return kFail;
        }
        output(false, 0);
        return kOpt;
      }
      const bool below = xb[r] < lb[r];
      const double bound = below ? lb[r] : ub[r], delta = xb[r] - bound,
                   sg = below ? -1.0 : 1.0;
      price();

      // The candidates: alpha and dual value, both in the direction of mv. The
      // sign of alpha is as good as random, so that no branch depends on it
      const double Ta = nup < 10 ? 1e-9 : nup < 20 ? 3e-8 : 1e-6;
      const double dir[4] = {-1, 0, 1, 1}, dirsg[4] = {-sg, 0, sg, sg};
      double *a = ca.data(), *dj = cd.data();
      int* var = cj.data();
      int64_t nc = 0;
      for (int k = 0; k < nt; k++) {
        const int j = tj[k];
        const int64_t mj = mv[j];
        double al = ta[k] * dirsg[mj + 1], dual = d[j] * dir[mj + 1];
        if (mj == 2) {
          al = std::fabs(al);
          dual = 0;
        }
        a[nc] = al;
        dj[nc] = dual;
        var[nc] = j;
        nc += al > Ta;
      }
      // Group by group, those within the largest step that keeps the dual
      // values of all that are left above -dtol
      Cand* C = cand.data();
      int *grp = grpv.data(), *hit = at.data();
      double slope = std::fabs(delta);
      int cn = 0, ng = 0, from = 0;  // hit[from..cn): where the last group was
      grp[0] = 0;                    // a step can pass any number of groups
      for (int pass = 0; cn < nc && !(slope < 0); pass++) {
        double step = INF;
        int kn = -1, num = cn;
        for (int k = from; k < nc; k++) {
          if (!(dj[k] <= step * a[k])) continue;
          hit[num++] = k;  // the step only shrinks: all within it are here
          const double rel = dj[k] + dtol;
          if (rel < step * a[k]) {
            step = rel / a[k];
            kn = k;
          }
        }
        if (kn < 0) break;
        auto take = [&](int k) {
          const int j = var[k];
          C[cn] = {a[k], dj[k], up[j] - lo[j], j};
          slope -= C[cn].range * C[cn].a;
          hit[cn++] = k;
          a[k] = NAN;  // no scan finds it again
        };
        if (pass == 0) {
          for (int i = 0; i < num; i++)
            if (dj[hit[i]] <= step * a[hit[i]]) take(hit[i]);
        } else {
          // The entries in front move to the places of the last group, as if
          // swapped with it: their order decides ties. The one that set the
          // step is taken even if rounding leaves it outside
          for (; from < cn; from++) {
            const int k = hit[from];
            a[k] = a[from];
            dj[k] = dj[from];
            var[k] = var[from];
            if (kn == from) kn = k;
          }
          for (int k = from; k < nc; k++)
            if (dj[k] <= step * a[k] || k == kn) take(k);
        }
        if (cn > from) grp[++ng] = cn;
      }

      if (nc == 0 || slope > ptb[r]) {
        double room = 0;
        for (int k = 0; k < nt; k++) {
          const int j = tj[k];
          const double al = ta[k] * sg,
                       a = mv[j] == 2 ? std::fabs(al) : al * mv[j];
          if (a > 1e-11 && a <= Ta) room += a * (up[j] - lo[j]);
        }
        if (slope > ptb[r] + room) {
          its++;
          ray.assign(m, 0.0);
          const int leaving = bv[r];
          rayUnit = leaving < n ? scol[leaving] : 1.0 / srow[leaving - n];
          for (int k = 0; k < rho.nz; k++) {
            const int i = rowOf[rho.ix[k]];
            ray[i] = (below ? 1.0 : -1.0) * rho.a[rho.ix[k]] * srow[i];
          }
          rho.clear();
          return kInfeas;
        }
        rho.clear();

        if (nup == 0 || !refactorNow()) return kFail;

        continue;
      }
      double amax = 0;
      for (int k = 0; k < cn; k++) amax = std::max(amax, C[k].a);
      const double fin = std::min(0.1 * amax, 1.0);
      int bi = -1, g0 = 0;
      for (int gg = ng - 1; gg >= 0; gg--) {
        double bm = 0;
        int bb = -1;
        for (int k = grp[gg]; k < grp[gg + 1]; k++)
          if (C[k].a > bm) {
            bm = C[k].a;
            bb = k;
          }
        if (bm > fin) {
          bi = bb;
          g0 = grp[gg];
          break;
        }
      }
      if (bi < 0) {
        for (int k = 0; k < cn; k++)
          if (C[k].a == amax) bi = k;
        g0 = 0;
      }
      const int q = C[bi].j;
      double alphaR = C[bi].a * sg * mv[q];
      if (mv[q] == 2)
        for (int k = 0; k < nt; k++)
          if (tj[k] == q) alphaR = ta[k];
      if (C[bi].dj < 0) {
        shifted += std::fabs(d[q]);
        c[q] -= d[q];
        d[q] = 0;
      }
      const double thd = d[q] / alphaR;
      if (thd == 0) g0 = 0;
      double left = std::fabs(delta), dz = 0;
      for (int k = 0; k < g0; k++) {
        left -= C[k].a * C[k].range;
        dz += C[k].dj * C[k].range;
      }
      dz += d[q] * (left * sg / alphaR);

      if (z + dz > nextCheck) {
        const double z1 = trueBound();
        const bool off = offCost();
        if (z1 + (off ? 0.0 : dz) > cutoff) {
          its++;
          cutRow = r;
          output(true, off ? 0.0 : thd);
          rho.clear();
          return kCut;
        }
        if (!off)
          z = z1;
        else
          nextCheck = z + dz + 1e-6 * std::max(1.0, std::fabs(z));
      }
      if (dz <= 1e-9 * std::max(1.0, std::fabs(z))) {
        if (++stall > 100 && !perturbed) {
          rho.clear();
          perturb();
          continue;
        }
      } else if (stall > 0)
        stall--;
      aq.nz = 0;
      addTo(aq, q, 1.0);
      ftran(aq, densA);
      const int num = slackRows(aq);
      const double alpha = aq.a[r];
      packSlacks(aq, num);

      if (std::fabs(alpha - alphaR) > 1e-7 * std::max(1.0, std::fabs(alpha)) ||
          std::fabs(alpha) < 1e-9) {
        aq.clear();
        rho.clear();
        if (nup == 0 || !refactorNow()) return kFail;

        continue;
      }
      if (g0 > 0) {
        bf.nz = 0;
        for (int k = 0; k < g0; k++) {
          const int j = C[k].j;
          const double dx = mv[j] * C[k].range;
          x[j] = mv[j] == 1 ? up[j] : lo[j];
          mv[j] = -mv[j];
          addTo(bf, j, -dx);
        }
        movePrimal();
      }
      for (int k = 0; k < nt; k++) d[tj[k]] -= thd * ta[k];
      d[q] = 0;
      d[bv[r]] = -thd;

      const double thp = (xb[r] - bound) / alpha;
      dseAndUpdate(r, alpha, thp, wr);
      z += dz;
      basisChange(r, q, bound, thp, alpha, wr, below);
      its++;
    }
  }

  // remove cost shifts from an optimal basis: 0 optimal for the true costs, 1
  // go on with the dual, -1 failure
  int primal() {
    keep();
    c = c0;
    perturbed = false;
    shifted = 0;
    computeDuals();

    for (int it = 0; it < 5000; it++) {
      int q = -1;
      double best = 0;
      for (int k = 0; k < nnb; k++) {
        const int j = nbl[k];
        const double v = mv[j] == 2 ? std::fabs(d[j]) : -d[j] * mv[j];
        if (v > dtol && v > best) {
          best = v;
          q = j;
        }
      }
      for (int i = 0; i < m; i++) {
        const int j = n + i;
        if (pos[j] != Z || mv[j] == 0) continue;
        const double v = mv[j] == 2 ? std::fabs(d[j]) : -d[j] * mv[j];
        if (v > dtol && v > best) {
          best = v;
          q = j;
        }
      }
      if (q < 0) {
        z = trueBound();
        return 0;
      }
      if (nup >= maxup) {
        if (!refactorNow2()) return -1;
        continue;
      }
      const double dir = d[q] < 0 ? 1.0 : -1.0;
      aq.nz = 0;
      addTo(aq, q, 1.0);
      ftran(aq, densA);
      packSlacks(aq, slackRows(aq));
      double tm = INF;  // two passes with the feasibility tolerance
      for (int k = 0; k < aq.nz; k++) {
        const int p = aq.ix[k];
        const double rt = -dir * aq.at(k);
        if (rt > 1e-9)
          tm = std::min(tm, (ub[p] - xb[p] + ptb[p]) / rt);
        else if (rt < -1e-9)
          tm = std::min(tm, (lb[p] - xb[p] - ptb[p]) / rt);
      }
      int r = -1;
      double ba = 0, step = 0, alpha = 0;
      bool low = false;
      for (int k = 0; k < aq.nz; k++) {
        const int p = aq.ix[k];
        const double v = aq.at(k), rt = -dir * v;
        double s;
        if (rt > 1e-9)
          s = (ub[p] - xb[p]) / rt;
        else if (rt < -1e-9)
          s = (lb[p] - xb[p]) / rt;
        else
          continue;
        if (s <= tm && std::fabs(rt) > ba) {
          ba = std::fabs(rt);
          r = p;
          alpha = v;
          step = std::max(0.0, s);
          low = rt < 0;
        }
      }
      const double range = up[q] - lo[q];
      if (r < 0 && range == INF) {
        aq.clear();
        return -1;
      }
      if (r < 0 || step >= range) {  // bound to bound
        for (int k = 0; k < aq.nz; k++) {
          const int p = aq.ix[k];
          xb[p] -= dir * range * aq.at(k);
          setInf(p);
        }
        x[q] = mv[q] == 1 ? up[q] : lo[q];
        mv[q] = -mv[q];
        aq.clear();
        continue;
      }
      const double wr = btran(r);
      price();
      const double thd = d[q] / alpha;
      for (int k = 0; k < nt; k++) d[tj[k]] -= thd * ta[k];
      d[q] = 0;
      d[bv[r]] = -thd;
      dseAndUpdate(r, alpha, dir * step, wr);
      basisChange(r, q, low ? lb[r] : ub[r], dir * step, alpha, wr, low);
      its++;
      if (nil > 0 && chooseRow() >= 0) {
        for (int j = 0; j < N; j++)
          if (pos[j] == Z) {
            const double nx = side(j);
            if (nx != x[j]) {
              x[j] = nx;
            }
          }
        computePrimal();
        return 1;
      }
    }
    return -1;
  }
  bool refactorNow2() {  // keeps the sides, whatever the signs of the duals
    if (!refactorBasis()) return false;
    computeDuals();
    computePrimal();
    return true;
  }

  int cutRow = 0;
  double rayUnit = 1;       // times ray: the multiplier of the infeasible basic
                            // variable is one, without scaling
  std::vector<double> ray;  // weights w of the rows with w'Ax <= max w'r
                            // violated by every point in the bounds
  // row of the inverse of the unscaled basis for a basic structural variable:
  // out(row, value)
  template <class F>
  void inverseRow(int v, F&& out) {
    const int p = pos[v];
    btran(p);
    for (int k = 0; k < rho.nz; k++) {
      const int i = rowOf[rho.ix[k]];
      out(i,
          rho.a[rho.ix[k]] * srow[i] * (v < n ? scol[v] : 1.0 / srow[v - n]));
    }
    rho.clear();
  }
  // what a MIP reads after a node LP: column values, row activities and row
  // duals (unscaled). NodeLpHook gets the reduced costs from the row duals
  void output(bool cut, double thd) {
    for (int j = 0; j < n; j++) ox[j] = x[j] * scol[j];
    for (int i = 0; i < m; i++) {
      const double basic = xb[CAP + i], nonbasic = x[n + i];
      ox[n + i] = (rowpos[i] >= CAP ? basic : nonbasic) * scol[n + i];
      od[n + i] = -d[n + i] * srow[i];
    }
    for (int p = 0; p < na; p++) ox[bv[p]] = xb[p] * scol[bv[p]];
    if (cut) {
      for (int k = 0; k < nt; k++) {
        const int j = tj[k];
        if (j >= n) od[j] = -(d[j] - thd * ta[k]) * srow[j - n];
      }
      const int j = bv[cutRow];
      if (j >= n) od[j] = thd * srow[j - n];
    }
    if (offCost())
      for (int j = n; j < N; j++) od[j] += (c[j] - c0[j]) * srow[j - n];
  }
};
}  // namespace nodelp
#endif

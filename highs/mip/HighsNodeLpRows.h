/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsNodeLpRows.h
 * @brief Lists of rows of the basis inverse that HighsNodeLp holds
 *
 * After a node LP the MIP reads a row of B^{-1} for every basic integer column
 * at a bound, and for the rows the tableau separator picks. Each row here has
 * the values and the order of entries that HighsNodeLp::inverseRow gives, to
 * the last bit, and densB ends where one btran after the other leaves it. The
 * list is known before the first row is read, which saves most of the work:
 *
 * - A row that no update touches, and whose rows in L and U are empty, is one
 *   entry.
 * - The others pass the factor eight side by side, sorted so that the eight
 *   have most pivots in common. A pivot where all of them are zero is left out.
 *
 * btran takes a sparse or a dense path through the factor, which round
 * differently. The choice rests on densB, and so on the number of entries in
 * the rows before. The rows are solved with the path that the last known
 * numbers predict. Then the choice is made again in the order of the list, and
 * a row whose path was predicted wrongly is solved again.
 *
 * Solved rows are kept until the next INVERT. Updates are only appended or
 * taken back from the end, and those after the last one that touches a row
 * leave it alone. So a row is as it was if that update is still the same.
 */
#ifndef HIGHS_NODE_LP_ROWS_H_
#define HIGHS_NODE_LP_ROWS_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "mip/HighsNodeLp.h"

#if defined(__AVX__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace nodelp {

class InverseRows {
  // rows that are solved side by side, each in its own lane
  enum { W = 8 };
  // where the entries of a row are: in one lane of the pivots from pivot on,
  // the last one first, and then from extra on. count is what densB takes in,
  // all entries but that of a basic slack in its own row. It is negative if
  // there is no result
  struct Result {
    int pivot, num_pivot, lane, extra, num_extra, count;
  };

 public:
  class Row {
   public:
    // use(i, v) for each entry v in row i of the LP, until it returns false
    template <class F>
    void read(F&& use) const {
      const double* srow = K.srow.data();
      const int* row = rows.pivot_row_.data() + at.pivot;
      const uint8_t* lanes = rows.pivot_lanes_.data() + at.pivot;
      const double* value = rows.pivot_value_.data() + (size_t)W * at.pivot;
      // Eight pivots at a time have a bit for each of their values
      const uint64_t mine = uint64_t{0x0101010101010101} << at.lane;
      for (int end = at.num_pivot; end > 0; end -= 8) {
        const int from = std::max(end - 8, 0);
        uint64_t q = eightBytes(lanes + from) & mine;
        if (end < 8) q &= (uint64_t{1} << 8 * end) - 1;
        const int* r = row + from;
        const double* v = value + (size_t)W * from;
        while (q) {
          const unsigned s = 63 ^ __builtin_clzll(q);
          q ^= uint64_t{1} << s;
          const int i = r[s / 8];
          if (!use(i, v[s] * srow[i] * scale)) return;
        }
      }
      for (int k = at.extra; k < at.extra + at.num_extra; k++) {
        const int i = rows.extra_row_[k];
        if (!use(i, rows.extra_value_[k] * srow[i] * scale)) return;
      }
    }

   private:
    friend class InverseRows;
    const HighsNodeLp& K;
    const InverseRows& rows;
    const Result& at;
    double scale;
    // the first byte is the lowest
    static uint64_t eightBytes(const uint8_t* p) {
      uint64_t q = 0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
      std::memcpy(&q, p, 8);
#else
      for (int k = 0; k < 8; k++) q |= (uint64_t)p[k] << 8 * k;
#endif
      return q;
    }
    Row(const HighsNodeLp& lp, const InverseRows& from, const Result& result,
        double unscale)
        : K(lp), rows(from), at(result), scale(unscale) {}
  };

  // next() gives the rows of the basic variables var, one after the other. All
  // of them have to be read before the kernel does anything else
  template <class Int>
  void start(const std::vector<Int>& var) {
    var_.assign(var.begin(), var.end());
    next_ = end_ = 0;
  }
  // valid until the next call
  Row next(HighsNodeLp& K) {
    if (next_ == end_) solveWindow(K);
    const int v = var_[next_];
    return Row(K, *this, job_[next_++ % kWindow].result,
               v < K.n ? K.scol[v] : 1.0 / K.srow[v - K.n]);
  }

 private:
  // the lanes in registers of the build
#if defined(__AVX2__)
  typedef __m256d Reg;
  typedef __m256i Num;
  enum { L = 4 };
  static Reg load(const double* p) { return _mm256_loadu_pd(p); }
  static void store(double* p, Reg x) { _mm256_storeu_pd(p, x); }
  static void store(int64_t* p, Num n) { _mm256_storeu_si256((Num*)p, n); }
  static Reg fill(double x) { return _mm256_set1_pd(x); }
  static Reg minus(Reg x, Reg y) { return _mm256_sub_pd(x, y); }
  static Reg times(Reg x, Reg y) { return _mm256_mul_pd(x, y); }
  static Reg isAbove(Reg x, Reg limit) {
    return _mm256_cmp_pd(_mm256_andnot_pd(fill(-0.0), x), limit, _CMP_GT_OQ);
  }
  static Reg isNonzero(Reg x) { return _mm256_cmp_pd(x, fill(0), _CMP_NEQ_UQ); }
  static Reg both(Reg x, Reg y) { return _mm256_and_pd(x, y); }
  static Reg either(Reg x, Reg y) { return _mm256_or_pd(x, y); }
  static unsigned bits(Reg is) { return _mm256_movemask_pd(is); }
  static Num count(Num n, Reg is) {
    return _mm256_sub_epi64(n, _mm256_castpd_si256(is));
  }
#elif defined(__SSE2__)
  typedef __m128d Reg;
  typedef __m128i Num;
  enum { L = 2 };
  static Reg load(const double* p) { return _mm_loadu_pd(p); }
  static void store(double* p, Reg x) { _mm_storeu_pd(p, x); }
  static void store(int64_t* p, Num n) { _mm_storeu_si128((Num*)p, n); }
  static Reg fill(double x) { return _mm_set1_pd(x); }
  static Reg minus(Reg x, Reg y) { return _mm_sub_pd(x, y); }
  static Reg times(Reg x, Reg y) { return _mm_mul_pd(x, y); }
  static Reg isAbove(Reg x, Reg limit) {
    return _mm_cmpgt_pd(_mm_andnot_pd(fill(-0.0), x), limit);
  }
  static Reg isNonzero(Reg x) { return _mm_cmpneq_pd(x, fill(0)); }
  static Reg both(Reg x, Reg y) { return _mm_and_pd(x, y); }
  static Reg either(Reg x, Reg y) { return _mm_or_pd(x, y); }
  static unsigned bits(Reg is) { return _mm_movemask_pd(is); }
  static Num count(Num n, Reg is) {
    return _mm_sub_epi64(n, _mm_castpd_si128(is));
  }
#else
  struct Reg {
    uint64_t u;
  };
  typedef int64_t Num;
  enum { L = 1 };
  static double value(Reg x) {
    double v;
    std::memcpy(&v, &x, sizeof(v));
    return v;
  }
  static Reg load(const double* p) {
    Reg x;
    std::memcpy(&x, p, sizeof(x));
    return x;
  }
  static Reg fill(double v) { return load(&v); }
  static void store(double* p, Reg x) { std::memcpy(p, &x, sizeof(x)); }
  static void store(int64_t* p, Num n) { *p = n; }
  static Reg minus(Reg x, Reg y) { return fill(value(x) - value(y)); }
  static Reg times(Reg x, Reg y) { return fill(value(x) * value(y)); }
  static Reg mask(bool is) { return {is ? ~uint64_t{0} : 0}; }
  static Reg isAbove(Reg x, Reg limit) {
    return mask(std::fabs(value(x)) > value(limit));
  }
  static Reg isNonzero(Reg x) { return mask(value(x) != 0); }
  static Reg both(Reg x, Reg y) { return {x.u & y.u}; }
  static Reg either(Reg x, Reg y) { return {x.u | y.u}; }
  static unsigned bits(Reg is) { return is.u & 1; }
  static Num count(Num n, Reg is) { return n + (Num)(is.u & 1); }
#endif
  // registers of all lanes and of one half of them. A solve of few rows uses
  // the first half only
  enum { H = W / L, Q = H / 2 };
  static bool anyNonzero(const Reg* half) {
    Reg x = half[0];
    for (int h = 1; h < Q; h++) x = either(x, half[h]);
    return bits(isNonzero(x)) != 0;
  }

  enum { kWindow = 128 };
  struct Job {
    int p;             // position of the variable
    int num_update;    // later updates leave the row alone
    int touched;       // positions that the updates leave
    int rhs, rhs_end;  // right-hand side of the factor, from the first solve
    int extra, num_extra;
    Result path[2];  // sparse, dense
    Result result;
  };

  std::vector<int> var_;
  int next_ = 0, end_ = 0;
  std::vector<Job> job_;
  std::vector<uint64_t> todo_;
  std::vector<int> rhs_pivot_;
  std::vector<double> rhs_value_;
  // The rows that were solved with the factor held_ver_, by position: valid
  // with this many updates, if the last of them is not younger than the row
  struct Held {
    int round, num_update, touched;
    int64_t births;
    Result path[2];
  };
  // They are dropped when they have more pivots than this many times those of
  // the factor, within bounds
  enum { kHeldPerPivot = 16, kMinHeld = 1 << 15, kMaxHeld = 1 << 18 };
  int held_ver_ = -1, held_round_ = 0;
  std::vector<Held> held_;
  // results: the pivots of each solve with their lanes, and single entries
  int num_pivot_ = 0;
  std::vector<int> pivot_row_, extra_row_;
  std::vector<uint8_t> pivot_lanes_;
  std::vector<double> pivot_value_, extra_value_;
  // count of the last row of each variable, negative if there was none
  std::vector<int> last_count_;
  // number of updates up to the last one that pivoted in each position
  std::vector<int> pivoted_;
  std::vector<double> work_;
  std::vector<int> clear_;
  // of the factor sorted_ver_: the last pivot that a row reaches in U, and the
  // place of each pivot in the forests of the rows of L and U
  int sorted_ver_ = -1;
  std::vector<int> last_pivot_, place_l_, place_u_, tmp_;

  static void setb(uint64_t* b, int s) { b[s >> 6] |= uint64_t{1} << (s & 63); }

  void solveWindow(HighsNodeLp& K) {
    const int first = end_;
    const int num = std::min<int>(kWindow, (int)var_.size() - first);
    end_ = first + num;
    job_.resize(kWindow);
    rhs_pivot_.clear();
    rhs_value_.clear();
    const int64_t limit = std::min<int64_t>(
        kMaxHeld, std::max<int64_t>(kMinHeld, (int64_t)kHeldPerPivot * K.k0));
    if (held_ver_ != K.ver || num_pivot_ > limit ||
        (int64_t)extra_row_.size() > limit) {
      held_ver_ = K.ver;
      held_round_++;
      if ((int)held_.size() < K.CAP) held_.resize(K.CAP, Held());
      extra_row_.clear();
      extra_value_.clear();
      num_pivot_ = 0;
    }
    if ((int)last_count_.size() != K.N) last_count_.assign(K.N, -1);
    if ((int)pivoted_.size() < K.CAP) pivoted_.resize(K.CAP, 0);
    const int num_update = (int)K.er.size();
    for (int e = 0; e < num_update; e++) pivoted_[K.er[e]] = e + 1;
    for (int k = 0; k < num; k++) setUp(K, job_[k], K.pos[var_[first + k]]);
    for (int e = 0; e < num_update; e++) pivoted_[K.er[e]] = 0;

    const double num_active = K.na + 1.0;
    int done = 0;
    while (done < num) {
      double dens = K.densB;
      todo_.clear();
      for (int k = done; k < num; k++) {
        const int dense = K.useStream(dens);
        int count = job_[k].path[dense].count;
        if (count < 0) {
          todo_.push_back((uint64_t)dense << 63 | k);
          count = last_count_[var_[first + k]];
        }
        if (count >= 0) dens += 0.1 * (count / num_active - dens);
      }
      solveRows(K);
      for (; done < num; done++) {
        const bool dense = K.useStream(K.densB);
        const Result& known = job_[done].path[dense];
        if (known.count < 0) break;
        K.countBtran(job_[done].touched, dense);
        K.densB += 0.1 * (known.count / num_active - K.densB);
        job_[done].result = known;
        last_count_[var_[first + done]] = known.count;
      }
    }
    for (int k = 0; k < num; k++) {
      const Job& r = job_[k];
      if (r.rhs >= 0 && r.p < K.CAP)
        held_[r.p] = {held_round_,
                      r.num_update,
                      r.touched,
                      K.births,
                      {r.path[0], r.path[1]}};
    }
  }

  void setUp(HighsNodeLp& K, Job& r, int p) {
    r.p = p;
    r.touched = 1;
    r.rhs = -1;
    r.path[0].count = r.path[1].count = -1;
    r.num_update = (int)K.er.size();
    if (p >= K.CAP) return;
    // updates after the last one that touches the row leave it alone
    const double* q = K.E + (size_t)p * K.S_;
    int e = (r.num_update + W - 1) / W * W;
    for (; e; e -= W) {
      Reg x[H];
      for (int h = 0; h < H; h++) x[h] = load(q + e - W + h * L);
      if (anyNonzero(x) || anyNonzero(x + Q)) break;
    }
    while (e && q[e - 1] == 0) e--;
    r.num_update = e = std::max(e, pivoted_[p]);
    if (e == 0 && K.urs[p] == K.urs[p + 1] && K.lrs[p] == K.lrs[p + 1]) {
      const int extra = (int)extra_row_.size();
      addExtra(K, p, K.uinv[p]);
      const int num = (int)extra_row_.size() - extra;
      r.path[0] = r.path[1] = {0, 0, 0, extra, num, num};
      return;
    }
    const Held& h = held_[p];
    if (h.round == held_round_ && h.num_update == e &&
        (e == 0 || K.born[e - 1] <= h.births)) {
      r.touched = h.touched;
      std::copy(h.path, h.path + 2, r.path);
    }
  }

  void addExtra(const HighsNodeLp& K, int l, double v) {
    if (!(std::fabs(v) > TINY)) return;
    extra_row_.push_back(K.rowOf[l]);
    extra_value_.push_back(v);
  }

  // the right-hand side of the factor
  void prepare(HighsNodeLp& K, Job& r) {
    r.rhs = (int)rhs_pivot_.size();
    r.extra = (int)extra_row_.size();
    if (r.num_update || r.p >= K.CAP)
      r.touched = applyUpdates(K, r.p, r.num_update);
    else {
      rhs_pivot_.push_back(r.p);
      rhs_value_.push_back(1);
    }
    r.rhs_end = (int)rhs_pivot_.size();
    r.num_extra = (int)extra_row_.size() - r.extra;
  }

  // what btran does before the factor. Rows that joined after INVERT are final.
  // Returns how many positions the updates leave
  int applyUpdates(HighsNodeLp& K, int p, int num_update) {
    double* a = K.rho.a.data();
    int* ix = K.rho.ix.data();
    int nk = 0;
    if (p >= K.CAP) {
      const int i = p - K.CAP;
      for (int q = K.ract[i]; q < K.rs[i + 1]; q++) {
        const int l = K.pos[K.ri[q]];
        if (l != K.Z) {
          a[l] = -K.rv[q];
          ix[nk++] = l;
        }
      }
    } else {
      a[p] = 1;
      ix[nk++] = p;
    }
    double* G = K.g.data();
    const double* E = K.E;
    const size_t S = K.S_;
    for (int k = 0; k < nk; k++)
      HighsNodeLp::axpy(G, a[ix[k]], E + ix[k] * S, num_update);
    for (int e = num_update - 1; e >= 0; e--) {
      const int r = K.er[e];
      const double old = a[r], s = G[e];
      G[e] = 0;
      if (old == 0 && s == 0) continue;
      double nw = (old - s) * K.einv[e];
      if (std::fabs(nw) <= TINY) nw = 0;
      if (old == 0) ix[nk++] = r;
      a[r] = nw == 0 ? MARK : nw;
      HighsNodeLp::axpy(G, nw - old, E + r * S, e);
      if (K.etype[e] && nw != 0)
        for (int q = K.ers[e]; q < K.ers[e + 1]; q++) {
          const int l = K.eri[q];
          const double dv = -K.erv[q] * nw;
          double t = a[l];
          if (t == 0) ix[nk++] = l;
          t += dv;
          a[l] = t == 0 ? MARK : t;
          HighsNodeLp::axpy(G, dv, E + l * S, e);
        }
    }
    for (int k = 0; k < nk; k++) {
      const int l = ix[k];
      if (l < K.k0) {
        rhs_pivot_.push_back(l);
        rhs_value_.push_back(a[l]);
      } else
        addExtra(K, l, a[l]);
    }
    if (p >= K.CAP) addExtra(K, p, 1);
    for (int k = 0; k < nk; k++) a[ix[k]] = 0;
    return nk;
  }

  // the rows in todo_: the path in the highest bit, and the place in job_
  void solveRows(HighsNodeLp& K) {
    for (uint64_t key : todo_) {
      Job& r = job_[key % kWindow];
      if (r.rhs < 0) prepare(K, r);
    }
    if (todo_.size() > 2 * W) {
      if (sorted_ver_ != K.ver) sortPivots(K);
      for (uint64_t& key : todo_) {
        const Job& r = job_[key % kWindow];
        if (r.rhs == r.rhs_end) continue;
        int last = 0;
        for (int k = r.rhs; k < r.rhs_end; k++)
          last = std::max(last, last_pivot_[rhs_pivot_[k]]);
        key |= (uint64_t)(r.num_update > 0) << 62 |
               (uint64_t)place_l_[last] << 35 |
               (uint64_t)place_u_[rhs_pivot_[r.rhs]] << 8;
      }
      std::sort(todo_.begin(), todo_.end());
    }
    for (int dense = 0; dense < 2; dense++) {
      Job* row[W];
      int nb = 0;
      for (uint64_t key : todo_) {
        if ((int)(key >> 63) != dense) continue;
        row[nb++] = &job_[key % kWindow];
        if (nb < W) continue;
        solveLanes(K, row, nb, dense);
        nb = 0;
      }
      if (nb) solveLanes(K, row, nb, dense);
    }
  }

  void solveLanes(HighsNodeLp& K, Job** row, int nb, bool dense) {
    if (work_.size() < (size_t)W * (K.k0 + 1)) work_.assign(W * (K.k0 + 1), 0);
    double* A = (double*)(((uintptr_t)work_.data() + 63) & ~(uintptr_t)63);
    for (int l = 0; l < nb; l++)
      for (int k = row[l]->rhs; k < row[l]->rhs_end; k++) {
        A[(size_t)W * rhs_pivot_[k] + l] = rhs_value_[k];
        setb(K.B.data(), rhs_pivot_[k]);
      }
    const int begin = num_pivot_;
    // eight more, since a row is read by eight pivots
    if (pivot_row_.size() < (size_t)begin + K.k0 + 8) {
      const size_t size = 2 * (size_t)(begin + K.k0 + 8);
      pivot_row_.resize(size);
      pivot_lanes_.resize(size);
      pivot_value_.resize(W * size);
    }
    int64_t num[W];
    if (nb > W / 2) {
      passU<H>(K, A, dense);
      passL<H>(K, A, dense, num);
    } else {
      passU<Q>(K, A, dense);
      passL<Q>(K, A, dense, num);
    }
    for (int l = 0; l < nb; l++) {
      Job& r = *row[l];
      const int count = (int)num[l] + r.num_extra - (r.p >= K.CAP);
      r.path[dense] = {begin,   num_pivot_ - begin, l,
                       r.extra, r.num_extra,        count};
    }
  }

  // x -= sum of e->v times the row e->i for the entries e in [begin, end), one
  // after the other from the first one, or back from the last one
  template <int R, bool Back>
  static void pull(const double* A, Reg* x, const HighsNodeLp::Ent* begin,
                   const HighsNodeLp::Ent* end) {
    for (std::ptrdiff_t left = end - begin; left > 0; left--) {
      const HighsNodeLp::Ent* e = Back ? begin + (left - 1) : end - left;
      const double* q = A + (size_t)W * e->i;
      const Reg v = fill(e->v);
      for (int h = 0; h < R; h++) x[h] = minus(x[h], times(v, load(q + h * L)));
    }
  }
  // row index[e] -= value[e] times x for the entries [e, end)
  template <int R>
  static void push(double* A, const Reg* x, const int* index,
                   const double* value, int e, int end, uint64_t* b) {
    for (; e < end; e++) {
      double* q = A + (size_t)W * index[e];
      const Reg v = fill(value[e]);
      for (int h = 0; h < R; h++)
        store(q + h * L, minus(load(q + h * L), times(v, x[h])));
      setb(b, index[e]);
    }
  }
  // passes the values x of a pivot on, unless they are all zero. The dense path
  // only marks the pivots that will read them
  template <int R>
  static bool passOn(double* A, const Reg* x, bool dense, const int* index,
                     const double* value, int e, int end, uint64_t* b) {
    const bool low = anyNonzero(x), high = R > Q && anyNonzero(x + R - Q);
    if (!low && !high) return false;
    if (dense)
      for (; e < end; e++) setb(b, index[e]);
    else if (!high)
      push<Q>(A, x, index, value, e, end, b);
    else if (!low)
      push<Q>(A + W / 2, x + R - Q, index, value, e, end, b);
    else
      push<R>(A, x, index, value, e, end, b);
    return true;
  }

  template <int R>
  void passU(HighsNodeLp& K, double* A, bool dense) {
    uint64_t *b = K.B.data(), *b2 = K.B2.data();
    const int nw = (K.k0 >> 6) + 1;
    const Reg tiny = fill(TINY);
    for (int wd = 0; wd < nw; wd++)
      while (b[wd]) {
        const int t = wd * 64 + __builtin_ctzll(b[wd]);
        b[wd] &= b[wd] - 1;
        double* a = A + (size_t)W * t;
        const Reg f = fill(K.uinv[t]);
        Reg x[H];
        for (int h = 0; h < R; h++) x[h] = load(a + h * L);
        if (!dense)
          for (int h = 0; h < R; h++) x[h] = both(x[h], isAbove(x[h], tiny));
        for (int h = 0; h < R; h++) x[h] = times(x[h], f);
        if (dense)
          pull<R, false>(A, x, K.SU.data() + K.us[t],
                         K.SU.data() + K.us[t + 1]);
        for (int h = 0; h < R; h++) store(a + h * L, x[h]);
        if (passOn<R>(A, x, dense, K.uri.data(), K.urv.data(), K.urs[t],
                      K.urs[t + 1], b))
          setb(b2, t);
      }
  }

  // A pivot is final when its turn comes: its values move to the results
  template <int R>
  void passL(HighsNodeLp& K, double* A, bool dense, int64_t* num) {
    uint64_t* b2 = K.B2.data();
    const Reg tiny = fill(TINY), zero = fill(0);
    Num n[H];
    for (int h = 0; h < R; h++) n[h] = Num();
    int k = num_pivot_;
    for (int wd = K.k0 >> 6; wd >= 0; wd--)
      while (b2[wd]) {
        const int s = 63 - __builtin_clzll(b2[wd]);
        b2[wd] ^= uint64_t{1} << s;
        const int t = wd * 64 + s;
        double *a = A + (size_t)W * t, *to = &pivot_value_[(size_t)W * k];
        Reg x[H];
        for (int h = 0; h < R; h++) x[h] = load(a + h * L);
        if (dense)
          pull<R, true>(A, x, K.SL.data() + K.ls[t], K.SL.data() + K.ls[t + 1]);
        unsigned lanes = 0;
        for (int h = 0; h < R; h++) {
          const Reg is = isAbove(x[h], tiny);
          n[h] = count(n[h], is);
          lanes |= bits(is) << (h * L);
          store(to + h * L, x[h]);
        }
        pivot_row_[k] = K.rowOf[t];
        pivot_lanes_[k] = (uint8_t)lanes;
        k += lanes != 0;
        // later pivots of the dense path still read the values
        for (int h = 0; h < R; h++) store(a + h * L, dense ? x[h] : zero);
        if (dense) clear_.push_back(t);
        if (K.lrs[t] < K.lrs[t + 1])
          passOn<R>(A, x, dense, K.lri.data(), K.lrv.data(), K.lrs[t],
                    K.lrs[t + 1], b2);
      }
    for (int t : clear_)
      for (int h = 0; h < R; h++) store(A + (size_t)W * t + h * L, zero);
    clear_.clear();
    num_pivot_ = k;
    for (int h = 0; h < R; h++) store(num + h * L, n[h]);
  }

  // Rows that end their pass through U in the same tree of the rows of L have
  // most of the work in common
  void sortPivots(const HighsNodeLp& K) {
    const int k0 = K.k0;
    sorted_ver_ = K.ver;
    last_pivot_.resize(k0);
    place_l_.resize(k0);
    place_u_.resize(k0);
    tmp_.resize(3 * k0 + 1);
    int *parent = tmp_.data(), *size = parent + k0, *next = size + k0;
    // numbers the nodes of a forest from the roots down. Parents come after
    // their children in the order of the pivots, or before them
    auto number = [&](bool after, std::vector<int>& place) {
      for (int s = 0; s < k0; s++) size[s] = 1;
      for (int s = 0; s < k0; s++) {
        const int t = after ? s : k0 - 1 - s;
        if (parent[t] >= 0) size[parent[t]] += size[t];
      }
      int roots = 0;
      for (int s = 0; s < k0; s++) {
        const int t = after ? k0 - 1 - s : s;
        int& at = parent[t] >= 0 ? next[parent[t]] : roots;
        place[t] = at;
        at += size[t];
        next[t] = place[t] + 1;
      }
    };
    for (int t = k0 - 1; t >= 0; t--) {
      int last = t, first = k0;
      for (int e = K.urs[t]; e < K.urs[t + 1]; e++) {
        last = std::max(last, last_pivot_[K.uri[e]]);
        first = std::min(first, K.uri[e]);
      }
      last_pivot_[t] = last;
      parent[t] = first < k0 ? first : -1;
    }
    number(true, place_u_);
    for (int t = 0; t < k0; t++) {
      parent[t] = -1;
      for (int e = K.lrs[t]; e < K.lrs[t + 1]; e++)
        parent[t] = std::max(parent[t], K.lri[e]);
    }
    number(false, place_l_);
  }
};

}  // namespace nodelp
#endif

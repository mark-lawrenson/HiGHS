/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file mip/HighsNodeLu.h
 * @brief LU factors of a basis for HighsNodeLp, without its slack rows
 *
 * The pivots, their order, the numbers and the order of the entries are those
 * of HFactor::build with its default settings, to the last bit. HFactor gives
 * every basic slack a pivot of its own and lets it take part in each pass over
 * the rows. No decision depends on these pivots, since a row that has one is
 * out of the count of every column, so that they are left out here:
 *
 * - Unit columns and singletons (buildSimple, 1 and 2). Each pass visits the
 *   columns in the same order. After the first, a column is read again only if
 *   a row became a singleton or one of two open rows of the column has pivoted.
 * - The rest by Markowitz pivots (buildSimple, 3, and buildKernel), with rows
 *   and columns renumbered in the order in which HFactor lists them. All ties
 *   are broken by the order of the count lists and of the entries in a row or a
 *   column, which are kept as HFactor keeps them. The largest value of a column
 *   is found when the search asks for it.
 *
 * A pivot that HFactor defers as too small leaves a row or a column without a
 * pivot, so that the basis is singular in the end. This stops at once.
 */
#ifndef HIGHS_NODE_LU_H_
#define HIGHS_NODE_LU_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
#include <emmintrin.h>
#define HIGHS_NODE_LU_SSE2
#endif

#include "lp_data/HConst.h"
#include "util/HFactorConst.h"

#if !defined(__GNUC__) && !defined(__clang__)
#include "util/HighsHash.h"
// GCC's builtins for compilers without them, such as MSVC, as far as the kernel
// uses them. The word is never zero
namespace nodelp {
inline int __builtin_clzll(const uint64_t word) {
  return 63 - HighsHashHelpers::log2i(word);
}
inline int __builtin_ctzll(const uint64_t word) {
  return HighsHashHelpers::log2i(word & (~word + 1));
}
}  // namespace nodelp
#endif

namespace nodelp {

// Memory that keeps its size and is only cleared when it grows
template <class T>
class Room {
  std::unique_ptr<T[]> p_;
  size_t size_ = 0;

 public:
  T* data() const { return p_.get(); }
  size_t bytes() const { return size_ * sizeof(T); }
  // at least k entries, of which the first used ones keep their values
  T* need(size_t k, size_t used = 0) {
    if (size_ < k) {
      const size_t size = k + k / 2 + 16;
      std::unique_ptr<T[]> q(new T[size]());
      std::copy(p_.get(), p_.get() + used, q.get());
      p_ = std::move(q);
      size_ = size;
    }
    return p_.get();
  }
};

class NodeLu {
 public:
  // What a row has in at[] before its pivot: kOpen, or kSingle if one column is
  // left with an entry in it. A row that has a pivot or a basic slack has a
  // number that is not negative.
  enum { kOpen = -1, kSingle = -2 };

  // By pivot, in the caller's memory: its row, its column, 1 / pivot, where its
  // entries begin in L and U (one more than pivots), and where those on the
  // slack rows begin and end
  struct Pivots {
    int *row, *col;
    double* inverse;
    int *l_start, *u_start, *s_start, *s_end;
  };
  // The entries of L and U by column. The index is the pivot of their row
  Room<int> li, ui;
  Room<double> lv, uv;
  int num_l = 0, num_u = 0, num_s = 0;

  void setup(int num_row) {
    count_.assign(num_row, 0);
    row_bits_.assign(num_row / 64 + 1, 0);
  }

  // Factorises the columns cols[0..nc) of the matrix on the rows rows[0..nc).
  // Returns false if they are singular there. at is by row: kOpen for these
  // rows, which get their pivot instead, and a number from slack on for all
  // others. si and sv take the entries on the others, with that number as
  // index. row_count is by pivot and gets the number of entries in its row of
  // L. Overwrites cols.
  bool build(const int* start, const int* index, const double* value, int nc,
             int* cols, const int* rows, int* at, int slack, int* si,
             double* sv, const Pivots& out, int* row_count);

 private:
  struct Col {
    int begin, num;  // the active entries
    int out, end;    // the entries on pivoted rows, from the last one back
    int next, prev;
    double least;  // of an acceptable pivot, or negative if not known
  };
  struct Row {
    int begin, num, room;
    int next, prev;
    int before;  // num when the pivot began
    int step;    // the last pivot whose column has an entry in the row
    int row;     // of the matrix
  };
  struct Two {
    int a, b;
  };
  static const int kShift = 40;

  // by row: how many columns without a pivot have an entry, and the sum of
  // their numbers below that
  std::vector<uint64_t> count_;
  std::vector<uint64_t> row_bits_;
  Room<Two> watch_;
  Room<int> todo_;
  // kernel
  Room<Col> c_;
  Room<Row> r_;
  Room<int> ci_, ri_, col_head_, row_head_, stamp_;
  Room<double> cv_, multiplier_;

  template <class T>
  static void link(int* head, T* list, int i, int count) {
    const int next = head[count];
    list[i].prev = -2 - count;
    list[i].next = next;
    head[count] = i;
    if (next >= 0) list[next].prev = i;
  }
  template <class T>
  static void unlink(int* head, T* list, int i) {
    const int prev = list[i].prev, next = list[i].next;
    if (prev >= 0)
      list[prev].next = next;
    else
      head[-prev - 2] = next;
    if (next >= 0) list[next].prev = prev;
  }
  // The position of x in a, where it is known to be. May read three entries
  // beyond it
  static int find(const int* a, int x) {
    int k = 0;
#ifdef HIGHS_NODE_LU_SSE2
    const __m128i key = _mm_set1_epi32(x);
    for (;; k += 4) {
      const int hits = _mm_movemask_ps(_mm_castsi128_ps(
          _mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(a + k)), key)));
      if (hits) return k + __builtin_ctz(hits);
    }
#else
    while (a[k] != x) k++;
    return k;
#endif
  }
  // The same where x can be missing from a[0..num): num then
  static int find(const int* a, int num, int x) {
#ifdef HIGHS_NODE_LU_SSE2
    const __m128i key = _mm_set1_epi32(x);
    for (int k = 0; k < num; k += 4) {
      const int hits = _mm_movemask_ps(_mm_castsi128_ps(
          _mm_cmpeq_epi32(_mm_loadu_si128((const __m128i*)(a + k)), key)));
      if (hits) return std::min(k + __builtin_ctz(hits), num);
    }
    return num;
#else
    int k = 0;
    while (k < num && a[k] != x) k++;
    return k;
#endif
  }
  static double leastPivot(const double* v, int num) {
    double largest = 0;
    for (int k = 0; k < num; k++) largest = std::max(largest, std::fabs(v[k]));
    return std::max(largest * kDefaultPivotThreshold, kDefaultPivotTolerance);
  }
  bool kernel(const int* start, const int* index, const double* value, int nk,
              int k, const int* cols, const int* rows, int nc, int* at,
              int slack, int* si, double* sv, const Pivots& out);
};

inline bool NodeLu::build(const int* start, const int* index,
                          const double* value, const int nc, int* cols,
                          const int* rows, int* at, const int slack, int* si,
                          double* sv, const Pivots& out, int* row_count) {
  out.l_start[0] = out.u_start[0] = 0;
  uint64_t* count = count_.data();
  for (int t = 0; t < nc; t++) count[rows[t]] = 0;

  // Unit columns pivot at once. The others are counted by row
  int k = 0, num = 0;
  size_t nz = 0;
  const uint64_t one = uint64_t{1} << kShift;
  for (int t = 0; t < nc; t++) {
    const int j = cols[t], begin = start[j], end = start[j + 1];
    if (end - begin == 1 && value[begin] == 1 && at[index[begin]] == kOpen) {
      const int i = index[begin];
      at[i] = k;
      out.row[k] = i;
      out.col[k] = j;
      out.inverse[k] = 1;
      out.s_start[k] = out.s_end[k] = 0;
      k++;
      out.l_start[k] = out.u_start[k] = 0;
      continue;
    }
    const uint64_t key = one + num;
    for (int e = begin; e < end; e++) count[index[e]] += key;
    nz += end - begin;
    cols[num++] = j;
  }
  for (int t = 0; t < nc; t++) {
    const int i = rows[t];
    if (at[i] < 0 && count[i] >> kShift == 1) at[i] = kSingle;
  }

  int* li = this->li.need(nz + 1);
  int* ui = this->ui.need(nz + 1);
  double* lv = this->lv.need(nz + 1);
  double* uv = this->uv.need(nz + 1);
  int nl = 0, nu = 0, ns = 0;
  Two* watch = watch_.need(num);
  int* todo = todo_.need(num);
  int left = num;
  for (bool first = true; left > 0; first = false) {
    int keep = 0;
    for (int i = 0; i < left; i++) {
      const int t = first ? i : todo[i];
      if (!first && at[watch[t].a] == kOpen && at[watch[t].b] == kOpen) {
        todo[keep++] = t;
        continue;
      }
      // Write the entries behind those of the factors, as if this were a pivot
      const int j = cols[t];
      size_t end_l = nl, end_u = nu, end_s = ns;
      for (int e = start[j]; e < start[j + 1]; e++) {
        // to all three, since which one it is can't be foreseen. Only one keeps
        // it, and the others are overwritten
        const int i_row = index[e], p = at[i_row];
        const double v = value[e];
        li[end_l] = i_row;
        lv[end_l] = v;
        ui[end_u] = p;
        uv[end_u] = v;
        si[end_s] = p;
        sv[end_s] = v;
        end_l += p < 0;
        end_u += (unsigned)p < (unsigned)slack;
        end_s += p >= slack;
      }
      const int na = (int)end_l, u = (int)end_u, s = (int)end_s;
      if (na == nl) return false;
      int e = nl;
      if (na - nl > 1) {
        while (e < na && at[li[e]] != kSingle) e++;
        if (e == na) {
          watch[t].a = li[nl];
          watch[t].b = li[nl + 1];
          todo[keep++] = t;
          continue;
        }
      }
      const int i_row = li[e];
      const double inverse = 1 / lv[e];
      if (na - nl > 1) {
        for (int f = nl; f < na; f++) {
          if (f == e) continue;
          const int r = li[f];
          li[nl] = r;
          lv[nl++] = lv[f] * inverse;
          count[r] -= one + t;
          if (count[r] >> kShift == 1) {
            at[r] = kSingle;
            watch[count[r] & (one - 1)].a = r;
          }
        }
      }
      at[i_row] = k;
      out.row[k] = i_row;
      out.col[k] = j;
      out.inverse[k] = inverse;
      out.s_start[k] = ns;
      out.s_end[k] = ns = s;
      k++;
      out.l_start[k] = nl;
      out.u_start[k] = nu = u;
    }
    if (keep == left) break;
    left = keep;
  }
  const int nl0 = nl;
  num_l = nl;
  num_u = nu;
  num_s = ns;
  if (left && !kernel(start, index, value, left, k, cols, rows, nc, at, slack,
                      si, sv, out))
    return false;
  // L was written before the pivots of its rows were known
  std::fill_n(row_count, nc, 0);
  li = this->li.data();
  for (int e = 0; e < nl0; e++) {
    const int p = at[li[e]];
    li[e] = p;
    row_count[p]++;
  }
  const Row* R = r_.data();
  for (int e = nl0; e < num_l; e++) {
    const int p = R[li[e]].step;
    li[e] = p;
    row_count[p]++;
  }
  return true;
}

inline bool NodeLu::kernel(const int* start, const int* index,
                           const double* value, const int nk, int k,
                           const int* cols, const int* rows, const int nc,
                           int* at, const int slack, int* si, double* sv,
                           const Pivots& out) {
  const int* todo = todo_.data();
  int nl = num_l, nu = num_u, ns = num_s;

  // Number the open rows in increasing order
  Row* R = r_.need(nk);
  Col* C = c_.need(nk);
  int* row_head = row_head_.need(nk + 1);
  int* col_head = col_head_.need(nk + 1);
  std::fill_n(row_head, nk + 1, -1);
  std::fill_n(col_head, nk + 1, -1);
  uint64_t* bits = row_bits_.data();
  for (int t = 0; t < nc; t++)
    if (at[rows[t]] < 0) bits[rows[t] >> 6] |= uint64_t{1} << (rows[t] & 63);
  int r_top = 0;
  for (size_t w = 0, q = 0; w < row_bits_.size(); w++)
    while (bits[w]) {
      const int i = w * 64 + __builtin_ctzll(bits[w]);
      bits[w] &= bits[w] - 1;
      const int num = count_[i] >> kShift;
      if (num == 0) {
        std::fill(row_bits_.begin(), row_bits_.end(), 0);
        return false;
      }
      R[q].row = i;
      R[q].begin = r_top;
      R[q].num = 0;
      R[q].room = 2 * num;
      R[q].step = -1;
      r_top += 2 * num;
      link(row_head, R, q, num);
      at[i] = ~(int)q++;
    }
  int* ri = ri_.need(r_top + 4);

  int c_top = 0;
  for (int c = 0; c < nk; c++) {
    const int j = cols[todo[c]];
    c_top += 2 * (start[j + 1] - start[j]);
  }
  int* ci = ci_.need(c_top + 4);
  double* cv = cv_.need(c_top + 4);
  c_top = 0;
  for (int c = 0; c < nk; c++) {
    const int j = cols[todo[c]];
    int p = c_top;
    for (int e = start[j]; e < start[j + 1]; e++) {
      const int i = at[index[e]];
      if (i >= 0) continue;
      ci[p] = ~i;
      cv[p++] = value[e];
      ri[R[~i].begin + R[~i].num++] = c;
    }
    C[c].begin = c_top;
    C[c].num = p - c_top;
    c_top += 2 * C[c].num;
    C[c].out = C[c].end = c_top;
    C[c].least = -1;
    link(col_head, C, c, C[c].num);
  }

  double* multiplier = multiplier_.need(nk);
  int* stamp = stamp_.need(nk);
  std::fill_n(multiplier, nk, 0.0);
  std::fill_n(stamp, nk, 0);
  int step = 0;
  int* li = this->li.data();
  int* ui = this->ui.data();
  double* lv = this->lv.data();
  double* uv = this->uv.data();

  for (int left = nk - 1; left >= 0; left--) {
    // Search. pe and re are where the pivot is in its column and its row, if
    // that is known
    int pc = col_head[1], pr = row_head[1], pe = -1, re = -1;
    if (pc >= 0) {
      pe = C[pc].begin;
      pr = ci[pe];
    } else if (pr >= 0) {
      re = R[pr].begin;
      pc = ri[re];
    } else {
      // HFactor goes on until it has read enough columns and rows, but takes
      // only a smaller merit than the best. All rows and columns of smaller
      // count are read by now, so that an entry not seen yet has a merit of at
      // least (count - 1)^2, and of (count - 1) * count once all columns of
      // this count are read: stop when the best is no larger
      const int limit = std::min(left, 8);
      int tried = 0;
      int64_t merit = INT64_MAX;
      bool found = false;
      for (int count = 2; !found && count <= nk; count++) {
        const int64_t other = count - 1;
        if (merit <= other * other) break;
        for (int c = col_head[count]; c >= 0; c = C[c].next) {
          const int begin = C[c].begin;
          if (C[c].least < 0) C[c].least = leastPivot(cv + begin, count);
          const double least = C[c].least;
          for (int e = begin; e < begin + count; e++) {
            const int r = ci[e];
            const int64_t m = other * (R[r].num - 1);
            if (m < merit && std::fabs(cv[e]) >= least) {
              merit = m;
              pc = c;
              pr = r;
              pe = e;
              re = -1;
            }
          }
          if (merit <= other * other || (tried++ >= limit && pc >= 0)) {
            found = true;
            break;
          }
        }
        if (merit <= other * (found ? other : count)) break;
        for (int r = row_head[count]; r >= 0; r = R[r].next) {
          const int begin = R[r].begin;
          for (int e = begin; e < begin + count; e++) {
            const int c = ri[e];
            const int64_t m = other * (C[c].num - 1);
            if (m >= merit) continue;
            const int f = C[c].begin + find(ci + C[c].begin, r);
            if (C[c].least < 0)
              C[c].least = leastPivot(cv + C[c].begin, C[c].num);
            if (std::fabs(cv[f]) >= C[c].least) {
              merit = m;
              pc = c;
              pr = r;
              pe = f;
              re = e;
            }
          }
          if (merit <= other * count || (tried++ >= limit && pc >= 0)) {
            found = true;
            break;
          }
          if (found) break;
        }
      }
      if (pc < 0) return false;
    }

    // Take the pivot out of its column and its row
    Col& P = C[pc];
    Row& Q = R[pr];
    if (pe < 0) pe = P.begin + find(ci + P.begin, pr);
    if (re < 0) re = Q.begin + find(ri + Q.begin, pc);
    const double pivot = cv[pe];
    if (std::fabs(pivot) < kDefaultPivotTolerance) return false;
    P.num--;
    ci[pe] = ci[P.begin + P.num];
    cv[pe] = cv[P.begin + P.num];
    Q.num--;
    ri[re] = ri[Q.begin + Q.num];
    unlink(col_head, C, pc);
    unlink(row_head, R, pr);

    // The rest of the column goes to L. Each row makes room for the fill that
    // it may get
    const int n = P.num, l0 = nl;
    if (n) {
      li = this->li.need(nl + n, nl);
      lv = this->lv.need(nl + n, nl);
      for (int e = P.begin; e < P.begin + n; e++) {
        const int r = ci[e];
        const double v = cv[e] / pivot;
        li[nl] = r;
        lv[nl++] = v;
        multiplier[r] = v;
        Row& X = R[r];
        X.before = X.num;
        X.step = k;
        X.num--;
        ri[X.begin + find(ri + X.begin, pc)] = ri[X.begin + X.num];
        if (X.num + Q.num > X.room) {
          X.room = 2 * (X.num + Q.num);
          ri = ri_.need(r_top + X.room + 4, r_top);
          std::copy(ri + X.begin, ri + X.begin + X.num, ri + r_top);
          X.begin = r_top;
          r_top += X.room;
        }
      }
    }

    // The entries above go to U, the last one first
    out.s_start[k] = ns;
    const int j = cols[todo[pc]];
    const int above = P.end - P.out + start[j + 1] - start[j];
    ui = this->ui.need(nu + above, nu);
    uv = this->uv.need(nu + above, nu);
    for (int e = P.out; e < P.end; e++) {
      ui[nu] = ci[e];
      uv[nu++] = cv[e];
    }
    for (int e = start[j + 1] - 1; e >= start[j]; e--) {
      const int p = at[index[e]];
      if (p < 0) continue;
      if (p >= slack) {
        si[ns] = p;
        sv[ns++] = value[e];
      } else {
        ui[nu] = p;
        uv[nu++] = value[e];
      }
    }

    // Eliminate from the other columns of the pivot row
    for (int re = Q.begin; re < Q.begin + Q.num; re++) {
      const int c = ri[re];
      Col& X = C[c];
      const int before = X.num;
      X.least = -1;
      const int f = X.begin + find(ci + X.begin, pr);
      const double u = cv[f];
      X.num--;
      ci[f] = ci[X.begin + X.num];
      cv[f] = cv[X.begin + X.num];
      X.out--;
      ci[X.out] = k;
      cv[X.out] = u;
      if (n) {
        if (X.begin + X.num + n > X.out) {
          const int above = X.end - X.out, room = 2 * (X.num + n + above);
          ci = ci_.need(c_top + room + 4, c_top);
          cv = cv_.need(c_top + room + 4, c_top);
          std::copy(ci + X.begin, ci + X.begin + X.num, ci + c_top);
          std::copy(cv + X.begin, cv + X.begin + X.num, cv + c_top);
          X.begin = c_top;
          c_top += room;
          std::copy(ci + X.out, ci + X.end, ci + c_top - above);
          std::copy(cv + X.out, cv + X.end, cv + c_top - above);
          X.end = c_top;
          X.out = c_top - above;
        }
        int* index = ci + X.begin;
        double* value = cv + X.begin;
        int num = X.num;
        bool small = false;
        step++;
        if (4 * n <= num + 8) {
          // few rows: look for each
          for (int e = l0; e < nl; e++) {
            const int f = find(index, num, li[e]);
            if (f == num) continue;
            const double v = value[f] - u * lv[e];
            value[f] = v;
            stamp[li[e]] = step;
            small |= std::fabs(v) < kHighsTiny;
          }
        } else {
          for (int e = 0; e < num; e++) {
            const int r = index[e];
            const double v = value[e] - u * multiplier[r];
            value[e] = v;
            stamp[r] = step;
            small |= std::fabs(v) < kHighsTiny;
          }
        }
        if (small) {
          int keep = 0;
          for (int e = 0; e < num; e++) {
            const int r = index[e];
            const double v = value[e];
            if (std::fabs(v) < kHighsTiny && R[r].step == k) {
              Row& Y = R[r];
              Y.num--;
              ri[Y.begin + find(ri + Y.begin, c)] = ri[Y.begin + Y.num];
            } else {
              index[keep] = r;
              value[keep++] = v;
            }
          }
          num = keep;
        }
        for (int e = l0; e < nl; e++) {
          const int r = li[e];
          if (stamp[r] == step) continue;
          index[num] = r;
          value[num++] = -u * lv[e];
          ri[R[r].begin + R[r].num++] = c;
        }
        X.num = num;
      }
      if (X.num != before) {
        unlink(col_head, C, c);
        link(col_head, C, c, X.num);
      }
    }
    for (int e = l0; e < nl; e++) {
      const int r = li[e];
      multiplier[r] = 0;
      if (R[r].num != R[r].before) {
        unlink(row_head, R, r);
        link(row_head, R, r, R[r].num);
      }
    }

    Q.step = k;
    out.row[k] = Q.row;
    out.col[k] = j;
    out.inverse[k] = 1 / pivot;
    out.s_end[k] = ns;
    k++;
    out.l_start[k] = nl;
    out.u_start[k] = nu;
  }
  for (int r = 0; r < nk; r++) at[R[r].row] = R[r].step;
  num_l = nl;
  num_u = nu;
  num_s = ns;
  return true;
}
}  // namespace nodelp
#endif

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "presolve/HighsColumnMerging.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>

#include "../extern/pdqsort/pdqsort.h"
#include "util/HighsHash.h"

namespace presolve {

// a bound of a merged column, or a number of a merged row, isn't larger than
// this, so that a feasibility tolerance of 1e-6 still means something
static constexpr double kMaxMergedValue = 1e9;
// passes after which the classes are not looked at any further
static constexpr HighsInt kMaxNumPass = 100;

static uint64_t addCodes(uint64_t a, uint64_t b) {
  const uint64_t sum = a + b;
  return sum >= HighsHashHelpers::M61() ? sum - HighsHashHelpers::M61() : sum;
}

// the double, an integer of 53 bits times a power of two, modulo 2^61 - 1
static uint64_t valueCode(double value) {
  int exponent;
  const double mantissa = std::frexp(std::fabs(value), &exponent);
  // 2^61 is 1 in this field
  exponent = (exponent - 53) % 61;
  if (exponent < 0) exponent += 61;
  const uint64_t code = HighsHashHelpers::multiply_modM61(
      static_cast<uint64_t>(std::ldexp(mantissa, 53)), uint64_t{1} << exponent);
  return value < 0 && code != 0 ? HighsHashHelpers::M61() - code : code;
}

static bool isWhole(double value) {
  return std::isinf(value) || value == std::floor(value);
}

static double absIfFinite(double value) {
  return std::isinf(value) ? 0.0 : std::fabs(value);
}

namespace {
// a sum of doubles that knows whether it is exact
struct ExactSum {
  double hi = 0.0;
  double lo = 0.0;
  bool exact = true;

  // x + y = a + b, and x is the sum rounded to a double
  static void twoSum(double& x, double& y, double a, double b) {
    x = a + b;
    const double z = x - a;
    y = (a - (x - z)) + (b - z);
  }

  void add(double value) {
    double error;
    double lost;
    twoSum(hi, error, hi, value);
    twoSum(lo, lost, lo, error);
    twoSum(hi, lo, hi, lo);
    if (lost != 0.0) exact = false;
  }

  bool isDouble() const { return exact && lo == 0.0; }
  bool isZero() const { return hi == 0.0 && lo == 0.0; }
  bool operator==(const ExactSum& other) const {
    return hi == other.hi && lo == other.lo;
  }
};

// sums of coefficients over the cells that occur in a row or column
struct CellSums {
  std::vector<ExactSum> sum;
  std::vector<uint8_t> present;
  std::vector<HighsInt> cells;

  explicit CellSums(HighsInt num_cell) : sum(num_cell), present(num_cell) {}

  void add(HighsInt cell, double value) {
    if (!present[cell]) {
      present[cell] = true;
      cells.push_back(cell);
    }
    sum[cell].add(value);
  }

  void clear() {
    for (HighsInt cell : cells) {
      sum[cell] = ExactSum();
      present[cell] = false;
    }
    cells.clear();
  }

  // whether all sums agree. a cell that doesn't occur has the sum zero
  bool operator==(const CellSums& other) const {
    for (HighsInt cell : cells)
      if (!(sum[cell] == other.sum[cell])) return false;
    for (HighsInt cell : other.cells)
      if (!(sum[cell] == other.sum[cell])) return false;
    return true;
  }
};

// the rows of the network and the side of the bipartition they are on. two
// nodes can be tied to be on the same or on different sides
class Sides {
  std::vector<HighsInt> parent_;
  std::vector<HighsInt> size_;
  std::vector<uint8_t> differs_;
  std::vector<HighsInt> joined_;

 public:
  explicit Sides(HighsInt num_node)
      : parent_(num_node), size_(num_node, 1), differs_(num_node) {
    std::iota(parent_.begin(), parent_.end(), 0);
  }

  // the root of the node, and whether the node is on the other side
  std::pair<HighsInt, bool> find(HighsInt node) const {
    bool differs = false;
    while (parent_[node] != node) {
      differs ^= static_cast<bool>(differs_[node]);
      node = parent_[node];
    }
    return {node, differs};
  }

  // returns false if the nodes are tied in the other way already
  bool tie(HighsInt node0, HighsInt node1, bool differs) {
    auto root0 = find(node0);
    auto root1 = find(node1);
    if (root0.first == root1.first)
      return (root0.second != root1.second) == differs;
    if (size_[root0.first] > size_[root1.first]) std::swap(root0, root1);
    parent_[root0.first] = root1.first;
    differs_[root0.first] = (root0.second != root1.second) != differs;
    size_[root1.first] += size_[root0.first];
    joined_.push_back(root0.first);
    return true;
  }

  size_t numTies() const { return joined_.size(); }

  // take back all but the first ties
  void restore(size_t num_ties) {
    while (joined_.size() > num_ties) {
      const HighsInt node = joined_.back();
      joined_.pop_back();
      size_[parent_[node]] -= size_[node];
      parent_[node] = node;
      differs_[node] = false;
    }
  }
};
}  // namespace

HighsColumnMerging::HighsColumnMerging(const HighsLp& lp)
    : lp_(lp), num_col_(lp.num_col_), num_row_(lp.num_row_), num_node_(0) {
  assert(lp.a_matrix_.isColwise());
  assert(lp.integrality_.size() == static_cast<size_t>(num_col_));
}

void HighsColumnMerging::setup() {
  const std::vector<HighsInt>& start = lp_.a_matrix_.start_;
  const std::vector<HighsInt>& index = lp_.a_matrix_.index_;
  const std::vector<double>& value = lp_.a_matrix_.value_;
  const HighsInt num_nz = start[num_col_];

  whole_row_.assign(num_row_, true);
  row_max_.assign(num_row_, 0.0);
  for (HighsInt row = 0; row != num_row_; ++row) {
    whole_row_[row] =
        isWhole(lp_.row_lower_[row]) && isWhole(lp_.row_upper_[row]);
    row_max_[row] = std::max(absIfFinite(lp_.row_lower_[row]),
                             absIfFinite(lp_.row_upper_[row]));
  }

  a_code_.resize(num_nz);
  ar_start_.assign(num_row_ + 1, 0);
  for (HighsInt col = 0; col != num_col_; ++col) {
    const bool integer = lp_.integrality_[col] == HighsVarType::kInteger;
    for (HighsInt el = start[col]; el != start[col + 1]; ++el) {
      const HighsInt row = index[el];
      a_code_[el] = valueCode(value[el]);
      ++ar_start_[row + 1];
      row_max_[row] = std::max(row_max_[row], std::fabs(value[el]));
      if (!integer || !isWhole(value[el])) whole_row_[row] = false;
    }
  }
  std::partial_sum(ar_start_.begin(), ar_start_.end(), ar_start_.begin());
  ar_index_.resize(num_nz);
  ar_value_.resize(num_nz);
  ar_code_.resize(num_nz);
  std::vector<HighsInt> next(ar_start_.begin(), ar_start_.end() - 1);
  for (HighsInt col = 0; col != num_col_; ++col) {
    for (HighsInt el = start[col]; el != start[col + 1]; ++el) {
      const HighsInt pos = next[index[el]]++;
      ar_index_[pos] = col;
      ar_value_[pos] = value[el];
      ar_code_[pos] = a_code_[el];
    }
  }

  // columns that have to stay alone, and for the other integer columns a hash
  // of the entries that the members of a class have to share, because they
  // can't be entries of a network matrix
  std::vector<HighsInt> alone(num_col_, -1);
  std::vector<uint64_t> shared(num_col_, 0);
  for (HighsInt col = 0; col != num_col_; ++col) {
    switch (lp_.integrality_[col]) {
      case HighsVarType::kContinuous:
      case HighsVarType::kImplicitInteger:
        break;
      case HighsVarType::kInteger:
        if (!isWhole(lp_.col_lower_[col]) || !isWhole(lp_.col_upper_[col]))
          alone[col] = col;
        for (HighsInt el = start[col]; el != start[col + 1]; ++el) {
          const HighsInt row = index[el];
          if (whole_row_[row] && std::fabs(value[el]) == 1.0) continue;
          const uint64_t row_hash =
              HighsHashHelpers::hash(static_cast<uint64_t>(row)) &
              HighsHashHelpers::M61();
          shared[col] = addCodes(shared[col], HighsHashHelpers::multiply_modM61(
                                                  a_code_[el], row_hash));
        }
        break;
      default:
        alone[col] = col;
    }
  }
  if (lp_.fme_obj_col_ >= 0) alone[lp_.fme_obj_col_] = lp_.fme_obj_col_;

  const HighsInt num_element = num_col_ + num_row_;
  element_.resize(num_element);
  std::iota(element_.begin(), element_.end(), 0);
  position_.resize(num_element);
  cell_.resize(num_element);
  sum_.assign(num_element, 0);

  auto colKey = [&](HighsInt col) {
    return std::make_tuple(lp_.integrality_[col] == HighsVarType::kInteger,
                           alone[col], lp_.col_cost_[col], lp_.col_lower_[col],
                           lp_.col_upper_[col], shared[col]);
  };
  auto rowKey = [&](HighsInt element) {
    return std::make_tuple(lp_.row_lower_[element - num_col_],
                           lp_.row_upper_[element - num_col_]);
  };
  pdqsort(element_.begin(), element_.begin() + num_col_,
          [&](HighsInt a, HighsInt b) {
            return std::make_pair(colKey(a), a) < std::make_pair(colKey(b), b);
          });
  pdqsort(element_.begin() + num_col_, element_.end(),
          [&](HighsInt a, HighsInt b) {
            return std::make_pair(rowKey(a), a) < std::make_pair(rowKey(b), b);
          });
  HighsInt first = 0;
  for (HighsInt i = 0; i != num_element; ++i) {
    position_[element_[i]] = i;
    const bool last =
        i + 1 == num_col_ || i + 1 == num_element ||
        (i < num_col_ ? colKey(element_[i]) != colKey(element_[i + 1])
                      : rowKey(element_[i]) != rowKey(element_[i + 1]));
    if (!last) continue;
    addCell(first, i + 1 - first);
    first = i + 1;
  }
}

void HighsColumnMerging::addCell(HighsInt start, HighsInt size) {
  const HighsInt cell = numCells();
  cell_start_.push_back(start);
  cell_size_.push_back(size);
  queued_.push_back(true);
  queue_.push_back(cell);
  for (HighsInt i = start; i != start + size; ++i) cell_[element_[i]] = cell;
}

void HighsColumnMerging::refine() {
  // split cells until the elements of each cell have the same sum of
  // coefficients over every other cell
  const std::vector<HighsInt>& a_start = lp_.a_matrix_.start_;
  const std::vector<HighsInt>& a_index = lp_.a_matrix_.index_;
  while (!queue_.empty()) {
    const HighsInt cell = queue_.back();
    queue_.pop_back();
    queued_[cell] = false;
    const HighsInt end = cell_start_[cell] + cell_size_[cell];
    touched_.clear();
    auto add = [&](HighsInt element, uint64_t code) {
      if (cell_size_[cell_[element]] == 1) return;
      // the sum can pass zero, then the element is listed again
      if (sum_[element] == 0) touched_.push_back(element);
      sum_[element] = addCodes(sum_[element], code);
    };
    for (HighsInt i = cell_start_[cell]; i != end; ++i) {
      if (element_[i] < num_col_) {
        const HighsInt col = element_[i];
        for (HighsInt el = a_start[col]; el != a_start[col + 1]; ++el)
          add(num_col_ + a_index[el], a_code_[el]);
      } else {
        const HighsInt row = element_[i] - num_col_;
        for (HighsInt el = ar_start_[row]; el != ar_start_[row + 1]; ++el)
          add(ar_index_[el], ar_code_[el]);
      }
    }
    pdqsort(touched_.begin(), touched_.end(), [&](HighsInt a, HighsInt b) {
      return std::make_tuple(cell_[a], sum_[a], a) <
             std::make_tuple(cell_[b], sum_[b], b);
    });
    touched_.erase(std::unique(touched_.begin(), touched_.end()),
                   touched_.end());
    const HighsInt num_touched = static_cast<HighsInt>(touched_.size());
    HighsInt to = 0;
    for (HighsInt from = 0; from != num_touched; from = to) {
      const HighsInt split = cell_[touched_[from]];
      // skip elements with the sum zero, which come first
      while (to != num_touched && cell_[touched_[to]] == split) {
        if (sum_[touched_[to]] == 0) from = to + 1;
        ++to;
      }
      if (from != to) splitCell(split, from, to);
    }
    for (HighsInt element : touched_) sum_[element] = 0;
  }
}

void HighsColumnMerging::splitCell(HighsInt cell, HighsInt from, HighsInt to) {
  // split the cell by the sums of its touched elements, which are in order. all
  // other elements have the sum zero
  const HighsInt start = cell_start_[cell];
  const HighsInt end = start + cell_size_[cell];
  const HighsInt num_other = cell_size_[cell] - (to - from);
  if (num_other == 0 && sum_[touched_[from]] == sum_[touched_[to - 1]]) return;
  // move the touched elements to the end of the cell
  for (HighsInt k = to - 1; k >= from; --k) {
    const HighsInt element = touched_[k];
    const HighsInt new_position = end - (to - k);
    const HighsInt other = element_[new_position];
    element_[position_[element]] = other;
    position_[other] = position_[element];
    element_[new_position] = element;
    position_[element] = new_position;
  }
  // the largest part stays the cell: the sums over it follow from those over
  // the cell as it was and the other parts, so only these have to be queued
  parts_.clear();
  if (num_other > 0) parts_.emplace_back(start, num_other);
  for (HighsInt k = from; k != to;) {
    const HighsInt first = k;
    while (k != to && sum_[touched_[k]] == sum_[touched_[first]]) ++k;
    parts_.emplace_back(end - (to - first), k - first);
  }
  size_t largest = 0;
  for (size_t part = 1; part != parts_.size(); ++part)
    if (parts_[part].second > parts_[largest].second) largest = part;
  cell_start_[cell] = parts_[largest].first;
  cell_size_[cell] = parts_[largest].second;
  for (size_t part = 0; part != parts_.size(); ++part)
    if (part != largest) addCell(parts_[part].first, parts_[part].second);
}

void HighsColumnMerging::dissolve(HighsInt cell) {
  // the first element keeps the cell, see splitCell
  const HighsInt start = cell_start_[cell];
  const HighsInt end = start + cell_size_[cell];
  cell_size_[cell] = 1;
  for (HighsInt i = start + 1; i != end; ++i) addCell(i, 1);
}

HighsInt HighsColumnMerging::numRemovedCol() const {
  HighsInt num_removed = 0;
  for (HighsInt cell = 0; cell != numCells(); ++cell)
    if (isMergeable(cell)) num_removed += cell_size_[cell] - 1;
  return num_removed;
}

bool HighsColumnMerging::dissolveUnsplittable() {
  // dissolve the classes of integer columns with a sum that can't always be
  // split. returns whether there is any, and leaves the network otherwise
  const std::vector<HighsInt>& start = lp_.a_matrix_.start_;
  const std::vector<HighsInt>& index = lp_.a_matrix_.index_;
  const std::vector<double>& value = lp_.a_matrix_.value_;

  // large classes come first, since a class can only stay if its arcs fit to
  // those of the classes before it
  std::vector<HighsInt> order;
  for (HighsInt cell = 0; cell != numCells(); ++cell)
    if (isMergeable(cell) && isInteger(cell)) order.push_back(cell);
  pdqsort(order.begin(), order.end(), [&](HighsInt a, HighsInt b) {
    return std::make_pair(-cell_size_[a], a) <
           std::make_pair(-cell_size_[b], b);
  });

  // nodes are the rows, and behind them the sum of each class in the order
  Sides sides(num_row_ + static_cast<HighsInt>(order.size()));
  std::vector<HighsInt> num_seen(num_row_, 0);
  std::vector<double> first_value(num_row_);
  std::vector<uint8_t> open(num_row_, false);
  std::vector<HighsInt> rows;
  std::vector<HighsInt> failed;
  // the nodes of a column, with the sign of its entry
  using Entries = std::array<std::pair<HighsInt, bool>, 2>;
  std::vector<std::pair<HighsInt, Entries>> arcs;

  for (size_t k = 0; k != order.size(); ++k) {
    const HighsInt cell = order[k];
    const HighsInt size = cell_size_[cell];
    const HighsInt begin = cell_start_[cell];
    // a row is open unless all members have the same coefficient in it
    for (HighsInt i = begin; i != begin + size; ++i) {
      const HighsInt col = element_[i];
      for (HighsInt el = start[col]; el != start[col + 1]; ++el) {
        const HighsInt row = index[el];
        if (num_seen[row]++ == 0) {
          rows.push_back(row);
          first_value[row] = value[el];
          open[row] = false;
        } else if (value[el] != first_value[row]) {
          open[row] = true;
        }
      }
    }
    bool keep_sum = false;
    for (HighsInt row : rows) {
      if (num_seen[row] != size) open[row] = true;
      if (!open[row]) keep_sum = true;
      num_seen[row] = 0;
    }
    rows.clear();

    const HighsInt first = element_[begin];
    bool ok = size * std::max(absIfFinite(lp_.col_lower_[first]),
                              absIfFinite(lp_.col_upper_[first])) <=
              kMaxMergedValue;
    const size_t num_ties = sides.numTies();
    const size_t num_arcs = arcs.size();
    for (HighsInt i = begin; ok && i != begin + size; ++i) {
      const HighsInt col = element_[i];
      Entries entries;
      entries.fill(std::make_pair(-1, true));
      HighsInt num_entry = 0;
      if (keep_sum)
        entries[num_entry++].first = num_row_ + static_cast<HighsInt>(k);
      for (HighsInt el = start[col]; ok && el != start[col + 1]; ++el) {
        const HighsInt row = index[el];
        if (!open[row]) continue;
        ok = num_entry < 2 && whole_row_[row] && std::fabs(value[el]) == 1.0 &&
             cell_size_[cell_[num_col_ + row]] * row_max_[row] <=
                 kMaxMergedValue;
        if (ok) entries[num_entry++] = std::make_pair(row, value[el] > 0);
      }
      if (ok && num_entry == 2)
        ok = sides.tie(entries[0].first, entries[1].first,
                       entries[0].second == entries[1].second);
      arcs.emplace_back(col, entries);
    }
    if (ok) continue;
    sides.restore(num_ties);
    arcs.resize(num_arcs);
    failed.push_back(cell);
  }

  if (!failed.empty()) {
    for (HighsInt cell : failed) dissolve(cell);
    return true;
  }

  // with the signs of the rows on one side swapped, each column has at most one
  // entry of 1 and at most one of -1. it is the arc from the first to the
  // second
  num_node_ = 0;
  std::vector<HighsInt> node(num_row_ + order.size(), 0);
  arc_tail_.assign(num_col_, 0);
  arc_head_.assign(num_col_, 0);
  for (const auto& arc : arcs) {
    for (const auto& entry : arc.second) {
      if (entry.first == -1) continue;
      if (node[entry.first] == 0) node[entry.first] = ++num_node_;
      const bool is_tail = entry.second != sides.find(entry.first).second;
      HighsInt& end = is_tail ? arc_tail_[arc.first] : arc_head_[arc.first];
      assert(end == 0);
      end = node[entry.first];
    }
  }
  return false;
}

bool HighsColumnMerging::dissolveInexact(double small_matrix_value,
                                         bool& equitable) {
  // look at the partition with the doubles themselves: dissolve each class of
  // columns for which the merged model needs a number that isn't a double or a
  // coefficient that is too small, and find out whether all sums agree, as the
  // codes say. returns whether a class was dissolved
  const std::vector<HighsInt>& start = lp_.a_matrix_.start_;
  const std::vector<HighsInt>& index = lp_.a_matrix_.index_;
  const std::vector<double>& value = lp_.a_matrix_.value_;
  equitable = true;
  std::vector<uint8_t> failed(numCells(), false);
  CellSums first_sums(numCells());
  CellSums sums(numCells());

  for (HighsInt cell = 0; cell != numCells(); ++cell) {
    const bool is_col = element_[cell_start_[cell]] < num_col_;
    if (is_col) {
      if (cell_size_[cell] == 1) continue;
      const double size = cell_size_[cell];
      const double cost = lp_.col_cost_[element_[cell_start_[cell]]];
      if (!isInteger(cell) && std::fma(cost, size, -(cost * size)) != 0.0)
        failed[cell] = true;
    }
    for (HighsInt k = 0; k != cell_size_[cell]; ++k) {
      const HighsInt element = element_[cell_start_[cell] + k];
      CellSums& own_sums = k == 0 ? first_sums : sums;
      if (is_col) {
        for (HighsInt el = start[element]; el != start[element + 1]; ++el)
          own_sums.add(cell_[num_col_ + index[el]], value[el]);
      } else {
        const HighsInt row = element - num_col_;
        for (HighsInt el = ar_start_[row]; el != ar_start_[row + 1]; ++el)
          own_sums.add(cell_[ar_index_[el]], ar_value_[el]);
      }
      for (HighsInt other : own_sums.cells) {
        const ExactSum& sum = own_sums.sum[other];
        const HighsInt col_cell = is_col ? cell : other;
        // a sum over one coefficient is exact
        if (!sum.exact) failed[col_cell] = true;
        if (is_col || k != 0 || cell_size_[other] == 1 || isInteger(other))
          continue;
        // the coefficient of a merged continuous column
        if (!sum.isDouble() ||
            (sum.hi != 0.0 && std::fabs(sum.hi) <= small_matrix_value))
          failed[other] = true;
      }
      if (k == 0) continue;
      if (!(first_sums == sums)) equitable = false;
      sums.clear();
    }
    first_sums.clear();
  }

  bool dissolved = false;
  const HighsInt num_cell = numCells();
  for (HighsInt cell = 0; cell != num_cell; ++cell) {
    if (!failed[cell]) continue;
    assert(isMergeable(cell));
    dissolve(cell);
    dissolved = true;
  }
  return dissolved;
}

bool HighsColumnMerging::findClasses(double min_reduction,
                                     double small_matrix_value) {
  if (num_col_ == 0 || num_row_ == 0) return false;
  setup();
  // each pass takes classes apart, so that fewer columns go
  for (HighsInt pass = 0; pass != kMaxNumPass; ++pass) {
    refine();
    const HighsInt num_removed = numRemovedCol();
    if (num_removed == 0 || num_removed < min_reduction * num_col_)
      return false;
    if (dissolveUnsplittable()) continue;
    bool equitable;
    if (dissolveInexact(small_matrix_value, equitable)) continue;
    // two different sums can have the same code, but don't in practice
    if (!equitable) return false;

    // the classes and their members, in the order of the first member
    std::vector<HighsInt> class_index(numCells(), -1);
    std::vector<HighsInt> next;
    for (HighsInt col = 0; col != num_col_; ++col) {
      const HighsInt cell = cell_[col];
      if (cell_size_[cell] == 1) continue;
      if (class_index[cell] == -1) {
        class_index[cell] = numClasses();
        next.push_back(static_cast<HighsInt>(members_.size()));
        classes_.push_back(
            {static_cast<HighsInt>(lp_.sense_) * lp_.col_cost_[col], col,
             cell_size_[cell], isInteger(cell)});
        members_.resize(members_.size() + cell_size_[cell]);
      }
      members_[next[class_index[cell]]++] = {col, arc_tail_[col],
                                             arc_head_[col]};
    }
    return true;
  }
  return false;
}

void HighsColumnMerging::mergeModel(HighsLp& lp) {
  assert(&lp == &lp_);
  const HighsInt num_cell = numCells();
  // columns that stay keep their order, and new ones come behind them
  std::vector<HighsInt> col_of_cell(num_cell, -1);
  std::vector<HighsInt> kept_cols;
  new_col_index_.assign(num_col_, -1);
  for (HighsInt col = 0; col != num_col_; ++col) {
    const HighsInt cell = cell_[col];
    if (col_of_cell[cell] != -1 || (isMergeable(cell) && isInteger(cell)))
      continue;
    new_col_index_[col] = static_cast<HighsInt>(kept_cols.size());
    col_of_cell[cell] = new_col_index_[col];
    kept_cols.push_back(col);
  }
  for (const HighsPostsolveStack::MergedClass& merged : classes_) {
    if (!merged.integral) continue;
    col_of_cell[cell_[merged.col]] = static_cast<HighsInt>(kept_cols.size());
    kept_cols.push_back(merged.col);
  }

  // each class of rows becomes the first of them. it is multiplied by the size
  // of the class if the coefficient of a merged integer column would not be
  // whole otherwise. all rows of the class are added up then
  std::vector<uint8_t> done(num_cell, false);
  std::vector<double> row_lower;
  std::vector<double> row_upper;
  std::vector<std::string> row_names;
  std::vector<HighsInt> row_index;
  std::vector<HighsInt> col_index;
  std::vector<double> coefficient;
  CellSums sums(num_cell);
  std::vector<HighsInt> num_entry(num_cell, 0);
  std::vector<double> first_value(num_cell);
  std::vector<uint8_t> varies(num_cell, false);
  new_row_index_.assign(num_row_, -1);
  for (HighsInt row = 0; row != num_row_; ++row) {
    const HighsInt row_cell = cell_[num_col_ + row];
    if (done[row_cell]) continue;
    done[row_cell] = true;
    for (HighsInt el = ar_start_[row]; el != ar_start_[row + 1]; ++el) {
      const HighsInt cell = cell_[ar_index_[el]];
      sums.add(cell, ar_value_[el]);
      if (num_entry[cell]++ == 0) {
        first_value[cell] = ar_value_[el];
        varies[cell] = false;
      } else if (ar_value_[el] != first_value[cell]) {
        varies[cell] = true;
      }
    }
    // whether the row is open for a merged integer class, see
    // dissolveUnsplittable
    auto isOpen = [&](HighsInt cell) {
      return isInteger(cell) &&
             (varies[cell] || num_entry[cell] != cell_size_[cell]);
    };
    double scale = 1.0;
    for (HighsInt cell : sums.cells)
      if (isOpen(cell) && !sums.sum[cell].isZero())
        scale = cell_size_[row_cell];
    const HighsInt new_row = static_cast<HighsInt>(row_lower.size());
    const size_t num_nz = coefficient.size();
    for (HighsInt cell : sums.cells) {
      double merged_value;
      if (isOpen(cell))
        merged_value = sums.sum[cell].hi * scale / cell_size_[cell];
      else if (isInteger(cell))
        merged_value = first_value[cell] * scale;
      else
        merged_value = sums.sum[cell].hi * scale;
      num_entry[cell] = 0;
      if (merged_value == 0.0) continue;
      row_index.push_back(new_row);
      col_index.push_back(col_of_cell[cell]);
      coefficient.push_back(merged_value);
    }
    sums.clear();
    // a row in which everything cancels says nothing, unless it is infeasible
    if (coefficient.size() == num_nz && lp.row_lower_[row] <= 0.0 &&
        lp.row_upper_[row] >= 0.0)
      continue;
    new_row_index_[row] = new_row;
    row_lower.push_back(lp.row_lower_[row] * scale);
    row_upper.push_back(lp.row_upper_[row] * scale);
    if (!lp.row_names_.empty())
      row_names.push_back(std::move(lp.row_names_[row]));
  }

  const HighsInt num_col = static_cast<HighsInt>(kept_cols.size());
  std::vector<double> col_cost(num_col);
  std::vector<double> col_lower(num_col);
  std::vector<double> col_upper(num_col);
  std::vector<HighsVarType> integrality(num_col);
  std::vector<std::string> col_names(lp.col_names_.empty() ? 0 : num_col);
  for (HighsInt new_col = 0; new_col != num_col; ++new_col) {
    const HighsInt col = kept_cols[new_col];
    const HighsInt cell = cell_[col];
    const bool is_sum = isMergeable(cell) && isInteger(cell);
    const double size = cell_size_[cell];
    col_cost[new_col] = lp.col_cost_[col] * (is_sum ? 1.0 : size);
    col_lower[new_col] = lp.col_lower_[col] * (is_sum ? size : 1.0);
    col_upper[new_col] = lp.col_upper_[col] * (is_sum ? size : 1.0);
    // the common value of columns that are implied integer need not be whole
    integrality[new_col] = isMergeable(cell) && !is_sum
                               ? HighsVarType::kContinuous
                               : lp.integrality_[col];
    if (!lp.col_names_.empty())
      col_names[new_col] = std::move(lp.col_names_[col]);
  }

  std::vector<HighsInt> a_start(num_col + 1, 0);
  for (HighsInt col : col_index) ++a_start[col + 1];
  std::partial_sum(a_start.begin(), a_start.end(), a_start.begin());
  std::vector<HighsInt> next(a_start.begin(), a_start.end() - 1);
  std::vector<HighsInt> a_index(coefficient.size());
  std::vector<double> a_value(coefficient.size());
  for (size_t el = 0; el != coefficient.size(); ++el) {
    const HighsInt pos = next[col_index[el]]++;
    a_index[pos] = row_index[el];
    a_value[pos] = coefficient[el];
  }

  if (lp.fme_obj_col_ >= 0) lp.fme_obj_col_ = new_col_index_[lp.fme_obj_col_];
  // the classes and cells are only valid for the model as it was, which is lp_
  lp.num_col_ = num_col;
  lp.num_row_ = static_cast<HighsInt>(row_lower.size());
  lp.col_cost_ = std::move(col_cost);
  lp.col_lower_ = std::move(col_lower);
  lp.col_upper_ = std::move(col_upper);
  lp.integrality_ = std::move(integrality);
  lp.col_names_ = std::move(col_names);
  lp.row_lower_ = std::move(row_lower);
  lp.row_upper_ = std::move(row_upper);
  lp.row_names_ = std::move(row_names);
  lp.a_matrix_.start_ = std::move(a_start);
  lp.a_matrix_.index_ = std::move(a_index);
  lp.a_matrix_.value_ = std::move(a_value);
  lp.setMatrixDimensions();
}

void HighsColumnMerging::addReduction(
    HighsPostsolveStack& postsolve_stack) const {
  postsolve_stack.mergedColumns(num_node_, classes_, members_, new_row_index_,
                                new_col_index_);
}

}  // namespace presolve

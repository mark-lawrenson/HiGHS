/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_BOX_H_
#define HIGHS_BOX_H_

#include <cmath>
#include <vector>

#include "lp_data/HStruct.h"
#include "lp_data/HighsLp.h"
#include "mip/HighsWorkClock.h"
#include "util/HighsUtils.h"

// What the boxes are taken from: the presolved model, which may carry cuts as
// further rows, with a basis of its relaxation. Nothing changes it once it is
// made, so threads can share it.
struct HighsBoxModel {
  HighsLp lp;  // integrality included
  HighsBasis basis;
  std::vector<HighsInt> ARstart, ARindex;
  std::vector<double> ARvalue;
  double feastol;

  HighsBoxModel(HighsLp lp_, HighsBasis basis_, double feastol)
      : lp(std::move(lp_)), basis(std::move(basis_)), feastol(feastol) {
    addRowwise();
  }
  // For a model that is filled by HighsBox::extract, again and again
  explicit HighsBoxModel(double feastol) : feastol(feastol) {}

  void addRowwise() {
    highsSparseTranspose(lp.num_row_, lp.num_col_, lp.a_matrix_.start_,
                         lp.a_matrix_.index_, lp.a_matrix_.value_, ARstart,
                         ARindex, ARvalue);
  }
};

// A box around a point: some integer columns are fixed at its values, rows
// are propagated, and what stays free becomes a model of its own that holds
// only the free columns and the rows that can still bind.
//
// It reads nothing but the rows and columns of the presolved model, which stay
// as they are until a restart, so it can be used beside a search that changes
// the cut and conflict pools, the cliques and the domains.
class HighsBox {
 public:
  explicit HighsBox(const HighsBoxModel& model)
      : data_(model), model_(model.lp), feastol_(model.feastol) {}

  // Starts over with the model as it is now and these bounds, whatever was left
  // unfinished. Points of interest cost at most objLimit. Returns false if the
  // bounds leave no such point.
  bool reset(const std::vector<double>& lower, const std::vector<double>& upper,
             double objLimit) {
    numRow_ = model_.num_row_;
    rowmap_.assign(numRow_ + 1, -1);
    queued_.assign(numRow_ + 1, 0);
    queue_.clear();
    touchedRow_.assign(numRow_ + 1, 0);
    touched_.clear();
    baseLower_ = lower;
    baseUpper_ = upper;
    lower_ = lower;
    upper_ = upper;
    objLimit_ = objLimit;
    base_.assign(numRow_ + 1, Activity());
    for (HighsInt c = 0; c != model_.num_col_; ++c) {
      for (HighsInt p = model_.a_matrix_.start_[c];
           p != model_.a_matrix_.start_[c + 1]; ++p)
        base_[model_.a_matrix_.index_[p]].add(model_.a_matrix_.value_[p],
                                              lower_[c], upper_[c]);
      if (model_.col_cost_[c] != 0.0)
        base_[numRow_].add(model_.col_cost_[c], lower_[c], upper_[c]);
    }
    HighsWorkClock::add(HighsWorkClock::kBoxEntry,
                        model_.a_matrix_.numNz() + model_.num_col_);
    act_ = base_;
    trail_.clear();
    infeasible_ = false;
    numFree_ = 0;
    for (HighsInt c = 0; c != model_.num_col_; ++c)
      numFree_ += isInteger(c) && !isFixed(c);
    for (HighsInt r = 0; r <= numRow_; ++r) queueRow(r);
    return settleBase();
  }

  // Takes back all fixings and lowers the limit for every box from now on.
  // Returns false if that leaves no point.
  bool lowerObjLimit(double objLimit) {
    clear();
    setObjLimit(objLimit);
    return settleBase();
  }

  // Takes back all fixings
  void clear() {
    for (const Change& change : trail_) {
      lower_[change.col] = baseLower_[change.col];
      upper_[change.col] = baseUpper_[change.col];
    }
    trail_.clear();
    for (HighsInt r : touched_) act_[r] = base_[r];
    clearTouched();
    numFree_ = baseFree_;
    infeasible_ = false;
  }

  // Fixes the column and propagates. A fixing that leaves no point is taken
  // back, and false is returned.
  bool fix(HighsInt col, double value) {
    if (value < lower_[col] || value > upper_[col]) return false;
    const size_t mark = trail_.size();
    if (lower_[col] < value) tighten(col, value, upper_[col]);
    if (upper_[col] > value) tighten(col, lower_[col], value);
    propagate();
    if (!infeasible_) return true;
    undo(mark);
    return false;
  }

  // A mark to go back to with undo
  size_t mark() const { return trail_.size(); }
  void undo(size_t mark) {
    while (trail_.size() > mark) {
      const Change change = trail_.back();
      trail_.pop_back();
      setBounds(change.col, change.lower, change.upper);
    }
    infeasible_ = false;
  }

  // Sets tighter bounds and propagates. Returns false if they leave no point;
  // the caller goes back to a mark then.
  bool restrict(HighsInt col, double lower, double upper) {
    lower = std::max(lower, lower_[col]);
    upper = std::min(upper, upper_[col]);
    if (lower > upper) return false;
    if (lower != lower_[col] || upper != upper_[col])
      tighten(col, lower, upper);
    propagate();
    return !infeasible_;
  }

  // Propagates what is pending. False if the bounds leave no point.
  bool settle() {
    propagate();
    return !infeasible_;
  }

  // Points of interest cost at most this from now on
  void setObjLimit(double objLimit) {
    objLimit_ = objLimit;
    queueRow(numRow_);
  }

  bool isFixed(HighsInt col) const { return lower_[col] == upper_[col]; }
  bool isInteger(HighsInt col) const {
    return model_.integrality_[col] == HighsVarType::kInteger;
  }
  // The integer columns that are not fixed
  HighsInt numFree() const { return numFree_; }
  double lower(HighsInt col) const { return lower_[col]; }
  double upper(HighsInt col) const { return upper_[col]; }
  const std::vector<double>& lower() const { return lower_; }
  const std::vector<double>& upper() const { return upper_; }

  // Writes the model of the box. A point of it plus the fixed values is a
  // point of the full model, and its objective, offset included, is the
  // objective of that point.
  void extract(HighsLp& box, HighsBasis& basis, std::vector<HighsInt>& cols) {
    box.clear();
    const bool withBasis = data_.basis.valid;
    basis.col_status.clear();
    basis.row_status.clear();
    basis.valid = withBasis;
    cols.clear();
    rows_.clear();
    double offset = 0.0;
    for (HighsInt c = 0; c != model_.num_col_; ++c) {
      if (isFixed(c)) {
        offset += model_.col_cost_[c] * lower_[c];
        continue;
      }
      cols.push_back(c);
      for (HighsInt p = model_.a_matrix_.start_[c];
           p != model_.a_matrix_.start_[c + 1]; ++p) {
        const HighsInt r = model_.a_matrix_.index_[p];
        if (rowmap_[r] != -1) continue;
        rowmap_[r] = -2;
        rows_.push_back(r);
      }
    }
    int64_t work = 0;
    HighsInt numKept = 0;
    for (HighsInt r : rows_) {
      const Activity& act = act_[r];
      const bool lowerBinds =
          model_.row_lower_[r] != -kHighsInf &&
          (act.minInf > 0 || act.min < model_.row_lower_[r] - 1e-9);
      const bool upperBinds =
          model_.row_upper_[r] != kHighsInf &&
          (act.maxInf > 0 || act.max > model_.row_upper_[r] + 1e-9);
      if (!lowerBinds && !upperBinds) continue;
      double fixed = 0.0;
      for (HighsInt e = data_.ARstart[r]; e != data_.ARstart[r + 1]; ++e)
        if (isFixed(data_.ARindex[e]))
          fixed += data_.ARvalue[e] * lower_[data_.ARindex[e]];
      work += data_.ARstart[r + 1] - data_.ARstart[r];
      box.row_lower_.push_back(lowerBinds ? model_.row_lower_[r] - fixed
                                          : -kHighsInf);
      box.row_upper_.push_back(upperBinds ? model_.row_upper_[r] - fixed
                                          : kHighsInf);
      rowmap_[r] = numKept++;
      if (withBasis) basis.row_status.push_back(data_.basis.row_status[r]);
    }
    box.num_col_ = static_cast<HighsInt>(cols.size());
    box.num_row_ = numKept;
    box.offset_ = offset;
    box.sense_ = ObjSense::kMinimize;
    box.a_matrix_.format_ = MatrixFormat::kColwise;
    box.a_matrix_.num_col_ = box.num_col_;
    box.a_matrix_.num_row_ = box.num_row_;
    box.a_matrix_.start_.assign(1, 0);
    for (HighsInt c : cols) {
      box.col_cost_.push_back(model_.col_cost_[c]);
      box.col_lower_.push_back(lower_[c]);
      box.col_upper_.push_back(upper_[c]);
      box.integrality_.push_back(model_.integrality_[c]);
      if (withBasis) basis.col_status.push_back(data_.basis.col_status[c]);
      for (HighsInt p = model_.a_matrix_.start_[c];
           p != model_.a_matrix_.start_[c + 1]; ++p) {
        const HighsInt r = rowmap_[model_.a_matrix_.index_[p]];
        if (r < 0) continue;
        box.a_matrix_.index_.push_back(r);
        box.a_matrix_.value_.push_back(model_.a_matrix_.value_[p]);
      }
      box.a_matrix_.start_.push_back(
          static_cast<HighsInt>(box.a_matrix_.index_.size()));
    }
    for (HighsInt r : rows_) rowmap_[r] = -1;
    HighsWorkClock::add(HighsWorkClock::kBoxEntry,
                        work + box.a_matrix_.start_.back() + model_.num_col_);
  }

  // The point of the full model that belongs to a point of the box
  void complete(const std::vector<HighsInt>& cols,
                const std::vector<double>& point,
                std::vector<double>& full) const {
    full = lower_;
    for (size_t k = 0; k != cols.size(); ++k) full[cols[k]] = point[k];
  }

 private:
  // The least and the largest activity of a row, each as a finite part and
  // the number of infinite terms, and the largest |a| (upper - lower) of a
  // column in it, or more: a row with more room than that tightens nothing.
  struct Activity {
    double min = 0.0, max = 0.0, capacity = 0.0;
    HighsInt minInf = 0, maxInf = 0;
    void add(double a, double lower, double upper) {
      const double atMin = a > 0 ? lower : upper;
      const double atMax = a > 0 ? upper : lower;
      if (std::fabs(atMin) == kHighsInf)
        ++minInf;
      else
        min += a * atMin;
      if (std::fabs(atMax) == kHighsInf)
        ++maxInf;
      else
        max += a * atMax;
      capacity = std::max(capacity, std::fabs(a) * (upper - lower));
    }
  };
  struct Change {
    HighsInt col;
    double lower, upper;
  };

  // What holds for the bounds alone holds for every box in them
  bool settleBase() {
    propagate();
    if (infeasible_) return false;
    baseLower_ = lower_;
    baseUpper_ = upper_;
    base_ = act_;
    baseFree_ = numFree_;
    trail_.clear();
    clearTouched();
    return true;
  }

  double rowLower(HighsInt r) const {
    return r == numRow_ ? -kHighsInf : model_.row_lower_[r];
  }
  double rowUpper(HighsInt r) const {
    return r == numRow_ ? objLimit_ : model_.row_upper_[r];
  }

  void queueRow(HighsInt r) {
    if (queued_[r]) return;
    const Activity& act = act_[r];
    const bool up =
        rowUpper(r) != kHighsInf && act.minInf <= 1 &&
        (act.minInf == 1 || rowUpper(r) - act.min < act.capacity - feastol_);
    const bool low =
        rowLower(r) != -kHighsInf && act.maxInf <= 1 &&
        (act.maxInf == 1 || act.max - rowLower(r) < act.capacity - feastol_);
    if (!up && !low) return;
    queued_[r] = 1;
    queue_.push_back(r);
  }

  void touch(HighsInt r) {
    if (touchedRow_[r]) return;
    touchedRow_[r] = 1;
    touched_.push_back(r);
  }

  void clearTouched() {
    for (HighsInt r : touched_) touchedRow_[r] = 0;
    touched_.clear();
  }

  static void shift(double& sum, HighsInt& inf, double a, double from,
                    double to) {
    if (std::fabs(from) == kHighsInf)
      --inf;
    else
      sum -= a * from;
    if (std::fabs(to) == kHighsInf)
      ++inf;
    else
      sum += a * to;
  }

  void moveRow(HighsInt r, double a, HighsInt col, double lower, double upper) {
    touch(r);
    Activity& act = act_[r];
    if (lower < lower_[col] || upper > upper_[col])
      act.capacity = std::max(act.capacity, std::fabs(a) * (upper - lower));
    if (lower != lower_[col]) {
      if (a > 0)
        shift(act.min, act.minInf, a, lower_[col], lower);
      else
        shift(act.max, act.maxInf, a, lower_[col], lower);
    }
    if (upper != upper_[col]) {
      if (a > 0)
        shift(act.max, act.maxInf, a, upper_[col], upper);
      else
        shift(act.min, act.minInf, a, upper_[col], upper);
    }
  }

  void setBounds(HighsInt col, double lower, double upper) {
    const HighsInt start = model_.a_matrix_.start_[col];
    const HighsInt end = model_.a_matrix_.start_[col + 1];
    for (HighsInt p = start; p != end; ++p)
      moveRow(model_.a_matrix_.index_[p], model_.a_matrix_.value_[p], col,
              lower, upper);
    if (model_.col_cost_[col] != 0.0)
      moveRow(numRow_, model_.col_cost_[col], col, lower, upper);
    if (isInteger(col))
      numFree_ += static_cast<HighsInt>(isFixed(col)) -
                  static_cast<HighsInt>(lower == upper);
    lower_[col] = lower;
    upper_[col] = upper;
    HighsWorkClock::add(HighsWorkClock::kBoxEntry, (end - start + 4) / 2);
  }

  void tighten(HighsInt col, double lower, double upper) {
    trail_.push_back({col, lower_[col], upper_[col]});
    setBounds(col, lower, upper);
    for (HighsInt p = model_.a_matrix_.start_[col];
         p != model_.a_matrix_.start_[col + 1]; ++p)
      queueRow(model_.a_matrix_.index_[p]);
    if (model_.col_cost_[col] != 0.0) queueRow(numRow_);
  }

  // Takes a bound that a row implies, if it is worth taking
  void implied(HighsInt col, double value, bool isUpper) {
    if (std::fabs(value) > 1e15) return;
    double lower = lower_[col], upper = upper_[col];
    if (model_.integrality_[col] != HighsVarType::kContinuous) {
      value =
          isUpper ? std::floor(value + feastol_) : std::ceil(value - feastol_);
    }
    // As HighsDomain does: small steps aren't worth their work, and two rows
    // could chase each other with them for ever on columns without a bound
    const double gain = isUpper ? upper - value : value - lower;
    if (model_.integrality_[col] != HighsVarType::kContinuous) {
      if (gain <= 1000 * feastol_ * std::fabs(value)) return;
    } else if (gain != kHighsInf) {
      const double range = upper - lower;
      const double scale =
          range != kHighsInf
              ? range
              : std::max(std::fabs(isUpper ? upper : lower), std::fabs(value));
      if (gain <= 1000 * feastol_ || gain < 0.3 * scale) return;
    }
    (isUpper ? upper : lower) = value;
    if (lower > upper) {
      if (lower - upper > feastol_) {
        infeasible_ = true;
        return;
      }
      // Within the tolerance: keep the bound that was there
      if (isUpper)
        upper = lower;
      else
        lower = upper;
    }
    if (lower == lower_[col] && upper == upper_[col]) return;
    tighten(col, lower, upper);
  }

  void propagateRow(HighsInt r) {
    const HighsInt* index;
    const double* value;
    HighsInt len;
    if (r == numRow_) {
      index = nullptr;
      value = model_.col_cost_.data();
      len = model_.num_col_;
    } else {
      index = data_.ARindex.data() + data_.ARstart[r];
      value = data_.ARvalue.data() + data_.ARstart[r];
      len = data_.ARstart[r + 1] - data_.ARstart[r];
    }
    const Activity act = act_[r];
    const double tol = feastol_ * std::max(1.0, std::fabs(act.min));
    const bool up = rowUpper(r) != kHighsInf && act.minInf <= 1;
    const bool low = rowLower(r) != -kHighsInf && act.maxInf <= 1;
    if ((up && act.minInf == 0 && act.min > rowUpper(r) + tol) ||
        (low && act.maxInf == 0 && act.max < rowLower(r) - tol)) {
      infeasible_ = true;
      return;
    }
    double capacity = 0.0;
    for (HighsInt e = 0; e != len; ++e) {
      const double a = value[e];
      if (a == 0.0) continue;
      const HighsInt c = index ? index[e] : e;
      if (lower_[c] == upper_[c]) continue;
      if (up) {
        // the least that the others can add
        const double at = a > 0 ? lower_[c] : upper_[c];
        const bool alone = std::fabs(at) == kHighsInf;
        if (act.minInf == (alone ? 1 : 0)) {
          const double rest = alone ? act.min : act.min - a * at;
          implied(c, (rowUpper(r) - rest) / a, a > 0);
          if (infeasible_) return;
        }
      }
      if (low && lower_[c] != upper_[c]) {
        const double at = a > 0 ? upper_[c] : lower_[c];
        const bool alone = std::fabs(at) == kHighsInf;
        if (act.maxInf == (alone ? 1 : 0)) {
          const double rest = alone ? act.max : act.max - a * at;
          implied(c, (rowLower(r) - rest) / a, a < 0);
          if (infeasible_) return;
        }
      }
      capacity = std::max(capacity, std::fabs(a) * (upper_[c] - lower_[c]));
    }
    touch(r);
    act_[r].capacity = capacity;
    HighsWorkClock::add(HighsWorkClock::kBoxEntry, len + 4);
  }

  void propagate() {
    for (size_t q = 0; q != queue_.size(); ++q) {
      const HighsInt r = queue_[q];
      queued_[r] = 0;
      if (!infeasible_) propagateRow(r);
    }
    queue_.clear();
  }

  const HighsBoxModel& data_;
  const HighsLp& model_;
  const double feastol_;
  HighsInt numRow_ = 0;  // the objective is row numRow_
  double objLimit_ = kHighsInf;
  bool infeasible_ = false;
  HighsInt numFree_ = 0, baseFree_ = 0;
  std::vector<double> baseLower_, baseUpper_, lower_, upper_;
  std::vector<Activity> base_, act_;
  std::vector<Change> trail_;
  std::vector<HighsInt> rows_, rowmap_, queue_, touched_;
  std::vector<uint8_t> queued_, touchedRow_;
};

#endif

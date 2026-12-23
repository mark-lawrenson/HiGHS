/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file HighsColumnMerging.h
 * @brief Merges each class of interchangeable columns of a MIP into one column
 */

#ifndef PRESOLVE_HIGHS_COLUMN_MERGING_H_
#define PRESOLVE_HIGHS_COLUMN_MERGING_H_

#include <cstdint>
#include <utility>
#include <vector>

#include "lp_data/HighsLp.h"
#include "presolve/HighsPostsolveStack.h"

namespace presolve {

/// The classes are those of the coarsest partition of the columns and rows for
/// which
/// - the columns of a class have the same cost and bounds, and are all integer
///   or all continuous,
/// - the rows of a class have the same bounds,
/// - any two rows of a class have the same sum of coefficients over each class
///   of columns, and any two columns of a class over each class of rows.
///
/// Every point can then be averaged over the classes without violating a row or
/// changing the objective. So a class of continuous columns becomes one column
/// for their common value, and each class of rows becomes one row.
///
/// A class of integer columns becomes one integer column for their sum, if each
/// whole value of the sum can be split into whole values for the members. A row
/// in which all members have the same coefficient only depends on the sum. The
/// other rows, and the sum itself if any row depends on it, have to form a
/// network matrix. The test for that is the one of Heller and Tompkins (1956)
/// for matrices with at most two entries of 1 or -1 in each column.
///
/// Numbers are only taken as equal if they are the same double, and a class for
/// which the merged model would need a rounded number isn't merged
class HighsColumnMerging {
 public:
  explicit HighsColumnMerging(const HighsLp& lp);

  /// find the classes, and return whether merging them removes at least the
  /// given share of the columns. a merged coefficient that isn't zero is larger
  /// than small_matrix_value
  bool findClasses(double min_reduction, double small_matrix_value);

  /// replace the model, which must be the one that the classes were found for,
  /// by the merged one
  void mergeModel(HighsLp& lp);

  /// register the classes for postsolve, once the model is merged
  void addReduction(HighsPostsolveStack& postsolve_stack) const;

  /// the index of each column and row in the merged model, or -1 if it is gone.
  /// a merged integer column is a new one, behind those that stay. a merged
  /// continuous column takes the place of the first member of its class
  const std::vector<HighsInt>& newColIndex() const { return new_col_index_; }
  const std::vector<HighsInt>& newRowIndex() const { return new_row_index_; }

  HighsInt numClasses() const { return static_cast<HighsInt>(classes_.size()); }

 private:
  HighsInt numCells() const {
    return static_cast<HighsInt>(cell_start_.size());
  }
  // whether the cell is a class of columns that can be merged
  bool isMergeable(HighsInt cell) const {
    return cell_size_[cell] > 1 && element_[cell_start_[cell]] < num_col_;
  }
  bool isInteger(HighsInt cell) const {
    return lp_.integrality_[element_[cell_start_[cell]]] ==
           HighsVarType::kInteger;
  }
  HighsInt numRemovedCol() const;

  void setup();
  void addCell(HighsInt start, HighsInt size);
  void refine();
  void splitCell(HighsInt cell, HighsInt from, HighsInt to);
  void dissolve(HighsInt cell);
  bool dissolveUnsplittable();
  bool dissolveInexact(double small_matrix_value, bool& equitable);

  const HighsLp& lp_;
  HighsInt num_col_;
  HighsInt num_row_;

  // the matrix by rows, and the values modulo the prime 2^61 - 1, in which sums
  // are exact, by columns and by rows
  std::vector<HighsInt> ar_start_;
  std::vector<HighsInt> ar_index_;
  std::vector<double> ar_value_;
  std::vector<uint64_t> a_code_;
  std::vector<uint64_t> ar_code_;

  // rows with whole numbers and integer columns only, and the largest of the
  // absolute values of the finite bounds and the coefficients
  std::vector<uint8_t> whole_row_;
  std::vector<double> row_max_;

  // the partition into cells: columns are the elements 0, ..., num_col_ - 1,
  // and rows the elements from num_col_
  std::vector<HighsInt> element_;
  std::vector<HighsInt> position_;
  std::vector<HighsInt> cell_;
  std::vector<HighsInt> cell_start_;
  std::vector<HighsInt> cell_size_;
  std::vector<uint64_t> sum_;
  std::vector<uint8_t> queued_;
  std::vector<HighsInt> queue_;
  std::vector<HighsInt> touched_;
  std::vector<std::pair<HighsInt, HighsInt>> parts_;

  // the network that splits the sums: a node for each row that sees the members
  // of a class differently and for each sum that has to be kept, and an arc for
  // each member of an integer class. node 0 stands for no node
  std::vector<HighsInt> arc_tail_;
  std::vector<HighsInt> arc_head_;
  HighsInt num_node_;

  std::vector<HighsPostsolveStack::MergedClass> classes_;
  std::vector<HighsPostsolveStack::MergedMember> members_;
  std::vector<HighsInt> new_col_index_;
  std::vector<HighsInt> new_row_index_;
};

}  // namespace presolve

#endif

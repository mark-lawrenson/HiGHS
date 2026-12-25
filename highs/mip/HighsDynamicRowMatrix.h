/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_DYNAMIC_ROW_MATRIX_H_
#define HIGHS_DYNAMIC_ROW_MATRIX_H_

#include <set>
#include <utility>
#include <vector>

#include "util/HighsType.h"

class HighsDynamicRowMatrix {
 private:
  /// vector of index ranges in the index and value arrays of AR for each row
  std::vector<std::pair<HighsInt, HighsInt>> ARrange_;

  /// column indices for each nonzero in AR
  std::vector<HighsInt> ARindex_;
  /// values for each nonzero in AR
  std::vector<double> ARvalue_;

  /// A nonzero of a linked row as its column stores it. The position of the
  /// nonzero in the row arrays finds its slot again
  struct ColumnEntry {
    double value;
    HighsInt row;
    HighsInt pos;
  };

  /// The place of a column's entries, and how many of them are left from rows
  /// that have been unlinked. Their row is -1. They stay until the column is
  /// tidied up
  struct Column {
    HighsInt start = 0;
    HighsInt size = 0;
    HighsInt capacity = 0;
    HighsInt numUnlinked = 0;
  };

  /// The columns with their entries of one sign, side by side in the order in
  /// which the rows were linked. They are visited from the back, the latest row
  /// first
  struct Columns {
    std::vector<ColumnEntry> entries;
    std::vector<Column> cols;

    explicit Columns(HighsInt ncols) : cols(ncols) {}
  };
  Columns colsPos_;
  Columns colsNeg_;

  /// slot in its column for each nonzero of a linked row
  std::vector<HighsInt> colSlot_;

  std::vector<HighsBool> colsLinked;

  /// keep an ordered set of free spaces in the row arrays so that they can be
  /// reused efficiently
  std::set<std::pair<HighsInt, HighsInt>> freespaces_;

  /// vector of deleted rows so that their indices can be reused
  std::vector<HighsInt> deletedrows_;

  Columns& columnsOf(double value) { return value > 0 ? colsPos_ : colsNeg_; }

  void linkEntry(HighsInt rowindex, HighsInt pos);

  void unlinkEntries(HighsInt rowindex);

  void dropUnlinked(Column& col, ColumnEntry* entries);

  template <typename Func>
  static void forEachEntry(const Columns& columns, HighsInt col, Func&& f) {
    const HighsInt start = columns.cols[col].start;
    for (HighsInt k = start + columns.cols[col].size; k != start;) {
      const ColumnEntry& entry = columns.entries[--k];
      if (entry.row != -1 && !f(entry.row, entry.value)) break;
    }
  }

 public:
  HighsDynamicRowMatrix(HighsInt ncols);

  bool columnsLinked(HighsInt rowindex) const { return colsLinked[rowindex]; }

  void unlinkColumns(HighsInt rowindex);

  /// adds a row to the matrix with the given values and returns its index
  HighsInt addRow(HighsInt* Rindex, double* Rvalue, HighsInt Rlen,
                  bool linkCols = true);

  /// removes the row with the given index from the matrix, afterwards the index
  /// can be reused for new rows
  void removeRow(HighsInt rowindex);

  std::size_t nonzeroCapacity() const { return ARvalue_.size(); }

  /// calls the given function object for each entry in the given column.
  /// The function object should accept the row index as first argument and
  /// the nonzero value of the column in that row as the second argument.
  template <typename Func>
  void forEachPositiveColumnEntry(HighsInt col, Func&& f) const {
    forEachEntry(colsPos_, col, f);
  }

  template <typename Func>
  void forEachNegativeColumnEntry(HighsInt col, Func&& f) const {
    forEachEntry(colsNeg_, col, f);
  }

  HighsInt getNumRows() const { return ARrange_.size(); }

  HighsInt getNumDelRows() const { return deletedrows_.size(); }

  HighsInt getRowStart(HighsInt row) const { return ARrange_[row].first; }

  HighsInt getRowEnd(HighsInt row) const { return ARrange_[row].second; }

  const HighsInt* getARindex() const { return ARindex_.data(); }

  const double* getARvalue() const { return ARvalue_.data(); }
};

#endif

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsDynamicRowMatrix.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <numeric>

HighsDynamicRowMatrix::HighsDynamicRowMatrix(HighsInt ncols)
    : colsPos_(ncols), colsNeg_(ncols) {}

/// takes the entries of unlinked rows out of a column
void HighsDynamicRowMatrix::dropUnlinked(Column& col, ColumnEntry* entries) {
  HighsInt numKept = 0;
  for (HighsInt k = 0; k != col.size; ++k) {
    if (entries[k].row == -1) continue;
    entries[numKept] = entries[k];
    colSlot_[entries[k].pos] = numKept++;
  }
  col.size = numKept;
  col.numUnlinked = 0;
}

/// links the nonzero at the given position of the row arrays to its column
void HighsDynamicRowMatrix::linkEntry(HighsInt rowindex, HighsInt pos) {
  Columns& columns = columnsOf(ARvalue_[pos]);
  std::vector<ColumnEntry>& entries = columns.entries;
  Column& col = columns.cols[ARindex_[pos]];
  if (col.size == col.capacity) {
    // The column moves to the end with twice the room. The places it leaves
    // behind are never more than those it has
    const HighsInt start = entries.size();
    col.capacity = std::max(HighsInt{4}, 2 * col.size);
    entries.resize(start + col.capacity);
    std::copy_n(entries.begin() + col.start, col.size, entries.begin() + start);
    col.start = start;
  }
  colSlot_[pos] = col.size;
  entries[col.start + col.size++] = {ARvalue_[pos], rowindex, pos};
}

/// takes the nonzeros of a linked row out of their columns
void HighsDynamicRowMatrix::unlinkEntries(HighsInt rowindex) {
  for (HighsInt i = ARrange_[rowindex].first; i != ARrange_[rowindex].second;
       ++i) {
    Columns& columns = columnsOf(ARvalue_[i]);
    Column& col = columns.cols[ARindex_[i]];
    ColumnEntry* entries = columns.entries.data() + col.start;
    assert(entries[colSlot_[i]].row == rowindex);
    entries[colSlot_[i]].row = -1;
    if (2 * ++col.numUnlinked > col.size) dropUnlinked(col, entries);
  }
}

/// adds a row to the matrix with the given values and returns its index
HighsInt HighsDynamicRowMatrix::addRow(HighsInt* Rindex, double* Rvalue,
                                       HighsInt Rlen, bool linkCols) {
  HighsInt rowindex;
  HighsInt start;
  HighsInt end;

  // insert the row in an existing empty space or append the values to the end
  // if no space that is large enough exists
  std::set<std::pair<HighsInt, HighsInt>>::iterator it;
  if (freespaces_.empty() || (it = freespaces_.lower_bound(std::make_pair(
                                  Rlen, HighsInt{-1}))) == freespaces_.end()) {
    start = ARindex_.size();
    end = start + Rlen;

    ARindex_.resize(end);
    ARvalue_.resize(end);
    colSlot_.resize(end);
  } else {
    std::pair<HighsInt, HighsInt> freeslot = *it;
    freespaces_.erase(it);

    start = freeslot.second;
    end = start + Rlen;
    // if the space was not completely occupied, we register the remainder of
    // it again in the priority queue
    if (freeslot.first > Rlen) {
      freespaces_.emplace(freeslot.first - Rlen, end);
    }
  }

  // register the range of values for this row with a reused or a new index
  if (deletedrows_.empty()) {
    rowindex = ARrange_.size();
    ARrange_.emplace_back(start, end);
    colsLinked.push_back(linkCols);
  } else {
    rowindex = deletedrows_.back();
    deletedrows_.pop_back();
    ARrange_[rowindex].first = start;
    ARrange_[rowindex].second = end;
    colsLinked[rowindex] = linkCols;
  }

  // now add the nonzeros in the order sorted by the index value
  for (HighsInt i = start; i != end; ++i) {
    ARindex_[i] = Rindex[i - start];
    ARvalue_[i] = Rvalue[i - start];
  }

  // link the row values to the columns
  if (!linkCols) return rowindex;

  for (HighsInt i = start; i != end; ++i) linkEntry(rowindex, i);

  return rowindex;
}

void HighsDynamicRowMatrix::unlinkColumns(HighsInt rowindex) {
  if (!colsLinked[rowindex]) return;

  colsLinked[rowindex] = false;
  unlinkEntries(rowindex);
}

/// removes the row with the given index from the matrix, afterwards the index
/// can be reused for new rows
void HighsDynamicRowMatrix::removeRow(HighsInt rowindex) {
  HighsInt start = ARrange_[rowindex].first;
  HighsInt end = ARrange_[rowindex].second;

  if (colsLinked[rowindex]) unlinkEntries(rowindex);

  // register the space of the deleted row and the index so that it can be
  // reused
  deletedrows_.push_back(rowindex);
  freespaces_.emplace(end - start, start);

  // set the range to -1,-1 to indicate a deleted row
  ARrange_[rowindex].first = -1;
  ARrange_[rowindex].second = -1;
}

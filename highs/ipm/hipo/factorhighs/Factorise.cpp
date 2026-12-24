#include "Factorise.h"

#include <algorithm>
#include <fstream>

#include "DataCollector.h"
#include "FactorHighsSettings.h"
#include "FormatHandler.h"
#include "HybridHybridFormatHandler.h"
#include "ReturnValues.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "parallel/HighsParallel.h"

namespace hipo {

Factorise::Factorise(const Symbolic& S, Int n, Int nz, const Int* rowsM,
                     const Int* ptrM, const double* valM,
                     const FHoptions& FH_opt, const Logger* logger,
                     DataCollector& data,
                     std::vector<std::vector<double>>& sn_columns,
                     CliqueStack* stack, PermutedPattern& pattern)
    : S_{S},
      sn_columns_{sn_columns},
      logger_{logger},
      data_{data},
      FH_opt_{FH_opt},
      stack_{stack} {
  // Input the symmetric matrix to be factorised in CSC format and the symbolic
  // factorisation coming from Analyse.
  // Only the lower triangular part of the matrix is used.
  // Diagonal entries must be stored for each column, even if zero.

  n_ = n;

  if (n_ != S_.size()) {
    if (logger_)
      logger_->printInfo(
          "Matrix provided to Factorise has size incompatible with symbolic "
          "object.\n");
    return;
  }

  const bool same_pattern =
      pattern.one_indexing == FH_opt_.one_indexing &&
      pattern.input_ptr.size() == static_cast<size_t>(n + 1) &&
      pattern.input_rows.size() == static_cast<size_t>(nz) &&
      std::equal(ptrM, ptrM + n + 1, pattern.input_ptr.begin()) &&
      std::equal(rowsM, rowsM + nz, pattern.input_rows.begin()) &&
      pattern.iperm == S_.iperm();

  if (!same_pattern) {
    pattern.one_indexing = FH_opt_.one_indexing;
    pattern.input_ptr.assign(ptrM, ptrM + n + 1);
    pattern.input_rows.assign(rowsM, rowsM + nz);
    pattern.iperm = S_.iperm();

    pattern.rows = pattern.input_rows;
    pattern.ptr = pattern.input_ptr;

    // adjust data if one-based indexing is used
    if (FH_opt_.one_indexing) {
      for (Int& i : pattern.rows) --i;
      for (Int& i : pattern.ptr) --i;
    }

    // Move the input positions as the values would move. Positions are below
    // 2^53, so they are exact as doubles.
    std::vector<double> position(nz);
    for (Int el = 0; el < nz; ++el) position[el] = el;

    // Permute the matrix.
    // This also removes any entry not in the lower triangle.
    permuteSym(S_.iperm(), pattern.ptr, pattern.rows, position, true);

    // Double transpose to sort columns
    const Int nz_permuted = pattern.ptr.back();
    std::vector<Int> temp_ptr(n_ + 1);
    std::vector<Int> temp_rows(nz_permuted);
    std::vector<double> temp_position(nz_permuted);
    transpose(pattern.ptr, pattern.rows, position, temp_ptr, temp_rows,
              temp_position);
    transpose(temp_ptr, temp_rows, temp_position, pattern.ptr, pattern.rows,
              position);

    pattern.source.resize(nz_permuted);
    for (Int el = 0; el < nz_permuted; ++el)
      pattern.source[el] = static_cast<Int>(position[el]);
  }

  // Gather the values into the permuted pattern
  ptrM_ = pattern.ptr;
  rowsM_ = pattern.rows;
  nzM_ = ptrM_.back();
  valM_.resize(nzM_);
  for (Int el = 0; el < nzM_; ++el) valM_[el] = valM[pattern.source[el]];

  // create linked lists of children in supernodal elimination tree
  childrenLinkedList(S_.snParent(), first_child_, next_child_);

  // create reverse linked lists of children
  first_child_reverse_ = first_child_;
  next_child_reverse_ = next_child_;
  reverseLinkedList(first_child_reverse_, next_child_reverse_);

  // compute largest diagonal entry in absolute value
  max_diag_ = 0.0;
  min_diag_ = kHighsInf;
  for (Int col = 0; col < n_; ++col) {
    double val = std::abs(valM_[ptrM_[col]]);
    max_diag_ = std::max(max_diag_, val);
    min_diag_ = std::min(min_diag_, val);
  }

  // one norm of columns of M
  std::vector<double> one_norm_cols(n_, 0.0);
  for (Int col = 0; col < n_; ++col) {
    for (Int el = ptrM_[col]; el < ptrM_[col + 1]; ++el) {
      Int row = rowsM_[el];
      double val = valM_[el];
      one_norm_cols[col] += std::abs(val);
      if (row != col) one_norm_cols[row] += std::abs(val);
    }
  }
  M_norm1_ = *std::max_element(one_norm_cols.begin(), one_norm_cols.end());

  data_.setNorms(M_norm1_, max_diag_);
}

void Factorise::processSupernode(Int sn) {
  // Assemble frontal matrix for supernode sn, perform partial factorisation and
  // store the result.

  highs::parallel::TaskGroup tg;
  HIPO_CLOCK_CREATE;

  const bool parallel = FH_opt_.parallel_tree;
  const bool serial = !parallel;

  // every exit syncs the children that are left; those not started are
  // cancelled
  auto leaveChildren = [&]() {
    tg.cancel();
    tg.taskWait();
  };

  if (flag_stop_.load(std::memory_order_relaxed)) return;
  // Called from parallel tasks, so the stop callback must be thread safe
  if (FH_opt_.stopRequested()) {
    flag_stop_.store(kRetGeneric, std::memory_order_relaxed);
    return;
  }

  if (parallel) {
    // spawn children of this supernode in forward order
    Int child_to_spawn = first_child_[sn];
    while (child_to_spawn != -1) {
      tg.spawn([=]() { processSupernode(child_to_spawn); });
      child_to_spawn = next_child_[child_to_spawn];
    }

    // wait for first child to finish, before starting the parent (if there is a
    // first child)
    if (first_child_[sn] != -1) tg.sync();
  }

  // ===================================================
  // Supernode information
  // ===================================================
  HIPO_CLOCK_START(2);
  // first and last+1 column of the supernodes
  const Int sn_begin = S_.snStart(sn);
  const Int sn_end = S_.snStart(sn + 1);
  const Int sn_size = sn_end - sn_begin;

  // When the tree is processed in serial, use CliqueStack to store the cliques.
  // Otherwise, use local storage in FormatHandler.
  double* clique_ptr = nullptr;
  if (serial) {
    bool reallocation = false;
    clique_ptr = stack_->setup(S_.cliqueSize(sn), reallocation);
    if (reallocation && logger_)
      logger_->printInfo("Reallocation of CliqueStack\n");
  }

  // initialise the format handler
  // this also allocates space for the frontal matrix and schur complement
  std::unique_ptr<FormatHandler> FH(new HybridHybridFormatHandler(
      S_, sn, data_, sn_columns_[sn], clique_ptr, FH_opt_));

  HIPO_CLOCK_STOP(2, data_, kTimeFactorisePrepare);

  // ===================================================
  // Assemble original matrix M into frontal
  // ===================================================
  HIPO_CLOCK_START(2);
  // j is relative column index in the frontal matrix
  for (Int j = 0; j < sn_size; ++j) {
    // column index in the original matrix
    const Int col = sn_begin + j;

    // go through the column
    for (Int el = ptrM_[col]; el < ptrM_[col + 1]; ++el) {
      // relative row index in the frontal matrix
      const Int i = S_.relindCols(el);

      FH->assembleFrontal(i, j, valM_[el]);
    }
  }
  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseAssembleOriginal);

  // ===================================================
  // Assemble frontal matrices of children
  // ===================================================
  Int child_sn = first_child_reverse_[sn];
  while (child_sn != -1) {
    // Child contribution is found:
    // - in cliquestack, if we are processing the tree in serial.
    // - in schur_contribution_ if we are processing the tree in parallel.
    // Children are always summed from last to first.

    const double* child_clique;

    if (parallel) {
      // sync with spawned child, apart from the first one
      if (child_sn != first_child_reverse_[sn]) tg.sync();

      if (flag_stop_.load(std::memory_order_relaxed)) return leaveChildren();

      TSAN_ANNOTATE_HAPPENS_AFTER(&schur_contribution_[child_sn]);

      child_clique = schur_contribution_[child_sn].data();

      if (!child_clique) {
        if (logger_)
          logger_->printInfo("Missing child supernode contribution\n");
        flag_stop_.store(kRetGeneric, std::memory_order_relaxed);
        return leaveChildren();
      }
    } else {
      Int child;
      child_clique = stack_->getChild(child);
      assert(child == child_sn);
    }

    FH->assembleChild(child_sn, child_clique);

    // Schur contribution of the child is no longer needed
    if (parallel) {
      freeVector(schur_contribution_[child_sn]);
    } else {
      stack_->popChild();
    }

    // move on to the next child
    child_sn = next_child_reverse_[child_sn];
  }

  if (flag_stop_.load(std::memory_order_relaxed)) return;

  // ===================================================
  // Partial factorisation
  // ===================================================
  HIPO_CLOCK_START(2);
  // threshold for regularisation
  // const double reg_thresh = max_diag_ * kDynamicDiagCoeff;
  const double reg_thresh = M_norm1_ * kDynamicDiagCoeff;

  if (Int flag = FH->denseFactorise(reg_thresh)) {
    flag_stop_.store(flag, std::memory_order_relaxed);

    if (logger_ && flag == kRetInvalidInput)
      logger_->printInfo("DenseFact: invalid input\n");
    else if (logger_ && flag == kRetInvalidPivot)
      logger_->printInfo("DenseFact: invalid pivot\n");

    return;
  }
  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseDenseFact);

  HIPO_CLOCK_START(2);
  // compute largest elements in factorisation
  FH->extremeEntries();

  // terminate the format handler
  FH->terminate(schur_contribution_[sn], total_reg_, swaps_[sn],
                pivot_2x2_[sn]);

  if (serial) stack_->pushWork(sn);

  TSAN_ANNOTATE_HAPPENS_BEFORE(&schur_contribution_[sn]);

  HIPO_CLOCK_STOP(2, data_, kTimeFactoriseTerminate);
}

void Factorise::processTreeSerial() {
  if (!stack_) {
    // processing the tree in serial requires a CliqueStack
    flag_stop_.store(kRetGeneric, std::memory_order_relaxed);
    return;
  }
  if (stack_->empty()) stack_->init(S_.maxStackSize());
  for (Int sn = 0; sn < S_.sn(); ++sn) {
    processSupernode(sn);
  }
}

void Factorise::processTreeParallel() {
  highs::parallel::TaskGroup tg;
  // spawn roots
  for (Int sn = 0; sn < S_.sn(); ++sn) {
    if (S_.snParent(sn) == -1) {
      tg.spawn([=]() { processSupernode(sn); });
    }
  }
  tg.taskWait();
}

Int Factorise::run(Numeric& num) {
  HIPO_CLOCK_CREATE;

  total_reg_.assign(n_, 0.0);

  // allocate space
  schur_contribution_.resize(S_.sn());
  swaps_.resize(S_.sn());
  pivot_2x2_.resize(S_.sn());

  // This should actually allocate only the first time, then sn_columns_ reuses
  // the memory of previous factorisations.
  sn_columns_.resize(S_.sn());

  if (FH_opt_.parallel_tree) {
    processTreeParallel();
  } else {
    processTreeSerial();
  }

  if (Int flag = flag_stop_.load(std::memory_order_relaxed)) return flag;

  permuteVector(total_reg_, S_.iperm());

  // move factorisation to numerical object
  num.S_ = &S_;
  num.sn_columns_ = &sn_columns_;
  num.total_reg_ = std::move(total_reg_);
  num.swaps_ = std::move(swaps_);
  num.pivot_2x2_ = std::move(pivot_2x2_);
  num.data_ = &data_;
  num.options_ = &FH_opt_;

  if (Int flag = num.prepare()) return flag;

  HIPO_CLOCK_STOP(1, data_, kTimeFactorise);

  return kRetOk;
}

}  // namespace hipo

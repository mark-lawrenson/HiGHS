/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file lp_data/HighsLpSolverObject.h
 * @brief Collection of class instances required to solve an LP
 */
#ifndef LP_DATA_HIGHS_LP_SOLVER_OBJECT_H_
#define LP_DATA_HIGHS_LP_SOLVER_OBJECT_H_

#include "lp_data/HighsInfo.h"
#include "lp_data/HighsOptions.h"
#include "simplex/HEkk.h"

class HighsLpSolverObject {
 public:
  HighsLpSolverObject(HighsLp& lp, HighsBasis& basis, HighsSolution& solution,
                      HighsInfo& highs_info, HEkk& ekk_instance,
                      HighsCallback& callback, HighsOptions& options,
                      HighsTimer& timer)
      : lp_(lp),
        basis_(basis),
        solution_(solution),
        highs_info_(highs_info),
        ekk_instance_(ekk_instance),
        callback_(callback),
        options_(options),
        timer_(timer) {}

  HighsLp& lp_;
  HighsBasis& basis_;
  HighsSolution& solution_;
  HighsInfo& highs_info_;
  HEkk& ekk_instance_;
  HighsCallback& callback_;
  HighsOptions& options_;
  HighsTimer& timer_;
  HighsProfiling* profiling_ = nullptr;
  HighsModelStatus model_status_ = HighsModelStatus::kNotset;
  void setProfiling(HighsProfiling* profiling) {
    assert(profiling);
    profiling_ = profiling;
  }
};

// Simplex works on the caller's LP, which is moved into HEkk and may be scaled.
// When an exception ends the work, this gives the caller the LP back as it was.
// Memory may have run out, so the destructor must not allocate. That leaves out
// an LP that simplex may have dualized, which takes another solve to undo
class HighsReturnLpOnException {
 public:
  explicit HighsReturnLpOnException(HighsLpSolverObject& solver_object)
      : lp_(solver_object.lp_),
        ekk_instance_(solver_object.ekk_instance_),
        was_scaled_(lp_.is_scaled_),
        may_dualize_(solver_object.options_.simplex_dualize_strategy !=
                     kHighsOptionOff) {}
  ~HighsReturnLpOnException() {
    // Any other return has moved the LP back and unscaled it
    if (lp_.is_moved_) {
      if (may_dualize_) return;
      lp_.moveBackLpAndUnapplyScaling(ekk_instance_.lp_);
      ekk_instance_.invalidate();
      ekk_instance_.dropKeptData();
    } else if (!was_scaled_) {
      lp_.unapplyScale();
      // An LP with only some of its scaling factors would be refused
      const HighsScale& scale = lp_.scale_;
      if (!scale.has_scaling && (!scale.col.empty() || !scale.row.empty()))
        lp_.clearScale();
    }
  }
  HighsReturnLpOnException(const HighsReturnLpOnException&) = delete;
  HighsReturnLpOnException& operator=(const HighsReturnLpOnException&) = delete;

 private:
  HighsLp& lp_;
  HEkk& ekk_instance_;
  const bool was_scaled_;
  const bool may_dualize_;
};

#endif  // LP_DATA_HIGHS_LP_SOLVER_OBJECT_H_

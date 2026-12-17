#include <utility>

#include "Solver.h"

// Iterative refinement on the 6x6 system

namespace hipo {

// sum = 1.0 * a + 1.0 * b, the operations of a copy followed by vectorAdd, in
// one pass
static void sumInto(std::vector<double>& sum, const std::vector<double>& a,
                    const std::vector<double>& b) {
  const Int size = static_cast<Int>(a.size());
  sum.resize(size);
  double* s = sum.data();
  const double* pa = a.data();
  const double* pb = b.data();
  for (Int i = 0; i < size; ++i) s[i] = 1.0 * pa[i] + 1.0 * pb[i];
}

void Solver::refine(NewtonDir& delta) {
  Clock clock;

  NewtonDir& correction = it_->refine_correction;
  NewtonDir& temp = it_->refine_temp;

  // compute the residuals of the linear system in it_->ires, and the backward
  // error of delta
  clock.start();
  double omega = it_->residuals6x6(delta);
  info_.times[kRefinementResTime] += clock.stop();

  double old_omega{};

  for (Int iter = 0; iter < kRefineMaxIter; ++iter) {
    if (omega < kRefineTol) break;

    correction.clear();
    solve6x6(correction, it_->ires);

    sumInto(temp.x, delta.x, correction.x);
    sumInto(temp.y, delta.y, correction.y);
    sumInto(temp.xl, delta.xl, correction.xl);
    sumInto(temp.xu, delta.xu, correction.xu);
    sumInto(temp.zl, delta.zl, correction.zl);
    sumInto(temp.zu, delta.zu, correction.zu);

    old_omega = omega;

    clock.start();
    omega = it_->residuals6x6(temp);
    info_.times[kRefinementResTime] += clock.stop();

    if (omega < old_omega) {
      // temp is overwritten before it is read again
      std::swap(delta, temp);
    } else {
      omega = old_omega;
      break;
    }
  }

  // save worst residual seen in this ipm iteration
  it_->data.back().omega = std::max(it_->data.back().omega, omega);
}

}  // namespace hipo

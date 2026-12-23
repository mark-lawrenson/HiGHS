#include "Iterate.h"

#include "Parameters.h"
#include "ipm/hipo/auxiliary/VectorOperations.h"
#include "ipm/IpxWrapper.h"
#include "ipm/hipo/factorhighs/FactorHighsSettings.h"
#include "model/HighsHessianUtils.h"

namespace hipo {

NewtonDir::NewtonDir(Int m, Int n)
    : x(n, 0.0), y(m, 0.0), xl(n, 0.0), xu(n, 0.0), zl(n, 0.0), zu(n, 0.0) {}

void NewtonDir::clear() {
  std::fill(x.begin(), x.end(), 0.0);
  std::fill(y.begin(), y.end(), 0.0);
  std::fill(xl.begin(), xl.end(), 0.0);
  std::fill(xu.begin(), xu.end(), 0.0);
  std::fill(zl.begin(), zl.end(), 0.0);
  std::fill(zu.begin(), zu.end(), 0.0);
}

void NewtonDir::add(const NewtonDir& d) {
  vectorAdd(x, 1.0, d.x, 1.0);
  vectorAdd(y, 1.0, d.y, 1.0);
  vectorAdd(xl, 1.0, d.xl, 1.0);
  vectorAdd(xu, 1.0, d.xu, 1.0);
  vectorAdd(zl, 1.0, d.zl, 1.0);
  vectorAdd(zu, 1.0, d.zu, 1.0);
}

Iterate::Iterate(Model& model_input, Info& info_input, Regularisation& r)
    : model{model_input},
      info{info_input},
      delta(model.m(), model.n()),
      regul{r},
      refine_correction(model.m(), model.n()),
      refine_temp(model.m(), model.n()) {
  clearIter();
  clearRes();
  clearIres();
  best_mu = 0;
}

bool Iterate::isNan() const {
  return (isNanVector(x) || isNanVector(xl) || isNanVector(xu) ||
          isNanVector(y) || isNanVector(zl) || isNanVector(zu));
}
bool Iterate::isInf() const {
  return (isInfVector(x) || isInfVector(xl) || isInfVector(xu) ||
          isInfVector(y) || isInfVector(zl) || isInfVector(zu));
}
bool Iterate::isResNan() const {
  return (isNanVector(res.r1) || isNanVector(res.r2) || isNanVector(res.r3) ||
          isNanVector(res.r4) || isNanVector(res.r5) || isNanVector(res.r6));
}
bool Iterate::isResInf() const {
  return (isInfVector(res.r1) || isInfVector(res.r2) || isInfVector(res.r3) ||
          isInfVector(res.r4) || isInfVector(res.r5) || isInfVector(res.r6));
}
bool Iterate::isDirNan(const NewtonDir& d) const {
  return (isNanVector(d.x) || isNanVector(d.xl) || isNanVector(d.xu) ||
          isNanVector(d.y) || isNanVector(d.zl) || isNanVector(d.zu));
}
bool Iterate::isDirInf(const NewtonDir& d) const {
  return (isInfVector(d.x) || isInfVector(d.xl) || isInfVector(d.xu) ||
          isInfVector(d.y) || isInfVector(d.zl) || isInfVector(d.zu));
}

void Iterate::computeMu() {
  mu = 0.0;
  Int number_finite_bounds{};
  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i)) {
      mu += xl[i] * zl[i];
      ++number_finite_bounds;
    }
    if (model.hasUb(i)) {
      mu += xu[i] * zu[i];
      ++number_finite_bounds;
    }
  }
  mu /= number_finite_bounds;

  if (best_mu > 0.0)
    best_mu = std::min(best_mu, mu);
  else
    best_mu = mu;
}
void Iterate::computeScaling() {
  scaling.assign(model.n(), 0.0);

  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i)) scaling[i] += zl[i] / xl[i];
    if (model.hasUb(i)) scaling[i] += zu[i] / xu[i];

    // slow down the growth of theta
    if (scaling[i] < 1e-12) scaling[i] = sqrt(1e-12 * scaling[i]);
  }

  // compute extremes of theta
  data.back().min_theta = kHighsInf;
  data.back().max_theta = 0.0;
  for (double d : scaling) {
    if (d != 0.0) {
      data.back().min_theta = std::min(data.back().min_theta, 1.0 / d);
      data.back().max_theta = std::max(data.back().max_theta, 1.0 / d);
    }
  }
}
void Iterate::products() {
  double& min_prod = data.back().min_prod;
  double& max_prod = data.back().max_prod;
  Int& num_small = data.back().num_small_prod;
  Int& num_large = data.back().num_large_prod;

  min_prod = kHighsInf;
  max_prod = 0.0;
  num_small = 0;
  num_large = 0;

  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i)) {
      double prod = xl[i] * zl[i] / mu;
      min_prod = std::min(min_prod, prod);
      max_prod = std::max(max_prod, prod);
      if (prod < kSmallProduct) ++num_small;
      if (prod > kLargeProduct) ++num_large;
    }
    if (model.hasUb(i)) {
      double prod = xu[i] * zu[i] / mu;
      min_prod = std::min(min_prod, prod);
      max_prod = std::max(max_prod, prod);
      if (prod < kSmallProduct) ++num_small;
      if (prod > kLargeProduct) ++num_large;
    }
  }
}

void Iterate::indicators() {
  primalObj();
  dualObj();
  primalInfeasUnscaled();
  dualInfeasUnscaled();
  pdGap();
  products();
}

void Iterate::primalObj() {
  pobj = model.offset() + dotProd(x, model.c());
  if (model.qp()) pobj += model.Q().objectiveValue(x);
}
void Iterate::dualObj() {
  dobj = model.offset() + dotProd(y, model.b());
  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i)) dobj += model.lb(i) * zl[i];
    if (model.hasUb(i)) dobj -= model.ub(i) * zu[i];
  }
  if (model.qp()) dobj -= model.Q().objectiveValue(x);
}
void Iterate::pdGap() {
  // relative primal-dual gap
  // Assume pobj = offset + p, dobj = offset + d.
  // If |offset| >> |p|,|d| then |pobj+dobj| ~ 2*offset, and relative to it the
  // gap gets small much earlier than it should.
  // If offset ~ -p, -d, then |p+d| is large where the objective is ~0, and
  // relative to it the gap gets small much earlier than it should too.
  // Presolve makes such an offset of the costs of the columns it removes, and
  // HiGHS judges the gap on the LP as the user gave it. So the gap is relative
  // to the smaller of the two.
  const double objective = std::abs(pobj + dobj);
  const double objective_less_offset =
      std::abs(pobj + dobj - 2 * model.offset());
  pdgap = std::abs(pobj - dobj) /
          (1.0 + 0.5 * std::min(objective, objective_less_offset));
}

void Iterate::primalInfeas() {
  // relative infinity norm of scaled primal residuals
  pinf = infNorm(res.r1);
  pinf = std::max(pinf, infNorm(res.r2));
  pinf = std::max(pinf, infNorm(res.r3));
  pinf /= (1.0 + model.normScaledRhs());
}
void Iterate::dualInfeas() {
  // relative infinity norm of scaled dual residual
  dinf = infNorm(res.r4) / (1.0 + model.normScaledObj());
}
void Iterate::primalInfeasUnscaled() {
  // relative infinity norm of unscaled primal residuals
  pinf = 0.0;
  for (Int i = 0; i < model.m(); ++i) {
    double val = std::abs(res.r1[i]);
    if (model.scaled()) val /= model.rowScale(i);
    pinf = std::max(pinf, val);
  }
  for (Int i = 0; i < model.n(); ++i) {
    double val = std::abs(res.r2[i]);
    if (model.scaled()) val *= model.colScale(i);
    pinf = std::max(pinf, val);

    val = std::abs(res.r3[i]);
    if (model.scaled()) val *= model.colScale(i);
    pinf = std::max(pinf, val);
  }
  pinf /= (1.0 + model.normUnscaledRhs());
}
void Iterate::dualInfeasUnscaled() {
  // relative infinity norm of unscaled dual residual
  dinf = 0.0;
  for (Int i = 0; i < model.n(); ++i) {
    double val = std::abs(res.r4[i]);
    if (model.scaled()) val /= model.colScale(i);
    dinf = std::max(dinf, val);
  }
  dinf /= (1.0 + model.normUnscaledObj());
}

void Iterate::residual1234() {
  Clock clock;

  // res1
  res.r1 = model.b();
  model.A().alphaProductPlusY(-1.0, x, res.r1);

  // res2
  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i))
      res.r2[i] = model.lb(i) - x[i] + xl[i];
    else
      res.r2[i] = 0.0;
  }

  // res3
  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasUb(i))
      res.r3[i] = model.ub(i) - x[i] - xu[i];
    else
      res.r3[i] = 0.0;
  }

  // res4
  res.r4 = model.c();
  model.A().alphaProductPlusY(-1.0, y, res.r4, true);
  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i)) res.r4[i] -= zl[i];
    if (model.hasUb(i)) res.r4[i] += zu[i];
  }
  if (model.qp()) model.Q().alphaProductPlusY(1.0, x, res.r4);

  info.times[kResidualsTime] += clock.stop();
}
void Iterate::residual56(double sigma) {
  Clock clock;

  for (Int i = 0; i < model.n(); ++i) {
    // res5
    if (model.hasLb(i))
      res.r5[i] = sigma * mu - xl[i] * zl[i];
    else
      res.r5[i] = 0.0;

    // res6
    if (model.hasUb(i))
      res.r6[i] = sigma * mu - xu[i] * zu[i];
    else
      res.r6[i] = 0.0;
  }

  info.times[kResidualsTime] += clock.stop();
}

std::vector<double> Iterate::residual7(const Residuals& r) const {
  std::vector<double> res7(r.r4);
  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i)) res7[i] -= ((r.r5[i] + zl[i] * r.r2[i]) / xl[i]);
    if (model.hasUb(i)) res7[i] += ((r.r6[i] - zu[i] * r.r3[i]) / xu[i]);
  }
  return res7;
}
std::vector<double> Iterate::residual8(const Residuals& r,
                                       const std::vector<double>& res7) const {
  std::vector<double> res8(r.r1);
  std::vector<double> temp(res7);

  // temp = (Theta^-1+Rp+Q)^-1 * res7
  for (Int i = 0; i < model.n(); ++i) {
    double denom = scaling[i] + regul.primal;
    if (model.qp()) denom += model.Q().diag(i);
    temp[i] /= denom;
  }

  // res8 += A * temp
  model.A().alphaProductPlusY(1.0, temp, res8);

  return res8;
}

void Iterate::clearIter() {
  x.assign(model.n(), 0.0);
  xl.assign(model.n(), 0.0);
  xu.assign(model.n(), 0.0);
  y.assign(model.m(), 0.0);
  zl.assign(model.n(), 0.0);
  zu.assign(model.n(), 0.0);
}
void Iterate::clearRes() {
  res.r1.assign(model.m(), 0.0);
  res.r2.assign(model.n(), 0.0);
  res.r3.assign(model.n(), 0.0);
  res.r4.assign(model.n(), 0.0);
  res.r5.assign(model.n(), 0.0);
  res.r6.assign(model.n(), 0.0);
}
void Iterate::clearDir() { delta.clear(); }
void Iterate::clearIres() {
  ires.r1.assign(model.m(), 0.0);
  ires.r2.assign(model.n(), 0.0);
  ires.r3.assign(model.n(), 0.0);
  ires.r4.assign(model.n(), 0.0);
  ires.r5.assign(model.n(), 0.0);
  ires.r6.assign(model.n(), 0.0);
}

void Iterate::dropToComplementarity(std::vector<double>& x_cmp,
                                    std::vector<double>& y_cmp,
                                    std::vector<double>& z_cmp) const {
  x_cmp.assign(model.n(), 0.0);
  z_cmp.assign(model.n(), 0.0);
  y_cmp = y;

  for (Int j = 0; j < model.n(); ++j) {
    // value of x_[j] within bounds
    double xj = std::max(x[j], model.lb(j));
    xj = std::min(xj, model.ub(j));

    // FIXED VARIABLE
    if (model.lb(j) == model.ub(j)) {
      x_cmp[j] = model.lb(j);
      z_cmp[j] = zl[j] - zu[j];
    }

    // BOTH BOUNDS FINITE
    else if (model.hasLb(j) && model.hasUb(j)) {
      if (zl[j] * xu[j] >= zu[j] * xl[j]) {
        // xlj/zlj <= xuj/zuj
        // Primal lower is smaller than primal upper, wrt respective duals
        if (zl[j] >= xl[j]) {
          // drop x to lower bound, set z positive
          x_cmp[j] = model.lb(j);
          z_cmp[j] = std::max(0.0, zl[j] - zu[j]);
        } else {
          // drop z to zero, set x within bounds
          x_cmp[j] = xj;
          z_cmp[j] = 0.0;
        }
      } else {
        // xuj/zuj < xlj/zlj
        // Primal upper is smaller than primal lower, wrt respective duals
        if (zu[j] >= xu[j]) {
          // drop x to upper bound, set z negative
          x_cmp[j] = model.ub(j);
          z_cmp[j] = std::min(0.0, zl[j] - zu[j]);
        } else {
          // drop z to zero, set x within bounds
          x_cmp[j] = xj;
          z_cmp[j] = 0.0;
        }
      }
    }

    // LOWER BOUND FINITE
    else if (model.hasLb(j)) {
      if (zl[j] >= xl[j]) {
        // drop x to lower bound, set z positive
        x_cmp[j] = model.lb(j);
        z_cmp[j] = std::max(0.0, zl[j] - zu[j]);
      } else {
        // drop z to zero, set x within bounds
        x_cmp[j] = xj;
        z_cmp[j] = 0.0;
      }
    }

    // UPPER BOUND FINITE
    else if (model.hasUb(j)) {
      if (zu[j] >= xu[j]) {
        // drop x to upper bound, set z negative
        x_cmp[j] = model.ub(j);
        z_cmp[j] = std::min(0.0, zl[j] - zu[j]);
      } else {
        // drop z to zero, set x within bounds
        x_cmp[j] = xj;
        z_cmp[j] = 0.0;
      }
    }

    // NO BOUNDS
    else {
      x_cmp[j] = xj;
      z_cmp[j] = 0.0;
    }
  }
}

double Iterate::infeasAfterDropping() const {
  // Compute estimate of residuals after dropping to complementarity (taken from
  // ipx).

  double pinf_max = 0.0;
  double dinf_max = 0.0;

  for (Int j = 0; j < model.n(); ++j) {
    double xdrop = 0.0;
    double zdrop = 0.0;

    if (model.hasLb(j) && model.hasUb(j)) {
      // BOTH BOUNDS FINITE
      if (zl[j] * xu[j] >= zu[j] * xl[j]) {
        if (zl[j] >= xl[j])
          xdrop = x[j] - model.lb(j);
        else
          zdrop = zl[j] - zu[j];
      } else {
        if (zu[j] >= xu[j])
          xdrop = x[j] - model.ub(j);
        else
          zdrop = zl[j] - zu[j];
      }
    }

    // LOWER BOUND FINITE
    else if (model.hasLb(j)) {
      if (zl[j] >= xl[j])
        xdrop = x[j] - model.lb(j);
      else {
        // zu[j] is zero
        zdrop = zl[j];
      }
    }

    // UPPER BOUND FINITE
    else if (model.hasUb(j)) {
      if (zu[j] >= xu[j])
        xdrop = x[j] - model.ub(j);
      else {
        // zl[j] is zero
        zdrop = -zu[j];
      }
    }

    // largest entry in column j of A
    double Amax = 0.0;
    for (Int el = model.A().start_[j]; el < model.A().start_[j + 1]; ++el)
      Amax = std::max(Amax, std::abs(model.A().value_[el]));

    pinf_max = std::max(pinf_max, std::abs(xdrop) * Amax);
    dinf_max = std::max(dinf_max, std::abs(zdrop));
  }

  pinf_max /= (1.0 + model.normScaledRhs());
  dinf_max /= (1.0 + model.normScaledObj());

  return std::max(pinf_max, dinf_max);
}

void Iterate::finalResiduals() const {
  // If ipx has been used, the information is already available, otherwise,
  // compute it.

  if (!info.ipx_used) {
    info.p_obj = pobj;
    info.d_obj = dobj;
    info.pd_gap = pdgap;

    double& pinf = info.p_res_abs;
    for (Int i = 0; i < model.m(); ++i) {
      double val = std::abs(res.r1[i]);
      if (model.scaled()) val /= model.rowScale(i);
      pinf = std::max(pinf, val);
    }
    for (Int i = 0; i < model.n(); ++i) {
      double val = std::abs(res.r2[i]);
      if (model.scaled()) val *= model.colScale(i);
      pinf = std::max(pinf, val);

      val = std::abs(res.r3[i]);
      if (model.scaled()) val *= model.colScale(i);
      pinf = std::max(pinf, val);
    }
    info.p_res_rel = pinf / (1.0 + model.normUnscaledRhs());

    double& dinf = info.d_res_abs;
    for (Int i = 0; i < model.n(); ++i) {
      double val = std::abs(res.r4[i]);
      if (model.scaled()) val /= model.colScale(i);
      dinf = std::max(dinf, val);
    }
    info.d_res_rel = dinf / (1.0 + model.normUnscaledObj());

  } else {
    info.p_res_abs = info.ipx_info.abs_presidual;
    info.p_res_rel = info.ipx_info.rel_presidual;
    info.d_res_abs = info.ipx_info.abs_dresidual;
    info.d_res_rel = info.ipx_info.rel_dresidual;
    info.p_obj = info.ipx_info.pobjval;
    info.d_obj = info.ipx_info.dobjval;
    info.pd_gap = std::abs(info.ipx_info.rel_objgap);
  }
}

void Iterate::getReg(LinearSolver& LS, const std::string& nla) {
  if (nla == kHipoNormalEqString)
    total_reg.resize(model.m());
  else
    total_reg.resize(model.m() + model.n());

  // extract regularisation
  LS.getReg(total_reg);

  // The solver reports what it added to each pivot. The primal block of the
  // augmented system is -(Theta^-1 + Q + Rp), so Rp is what was subtracted
  if (nla != kHipoNormalEqString)
    for (Int i = 0; i < model.n(); ++i) total_reg[i] = -total_reg[i];

  // easy access to primal/dual regularisation
  if (nla == kHipoNormalEqString) {
    Rp = nullptr;
    Rd = total_reg.data();
  } else {
    Rp = total_reg.data();
    Rd = model.m() > 0 ? &total_reg[model.n()] : nullptr;
  }
}

static void updateOmega(double tau, double& omega1, double& omega2, double num,
                        double den1, double den2, double den3) {
  if (den1 + den2 > tau) {
    double omega = num / (den1 + den2);
    omega1 = std::max(omega1, omega);
  } else {
    double omega = num / (den1 + den3);
    omega2 = std::max(omega2, omega);
  }
}

double Iterate::residuals6x6(const NewtonDir& d) {
  const std::vector<double>& dx = d.x;
  const std::vector<double>& dy = d.y;
  const std::vector<double>& dxl = d.xl;
  const std::vector<double>& dxu = d.xu;
  const std::vector<double>& dzl = d.zl;
  const std::vector<double>& dzu = d.zu;
  const Int m = model.m();
  const Int n = model.n();
  assert(Rd || m == 0);

  // res1,...,res6 contain the rhs of the linear system. The residuals are
  //  ires1 = res1 - A * dx - Rd * dy
  //  ires2 = res2 - dx + dxl
  //  ires3 = res3 - dx - dxu
  //  ires4 = res4 - A^T * dy - dzl + dzu + Q * dx + Rp * dx
  //  ires5 = res5 - zl * dxl - xl * dzl
  //  ires6 = res6 - zu * dxu - xu * dzu
  // Each sum is accumulated in the same order as separate passes would.
  //
  // The backward error omega follows "Solving sparse linear systems with
  // sparse backward error", Arioli, Demmel, Duff. It needs |A| * |dx| and
  // |A^T| * |dy|, which come from the same pass over A. Its maxima ignore NaN
  // and do not depend on the order in which entries are visited.

  double inf_norm_delta{};
  inf_norm_delta = std::max(inf_norm_delta, infNorm(dx));
  inf_norm_delta = std::max(inf_norm_delta, infNorm(dxl));
  inf_norm_delta = std::max(inf_norm_delta, infNorm(dxu));
  inf_norm_delta = std::max(inf_norm_delta, infNorm(dy));
  inf_norm_delta = std::max(inf_norm_delta, infNorm(dzl));
  inf_norm_delta = std::max(inf_norm_delta, infNorm(dzu));

  // tau_i =
  // tau_const * (inf_norm_rows(big 6x6 matrix)_i * inf_norm_delta + |rhs_i|)
  const double tau_const = 1000.0 * (5 * n + m) * 1e-16;
  double omega_1{}, omega_2{};

  // Block 4 can be finished column by column unless Q adds to ires4 later.
  const bool qp = model.qp();

  ires.r1 = res.r1;
  abs_prod_A_.assign(m, 0.0);
  if (qp) abs_prod_At_.resize(n);
  // Loads of the matrix and of the vectors the inner loop writes are hoisted
  // out of it.
  const HighsSparseMatrix& A = model.A();
  const Int* a_start = A.start_.data();
  const Int* a_index = A.index_.data();
  const double* a_value = A.value_.data();
  const double* p_dy = dy.data();
  double* p_r1 = ires.r1.data();
  double* p_abs_prod_A = abs_prod_A_.data();
  for (Int i = 0; i < n; ++i) {
    const bool has_lb = model.hasLb(i);
    const bool has_ub = model.hasUb(i);
    const double dx_i = dx[i];
    const double abs_dx_i = std::abs(dx_i);

    double r4 = res.r4[i];
    if (has_lb) r4 -= dzl[i];
    if (has_ub) r4 += dzu[i];
    double abs_prod_At = 0.0;
    const Int end = a_start[i + 1];
    for (Int el = a_start[i]; el < end; ++el) {
      const Int row = a_index[el];
      const double val = a_value[el];
      const double abs_val = std::abs(val);
      const double dy_row = p_dy[row];
      p_r1[row] += -1.0 * val * dx_i;
      r4 += -1.0 * val * dy_row;
      p_abs_prod_A[row] += abs_val * abs_dx_i;
      abs_prod_At += abs_val * std::abs(dy_row);
    }
    const double reg_p = Rp ? Rp[i] : regul.primal;
    r4 += reg_p * dx_i;
    ires.r4[i] = r4;

    // Second block
    if (has_lb) {
      const double r2 = res.r2[i] - dx_i + dxl[i];
      ires.r2[i] = r2;
      const double tau =
          tau_const * (1.0 * inf_norm_delta + std::abs(res.r2[i]));
      updateOmega(tau, omega_1, omega_2, std::abs(r2),
                  abs_dx_i + std::abs(dxl[i]), std::abs(res.r2[i]),
                  2 * inf_norm_delta);
    } else {
      ires.r2[i] = 0.0;
    }

    // Third block
    if (has_ub) {
      const double r3 = res.r3[i] - dx_i - dxu[i];
      ires.r3[i] = r3;
      const double tau =
          tau_const * (1.0 * inf_norm_delta + std::abs(res.r3[i]));
      updateOmega(tau, omega_1, omega_2, std::abs(r3),
                  abs_dx_i + std::abs(dxu[i]), std::abs(res.r3[i]),
                  2 * inf_norm_delta);
    } else {
      ires.r3[i] = 0.0;
    }

    // Fourth block
    double denom4 = abs_prod_At;
    if (has_lb) denom4 += std::abs(dzl[i]);
    if (has_ub) denom4 += std::abs(dzu[i]);
    denom4 += std::abs(reg_p) * abs_dx_i;
    if (qp) {
      abs_prod_At_[i] = denom4;
    } else {
      const double tau =
          tau_const *
          (std::max(std::max(model.infNormCols(i), 1.0), std::abs(reg_p)) *
               inf_norm_delta +
           std::abs(res.r4[i]));
      updateOmega(
          tau, omega_1, omega_2, std::abs(r4), denom4, std::abs(res.r4[i]),
          (model.oneNormCols(i) + 2 + std::abs(reg_p)) * inf_norm_delta);
    }

    // Fifth block
    if (has_lb) {
      const double r5 = res.r5[i] - zl[i] * dxl[i] - xl[i] * dzl[i];
      ires.r5[i] = r5;
      const double tau =
          tau_const *
          (std::max(std::abs(xl[i]), std::abs(zl[i])) * inf_norm_delta +
           std::abs(res.r5[i]));
      updateOmega(tau, omega_1, omega_2, std::abs(r5),
                  std::abs(zl[i]) * std::abs(dxl[i]) +
                      std::abs(xl[i]) * std::abs(dzl[i]),
                  std::abs(res.r5[i]),
                  (std::abs(zl[i]) + std::abs(xl[i])) * inf_norm_delta);
    } else {
      ires.r5[i] = 0.0;
    }

    // Sixth block
    if (has_ub) {
      const double r6 = res.r6[i] - zu[i] * dxu[i] - xu[i] * dzu[i];
      ires.r6[i] = r6;
      const double tau =
          tau_const *
          (std::max(std::abs(xu[i]), std::abs(zu[i])) * inf_norm_delta +
           std::abs(res.r6[i]));
      updateOmega(tau, omega_1, omega_2, std::abs(r6),
                  std::abs(zu[i]) * std::abs(dxu[i]) +
                      std::abs(xu[i]) * std::abs(dzu[i]),
                  std::abs(res.r6[i]),
                  (std::abs(zu[i]) + std::abs(xu[i])) * inf_norm_delta);
    } else {
      ires.r6[i] = 0.0;
    }
  }

  // First block
  for (Int i = 0; i < m; ++i) {
    ires.r1[i] -= Rd[i] * dy[i];
    const double tau =
        tau_const *
        (std::max(model.infNormRows(i), std::abs(Rd[i])) * inf_norm_delta +
         std::abs(res.r1[i]));
    updateOmega(tau, omega_1, omega_2, std::abs(ires.r1[i]),
                abs_prod_A_[i] + std::abs(Rd[i]) * std::abs(dy[i]),
                std::abs(res.r1[i]),
                (model.oneNormRows(i) + std::abs(Rd[i])) * inf_norm_delta);
  }

  // Fourth block, when Q * dx is added after the pass over A
  if (qp) {
    model.Q().alphaProductPlusY(1.0, dx, ires.r4);
    for (Int i = 0; i < n; ++i) {
      const double reg_p = Rp ? Rp[i] : regul.primal;
      const double tau =
          tau_const *
          (std::max(std::max(model.infNormCols(i), 1.0), std::abs(reg_p)) *
               inf_norm_delta +
           std::abs(res.r4[i]));
      updateOmega(
          tau, omega_1, omega_2, std::abs(ires.r4[i]), abs_prod_At_[i],
          std::abs(res.r4[i]),
          (model.oneNormCols(i) + 2 + std::abs(reg_p)) * inf_norm_delta);
    }
  }

  return omega_1 + omega_2;
}

void Iterate::assertConsistency(Int n, Int m) const {
  assert(static_cast<Int>(x.size()) == n);
  assert(static_cast<Int>(xl.size()) == n);
  assert(static_cast<Int>(xu.size()) == n);
  assert(static_cast<Int>(y.size()) == m);
  assert(static_cast<Int>(zl.size()) == n);
  assert(static_cast<Int>(zu.size()) == n);
}

void Iterate::makeStep(double alpha_primal, double alpha_dual) {
  if (std::min(alpha_primal, alpha_dual) < 0.05)
    ++bad_iter_;
  else
    bad_iter_ = 0;

  vectorAdd(x, 1.0, delta.x, alpha_primal);
  vectorAdd(xl, 1.0, delta.xl, alpha_primal);
  vectorAdd(xu, 1.0, delta.xu, alpha_primal);
  vectorAdd(y, 1.0, delta.y, alpha_dual);
  vectorAdd(zl, 1.0, delta.zl, alpha_dual);
  vectorAdd(zu, 1.0, delta.zu, alpha_dual);
}

void Iterate::saveBest(double feas_tol, double opt_tol, Int iter,
                       bool keep_feasibility) {
  const double primal_violation = pinf / feas_tol;
  const double dual_violation = dinf / feas_tol;
  const double gap_violation = pdgap / opt_tol;

  const double infeasibility = std::max(primal_violation, dual_violation);
  const double violation = std::max(infeasibility, gap_violation);

  if (violation < best_violation &&
      (!keep_feasibility || infeasibility <= best_infeasibility)) {
    best_x = x;
    best_xl = xl;
    best_xu = xu;
    best_y = y;
    best_zl = zl;
    best_zu = zu;
    best_violation = violation;
    best_infeasibility = infeasibility;
    best_iter = iter;
    model.saveBounds();
  }
}

bool Iterate::resetBest(Int iter) {
  if (iter == best_iter) return false;

  x = best_x;
  xl = best_xl;
  xu = best_xu;
  y = best_y;
  zl = best_zl;
  zu = best_zu;
  model.resetBounds();

  computeMu();
  residual1234();
  indicators();

  return true;
}

void Iterate::resetStagnation() {
  bad_iter_ = 0;
  frozen_iter_ = 0;
  best_pinf_ = kHighsInf;
  best_dinf_ = kHighsInf;
  largest_dx_x_ = 0;
  largest_dy_y_ = 0;
  largest_step_dx_x_ = 0;
  largest_step_dy_y_ = 0;
}

bool Iterate::stagnation(std::stringstream& log_stream, double alpha_primal,
                         double alpha_dual) {
  // too many iterations in a row with small stepsize
  bool stagnation = (bad_iter_ >= kMaxBadIter);
  only_direction_stagnated_ = false;

  // Long steps that leave the objectives and residuals as they were: the same
  // iterate gives the same system and direction again, so nothing will change
  const std::array<double, 5> measures = {pobj, dobj, pinf, dinf, pdgap};
  bool unchanged = std::min(alpha_primal, alpha_dual) >= kFrozenMinStep;
  for (size_t i = 0; i < measures.size(); ++i)
    unchanged = unchanged &&
                std::abs(measures[i] - last_measures_[i]) <=
                    kFrozenTol * std::max(std::abs(measures[i]),
                                          std::abs(last_measures_[i]));
  frozen_iter_ = unchanged ? frozen_iter_ + 1 : 0;
  last_measures_ = measures;
  if (frozen_iter_ >= kMaxFrozenIter) {
    stagnation = true;
    log_stream << "No change in " << frozen_iter_ << " full steps\n";
  }

  // the next tests are aimed at problems where things are going
  // catastrophically bad, which may continue iterating forever otherwise.

  // dx / x or dy / y becoming way too small
  const double thresh_dxy_xy = 1e-30;

  std::vector<double> temp = delta.x;
  vectorDivide(temp, x);
  const double dx_x_max = infNorm(temp);

  temp = delta.y;
  vectorDivide(temp, y);
  const double dy_y_max = infNorm(temp);

  largest_dx_x_ = std::max(largest_dx_x_, dx_x_max);
  largest_dy_y_ = std::max(largest_dy_y_, dy_y_max);

  // A direction that blew up and was cut to a step of almost nothing makes
  // the next, good direction look tiny. Judged by the step taken, it does
  // not. The direction decides whether HiPO switches its linear solver; the
  // step decides whether it may carry on when there is nothing to switch to
  const double step_dx_x_max = alpha_primal * dx_x_max;
  const double step_dy_y_max = alpha_dual * dy_y_max;
  largest_step_dx_x_ = std::max(largest_step_dx_x_, step_dx_x_max);
  largest_step_dy_y_ = std::max(largest_step_dy_y_, step_dy_y_max);
  const bool step_stagnated =
      step_dx_x_max < largest_step_dx_x_ * thresh_dxy_xy ||
      step_dy_y_max < largest_step_dy_y_ * thresh_dxy_xy;

  if (dx_x_max < largest_dx_x_ * thresh_dxy_xy ||
      dy_y_max < largest_dy_y_ * thresh_dxy_xy) {
    only_direction_stagnated_ = !stagnation && !step_stagnated;
    stagnation = true;
    log_stream << "Bad direction ratios, dx_x " << sci(dx_x_max, 0, 1)
               << " (max " << sci(largest_dx_x_, 0, 1) << "), dy_y "
               << sci(dy_y_max, 0, 1) << " (max " << sci(largest_dy_y_, 0, 1)
               << ")\n";
  }

  // infeasibilities jumping back up
  const double thresh_inf_to_best = 1e12;

  if (pinf > 0.0) best_pinf_ = std::min(best_pinf_, pinf);
  if (dinf > 0.0) best_dinf_ = std::min(best_dinf_, dinf);

  if (pinf > thresh_inf_to_best * best_pinf_ ||
      dinf > thresh_inf_to_best * best_dinf_) {
    stagnation = true;
    only_direction_stagnated_ = false;
    log_stream << "Bad infeasibility, pinf " << sci(pinf, 0, 1) << " (best "
               << sci(best_pinf_, 0, 1) << "), dinf " << sci(dinf, 0, 1)
               << " (best " << sci(best_dinf_, 0, 1) << ")\n";
  }

  // The scaling z / x of a bound has overflowed, so the Newton system has lost
  // that bound. By then mu is far too small to matter for any tolerance, yet
  // the steps may stay full and the infeasibilities may jump by less than the
  // threshold above, and HiPO would go on without end
  if (data.back().min_theta == 0.0) {
    stagnation = true;
    only_direction_stagnated_ = false;
    log_stream << "Scaling overflowed, mu " << sci(mu, 0, 1) << "\n";
  }

  return stagnation;
}

}  // namespace hipo
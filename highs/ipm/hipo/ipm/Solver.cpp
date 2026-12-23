#include "Solver.h"

#include <cassert>
#include <cmath>
#include <iostream>

#include "UpLookingSolver.h"
#include "ipm/IpxWrapper.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "lp_data/HighsSolution.h"
#include "parallel/HighsParallel.h"

#if defined(__linux__) && defined(__GNUC__)
// Resolves to null unless OpenBLAS is linked
extern "C" int openblas_get_parallel(void) __attribute__((weak));
#endif

namespace hipo {

namespace {

// OpenBLAS built single-threaded and without USE_LOCKING, such as Debian's
// openblas-serial, races in its buffer pool when several threads call it at
// once: factors come out wrong, and differ from run to run. Such a build
// reports no parallelism. A single-threaded build with locking is safe but
// reports the same, so it loses the parallel techniques too.
bool singleThreadedOpenBlas() {
#if defined(__linux__) && defined(__GNUC__)
  return openblas_get_parallel && openblas_get_parallel() == 0;
#else
  return false;
#endif
}
// Whether the row multipliers y are a Farkas certificate of the LP: with
// r = A^T y, every x within the bounds has
//   r^T x <= sum_j max(r_j l_j, r_j u_j),
// and every x within the row bounds has
//   r^T x = y^T A x >= sum_i min(y_i L_i, y_i U_i).
// If the second sum exceeds the first by more than the feasibility tolerance
// allows, no point is feasible even within the tolerance. Either sign of y
// may be the certificate.
bool farkasCertifies(const HighsLp& lp, const std::vector<double>& row_dual,
                     const double tol) {
  HighsSparseMatrix A = lp.a_matrix_;
  A.ensureColwise();
  for (const double sign : {1.0, -1.0}) {
    // A multiplier on a row side that is infinite proves nothing: drop it
    std::vector<double> y(lp.num_row_);
    double row_term = 0.0, norm_y = 0.0;
    for (Int i = 0; i < lp.num_row_; ++i) {
      const double yi = sign * row_dual[i];
      const double side = yi > 0 ? lp.row_lower_[i] : lp.row_upper_[i];
      if (yi == 0.0 || !std::isfinite(side)) continue;
      y[i] = yi;
      row_term += yi * side;
      norm_y += std::abs(yi);
    }

    bool valid = norm_y > 0.0;
    double col_term = 0.0, norm_r = 0.0;
    for (Int j = 0; valid && j < lp.num_col_; ++j) {
      double r = 0.0;
      for (Int el = A.start_[j]; el < A.start_[j + 1]; ++el)
        r += A.value_[el] * y[A.index_[el]];
      // A nonzero entry on an infinite bound leaves r^T x unbounded
      if (r == 0.0) continue;
      const double bound = r > 0 ? lp.col_upper_[j] : lp.col_lower_[j];
      if (!std::isfinite(bound)) valid = false;
      col_term += r * bound;
      norm_r += std::abs(r);
    }

    if (valid && row_term - col_term > tol * (norm_y + norm_r)) return true;
  }
  return false;
}
}  // namespace

Int Solver::load(const HighsLp& lp, const HighsHessian& Q) {
  if (model_.init(lp, Q)) {
    logger_.printInfo("Error with model\n");
    return kErrorModel;
  }
  return kOk;
}

void Solver::chooseAllowedParallelism(const HighsOptions& Hoptions) {
  for (Int i = 0; i < static_cast<Int>(ParallelTechnique::kCount); ++i)
    options_.parallel[i] = ParallelType::kChoose;

  // set default based on option `parallel`
  options_.setParallel(ParallelTechnique::kAnalyse, ParallelType::kOn);
  options_.setParallel(ParallelTechnique::kOrderNE, ParallelType::kOn);
  options_.setParallel(ParallelTechnique::kOrderAS, ParallelType::kOn);
  if (Hoptions.parallel == kHighsOffString) {
    options_.setParallel(ParallelTechnique::kTree, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kNode, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kForwardSolve, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kDiagonalSolve, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kBackwardSolve, ParallelType::kOff);
  }

  // override with option `hipo_parallel_type`
  if (Hoptions.parallel == kHighsOnString) {
    if (Hoptions.hipo_parallel_type == kHipoTreeString) {
      options_.setParallel(ParallelTechnique::kTree, ParallelType::kOn);
      options_.setParallel(ParallelTechnique::kNode, ParallelType::kOff);
    } else if (Hoptions.hipo_parallel_type == kHipoNodeString) {
      options_.setParallel(ParallelTechnique::kTree, ParallelType::kOff);
      options_.setParallel(ParallelTechnique::kNode, ParallelType::kOn);
    } else if (Hoptions.hipo_parallel_type == kHipoBothString) {
      options_.setParallel(ParallelTechnique::kTree, ParallelType::kOn);
      options_.setParallel(ParallelTechnique::kNode, ParallelType::kOn);
    }
  }

  // override if threads is 1
  if (highs::parallel::num_threads() == 1) {
    for (Int i = 0; i < static_cast<Int>(ParallelTechnique::kCount); ++i)
      options_.parallel[i] = ParallelType::kOff;
  }

  // override with option `hipo_parallel_force` or `hipo_parallel_forbid`
  for (Int i = 0; i < static_cast<Int>(ParallelTechnique::kCount); ++i) {
    bool force = testParallelBit(Hoptions.hipo_parallel_force, i);
    bool forbid = testParallelBit(Hoptions.hipo_parallel_forbid, i);
    if (force && forbid) continue;
    if (force) options_.parallel[i] = ParallelType::kOn;
    if (forbid) options_.parallel[i] = ParallelType::kOff;
  }

  // Keep BLAS calls on one thread at a time when OpenBLAS is not safe to call
  // from several, whatever the options ask for
  if (highs::parallel::num_threads() > 1 && singleThreadedOpenBlas()) {
    for (ParallelTechnique bit :
         {ParallelTechnique::kTree, ParallelTechnique::kNode,
          ParallelTechnique::kForwardSolve, ParallelTechnique::kDiagonalSolve,
          ParallelTechnique::kBackwardSolve})
      options_.setParallel(bit, ParallelType::kOff);
    highsLogDev(Hoptions.log_options, HighsLogType::kInfo,
                "HiPO: OpenBLAS is single-threaded, so the factorisation and "
                "solves call it from one thread at a time\n");
  }
}

void Solver::setOptions(const HighsOptions& highs_options) {
  options_.display = highs_options.output_flag;
  options_.log_options = &highs_options.log_options;

  // Debug option is already considered through log_options.log_dev_level in
  // hipo::Logger::debug

  options_.timeless_log = highs_options.timeless_log;
  options_.feasibility_tol =
      std::min(highs_options.primal_feasibility_tolerance,
               highs_options.dual_feasibility_tolerance);
  options_.optimality_tol = highs_options.ipm_optimality_tolerance;
  options_.crossover_tol = highs_options.start_crossover_tolerance;

  if (highs_options.kkt_tolerance != kDefaultKktTolerance) {
    options_.feasibility_tol = highs_options.kkt_tolerance;
    options_.optimality_tol = 1e-1 * highs_options.kkt_tolerance;
    options_.crossover_tol = 1e-1 * highs_options.kkt_tolerance;
  }

  // hipo uses same timer as highs, so it is fine to pass the same time limit
  options_.time_limit = highs_options.time_limit;

  options_.max_iter = highs_options.ipm_iteration_limit;
  options_.crossover = highs_options.run_crossover;
  options_.stop_if_no_memory = highs_options.hipo_stop_if_no_memory;
  options_.nla = highs_options.hipo_system;
  options_.ordering = highs_options.hipo_ordering;
  options_.factor = highs_options.hipo_factor;
  options_.block_size = highs_options.hipo_block_size;
  options_.random_seed = highs_options.random_seed + 42;
  chooseAllowedParallelism(highs_options);

  options_orig_ = options_;
  Hoptions_ = highs_options;
  resetOptions();
}

void Solver::resetOptions() {
  options_ = options_orig_;
  if (options_.display) logger_.setOptions(options_.log_options);
  control_.setOptions(options_);
}
void Solver::setCallback(HighsCallback& callback) {
  control_.setCallback(callback);
}
void Solver::setTimer(const HighsTimer& timer) { control_.setTimer(timer); }

void Solver::reset() {
  m_ = model_.m();
  n_ = model_.n();

  info_ = Info{};

  info_.ipx_used = false;
  info_.m_solver = m_;
  info_.n_solver = n_;
  info_.m_original = model_.m_orig();
  info_.n_original = model_.n_orig();

  resetOptions();

  iter_ = 0;
  alpha_primal_ = 0.0;
  alpha_dual_ = 0.0;
  sigma_ = 0.0;
  regul_ = Regularisation{};
  augmented_from_violation_ = -1;
  restarted_on_augmented_ = false;
  stopped_at_optimal_ = false;

  LS_.reset();
  it_.reset();
}

void Solver::solve() {
  doSolve();
  info_.ipm_iter = iter_;
  finaliseStatus();
  printSummary();
}

void Solver::doSolve() {
  if (!model_.ready()) {
    info_.error = kErrorModel;
    return;
  }

  if (!HighsTaskExecutor::isRunning()) {
    info_.error = kErrorScheduler;
    return;
  }

  reset();

  // iterate object needs to be initialised before potentially interrupting
  it_.reset(new Iterate(model_, info_, regul_));
  if (!it_) {
    info_.error = kErrorFailedAllocation;
    return;
  }

  if (checkInterrupt()) return;

  printInfo();

  if (model_.emptyRowViolation() > options_.feasibility_tol) {
    logger_.print("=== Primal infeasible: an empty row is violated\n");
    setStatus(kStatusPrimalInfeasible);
    return;
  }

  runIpm();
  // A factorisation stopped by the time limit is reported by finaliseStatus
  if (errorOrInterrupt()) return;

  runIpx();
  if (errorOrInterrupt()) return;

  // Neither HiPO nor IPX concluded. An LP that is unbounded, or infeasible
  // by little, is a common cause, so look for a certificate of either. With
  // crossover on, HiGHS cleans up the point with simplex, which concludes
  if (getStatus() == kStatusNoProgress && !crossoverIsOn()) {
    if (certifyDualInfeasible()) {
      logger_.print("=== Dual infeasible: the LP has a ray\n");
      setStatus1(kStatusDualInfeasible);
      setStatus2(kStatusNotSet);
    } else if (certifyPrimalInfeasibleElastic()) {
      logger_.print("=== Primal infeasible: the elastic LP certifies it\n");
      setStatus1(kStatusPrimalInfeasible);
      setStatus2(kStatusNotSet);
    }
  }

  it_->finalResiduals();
}

void Solver::runIpm() {
  if (initialise()) return;

  while (iter_ < options_.max_iter) {
    if (prepareIter()) break;
    if (directions()) break;
    makeStep();
    printOutput();
  }
}

isFailure Solver::initialise() {
  Clock clock;

  start_time_ = control_.elapsed();

  kkt_.reset(new KktMatrix(model_, regul_, info_, logger_, options_));
  if (!kkt_) {
    info_.error = kErrorFailedAllocation;
    return true;
  }

  if (initialiseLinearSolver()) return true;

  it_->data.append();
  it_->data.back().factorisation_used = LS_->type();

  if (checkInterrupt()) return true;

  chooseNumberOfCorrectors();

  if (startingPoint()) return true;

  it_->residual1234();
  it_->computeMu();
  it_->indicators();

  printOutput();

  if (checkInterrupt()) return true;

  info_.times[kInitialiseTime] += clock.stop();
  return false;
}

shouldTerminate Solver::prepareIter() {
  Clock clock;

  // HiPO switches to the augmented system to reach the feasibility
  // tolerances the normal equations missed. An iterate of it that trades
  // feasibility for a smaller gap is not that progress, and IPX may not
  // recover from it where it recovers from the best of the normal equations
  it_->saveBest(options_.feasibility_tol, options_.optimality_tol, iter_,
                augmented_from_violation_ >= 0);
  if (checkIterate()) return true;
  // An iterate that passes the optimality check is the answer, even when the
  // step that reached it looks like stagnation. Judged the other way round,
  // HiPO stops as stagnated at an optimal iterate and falls back to its best
  // earlier one, which may fail the check
  if (checkTermination()) return true;
  if (checkBadIter()) return true;
  if (checkInterrupt()) return true;

  ++iter_;

  model_.adjustFreeVars(it_->x, it_->xl, it_->xu, logger_);

  it_->clearDir();

  LS_->clear();

  it_->data.append();
  it_->data.back().factorisation_used = LS_->type();

  it_->computeScaling();

  info_.times[kPrepareTime] += clock.stop();
  return false;
}

isFailure Solver::directions() {
  // A direction that fails makes HiPO switch to another linear solver, once to
  // each. The system that failed can't be solved again on its own: the
  // right-hand side of a corrector is built from the predictor, and a predictor
  // that is finite but broken makes it nan, so that every solver would fail on
  // it. So compute the directions of this iteration again from the predictor
  while (true) {
    const LinearSolver* solver = LS_.get();
    if (!predictor() && !correctors()) return false;
    if (LS_.get() == solver) return true;

    // The best iterate may be an earlier one, with other residuals and scaling
    resetToBestIter(iter_ - 1);
    model_.adjustFreeVars(it_->x, it_->xl, it_->xu, logger_);
    it_->residual1234();
    it_->computeScaling();
    it_->clearDir();
    it_->data.back().factorisation_used = LS_->type();
    it_->data.back().omega = 0.0;
  }
}

isFailure Solver::predictor() {
  Clock clock;

  if (checkInterrupt()) return true;

  sigmaAffine();
  it_->residual56(sigma_);

  if (solveNewtonSystem(it_->delta)) return true;

  info_.times[kPredictorTime] += clock.stop();
  return false;
}

isFailure Solver::correctors() {
  Clock clock;

  if (checkInterrupt()) return true;

  sigmaCorrectors();
  if (centralityCorrectors()) return true;

  info_.times[kCorrectorsTime] += clock.stop();
  return false;
}

isFailure Solver::prepareIpx(double feasibility_tol) {
  assert(!model_.qp());

  ipx::Parameters ipx_param;
  ipx_param.display = options_.display;
  ipx_param.highs_logging = true;
  ipx_param.log_options = options_.log_options;
  ipx_param.dualize = 0;

  if (options_.crossover == kHighsOnString)
    ipx_param.run_crossover = 1;
  else if (options_.crossover == kHighsOffString)
    ipx_param.run_crossover = 0;
  else
    ipx_param.run_crossover = -1;

  ipx_param.ipm_feasibility_tol = feasibility_tol;
  ipx_param.ipm_optimality_tol = options_.optimality_tol;
  ipx_param.start_crossover_tol = options_.crossover_tol;
  // HiPO stopped at an optimal point that it could not bring within the
  // crossover tolerance. Where IPX can, it does so in a few good iterations. If
  // the first of them is bad so are the rest, and crossover may as well start
  if (stopped_at_optimal_) ipx_param.ipm_max_bad_iter = 1;
  ipx_param.time_limit = options_.time_limit;
  ipx_param.timeless_log = options_.timeless_log;
  ipx_param.ipm_maxiter = options_.max_iter - iter_;
  ipx_lps_.SetParameters(ipx_param);

  ipx_lps_.SetCallback(control_.callback());

  Int load_status = model_.loadIntoIpx(ipx_lps_);

  if (load_status) {
    logger_.printInfo("Error loading model into IPX\n");
    return true;
  }
  return false;
}

isFailure Solver::prepareIpxStartingPoint() {
  std::vector<double> x, xl, xu, slack, y, zl, zu;
  getInteriorSolution(x, xl, xu, slack, y, zl, zu);

  Int start_point_status = ipx_lps_.LoadIPMStartingPoint(
      x.data(), xl.data(), xu.data(), slack.data(), y.data(), zl.data(),
      zu.data());

  if (start_point_status) {
    logger_.printInfo("Error loading starting point into IPX\n");
    return true;
  }

  return false;
}

void Solver::runIpx() {
  if (checkInterrupt()) return;

  if (statusNeedsRefinement() && refinementIsOn()) {
    logger_.print("\nRestarting with IPX\n");
    refineWithIpx();
  } else if (statusAllowsCrossover() && crossoverIsOn()) {
    logger_.print("\nRunning crossover with IPX\n");
    crossoverWithIpx();
  }
}

void Solver::refineWithIpx() {
  refineWithIpx(options_.feasibility_tol);
  if (getStatus1() != kStatusOptimal || crossoverIsOn()) return;

  // IPX accepts a residual up to its tolerance times 1 + the norm of the
  // bounds, so a row with small bounds can be violated by far more than the
  // tolerance. Without crossover IPX's point is the answer, so if it fails a
  // row, solve again from HiPO's point with the tolerance made absolute, and
  // claim nothing if that fails too
  if (checkTerminationKkt()) return;
  const HighsLp* lp = model_.lpOrig();
  double norm_bounds = 0.0;
  for (const std::vector<double>* bounds :
       {&lp->col_lower_, &lp->col_upper_, &lp->row_lower_, &lp->row_upper_})
    for (const double bound : *bounds)
      if (std::isfinite(bound))
        norm_bounds = std::max(norm_bounds, std::abs(bound));
  logger_.printInfo("Refining again with IPX to hold every row\n");
  info_.ipx_used = false;
  setStatus1(kStatusNoProgress);
  refineWithIpx(options_.feasibility_tol / (1.0 + norm_bounds));
  if (getStatus1() == kStatusOptimal && !checkTerminationKkt())
    setStatus1(kStatusImprecise);
}

void Solver::refineWithIpx(double feasibility_tol) {
  if (prepareIpx(feasibility_tol)) return;
  if (prepareIpxStartingPoint()) return;
  ipx_lps_.Solve();
  info_.ipx_info = ipx_lps_.GetInfo();

  // IPX that stops without an iteration can do nothing from HiPO's point,
  // which may be one HiPO's own directions broke down at. Loading the model
  // again clears the point, so IPX then starts from its own
  const Int ipx_status = info_.ipx_info.status_ipm;
  if (info_.ipx_info.iter == 0 &&
      (ipx_status == IPX_STATUS_imprecise ||
       ipx_status == IPX_STATUS_no_progress ||
       ipx_status == IPX_STATUS_failed)) {
    logger_.printInfo(
        "IPX made no progress from HiPO's point, so start it from its own\n");
    if (prepareIpx(feasibility_tol)) return;
    ipx_lps_.Solve();
    info_.ipx_info = ipx_lps_.GetInfo();
  }

  // Hipo status_1 is no progress. If ipx fails, leave current hipo status,
  // because no progress is better than failed status.

  const bool ipx_status_usable =
      info_.ipx_info.status_ipm != IPX_STATUS_not_run &&
      info_.ipx_info.status_ipm != IPX_STATUS_failed;

  if (ipx_status_usable && ipxClaimStands()) {
    info_.ipx_used = true;
    setStatus1(IpxToHipoStatus(info_.ipx_info.status_ipm));

    const bool crossover_status_usable =
        info_.ipx_info.status_crossover != IPX_STATUS_not_run &&
        info_.ipx_info.status_crossover != IPX_STATUS_failed;

    if (crossover_status_usable)
      setStatus2(IpxToHipoStatus(info_.ipx_info.status_crossover));
  }
}

void Solver::crossoverWithIpx() {
  // at the moment this is almost identical to refineWithIpx, but in the
  // future it will use ipx_lps_.CrossoverFromStartingPoint
  if (prepareIpx(options_.feasibility_tol)) return;
  if (prepareIpxStartingPoint()) return;
  ipx_lps_.Solve();
  info_.ipx_info = ipx_lps_.GetInfo();

  // Hipo status_1 is optimal. If ipx fails, leave current hipo status,
  // because optimal without crossover is better than failed status, as long
  // as HiPO's point passes the KKT check.

  const bool ipx_status_usable =
      info_.ipx_info.status_ipm != IPX_STATUS_not_run &&
      info_.ipx_info.status_ipm != IPX_STATUS_failed;

  if (ipx_status_usable && ipxClaimStands()) {
    info_.ipx_used = true;
    setStatus2(IpxToHipoStatus(info_.ipx_info.status_ipm));

    const bool crossover_status_usable =
        info_.ipx_info.status_crossover != IPX_STATUS_not_run &&
        info_.ipx_info.status_crossover != IPX_STATUS_failed;

    if (crossover_status_usable)
      setStatus2(IpxToHipoStatus(info_.ipx_info.status_crossover));
  } else if (getStatus1() == kStatusOptimal && getStatus2() == kStatusNotSet &&
             !checkTerminationKkt()) {
    // HiPO's point is the answer, but it only met the scaled measures that
    // start crossover, so hold it to the check it meets without crossover
    setStatus1(kStatusImprecise);
  }
}

bool Solver::ipxClaimStands() {
  // IPX's dual iterate can diverge as HiPO's can, here from HiPO's own
  // primal-dual feasible point, and IPX then calls a feasible LP primal
  // infeasible. As for HiPO, that claim stands only when the row multipliers,
  // here IPX's, certify it on the LP. Otherwise IPX's answer is left out, as
  // when IPX fails
  if (info_.ipx_info.status_ipm != IPX_STATUS_primal_infeas) return true;
  info_.ipx_used = true;
  const bool certified = certifyPrimalInfeasible();
  info_.ipx_used = false;
  if (!certified)
    logger_.printInfo(
        "IPX's multipliers do not certify primal infeasibility\n");
  return certified;
}

isFailure Solver::solveNewtonSystem(NewtonDir& delta) {
  solve6x6(delta, it_->res);
  bool terminate = info_.error;

  if (!terminate) {
    refine(delta);
    if (it_->isDirNan(delta)) {
      logger_.printInfo("Direction is nan\n");
      terminate = true;
      info_.error = kErrorNan;
    } else if (it_->isDirInf(delta)) {
      logger_.printInfo("Direction is inf\n");
      terminate = true;
      info_.error = kErrorNan;
    }
  }

  // If the time limit is reached, the failure may be due to the factorisation
  // being interrupted, so don't try again with another factorisation. After a
  // switch, directions() starts the iteration again.
  if (terminate) {
    const bool try_switch = !control_.timeLimitReached();
    if (try_switch && switchToMultifrontal()) {
      // try FactorHighs factorisation before giving up
      logger_.printInfo("Switching to FactorHighs because of bad direction\n");
    } else if (try_switch && switchToAugmented()) {
      // The normal equations lost the direction with every factorisation
      logger_.printInfo(
          "Switching to the augmented system because of bad direction\n");
    } else if (info_.error == kErrorNan) {
      // Every linear solver lost the direction, which happens when the
      // Newton system is close to singular. The best iterate is still good,
      // so stop at it as when HiPO stagnates, instead of failing.
      logger_.printInfo(
          "Stopping at the best iterate because of bad direction\n");
      info_.error = kOk;
      stopAtBestIter(iter_ - 1);
    }
  }

  return terminate;
}

void Solver::solve2x2(NewtonDir& delta, const Residuals& rhs) {
  Clock clock;

  std::vector<double>& theta_inv = it_->scaling;

  std::vector<double> res7 = it_->residual7(rhs);

  // NORMAL EQUATIONS
  if (options_.nla == kHipoNormalEqString) {
    std::vector<double> res8 = it_->residual8(rhs, res7);

    if (!LS_->valid_) {
      info_.error = LS_->factorNE(theta_inv);
      if (info_.error) {
        logger_.printInfo("Error while factorising normal equations\n");
        return;
      }
      it_->getReg(*LS_, options_.nla);
    }

    info_.error = LS_->solveNE(res8, delta.y);
    if (info_.error) {
      logger_.printInfo("Error while solving normal equations\n");
      return;
    }

    // Compute delta.x
    // Deltax = A^T * Deltay - res7;
    delta.x = res7;
    model_.A().alphaProductPlusY(-1.0, delta.y, delta.x, true);
    vectorScale(delta.x, -1.0);

    // Deltax = (Theta^-1+Rp+Q)^-1 * Deltax
    for (Int i = 0; i < n_; ++i) {
      double denom = theta_inv[i] + regul_.primal;
      if (model_.qp()) denom += model_.Q().diag(i);
      delta.x[i] /= denom;
    }

  }

  // AUGMENTED SYSTEM
  else {
    if (!LS_->valid_) {
      info_.error = LS_->factorAS(theta_inv);
      if (info_.error) {
        logger_.printInfo("Error while factorising augmented system\n");
        return;
      }
      it_->getReg(*LS_, options_.nla);
    }

    info_.error = LS_->solveAS(res7, rhs.r1, delta.x, delta.y);
    if (info_.error) {
      logger_.printInfo("Error while solving augmented system\n");
      return;
    }
  }

  info_.times[kSolve2x2Time] += clock.stop();
}

void Solver::solve6x6(NewtonDir& delta, const Residuals& rhs) {
  solve2x2(delta, rhs);
  if (info_.error) return;
  recoverDirection(delta, rhs);
}

void Solver::recoverDirection(NewtonDir& delta, const Residuals& rhs) {
  Clock clock;

  const std::vector<double>& xl = it_->xl;
  const std::vector<double>& xu = it_->xu;
  const std::vector<double>& zl = it_->zl;
  const std::vector<double>& zu = it_->zu;
  const std::vector<double>& res2 = rhs.r2;
  const std::vector<double>& res3 = rhs.r3;
  const std::vector<double>& res4 = rhs.r4;
  const std::vector<double>& res5 = rhs.r5;
  const std::vector<double>& res6 = rhs.r6;

  for (Int i = 0; i < n_; ++i) {
    if (model_.hasLb(i)) {
      delta.xl[i] = delta.x[i] - res2[i];
      delta.zl[i] = (res5[i] - zl[i] * delta.xl[i]) / xl[i];
    } else {
      delta.xl[i] = 0.0;
      delta.zl[i] = 0.0;
    }
  }
  for (Int i = 0; i < n_; ++i) {
    if (model_.hasUb(i)) {
      delta.xu[i] = res3[i] - delta.x[i];
      delta.zu[i] = (res6[i] - zu[i] * delta.xu[i]) / xu[i];
    } else {
      delta.xu[i] = 0.0;
      delta.zu[i] = 0.0;
    }
  }

  info_.times[kRecoverTime] += clock.stop();
}

double Solver::stepToBoundary(const std::vector<double>& x,
                              const std::vector<double>& dx,
                              const std::vector<double>* cor, double weight,
                              bool lo, Int* block) const {
  // Compute the largest alpha s.t. x + alpha * dx >= 0.
  // If cor is valid, consider x + alpha * (dx + w * cor) instead.
  // Use lo=1 for xl and zl, lo=0 for xu and zu.
  // Return the blocking index in block.

  const double damp = 1.0 - 1e3 * std::numeric_limits<double>::epsilon();

  double alpha = 1.0;
  Int bl = -1;

  for (Int i = 0; i < n_; ++i) {
    if ((lo && model_.hasLb(i)) || (!lo && model_.hasUb(i))) {
      double c = (cor ? (*cor)[i] * weight : 0.0);
      if (x[i] + alpha * (dx[i] + c) < 0.0) {
        alpha = -(x[i] * damp) / (dx[i] + c);
        bl = i;
      }
    }
  }
  if (block) *block = bl;
  return alpha;
}

void Solver::stepsToBoundary(double& alpha_primal, double& alpha_dual,
                             const NewtonDir& delta, const NewtonDir* cor,
                             double weight) const {
  // compute primal and dual steps to boundary, given direction, corrector and
  // weight.

  Int block;
  double axl = stepToBoundary(it_->xl, delta.xl, cor ? &(cor->xl) : nullptr,
                              weight, true);
  double axu = stepToBoundary(it_->xu, delta.xu, cor ? &(cor->xu) : nullptr,
                              weight, false);
  double azl = stepToBoundary(it_->zl, delta.zl, cor ? &(cor->zl) : nullptr,
                              weight, true);
  double azu = stepToBoundary(it_->zu, delta.zu, cor ? &(cor->zu) : nullptr,
                              weight, false);

  alpha_primal = std::min(axl, axu);
  alpha_primal = std::min(alpha_primal, 1.0);
  alpha_dual = std::min(azl, azu);
  alpha_dual = std::min(alpha_dual, 1.0);
}

void Solver::stepSizes() {
  std::vector<double>& xl = it_->xl;
  std::vector<double>& xu = it_->xu;
  std::vector<double>& zl = it_->zl;
  std::vector<double>& zu = it_->zu;
  std::vector<double>& dxl = it_->delta.xl;
  std::vector<double>& dxu = it_->delta.xu;
  std::vector<double>& dzl = it_->delta.zl;
  std::vector<double>& dzu = it_->delta.zu;

  // parameters for Mehrotra heuristic
  const double gamma_f = 0.9;
  const double gamma_a = 1.0 / (1.0 - gamma_f);

  // compute stepsizes and blocking components
  Int block_xl, block_xu, block_zl, block_zu;
  double alpha_xl = stepToBoundary(xl, dxl, nullptr, 0, true, &block_xl);
  double alpha_xu = stepToBoundary(xu, dxu, nullptr, 0, false, &block_xu);
  double alpha_zl = stepToBoundary(zl, dzl, nullptr, 0, true, &block_zl);
  double alpha_zu = stepToBoundary(zu, dzu, nullptr, 0, false, &block_zu);

  double max_p = std::min(alpha_xl, alpha_xu);
  double max_d = std::min(alpha_zl, alpha_zu);

  // compute mu with current stepsizes
  double mu_full = 0.0;
  Int num_finite = 0;
  for (Int i = 0; i < n_; ++i) {
    if (model_.hasLb(i)) {
      mu_full += (xl[i] + max_p * dxl[i]) * (zl[i] + max_d * dzl[i]);
      ++num_finite;
    }
    if (model_.hasUb(i)) {
      mu_full += (xu[i] + max_p * dxu[i]) * (zu[i] + max_d * dzu[i]);
      ++num_finite;
    }
  }
  mu_full /= num_finite;
  mu_full /= gamma_a;

  // compute new stepsizes based on Mehrotra heuristic

  // primal
  double alpha_p = 1.0;
  Int block_p = -1;
  if (max_p < 1.0) {
    if (alpha_xl <= alpha_xu) {
      block_p = block_xl;
      double temp = mu_full / (zl[block_p] + max_d * dzl[block_p]);
      alpha_p = (temp - xl[block_p]) / dxl[block_p];
    } else {
      block_p = block_xu;
      double temp = mu_full / (zu[block_p] + max_d * dzu[block_p]);
      alpha_p = (temp - xu[block_p]) / dxu[block_p];
    }
    alpha_p = std::max(alpha_p, gamma_f * max_p);
    // The target product can be so small that the step it asks for passes
    // the damped step to the boundary, which keeps every component positive.
    // Another component that blocks almost as early then turns negative.
    alpha_p = std::min(alpha_p, max_p);
    assert(block_p >= 0);
  }

  // dual
  double alpha_d = 1.0;
  Int block_d = -1;
  if (max_d < 1.0) {
    if (alpha_zl <= alpha_zu) {
      block_d = block_zl;
      double temp = mu_full / (xl[block_d] + max_p * dxl[block_d]);
      alpha_d = (temp - zl[block_d]) / dzl[block_d];
    } else {
      block_d = block_zu;
      double temp = mu_full / (xu[block_d] + max_p * dxu[block_d]);
      alpha_d = (temp - zu[block_d]) / dzu[block_d];
    }
    alpha_d = std::max(alpha_d, gamma_f * max_d);
    alpha_d = std::min(alpha_d, max_d);
    assert(block_d >= 0);
  }

  alpha_primal_ = std::min(alpha_p, 1.0 - 1e-4);
  alpha_dual_ = std::min(alpha_d, 1.0 - 1e-4);

  assert(alpha_primal_ > 0 && alpha_primal_ < 1 && alpha_dual_ > 0 &&
         alpha_dual_ < 1);
}

void Solver::makeStep() {
  Clock clock;
  stepSizes();
  it_->makeStep(alpha_primal_, alpha_dual_);
  it_->residual1234();
  it_->computeMu();
  it_->indicators();
  info_.times[kStepTime] += clock.stop();
}

isFailure Solver::startingPoint() {
  std::vector<double>& x = it_->x;
  std::vector<double>& xl = it_->xl;
  std::vector<double>& xu = it_->xu;
  std::vector<double>& y = it_->y;
  std::vector<double>& zl = it_->zl;
  std::vector<double>& zu = it_->zu;

  // *********************************************************************
  // x starting point
  // *********************************************************************
  // compute feasible x
  for (Int i = 0; i < n_; ++i) {
    x[i] = 0.0;
    x[i] = std::max(x[i], model_.lb(i));
    x[i] = std::min(x[i], model_.ub(i));
  }

  const std::vector<double> empty_scaling;
  std::vector<double> temp_m(m_);

  // store b in y
  y = model_.b();
  if (norm2(y) < 1e-6) vectorAdd(y, 1e-3);

  if (options_.nla == kHipoNormalEqString) {
    // use y to store b-A*x
    model_.A().alphaProductPlusY(-1.0, x, y);

    // solve A*A^T * dx = b-A*x with factorisation and store the result in
    // temp_m

    // factorise A*A^T
    info_.error = LS_->factorNE(empty_scaling);
    if (info_.error) {
      logger_.printInfo("Error while factorising normal equations\n");
      return true;
    }

    info_.error = LS_->solveNE(y, temp_m);
    if (info_.error) {
      logger_.printInfo("Error while solving normal equations\n");
      return true;
    }

  } else if (options_.nla == kHipoAugmentedString) {
    // obtain solution of A*A^T * dx = b-A*x by solving
    // [ -I  A^T] [...] = [ -x]
    // [  A   0 ] [ dx] = [ b ]

    info_.error = LS_->factorAS(empty_scaling);
    if (info_.error) {
      logger_.printInfo("Error while factorising augmented system\n");
      return true;
    }

    std::vector<double> rhs_x(n_);
    for (Int i = 0; i < n_; ++i) rhs_x[i] = -x[i];
    std::vector<double> lhs_x(n_);
    info_.error = LS_->solveAS(rhs_x, y, lhs_x, temp_m);
    if (info_.error) {
      logger_.printInfo("Error while solving augmented system\n");
      return true;
    }
  }

  // compute dx = A^T * (A*A^T)^{-1} * (b-A*x) and store the result in xl
  xl.assign(n_, 0.0);
  model_.A().alphaProductPlusY(1.0, temp_m, xl, true);

  // x += dx;
  vectorAdd(x, 1.0, xl, 1.0);
  // *********************************************************************

  // *********************************************************************
  // xl, xu starting point
  // *********************************************************************
  // compute xl, xu that satisfy linear constraints
  {
    double violation{};
    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        xl[i] = x[i] - model_.lb(i);
        violation = std::min(violation, xl[i]);
      } else {
        xl[i] = 0.0;
      }
      if (model_.hasUb(i)) {
        xu[i] = model_.ub(i) - x[i];
        violation = std::min(violation, xu[i]);
      } else {
        xu[i] = 0.0;
      }
    }

    // shift to be positive
    violation = 1.0 + std::max(0.0, -1.5 * violation);
    vectorAdd(xl, violation);
    vectorAdd(xu, violation);
  }
  // *********************************************************************

  // *********************************************************************
  // y starting point
  // *********************************************************************

  std::vector<double> cPlusQx = model_.c();
  if (norm2(cPlusQx) < 1e-6) vectorAdd(cPlusQx, 1e-3);
  if (model_.qp()) model_.Q().alphaProductPlusY(1.0, x, cPlusQx);

  double max_norm_x = std::max(infNorm(x), std::max(infNorm(xl), infNorm(xu)));
  if (infNorm(cPlusQx) > max_norm_x * 1e3) cPlusQx = model_.c();

  if (options_.nla == kHipoNormalEqString) {
    // compute A*(c+Qx)
    std::fill(temp_m.begin(), temp_m.end(), 0.0);
    model_.A().alphaProductPlusY(1.0, cPlusQx, temp_m);

    info_.error = LS_->solveNE(temp_m, y);
    if (info_.error) {
      logger_.printInfo("Error while solvingF normal equations\n");
      return true;
    }

  } else if (options_.nla == kHipoAugmentedString) {
    // obtain solution of A*A^T * y = A*(c+Qx) by solving
    // [ -I  A^T] [...] = [ c+Qx ]
    // [  A   0 ] [ y ] = [   0  ]

    std::vector<double> rhs_y(m_, 0.0);
    std::vector<double> lhs_x(n_);

    info_.error = LS_->solveAS(cPlusQx, rhs_y, lhs_x, y);
    if (info_.error) {
      logger_.printInfo("Error while solving augmented system\n");
      return true;
    }
  }
  // *********************************************************************

  // *********************************************************************
  // zl, zu starting point
  // *********************************************************************
  // compute c + Q * x - A^T * y and store in zl
  zl = cPlusQx;
  model_.A().alphaProductPlusY(-1.0, y, zl, true);

  // split result between zl and zu
  {
    double violation = 0.0;
    for (Int i = 0; i < n_; ++i) {
      double val = zl[i];
      zl[i] = 0.0;
      zu[i] = 0.0;

      if (model_.hasLb(i) && model_.hasUb(i)) {
        zl[i] = 0.5 * val;
        zu[i] = -0.5 * val;
      } else if (model_.hasLb(i)) {
        zl[i] = val;
      } else if (model_.hasUb(i)) {
        zu[i] = -val;
      }

      violation = std::min(violation, zl[i]);
      violation = std::min(violation, zu[i]);
    }

    // shift to be positive

    violation = 1.0 + std::max(0.0, -1.5 * violation);
    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        zl[i] += violation;
      }
      if (model_.hasUb(i)) {
        zu[i] += violation;
      }
    }
  }
  // *********************************************************************

  // *********************************************************************
  // improve centrality
  // *********************************************************************
  {
    double xsum{1.0};
    double zsum{1.0};
    double mu{1.0};

    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        xsum += xl[i];
        zsum += zl[i];
        mu += xl[i] * zl[i];
      }
      if (model_.hasUb(i)) {
        xsum += xu[i];
        zsum += zu[i];
        mu += xu[i] * zu[i];
      }
    }

    double dx = 0.5 * mu / zsum;
    double dz = 0.5 * mu / xsum;

    vectorAdd(xl, dx);
    vectorAdd(xu, dx);
    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        zl[i] += dz;
      }
      if (model_.hasUb(i)) {
        zu[i] += dz;
      }
    }
  }
  // *********************************************************************

  return false;
}

void Solver::sigmaAffine() {
  sigma_ = kSigmaAffine;

  it_->data.back().sigma_aff = sigma_;
}

void Solver::sigmaCorrectors() {
  if ((alpha_primal_ > 0.5 && alpha_dual_ > 0.5) || iter_ == 1) {
    sigma_ = 0.01;
  } else if (alpha_primal_ > 0.2 && alpha_dual_ > 0.2) {
    sigma_ = 0.1;
  } else if (alpha_primal_ > 0.1 && alpha_dual_ > 0.1) {
    sigma_ = 0.25;
  } else if (alpha_primal_ > 0.05 && alpha_dual_ > 0.05) {
    sigma_ = 0.5;
  } else {
    sigma_ = 0.9;
  }

  it_->data.back().sigma = sigma_;
}

void Solver::residualsMcc() {
  Clock clock;

  // compute right-hand side for multiple centrality correctors
  std::vector<double>& xl = it_->xl;
  std::vector<double>& xu = it_->xu;
  std::vector<double>& zl = it_->zl;
  std::vector<double>& zu = it_->zu;
  std::vector<double>& res5 = it_->res.r5;
  std::vector<double>& res6 = it_->res.r6;
  double& mu = it_->mu;

  it_->clearRes();

  // stepsizes of current direction
  double alpha_p, alpha_d;
  stepsToBoundary(alpha_p, alpha_d, it_->delta);

  // compute increased stepsizes
  alpha_p = std::max(1.0, alpha_p + kMccIncreaseAlpha);
  alpha_d = std::max(1.0, alpha_d + kMccIncreaseAlpha);

  // compute trial point
  std::vector<double> xlt = xl;
  std::vector<double> xut = xu;
  std::vector<double> zlt = zl;
  std::vector<double> zut = zu;
  vectorAdd(xlt, 1.0, it_->delta.xl, alpha_p);
  vectorAdd(xut, 1.0, it_->delta.xu, alpha_p);
  vectorAdd(zlt, 1.0, it_->delta.zl, alpha_d);
  vectorAdd(zut, 1.0, it_->delta.zu, alpha_d);

  // compute right-hand side for mcc
  for (Int i = 0; i < n_; ++i) {
    // res5
    if (model_.hasLb(i)) {
      double prod = xlt[i] * zlt[i];
      if (prod < sigma_ * mu * kGammaCorrector) {
        // prod is small, we add something positive to res5

        double temp = sigma_ * mu * kGammaCorrector - prod;
        res5[i] += temp;

      } else if (prod > sigma_ * mu / kGammaCorrector) {
        // prod is large, we may subtract something large from res5.
        // limit the amount to subtract to -sigma*mu/gamma

        double temp = sigma_ * mu / kGammaCorrector - prod;
        temp = std::max(temp, -sigma_ * mu / kGammaCorrector);
        res5[i] += temp;
      }
    } else {
      res5[i] = 0.0;
    }

    // res6
    if (model_.hasUb(i)) {
      double prod = xut[i] * zut[i];
      if (prod < sigma_ * mu * kGammaCorrector) {
        // prod is small, we add something positive to res6

        double temp = sigma_ * mu * kGammaCorrector - prod;
        res6[i] += temp;

      } else if (prod > sigma_ * mu / kGammaCorrector) {
        // prod is large, we may subtract something large from res6.
        // limit the amount to subtract to -sigma*mu/gamma

        double temp = sigma_ * mu / kGammaCorrector - prod;
        temp = std::max(temp, -sigma_ * mu / kGammaCorrector);
        res6[i] += temp;
      }
    } else {
      res6[i] = 0.0;
    }
  }

  info_.times[kResidualsTime] += clock.stop();
}

isFailure Solver::centralityCorrectors() {
  // compute stepsizes of current direction
  double alpha_p_old, alpha_d_old;
  stepsToBoundary(alpha_p_old, alpha_d_old, it_->delta);

  Int cor;
  for (cor = 0; cor < info_.correctors; ++cor) {
    residualsMcc();

    NewtonDir corrector(m_, n_);
    if (solveNewtonSystem(corrector)) return true;

    double alpha_p, alpha_d;
    double wp = alpha_p_old * alpha_d_old;
    double wd = wp;
    bestWeight(it_->delta, corrector, wp, wd, alpha_p, alpha_d);

    if (alpha_p < alpha_p_old + kMccIncreaseAlpha * kMccIncreaseMin &&
        alpha_d < alpha_d_old + kMccIncreaseAlpha * kMccIncreaseMin) {
      // reject corrector
      break;
    }

    if (alpha_p >= alpha_p_old + kMccIncreaseAlpha * kMccIncreaseMin) {
      // accept primal corrector
      vectorAdd(it_->delta.x, 1.0, corrector.x, wp);
      vectorAdd(it_->delta.xl, 1.0, corrector.xl, wp);
      vectorAdd(it_->delta.xu, 1.0, corrector.xu, wp);
      alpha_p_old = alpha_p;
    }
    if (alpha_d >= alpha_d_old + kMccIncreaseAlpha * kMccIncreaseMin) {
      // accept dual corrector
      vectorAdd(it_->delta.y, 1.0, corrector.y, wd);
      vectorAdd(it_->delta.zl, 1.0, corrector.zl, wd);
      vectorAdd(it_->delta.zu, 1.0, corrector.zu, wd);
      alpha_d_old = alpha_d;
    }

    if (alpha_p > 0.95 && alpha_d > 0.95) {
      // stepsizes are large enough, stop
      ++cor;
      break;
    }

    // else, keep computing correctors
  }

  it_->data.back().correctors = cor;

  return false;
}

void Solver::bestWeight(const NewtonDir& delta, const NewtonDir& corrector,
                        double& wp, double& wd, double& alpha_p,
                        double& alpha_d) const {
  // Find the best primal and dual weights for the corrector in the interval
  // [alpha_p_old * alpha_d_old, 1].
  // Upon return, wp and wd are the optimal weights, alpha_p and alpha_d are
  // the corresponding stepsizes.

  // keep track of best stepsizes
  alpha_p = 0.0;
  alpha_d = 0.0;

  // initial weight
  double w = wp;

  // divide interval into 9 points
  const double step = (1.0 - w) / 8;

  // for each weight, compute stepsizes and save best ones
  for (; w <= 1.0; w += step) {
    double ap, ad;
    stepsToBoundary(ap, ad, delta, &corrector, w);
    if (ap > alpha_p) {
      alpha_p = ap;
      wp = w;
    }
    if (ad > alpha_d) {
      alpha_d = ad;
      wd = w;
    }

    if (step == 0.0) break;
  }
}

shouldTerminate Solver::checkIterate() {
  bool terminate = false;

  if (it_->isNan()) {
    logger_.printInfo("\nIterate is nan\n");
    info_.error = kErrorNan;
    terminate = true;
  } else if (it_->isInf()) {
    logger_.printInfo("\nIterate is inf\n");
    info_.error = kErrorNan;
    bool terminate = true;
  } else {
    for (Int i = 0; i < n_; ++i) {
      if ((model_.hasLb(i) && it_->xl[i] < 0) ||
          (model_.hasLb(i) && it_->zl[i] < 0) ||
          (model_.hasUb(i) && it_->xu[i] < 0) ||
          (model_.hasUb(i) && it_->zu[i] < 0)) {
        logger_.printInfo("\nIterate has negative component\n");
        info_.error = kErrorNegativeComponent;
        terminate = true;
      }
    }
  }

  return terminate;
}

shouldTerminate Solver::checkStagnation() {
  std::stringstream log_stream;
  bool stagnation = it_->stagnation(log_stream, alpha_primal_, alpha_dual_);
  logger_.printInfo(log_stream.str().c_str());
  return stagnation;
}

shouldTerminate Solver::checkBadIter() {
  bool terminate = false;

  // HiPO goes on from an optimal point only to make it good enough for
  // crossover. Once that fails, more iterations cost time and gain nothing
  if (getStatus1() == kStatusOptimal &&
      iter_ - it_->best_iter >= kMaxStallOptimal) {
    logger_.printInfo("The optimal point does not improve any more\n");
    stopAtBestIter(iter_);
    return true;
  }

  bool stagnation = iter_ > 0 ? checkStagnation() : false;

  // check for infeasibility
  bool mu_is_large =
      it_->best_mu > 0.0 ? it_->mu > it_->best_mu * kDivergeTol : false;
  bool pobj_is_very_large =
      it_->pobj <
      -std::max(std::abs(it_->dobj) * kDivergeTol * kDivergeTol, 1.0);
  bool dobj_is_very_large =
      it_->dobj >
      std::max(std::abs(it_->pobj) * kDivergeTol * kDivergeTol, 1.0);
  bool clearly_infeasible =
      iter_ > 5 && (pobj_is_very_large || dobj_is_very_large);

  if (stagnation || mu_is_large || clearly_infeasible) {
    // An objective that diverges along a ray is evidence that the other
    // problem is infeasible. Along a ray the residuals of its own side stay
    // tiny next to the iterate, so an objective that diverges because a bad
    // step blew them up is no evidence.
    const double norm_x = infNorm(it_->x);
    const bool primal_is_feasible =
        it_->pinf <=
        std::max(options_.feasibility_tol, kRayResidualTol * norm_x);
    const double norm_yz =
        std::max(infNorm(it_->y), std::max(infNorm(it_->zl), infNorm(it_->zu)));
    const bool dual_is_feasible =
        it_->dinf <=
        std::max(options_.feasibility_tol, kRayResidualTol * norm_yz);
    bool pobj_is_larger =
        primal_is_feasible &&
        it_->pobj < -std::max(std::abs(it_->dobj) * kDivergeTol, 1.0);
    bool dobj_is_larger =
        it_->dobj > std::max(std::abs(it_->pobj) * kDivergeTol, 1.0);
    // A diverging dual objective proves nothing on its own: a broken step can
    // blow the whole dual iterate up so far that even its residuals look
    // small next to it. For an LP, claim infeasibility only when the
    // multipliers prove it; a QP has no such certificate yet.
    if (dobj_is_larger)
      dobj_is_larger =
          model_.qp() ? dual_is_feasible : certifyPrimalInfeasible();

    if (pobj_is_larger) {
      // problem is likely to be primal unbounded, i.e. dual infeasible
      logger_.print("=== Dual infeasible\n");
      setStatus(kStatusDualInfeasible);
      terminate = true;
    } else if (dobj_is_larger) {
      // problem is likely to be dual unbounded, i.e. primal infeasible
      logger_.print("=== Primal infeasible\n");
      setStatus(kStatusPrimalInfeasible);
      terminate = true;
    } else if (stagnation) {
      if (switchToMultifrontal()) {
        logger_.printInfo("Switching to FactorHighs because of no progress\n");
        resetToBestIter(iter_);
      } else if (switchToAugmented()) {
        logger_.printInfo(
            "Switching to the augmented system because of no progress\n");
        resetToBestIter(iter_);
      } else if (certifyPrimalInfeasible()) {
        logger_.print("=== Primal infeasible\n");
        setStatus(kStatusPrimalInfeasible);
        terminate = true;
      } else if (it_->only_direction_stagnated_ && !mu_is_large &&
                 !clearly_infeasible) {
        // Nothing is left to switch to, and only the direction looked tiny,
        // next to one that blew up: the step taken is fine, so go on from
        // here rather than fall back to an earlier iterate
        logger_.printInfo("Continuing: the step taken is not stagnating\n");
      } else {
        stopAtBestIter(iter_);
        terminate = getStatus1() != kStatusNoProgress || !restartOnAugmented();
      }
    }
  }

  return terminate;
}

shouldTerminate Solver::checkTermination() {
  bool feasible = it_->pinf < options_.feasibility_tol &&
                  it_->dinf < options_.feasibility_tol;
  bool optimal = it_->pdgap < options_.optimality_tol;

  bool terminate = false;

  if (feasible && optimal) {
    if (crossoverIsOn()) {
      if (getStatus1() != kStatusOptimal) {
        logger_.print("=== Primal-dual feasible point found\n");
        setStatus1(kStatusOptimal);
      }
      bool ready_for_crossover =
          it_->infeasAfterDropping() < options_.crossover_tol;
      if (ready_for_crossover) {
        logger_.print("=== Ready for crossover\n");
        terminate = true;
      }

    } else {
      terminate = model_.qp() ? true : checkTerminationKkt();
      if (terminate) {
        logger_.print("=== Primal-dual feasible point found\n");
        setStatus1(kStatusOptimal);
      }
    }
  }

  return terminate;
}

isSuccess Solver::certifyPrimalInfeasible() const {
  // Check the row multipliers y of the iterate as a Farkas certificate
  const HighsLp* lp = model_.lpOrig();
  if (!lp || model_.qp()) return false;

  HighsSolution solution;
  getHipoNonVertexSolution(Hoptions_, *lp, model_.n_orig(), model_.m_orig(),
                           model_.rhsOrig(), model_.constraintsOrig(), *this,
                           HighsModelStatus::kUnknown, solution);
  if (!solution.dual_valid) return false;
  if (!farkasCertifies(*lp, solution.row_dual, options_.feasibility_tol))
    return false;
  logger_.printInfo("Row multipliers certify primal infeasibility\n");
  return true;
}

isSuccess Solver::solveAuxiliary(const HighsLp& lp, HighsSolution& solution) {
  // An LP that answers a question about this one, solved by HiPO without
  // crossover. Only an optimal solution is returned
  HighsOptions options = Hoptions_;
  options.run_crossover = kHighsOffString;
  options.output_flag = logger_.debug(2);
  Solver solver;
  solver.solving_auxiliary_ = true;
  solver.setOptions(options);
  if (control_.timer()) solver.setTimer(*control_.timer());
  if (control_.callback()) solver.setCallback(*control_.callback());
  if (solver.load(lp, HighsHessian{})) return false;
  solver.solve();
  info_.ipm_iter += solver.getInfo().ipm_iter;
  if (solver.getInfo().status != kStatusOptimal) return false;
  getHipoNonVertexSolution(options, lp, solver.model_.n_orig(),
                           solver.model_.m_orig(), solver.model_.rhsOrig(),
                           solver.model_.constraintsOrig(), solver,
                           HighsModelStatus::kOptimal, solution);
  return solution.value_valid;
}

isSuccess Solver::certifyDualInfeasible() {
  // A ray is a direction d with c^T d < 0 along which every point keeps
  // every bound the LP has, so a feasible LP is unbounded along it, and in
  // any case has no dual feasible point. Directions that keep the bounds form
  // a cone; minimise c^T d over it within the box |d_j| <= 1. The optimum is
  // 0 unless the LP has a ray.
  const HighsLp* lp = model_.lpOrig();
  if (!lp || model_.qp() || solving_auxiliary_) return false;

  HighsLp ray;
  ray.num_col_ = lp->num_col_;
  ray.num_row_ = lp->num_row_;
  ray.sense_ = lp->sense_;
  ray.col_cost_ = lp->col_cost_;
  ray.a_matrix_ = lp->a_matrix_;
  ray.col_lower_.resize(ray.num_col_);
  ray.col_upper_.resize(ray.num_col_);
  for (Int j = 0; j < ray.num_col_; ++j) {
    ray.col_lower_[j] = std::isfinite(lp->col_lower_[j]) ? 0.0 : -1.0;
    ray.col_upper_[j] = std::isfinite(lp->col_upper_[j]) ? 0.0 : 1.0;
  }
  ray.row_lower_.resize(ray.num_row_);
  ray.row_upper_.resize(ray.num_row_);
  for (Int i = 0; i < ray.num_row_; ++i) {
    ray.row_lower_[i] = std::isfinite(lp->row_lower_[i]) ? 0.0 : -kHighsInf;
    ray.row_upper_[i] = std::isfinite(lp->row_upper_[i]) ? 0.0 : kHighsInf;
  }

  logger_.printInfo("Looking for a ray\n");
  HighsSolution solution;
  if (!solveAuxiliary(ray, solution)) return false;

  // Check the direction itself: within the cone, and a decrease of the
  // objective clearly above the tolerance
  const double tol = options_.feasibility_tol;
  double decrease = 0.0, norm_c = 1.0;
  for (Int j = 0; j < ray.num_col_; ++j) {
    decrease -= static_cast<double>(ray.sense_) * ray.col_cost_[j] *
                solution.col_value[j];
    norm_c = std::max(norm_c, std::abs(ray.col_cost_[j]));
  }
  if (maxScaledViolation(ray, solution.col_value) > tol ||
      decrease <= tol * norm_c)
    return false;
  logger_.printInfo("A ray decreases the objective by %g\n", decrease);
  return true;
}

isSuccess Solver::certifyPrimalInfeasibleElastic() {
  // The elastic LP lets each side of a row be violated at a cost of 1 a unit:
  //   min sum_i (p_i + n_i)  s.t.  L <= Ax + p - n <= U,  l <= x <= u,
  // with p, n >= 0. It is feasible and bounded, and at its optimum the row
  // multipliers are a Farkas certificate of this LP when the least violation
  // is positive. The certificate is checked on this LP.
  const HighsLp* lp = model_.lpOrig();
  if (!lp || model_.qp() || solving_auxiliary_) return false;

  HighsLp elastic;
  elastic.num_row_ = lp->num_row_;
  elastic.row_lower_ = lp->row_lower_;
  elastic.row_upper_ = lp->row_upper_;
  elastic.col_cost_.assign(lp->num_col_, 0.0);
  elastic.col_lower_ = lp->col_lower_;
  elastic.col_upper_ = lp->col_upper_;
  elastic.a_matrix_ = lp->a_matrix_;
  elastic.a_matrix_.ensureColwise();
  HighsSparseMatrix& A = elastic.a_matrix_;
  for (Int i = 0; i < lp->num_row_; ++i) {
    for (const bool lower : {true, false}) {
      const double side = lower ? lp->row_lower_[i] : lp->row_upper_[i];
      if (!std::isfinite(side)) continue;
      // p raises the activity toward the lower side, n lowers it toward the
      // upper side. An equality row has both
      A.index_.push_back(i);
      A.value_.push_back(lower ? 1.0 : -1.0);
      A.start_.push_back(static_cast<Int>(A.index_.size()));
      elastic.col_cost_.push_back(1.0);
      elastic.col_lower_.push_back(0.0);
      elastic.col_upper_.push_back(kHighsInf);
    }
  }
  elastic.num_col_ = static_cast<Int>(elastic.col_cost_.size());
  A.num_col_ = elastic.num_col_;

  logger_.printInfo("Looking for the least violation of the rows\n");
  HighsSolution solution;
  if (!solveAuxiliary(elastic, solution) || !solution.dual_valid) return false;
  if (!farkasCertifies(*lp, solution.row_dual, options_.feasibility_tol))
    return false;
  logger_.printInfo("Its row multipliers certify primal infeasibility\n");
  return true;
}

isSuccess Solver::checkTerminationKkt(bool strict) {
  if (model_.qp()) {
    // Not yet implemented for QP
    logger_.printInfo("kktCheck skipped for QP\n");
    return false;

  } else {
    // LP check
    logger_.printInfo("Solution may be optimal, perform kktCheck\n");
    HighsModelStatus model_status = HighsModelStatus::kOptimal;
    HighsInfo highs_info;
    HighsSolution highs_solution;

    // Allow kktCheck to print only in debug mode (this is a copy of highs
    // options, not the original)
    Hoptions_.output_flag = logger_.debug(2);

    if (!model_.lpOrig()) return false;

    getHipoNonVertexSolution(Hoptions_, *model_.lpOrig(), model_.n_orig(),
                             model_.m_orig(), model_.rhsOrig(),
                             model_.constraintsOrig(), *this, model_status,
                             highs_solution);

    lpNoBasisKktCheck(model_status, highs_info, *model_.lpOrig(),
                      highs_solution, Hoptions_, "During HiPO solve");

    // kktCheck keeps "optimal" for violations up to 100 times the tolerances.
    // A strict check allows none.
    const double optimality_tolerance =
        Hoptions_.kkt_tolerance != kDefaultKktTolerance
            ? Hoptions_.kkt_tolerance
            : Hoptions_.optimality_tolerance;
    const bool within_tolerances =
        highs_info.num_relative_primal_infeasibilities == 0 &&
        highs_info.num_relative_dual_infeasibilities == 0 &&
        highs_info.num_relative_primal_residual_errors == 0 &&
        highs_info.num_relative_dual_residual_errors == 0 &&
        highs_info.primal_dual_objective_error <= optimality_tolerance;

    // kktCheck divides the residual of a row by the largest active bound of
    // the whole LP, so a row with small bounds can be violated by far more
    // than the tolerance. Hold every row to its own size as well.
    const double feasibility_tolerance =
        Hoptions_.kkt_tolerance != kDefaultKktTolerance
            ? Hoptions_.kkt_tolerance
            : Hoptions_.primal_feasibility_tolerance;
    const bool rows_feasible =
        maxScaledViolation(*model_.lpOrig(), highs_solution.col_value) <=
        feasibility_tolerance;

    if (model_status == HighsModelStatus::kOptimal && rows_feasible &&
        (!strict || within_tolerances)) {
      logger_.printInfo("Check successful\n");
      return true;
    } else
      logger_.printInfo("Check failed\n");
  }

  return false;
}

shouldTerminate Solver::checkInterrupt() {
  bool terminate = false;
  Int status = control_.interruptCheck(iter_);
  if (status) {
    setStatus((Status)status);
    terminate = true;
  }
  return terminate;
}

void Solver::stopAtBestIter(Int iter) {
  if (getStatus1() == kStatusOptimal) {
    assert(crossoverIsOn());
    setStatus2(kStatusNoProgress);
    resetToBestIter(iter);
    stopped_at_optimal_ = true;
  } else {
    // The last steps may have made the iterate worse, so judge and return
    // the best one. HiPO did not converge to it, so accept it only within
    // the tolerances, and otherwise leave it to IPX.
    resetToBestIter(iter);
    if (checkTerminationKkt(true)) {
      logger_.printw(
          "HiPO stopped early but HiGHS considers the solution acceptable\n");
      logger_.print("=== Primal-dual feasible point found\n");
      setStatus1(kStatusOptimal);
    } else {
      setStatus1(kStatusNoProgress);
    }
  }
}

void Solver::resetToBestIter(Int iter, bool print) {
  bool did_reset = it_->resetBest(iter);
  if (did_reset && print) printOutput(true);
}

isFailure Solver::initialiseLinearSolver() {
  LS_.reset(new FactorHighsSolver(*kkt_, options_, model_, regul_, info_,
                                  it_->data, logger_, control_));
  if (!LS_) {
    info_.error = kErrorFailedAllocation;
    return true;
  }
  info_.error = LS_->setup();
  if (info_.error) return true;

  LS_->clear();

  // Use uplooking factorisation instead of multifrontal if
  // - very few operations needed or
  // - very few nz per column in L or
  // - multifrontal is dominated by assembly operations
  const bool should_switch_to_uplooking =
      LS_->flops() < kUplookFlopsThresh ||
      LS_->nz() < kUplookNzPerColLower * kkt_->n() ||
      LS_->flops() < kUplookSpopsRatioLower * LS_->spops() ||
      (LS_->nz() < kUplookNzPerColUpper * kkt_->n() &&
       LS_->flops() < kUplookSpopsRatioUpper * LS_->spops());

  bool do_switch;
  if (options_.factor == kHipoFactorMultifrontal)
    do_switch = false;
  else if (options_.factor == kHipoFactorUplooking)
    do_switch = true;
  else
    do_switch = should_switch_to_uplooking;

  // Up-looking may later switch to multifrontal, so check for that too
  LS_->checkMemory();

  if (do_switch) {
    LS_.reset(
        new UpLookingSolver(*kkt_, info_, it_->data, regul_, model_, control_));
    if (!LS_) {
      info_.error = kErrorFailedAllocation;
      return true;
    }
    LS_->setup();
    LS_->clear();
  }

  return false;
}

isSuccess Solver::switchToMultifrontal() {
  bool switch_successful = false;

  if (LS_->type() == kUpLookingType && options_.factor == kHighsChooseString) {
    LS_.reset(new FactorHighsSolver(*kkt_, options_, model_, regul_, info_,
                                    it_->data, logger_, control_));
    if (!LS_) {
      info_.error = kErrorFailedAllocation;
    } else {
      LS_->clear();
      it_->resetStagnation();
      info_.error = kOk;
      switch_successful = true;
    }
  }

  return switch_successful;
}

isSuccess Solver::switchToAugmented() {
  // The normal equations square the conditioning of the Newton system, and
  // near the optimum of some LPs no factorisation of them gives a usable
  // direction, so HiPO stops short of the tolerances. The augmented system
  // is better conditioned, so continue on it once FactorHighs has failed on
  // the normal equations too. HiPO switches only once, and only without
  // crossover: with it, HiGHS cleans up the point with simplex, which
  // concludes, and the switch would only cost time.
  if (crossoverIsOn() || kkt_->nla() != kHipoNormalEqString ||
      LS_->type() == kUpLookingType || model_.nonSeparableQp())
    return false;

  std::unique_ptr<KktMatrix> kkt_ne = std::move(kkt_);
  std::unique_ptr<LinearSolver> LS_ne = std::move(LS_);
  const std::string nla = options_.nla;
  options_.nla = kHipoAugmentedString;
  kkt_.reset(new KktMatrix(model_, regul_, info_, logger_, options_));
  LS_.reset(new FactorHighsSolver(*kkt_, options_, model_, regul_, info_,
                                  it_->data, logger_, control_));
  if (LS_->setup()) {
    // Keep the normal equations if the augmented system can't be analysed
    LS_ = std::move(LS_ne);
    kkt_ = std::move(kkt_ne);
    options_.nla = nla;
    info_.error = kOk;
    return false;
  }
  LS_->clear();
  it_->resetStagnation();
  info_.error = kOk;
  augmented_from_violation_ = it_->best_violation;
  return true;
}

isSuccess Solver::restartOnAugmented() {
  // The augmented system continues from the best iterate of the normal
  // equations, which they may have spoilt before they failed. On an LP whose
  // optimal duals are unbounded, such as one with redundant equality rows,
  // a bad direction can push the duals far along that set, where no
  // factorisation gives a usable direction. If the augmented system stalls
  // without improving on the iterate it was given, and that iterate is not
  // acceptable, start it once more from a new starting point of its own. The
  // best iterate is kept, so stopping later still returns the best seen. An
  // iterate that improves on the one it was given only by rounding is no
  // improvement: the augmented system has to at least halve its violation
  if (augmented_from_violation_ < 0 || restarted_on_augmented_ ||
      it_->best_violation <= 0.5 * augmented_from_violation_)
    return false;
  restarted_on_augmented_ = true;
  logger_.printInfo(
      "Restarting on the augmented system from a new starting point\n");

  LS_->clear();
  if (startingPoint()) return false;
  it_->best_mu = 0.0;
  it_->residual1234();
  it_->computeMu();
  it_->indicators();
  it_->resetStagnation();
  setStatus1(kStatusNotSet);
  printOutput(true);
  return true;
}

void Solver::printHeader() const {
  if (iter_ % 20 == 0) {
    logger_.print(
        " iter       primal obj         dual obj       pinf       dinf       "
        "gap");
    if (!options_.timeless_log) logger_.print("    time");
    if (logger_.debug(1)) {
      logger_.print(
          "     alpha p/d   sigma af/co   cor  solv  fact    static reg p/d  "
          "  "
          " minT     maxT  (xj * zj / mu)_range_&_num   max_res");
    }
    logger_.print("\n");
  }
}

void Solver::printOutput(bool reset) const {
  printHeader();

  if (!reset) {
    logger_.print("%5d ", iter_);
  } else {
    logger_.print(" Resetting to iteration %d\n", it_->best_iter);
    logger_.print("%5d ", it_->best_iter);
  }

  logger_.print("%16.8e %16.8e %10.2e %10.2e %9.2e", it_->pobj, it_->dobj,
                it_->pinf, it_->dinf, it_->pdgap);
  if (!options_.timeless_log) logger_.print(" %7.1f", control_.elapsed());
  if (logger_.debug(1) && !reset) {
    const IpmIterData& data = it_->data.back();
    logger_.print(
        " %6.2f %6.2f %6.2f %6.2f %5d %5d %5c %8.1e %8.1e %8.1e %8.1e %8.1e "
        "%8.1e %4d %4d %9.1e",
        alpha_primal_, alpha_dual_, data.sigma_aff, data.sigma, data.correctors,
        data.num_solves,
        LinearSolverTypeToString((LinearSolverType)data.factorisation_used)
            .front(),
        regul_.primal, regul_.dual, data.min_theta, data.max_theta,
        data.min_prod, data.max_prod, data.num_small_prod, data.num_large_prod,
        data.omega);
  }
  logger_.print("\n");
}

void Solver::printInfo() const {
  std::stringstream log_stream;
  log_stream << "\nRunning HiPO\n";
  log_stream << textline("Threads:") << highs::parallel::num_threads() << '\n';
  logger_.print(log_stream.str().c_str());

  model_.print(logger_);
}

void Solver::printSummary() const {
  std::stringstream log_stream;

  log_stream << "\nSummary\n";
  if (!options_.timeless_log)
    log_stream << textline("HiPO runtime:")
               << fix(control_.elapsed() - start_time_, 0, 2) << "\n";

  log_stream << textline("Status:") << statusString(info_.status) << "\n";
  log_stream << textline("Status Crossover:")
             << statusString(IpxToHipoStatus(info_.ipx_info.status_crossover))
             << "\n";
  if (info_.error)
    log_stream << textline("Error:") << errorString((Error)info_.error) << "\n";

  log_stream << textline("HiPO iterations:") << integer(iter_) << "\n";
  if (info_.ipx_used)
    log_stream << textline("IPX iterations:") << integer(info_.ipx_info.iter)
               << "\n";

  if (logger_.debug(1)) {
    log_stream << textline("Correctors:") << integer(info_.correctors) << '\n';
    log_stream << textline("Factorisations:") << integer(info_.factor_number)
               << '\n';
    log_stream << textline("Solves:") << integer(info_.solve_number) << '\n';

    if (!options_.timeless_log) {
      log_stream << textline("Avg time per factorisation:")
                 << sci(info_.times[kFactoriseTime] / info_.factor_number, 0, 2)
                 << '\n';
      log_stream << textline("Avg time per solve:")
                 << sci(info_.times[kSolveTime] / info_.solve_number, 0, 2)
                 << '\n';
    }
  }
  logger_.print(log_stream.str().c_str());

  if (logger_.debug(1)) {
    logger_.print("\nTime profile\n");

    logger_.print(" Initialise           %.2f\n", info_.times[kInitialiseTime]);
    logger_.print(" Prepare iter         %.2f\n", info_.times[kPrepareTime]);
    logger_.print(" Predictor            %.2f\n", info_.times[kPredictorTime]);
    logger_.print(" Correctors           %.2f\n", info_.times[kCorrectorsTime]);
    logger_.print(" Step                 %.2f\n", info_.times[kStepTime]);
    logger_.print("\n");

    logger_.print(" 2x2 system           %.2f\n", info_.times[kSolve2x2Time]);
    logger_.print(" Recover direction    %.2f\n", info_.times[kRecoverTime]);
    logger_.print(" Residuals            %.2f\n", info_.times[kResidualsTime]);
    logger_.print("\n");

    logger_.print(" Structure NE         %.2f\n",
                  info_.times[kMatrixStructureTime_NE]);
    logger_.print(" Structure AS         %.2f\n",
                  info_.times[kMatrixStructureTime_AS]);
    logger_.print(" Matrix values        %.2f\n",
                  info_.times[kMatrixValuesTime]);

    logger_.print(" Analyse NE           %.2f\n", info_.times[kAnalyseTime_NE]);
    logger_.print(" Analyse AS           %.2f\n", info_.times[kAnalyseTime_AS]);

    logger_.print(" Factorise            %.2f\n", info_.times[kFactoriseTime]);

    logger_.print(" Solve                %.2f\n", info_.times[kSolveTime]);
    logger_.print(" Residual             %.2f\n",
                  info_.times[kRefinementResTime]);
    logger_.print(" Insert/split         %.2f\n",
                  info_.times[kInsertSplitTime]);
    logger_.print("\n");
  }

  logger_.print("\n");
}

void Solver::getOriginalDims(Int& num_row, Int& num_col) const {
  num_row = model_.m_orig();
  num_col = model_.n_orig();
}
const Info& Solver::getInfo() const { return info_; }
void Solver::getInteriorSolution(
    std::vector<double>& x, std::vector<double>& xl, std::vector<double>& xu,
    std::vector<double>& slack, std::vector<double>& y, std::vector<double>& zl,
    std::vector<double>& zu) const {
  // prepare and return solution with internal format

  if (!info_.ipx_used) {
    model_.postprocess(x, xl, xu, slack, y, zl, zu, *it_);
  } else {
    ipx_lps_.GetInteriorSolution(x.data(), xl.data(), xu.data(), slack.data(),
                                 y.data(), zl.data(), zu.data());
  }
}

Int Solver::getBasicSolution(std::vector<double>& x, std::vector<double>& slack,
                             std::vector<double>& y, std::vector<double>& z,
                             Int* cbasis, Int* vbasis) const {
  return ipx_lps_.GetBasicSolution(x.data(), slack.data(), y.data(), z.data(),
                                   cbasis, vbasis);
}

void Solver::chooseNumberOfCorrectors() {
  if (kMaxCorrectors > 0) {
    // Compute estimate of effort to factorise and solve

    // Effort to factorise depends on the number of flops
    double fact_effort = LS_->flops() + 100 * LS_->spops();

    // Effort to solve depends on the number of nonzeros of L multiplied by 2,
    // because there are two sweeps through L (forward and backward).
    double solv_effort = 2.0 * LS_->nz();

    // The factorise phase uses BLAS-3 and can be parallelised, the solve
    // phase uses BLAS-2 and cannot be parallelised. To account for this, the
    // factorisation effort is multiplied by a coefficient < 1, estimated
    // empirically.
    double alpha = 1.0 / 112.0;

    double ratio = alpha * fact_effort / solv_effort;
    if (std::isnan(ratio)) ratio = 0;

    // At each ipm iteration, there are up to (1+k) directions computed, where
    // k is the number of correctors. Each direction requires up (1+f) solves,
    // where f is the number of refinement steps. So, up to (1+k)(1+f) solves
    // are performed per iteration. However, not all refinement steps are used
    // all the time, so use f/2.
    // Therefore, we want (1+k)(1+f/2) < ratio.

    double thresh = ratio / (1.0 + kRefineMaxIter / 2.0) - 1;

    info_.correctors = std::floor(thresh);
    info_.correctors = std::max(info_.correctors, (Int)1);
    info_.correctors = std::min(info_.correctors, kMaxCorrectors);

  } else {
    info_.correctors = -kMaxCorrectors;
  }
}

bool Solver::solved() const { return info_.status >= kStatusTypeSolved; }
bool Solver::stopped() const {
  return info_.status > kStatusTypeStopped && info_.status < kStatusTypeFailed;
}
bool Solver::failed() const {
  return info_.status > kStatusTypeFailed && info_.status < kStatusTypeSolved;
}
bool Solver::statusAllowsCrossover() const {
  return getStatus1() == kStatusOptimal;
}
bool Solver::statusNeedsRefinement() const {
  return getStatus1() == kStatusNoProgress;
}
bool Solver::refinementIsOn() const {
  return options_.refine_with_ipx && !model_.qp();
}
bool Solver::crossoverIsOn() const {
  return options_.crossover == kHighsOnString && !model_.qp();
}

bool Solver::errorOrInterrupt() const {
  return getStatus() == kStatusTimeLimit ||
         getStatus() == kStatusUserInterrupt || info_.error;
}

// status1 should only be set if status2 is empty.
// status2 should only be set if status1 is optimal or imprecise.
// final status should consider status2 if non empty, or status 1 otherwise.

void Solver::setStatus1(Status status) {
  assert(getStatus2() == kStatusNotSet);
  status_phase1 = status;
}
void Solver::setStatus2(Status status) {
  assert(getStatus1() == kStatusOptimal || getStatus1() == kStatusImprecise);
  status_phase2 = status;
}
void Solver::setStatus(Status status) {
  if (getStatus1() == kStatusNotSet)
    setStatus1(status);
  else
    setStatus2(status);
}

Status Solver::getStatus1() const { return status_phase1; }
Status Solver::getStatus2() const { return status_phase2; }
Status Solver::getStatus() const {
  if (getStatus2() != kStatusNotSet)
    return getStatus2();
  else
    return getStatus1();
}

void Solver::finaliseStatus() {
  info_.status = getStatus();
  if (info_.error) {
    // The time limit stops analyse and factorise by making them fail, so
    // report such a failure after the time limit as the time limit. Other
    // errors, such as NaN or failed allocation, stay errors
    const bool stoppable =
        info_.error == kErrorAnalyse || info_.error == kErrorFactorise;
    if (stoppable && control_.timeLimitReached()) {
      info_.error = kOk;
      info_.status = kStatusTimeLimit;
    } else {
      info_.status = kStatusError;
    }
  }
  if (info_.status == kStatusNotSet) info_.status = kStatusMaxIter;
}

}  // namespace hipo

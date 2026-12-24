// Only on Linux does the operator new of this program also replace that of a
// shared HiGHS library
#ifdef __linux__
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <new>
#include <stdexcept>
#include <thread>

#include "HCheckConfig.h"
#include "Highs.h"
#include "SpecialLps.h"
#include "catch.hpp"
#include "mip/HighsMipSolverData.h"
#include "parallel/HighsParallel.h"

const bool dev_run = false;

// Lets the next allocation on a thread other than the main one fail
static std::atomic<bool> fail_on_helper_thread{false};
static const std::thread::id main_thread = std::this_thread::get_id();

// Lets the allocation on the main thread after this many others fail, unless
// it's negative, and then all later ones too if the failure lasts
static HighsInt num_allocation_before_failure = -1;
static bool failure_lasts = false;
static bool allocation_failed = false;

void* operator new(std::size_t size) {
  if (num_allocation_before_failure >= 0 &&
      std::this_thread::get_id() == main_thread) {
    if (num_allocation_before_failure == 0) {
      allocation_failed = true;
      if (!failure_lasts) num_allocation_before_failure = -1;
      throw std::bad_alloc();
    }
    num_allocation_before_failure--;
  }
  if (fail_on_helper_thread.load(std::memory_order_relaxed) &&
      std::this_thread::get_id() != main_thread &&
      fail_on_helper_thread.exchange(false))
    throw std::bad_alloc();
  void* memory = std::malloc(size ? size : 1);
  if (!memory) throw std::bad_alloc();
  return memory;
}

void operator delete(void* memory) noexcept { std::free(memory); }

void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

// Knapsack rows that half of the weight fits into, and costs close to the
// weights, so that the search has hundreds of nodes
static HighsLp knapsackMip() {
  HighsLp lp;
  lp.num_col_ = 30;
  lp.num_row_ = 5;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, 1);
  lp.integrality_.assign(lp.num_col_, HighsVarType::kInteger);
  lp.row_lower_.assign(lp.num_row_, -kHighsInf);
  lp.row_upper_.assign(lp.num_row_, 0);
  lp.a_matrix_.start_ = {0};
  for (HighsInt col = 0; col < lp.num_col_; ++col) {
    HighsInt sum = 0;
    for (HighsInt row = 0; row < lp.num_row_; ++row) {
      const HighsInt weight =
          100 + (31 * col * col + 197 * row * col + 53 * row) % 401;
      lp.a_matrix_.index_.push_back(row);
      lp.a_matrix_.value_.push_back(weight);
      lp.row_upper_[row] += weight / 2;
      sum += weight;
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    lp.col_cost_.push_back(sum / 5 + (71 * col) % 97);
  }
  return lp;
}

TEST_CASE("mip-parallel-search-out-of-memory", "[highs_test_mip_solver]") {
  // An earlier test may have left a scheduler with another number of threads
  Highs::resetThreadScheduler(true);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("threads", 4);
  h.setOptionValue("mip_rel_gap", 0);
  REQUIRE(h.passModel(knapsackMip()) == HighsStatus::kOk);
  // This callback comes between the rounds of the parallel search
  bool in_search = false;
  h.setCallback([&](int, const std::string&, const HighsCallbackOutput* out,
                    HighsCallbackInput*, void*) {
    if (in_search || out->mip_node_count < 20) return;
    in_search = true;
    fail_on_helper_thread = true;
  });
  h.startCallback(kCallbackMipInterrupt);

  REQUIRE(h.run() == HighsStatus::kError);
  REQUIRE(in_search);
  REQUIRE(!fail_on_helper_thread);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kMemoryLimit);

  // The workers are left in a state that allows another solve
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.resetGlobalScheduler(true);
}

TEST_CASE("mip-strong-branching-out-of-memory", "[highs_test_mip_solver]") {
  // A destructor restores the LP solution after strong branching, and also when
  // an exception leaves strong branching. That allocates, and without memory it
  // must not end the process
  failure_lasts = true;
  Highs::resetThreadScheduler(true);
  for (HighsInt num_allocation = 0; num_allocation < 6000;
       num_allocation += 499) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("threads", 1);
    h.setOptionValue("mip_rel_gap", 0);
    REQUIRE(h.passModel(knapsackMip()) == HighsStatus::kOk);
    bool in_search = false;
    h.setCallback([&](int, const std::string&, const HighsCallbackOutput* out,
                      HighsCallbackInput*, void*) {
      if (in_search || out->mip_node_count < 20) return;
      in_search = true;
      num_allocation_before_failure = num_allocation;
    });
    h.startCallback(kCallbackMipInterrupt);
    allocation_failed = false;
    try {
      h.run();
    } catch (const std::bad_alloc&) {
      // Highs::run() doesn't catch every exception
    }
    num_allocation_before_failure = -1;
    REQUIRE(allocation_failed);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 5375) < 1e-6);
  }
  Highs::resetThreadScheduler(true);
}

// Runs a task on this thread while an exception passes: a helper takes a task,
// spawns the given one and leaves it to this thread, which waits for the helper
struct StolenWhileUnwinding {
  const std::function<void()>& task;
  ~StolenWhileUnwinding() {
    std::atomic<bool> started{false};
    std::atomic<bool> done{false};
    highs::parallel::TaskGroup tg;
    tg.spawn([&]() {
      highs::parallel::TaskGroup inner;
      inner.spawn([&]() {
        task();
        done = true;
      });
      started = true;
      while (!done) HighsSpinMutex::yieldProcessor();
      inner.taskWait();
    });
    while (!started) HighsSpinMutex::yieldProcessor();
    tg.taskWait();
  }
};

TEST_CASE("mip-strong-branching-restore-fails", "[highs_test_mip_solver]") {
  // min -2 x - 3 y,  3 x + 2 y <= 5,  x + 4 y <= 6,  x, y in {0, 1, 2}
  // The LP has x = 0.8 and the objective -5.5. If it can't be restored after
  // strong branching, then who called it must get to know. A thread can take a
  // task while an exception of its own passes, and that must not hide it
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {-2, -3};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {2, 2};
  lp.row_lower_.assign(2, -kHighsInf);
  lp.row_upper_ = {5, 6};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {3, 1, 2, 4};
  lp.integrality_.assign(2, HighsVarType::kInteger);
  Highs::resetThreadScheduler(true);
  highs::parallel::initialize_scheduler(2);
  failure_lasts = false;
  for (const bool kernel : {false, true}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("mip_node_lp_kernel", kernel);
    highs.passModel(lp);
    HighsCallback callback(&highs);
    const HighsOptions& options = highs.getOptions();
    HighsSolution solution;
    HighsMipSolver mipsolver(callback, options, lp, solution);
    HighsProfiling profiling;
    profiling.multi_threaded = false;
    profiling.initialize(mipsolver.timer_, true);
    mipsolver.setProfiling(&profiling);
    mipsolver.mipdata_ =
        std::unique_ptr<HighsMipSolverData>(new HighsMipSolverData(mipsolver));
    HighsMipSolverData& mipdata = *mipsolver.mipdata_;
    mipdata.feastol = 1e-6;
    mipdata.epsilon = 1e-9;
    mipdata.rowintegral.assign(lp.num_row_, false);
    mipdata.setupDomainPropagation();
    mipdata.integral_cols = {0, 1};
    HighsLpRelaxation& relaxation = mipdata.getLp();
    relaxation.setProfiling(&profiling);
    relaxation.loadModel();
    relaxation.run();

    bool on_main_thread = false;
    bool restore_reported = false;
    auto branch = [&](const bool fail) {
      on_main_thread = std::this_thread::get_id() == main_thread;
      HighsDomain localdom = mipdata.getDomain();
      {
        HighsLpRelaxation::Playground playground = relaxation.playground();
        localdom.changeBound(HighsBoundType::kUpper, 0, 0.0);
        playground.solveLp(localdom);
        localdom.backtrack();
        relaxation.flushDomain(localdom);
        allocation_failed = false;
        if (fail) num_allocation_before_failure = 0;
      }
      num_allocation_before_failure = -1;
      try {
        relaxation.rethrowRestoreException();
      } catch (const std::bad_alloc&) {
        restore_reported = true;
      }
    };
    branch(false);
    REQUIRE(!restore_reported);
    REQUIRE(std::fabs(relaxation.getSolution().col_value[0] - 0.8) < 1e-9);

    const std::function<void()> task = [&]() { branch(true); };
    try {
      StolenWhileUnwinding stolen{task};
      throw std::runtime_error("passes");
    } catch (const std::runtime_error&) {
    }
    REQUIRE(on_main_thread);
    REQUIRE(allocation_failed);
    REQUIRE(restore_reported);
    // It is reported once
    relaxation.rethrowRestoreException();
  }
  Highs::resetThreadScheduler(true);
}

// Lets each allocation of a call, by default to solve an LP, fail in turn: on
// its own, and with all later ones of the call. Wherever it does, the LP must
// be as it was, and the next solve must be right
static void failEachAllocation(
    const HighsLp& lp, const HighsInt dualize, const bool scaled,
    const HighsModelStatus require_model_status, const double optimal_objective,
    const std::function<void(Highs&)>& call = [](Highs& h) { h.run(); }) {
  for (const bool lasts : {false, true}) {
    failure_lasts = lasts;
    allocation_failed = true;
    for (HighsInt num_allocation = 0; allocation_failed; num_allocation++) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("presolve", kHighsOffString);
      h.setOptionValue("simplex_dualize_strategy", dualize);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      const HighsLp original_lp = h.getLp();
      allocation_failed = false;
      num_allocation_before_failure = num_allocation;
      try {
        call(h);
      } catch (const std::bad_alloc&) {
        // Highs::run() doesn't catch every exception
      }
      num_allocation_before_failure = -1;
      REQUIRE(h.getLp().equalButForScalingAndNames(original_lp));
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == require_model_status);
      if (require_model_status == HighsModelStatus::kOptimal)
        REQUIRE(std::fabs(h.getInfo().objective_function_value -
                          optimal_objective) < 1e-6);
      REQUIRE(h.getLp().scale_.has_scaling == scaled);
    }
  }
}

TEST_CASE("lp-simplex-out-of-memory", "[highs_lp_solver]") {
  SpecialLps special_lps;
  HighsLp lp;
  HighsModelStatus model_status;
  double optimal_objective;
  special_lps.blendingLp(lp, model_status, optimal_objective);
  for (const HighsInt dualize : {kHighsOptionOff, kHighsOptionOn})
    failEachAllocation(lp, dualize, false, model_status, optimal_objective);
  // Spread the matrix values, so that the LP is scaled
  lp.a_matrix_.value_ = {0.3 * 1024, 0.7 / 1024, 0.5 * 1024, 0.5 / 1024};
  lp.row_upper_ = {120.0 * 1024, 210.0 / 1024};
  for (const HighsInt dualize : {kHighsOptionOff, kHighsOptionOn})
    failEachAllocation(lp, dualize, true, model_status, optimal_objective);
  // When a scaled LP is infeasible, the unscaled LP is moved again to check
  // the proof
  lp.row_lower_[0] = 110.0 * 1024;
  lp.row_upper_[1] = 100.0 / 1024;
  failEachAllocation(lp, kHighsOptionOff, true, HighsModelStatus::kInfeasible,
                     0);
  Highs::resetThreadScheduler(true);
}

TEST_CASE("lp-basis-out-of-memory", "[highs_lp_solver]") {
  SpecialLps special_lps;
  HighsLp lp;
  HighsModelStatus model_status;
  double optimal_objective;
  special_lps.blendingLp(lp, model_status, optimal_objective);
  // Both calls factorize the basis matrix. They have no catch, so the
  // exception leaves them
  auto call = [](Highs& h) {
    HighsBasis basis;
    basis.col_status.assign(h.getNumCol(), HighsBasisStatus::kBasic);
    basis.row_status.assign(h.getNumRow(), HighsBasisStatus::kUpper);
    h.setBasis(basis);
    std::vector<HighsInt> basic_variables(h.getNumRow());
    h.getBasicVariables(basic_variables.data());
  };
  failEachAllocation(lp, kHighsOptionOff, false, model_status,
                     optimal_objective, call);
  Highs::resetThreadScheduler(true);
}
#endif

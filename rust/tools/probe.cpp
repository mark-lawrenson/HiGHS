// The C++ side of diff.sh: solves one model with the oracle (C++ HiGHS at PORT_BASE)
// and prints what diff.sh compares, one key=value per line. src/probe.rs in rust/cli is
// the Rust side and prints the same keys the same way.
//   highs-probe <model> [option=value ...]
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>

#include "Highs.h"

static void real(const char* key, double value) {
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof bits);
  std::printf("%s=%.17g %016" PRIx64 "\n", key, value, bits);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: highs-probe <model> [option=value ...]\n");
    return 2;
  }
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", HighsInt{1});
  for (int i = 2; i < argc; i++) {
    const char* eq = std::strchr(argv[i], '=');
    if (!eq) return 2;
    const std::string name(argv[i], eq - argv[i]);
    if (highs.setOptionValue(name, std::string(eq + 1)) != HighsStatus::kOk) {
      std::printf("error=bad-option:%s\n", name.c_str());
      return 1;
    }
  }
  if (highs.readModel(argv[1]) == HighsStatus::kError) {
    std::printf("error=read-model\n");
    return 1;
  }
  const HighsStatus run_status = highs.run();
  const HighsInfo& info = highs.getInfo();
  std::printf("run_status=%d\n", int(run_status));
  std::printf("model_status=%s\n", highs.modelStatusToString(highs.getModelStatus()).c_str());
  std::printf("primal_solution_status=%d\n", int(info.primal_solution_status));
  real("objective", info.objective_function_value);
  real("mip_dual_bound", info.mip_dual_bound);
  // For a MIP, simplex_iteration_count is the MIP's total LP iterations (HighsSolve.cpp).
  std::printf("simplex_iterations=%d\n", int(info.simplex_iteration_count));
  std::printf("ipm_iterations=%d\n", int(info.ipm_iteration_count));
  std::printf("crossover_iterations=%d\n", int(info.crossover_iteration_count));
  std::printf("pdlp_iterations=%d\n", int(info.pdlp_iteration_count));
  std::printf("qp_iterations=%d\n", int(info.qp_iteration_count));
  std::printf("mip_nodes=%lld\n", (long long)info.mip_node_count);
  return 0;
}

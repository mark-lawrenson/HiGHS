// Prints status, iterations and objective bits of a simplex solve, no presolve, no scaling.
#include "Highs.h"
#include <cstdio>
#include <cstring>
#include <cstdint>
int main(int argc, char** argv) {
  Highs h;
  h.setOptionValue("output_flag", false);
  h.readModel(argv[1]);
  h.setOptionValue("presolve", "off");
  h.setOptionValue("solver", "simplex");
  h.setOptionValue("simplex_scale_strategy", 0);
  h.setOptionValue("less_infeasible_DSE_check", false);
  h.setOptionValue("solve_relaxation", true);
  h.run();
  double o = h.getInfo().objective_function_value;
  uint64_t b; memcpy(&b, &o, 8);
  uint64_t hc = 0, hd = 0;
  const HighsSolution& sol = h.getSolution();
  for (size_t i = 0; i < sol.col_value.size(); i++) { uint64_t x; memcpy(&x, &sol.col_value[i], 8); hc = hc * 1000003 ^ x; }
  for (size_t i = 0; i < sol.row_dual.size(); i++) { uint64_t x; memcpy(&x, &sol.row_dual[i], 8); hd = hd * 1000003 ^ x; }
  printf("col %016llx dual %016llx ", (unsigned long long)hc, (unsigned long long)hd);
  printf("%s iters %d obj %016llx\n", h.modelStatusToString(h.getModelStatus()).c_str(),
         (int)h.getInfo().simplex_iteration_count, (unsigned long long)b);
}

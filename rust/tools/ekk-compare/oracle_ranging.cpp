#include "Highs.h"
#include <cstdio>
#include <cstring>
#include <cstdint>
static uint64_t h(const HighsRangingRecord& r) {
  uint64_t x = 0, b;
  for (double v : r.value_) { memcpy(&b, &v, 8); x = x * 1000003 ^ b; }
  for (double v : r.objective_) { memcpy(&b, &v, 8); x = x * 1000003 ^ b; }
  for (HighsInt v : r.in_var_) x = x * 1000003 ^ (uint64_t)(int64_t)v;
  for (HighsInt v : r.ou_var_) x = x * 1000003 ^ (uint64_t)(int64_t)v;
  return x;
}
int main(int argc, char** argv) {
  Highs hh;
  hh.setOptionValue("output_flag", false);
  hh.readModel(argv[1]);
  hh.setOptionValue("presolve", "off");
  hh.setOptionValue("solver", "simplex");
  hh.setOptionValue("simplex_scale_strategy", 0);
  hh.setOptionValue("less_infeasible_DSE_check", false);
  hh.run();
  HighsRanging r;
  hh.getRanging(r);
  printf("%016llx %016llx %016llx %016llx %016llx %016llx\n",
    (unsigned long long)h(r.col_cost_up), (unsigned long long)h(r.col_cost_dn), (unsigned long long)h(r.col_bound_up),
    (unsigned long long)h(r.col_bound_dn), (unsigned long long)h(r.row_bound_up), (unsigned long long)h(r.row_bound_dn));
}

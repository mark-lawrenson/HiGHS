#include <assert.h>
#include <math.h>
#include <stddef.h>

#include "interfaces/highs_c_api.h"

int main(int argc, char** argv) {
  assert(argc == 2);
  void* highs = Highs_create();
  assert(highs);
  // The header and the library must agree on the width of HighsInt.
  assert((size_t)Highs_getSizeofHighsInt(highs) == sizeof(HighsInt));
  assert(Highs_setBoolOptionValue(highs, "output_flag", 0) == kHighsStatusOk);
  assert(Highs_setIntOptionValue(highs, "threads", 1) == kHighsStatusOk);
  assert(Highs_readModel(highs, argv[1]) == kHighsStatusOk);
  assert(Highs_getNumCol(highs) == 32);
  double x[32], row_value[27];
  x[31] = NAN;
  row_value[26] = NAN;
  assert(Highs_getSolution(highs, x, NULL, NULL, NULL) == kHighsStatusError);
  assert(Highs_run(highs) == kHighsStatusOk);
  assert(Highs_getModelStatus(highs) == kHighsModelStatusOptimal);
  double objective;
  assert(Highs_getDoubleInfoValue(highs, "objective_function_value", &objective) ==
         kHighsStatusOk);
  assert(fabs(objective - (-464.75314286)) < 1e-7);
  assert(Highs_getSolution(highs, x, NULL, row_value, NULL) == kHighsStatusOk);
  assert(isfinite(x[31]) && isfinite(row_value[26]));
  Highs_destroy(highs);
}

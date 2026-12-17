#!/usr/bin/env bash
# progress.sh: runs highs/tests/check and prints, per area of the ownership table in
# PORTING.md, the tests that pass out of the total (ignored tests count in the total).
# The last run's per-test results stay in target/progress.txt.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$here"

# Area of each test module: the tests each area ports first, in PORTING.md.
area_of() {
    case $1 in
        test_highs_c_double|test_highs_hash|test_highs_rb_tree|test_sort|test_h_set|test_highs_sparse_matrix|\
        test_sparse_graph_utils|test_highs_integers|test_highs_parallel) echo util ;;
        test_filereader|test_lp_file_format|test_options|test_info|test_io|test_highs_model|test_highs_hessian|\
        test_highs_version|test_logging|test_setup|test_throw|test_names|test_model_properties|test_lp_orientation) echo api ;;
        test_lp_validation|test_lp_modification|test_check_solution|test_run_data|test_user_scale|\
        test_multi_objective|test_callbacks|test_iis|test_solver_select) echo api-checks ;;
        test_factor|test_basis_solves) echo factor ;;
        test_ekk|test_basis|test_alien_basis|test_rays|test_ranging|test_special_lps|test_lp_solvers|test_dualize) echo simplex ;;
        test_presolve|test_presolve_rules|test_i_crash|test_symmetry) echo presolve ;;
        test_mip_solver|test_semi_variables|test_tsp_solver) echo mip-core ;;
        test_highs_g_fk_solve) echo mip-cuts ;;
        test_ipx|test_ipm|test_crossover) echo ipx ;;
        test_hipo|test_highs_external_deps) echo hipo ;;
        test_pdlp|test_hi_pdlp|test_qp_solver|test_qp_oracle) echo pdlp-qp ;;
        *) echo other ;;
    esac
}

out=target/progress.txt
mkdir -p target
# The final summary would print each failed test a second time.
cargo nextest run --release --test check --no-fail-fast --run-ignored all --color never --final-status-level none 2>&1 |
    grep -E '^ +(PASS|FAIL|SIGSEGV|SIGABRT|SIGKILL|SIGILL|SIGBUS|TIMEOUT|ABORT|LEAK)' |
    sed -E 's/^ +([A-Z]+) +\[[^]]*\] +(\([^)]*\) +)?[^ ]+ +([^ ]+).*/\1 \3/' | sort -k2 >"$out"
cargo nextest list --release --test check --run-ignored all --color never --message-format oneline 2>/dev/null |
    awk '{ print $NF }' | sort >target/progress-all.txt

join -1 1 -2 2 -a 1 -e MISSING -o 0,2.1 target/progress-all.txt "$out" | while read -r test result; do
    echo "$(area_of "${test%%::*}") $result"
done | awk '
    { total[$1]++; if ($2 == "PASS") pass[$1]++ }
    END { for (a in total) printf "%-12s %6d %6d\n", a, pass[a], total[a] }' | sort >target/progress-areas.txt
printf '%-12s %6s %6s\n' area pass total
cat target/progress-areas.txt
awk '{ p += $2; t += $3 } END { printf "%-12s %6d %6d\n", "all", p, t }' target/progress-areas.txt

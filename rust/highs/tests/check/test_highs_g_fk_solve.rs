//! Port of `check/TestHighsGFkSolve.cpp`.
use highs::mip::highs_g_fk_solve::{HighsGFkSolve, SolutionEntry};
use highs::util::highs_int::HighsInt;
use highs::util::highs_random::HighsRandom;

const dev_run: bool = false;

fn test_g_fk_solve<const K: u32>(
    avalue: &Vec<HighsInt>,
    aindex: &Vec<HighsInt>,
    astart: &Vec<HighsInt>,
    num_row: HighsInt,
) {
    let k = K as HighsInt;
    let mut gfk_solve = HighsGFkSolve::default();
    gfk_solve.from_csc::<K, 1, HighsInt>(avalue, aindex, astart, num_row);
    gfk_solve.set_rhs::<K, 1, HighsInt>(num_row - 1, k - 1, 0);

    let num_col = astart.len() as HighsInt - 1;
    let mut nnz = avalue.len() as HighsInt;
    for i in 0..num_col {
        for j in astart[i as usize]..astart[i as usize + 1] {
            let j = j as usize;
            let mut val = avalue[j] % k;
            if val < 0 {
                val += k;
            }
            assert!(val >= 0);
            let pos = gfk_solve.find_nonzero(aindex[j], i);
            if val == 0 {
                nnz -= 1;
                assert!(pos == -1);
            } else {
                assert!(pos != -1);
                assert!(gfk_solve.get_avalue()[pos as usize] == val as u32);
                assert!(gfk_solve.get_arow()[pos as usize] == aindex[j]);
                assert!(gfk_solve.get_acol()[pos as usize] == i);
            }
        }
    }

    assert!(nnz == gfk_solve.num_nonzeros());

    gfk_solve.solve::<K, 1>(|solution: &mut Vec<SolutionEntry>, rhs_index: i32| {
        assert!(rhs_index == 0);
        let num_solution_nnz = solution.len() as HighsInt;
        if dev_run {
            println!("solution (k={}) has {} nonzeros", K, num_solution_nnz);
        }

        let mut sol_sums: Vec<u32> = vec![0; num_row as usize];
        for solentry in solution.iter() {
            assert!(solentry.weight > 0);
            assert!(solentry.weight < K);
            for j in astart[solentry.index as usize]..astart[solentry.index as usize + 1] {
                let j = j as usize;
                // (unsigned + int64_t) is computed in int64_t
                let mut val = (sol_sums[aindex[j] as usize] as i64
                    + avalue[j] as i64 * solentry.weight as i64)
                    % K as i64;
                if val < 0 {
                    val += K as i64;
                }
                sol_sums[aindex[j] as usize] = val as u32;
            }
        }

        for i in 0..num_row - 1 {
            assert!(sol_sums[i as usize] == 0);
        }

        assert!(sol_sums[num_row as usize - 1] == K - 1);
    });
}

#[test]
fn g_fk_solve() {
    let mut avalue: Vec<HighsInt> = Vec::new();
    let mut aindex: Vec<HighsInt> = Vec::new();
    let mut astart: Vec<HighsInt> = Vec::new();

    let mut randgen = HighsRandom::default();
    let num_row: HighsInt = 10;
    let num_col: HighsInt = 100;

    let mut row_inds: Vec<HighsInt> = (0..num_row).collect();

    astart.push(0);

    for _i in 0..num_col {
        let n = row_inds.len() as HighsInt;
        randgen.shuffle(&mut row_inds, n);
        let numentry = randgen.integer_min_sup(5, 11);

        for j in 0..numentry {
            let mut val = randgen.integer_min_sup(-10000, 10001);
            if val == 0 {
                val += 1;
            }
            avalue.push(randgen.integer_min_sup(-10000, 10001));
            aindex.push(row_inds[j as usize]);
        }

        astart.push(avalue.len() as HighsInt);
    }

    test_g_fk_solve::<2>(&avalue, &aindex, &astart, num_row);
    test_g_fk_solve::<3>(&avalue, &aindex, &astart, num_row);
    test_g_fk_solve::<5>(&avalue, &aindex, &astart, num_row);
    test_g_fk_solve::<7>(&avalue, &aindex, &astart, num_row);
    test_g_fk_solve::<11>(&avalue, &aindex, &astart, num_row);
}

//! Port of `highs/ipm/ipx/symbolic_invert.cc`, `highs/ipm/ipx/symbolic_invert.h`.

use super::ipx_internal::*;
use super::model::Model;
use super::sparse_matrix::{copy_columns, transpose, SparseMatrix};
use super::sparse_utils::{augmenting_path, depth_first_search};

/// libstdc++'s `std::default_random_engine` (`minstd_rand0`, seed 1) with
/// `std::uniform_int_distribution<Int>(0, hi)`.
struct MinstdUniform {
    state: u64,
}

impl MinstdUniform {
    fn new() -> Self {
        MinstdUniform { state: 1 }
    }
    fn next_raw(&mut self) -> u64 {
        self.state = (self.state * 16807) % 2147483647;
        self.state
    }
    /// libstdc++'s downscaling path: the engine's range (2147483645) is not
    /// 2^32-1 or 2^64-1, so it rejects draws past a multiple of the range.
    fn uniform(&mut self, hi: Int) -> Int {
        let urngmin: u64 = 1;
        let urngrange: u64 = 2147483646 - 1;
        let urange = hi as u64;
        if urngrange > urange {
            let uerange = urange + 1;
            let scaling = urngrange / uerange;
            let past = uerange * scaling;
            let mut ret;
            loop {
                ret = self.next_raw() - urngmin;
                if ret < past {
                    break;
                }
            }
            (ret / scaling) as Int
        } else {
            // urange == urngrange: never for an Int of 32 bits and m < 2^31-1
            (self.next_raw() - urngmin) as Int
        }
    }
}

fn random_permute(basis: &[Int]) -> Vec<Int> {
    let m = basis.len();
    let mut re = MinstdUniform::new();
    let mut permuted_basis = basis.to_vec();
    for k in 0..m {
        let r = re.uniform(m as Int - 1) as usize;
        permuted_basis.swap(k, r);
    }
    permuted_basis
}

/// Maximum matching of the basis columns, singletons first.
fn matching(model: &Model, basis: &[Int]) -> Vec<Int> {
    let m = model.rows() as usize;
    let n = model.cols() as usize;
    let AI = model.ai();
    let Ap = &AI.colptr_;
    let Ai = &AI.rowidx_;
    let mut jmatch = vec![-1 as Int; m];
    let mut cheap: Vec<Int> = Ap[..n + m].to_vec();
    let mut marked = vec![-1 as Int; n + m];
    let mut work = vec![0 as Int; m];
    let mut work2 = vec![0 as Int; m + 1];
    let mut work3 = vec![0 as Int; m + 1];
    for pass in 0..2 {
        for &j in basis {
            let singleton = Ap[j as usize + 1] == Ap[j as usize] + 1;
            if singleton == (pass == 0) {
                let matched = augmenting_path(
                    j, Ap, Ai, &mut jmatch, &mut cheap, &mut marked, &mut work, &mut work2, &mut work3,
                );
                debug_assert!(matched);
            }
        }
    }
    jmatch
}

fn blockperm(AI: &SparseMatrix, jmatch: &[Int], BT: &SparseMatrix) -> Vec<Vec<Int>> {
    let m = AI.rows() as usize;
    let mut istack = vec![0 as Int; m];
    let mut marked = vec![0 as Int; m];
    let mut work = vec![0 as Int; m];
    let mut top = m as Int;
    for i in 0..m {
        if marked[i] != 1 {
            top = depth_first_search(
                i as Int,
                &AI.colptr_,
                &AI.rowidx_,
                Some(jmatch),
                top,
                &mut istack,
                &mut marked,
                1,
                &mut work,
            );
        }
    }
    debug_assert!(top == 0);
    let mut blocks: Vec<Vec<Int>> = vec![];
    let mut rowperm = vec![0 as Int; m];
    top = m as Int;
    for &i in &istack {
        if marked[i as usize] != 2 {
            let end = top;
            top = depth_first_search(i, &BT.colptr_, &BT.rowidx_, None, top, &mut rowperm, &mut marked, 2, &mut work);
            debug_assert!(top < end);
            blocks.push(rowperm[top as usize..end as usize].to_vec());
        }
    }
    debug_assert!(top == 0);
    blocks.reverse();
    blocks
}

fn coarsened_graph(BT: &SparseMatrix, blocks: &[Vec<Int>]) -> SparseMatrix {
    let m = BT.rows() as usize;
    let nb = blocks.len();
    let mut map2block = vec![-1 as Int; m];
    for (b, block) in blocks.iter().enumerate() {
        for &i in block {
            debug_assert!(map2block[i as usize] == -1);
            map2block[i as usize] = b as Int;
        }
    }
    let mut C = SparseMatrix::new(nb as Int, 0, 0);
    let mut marked = vec![-1 as Int; m];
    for (k, block) in blocks.iter().enumerate() {
        for &i in block {
            for p in BT.begin(i)..BT.end(i) {
                let b = map2block[BT.index(p) as usize];
                if marked[b as usize] != k as Int {
                    marked[b as usize] = k as Int;
                    C.push_back(b, 1.0);
                    debug_assert!(b >= k as Int);
                }
            }
        }
        C.add_column();
    }
    C
}

/// `SymbolicInvert(model, basis, rowcounts, colcounts)`: the number of
/// nonzeros in each row and column of the inverse of the basis matrix, from
/// its block triangular form, ignoring cancellation.
pub fn symbolic_invert(model: &Model, basis: &[Int], rowcounts: Option<&mut [Int]>, colcounts: Option<&mut [Int]>) {
    let AI = model.ai();
    let m = AI.rows() as usize;
    debug_assert!(basis.len() == m);

    let jmatch = matching(model, &random_permute(basis));
    let mut BT = copy_columns(AI, &jmatch);
    BT = transpose(&BT);
    let blocks = blockperm(AI, &jmatch, &BT);
    let mut C = coarsened_graph(&BT, &blocks);
    let nb = blocks.len();
    let mut stack = vec![0 as Int; nb];
    let mut marked = vec![0 as Int; nb];
    let mut work = vec![0 as Int; nb];

    if let Some(rowcounts) = rowcounts {
        let mut jcount = vec![-1 as Int; AI.cols() as usize];
        marked.fill(-1);
        for b in 0..nb {
            let top = depth_first_search(
                b as Int, &C.colptr_, &C.rowidx_, None, nb as Int, &mut stack, &mut marked, b as Int, &mut work,
            );
            let mut nz: Int = 0;
            for t in top as usize..nb {
                nz += blocks[stack[t] as usize].len() as Int;
            }
            for &i in &blocks[b] {
                jcount[jmatch[i as usize] as usize] = nz;
            }
        }
        for p in 0..m {
            rowcounts[p] = jcount[basis[p] as usize];
            debug_assert!(rowcounts[p] >= 0);
        }
    }
    if let Some(colcounts) = colcounts {
        C = transpose(&C);
        marked.fill(-1);
        for b in 0..nb {
            let top = depth_first_search(
                b as Int, &C.colptr_, &C.rowidx_, None, nb as Int, &mut stack, &mut marked, b as Int, &mut work,
            );
            let mut nz: Int = 0;
            for t in top as usize..nb {
                nz += blocks[stack[t] as usize].len() as Int;
            }
            for &i in &blocks[b] {
                colcounts[i as usize] = nz;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minstd_matches_libstdcxx() {
        // std::minstd_rand0 e; the 10000th value is 1043618065.
        let mut r = MinstdUniform::new();
        let mut v = 0;
        for _ in 0..10000 {
            v = r.next_raw();
        }
        assert_eq!(v, 1043618065);
    }

    #[test]
    fn uniform_matches_libstdcxx() {
        // printed by libstdc++'s default_random_engine and
        // uniform_int_distribution<int>(0, m-1)
        let cases: [(Int, [Int; 8]); 5] = [
            (2, [0, 0, 1, 0, 1, 0, 0, 1]),
            (3, [0, 0, 2, 1, 1, 0, 0, 2]),
            (7, [0, 0, 5, 3, 3, 1, 0, 4]),
            (100, [0, 13, 75, 45, 53, 21, 4, 67]),
            (12345, [0, 1623, 9327, 5662, 6577, 2703, 580, 8380]),
        ];
        for (m, want) in cases {
            let mut r = MinstdUniform::new();
            let got: Vec<Int> = (0..8).map(|_| r.uniform(m - 1)).collect();
            assert_eq!(got, want, "m = {m}");
        }
    }
}

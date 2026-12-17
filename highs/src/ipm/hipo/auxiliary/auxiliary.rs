//! Port of `highs/ipm/hipo/auxiliary/Auxiliary.cpp`, `highs/ipm/hipo/auxiliary/Auxiliary.h`.
use super::int_config::{Int, Int64};
use std::time::Instant;

/// Given the permutation perm, produce the inverse permutation iperm.
/// perm[i] : i-th entry to use in the new order.
/// iperm[i]: where entry i is located in the new order.
pub fn inverse_perm(perm: &[Int], iperm: &mut [Int]) {
    for i in 0..perm.len() {
        iperm[perm[i] as usize] = i as Int;
    }
}

/// Lowest node in the subtree of each node of the tree given by parent.
/// If the tree is postordered, the subtree of i is [first[i], i].
pub fn first_descendant(parent: &[Int], first: &mut Vec<Int>) {
    let n = parent.len();
    first.resize(n, 0);
    for i in 0..n {
        first[i] = i as Int;
    }
    for i in 0..n {
        let k = parent[i];
        if k != -1 {
            first[k as usize] = first[k as usize].min(first[i]);
        }
    }
}

/// Compute the transpose of the matrix and return it in rowsT and ptrT
pub fn transpose(n: Int, nz: Int, ptr: &[Int], rows: &[Int], ptrT: &mut [Int], rowsT: &mut [Int]) {
    let mut work = vec![0 as Int; n as usize];
    // count the entries in each row into work
    for i in 0..nz as usize {
        work[rows[i] as usize] += 1;
    }
    // sum row sums to obtain pointers
    counts2_ptr(n, ptrT, &mut work);
    for j in 0..n as usize {
        for el in ptr[j]..ptr[j + 1] {
            let i = rows[el as usize] as usize;
            // entry (i,j) becomes entry (j,i)
            let pos = work[i];
            work[i] += 1;
            rowsT[pos as usize] = j as Int;
        }
    }
}

/// transpose for vectors: n is ptr.len()-1 and nz is rows.len()
pub fn transpose_vec(ptr: &[Int], rows: &[Int], ptrT: &mut [Int], rowsT: &mut [Int]) {
    transpose(ptr.len() as Int - 1, rows.len() as Int, ptr, rows, ptrT, rowsT);
}

/// Compute the transpose of the matrix and return it in rowsT, ptrT and valT
pub fn transpose_val(
    n: Int,
    nz: Int,
    ptr: &[Int],
    rows: &[Int],
    val: &[f64],
    ptrT: &mut [Int],
    rowsT: &mut [Int],
    valT: &mut [f64],
) {
    let mut work = vec![0 as Int; n as usize];
    // count the entries in each row into work
    for i in 0..nz as usize {
        work[rows[i] as usize] += 1;
    }
    // sum row sums to obtain pointers
    counts2_ptr(n, ptrT, &mut work);
    for j in 0..n as usize {
        for el in ptr[j]..ptr[j + 1] {
            let i = rows[el as usize] as usize;
            // entry (i,j) becomes entry (j,i)
            let pos = work[i] as usize;
            work[i] += 1;
            rowsT[pos] = j as Int;
            valT[pos] = val[el as usize];
        }
    }
}

/// transpose_val for vectors: n is ptr.len()-1 and nz is rows.len()
pub fn transpose_val_vec(
    ptr: &[Int],
    rows: &[Int],
    val: &[f64],
    ptrT: &mut [Int],
    rowsT: &mut [Int],
    valT: &mut [f64],
) {
    transpose_val(ptr.len() as Int - 1, rows.len() as Int, ptr, rows, val, ptrT, rowsT, valT);
}

/// Symmetric permutation of the lower (upper) triangular matrix M based on
/// inverse permutation iperm. The resulting matrix is lower (upper)
/// triangular, regardless of the input matrix.
pub fn permute_sym(iperm: &[Int], ptr: &mut Vec<Int>, rows: &mut Vec<Int>, val: &mut Vec<f64>, lower: bool) {
    let n = ptr.len() - 1;
    let mut work = vec![0 as Int; n];
    let use_val = !val.is_empty();

    // go through the columns to count the nonzeros
    for j in 0..n {
        // get new index of column
        let col = iperm[j];
        // go through elements of column
        for el in ptr[j]..ptr[j + 1] {
            let i = rows[el as usize];
            // ignore potential entries in upper(lower) triangular part
            if (lower && (i as usize) < j) || (!lower && (i as usize) > j) {
                continue;
            }
            // get new index of row
            let row = iperm[i as usize];
            // if only lower triangular part is used, col is smaller than row
            let actual_col = if lower { row.min(col) } else { row.max(col) };
            work[actual_col as usize] += 1;
        }
    }

    let mut new_ptr = vec![0 as Int; n + 1];

    // get column pointers by summing the count of nonzeros in each column.
    // copy column pointers into work
    counts2_ptr(n as Int, &mut new_ptr, &mut work);

    let mut new_rows = vec![0 as Int; new_ptr[n] as usize];
    let mut new_val = Vec::new();
    if use_val {
        new_val.resize(new_ptr[n] as usize, 0.0);
    }

    // go through the columns to assign row indices
    for j in 0..n {
        // get new index of column
        let col = iperm[j];
        // go through elements of column
        for el in ptr[j]..ptr[j + 1] {
            let i = rows[el as usize];
            // ignore potential entries in upper triangular part
            if (lower && (i as usize) < j) || (!lower && (i as usize) > j) {
                continue;
            }
            // get new index of row
            let row = iperm[i as usize];
            // if only lower triangular part is used, col is smaller than row
            let actual_col = if lower { row.min(col) } else { row.max(col) };
            let actual_row = if lower { row.max(col) } else { row.min(col) };
            let pos = work[actual_col as usize] as usize;
            work[actual_col as usize] += 1;
            new_rows[pos] = actual_row;
            if use_val {
                new_val[pos] = val[el as usize];
            }
        }
    }

    *ptr = new_ptr;
    *rows = new_rows;
    if use_val {
        *val = new_val;
    }
}

/// Create linked lists of children in elimination tree.
/// parent gives the dependencies of the tree,
/// head[node] is the first child of node,
/// next[head[node]] is the second child,
/// next[next[head[node]]] is the third child...
/// until -1 is reached.
pub fn children_linked_list(parent: &[Int], head: &mut Vec<Int>, next: &mut Vec<Int>) {
    let n = parent.len();
    head.clear();
    head.resize(n, -1);
    next.clear();
    next.resize(n, -1);
    for node in (0..n).rev() {
        if parent[node] == -1 {
            continue;
        }
        next[node] = head[parent[node] as usize];
        head[parent[node] as usize] = node as Int;
    }
}

/// Reverse the linked list of children of each node.
/// If a node has children (a -> b -> c -> -1), the reverse list contains
/// children (c -> b -> a -> -1).
pub fn reverse_linked_list(head: &mut [Int], next: &mut [Int]) {
    let n = head.len();
    for node in 0..n {
        let mut prev_node: Int = -1;
        let mut curr_node = head[node];
        while curr_node != -1 {
            let next_node = next[curr_node as usize];
            next[curr_node as usize] = prev_node;
            prev_node = curr_node;
            curr_node = next_node;
        }
        head[node] = prev_node;
    }
}

/// Perform depth first search starting from root node and order the nodes
/// starting from the value start. head and next contain the linked list of
/// children.
pub fn dfs_postorder(node: Int, start: &mut Int, head: &mut [Int], next: &[Int], order: &mut [Int]) {
    let mut stack: Vec<Int> = vec![node];
    while let Some(&current) = stack.last() {
        let child = head[current as usize];
        if child == -1 {
            // no children left to order,
            // remove from the stack and order
            stack.pop();
            order[*start as usize] = current;
            *start += 1;
        } else {
            // at least one child left to order,
            // add it to the stack and remove it from the list of children
            stack.push(child);
            head[current as usize] = next[child as usize];
        }
    }
}

/// start position of diagonal blocks for blocked dense formats
pub fn get_diag_start(n: Int, k: Int, nb: Int, n_blocks: Int, start: &mut Vec<Int64>, triang: bool) -> Int64 {
    if n_blocks == 0 {
        return 0;
    }

    start.clear();
    start.resize(n_blocks as usize, 0);
    for i in 1..n_blocks {
        let iu = i as usize;
        start[iu] = start[iu - 1] + (nb * (n - (i - 1) * nb)) as Int64;
        if triang {
            start[iu] -= (nb * (nb - 1) / 2) as Int64;
        }
    }

    let jb = nb.min(k - (n_blocks - 1) * nb);
    let mut result = *start.last().unwrap() + (n - (n_blocks - 1) * nb) as Int64 * jb as Int64;
    if triang {
        result -= (jb * (jb - 1) / 2) as Int64;
    }
    result
}

pub fn max_depth_tree(parent: &[Int]) -> Int {
    let mut max_depth: Int = 0;
    let n = parent.len();
    let mut depth = vec![-1 as Int; n];

    for i in 0..n {
        let mut node = i as Int;
        let mut value: Int = 1;

        while node != -1 {
            if value > depth[node as usize] {
                depth[node as usize] = value;
            } else {
                break;
            }
            value += 1;
            node = parent[node as usize];
        }

        if parent[i] == -1 {
            max_depth = max_depth.max(depth[i]);
        }
    }

    max_depth
}

/// Given a sparse matrix in lower triangular format, build the same matrix in
/// full format, without diagonal entries.
pub fn full_from_lower(n: Int, nz: Int, ptrL: &[Int], rowsL: &[Int], ptrF: &mut Vec<Int>, rowsF: &mut Vec<Int>) {
    let nu = n as usize;
    let mut rowsU = vec![0 as Int; nz as usize];
    let mut ptrU = vec![0 as Int; nu + 1];
    transpose(n, nz, ptrL, rowsL, &mut ptrU, &mut rowsU);

    let mut work = vec![0 as Int; nu];

    for j in 0..nu {
        for el in ptrU[j]..ptrU[j + 1] {
            let i = rowsU[el as usize] as usize;
            if i == j {
                continue;
            }
            work[j] += 1;
            work[i] += 1;
        }
    }

    ptrF.clear();
    ptrF.resize(nu + 1, 0);
    counts2_ptr(n, ptrF, &mut work);

    rowsF.clear();
    rowsF.resize(ptrF[nu] as usize, 0);

    for j in 0..nu {
        for el in ptrU[j]..ptrU[j + 1] {
            let i = rowsU[el as usize] as usize;
            if i == j {
                continue;
            }
            rowsF[work[j] as usize] = i as Int;
            work[j] += 1;
            rowsF[work[i] as usize] = j as Int;
            work[i] += 1;
        }
    }
}

pub fn sn_flops(size: f64, clique_size: f64) -> f64 {
    (size + clique_size) * (size + clique_size) * size - (size + clique_size) * size * (size + 1.0)
        + size * (size + 1.0) * (2.0 * size + 1.0) / 6.0
}

pub fn sn_spops(clique_size: f64) -> f64 {
    clique_size * (clique_size + 1.0) / 2.0
}

/// Integer types that counts2_ptr works on (Int and Int64)
pub trait PtrInt: Copy + Default + std::ops::AddAssign + TryFrom<usize> + TryInto<usize> {}
impl PtrInt for Int {}
#[cfg(not(feature = "highsint64"))]
impl PtrInt for Int64 {}

/// Given the column counts in the vector w (of size n),
/// compute the column pointers in the vector ptr (of size n+1),
/// and copy the first n pointers back into w.
pub fn counts2_ptr<T: PtrInt>(n: Int, ptr: &mut [T], w: &mut [T]) {
    let mut temp_nz = T::default();
    for j in 0..n as usize {
        ptr[j] = temp_nz;
        temp_nz += w[j];
        w[j] = ptr[j];
    }
    ptr[n as usize] = temp_nz;
}

/// Permute vector v according to permutation perm.
pub fn permute_vector<T: Clone>(v: &mut [T], perm: &[Int]) {
    let n = perm.len();
    let temp_v: Vec<T> = v[..n].to_vec();
    for i in 0..n {
        v[i] = temp_v[perm[i] as usize].clone();
    }
}

/// Permute vector v according to inverse permutation iperm.
pub fn permute_vector_inverse<T: Clone>(v: &mut [T], iperm: &[Int]) {
    let n = iperm.len();
    let temp_v: Vec<T> = v[..n].to_vec();
    for i in 0..n {
        v[iperm[i] as usize] = temp_v[i].clone();
    }
}

/// Write the entries of v, one per line, to the file `<s>.txt`.
pub fn print_test<T: std::fmt::Display>(v: &[T], s: &str) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::File::create(format!("{s}.txt")) {
        for i in v {
            let _ = writeln!(f, "{i}");
        }
    }
}

/// Give up memory allocated to v.
pub fn free_vector<T>(v: &mut Vec<T>) {
    v.clear();
    v.shrink_to_fit();
}

pub struct Clock {
    t0: Instant,
}

impl Default for Clock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock {
    pub fn new() -> Self {
        Clock { t0: Instant::now() }
    }
    pub fn start(&mut self) {
        self.t0 = Instant::now();
    }
    pub fn stop(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
}

pub struct TempTimer {
    pub name: String,
    pub clock: Clock,
    pub time: f64,
}

impl TempTimer {
    pub fn new(s: &str) -> Self {
        TempTimer { name: s.to_string(), clock: Clock::new(), time: 0.0 }
    }
    pub fn start(&mut self) {
        self.clock.start();
    }
    pub fn stop(&mut self) {
        self.time += self.clock.stop();
    }
}

impl Drop for TempTimer {
    fn drop(&mut self) {
        println!("Measured {:>10}: {:e}", self.name, self.time);
    }
}

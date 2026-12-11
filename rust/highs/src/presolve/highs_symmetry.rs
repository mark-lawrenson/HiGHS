//! Port of `highs/presolve/HighsSymmetry.h` and `HighsSymmetry.cpp`:
//! symmetry detection on the graph of the model (partition refinement with
//! bliss-style certificates), orbitopes, and orbital fixing.
//!
//! `distinguishCands` holds pointers into `currentPartition` in the C++; here
//! it holds their positions in it. `MatrixColumn` and `MatrixRow` are hashed as
//! the `u32` arrays they are laid out as.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::ext::pdqsort::pdqsort::{pdqsort, pdqsort_by};
use crate::lp_data::h_const::{kHighsInf, HighsVarType};
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
use crate::mip::highs_domain::{HighsDomain, Reason};
use crate::mip::highs_domain_change::HighsBoundType;
use crate::parallel::highs_task_executor::HighsTaskExecutor;
use crate::util::highs_disjoint_sets::HighsDisjointSets;
use crate::util::highs_hash::{HighsHashHelpers, HighsHashTable};
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_timer::HighsTimer;
use crate::util::highs_type::HighsBool;
use crate::util::std_algo::{partition, pop_heap_by, push_heap_by};

/// `HighsMatrixColoring`: a distinct color for each distinct double value, up
/// to the tolerance. The `std::map<double, u32>` is a vector sorted by key.
#[derive(Clone, Debug)]
pub struct HighsMatrixColoring {
    pub color_map: Vec<(f64, u32)>,
    pub tolerance: f64,
}

impl HighsMatrixColoring {
    /// Starts with exact 0.0, 1.0 and the infinities, so that tiny numerical
    /// differences on those values do not change the result.
    pub fn new(tolerance: f64) -> Self {
        HighsMatrixColoring {
            color_map: vec![(-kHighsInf, 3), (0.0, 1), (1.0, 2), (kHighsInf, 4)],
            tolerance,
        }
    }

    pub fn color(&mut self, value: f64) -> u32 {
        // `lower_bound(value - tolerance)`: the first key not below it
        let target = value - self.tolerance;
        let pos = self.color_map.partition_point(|e| e.0 < target);
        if pos == self.color_map.len() || self.color_map[pos].0 > value + self.tolerance {
            let c = self.color_map.len() as u32 + 1;
            self.color_map.insert(pos, (value, c));
            return c;
        }
        self.color_map[pos].1
    }
}

#[derive(Clone, Debug, Default)]
pub struct StabilizerOrbitWorkspace {
    pub orbit_partition: Vec<HighsInt>,
    pub orbit_size: Vec<HighsInt>,
    pub link_compression_stack: Vec<HighsInt>,
}

#[derive(Debug)]
pub struct StabilizerOrbits {
    pub orbit_cols: Vec<HighsInt>,
    pub orbit_starts: Vec<HighsInt>,
    pub stabilized_cols: Vec<HighsInt>,
    // SAFETY: the symmetries live in the MIP solver's data for the whole
    // solve, which outlives every node holding these orbits.
    pub symmetries: *const HighsSymmetries,
}

// SAFETY: as in the C++, the orbits and the symmetries they point to are only
// read once they are shared.
unsafe impl Send for StabilizerOrbits {}
unsafe impl Sync for StabilizerOrbits {}

impl Default for StabilizerOrbits {
    fn default() -> Self {
        StabilizerOrbits {
            orbit_cols: Vec::new(),
            orbit_starts: Vec::new(),
            stabilized_cols: Vec::new(),
            symmetries: std::ptr::null(),
        }
    }
}

impl StabilizerOrbits {
    fn symmetries(&self) -> &HighsSymmetries {
        // SAFETY: see the field.
        unsafe { &*self.symmetries }
    }

    pub fn orbital_fixing(&self, domain: &mut HighsDomain) -> HighsInt {
        let mut num_fixed = self.symmetries().propagate_orbitopes(domain);
        if domain.infeasible() || self.orbit_cols.is_empty() {
            return num_fixed;
        }

        let num_orbits = self.orbit_starts.len() as HighsInt - 1;
        let mut i: HighsInt = 0;
        while i < num_orbits {
            let iu = i as usize;
            let mut fixcol: HighsInt = -1;
            for j in self.orbit_starts[iu]..self.orbit_starts[iu + 1] {
                if domain.is_fixed(self.orbit_cols[j as usize]) {
                    fixcol = self.orbit_cols[j as usize];
                    break;
                }
            }

            if fixcol != -1 {
                let old_num_fixed = num_fixed;
                let old_size = domain.get_domain_change_stack().len();
                if domain.col_lower_[fixcol as usize] == 1.0 {
                    for j in self.orbit_starts[iu]..self.orbit_starts[iu + 1] {
                        let c = self.orbit_cols[j as usize];
                        if domain.col_lower_[c as usize] == 1.0 {
                            continue;
                        }
                        num_fixed += 1;
                        domain.change_bound_col(HighsBoundType::kLower, c, 1.0, Reason::unspecified());
                        if domain.infeasible() {
                            return num_fixed;
                        }
                    }
                } else {
                    for j in self.orbit_starts[iu]..self.orbit_starts[iu + 1] {
                        let c = self.orbit_cols[j as usize];
                        if domain.col_upper_[c as usize] == 0.0 {
                            continue;
                        }
                        num_fixed += 1;
                        domain.change_bound_col(HighsBoundType::kUpper, c, 0.0, Reason::unspecified());
                        if domain.infeasible() {
                            return num_fixed;
                        }
                    }
                }

                let new_fixed = num_fixed - old_num_fixed;

                if new_fixed != 0 {
                    domain.propagate();
                    if domain.infeasible() {
                        return num_fixed;
                    }
                    if (domain.get_domain_change_stack().len() - old_size) as HighsInt > new_fixed {
                        i = -1;
                    }
                }
            }
            i += 1;
        }

        num_fixed
    }

    pub fn is_stabilized(&self, col: HighsInt) -> bool {
        self.symmetries().column_position[col as usize] == -1 || self.stabilized_cols.binary_search(&col).is_ok()
    }
}

/// `HighsOrbitopeMatrix`.
#[derive(Clone, Debug, Default)]
pub struct HighsOrbitopeMatrix {
    pub row_length: HighsInt,
    pub num_rows: HighsInt,
    pub num_set_packing_rows: HighsInt,
    pub column_to_row: HighsHashTable<HighsInt, HighsInt>,
    /// `RowPackingStatus` values.
    pub row_is_set_packing: Vec<i8>,
    pub matrix: Vec<HighsInt>,
}

impl HighsOrbitopeMatrix {
    // enum Type
    pub const kFull: HighsInt = 0;
    pub const kPacking: HighsInt = 1;
    // enum RowPackingStatus : int8_t
    pub const kRowUndetermined: i8 = -1;
    pub const kRowNotPacking: i8 = 0;
    pub const kRowPacking: i8 = 1;
    pub const kRowPackingNegated: i8 = 2;

    #[inline]
    pub fn entry(&self, i: HighsInt, j: HighsInt) -> HighsInt {
        self.matrix[i as usize + j as usize * self.num_rows as usize]
    }

    #[inline]
    pub fn entry_mut(&mut self, i: HighsInt, j: HighsInt) -> &mut HighsInt {
        let n = self.num_rows as usize;
        &mut self.matrix[i as usize + j as usize * n]
    }

    fn detect_set_packing_rows(&mut self, cliquetable: &mut HighsCliqueTable, clique_val: HighsInt) {
        let result_status = if clique_val == 1 { Self::kRowPacking } else { Self::kRowPackingNegated };

        for j in 1..self.row_length {
            for j0 in 0..j {
                for i in 0..self.num_rows {
                    if self.row_is_set_packing[i as usize] != Self::kRowUndetermined {
                        continue;
                    }

                    let xj0 = self.entry(i, j0);
                    let xj1 = self.entry(i, j);

                    let common_clique =
                        cliquetable.find_common_clique(CliqueVar::new(xj0, clique_val), CliqueVar::new(xj1, clique_val));

                    if common_clique.is_empty() {
                        self.row_is_set_packing[i as usize] = Self::kRowNotPacking;
                        continue;
                    }

                    let mut overlap: HighsInt = 0;

                    for v in common_clique.iter() {
                        if v.val() == 1 - clique_val {
                            continue;
                        }

                        if let Some(&r) = self.column_to_row.find(&v.col()) {
                            if r == i {
                                overlap += 1;
                            }
                        }
                    }

                    if overlap == self.row_length {
                        self.row_is_set_packing[i as usize] = result_status;
                        self.num_set_packing_rows += 1;
                        if self.num_set_packing_rows == self.num_rows {
                            return;
                        }
                    }
                }
            }
        }
    }

    pub fn determine_orbitope_type(&mut self, cliquetable: &mut HighsCliqueTable) {
        for j in 0..self.row_length {
            for i in 0..self.num_rows {
                let e = self.entry(i, j);
                self.column_to_row.insert(e, i);
            }
        }

        self.row_is_set_packing = vec![Self::kRowUndetermined; self.num_rows as usize];
        self.num_set_packing_rows = 0;

        self.detect_set_packing_rows(cliquetable, 1);

        if self.num_set_packing_rows == self.num_rows {
            return;
        }

        // now for the rows that do not have a set packing structure check
        // if we have such structure when all columns in the row are negated
        for s in self.row_is_set_packing.iter_mut() {
            if *s == Self::kRowNotPacking {
                *s = Self::kRowUndetermined;
            }
        }

        self.detect_set_packing_rows(cliquetable, 0);
    }

    pub fn get_branching_column(&self, col_lower: &[f64], col_upper: &[f64], col: HighsInt) -> HighsInt {
        if let Some(&i) = self.column_to_row.find(&col) {
            if self.row_is_set_packing[i as usize] > Self::kRowNotPacking {
                for j in 0..self.row_length {
                    let branch_col = self.entry(i, j);
                    if branch_col == col {
                        break;
                    }
                    if col_lower[branch_col as usize] != col_upper[branch_col as usize] {
                        return branch_col;
                    }
                }
            }
        }

        col
    }
}

// Orbital fixing on an orbitope.
impl HighsOrbitopeMatrix {
    pub fn orbital_fixing(&self, domain: &mut HighsDomain) -> HighsInt {
        let mut rows: Vec<HighsInt> = Vec::with_capacity(self.num_rows as usize);
        let mut row_used = vec![false; self.num_rows as usize];

        let mut is_packing = true;
        {
            let branchpos = domain.get_branching_positions();
            let domchgstack = domain.get_domain_change_stack();
            for &pos in branchpos.iter() {
                if let Some(&i) = self.column_to_row.find(&domchgstack[pos as usize].column) {
                    if !row_used[i as usize] {
                        row_used[i as usize] = true;
                        is_packing = is_packing && self.row_is_set_packing[i as usize] > Self::kRowNotPacking;
                        rows.push(i);
                    }
                }
            }
        }

        if rows.is_empty() {
            return 0;
        }

        if is_packing {
            return self.orbital_fixing_for_packing_orbitope(&rows, domain);
        }

        self.orbital_fixing_for_full_orbitope(&rows, domain)
    }

    /// The C++ lambda `fixColumnsToZero`: fixes the entries of rows 0 to
    /// `k_end - 1` at orbitope column `col_j` to zero. True if the domain
    /// became infeasible.
    fn fix_columns_to_zero(
        &self,
        rows: &[HighsInt],
        domain: &mut HighsDomain,
        num_fixed: &mut HighsInt,
        k_end: HighsInt,
        col_j: HighsInt,
    ) -> bool {
        for k in 0..k_end {
            let col_kj = self.entry(rows[k as usize], col_j);
            let negate_k = self.row_is_set_packing[rows[k as usize] as usize] == Self::kRowPackingNegated;
            if negate_k {
                if domain.col_lower_[col_kj as usize] > 0.5 {
                    continue;
                }
                domain.change_bound_col(HighsBoundType::kLower, col_kj, 1.0, Reason::unspecified());
            } else {
                if domain.col_upper_[col_kj as usize] < 0.5 {
                    continue;
                }
                domain.change_bound_col(HighsBoundType::kUpper, col_kj, 0.0, Reason::unspecified());
            }
            *num_fixed += 1;
            if domain.infeasible() {
                return true;
            }
        }
        false
    }

    fn orbital_fixing_for_packing_orbitope(&self, rows: &[HighsInt], domain: &mut HighsDomain) -> HighsInt {
        let num_dynamic_rows = rows.len() as HighsInt;

        let mut first_one_in_row: Vec<HighsInt> = vec![-1; num_dynamic_rows as usize];

        for j in 0..self.row_length {
            for i in 0..num_dynamic_rows as usize {
                if first_one_in_row[i] != -1 {
                    continue;
                }
                let r = rows[i];
                let colrj = self.entry(r, j) as usize;
                if self.row_is_set_packing[r as usize] == Self::kRowPacking {
                    if domain.col_lower_[colrj] > 0.5 {
                        first_one_in_row[i] = j;
                    }
                } else {
                    debug_assert!(self.row_is_set_packing[r as usize] == Self::kRowPackingNegated);
                    if domain.col_upper_[colrj] < 0.5 {
                        first_one_in_row[i] = j;
                    }
                }
            }
        }

        // we start looping over the rows and keep the index j at the column
        // that is the right most possible location for a 1 entry. For the
        // first row this position is 0.
        let mut j: HighsInt = 0;
        let mut num_fixed: HighsInt = 0;

        for i in 0..num_dynamic_rows {
            // at this position we know that the last possible position of a
            // 1-entry in this row is j. If we have a 1 behind j the face of the
            // orbitope intersecting the set of initial fixings is empty
            if first_one_in_row[i as usize] > j {
                domain.mark_infeasible(Reason::unspecified());
                return num_fixed;
            }
            let col_ij = self.entry(rows[i as usize], j);

            let negate_i = self.row_is_set_packing[rows[i as usize] as usize] == Self::kRowPackingNegated;

            let not_zero_fixed =
                if negate_i { domain.col_lower_[col_ij as usize] < 0.5 } else { domain.col_upper_[col_ij as usize] > 0.5 };

            // as long as the entry is fixed to zero the frontier stays at the
            // same column; at an entry that is not fixed to zero we proceed
            // with the next column and found a frontier step
            if not_zero_fixed {
                // check whether the current column can be fixed to 1: whether
                // fixing it to zero, which keeps the frontier at j for the
                // following rows, is infeasible
                let mut j0 = j;
                for k in i + 1..num_dynamic_rows {
                    if first_one_in_row[k as usize] > j0 {
                        if negate_i {
                            domain.change_bound_col(HighsBoundType::kUpper, col_ij, 0.0, Reason::unspecified());
                        } else {
                            domain.change_bound_col(HighsBoundType::kLower, col_ij, 1.0, Reason::unspecified());
                        }

                        num_fixed += 1;
                        if domain.infeasible() {
                            return num_fixed;
                        }
                        break;
                    }

                    let negate_k = self.row_is_set_packing[rows[k as usize] as usize] == Self::kRowPackingNegated;
                    let col_kj0 = self.entry(rows[k as usize], j0) as usize;
                    let not_zero_fixed =
                        if negate_k { domain.col_lower_[col_kj0] < 0.5 } else { domain.col_upper_[col_kj0] > 0.5 };

                    if not_zero_fixed {
                        j0 += 1;
                        if j0 == self.row_length {
                            break;
                        }
                    }
                }

                j += 1;
                if j == self.row_length {
                    break;
                }

                if self.fix_columns_to_zero(rows, domain, &mut num_fixed, i + 1, j) {
                    return num_fixed;
                }
            }
        }

        // check if there are more columns that can be completely fixed to zero
        loop {
            j += 1;
            if j >= self.row_length {
                break;
            }
            if self.fix_columns_to_zero(rows, domain, &mut num_fixed, num_dynamic_rows, j) {
                return num_fixed;
            }
        }

        if !domain.infeasible() && num_fixed != 0 {
            domain.propagate();
        }

        num_fixed
    }

    fn orbital_fixing_for_full_orbitope(&self, rows: &[HighsInt], domain: &mut HighsDomain) -> HighsInt {
        let ndr = rows.len();
        let row_length = self.row_length as usize;
        let num_rows = self.num_rows as usize;
        let mut m_minimal: Vec<i8> = vec![-1; ndr * row_length];

        for j in 0..row_length {
            for i in 0..ndr {
                let r = rows[i] as usize;
                let colij = self.matrix[r + j * num_rows] as usize;
                if domain.col_lower_[colij] == 1.0 {
                    m_minimal[i + j * ndr] = 1;
                } else if domain.col_upper_[colij] == 0.0 {
                    m_minimal[i + j * ndr] = 0;
                }
            }
        }

        let mut m_maximal = m_minimal.clone();

        let last = ndr * (row_length - 1);
        for k in 0..ndr {
            if m_minimal[last + k] == -1 {
                m_minimal[last + k] = 0;
            }
            if m_maximal[k] == -1 {
                m_maximal[k] = 1;
            }
        }

        // the C++ lambdas i_fixed and i_discr, on columns at offsets of `m`
        let i_fixed = |m: &[i8], c0: usize, c1: usize| -> HighsInt {
            for i in 0..ndr {
                if m[c0 + i] != -1 && m[c1 + i] != -1 && m[c0 + i] != m[c1 + i] {
                    return i as HighsInt;
                }
            }
            ndr as HighsInt
        };

        let i_discr = |m: &[i8], c0: usize, c1: usize, i_f: HighsInt| -> HighsInt {
            let mut i = i_f;
            while i >= 0 {
                // i_f can be ndr, one past the column, as in the C++
                if m[c0 + i as usize] != 0 && m[c1 + i as usize] != 1 {
                    return i;
                }
                i -= 1;
            }
            -1
        };

        // Propagate lexicographic bounds column by column.
        // direction = -1: compute minimal matrix (right to left)
        // direction = +1: compute maximal matrix (left to right)
        let propagate_columns = |m: &mut [i8],
                                 j_start: HighsInt,
                                 j_end: HighsInt,
                                 direction: HighsInt,
                                 fixed_val: i8,
                                 fill_above: i8|
         -> bool {
            let mut j = j_start;
            while j != j_end {
                let colj0 = j as usize * ndr;
                let colj1 = (colj0 as isize - direction as isize * ndr as isize) as usize;

                let (first, second) = if direction < 0 { (colj0, colj1) } else { (colj1, colj0) };
                let i_f = i_fixed(m, first, second);

                if i_f == ndr as HighsInt {
                    for k in 0..ndr {
                        let is_free = (m[colj0 + k] == -1) as i32;
                        m[colj0 + k] = (m[colj0 + k] as i32 + ((is_free & m[colj1 + k] as i32) + is_free)) as i8;
                    }
                } else {
                    let i_d = i_discr(m, first, second, i_f);
                    if i_d == -1 {
                        return false;
                    }
                    let i_d = i_d as usize;
                    for k in 0..i_d {
                        let is_free = (m[colj0 + k] == -1) as i32;
                        m[colj0 + k] = (m[colj0 + k] as i32 + ((is_free & m[colj1 + k] as i32) + is_free)) as i8;
                    }
                    m[colj0 + i_d] = fixed_val;
                    for k in i_d + 1..ndr {
                        m[colj0 + k] = (m[colj0 + k] as i32 + fill_above as i32 * (m[colj0 + k] == -1) as i32) as i8;
                    }
                }
                j += direction;
            }
            true
        };

        if !propagate_columns(&mut m_minimal, self.row_length - 2, -1, -1, 1, 1) {
            domain.mark_infeasible(Reason::unspecified());
        }
        if domain.infeasible() {
            return 0;
        }

        if !propagate_columns(&mut m_maximal, 1, self.row_length, 1, 0, 2) {
            domain.mark_infeasible(Reason::unspecified());
        }
        if domain.infeasible() {
            return 0;
        }

        let mut num_fixed: HighsInt = 0;

        for j in 0..row_length {
            let col = j * ndr;

            for i in 0..ndr {
                if m_minimal[col + i] != m_maximal[col + i] {
                    debug_assert!(m_minimal[col + i] < m_maximal[col + i]);
                    break;
                }

                let r = rows[i] as usize;
                let colrj = self.matrix[r + j * num_rows];
                if domain.is_fixed(colrj) {
                    continue;
                }

                num_fixed += 1;
                if m_minimal[col + i] == 1 {
                    domain.change_bound_col(HighsBoundType::kLower, colrj, 1.0, Reason::unspecified());
                } else {
                    domain.change_bound_col(HighsBoundType::kUpper, colrj, 0.0, Reason::unspecified());
                }
                if domain.infeasible() {
                    break;
                }
            }
            if domain.infeasible() {
                break;
            }
        }

        if !domain.infeasible() {
            domain.propagate();
        }

        num_fixed
    }
}

/// `HighsSymmetries`.
#[derive(Clone, Debug, Default)]
pub struct HighsSymmetries {
    pub permutation_columns: Vec<HighsInt>,
    pub permutations: Vec<HighsInt>,
    pub orbit_partition: Vec<HighsInt>,
    pub orbit_size: Vec<HighsInt>,
    pub column_position: Vec<HighsInt>,
    pub link_compression_stack: Vec<HighsInt>,
    pub orbitopes: Vec<HighsOrbitopeMatrix>,
    pub column_to_orbitope: HighsHashTable<HighsInt, HighsInt>,
    pub num_perms: HighsInt,
    pub num_generators: HighsInt,
}

impl HighsSymmetries {
    pub fn clear(&mut self) {
        self.permutation_columns.clear();
        self.permutations.clear();
        self.orbit_partition.clear();
        self.orbit_size.clear();
        self.column_position.clear();
        self.link_compression_stack.clear();
        self.column_to_orbitope.clear();
        self.orbitopes.clear();
        self.num_perms = 0;
        self.num_generators = 0;
    }

    /// `mergeOrbits(col1, col2, orbitPartition, orbitSize, linkCompressionStack)`.
    pub fn merge_orbits_in(
        column_position: &[HighsInt],
        v1: HighsInt,
        v2: HighsInt,
        orbit_partition: &mut [HighsInt],
        orbit_size: &mut [HighsInt],
        link_compression_stack: &mut Vec<HighsInt>,
    ) {
        if v1 == v2 {
            return;
        }

        let orbit1 = Self::get_orbit_in(column_position, v1, orbit_partition, link_compression_stack);
        let orbit2 = Self::get_orbit_in(column_position, v2, orbit_partition, link_compression_stack);

        if orbit1 == orbit2 {
            return;
        }

        let (o1, o2) = (orbit1 as usize, orbit2 as usize);
        if orbit_size[o2] < orbit_size[o1] {
            orbit_partition[o2] = orbit1;
            orbit_size[o1] += orbit_size[o2];
        } else {
            orbit_partition[o1] = orbit2;
            orbit_size[o2] += orbit_size[o1];
        }
    }

    pub fn merge_orbits(&mut self, col1: HighsInt, col2: HighsInt) {
        Self::merge_orbits_in(
            &self.column_position,
            col1,
            col2,
            &mut self.orbit_partition,
            &mut self.orbit_size,
            &mut self.link_compression_stack,
        );
    }

    /// `getOrbit(col, orbitPartition, linkCompressionStack)`.
    pub fn get_orbit_in(
        column_position: &[HighsInt],
        col: HighsInt,
        orbit_partition: &mut [HighsInt],
        link_compression_stack: &mut Vec<HighsInt>,
    ) -> HighsInt {
        let mut i = column_position[col as usize];
        if i == -1 {
            return -1;
        }

        let mut orbit = orbit_partition[i as usize];
        if orbit != orbit_partition[orbit as usize] {
            loop {
                link_compression_stack.push(i);
                i = orbit;
                orbit = orbit_partition[orbit as usize];
                if orbit == orbit_partition[orbit as usize] {
                    break;
                }
            }

            while let Some(k) = link_compression_stack.pop() {
                orbit_partition[k as usize] = orbit;
            }
        }

        orbit
    }

    pub fn get_orbit(&mut self, col: HighsInt) -> HighsInt {
        Self::get_orbit_in(&self.column_position, col, &mut self.orbit_partition, &mut self.link_compression_stack)
    }

    pub fn propagate_orbitopes(&self, domain: &mut HighsDomain) -> HighsInt {
        if self.column_to_orbitope.size() == 0 || domain.get_branch_depth() == 0 {
            return 0;
        }

        let mut propagation_orbitopes: BTreeSet<HighsInt> = BTreeSet::new();
        {
            let domchgstack = domain.get_domain_change_stack();
            for &pos in domain.get_branching_positions().iter() {
                if let Some(&orbitope) = self.column_to_orbitope.find(&domchgstack[pos as usize].column) {
                    propagation_orbitopes.insert(orbitope);
                }
            }
        }

        let mut num_fixed: HighsInt = 0;
        for &i in propagation_orbitopes.iter() {
            num_fixed += self.orbitopes[i as usize].orbital_fixing(domain);
            if domain.infeasible() {
                break;
            }
        }

        num_fixed
    }

    pub fn get_branching_column(&self, col_lower: &[f64], col_upper: &[f64], col: HighsInt) -> HighsInt {
        if self.column_to_orbitope.size() == 0 {
            return col;
        }
        let orbitope = match self.column_to_orbitope.find(&col) {
            Some(&o) if self.orbitopes[o as usize].num_set_packing_rows != 0 => o,
            _ => return col,
        };

        self.orbitopes[orbitope as usize].get_branching_column(col_lower, col_upper, col)
    }

    pub fn compute_stabilizer_orbits(
        &self,
        localdom: &HighsDomain,
        workspace: &mut StabilizerOrbitWorkspace,
    ) -> Arc<StabilizerOrbits> {
        let domchg_stack = localdom.get_domain_change_stack();
        let branching_pos = localdom.get_branching_positions();

        let mut stabilizer_orbits = StabilizerOrbits::default();
        stabilizer_orbits.stabilized_cols.reserve(self.permutation_columns.len());
        for &i in branching_pos.iter() {
            let col = domchg_stack[i as usize].column;
            if self.column_position[col as usize] == -1 {
                continue;
            }

            debug_assert!(localdom.variable_type(col) != HighsVarType::kContinuous);

            // a variable branched upwards is either binary and branched to one
            // and needs to be stabilized, or a general integer that needs to be
            // stabilized regardless of the branching direction. Branched
            // downwards, only a general integer needs to be stabilized.
            if domchg_stack[i as usize].boundtype == HighsBoundType::kLower || !localdom.is_global_binary(col) {
                stabilizer_orbits.stabilized_cols.push(self.column_position[col as usize]);
            }
        }

        let perm_length = self.permutation_columns.len();
        workspace.orbit_partition.resize(perm_length, 0);
        for (k, p) in workspace.orbit_partition.iter_mut().enumerate() {
            *p = k as HighsInt;
        }
        workspace.orbit_size.clear();
        workspace.orbit_size.resize(perm_length, 1);
        workspace.link_compression_stack.clear();

        for i in 0..self.num_perms as usize {
            let perm = &self.permutations[i * perm_length..(i + 1) * perm_length];

            let mut perm_respects_branchings = true;
            for &k in stabilizer_orbits.stabilized_cols.iter() {
                if self.permutation_columns[k as usize] != perm[k as usize] {
                    perm_respects_branchings = false;
                    break;
                }
            }

            if !perm_respects_branchings {
                continue;
            }

            for j in 0..perm_length {
                Self::merge_orbits_in(
                    &self.column_position,
                    self.permutation_columns[j],
                    perm[j],
                    &mut workspace.orbit_partition,
                    &mut workspace.orbit_size,
                    &mut workspace.link_compression_stack,
                );
            }
        }

        stabilizer_orbits.stabilized_cols.clear();

        stabilizer_orbits.orbit_cols.reserve(perm_length);
        for i in 0..perm_length {
            let pc = self.permutation_columns[i];
            if localdom.variable_type(pc) == HighsVarType::kContinuous {
                continue;
            }
            let orbit = Self::get_orbit_in(
                &self.column_position,
                pc,
                &mut workspace.orbit_partition,
                &mut workspace.link_compression_stack,
            );
            if workspace.orbit_size[orbit as usize] == 1 {
                stabilizer_orbits.stabilized_cols.push(pc);
            } else if localdom.is_global_binary(pc) {
                stabilizer_orbits.orbit_cols.push(pc);
            }
        }
        stabilizer_orbits.symmetries = self as *const HighsSymmetries;
        pdqsort(&mut stabilizer_orbits.stabilized_cols);
        if !stabilizer_orbits.orbit_cols.is_empty() {
            let cp = &self.column_position;
            let op = &mut workspace.orbit_partition;
            let lcs = &mut workspace.link_compression_stack;
            pdqsort_by(&mut stabilizer_orbits.orbit_cols, |&c1, &c2| {
                Self::get_orbit_in(cp, c1, op, lcs) < Self::get_orbit_in(cp, c2, op, lcs)
            });
            let num_orbit_cols = stabilizer_orbits.orbit_cols.len();
            stabilizer_orbits.orbit_starts.reserve(num_orbit_cols + 1);
            stabilizer_orbits.orbit_starts.push(0);

            for i in 1..num_orbit_cols {
                let a = Self::get_orbit_in(cp, stabilizer_orbits.orbit_cols[i], op, lcs);
                let b = Self::get_orbit_in(cp, stabilizer_orbits.orbit_cols[i - 1], op, lcs);
                if a != b {
                    stabilizer_orbits.orbit_starts.push(i as HighsInt);
                }
            }
            stabilizer_orbits.orbit_starts.push(num_orbit_cols as HighsInt);
        }

        Arc::new(stabilizer_orbits)
    }
}

/// A node in the search tree for finding automorphisms.
#[derive(Clone, Copy, Debug, Default)]
struct Node {
    stack_start: HighsInt,
    certificate_end: HighsInt,
    target_cell: HighsInt,
    last_distiguished: HighsInt,
}

type GraphTriplets = HighsHashTable<(HighsInt, HighsInt, HighsUInt)>;

/// `HighsSymmetryDetection`.
pub struct HighsSymmetryDetection {
    // SAFETY: the model passed to `load_model_as_graph` is the MIP solver's,
    // which outlives the detection run on it.
    model: *const HighsLp,
    // compressed graph storage
    g_start: Vec<HighsInt>,
    g_end: Vec<HighsInt>,
    g_edge: Vec<(HighsInt, HighsUInt)>,

    edge_buffer: Vec<(HighsInt, HighsUInt)>,

    current_partition: Vec<HighsInt>,
    current_partition_links: Vec<HighsInt>,
    vertex_to_cell: Vec<HighsInt>,
    vertex_position: Vec<HighsInt>,
    vertex_ground_set: Vec<HighsInt>,
    orbit_partition: Vec<HighsInt>,
    orbit_size: Vec<HighsInt>,

    cell_creation_stack: Vec<HighsInt>,
    cell_in_refinement_queue: Vec<HighsBool>,
    refinement_queue: Vec<HighsInt>,
    /// Positions in `current_partition`.
    distinguish_cands: Vec<usize>,
    automorphisms: Vec<HighsInt>,

    link_compression_stack: Vec<HighsInt>,

    curr_node_certificate: Vec<u32>,
    first_leave_certificate: Vec<u32>,
    best_leave_certificate: Vec<u32>,
    first_leave_partition: Vec<HighsInt>,
    best_leave_partition: Vec<HighsInt>,

    vertex_hash: HighsHashTable<HighsInt, u64>,
    first_leave_graph: GraphTriplets,
    best_leave_graph: GraphTriplets,

    first_leave_prefix_len: HighsInt,
    best_leave_prefix_len: HighsInt,
    first_path_depth: HighsInt,
    best_path_depth: HighsInt,

    num_automorphisms: HighsInt,
    num_col: HighsInt,
    num_row: HighsInt,
    num_vertices: HighsInt,
    num_active_cols: HighsInt,

    node_stack: Vec<Node>,
}

// SAFETY: see `model`; the detection runs as one task that reads the model.
unsafe impl Send for HighsSymmetryDetection {}

impl Default for HighsSymmetryDetection {
    fn default() -> Self {
        HighsSymmetryDetection {
            model: std::ptr::null(),
            g_start: Vec::new(),
            g_end: Vec::new(),
            g_edge: Vec::new(),
            edge_buffer: Vec::new(),
            current_partition: Vec::new(),
            current_partition_links: Vec::new(),
            vertex_to_cell: Vec::new(),
            vertex_position: Vec::new(),
            vertex_ground_set: Vec::new(),
            orbit_partition: Vec::new(),
            orbit_size: Vec::new(),
            cell_creation_stack: Vec::new(),
            cell_in_refinement_queue: Vec::new(),
            refinement_queue: Vec::new(),
            distinguish_cands: Vec::new(),
            automorphisms: Vec::new(),
            link_compression_stack: Vec::new(),
            curr_node_certificate: Vec::new(),
            first_leave_certificate: Vec::new(),
            best_leave_certificate: Vec::new(),
            first_leave_partition: Vec::new(),
            best_leave_partition: Vec::new(),
            vertex_hash: HighsHashTable::default(),
            first_leave_graph: HighsHashTable::default(),
            best_leave_graph: HighsHashTable::default(),
            first_leave_prefix_len: 0,
            best_leave_prefix_len: 0,
            first_path_depth: 0,
            best_path_depth: 0,
            num_automorphisms: 0,
            num_col: 0,
            num_row: 0,
            num_vertices: 0,
            num_active_cols: 0,
            node_stack: Vec::new(),
        }
    }
}

struct ComponentData {
    components: HighsDisjointSets<false>,
    component_starts: Vec<HighsInt>,
    component_sets: Vec<HighsInt>,
    component_num_orbits: Vec<HighsInt>,
    component_number: Vec<HighsInt>,
    perm_component_starts: Vec<HighsInt>,
    perm_components: Vec<HighsInt>,
    first_unfixed: Vec<HighsInt>,
    num_unfixed: Vec<HighsInt>,
}

impl ComponentData {
    fn num_components(&self) -> HighsInt {
        self.component_starts.len() as HighsInt - 1
    }
    fn component_size(&self, component: HighsInt) -> HighsInt {
        self.component_starts[component as usize + 1] - self.component_starts[component as usize]
    }
}

/// libstdc++ `std::partition_point`.
fn partition_point(v: &[HighsInt], mut pred: impl FnMut(HighsInt) -> bool) -> usize {
    let mut first = 0usize;
    let mut len = v.len();
    while len > 0 {
        let half = len >> 1;
        let middle = first + half;
        if pred(v[middle]) {
            first = middle + 1;
            len = len - half - 1;
        } else {
            len = half;
        }
    }
    first
}

impl HighsSymmetryDetection {
    fn model(&self) -> &HighsLp {
        // SAFETY: see the field.
        unsafe { &*self.model }
    }

    #[inline]
    fn cell_size(&self, cell: HighsInt) -> HighsInt {
        self.current_partition_links[cell as usize] - cell
    }

    fn remove_fix_points(&mut self) {
        let nv = self.num_vertices as usize;
        self.g_end.resize(nv, 0);
        for i in 0..nv {
            let (s, e) = (self.g_start[i] as usize, self.g_start[i + 1] as usize);
            let links = &self.current_partition_links;
            let v2c = &self.vertex_to_cell;
            let p = partition(&mut self.g_edge[s..e], |edge| {
                let cell = v2c[edge.0 as usize];
                links[cell as usize] - cell > 1
            });
            self.g_end[i] = (s + p) as HighsInt;
        }

        // std::remove_if
        let mut unit_cell_index = self.num_vertices;
        let mut out = 0usize;
        for k in 0..self.current_partition.len() {
            let vertex = self.current_partition[k];
            if self.cell_size(self.vertex_to_cell[vertex as usize]) == 1 {
                unit_cell_index -= 1;
                self.vertex_to_cell[vertex as usize] = unit_cell_index;
                continue;
            }
            self.current_partition[out] = vertex;
            out += 1;
        }
        self.current_partition.truncate(out);

        for i in 0..nv {
            if self.g_end[i] == self.g_start[i + 1] {
                continue;
            }

            for j in self.g_end[i] as usize..self.g_start[i + 1] as usize {
                self.g_edge[j].0 = self.vertex_to_cell[self.g_edge[j].0 as usize];
            }
        }

        if (self.current_partition.len() as HighsInt) < self.num_vertices {
            self.num_vertices = self.current_partition.len() as HighsInt;
            if self.num_vertices == 0 {
                self.num_active_cols = 0;
                return;
            }
            let nv = self.num_vertices as usize;
            self.current_partition_links.resize(nv, 0);
            self.cell_in_refinement_queue.clear();
            self.cell_in_refinement_queue.resize(nv, 0);
            debug_assert!(self.refinement_queue.is_empty());
            self.refinement_queue.clear();
            let mut cell_start: HighsInt = 0;
            let mut cell_number: HighsInt = 0;
            for i in 0..nv {
                let vertex = self.current_partition[i];
                // a different cell number is the start of a new cell
                if cell_number != self.vertex_to_cell[vertex as usize] {
                    cell_number = self.vertex_to_cell[vertex as usize];
                    self.current_partition_links[cell_start as usize] = i as HighsInt;
                    cell_start = i as HighsInt;
                }

                // store the start index of the cell, not its number
                self.update_cell_membership(i as HighsInt, cell_start, false);
            }

            // the link of the last started cell points past the end
            self.current_partition_links[cell_start as usize] = self.num_vertices;

            let num_col = self.num_col;
            self.num_active_cols = partition_point(&self.current_partition, |v| v < num_col) as HighsInt;
        } else {
            self.num_active_cols = self.num_col;
        }
    }

    fn initialize_ground_set(&mut self) {
        self.vertex_ground_set = self.current_partition.clone();
        pdqsort(&mut self.vertex_ground_set);
        self.vertex_position.resize(self.vertex_to_cell.len(), -1);
        for i in 0..self.num_vertices as usize {
            self.vertex_position[self.vertex_ground_set[i] as usize] = i as HighsInt;
        }

        let nv = self.num_vertices as usize;
        self.orbit_partition = (0..nv as HighsInt).collect();
        self.orbit_size.clear();
        self.orbit_size.resize(nv, 1);

        self.automorphisms.resize(nv * 64, 0);
        self.num_automorphisms = 0;
        self.curr_node_certificate.reserve(nv);
    }

    fn merge_orbits(&mut self, v1: HighsInt, v2: HighsInt) -> bool {
        if v1 == v2 {
            return false;
        }

        let orbit1 = self.get_orbit(v1);
        let orbit2 = self.get_orbit(v2);

        if orbit1 == orbit2 {
            return false;
        }

        let (o1, o2) = (orbit1 as usize, orbit2 as usize);
        if orbit1 < orbit2 {
            self.orbit_partition[o2] = orbit1;
            self.orbit_size[o1] += self.orbit_size[o2];
        } else {
            self.orbit_partition[o1] = orbit2;
            self.orbit_size[o2] += self.orbit_size[o1];
        }

        true
    }

    fn get_orbit(&mut self, vertex: HighsInt) -> HighsInt {
        let mut i = self.vertex_position[vertex as usize];
        let mut orbit = self.orbit_partition[i as usize];
        if orbit != self.orbit_partition[orbit as usize] {
            loop {
                self.link_compression_stack.push(i);
                i = orbit;
                orbit = self.orbit_partition[orbit as usize];
                if orbit == self.orbit_partition[orbit as usize] {
                    break;
                }
            }

            while let Some(k) = self.link_compression_stack.pop() {
                self.orbit_partition[k as usize] = orbit;
            }
        }

        orbit
    }

    fn initialize_hash_values(&mut self) {
        for i in 0..self.num_vertices as usize {
            let cell = self.vertex_to_cell[i];
            for j in self.g_start[i] as usize..self.g_end[i] as usize {
                let (dst, color) = self.g_edge[j];
                HighsHashHelpers::sparse_combine(self.vertex_hash.index_mut(&dst), cell, color as u64);
            }
            self.mark_cell_for_refinement(cell);
        }
    }

    fn update_cell_membership(&mut self, i: HighsInt, cell: HighsInt, mark_for_refinement: bool) -> bool {
        let vertex = self.current_partition[i as usize];
        if self.vertex_to_cell[vertex as usize] != cell {
            // set new cell id
            self.vertex_to_cell[vertex as usize] = cell;
            if i != cell {
                self.current_partition_links[i as usize] = cell;
            }

            // update hashes of affected rows
            if mark_for_refinement {
                for j in self.g_start[vertex as usize] as usize..self.g_end[vertex as usize] as usize {
                    let (dst, color) = self.g_edge[j];
                    let edge_destination_cell = self.vertex_to_cell[dst as usize];
                    if self.cell_size(edge_destination_cell) == 1 {
                        continue;
                    }
                    HighsHashHelpers::sparse_combine(self.vertex_hash.index_mut(&dst), cell, color as u64);
                    self.mark_cell_for_refinement(edge_destination_cell);
                }
            }

            return true;
        }

        false
    }

    fn split_cell(&mut self, cell: HighsInt, split_point: HighsInt) -> bool {
        let h_split = self.get_vertex_hash(self.current_partition[split_point as usize]) as u32;
        let h_cell = self.get_vertex_hash(self.current_partition[cell as usize]) as u32;

        let certificate_val = (HighsHashHelpers::pair_hash(0, h_split, h_cell)
            .wrapping_add(HighsHashHelpers::pair_hash(
                1,
                cell as u32,
                (self.current_partition_links[cell as usize] - split_point) as u32,
            ))
            .wrapping_add(HighsHashHelpers::pair_hash(2, split_point as u32, (split_point - cell) as u32))
            >> 32) as u32;

        // employ prefix pruning scheme as in bliss
        if !self.first_leave_certificate.is_empty() {
            let cur = self.curr_node_certificate.len();
            self.first_leave_prefix_len += ((self.first_leave_prefix_len == cur as HighsInt) as HighsInt)
                * ((certificate_val == self.first_leave_certificate[cur]) as HighsInt);
            self.best_leave_prefix_len += ((self.best_leave_prefix_len == cur as HighsInt) as HighsInt)
                * ((certificate_val == self.best_leave_certificate[cur]) as HighsInt);

            // if the node certificate is not a prefix of the first leave's
            // certificate and it comes lexicographically after the certificate
            // value of the lexicographically smallest leave certificate we
            // prune the node
            if self.first_leave_prefix_len <= cur as HighsInt && self.best_leave_prefix_len <= cur as HighsInt {
                let diff_val = if self.best_leave_prefix_len == cur as HighsInt {
                    certificate_val
                } else {
                    self.curr_node_certificate[self.best_leave_prefix_len as usize]
                };
                if diff_val > self.best_leave_certificate[self.best_leave_prefix_len as usize] {
                    return false;
                }
            }
        }

        self.current_partition_links[split_point as usize] = self.current_partition_links[cell as usize];
        self.current_partition_links[cell as usize] = split_point;
        self.cell_creation_stack.push(split_point);
        self.curr_node_certificate.push(certificate_val);

        true
    }

    fn mark_cell_for_refinement(&mut self, cell: HighsInt) {
        if self.cell_size(cell) == 1 || self.cell_in_refinement_queue[cell as usize] != 0 {
            return;
        }

        self.cell_in_refinement_queue[cell as usize] = 1;
        self.refinement_queue.push(cell);
        push_heap_by(&mut self.refinement_queue, |a, b| a > b);
    }

    fn clear_refinement_state(&mut self) {
        for &c in self.refinement_queue.iter() {
            self.cell_in_refinement_queue[c as usize] = 0;
        }
        self.refinement_queue.clear();
        self.vertex_hash.clear();
    }

    fn get_vertex_hash(&self, v: HighsInt) -> u64 {
        match self.vertex_hash.find(&v) {
            Some(&h) => h,
            None => 0,
        }
    }

    fn partition_refinement(&mut self) -> bool {
        while !self.refinement_queue.is_empty() {
            pop_heap_by(&mut self.refinement_queue, |a, b| a > b);

            let mut cell_start = *self.refinement_queue.last().unwrap();
            let first_cell_start = cell_start;
            self.refinement_queue.pop();
            self.cell_in_refinement_queue[cell_start as usize] = 0;

            if self.cell_size(cell_start) == 1 {
                continue;
            }
            let cell_end = self.current_partition_links[cell_start as usize];
            debug_assert!(cell_end >= cell_start);

            let start_creation_stack_size = self.cell_creation_stack.len();
            let start_certificate_size = self.curr_node_certificate.len();

            // first put the vertices with updated hash values to the end of
            // the partition
            let refine_start = {
                let vh = &self.vertex_hash;
                cell_start
                    + partition(&mut self.current_partition[cell_start as usize..cell_end as usize], |v| {
                        vh.find(v).is_none()
                    }) as HighsInt
            };

            // if there are none there is nothing to refine
            if refine_start == cell_end {
                continue;
            }

            // sort the vertices that have updated hash values by their hash values
            {
                let vh = &mut self.vertex_hash;
                pdqsort_by(&mut self.current_partition[refine_start as usize..cell_end as usize], |v1, v2| {
                    let h1 = *vh.index_mut(v1);
                    h1 < *vh.index_mut(v2)
                });
            }

            // if not all vertices have updated hash values directly create the
            // first new cell at the start of the range that we want to refine
            if refine_start != cell_start {
                if !self.split_cell(cell_start, refine_start) {
                    // node can be pruned, make sure hash values are cleared
                    // and queue is empty
                    self.clear_refinement_state();
                    return false;
                }
                cell_start = refine_start;
                self.update_cell_membership(cell_start, cell_start, true);
            }

            // now update the remaining vertices
            let mut prune = false;
            let first_vertex = self.current_partition[cell_start as usize];
            let mut last_hash = *self.vertex_hash.index_mut(&first_vertex);
            let mut i = cell_start + 1;
            while i < cell_end {
                let vertex = self.current_partition[i as usize];
                let hash = *self.vertex_hash.index_mut(&vertex);

                if hash != last_hash {
                    // hash values do not match -> start of new cell
                    if !self.split_cell(cell_start, i) {
                        // refinement process yielded bad prefix of certificate
                        // -> node can be pruned
                        prune = true;
                        break;
                    }
                    cell_start = i;
                    last_hash = hash;
                }

                // update membership of vertex to new cell
                self.update_cell_membership(i, cell_start, true);
                i += 1;
            }

            if prune {
                self.clear_refinement_state();
                self.current_partition_links[first_cell_start as usize] = cell_end;

                // undo possibly incomplete changes done to the cells
                i -= 1;
                while i >= refine_start {
                    self.update_cell_membership(i, first_cell_start, false);
                    i -= 1;
                }

                self.cell_creation_stack.truncate(start_creation_stack_size);
                self.curr_node_certificate.truncate(start_certificate_size);
                if !self.first_leave_certificate.is_empty() {
                    self.first_leave_prefix_len = self.first_leave_prefix_len.min(start_certificate_size as HighsInt);
                    self.best_leave_prefix_len = self.best_leave_prefix_len.min(start_certificate_size as HighsInt);
                }

                return false;
            }

            debug_assert!(self.current_partition_links[cell_start as usize] == cell_end);
        }

        self.vertex_hash.clear();

        true
    }

    fn select_target_cell(&self) -> HighsInt {
        let mut i: HighsInt = 0;
        if self.node_stack.len() > 1 {
            i = self.node_stack[self.node_stack.len() - 2].target_cell;
        }

        while i < self.num_vertices {
            if self.cell_size(i) > 1 {
                return i;
            }
            i += 1;
        }

        -1
    }

    fn check_stored_automorphism(&self, vertex: HighsInt) -> bool {
        let num_check = self.num_automorphisms.min(64);
        let nv = self.num_vertices as usize;

        for i in 0..num_check as usize {
            let automorphism = &self.automorphisms[i * nv..(i + 1) * nv];
            let mut automorphism_useful = true;
            let mut j = self.node_stack.len() as HighsInt - 2;
            while j >= self.first_path_depth {
                let fix_pos = self.vertex_position[self.node_stack[j as usize].last_distiguished as usize] as usize;

                if automorphism[fix_pos] != self.vertex_ground_set[fix_pos] {
                    automorphism_useful = false;
                    break;
                }
                j -= 1;
            }

            if !automorphism_useful {
                continue;
            }

            if automorphism[self.vertex_position[vertex as usize] as usize] < vertex {
                return false;
            }
        }

        true
    }

    fn determine_next_to_distinguish(&mut self) -> bool {
        let curr_node = *self.node_stack.last().unwrap();
        self.distinguish_cands.clear();
        let cell_start = curr_node.target_cell as usize;
        let cell_end = self.current_partition_links[curr_node.target_cell as usize] as usize;

        if curr_node.last_distiguished == -1 {
            // std::min_element: the first smallest
            let mut best = cell_start;
            for k in cell_start + 1..cell_end {
                if self.current_partition[k] < self.current_partition[best] {
                    best = k;
                }
            }
            self.distinguish_cands.push(best);
        } else {
            if self.node_stack.len() as HighsInt > self.first_path_depth {
                for k in cell_start..cell_end {
                    let v = self.current_partition[k];
                    if v > curr_node.last_distiguished && self.check_stored_automorphism(v) {
                        self.distinguish_cands.push(k);
                    }
                }
            } else {
                for k in cell_start..cell_end {
                    let v = self.current_partition[k];
                    if v > curr_node.last_distiguished {
                        let orbit = self.get_orbit(v);
                        if self.vertex_ground_set[orbit as usize] == v {
                            self.distinguish_cands.push(k);
                        }
                    }
                }
            }
            if self.distinguish_cands.is_empty() {
                return false;
            }
            let mut best = 0usize;
            for k in 1..self.distinguish_cands.len() {
                if self.current_partition[self.distinguish_cands[k]] < self.current_partition[self.distinguish_cands[best]]
                {
                    best = k;
                }
            }
            self.distinguish_cands.swap(0, best);
            self.distinguish_cands.truncate(1);
        }

        true
    }

    fn distinguish_vertex(&mut self, target_cell: HighsInt) -> bool {
        debug_assert!(self.distinguish_cands.len() == 1);
        let target_cell_end = self.current_partition_links[target_cell as usize];
        let new_cell = target_cell_end - 1;
        self.current_partition.swap(self.distinguish_cands[0], new_cell as usize);
        self.node_stack.last_mut().unwrap().last_distiguished = self.current_partition[new_cell as usize];

        if !self.split_cell(target_cell, new_cell) {
            return false;
        }

        self.update_cell_membership(new_cell, new_cell, true);

        true
    }

    fn backtrack(&mut self, backtrack_stack_new_end: HighsInt, backtrack_stack_end: HighsInt) {
        // we always backtrack from a leaf node, a discrete partition, so the
        // hash contributions need not be remembered: they are the identity
        // for each position and all new cells are on the cell creation stack
        let mut stack_pos = backtrack_stack_end - 1;
        while stack_pos >= backtrack_stack_new_end {
            let cell = self.cell_creation_stack[stack_pos as usize];
            // look up the cell start of the preceding cell with link compression
            let new_start = self.get_cell_start(cell - 1);
            let curr_end = self.current_partition_links[cell as usize];
            self.current_partition_links[cell as usize] = new_start;
            self.current_partition_links[new_start as usize] = curr_end;
            stack_pos -= 1;
        }
    }

    fn cleanup_backtrack(&mut self, cell_creation_stack_pos: HighsInt) {
        let mut stack_pos = self.cell_creation_stack.len() as HighsInt - 1;
        while stack_pos >= cell_creation_stack_pos {
            let cell = self.cell_creation_stack[stack_pos as usize];

            let cell_start = self.get_cell_start(cell);
            let cell_end = self.current_partition_links[cell_start as usize];

            let mut v = cell;
            while v < cell_end && self.vertex_to_cell[self.current_partition[v as usize] as usize] == cell {
                self.update_cell_membership(v, cell_start, false);
                v += 1;
            }
            stack_pos -= 1;
        }

        self.cell_creation_stack.truncate(cell_creation_stack_pos as usize);
    }

    fn get_cell_start(&mut self, mut pos: HighsInt) -> HighsInt {
        let mut start_pos = self.current_partition_links[pos as usize];
        if start_pos > pos {
            return pos;
        }
        if self.current_partition_links[start_pos as usize] < start_pos {
            loop {
                self.link_compression_stack.push(pos);
                pos = start_pos;
                start_pos = self.current_partition_links[start_pos as usize];
                if self.current_partition_links[start_pos as usize] >= start_pos {
                    break;
                }
            }

            while let Some(k) = self.link_compression_stack.pop() {
                self.current_partition_links[k as usize] = start_pos;
            }
        }

        start_pos
    }

    fn create_node(&mut self) {
        self.node_stack.push(Node {
            stack_start: self.cell_creation_stack.len() as HighsInt,
            certificate_end: self.curr_node_certificate.len() as HighsInt,
            target_cell: -1,
            last_distiguished: -1,
        });
    }

    pub fn load_model_as_graph(&mut self, model: &HighsLp, epsilon: f64) {
        self.model = model as *const HighsLp;
        self.num_col = model.num_col_;
        self.num_row = model.num_row_;
        self.num_vertices = self.num_row + self.num_col;
        let num_col = self.num_col as usize;
        let num_row = self.num_row as usize;
        let nv = self.num_vertices as usize;

        self.cell_in_refinement_queue.resize(nv, 0);
        self.vertex_to_cell.resize(nv, 0);
        self.refinement_queue.reserve(nv);
        self.curr_node_certificate.reserve(nv);

        // MatrixColumn {cost, lb, ub, integral, len} and MatrixRow {lb, ub, len}
        let mut column_set: HighsHashTable<[u32; 5], HighsInt> = HighsHashTable::default();
        let mut row_set: HighsHashTable<[u32; 3], HighsInt> = HighsHashTable::default();
        let mut coloring = HighsMatrixColoring::new(epsilon);
        self.edge_buffer.resize(nv, (0, 0));
        // set up row and column based incidence matrix
        let num_nz = model.a_matrix_.index_.len();
        self.g_edge.resize(2 * num_nz, (0, 0));
        for (k, &row_index) in model.a_matrix_.index_.iter().enumerate() {
            self.g_edge[k] = (row_index + self.num_col, 0);
        }

        self.g_start.resize(nv + 1, 0);
        self.g_start[..model.a_matrix_.start_.len()].copy_from_slice(&model.a_matrix_.start_);

        // set up the column colors and count row sizes
        let mut row_sizes: Vec<HighsInt> = vec![0; num_row];
        for i in 0..num_col {
            for j in self.g_start[i] as usize..self.g_start[i + 1] as usize {
                self.g_edge[j].1 = coloring.color(model.a_matrix_.value_[j]);
                row_sizes[model.a_matrix_.index_[j] as usize] += 1;
            }
        }

        // next set up the row starts using the computed row sizes
        let mut offset = num_nz as HighsInt;
        for i in 0..num_row {
            self.g_start[num_col + i] = offset;
            offset += row_sizes[i];
        }
        self.g_start[num_col + num_row] = offset;

        self.g_end = self.g_start[1..].to_vec();

        // finally add the nonzeros to the row major matrix
        for i in 0..num_col {
            for j in self.g_start[i] as usize..self.g_start[i + 1] as usize {
                let row = model.a_matrix_.index_[j] as usize;
                let ar_pos = (self.g_start[num_col + row + 1] - row_sizes[row]) as usize;
                row_sizes[row] -= 1;
                self.g_edge[ar_pos].0 = i as HighsInt;
                self.g_edge[ar_pos].1 = self.g_edge[j].1;
            }
        }

        // give each column a number that is distinct based on its bounds,
        // cost and integrality, the same for columns that agree on them
        let mut index_offset = self.num_col + 1;
        for i in 0..num_col {
            let matrix_col: [u32; 5] = [
                coloring.color(model.col_cost_[i]),
                coloring.color(model.col_lower_[i]),
                coloring.color(model.col_upper_[i]),
                model.integrality_[i] as u8 as u32,
                (self.g_start[i + 1] - self.g_start[i]) as u32,
            ];

            let mut column_cell = *column_set.index_mut(&matrix_col);

            if column_cell == 0 {
                column_cell = column_set.size() as HighsInt;
                if model.col_lower_[i] != 0.0
                    || model.col_upper_[i] != 1.0
                    || model.integrality_[i] == HighsVarType::kContinuous
                {
                    column_cell += index_offset;
                }
                *column_set.index_mut(&matrix_col) = column_cell;
            }

            self.vertex_to_cell[i] = column_cell;
        }

        index_offset = 2 * self.num_col + 1;
        for i in 0..num_row {
            let matrix_row: [u32; 3] = [
                coloring.color(model.row_lower_[i]),
                coloring.color(model.row_upper_[i]),
                (self.g_start[num_col + i + 1] - self.g_start[num_col + i]) as u32,
            ];

            let mut row_cell = *row_set.index_mut(&matrix_row);

            if row_cell == 0 {
                row_cell = row_set.size() as HighsInt;
                *row_set.index_mut(&matrix_row) = row_cell;
            }

            self.vertex_to_cell[num_col + i] = index_offset + row_cell;
        }

        // set up the initial partition array, sorted by the cell numbers
        self.current_partition = (0..nv as HighsInt).collect();
        {
            let v2c = &self.vertex_to_cell;
            pdqsort_by(&mut self.current_partition, |&v1, &v2| v2c[v1 as usize] < v2c[v2 as usize]);
        }

        // now set up partition links and correct vertex_to_cell to the cell
        // index
        self.current_partition_links.resize(nv, 0);
        let mut cell_start: HighsInt = 0;
        let mut cell_number: HighsInt = 0;
        for i in 0..nv {
            let vertex = self.current_partition[i] as usize;
            // a different cell number is the start of a new cell
            if cell_number != self.vertex_to_cell[vertex] {
                cell_number = self.vertex_to_cell[vertex];
                self.current_partition_links[cell_start as usize] = i as HighsInt;
                cell_start = i as HighsInt;
            }

            self.vertex_to_cell[vertex] = cell_start;
            self.current_partition_links[i] = cell_start;
        }

        // the link of the last started cell points past the end
        self.current_partition_links[cell_start as usize] = self.num_vertices;
    }

    fn dump_current_graph(&self) -> GraphTriplets {
        let mut graph_triplets = GraphTriplets::default();

        for i in 0..self.num_col as usize {
            let col_cell = self.vertex_to_cell[i];
            for j in self.g_start[i] as usize..self.g_end[i] as usize {
                let (dst, color) = self.g_edge[j];
                graph_triplets.insert_key((self.vertex_to_cell[dst as usize], col_cell, color));
            }
            for j in self.g_end[i] as usize..self.g_start[i + 1] as usize {
                let (dst, color) = self.g_edge[j];
                graph_triplets.insert_key((dst, col_cell, color));
            }
        }

        graph_triplets
    }

    fn switch_to_next_node(&mut self, backtrack_depth: HighsInt) {
        let mut stack_end = self.cell_creation_stack.len() as HighsInt;
        // we need to backtrack the datastructures
        self.node_stack.resize(backtrack_depth as usize, Node::default());
        if backtrack_depth == 0 {
            return;
        }
        loop {
            let curr_node = *self.node_stack.last().unwrap();
            self.backtrack(curr_node.stack_start, stack_end);
            stack_end = curr_node.stack_start;
            self.first_path_depth = (self.node_stack.len() as HighsInt).min(self.first_path_depth);
            self.best_path_depth = (self.node_stack.len() as HighsInt).min(self.best_path_depth);
            self.first_leave_prefix_len = curr_node.certificate_end.min(self.first_leave_prefix_len);
            self.best_leave_prefix_len = curr_node.certificate_end.min(self.best_leave_prefix_len);
            self.curr_node_certificate.truncate(curr_node.certificate_end as usize);
            if !self.determine_next_to_distinguish() {
                self.node_stack.pop();
                if self.node_stack.is_empty() {
                    break;
                }
                continue;
            }

            // cleanup backtrack with the final stack_end, so that all hashes
            // are up to date and the link arrays contain no chains anymore
            self.cleanup_backtrack(stack_end);
            let target_cell = self.node_stack.last().unwrap().target_cell;

            if !self.distinguish_vertex(target_cell) {
                // the certificate value of the next vertex is
                // lexicographically larger than that of the best leave
                self.node_stack.pop();
                if self.node_stack.is_empty() {
                    break;
                }
                continue;
            }

            if !self.partition_refinement() {
                stack_end = self.cell_creation_stack.len() as HighsInt;
                continue;
            }

            self.create_node();
            break;
        }
    }

    fn compare_current_graph(&self, other_graph: &GraphTriplets, wrong_cell: &mut HighsInt) -> bool {
        for i in 0..self.num_col as usize {
            let col_cell = self.vertex_to_cell[i];

            for j in self.g_start[i] as usize..self.g_end[i] as usize {
                let (dst, color) = self.g_edge[j];
                if !other_graph.contains(&(self.vertex_to_cell[dst as usize], col_cell, color)) {
                    // the cell whose neighbourhood does not match: hashing
                    // should have detected it, unless a hash collision hid it;
                    // backtracking goes to the last time this cell was targeted
                    *wrong_cell = col_cell;
                    return false;
                }
            }
            for j in self.g_end[i] as usize..self.g_start[i + 1] as usize {
                let (dst, color) = self.g_edge[j];
                if !other_graph.contains(&(dst, col_cell, color)) {
                    *wrong_cell = col_cell;
                    return false;
                }
            }
        }

        true
    }

    fn is_from_binary_column(&self, pos: HighsInt) -> bool {
        if pos >= self.num_active_cols {
            return false;
        }

        let col = self.current_partition[pos as usize] as usize;
        let model = self.model();

        if model.col_lower_[col] != 0.0
            || model.col_upper_[col] != 1.0
            || model.integrality_[col] == HighsVarType::kContinuous
        {
            return false;
        }

        true
    }

    fn compute_component_data(&mut self, symmetries: &HighsSymmetries) -> ComponentData {
        let nac = self.num_active_cols as usize;
        let num_perms = symmetries.num_perms as usize;
        let mut cd = ComponentData {
            components: HighsDisjointSets::default(),
            component_starts: Vec::new(),
            component_sets: Vec::new(),
            component_num_orbits: Vec::new(),
            component_number: Vec::new(),
            perm_component_starts: Vec::new(),
            perm_components: Vec::new(),
            first_unfixed: vec![-1; num_perms],
            num_unfixed: vec![0; num_perms],
        };

        cd.components.reset(self.num_active_cols);
        for i in 0..num_perms {
            let perm = &symmetries.permutations[i * nac..(i + 1) * nac];

            for j in 0..nac {
                if perm[j] != self.vertex_ground_set[j] {
                    let pos = self.vertex_position[perm[j] as usize];
                    cd.num_unfixed[i] += 1;
                    if cd.first_unfixed[i] != -1 {
                        cd.components.merge(cd.first_unfixed[i], pos);
                    } else {
                        cd.first_unfixed[i] = pos;
                    }
                }
            }
        }

        cd.component_sets = self.vertex_ground_set[..nac].to_vec();
        {
            let components = &mut cd.components;
            let vp = &self.vertex_position;
            pdqsort_by(&mut cd.component_sets, |&u, &v| {
                let u_comp = components.get_set(vp[u as usize]);
                let v_comp = components.get_set(vp[v as usize]);
                (components.get_set_size(u_comp) == 1, u_comp) < (components.get_set_size(v_comp) == 1, v_comp)
            });
        }

        let mut current_component: HighsInt = -1;
        let mut curr_component_orbits: HighsHashTable<HighsInt> = HighsHashTable::default();
        for i in 0..nac {
            let comp = cd.components.get_set(self.vertex_position[cd.component_sets[i] as usize]);
            if cd.components.get_set_size(comp) == 1 {
                break;
            }
            if comp != current_component {
                current_component = comp;
                cd.component_starts.push(i as HighsInt);
                cd.component_number.push(current_component);
                cd.component_num_orbits.push(0);
                curr_component_orbits.clear();
            }

            let orbit = self.get_orbit(cd.component_sets[i]);
            if curr_component_orbits.insert_key(orbit) {
                *cd.component_num_orbits.last_mut().unwrap() += 1;
            }
        }

        cd.perm_components.reserve(num_perms);

        for i in 0..num_perms {
            if cd.first_unfixed[i] == -1 {
                continue;
            }
            cd.perm_components.push(i as HighsInt);
        }

        {
            let components = &mut cd.components;
            let fu = &cd.first_unfixed;
            let nu = &cd.num_unfixed;
            pdqsort_by(&mut cd.perm_components, |&i, &j| {
                let seti = components.get_set(fu[i as usize]);
                let setj = components.get_set(fu[j as usize]);
                (seti, nu[i as usize]) < (setj, nu[j as usize])
            });
        }

        current_component = -1;

        let num_used_perms = cd.perm_components.len();

        for i in 0..num_used_perms {
            let p = cd.perm_components[i] as usize;
            let comp = cd.components.get_set(cd.first_unfixed[p]);
            if comp != current_component {
                current_component = comp;
                cd.perm_component_starts.push(i as HighsInt);
            }
        }

        debug_assert!(cd.perm_component_starts.len() == cd.component_starts.len());
        cd.perm_component_starts.push(num_used_perms as HighsInt);

        cd.component_starts.push(self.num_active_cols);

        cd
    }

    fn is_full_orbitope(&self, cd: &ComponentData, component: HighsInt, symmetries: &mut HighsSymmetries) -> bool {
        let c = component as usize;
        let component_size = cd.component_starts[c + 1] - cd.component_starts[c];
        if component_size == 1 {
            return false;
        }
        let model = self.model();
        let nac = self.num_active_cols as usize;

        // check that the component acts only on binary variables
        for i in cd.component_starts[c]..cd.component_starts[c + 1] {
            let col = cd.component_sets[i as usize] as usize;
            if model.integrality_[col] == HighsVarType::kContinuous
                || model.col_lower_[col] != 0.0
                || model.col_upper_[col] != 1.0
            {
                return false;
            }
        }

        // the number of unfixed variables in the first permutation is even
        let p0 = cd.perm_components[cd.perm_component_starts[c] as usize] as usize;
        if cd.num_unfixed[p0] & 1 != 0 {
            return false;
        }

        // the other permutations of the component have as many unfixed
        // variables as the first one
        for k in cd.perm_component_starts[c] + 1..cd.perm_component_starts[c + 1] {
            let p = cd.perm_components[k as usize] as usize;
            if cd.num_unfixed[p] != cd.num_unfixed[p0] {
                return false;
            }
        }

        // all unfixed variables of a permutation are in two cycles, each of
        // which defines a row of the orbitope
        let orbitope_num_rows = cd.num_unfixed[p0] >> 1;

        // the component size is the number of orbits times their size
        let orbitope_orbit_size = component_size / orbitope_num_rows;
        if orbitope_orbit_size * orbitope_num_rows != component_size {
            return false;
        }

        // the number of permutations is n-1 for orbits of size n
        let component_num_perms = cd.perm_component_starts[c + 1] - cd.perm_component_starts[c];
        if component_num_perms != orbitope_orbit_size - 1 {
            return false;
        }

        // set up the first two columns of the orbitope matrix from the first
        // permutation
        let mut orbitope_matrix = HighsOrbitopeMatrix::default();
        orbitope_matrix.matrix.resize(component_size as usize, -1);
        orbitope_matrix.num_rows = orbitope_num_rows;
        orbitope_matrix.row_length = orbitope_orbit_size;
        let nr = orbitope_num_rows as usize;

        let mut perm_off = p0 * nac;
        let mut col_set: HighsHashTable<HighsInt> = HighsHashTable::default();
        let mut m: HighsInt = 0;
        for j in 0..nac {
            let perm = &symmetries.permutations[perm_off..perm_off + nac];
            let j_image_pos = self.vertex_position[perm[j] as usize];
            if j_image_pos as usize <= j {
                continue;
            }
            if m == orbitope_num_rows {
                return false;
            }

            // the permutation should consist of two cycles
            if perm[j_image_pos as usize] != self.vertex_ground_set[j] {
                return false;
            }

            orbitope_matrix.matrix[m as usize] = self.vertex_ground_set[j];
            orbitope_matrix.matrix[nr + m as usize] = perm[j];

            // each variable of the orbitope matrix occurs only once
            if !col_set.insert_key(self.vertex_ground_set[j]) {
                return false;
            }
            if !col_set.insert_key(perm[j]) {
                return false;
            }
            m += 1;
        }

        let mut num_cols_added: HighsInt = 2;
        let mut tried_left_extension = false;

        while num_cols_added < orbitope_matrix.row_length {
            if col_set.size() != (num_cols_added * orbitope_matrix.num_rows) as i64 {
                return false;
            }

            let this_col = num_cols_added as usize * nr;
            let mut prev_col = (num_cols_added - 1) as usize * nr;

            let mut found_cand = false;
            let mut perm: Option<usize>;

            loop {
                let move_pos = self.vertex_position[orbitope_matrix.matrix[prev_col] as usize] as usize;
                perm = None;

                for k in cd.perm_component_starts[c] + 1..cd.perm_component_starts[c + 1] {
                    let p = cd.perm_components[k as usize] as usize;
                    perm_off = p * nac;
                    perm = Some(perm_off);
                    let image = symmetries.permutations[perm_off + move_pos];

                    if image != self.vertex_ground_set[move_pos] && !col_set.contains(&image) {
                        found_cand = true;
                        break;
                    }
                }

                if !found_cand && !tried_left_extension {
                    // failing to extend the last column directly after setting
                    // up the first two, try to extend column zero instead
                    prev_col = 0;
                    tried_left_extension = true;
                    continue;
                }

                break;
            }

            if !found_cand {
                return false;
            }
            let perm_off = perm.unwrap();
            let perm = &symmetries.permutations[perm_off..perm_off + nac];

            for j in 0..nr {
                let next_vertex = perm[self.vertex_position[orbitope_matrix.matrix[prev_col + j] as usize] as usize];

                orbitope_matrix.matrix[this_col + j] = next_vertex;

                // check that this is a two cycle
                if perm[self.vertex_position[next_vertex as usize] as usize] != orbitope_matrix.matrix[prev_col + j] {
                    return false;
                }

                if !col_set.insert_key(next_vertex) {
                    return false;
                }
            }

            num_cols_added += 1;
        }

        if col_set.size() != component_size as i64 {
            return false;
        }

        let idx = symmetries.orbitopes.len() as HighsInt;
        for &col in orbitope_matrix.matrix.iter() {
            symmetries.column_to_orbitope.insert(col, idx);
        }

        symmetries.orbitopes.push(orbitope_matrix);

        true
    }

    pub fn initialize_detection(&mut self) -> bool {
        self.initialize_hash_values();
        self.partition_refinement();
        self.remove_fix_points();
        self.num_active_cols != 0
    }

    /// `recordAutomorphism`, with the leave partition taken out of `self`.
    fn record_automorphism(
        &mut self,
        leave_partition: &[HighsInt],
        symmetries: &mut HighsSymmetries,
        max_perms: HighsInt,
        path_depth: HighsInt,
        backtrack_depth: &mut HighsInt,
    ) -> bool {
        let k = (self.num_automorphisms & 63) as usize;
        self.num_automorphisms += 1;
        let nv = self.num_vertices as usize;
        let base = k * nv;
        for i in 0..nv {
            let pos = self.vertex_position[self.current_partition[i] as usize] as usize;
            self.automorphisms[base + pos] = leave_partition[i];
        }

        let mut report = false;
        for i in 0..nv {
            let pi = self.automorphisms[base + i];
            let gi = self.vertex_ground_set[i];
            if self.merge_orbits(pi, gi) && (i as HighsInt) < self.num_active_cols {
                debug_assert!(pi < self.num_col);
                report = true;
            }
        }

        if report {
            let nac = self.num_active_cols as usize;
            symmetries.permutations.extend_from_slice(&self.automorphisms[base..base + nac]);
            symmetries.num_perms += 1;
            if symmetries.num_perms == max_perms {
                return true;
            }
        }

        *backtrack_depth = (*backtrack_depth).min(path_depth);
        false
    }

    pub fn run(&mut self, symmetries: &mut HighsSymmetries, timer: Option<&HighsTimer>, time_limit: f64) {
        debug_assert!(self.num_active_cols != 0);
        self.initialize_ground_set();
        self.curr_node_certificate.clear();
        self.cell_creation_stack.clear();
        self.create_node();
        let max_perms = 64000000 / self.num_active_cols;
        let worker_deque = HighsTaskExecutor::get_this_worker_deque();
        while !self.node_stack.is_empty() {
            // stop if the task was cancelled, e.g. if the MIP solver returned
            // before finishing symmetry detection, or if the time limit is
            // reached
            worker_deque.check_interrupt();
            if let Some(t) = timer {
                if t.read(0) >= time_limit {
                    break;
                }
            }
            let target_cell = self.select_target_cell();
            if target_cell == -1 {
                if self.first_leave_partition.is_empty() {
                    self.first_leave_partition = self.current_partition.clone();
                    self.first_leave_certificate = self.curr_node_certificate.clone();
                    self.best_leave_certificate = self.curr_node_certificate.clone();
                    self.first_leave_graph = self.dump_current_graph();
                    self.first_path_depth = self.node_stack.len() as HighsInt;
                    self.best_path_depth = self.node_stack.len() as HighsInt;
                    self.first_leave_prefix_len = self.curr_node_certificate.len() as HighsInt;
                    self.best_leave_prefix_len = self.curr_node_certificate.len() as HighsInt;

                    let mut backtrack_depth = self.first_path_depth - 1;
                    while backtrack_depth > 0
                        && !self.is_from_binary_column(self.node_stack[backtrack_depth as usize - 1].target_cell)
                    {
                        backtrack_depth -= 1;
                    }
                    self.switch_to_next_node(backtrack_depth);
                } else {
                    let mut wrong_cell: HighsInt = -1;
                    let mut backtrack_depth = self.node_stack.len() as HighsInt - 1;
                    let cur = self.curr_node_certificate.len() as HighsInt;
                    debug_assert!(self.curr_node_certificate.len() == self.first_leave_certificate.len());
                    if self.first_leave_prefix_len == cur || self.best_leave_prefix_len == cur {
                        if self.first_leave_prefix_len == cur
                            && self.compare_current_graph(&self.first_leave_graph, &mut wrong_cell)
                        {
                            let leave = std::mem::take(&mut self.first_leave_partition);
                            let stop = self.record_automorphism(
                                &leave,
                                symmetries,
                                max_perms,
                                self.first_path_depth,
                                &mut backtrack_depth,
                            );
                            self.first_leave_partition = leave;
                            if stop {
                                break;
                            }
                        } else if !self.best_leave_partition.is_empty()
                            && self.best_leave_prefix_len == cur
                            && self.compare_current_graph(&self.best_leave_graph, &mut wrong_cell)
                        {
                            let leave = std::mem::take(&mut self.best_leave_partition);
                            let stop = self.record_automorphism(
                                &leave,
                                symmetries,
                                max_perms,
                                self.best_path_depth,
                                &mut backtrack_depth,
                            );
                            self.best_leave_partition = leave;
                            if stop {
                                break;
                            }
                        } else if self.best_leave_prefix_len < cur
                            && self.curr_node_certificate[self.best_leave_prefix_len as usize]
                                > self.best_leave_certificate[self.best_leave_prefix_len as usize]
                        {
                            // the certificate value is lexicographically above
                            // the smallest one seen so far, so we might be able
                            // to backtrack to a higher level
                            let mut possible_backtrack_depth = self.first_path_depth - 1;
                            while self.node_stack[possible_backtrack_depth as usize].certificate_end
                                <= self.best_leave_prefix_len
                            {
                                possible_backtrack_depth += 1;
                            }

                            backtrack_depth = possible_backtrack_depth.min(backtrack_depth);
                        } else {
                            // a hash collision, now detected by the graph
                            // comparison, which returned the cell whose
                            // neighbourhood mismatched: backtrack to the last
                            // time that cell was targeted
                            let mut possible_backtrack_depth = backtrack_depth;
                            while possible_backtrack_depth >= 0 {
                                if self.node_stack[possible_backtrack_depth as usize].target_cell == wrong_cell {
                                    backtrack_depth = possible_backtrack_depth;
                                    break;
                                }
                                possible_backtrack_depth -= 1;
                            }
                        }
                    } else {
                        // the leave has a lexicographically smaller certificate
                        // value than the current best leave
                        self.best_leave_certificate = self.curr_node_certificate.clone();
                        self.best_leave_graph = self.dump_current_graph();
                        self.best_leave_partition = self.current_partition.clone();
                        self.best_path_depth = self.node_stack.len() as HighsInt;
                        self.best_leave_prefix_len = self.curr_node_certificate.len() as HighsInt;
                    }

                    self.switch_to_next_node(backtrack_depth);
                }
            } else {
                self.node_stack.last_mut().unwrap().target_cell = target_cell;
                let success = self.determine_next_to_distinguish();
                debug_assert!(success);
                if !self.distinguish_vertex(target_cell) {
                    self.switch_to_next_node(self.node_stack.len() as HighsInt - 1);
                    continue;
                }
                if !self.partition_refinement() {
                    self.switch_to_next_node(self.node_stack.len() as HighsInt);
                    continue;
                }

                self.create_node();
            }
        }

        symmetries.num_generators = symmetries.num_perms;
        if symmetries.num_perms > 0 {
            self.vertex_position.resize(self.num_col as usize, 0);

            let component_data = self.compute_component_data(symmetries);
            let num_components = component_data.num_components();

            for i in 0..num_components {
                if component_data.component_size(i) == 1 {
                    continue;
                }

                self.is_full_orbitope(&component_data, i, symmetries);
            }

            let nac = self.num_active_cols as usize;
            let mut deleted_perms: HighsHashTable<HighsInt> = HighsHashTable::default();
            for p in 0..symmetries.num_perms as usize {
                let perm = &symmetries.permutations[p * nac..(p + 1) * nac];
                for i in 0..nac {
                    if perm[i] != self.vertex_ground_set[i] && symmetries.column_to_orbitope.find(&perm[i]).is_some() {
                        deleted_perms.insert_key(p as HighsInt);
                        break;
                    }
                }
            }

            // check which columns have non-trivial orbits
            let mut num_fixed: HighsInt = 0;
            for i in 0..nac {
                let g = self.vertex_ground_set[i];
                let orbit = self.get_orbit(g);
                if self.orbit_size[orbit as usize] == 1 || symmetries.column_to_orbitope.find(&g).is_some() {
                    self.vertex_position[g as usize] = -1;
                    self.vertex_ground_set[i] = -1;
                    num_fixed += 1;
                }
            }

            if num_fixed != 0 {
                // compress the symmetries and the ground set to the unfixed
                // columns not handled by full orbitopes
                let total = symmetries.num_perms as usize;
                let mut out = 0usize;
                for p in 0..total {
                    if !deleted_perms.contains(&(p as HighsInt)) {
                        for i in 0..nac {
                            if self.vertex_ground_set[i] == -1 {
                                continue;
                            }
                            symmetries.permutations[out] = symmetries.permutations[p * nac + i];
                            out += 1;
                        }
                    } else {
                        symmetries.num_perms -= 1;
                    }
                }

                let mut out_pos = 0usize;
                for i in 0..nac {
                    if self.vertex_ground_set[i] == -1 {
                        continue;
                    }

                    self.vertex_ground_set[out_pos] = self.vertex_ground_set[i];
                    self.vertex_position[self.vertex_ground_set[out_pos] as usize] = out_pos as HighsInt;
                    out_pos += 1;
                }

                self.num_active_cols -= num_fixed;
                debug_assert!(out == (symmetries.num_perms * self.num_active_cols) as usize);
            }

            self.vertex_ground_set.truncate(self.num_active_cols as usize);
            symmetries.permutation_columns = std::mem::take(&mut self.vertex_ground_set);
            symmetries.column_position = std::mem::take(&mut self.vertex_position);
            symmetries
                .permutations
                .resize((symmetries.num_perms * self.num_active_cols) as usize, 0);
        }
    }
}

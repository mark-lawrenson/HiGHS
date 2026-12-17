//! Port of `highs/presolve/HighsPostsolveStack.cpp`, `highs/presolve/HighsPostsolveStack.h`.
//!
//! The C++ nests these types in `presolve::HighsPostsolveStack`; here they sit
//! at module level. A reduction is pushed onto `reduction_values` as the bytes
//! of a `Copy` record, exactly as the C++ memcpys it, and popped in reverse.
//!
//! The C++ templates over `HighsMatrixSlice<StorageFormat>` take any iterator
//! of (index, value) pairs here.
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::io::highs_io::highs_log_user;
use crate::lp_data::h_const::*;
use crate::lp_data::h_struct::{HighsBasis, HighsSolution};
use crate::lp_data::highs_options::HighsOptions;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_data_stack::HighsDataStack;
use crate::util::highs_int::HighsInt;
use crate::util::highs_type::HighsBool;
use crate::util::highs_utils::fractionality;

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum OrigRowType {
    #[default]
    kOriginal,
    kCut,
    kAppended,
}

#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RowType {
    #[default]
    kGeq,
    kLeq,
    kEq,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Nonzero {
    pub index: HighsInt,
    pub value: f64,
}

impl Nonzero {
    pub fn new(index: HighsInt, value: f64) -> Self {
        Nonzero { index, value }
    }
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct FmeRowHeader {
    pub row: HighsInt,
    pub row_lower: f64,
    pub row_upper: f64,
}

/// `FmeRowData<RowStorageFormat>`: a row header and the row's nonzeros.
#[derive(Clone, Debug)]
pub struct FmeRowData<S> {
    pub header: FmeRowHeader,
    pub row_vec: S,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct FmeStepHeader {
    pub col_lower: f64,
    pub col_upper: f64,
    pub col: HighsInt,
    pub num_plus: HighsInt,
    pub num_minus: HighsInt,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct FmeDescendant {
    pub row: HighsInt,
    pub scale_factor: f64,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct FmeNewRow {
    pub row: HighsInt,
    pub plus_parent_idx: HighsInt,
    pub minus_parent_idx: HighsInt,
}

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct FmeAncestryEntry {
    pub step: HighsInt,
    pub parent_row_index: HighsInt,
    pub scale: f64,
    pub is_minus: bool,
}

#[derive(Clone, Debug, Default)]
pub struct FmeBlockStep {
    pub header: FmeStepHeader,
    pub new_rows: Vec<FmeNewRow>,
}

/// transform a column x by a linear mapping with a new column x'.
/// I.e. substitute x = a * x' + b
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LinearTransform {
    pub scale: f64,
    pub constant: f64,
    pub col: HighsInt,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FourierMotzkinObjCol {
    pub offset: f64,
    pub col: HighsInt,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FreeColSubstitution {
    pub rhs: f64,
    pub col_cost: f64,
    pub row: HighsInt,
    pub col: HighsInt,
    pub row_type: RowType,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DoubletonEquation {
    pub coef: f64,
    pub coef_subst: f64,
    pub rhs: f64,
    pub subst_lower: f64,
    pub subst_upper: f64,
    pub subst_cost: f64,
    pub row: HighsInt,
    pub col_subst: HighsInt,
    pub col: HighsInt,
    pub lower_tightened: bool,
    pub upper_tightened: bool,
    pub row_type: RowType,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EqualityRowAddition {
    pub row: HighsInt,
    pub added_eq_row: HighsInt,
    pub eq_row_scale: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EqualityRowAdditions {
    pub added_eq_row: HighsInt,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SingletonRow {
    pub coef: f64,
    pub row: HighsInt,
    pub col: HighsInt,
    pub col_lower_tightened: bool,
    pub col_upper_tightened: bool,
}

/// column fixed to lower or upper bound
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FixedCol {
    pub fix_value: f64,
    pub col_cost: f64,
    pub col: HighsInt,
    pub fix_type: HighsBasisStatus,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RedundantRow {
    pub row: HighsInt,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ImpliedEquation {
    pub row: HighsInt,
    pub at_lower: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ForcingRow {
    pub side: f64,
    pub row: HighsInt,
    pub row_type: RowType,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ForcingColumn {
    pub col_cost: f64,
    pub col_bound: f64,
    pub col: HighsInt,
    pub at_infinite_upper: bool,
    pub col_integral: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ForcingColumnRemovedRow {
    pub rhs: f64,
    pub row: HighsInt,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DuplicateRow {
    pub duplicate_row_scale: f64,
    pub duplicate_row: HighsInt,
    pub row: HighsInt,
    pub row_lower_tightened: bool,
    pub row_upper_tightened: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct DuplicateColumn {
    pub col_scale: f64,
    pub col_lower: f64,
    pub col_upper: f64,
    pub duplicate_col_lower: f64,
    pub duplicate_col_upper: f64,
    pub col: HighsInt,
    pub duplicate_col: HighsInt,
    pub col_integral: bool,
    pub duplicate_col_integral: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ZeroObjSingletonContinuousCol {
    pub orig_row_lower: f64,
    pub orig_row_upper: f64,
    pub new_row_lb: f64,
    pub new_row_ub: f64,
    pub lb: f64,
    pub ub: f64,
    pub coef: f64,
    pub col: HighsInt,
    pub row: HighsInt,
}

/// tags for reduction
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReductionType {
    kLinearTransform,
    kFreeColSubstitution,
    kDoubletonEquation,
    kEqualityRowAddition,
    kEqualityRowAdditions,
    kSingletonRow,
    kFixedCol,
    kRedundantRow,
    kImpliedEquation,
    kForcingRow,
    kForcingColumn,
    kForcingColumnRemovedRow,
    kDuplicateRow,
    kDuplicateColumn,
    kZeroObjSingletonContinuousCol,
    kFourierMotzkinBlock,
    kFourierMotzkinObjCol,
}

#[derive(Clone, Debug, Default)]
pub struct FmeParentRow {
    pub header: FmeRowHeader,
    pub coef: f64,
    pub entries: Vec<Nonzero>,
    pub descendants: Vec<FmeDescendant>,
}

#[derive(Clone, Debug, Default)]
pub struct FmeStepData {
    pub header: FmeStepHeader,
    pub plus_rows: Vec<FmeParentRow>,
    pub minus_rows: Vec<FmeParentRow>,
    pub new_rows: Vec<FmeNewRow>,
}

#[derive(Clone, Debug)]
pub struct HighsPostsolveStack {
    pub debug_prev_numreductions: usize,
    pub debug_prev_col_lower: f64,
    pub debug_prev_col_upper: f64,
    pub debug_prev_row_lower: f64,
    pub debug_prev_row_upper: f64,

    pub reduction_values: HighsDataStack,
    pub reductions: Vec<(ReductionType, usize)>,
    pub orig_col_index: Vec<HighsInt>,
    pub orig_row_index: Vec<HighsInt>,
    pub orig_row_type: Vec<OrigRowType>,
    pub linearly_transformable: Vec<HighsBool>,

    pub row_values: Vec<Nonzero>,
    pub col_values: Vec<Nonzero>,
    pub orig_num_col: HighsInt,
    pub orig_num_row: HighsInt,
    pub num_appended_rows: HighsInt,
    pub next_row_index: HighsInt,
    pub next_col_index: HighsInt,
}

impl Default for HighsPostsolveStack {
    fn default() -> Self {
        HighsPostsolveStack {
            debug_prev_numreductions: 0,
            debug_prev_col_lower: 0.0,
            debug_prev_col_upper: 0.0,
            debug_prev_row_lower: 0.0,
            debug_prev_row_upper: 0.0,
            reduction_values: HighsDataStack::default(),
            reductions: Vec::new(),
            orig_col_index: Vec::new(),
            orig_row_index: Vec::new(),
            orig_row_type: Vec::new(),
            linearly_transformable: Vec::new(),
            row_values: Vec::new(),
            col_values: Vec::new(),
            orig_num_col: -1,
            orig_num_row: -1,
            num_appended_rows: 0,
            next_row_index: -1,
            next_col_index: -1,
        }
    }
}

/// The (index, value) pairs of a slice, with `index` mapped through `map`.
fn translated(slice: impl IntoIterator<Item = (HighsInt, f64)>, map: &[HighsInt], out: &mut Vec<Nonzero>) {
    out.clear();
    for (index, value) in slice {
        out.push(Nonzero::new(map[index as usize], value));
    }
}

impl HighsPostsolveStack {
    fn reduction_added(&mut self, type_: ReductionType) {
        let position = self.reduction_values.get_current_data_size();
        self.reductions.push((type_, position));
    }

    pub fn presolve_type_to_string(&self, type_: &ReductionType) -> String {
        match type_ {
            ReductionType::kLinearTransform => "Linear transform",
            ReductionType::kFreeColSubstitution => "Free col substitution",
            ReductionType::kDoubletonEquation => "Doubleton equation",
            ReductionType::kEqualityRowAddition => "Equality row addition",
            ReductionType::kEqualityRowAdditions => "Equality row additions",
            ReductionType::kSingletonRow => "Singleton row",
            ReductionType::kFixedCol => "Fixed col",
            ReductionType::kRedundantRow => "Redundant Row",
            ReductionType::kForcingRow => "Forcing row",
            ReductionType::kForcingColumn => "Forcing column",
            ReductionType::kForcingColumnRemovedRow => "Forcing column removed row",
            ReductionType::kDuplicateRow => "Duplicate row",
            ReductionType::kDuplicateColumn => "Duplicate column",
            ReductionType::kImpliedEquation => "Implied equation",
            ReductionType::kZeroObjSingletonContinuousCol => "Zero obj singleton continuous col",
            ReductionType::kFourierMotzkinBlock => "Fourier-Motzkin block",
            ReductionType::kFourierMotzkinObjCol => "Fourier-Motzkin obj col",
        }
        .to_string()
    }

    pub fn get_orig_col_indices(&self) -> &Vec<HighsInt> {
        &self.orig_col_index
    }
    pub fn get_orig_col_index(&self, col: HighsInt) -> HighsInt {
        self.orig_col_index[col as usize]
    }

    pub fn get_orig_row_indices(&self) -> &Vec<HighsInt> {
        &self.orig_row_index
    }
    pub fn get_orig_row_index(&self, row: HighsInt) -> HighsInt {
        self.orig_row_index[row as usize]
    }

    pub fn is_orig_col(&self, col: HighsInt) -> bool {
        self.orig_col_index[col as usize] < self.orig_num_col
    }

    /// Returns presolved-space indices of columns from the original model
    pub fn get_orig_cols(&self) -> Vec<HighsInt> {
        let mut cols = Vec::new();
        for i in 0..self.orig_col_index.len() as HighsInt {
            if self.is_orig_col(i) {
                cols.push(i);
            }
        }
        cols
    }

    pub fn is_orig_row(&self, row: HighsInt) -> bool {
        self.orig_row_type[row as usize] == OrigRowType::kOriginal
    }

    pub fn is_appended_row(&self, row: HighsInt) -> bool {
        self.orig_row_type[row as usize] == OrigRowType::kAppended
    }

    pub fn is_cut_row(&self, row: HighsInt) -> bool {
        self.orig_row_type[row as usize] == OrigRowType::kCut
    }

    pub fn set_row_type(&mut self, row: HighsInt, type_: OrigRowType) {
        self.orig_row_type[row as usize] = type_;
    }

    /// Returns presolved-space indices of rows from the original model
    pub fn get_orig_rows(&self) -> Vec<HighsInt> {
        let mut rows = Vec::new();
        for i in 0..self.orig_row_type.len() as HighsInt {
            if self.is_orig_row(i) {
                rows.push(i);
            }
        }
        rows
    }

    /// Returns presolved-space indices of rows that are cuts
    pub fn get_cut_rows(&self) -> Vec<HighsInt> {
        let mut rows = Vec::new();
        // keep reverse loop to avoid behavior changes
        let mut i = self.orig_row_type.len() as HighsInt - 1;
        while i >= 0 {
            if self.is_cut_row(i) {
                rows.push(i);
            }
            i -= 1;
        }
        rows
    }

    /// Returns presolved-space indices of rows that are not cuts (original +
    /// appended)
    pub fn get_non_cut_rows(&self) -> Vec<HighsInt> {
        let mut rows = Vec::new();
        for i in 0..self.orig_row_type.len() as HighsInt {
            if !self.is_cut_row(i) {
                rows.push(i);
            }
        }
        rows
    }

    /// `appendToModel(numRows, ...)`: the C++ passes the count to increase by
    /// reference; it is one of `orig_num_row` and `num_appended_rows`.
    fn append_to_model(&mut self, num_rows_to_append: HighsInt, row_type: OrigRowType) -> bool {
        if num_rows_to_append <= 0 {
            return false;
        }
        let curr_num_row = self.orig_row_index.len();
        let new_num_row = curr_num_row + num_rows_to_append as usize;
        self.orig_row_index.resize(new_num_row, 0);
        self.orig_row_type.resize(new_num_row, row_type);
        for i in curr_num_row..new_num_row {
            self.orig_row_index[i] = self.next_row_index;
            self.next_row_index += 1;
        }
        true
    }

    pub fn get_presolved_index(&self, original_index: HighsInt, original_indices: &[HighsInt]) -> HighsInt {
        match original_indices.iter().position(|&i| i == original_index) {
            Some(pos) => pos as HighsInt,
            None => -1,
        }
    }

    pub fn get_presolved_column_index(&self, original_col_index: HighsInt) -> HighsInt {
        self.get_presolved_index(original_col_index, &self.orig_col_index)
    }

    pub fn get_presolved_row_index(&self, original_row_index: HighsInt) -> HighsInt {
        self.get_presolved_index(original_row_index, &self.orig_row_index)
    }

    pub fn append_cuts_to_model(&mut self, num_cuts: HighsInt) {
        if self.append_to_model(num_cuts, OrigRowType::kCut) {
            self.orig_num_row += num_cuts;
        }
    }

    pub fn append_rows_to_model(&mut self, num_rows: HighsInt) {
        if self.append_to_model(num_rows, OrigRowType::kAppended) {
            self.num_appended_rows += num_rows;
        }
    }

    pub fn remove_cuts_from_model(&mut self, num_cuts: HighsInt) {
        if num_cuts <= 0 {
            return;
        }
        self.orig_num_row -= num_cuts;
        let mut new_size = 0usize;
        for i in 0..self.orig_row_index.len() {
            if self.orig_row_type[i] != OrigRowType::kCut {
                if i != new_size {
                    self.orig_row_index[new_size] = self.orig_row_index[i];
                    self.orig_row_type[new_size] = self.orig_row_type[i];
                }
                new_size += 1;
            }
        }
        self.orig_row_index.truncate(new_size);
        self.orig_row_type.truncate(new_size);
    }

    pub fn get_orig_num_row(&self) -> HighsInt {
        self.orig_num_row
    }

    pub fn get_orig_num_col(&self) -> HighsInt {
        self.orig_num_col
    }

    pub fn get_next_row_index(&self) -> HighsInt {
        self.next_row_index
    }

    pub fn get_next_col_index(&self) -> HighsInt {
        self.next_col_index
    }

    pub fn append_col_to_model(&mut self) {
        self.orig_col_index.push(self.next_col_index);
        self.next_col_index += 1;
        self.linearly_transformable.push(0);
    }

    pub fn initialize_index_maps(&mut self, num_row: HighsInt, num_col: HighsInt) {
        self.orig_num_row = num_row;
        self.orig_num_col = num_col;
        self.next_row_index = num_row;
        self.next_col_index = num_col;

        self.orig_row_index.resize(num_row as usize, 0);
        for (i, v) in self.orig_row_index.iter_mut().enumerate() {
            *v = i as HighsInt;
        }

        self.orig_row_type.resize(num_row as usize, OrigRowType::kOriginal);

        self.orig_col_index.resize(num_col as usize, 0);
        for (i, v) in self.orig_col_index.iter_mut().enumerate() {
            *v = i as HighsInt;
        }

        self.linearly_transformable.resize(num_col as usize, 1);
    }

    pub fn compress_index_maps(&mut self, new_row_index: &[HighsInt], new_col_index: &[HighsInt]) {
        self.compress_col_index_map(new_col_index);
        self.compress_row_index_map(new_row_index);
    }

    pub fn compress_row_index_map(&mut self, new_row_index: &[HighsInt]) {
        Self::compress_index_map(new_row_index, &mut self.orig_row_index);
        Self::compress_index_map(new_row_index, &mut self.orig_row_type);
    }

    pub fn compress_col_index_map(&mut self, new_col_index: &[HighsInt]) {
        Self::compress_index_map(new_col_index, &mut self.orig_col_index);
    }

    pub fn compress_index_map<T: Copy>(new_index: &[HighsInt], orig_index: &mut Vec<T>) {
        let mut num_en = orig_index.len();
        for i in 0..new_index.len() {
            if new_index[i] == -1 {
                num_en -= 1;
            } else {
                orig_index[new_index[i] as usize] = orig_index[i];
            }
        }
        orig_index.truncate(num_en);
    }

    /// transform a column x by a linear mapping with a new column x'.
    /// I.e. substitute x = scale * x' + constant
    pub fn linear_transform(&mut self, col: HighsInt, scale: f64, constant: f64) {
        self.reduction_values.push(&LinearTransform { scale, constant, col: self.orig_col_index[col as usize] });
        self.reduction_added(ReductionType::kLinearTransform);
    }

    pub fn free_col_substitution(
        &mut self,
        row: HighsInt,
        col: HighsInt,
        rhs: f64,
        col_cost: f64,
        row_type: RowType,
        row_vec: impl IntoIterator<Item = (HighsInt, f64)>,
        col_vec: impl IntoIterator<Item = (HighsInt, f64)>,
    ) {
        translated(row_vec, &self.orig_col_index, &mut self.row_values);
        translated(col_vec, &self.orig_row_index, &mut self.col_values);

        self.reduction_values.push(&FreeColSubstitution {
            rhs,
            col_cost,
            row: self.orig_row_index[row as usize],
            col: self.orig_col_index[col as usize],
            row_type,
        });
        self.reduction_values.push_vec(&self.row_values);
        self.reduction_values.push_vec(&self.col_values);
        self.reduction_added(ReductionType::kFreeColSubstitution);
    }

    pub fn zero_cost_singleton(
        &mut self,
        row: HighsInt,
        col: HighsInt,
        orig_row_lower: f64,
        orig_row_upper: f64,
        new_row_lb: f64,
        new_row_ub: f64,
        lb: f64,
        ub: f64,
        coef: f64,
        row_vec: impl IntoIterator<Item = (HighsInt, f64)>,
    ) {
        translated(row_vec, &self.orig_col_index, &mut self.row_values);

        self.reduction_values.push(&ZeroObjSingletonContinuousCol {
            orig_row_lower,
            orig_row_upper,
            new_row_lb,
            new_row_ub,
            lb,
            ub,
            coef,
            col: self.orig_col_index[col as usize],
            row: self.orig_row_index[row as usize],
        });
        self.reduction_values.push_vec(&self.row_values);
        self.reduction_added(ReductionType::kZeroObjSingletonContinuousCol);
    }

    fn push_fme_rows<S: Clone + IntoIterator<Item = (HighsInt, f64)>>(&mut self, col: HighsInt, rows: &[FmeRowData<S>]) {
        let mut headers: Vec<FmeRowHeader> = Vec::with_capacity(rows.len());
        let mut coefs: Vec<f64> = Vec::with_capacity(rows.len());
        for rd in rows {
            let mut translated_row: Vec<Nonzero> = Vec::new();
            let mut coef = 0.0;
            for (index, value) in rd.row_vec.clone() {
                if index == col {
                    coef = value;
                } else {
                    translated_row.push(Nonzero::new(self.orig_col_index[index as usize], value));
                }
            }
            self.reduction_values.push_vec(&translated_row);
            coefs.push(coef);
            headers.push(FmeRowHeader {
                row: self.orig_row_index[rd.header.row as usize],
                row_lower: rd.header.row_lower,
                row_upper: rd.header.row_upper,
            });
        }
        self.reduction_values.push_vec(&coefs);
        self.reduction_values.push_vec(&headers);
    }

    pub fn fourier_motzkin_block_push_step<S: Clone + IntoIterator<Item = (HighsInt, f64)>>(
        &mut self,
        col: HighsInt,
        plus_rows: &[FmeRowData<S>],
        minus_rows: &[FmeRowData<S>],
    ) {
        self.push_fme_rows(col, plus_rows);
        self.push_fme_rows(col, minus_rows);
    }

    /// `row_ancestry` is the C++ `std::unordered_map<HighsInt,
    /// std::vector<FmeAncestryEntry>>`, given in the order libstdc++ iterates
    /// it: that order puts the descendants of each parent row in order, and
    /// postsolve sums their duals in it.
    pub fn fourier_motzkin_block_finalise(
        &mut self,
        block_steps: &[FmeBlockStep],
        row_ancestry: &[(HighsInt, Vec<FmeAncestryEntry>)],
    ) {
        let num_steps = block_steps.len() as HighsInt;

        let mut plus_descendants_all: Vec<Vec<Vec<FmeDescendant>>> = vec![Vec::new(); num_steps as usize];
        let mut minus_descendants_all: Vec<Vec<Vec<FmeDescendant>>> = vec![Vec::new(); num_steps as usize];
        for s in 0..num_steps as usize {
            plus_descendants_all[s].resize(block_steps[s].header.num_plus as usize, Vec::new());
            minus_descendants_all[s].resize(block_steps[s].header.num_minus as usize, Vec::new());
        }
        for (row, entries) in row_ancestry {
            let orig_row = self.orig_row_index[*row as usize];
            for a in entries {
                let d = FmeDescendant { row: orig_row, scale_factor: a.scale };
                if a.is_minus {
                    minus_descendants_all[a.step as usize][a.parent_row_index as usize].push(d);
                } else {
                    plus_descendants_all[a.step as usize][a.parent_row_index as usize].push(d);
                }
            }
        }

        for s in 0..num_steps as usize {
            debug_assert_eq!(plus_descendants_all[s].len() as HighsInt, block_steps[s].header.num_plus);
            for p in 0..block_steps[s].header.num_plus as usize {
                self.reduction_values.push_vec(&plus_descendants_all[s][p]);
            }
            debug_assert_eq!(minus_descendants_all[s].len() as HighsInt, block_steps[s].header.num_minus);
            for m in 0..block_steps[s].header.num_minus as usize {
                self.reduction_values.push_vec(&minus_descendants_all[s][m]);
            }
        }

        for s in 0..num_steps as usize {
            let mut translated_rows: Vec<FmeNewRow> = Vec::with_capacity(block_steps[s].new_rows.len());
            for nr in &block_steps[s].new_rows {
                translated_rows.push(FmeNewRow {
                    row: self.orig_row_index[nr.row as usize],
                    plus_parent_idx: nr.plus_parent_idx,
                    minus_parent_idx: nr.minus_parent_idx,
                });
            }
            self.reduction_values.push_vec(&translated_rows);
        }

        for s in 0..num_steps as usize {
            let h = &block_steps[s].header;
            let header = FmeStepHeader {
                col_lower: h.col_lower,
                col_upper: h.col_upper,
                col: self.orig_col_index[h.col as usize],
                num_plus: h.num_plus,
                num_minus: h.num_minus,
            };
            self.reduction_values.push(&header);
        }

        self.reduction_values.push(&num_steps);
        self.reduction_added(ReductionType::kFourierMotzkinBlock);
    }

    pub fn fourier_motzkin_obj_col(&mut self, col: HighsInt, offset: f64, cost_entries: &[Nonzero]) {
        self.reduction_values.push(&FourierMotzkinObjCol { offset, col: self.orig_col_index[col as usize] });
        let mut translated_entries: Vec<Nonzero> = Vec::with_capacity(cost_entries.len());
        for entry in cost_entries {
            if entry.index != col {
                translated_entries.push(Nonzero::new(self.orig_col_index[entry.index as usize], entry.value));
            }
        }
        self.reduction_values.push_vec(&translated_entries);
        self.reduction_added(ReductionType::kFourierMotzkinObjCol);
    }

    pub fn doubleton_equation(
        &mut self,
        row: HighsInt,
        col_subst: HighsInt,
        col: HighsInt,
        coef_subst: f64,
        coef: f64,
        rhs: f64,
        subst_lower: f64,
        subst_upper: f64,
        subst_cost: f64,
        lower_tightened: bool,
        upper_tightened: bool,
        row_type: RowType,
        col_vec: impl IntoIterator<Item = (HighsInt, f64)>,
    ) {
        translated(col_vec, &self.orig_row_index, &mut self.col_values);

        self.reduction_values.push(&DoubletonEquation {
            coef,
            coef_subst,
            rhs,
            subst_lower,
            subst_upper,
            subst_cost,
            row: if row == -1 { -1 } else { self.orig_row_index[row as usize] },
            col_subst: self.orig_col_index[col_subst as usize],
            col: self.orig_col_index[col as usize],
            lower_tightened,
            upper_tightened,
            row_type,
        });
        self.reduction_values.push_vec(&self.col_values);
        self.reduction_added(ReductionType::kDoubletonEquation);
    }

    pub fn equality_row_addition(
        &mut self,
        row: HighsInt,
        added_eq_row: HighsInt,
        eq_row_scale: f64,
        eq_row_vec: impl IntoIterator<Item = (HighsInt, f64)>,
    ) {
        translated(eq_row_vec, &self.orig_col_index, &mut self.row_values);

        self.reduction_values.push(&EqualityRowAddition {
            row: self.orig_row_index[row as usize],
            added_eq_row: self.orig_row_index[added_eq_row as usize],
            eq_row_scale,
        });
        self.reduction_values.push_vec(&self.row_values);
        self.reduction_added(ReductionType::kEqualityRowAddition);
    }

    pub fn equality_row_additions(
        &mut self,
        added_eq_row: HighsInt,
        eq_row_vec: impl IntoIterator<Item = (HighsInt, f64)>,
        target_rows: &[Nonzero],
    ) {
        translated(eq_row_vec, &self.orig_col_index, &mut self.row_values);

        self.reduction_values.push(&EqualityRowAdditions { added_eq_row: self.orig_row_index[added_eq_row as usize] });
        self.reduction_values.push_vec(&self.row_values);
        // On entry, targetRows are in the presolved space, but in
        // postsolve they need to be in the original space. For
        // equalityRowAddition the transformation is simply
        // origRowIndex[row], but for equalityRowAdditions all indices
        // must be transformed in the std::vector<Nonzero> targetRows
        let mut orig_target_rows = target_rows.to_vec();
        for target_row in orig_target_rows.iter_mut() {
            target_row.index = self.orig_row_index[target_row.index as usize];
        }
        self.reduction_values.push_vec(&orig_target_rows);
        self.reduction_added(ReductionType::kEqualityRowAdditions);
    }

    pub fn singleton_row(
        &mut self,
        row: HighsInt,
        col: HighsInt,
        coef: f64,
        tightened_col_lower: bool,
        tightened_col_upper: bool,
    ) {
        self.reduction_values.push(&SingletonRow {
            coef,
            row: self.orig_row_index[row as usize],
            col: self.orig_col_index[col as usize],
            col_lower_tightened: tightened_col_lower,
            col_upper_tightened: tightened_col_upper,
        });
        self.reduction_added(ReductionType::kSingletonRow);
    }

    fn fixed_col(
        &mut self,
        col: HighsInt,
        fix_value: f64,
        col_cost: f64,
        fix_type: HighsBasisStatus,
        col_vec: impl IntoIterator<Item = (HighsInt, f64)>,
    ) {
        translated(col_vec, &self.orig_row_index, &mut self.col_values);

        self.reduction_values.push(&FixedCol { fix_value, col_cost, col: self.orig_col_index[col as usize], fix_type });
        self.reduction_values.push_vec(&self.col_values);
        self.reduction_added(ReductionType::kFixedCol);
    }

    pub fn fixed_col_at_lower(
        &mut self,
        col: HighsInt,
        fix_value: f64,
        col_cost: f64,
        col_vec: impl IntoIterator<Item = (HighsInt, f64)>,
    ) {
        debug_assert!(fix_value.is_finite());
        self.fixed_col(col, fix_value, col_cost, HighsBasisStatus::kLower, col_vec);
    }

    pub fn fixed_col_at_upper(
        &mut self,
        col: HighsInt,
        fix_value: f64,
        col_cost: f64,
        col_vec: impl IntoIterator<Item = (HighsInt, f64)>,
    ) {
        debug_assert!(fix_value.is_finite());
        self.fixed_col(col, fix_value, col_cost, HighsBasisStatus::kUpper, col_vec);
    }

    pub fn fixed_col_at_zero(&mut self, col: HighsInt, col_cost: f64, col_vec: impl IntoIterator<Item = (HighsInt, f64)>) {
        self.fixed_col(col, 0.0, col_cost, HighsBasisStatus::kZero, col_vec);
    }

    pub fn removed_fixed_col(
        &mut self,
        col: HighsInt,
        fix_value: f64,
        col_cost: f64,
        col_vec: impl IntoIterator<Item = (HighsInt, f64)>,
    ) {
        debug_assert!(fix_value.is_finite());
        self.fixed_col(col, fix_value, col_cost, HighsBasisStatus::kNonbasic, col_vec);
    }

    pub fn removed_model_fixed_col(
        &mut self,
        col: HighsInt,
        fix_value: f64,
        col_cost: f64,
        col_nnz: HighsInt,
        index: &[HighsInt],
        value: &[f64],
    ) {
        debug_assert!(fix_value.is_finite());
        let col_vec: Vec<(HighsInt, f64)> = (0..col_nnz as usize).map(|i| (index[i], value[i])).collect();
        self.fixed_col(col, fix_value, col_cost, HighsBasisStatus::kNonbasic, col_vec);
    }

    pub fn redundant_row(&mut self, row: HighsInt) {
        self.reduction_values.push(&RedundantRow { row: self.orig_row_index[row as usize] });
        self.reduction_added(ReductionType::kRedundantRow);
    }

    pub fn implied_equation(&mut self, row: HighsInt, at_lower: bool, row_vec: impl IntoIterator<Item = (HighsInt, f64)>) {
        translated(row_vec, &self.orig_col_index, &mut self.row_values);
        self.reduction_values.push(&ImpliedEquation { row: self.orig_row_index[row as usize], at_lower });
        self.reduction_values.push_vec(&self.row_values);
        self.reduction_added(ReductionType::kImpliedEquation);
    }

    pub fn forcing_row(
        &mut self,
        row: HighsInt,
        row_vec: impl IntoIterator<Item = (HighsInt, f64)>,
        side: f64,
        row_type: RowType,
    ) {
        translated(row_vec, &self.orig_col_index, &mut self.row_values);

        self.reduction_values.push(&ForcingRow { side, row: self.orig_row_index[row as usize], row_type });
        self.reduction_values.push_vec(&self.row_values);
        self.reduction_added(ReductionType::kForcingRow);
    }

    pub fn forcing_column(
        &mut self,
        col: HighsInt,
        col_vec: impl IntoIterator<Item = (HighsInt, f64)>,
        cost: f64,
        bound_val: f64,
        at_infinite_upper: bool,
        col_integral: bool,
    ) {
        translated(col_vec, &self.orig_row_index, &mut self.col_values);

        self.reduction_values.push(&ForcingColumn {
            col_cost: cost,
            col_bound: bound_val,
            col: self.orig_col_index[col as usize],
            at_infinite_upper,
            col_integral,
        });
        self.reduction_values.push_vec(&self.col_values);
        self.reduction_added(ReductionType::kForcingColumn);
    }

    pub fn forcing_column_removed_row(
        &mut self,
        forcing_col: HighsInt,
        row: HighsInt,
        rhs: f64,
        row_vec: impl IntoIterator<Item = (HighsInt, f64)>,
    ) {
        self.row_values.clear();
        for (index, value) in row_vec {
            if index != forcing_col {
                self.row_values.push(Nonzero::new(self.orig_col_index[index as usize], value));
            }
        }

        self.reduction_values.push(&ForcingColumnRemovedRow { rhs, row: self.orig_row_index[row as usize] });
        self.reduction_values.push_vec(&self.row_values);
        self.reduction_added(ReductionType::kForcingColumnRemovedRow);
    }

    pub fn duplicate_row(
        &mut self,
        row: HighsInt,
        row_upper_tightened: bool,
        row_lower_tightened: bool,
        duplicate_row: HighsInt,
        duplicate_row_scale: f64,
    ) {
        // The surviving row must not be a cut absorbing a non-cut
        // constraint. detectParallelRowsAndCols ensures this by
        // iterating non-cut rows before cut rows.
        debug_assert!(!self.is_cut_row(row) || self.is_cut_row(duplicate_row));
        self.reduction_values.push(&DuplicateRow {
            duplicate_row_scale,
            duplicate_row: self.orig_row_index[duplicate_row as usize],
            row: self.orig_row_index[row as usize],
            row_lower_tightened,
            row_upper_tightened,
        });
        self.reduction_added(ReductionType::kDuplicateRow);
    }

    pub fn duplicate_column(
        &mut self,
        col_scale: f64,
        col_lower: f64,
        col_upper: f64,
        duplicate_col_lower: f64,
        duplicate_col_upper: f64,
        col: HighsInt,
        duplicate_col: HighsInt,
        col_integral: bool,
        duplicate_col_integral: bool,
        ok_merge_tolerance: f64,
    ) -> bool {
        let orig_col = self.orig_col_index[col as usize];
        let orig_duplicate_col = self.orig_col_index[duplicate_col as usize];
        let debug_values = DuplicateColumn {
            col_scale,
            col_lower,
            col_upper,
            duplicate_col_lower,
            duplicate_col_upper,
            col: orig_col,
            duplicate_col: orig_duplicate_col,
            col_integral,
            duplicate_col_integral,
        };
        let ok_merge = debug_values.ok_merge(ok_merge_tolerance);
        let prevent_illegal_merge = true;
        if !ok_merge && prevent_illegal_merge {
            return false;
        }
        self.reduction_values.push(&debug_values);

        self.reduction_added(ReductionType::kDuplicateColumn);

        // mark columns as not linearly transformable
        self.linearly_transformable[orig_col as usize] = 0;
        self.linearly_transformable[orig_duplicate_col as usize] = 0;
        true
    }

    pub fn get_reduced_primal_solution(&mut self, orig_primal_solution: &[f64]) -> Vec<f64> {
        let mut reduced_solution = orig_primal_solution.to_vec();
        reduced_solution.resize(self.next_col_index as usize, 0.0);

        for &(type_, position) in self.reductions.iter() {
            match type_ {
                ReductionType::kDuplicateColumn => {
                    let mut duplicate_col_reduction = DuplicateColumn::default();
                    self.reduction_values.set_position(position);
                    self.reduction_values.pop(&mut duplicate_col_reduction);
                    duplicate_col_reduction.transform_to_presolved_space(&mut reduced_solution);
                }
                ReductionType::kLinearTransform => {
                    self.reduction_values.set_position(position);
                    let mut linear_transform = LinearTransform::default();
                    self.reduction_values.pop(&mut linear_transform);
                    linear_transform.transform_to_presolved_space(&mut reduced_solution);
                }
                _ => continue,
            }
        }

        let reduced_num_col = self.orig_col_index.len();
        for i in 0..reduced_num_col {
            reduced_solution[i] = reduced_solution[self.orig_col_index[i] as usize];
        }

        reduced_solution.truncate(reduced_num_col);
        reduced_solution
    }

    pub fn is_col_linearly_transformable(&self, col: HighsInt) -> bool {
        debug_assert!(col >= 0);
        debug_assert!((col as usize) < self.orig_col_index.len());
        self.linearly_transformable[self.orig_col_index[col as usize] as usize] != 0
    }

    pub fn undo_iterate_backwards<T: Copy>(values: &mut Vec<T>, index: &[HighsInt], orig_size: HighsInt, zero: T) {
        values.resize(orig_size as usize, zero);
        for i in index.len()..orig_size as usize {
            values[i] = zero;
        }
        let mut i = index.len();
        while i > 0 {
            let to_i = index[i - 1] as usize;
            debug_assert!(to_i >= i - 1);
            debug_assert!(to_i < orig_size as usize);
            values[to_i] = values[i - 1];
            if to_i > i - 1 {
                values[i - 1] = zero;
            }
            i -= 1;
        }
    }

    /// check if vector contains NaN or Inf
    pub fn contains_nan_or_inf(&self, v: &[f64]) -> bool {
        v.iter().any(|d| d.is_nan() || d.is_infinite())
    }

    pub fn num_reductions(&self) -> usize {
        self.reductions.len()
    }
}

fn cd(x: f64) -> HighsCDouble {
    HighsCDouble::from(x)
}

fn dbl(x: HighsCDouble) -> f64 {
    f64::from(x)
}

impl LinearTransform {
    pub fn undo(&self, options: &HighsOptions, solution: &mut HighsSolution) {
        let col = self.col as usize;
        solution.col_value[col] *= self.scale;
        solution.col_value[col] += self.constant;

        if solution.dual_valid {
            solution.col_dual[col] /= self.scale;
        }
    }

    pub fn transform_to_presolved_space(&self, primal_sol: &mut [f64]) {
        let col = self.col as usize;
        primal_sol[col] -= self.constant;
        primal_sol[col] /= self.scale;
    }
}

fn compute_row_status(dual: f64, row_type: RowType) -> HighsBasisStatus {
    if row_type == RowType::kEq {
        if dual < 0.0 { HighsBasisStatus::kUpper } else { HighsBasisStatus::kLower }
    } else if row_type == RowType::kGeq {
        HighsBasisStatus::kLower
    } else {
        HighsBasisStatus::kUpper
    }
}

impl FreeColSubstitution {
    pub fn undo(
        &mut self,
        options: &HighsOptions,
        row_values: &[Nonzero],
        col_values: &[Nonzero],
        solution: &mut HighsSolution,
        basis: &mut HighsBasis,
    ) {
        let row = self.row as usize;
        let col = self.col as usize;
        // compute primal values
        let mut col_coef = 0.0;
        let mut row_value = cd(0.0);
        for row_val in row_values {
            if row_val.index == self.col {
                col_coef = row_val.value;
            } else {
                row_value += row_val.value * solution.col_value[row_val.index as usize];
            }
        }

        debug_assert!(col_coef != 0.0);
        // Row values aren't fully postsolved, so why do this?
        solution.row_value[row] = dbl(row_value + col_coef * solution.col_value[col]);
        solution.col_value[col] = dbl((self.rhs - row_value) / col_coef);

        // if no dual values requested, return here
        if !solution.dual_valid {
            return;
        }

        // compute the row dual value such that reduced cost of basic column is 0
        solution.row_dual[row] = 0.0;
        let mut dualval = cd(self.col_cost);
        for col_val in col_values {
            dualval -= col_val.value * solution.row_dual[col_val.index as usize];
        }
        solution.row_dual[row] = dbl(dualval / col_coef);

        solution.col_dual[col] = 0.0;

        // set basis status if necessary
        if !basis.valid {
            return;
        }

        basis.col_status[col] = HighsBasisStatus::kBasic;
        basis.row_status[row] = compute_row_status(solution.row_dual[row], self.row_type);
    }
}

/// `computeStatus(dual, status&, tol)`: updates `status` when the dual
/// decides it, and returns it.
fn compute_status_in_place(dual: f64, status: &mut HighsBasisStatus, dual_feasibility_tolerance: f64) -> HighsBasisStatus {
    if dual > dual_feasibility_tolerance {
        *status = HighsBasisStatus::kLower;
    } else if dual < -dual_feasibility_tolerance {
        *status = HighsBasisStatus::kUpper;
    }

    *status
}

fn compute_status(dual: f64, dual_feasibility_tolerance: f64) -> HighsBasisStatus {
    if dual > dual_feasibility_tolerance {
        HighsBasisStatus::kLower
    } else if dual < -dual_feasibility_tolerance {
        HighsBasisStatus::kUpper
    } else {
        HighsBasisStatus::kBasic
    }
}

impl DoubletonEquation {
    pub fn undo(&self, options: &HighsOptions, col_values: &[Nonzero], solution: &mut HighsSolution, basis: &mut HighsBasis) {
        let col = self.col as usize;
        let col_subst = self.col_subst as usize;
        // retrieve the row and column index, the row side and the two
        // coefficients then compute the primal values
        solution.col_value[col_subst] = dbl((self.rhs - cd(self.coef) * solution.col_value[col]) / self.coef_subst);

        // can only do primal postsolve, stop here
        if self.row == -1 || !solution.dual_valid {
            return;
        }
        let row = self.row as usize;

        let col_status = if !basis.valid {
            compute_status(solution.col_dual[col], options.dual_feasibility_tolerance)
        } else {
            compute_status_in_place(solution.col_dual[col], &mut basis.col_status[col], options.dual_feasibility_tolerance)
        };

        // compute the current dual values of the row and the substituted column
        // before deciding on which column becomes basic
        // for each entry in a row i of the substituted column we added the
        // doubleton equation row with scale -a_i/substCoef. Therefore the dual
        // multiplier of this row i implicitly increases the dual multiplier of this
        // doubleton equation row with that scale.
        let mut row_dual = cd(0.0);
        solution.row_dual[row] = 0.0;
        for col_val in col_values {
            row_dual -= col_val.value * solution.row_dual[col_val.index as usize];
        }
        row_dual /= self.coef_subst;
        solution.row_dual[row] = dbl(row_dual);
        // the equation was also added to the objective, so the current values need
        // to be changed
        solution.col_dual[col_subst] = self.subst_cost;
        solution.col_dual[col] += self.subst_cost * self.coef / self.coef_subst;

        if (self.upper_tightened && col_status == HighsBasisStatus::kUpper)
            || (self.lower_tightened && col_status == HighsBasisStatus::kLower)
        {
            // column must get zero reduced cost as the current bound cannot be used
            // so alter the dual multiplier of the row to make the dual multiplier of
            // column zero
            let row_dual_delta = solution.col_dual[col] / self.coef;
            solution.row_dual[row] = dbl(row_dual + row_dual_delta);
            solution.col_dual[col] = 0.0;
            solution.col_dual[col_subst] = dbl(cd(solution.col_dual[col_subst]) - row_dual_delta * self.coef_subst);

            if basis.valid {
                if (self.coef.is_sign_negative() == self.coef_subst.is_sign_negative()
                    && basis.col_status[col] == HighsBasisStatus::kUpper)
                    || (self.coef.is_sign_negative() != self.coef_subst.is_sign_negative()
                        && basis.col_status[col] == HighsBasisStatus::kLower)
                {
                    basis.col_status[col_subst] = HighsBasisStatus::kLower;
                } else {
                    basis.col_status[col_subst] = HighsBasisStatus::kUpper;
                }
                basis.col_status[col] = HighsBasisStatus::kBasic;
            }
        } else {
            // otherwise make the reduced cost of the substituted column zero and make
            // that column basic
            let row_dual_delta = solution.col_dual[col_subst] / self.coef_subst;
            solution.row_dual[row] = dbl(row_dual + row_dual_delta);
            solution.col_dual[col_subst] = 0.0;
            solution.col_dual[col] = dbl(cd(solution.col_dual[col]) - row_dual_delta * self.coef);
            if basis.valid {
                basis.col_status[col_subst] = HighsBasisStatus::kBasic;
            }
        }

        if !basis.valid {
            return;
        }

        basis.row_status[row] = compute_row_status(solution.row_dual[row], self.row_type);
    }
}

impl EqualityRowAddition {
    pub fn undo(&self, options: &HighsOptions, eq_row_values: &[Nonzero], solution: &mut HighsSolution, basis: &mut HighsBasis) {
        let row = self.row as usize;
        let added_eq_row = self.added_eq_row as usize;
        // nothing more to do if the row is zero in the dual solution or there is
        // no dual solution
        if !solution.dual_valid || solution.row_dual[row] == 0.0 {
            return;
        }

        // the dual multiplier of the row implicitly increases the dual multiplier
        // of the equation with the scale the equation was added with
        solution.row_dual[added_eq_row] =
            dbl(cd(self.eq_row_scale) * solution.row_dual[row] + solution.row_dual[added_eq_row]);

        debug_assert!(!basis.valid);
    }
}

impl EqualityRowAdditions {
    pub fn undo(
        &self,
        options: &HighsOptions,
        eq_row_values: &[Nonzero],
        target_rows: &[Nonzero],
        solution: &mut HighsSolution,
        basis: &mut HighsBasis,
    ) {
        let added_eq_row = self.added_eq_row as usize;
        // nothing more to do if the row is zero in the dual solution or there is
        // no dual solution
        if !solution.dual_valid {
            return;
        }

        // the dual multiplier of the rows where the eq row was added implicitly
        // increases the dual multiplier of the equation with the scale that was
        // used for adding the equation
        let mut eq_row_dual = cd(solution.row_dual[added_eq_row]);
        for target_row in target_rows {
            eq_row_dual += cd(target_row.value) * solution.row_dual[target_row.index as usize];
        }
        solution.row_dual[added_eq_row] = dbl(eq_row_dual);

        debug_assert!(!basis.valid);
    }
}

impl ForcingColumn {
    pub fn undo(&self, options: &HighsOptions, col_values: &[Nonzero], solution: &mut HighsSolution, basis: &mut HighsBasis) {
        let col = self.col as usize;
        let mut nonbasic_row: HighsInt = -1;
        let mut nonbasic_row_status = HighsBasisStatus::kNonbasic;
        let mut col_val_from_nonbasic_row = self.col_bound;

        let mut compute_col_val = |direction: HighsInt| {
            let direction = direction as f64;
            // choose solution value that makes all rows feasible
            for col_val in col_values {
                // Row values aren't fully postsolved, so how can this work?
                let col_val_from_row = solution.row_value[col_val.index as usize] / col_val.value;
                if direction * col_val_from_row > direction * col_val_from_nonbasic_row {
                    nonbasic_row = col_val.index;
                    col_val_from_nonbasic_row = col_val_from_row;
                    nonbasic_row_status =
                        if direction * col_val.value > 0.0 { HighsBasisStatus::kLower } else { HighsBasisStatus::kUpper };
                }
            }
            // round solution value if column is integer-constrained
            if nonbasic_row != -1 && self.col_integral {
                col_val_from_nonbasic_row =
                    direction * (direction * col_val_from_nonbasic_row - options.mip_feasibility_tolerance).ceil();
            }
        };

        if self.at_infinite_upper {
            // choose largest value as then all rows are feasible
            compute_col_val(1);
        } else {
            // choose smallest value, as then all rows are feasible
            compute_col_val(-1);
        }

        solution.col_value[col] = col_val_from_nonbasic_row;

        if !solution.dual_valid {
            return;
        }

        solution.col_dual[col] = 0.0;

        if !basis.valid {
            return;
        }
        if nonbasic_row == -1 {
            basis.col_status[col] =
                if self.at_infinite_upper { HighsBasisStatus::kLower } else { HighsBasisStatus::kUpper };
        } else {
            basis.col_status[col] = HighsBasisStatus::kBasic;
            basis.row_status[nonbasic_row as usize] = nonbasic_row_status;
        }
    }
}

impl ForcingColumnRemovedRow {
    pub fn undo(&self, options: &HighsOptions, row_values: &[Nonzero], solution: &mut HighsSolution, basis: &mut HighsBasis) {
        let row = self.row as usize;
        // we use the row value as storage for the scaled value implied on the
        // column dual
        let mut val = cd(self.rhs);
        for row_val in row_values {
            val -= row_val.value * solution.col_value[row_val.index as usize];
        }

        // Row values aren't fully postsolved, so why do this?
        solution.row_value[row] = dbl(val);

        if solution.dual_valid {
            solution.row_dual[row] = 0.0;
        }
        if basis.valid {
            basis.row_status[row] = HighsBasisStatus::kBasic;
        }
    }
}

impl SingletonRow {
    pub fn undo(&self, options: &HighsOptions, solution: &mut HighsSolution, basis: &mut HighsBasis) {
        let row = self.row as usize;
        let col = self.col as usize;
        // nothing to do if the row's dual value is zero in the dual
        // solution or there is no dual solution
        if !solution.dual_valid {
            return;
        }

        let col_status = if !basis.valid {
            compute_status(solution.col_dual[col], options.dual_feasibility_tolerance)
        } else {
            compute_status_in_place(solution.col_dual[col], &mut basis.col_status[col], options.dual_feasibility_tolerance)
        };

        if (!self.col_lower_tightened || col_status != HighsBasisStatus::kLower)
            && (!self.col_upper_tightened || col_status != HighsBasisStatus::kUpper)
        {
            // the tightened bound is not used in the basic solution
            // hence we simply make the row basic and give it a dual multiplier of 0
            if basis.valid {
                basis.row_status[row] = HighsBasisStatus::kBasic;
            }
            solution.row_dual[row] = 0.0;
            return;
        }

        // choose the row dual value such that the columns reduced cost becomes
        // zero
        solution.row_dual[row] = solution.col_dual[col] / self.coef;
        solution.col_dual[col] = 0.0;

        if !basis.valid {
            return;
        }

        match col_status {
            HighsBasisStatus::kLower => {
                debug_assert!(self.col_lower_tightened);
                basis.row_status[row] = if self.coef > 0.0 {
                    // tightened lower bound comes from row lower bound
                    HighsBasisStatus::kLower
                } else {
                    // tightened lower bound comes from row upper bound
                    HighsBasisStatus::kUpper
                };
            }
            HighsBasisStatus::kUpper => {
                basis.row_status[row] = if self.coef > 0.0 {
                    // tightened upper bound comes from row upper bound
                    HighsBasisStatus::kUpper
                } else {
                    // tightened upper bound comes from row lower bound
                    HighsBasisStatus::kLower
                };
            }
            _ => debug_assert!(false),
        }

        // column becomes basic
        basis.col_status[col] = HighsBasisStatus::kBasic;
    }
}

impl FixedCol {
    pub fn undo(&self, options: &HighsOptions, col_values: &[Nonzero], solution: &mut HighsSolution, basis: &mut HighsBasis) {
        let col = self.col as usize;
        // set solution value
        solution.col_value[col] = self.fix_value;

        if !solution.dual_valid {
            return;
        }

        // compute reduced cost

        let mut reduced_cost = cd(self.col_cost);
        for col_val in col_values {
            reduced_cost -= col_val.value * solution.row_dual[col_val.index as usize];
        }

        solution.col_dual[col] = dbl(reduced_cost);

        // set basis status
        if basis.valid {
            basis.col_status[col] = self.fix_type;
            if basis.col_status[col] == HighsBasisStatus::kNonbasic {
                basis.col_status[col] =
                    if solution.col_dual[col] >= 0.0 { HighsBasisStatus::kLower } else { HighsBasisStatus::kUpper };
            }
        }
    }
}

impl RedundantRow {
    pub fn undo(&self, options: &HighsOptions, solution: &mut HighsSolution, basis: &mut HighsBasis) {
        // set row dual to zero if dual solution requested
        if !solution.dual_valid {
            return;
        }

        solution.row_dual[self.row as usize] = 0.0;

        if basis.valid {
            basis.row_status[self.row as usize] = HighsBasisStatus::kBasic;
        }
    }
}

impl ImpliedEquation {
    pub fn undo(&self, row_values: &[Nonzero], solution: &mut HighsSolution) {
        if !solution.dual_valid {
            return;
        }
        let old_dual = solution.row_dual[self.row as usize];
        if if self.at_lower { old_dual < 0.0 } else { old_dual > 0.0 } {
            solution.row_dual[self.row as usize] = 0.0;
            for nz in row_values {
                solution.col_dual[nz.index as usize] += nz.value * old_dual;
            }
        }
    }
}

impl ForcingRow {
    pub fn undo(&self, options: &HighsOptions, row_values: &[Nonzero], solution: &mut HighsSolution, basis: &mut HighsBasis) {
        if !solution.dual_valid {
            return;
        }
        let row = self.row as usize;

        // compute the row dual multiplier and determine the new basic column
        let mut basic_col: HighsInt = -1;
        let mut dual_delta = 0.0;
        let direction: HighsInt = if self.row_type == RowType::kLeq { 1 } else { -1 };
        for row_val in row_values {
            let col_dual = solution.col_dual[row_val.index as usize] - row_val.value * dual_delta;
            if direction as f64 * col_dual * row_val.value < 0.0 {
                // column is dual infeasible, decrease the row dual such that its
                // reduced cost become zero and remember this column as the new basic
                // column for this row
                dual_delta = solution.col_dual[row_val.index as usize] / row_val.value;
                basic_col = row_val.index;
            }
        }

        if basic_col != -1 {
            solution.row_dual[row] = solution.row_dual[row] + dual_delta;
            for row_val in row_values {
                let i = row_val.index as usize;
                solution.col_dual[i] = dbl(solution.col_dual[i] - cd(dual_delta) * row_val.value);
            }
            solution.col_dual[basic_col as usize] = 0.0;

            if basis.valid {
                basis.row_status[row] =
                    if self.row_type == RowType::kGeq { HighsBasisStatus::kLower } else { HighsBasisStatus::kUpper };

                basis.col_status[basic_col as usize] = HighsBasisStatus::kBasic;
            }
        }
    }
}

impl DuplicateRow {
    pub fn undo(&self, options: &HighsOptions, solution: &mut HighsSolution, basis: &mut HighsBasis) {
        if !solution.dual_valid {
            return;
        }
        let row = self.row as usize;
        let duplicate_row = self.duplicate_row as usize;
        if !self.row_upper_tightened && !self.row_lower_tightened {
            // simple case of row2 being redundant, in which case it just gets a
            // dual multiplier of 0 and is made basic
            solution.row_dual[duplicate_row] = 0.0;
            if basis.valid {
                basis.row_status[duplicate_row] = HighsBasisStatus::kBasic;
            }
            return;
        }

        let row_status = if !basis.valid {
            compute_status(solution.row_dual[row], options.dual_feasibility_tolerance)
        } else {
            compute_status_in_place(solution.row_dual[row], &mut basis.row_status[row], options.dual_feasibility_tolerance)
        };

        let compute_row_dual_and_status = |tightened: bool, dir: HighsInt, solution: &mut HighsSolution, basis: &mut HighsBasis| {
            if tightened {
                solution.row_dual[duplicate_row] = solution.row_dual[row] * self.duplicate_row_scale;
                if basis.valid {
                    if dir as f64 * self.duplicate_row_scale > 0.0 {
                        basis.row_status[duplicate_row] = HighsBasisStatus::kUpper;
                    } else {
                        basis.row_status[duplicate_row] = HighsBasisStatus::kLower;
                    }
                }
                solution.row_dual[row] = 0.0;
                if basis.valid {
                    basis.row_status[row] = HighsBasisStatus::kBasic;
                }
            } else {
                solution.row_dual[duplicate_row] = 0.0;
                if basis.valid {
                    basis.row_status[duplicate_row] = HighsBasisStatus::kBasic;
                }
            }
        };

        // at least one bound of the row was tightened by using the bound of the
        // scaled parallel row, hence we might need to make the parallel row
        // nonbasic and the row basic

        match row_status {
            HighsBasisStatus::kBasic => {
                // if row is basic the parallel row is also basic
                solution.row_dual[duplicate_row] = 0.0;
                if basis.valid {
                    basis.row_status[duplicate_row] = HighsBasisStatus::kBasic;
                }
            }
            HighsBasisStatus::kUpper => {
                // if row sits on its upper bound, and the row upper bound was
                // tightened using the parallel row we make the row basic and
                // transfer its dual value to the parallel row with the proper scale
                compute_row_dual_and_status(self.row_upper_tightened, 1, solution, basis);
            }
            HighsBasisStatus::kLower => {
                compute_row_dual_and_status(self.row_lower_tightened, -1, solution, basis);
            }
            _ => debug_assert!(false),
        }
    }
}

impl DuplicateColumn {
    pub fn undo(&self, options: &HighsOptions, solution: &mut HighsSolution, basis: &mut HighsBasis) {
        let col = self.col as usize;
        let duplicate_col = self.duplicate_col as usize;
        let merge_val = solution.col_value[col];
        let col_scale = self.col_scale;

        let ok_residual = |x: f64, y: f64| -> bool {
            let check_merge_val = x + col_scale * y;
            let residual = (check_merge_val - merge_val).abs();
            residual <= options.primal_feasibility_tolerance
        };

        let is_at_bound = |value: f64, bound: f64| -> bool {
            if value < bound - options.primal_feasibility_tolerance {
                return false;
            }
            if value <= bound + options.primal_feasibility_tolerance {
                return true;
            }
            false
        };

        // the column dual of the duplicate column is easily computed by scaling
        // since col * colScale yields the coefficient values and cost of the
        // duplicate column.
        if solution.dual_valid {
            solution.col_dual[duplicate_col] = solution.col_dual[col] * col_scale;
        }

        if basis.valid {
            // do postsolve using basis status if a basis is available: if the
            // merged column is nonbasic, we can just set both columns to
            // appropriate nonbasic status and value (see the C++ for the cases)
            match basis.col_status[col] {
                HighsBasisStatus::kLower => {
                    solution.col_value[col] = self.col_lower;
                    if col_scale > 0.0 {
                        basis.col_status[duplicate_col] = HighsBasisStatus::kLower;
                        solution.col_value[duplicate_col] = self.duplicate_col_lower;
                    } else {
                        basis.col_status[duplicate_col] = HighsBasisStatus::kUpper;
                        solution.col_value[duplicate_col] = self.duplicate_col_upper;
                    }
                    // nothing else to do
                    debug_assert!(ok_residual(solution.col_value[col], solution.col_value[duplicate_col]));
                    return;
                }
                HighsBasisStatus::kUpper => {
                    solution.col_value[col] = self.col_upper;
                    if col_scale > 0.0 {
                        basis.col_status[duplicate_col] = HighsBasisStatus::kUpper;
                        solution.col_value[duplicate_col] = self.duplicate_col_upper;
                    } else {
                        basis.col_status[duplicate_col] = HighsBasisStatus::kLower;
                        solution.col_value[duplicate_col] = self.duplicate_col_lower;
                    }
                    // nothing else to do
                    debug_assert!(ok_residual(solution.col_value[col], solution.col_value[duplicate_col]));
                    return;
                }
                HighsBasisStatus::kZero => {
                    solution.col_value[col] = 0.0;
                    basis.col_status[duplicate_col] = HighsBasisStatus::kZero;
                    solution.col_value[duplicate_col] = 0.0;
                    // nothing else to do
                    debug_assert!(ok_residual(solution.col_value[col], solution.col_value[duplicate_col]));
                    return;
                }
                HighsBasisStatus::kBasic | HighsBasisStatus::kNonbasic => {}
            }
            // Nonbasic cases should have been considered; basic case
            // considered later
            debug_assert!(basis.col_status[col] == HighsBasisStatus::kBasic);
        }

        // There is either no basis for postsolve, or column status is
        // basic. One of the two columns must become nonbasic: see the C++
        // for the cases.

        if self.col_lower != -kHighsInf {
            solution.col_value[col] = self.col_lower;
        } else {
            solution.col_value[col] = f64::min(0.0, self.col_upper);
        }
        // Determine a prospective value for col_value[duplicateCol]
        solution.col_value[duplicate_col] = dbl((cd(merge_val) - solution.col_value[col]) / col_scale);

        let mut recompute_col = false;
        let mut duplicate_col_at_upper = false;

        // Set any basis status for duplicateCol to kNonbasic to check that
        // it is set
        if basis.valid {
            basis.col_status[duplicate_col] = HighsBasisStatus::kNonbasic;
        }

        if solution.col_value[duplicate_col] > self.duplicate_col_upper {
            // Prospective value exceeds the upper bound, so trim it to the
            // upper bound and force recalculation of col_value[col]
            solution.col_value[duplicate_col] = self.duplicate_col_upper;
            recompute_col = true;
            duplicate_col_at_upper = true;
            if basis.valid {
                basis.col_status[duplicate_col] = HighsBasisStatus::kUpper;
            }
        } else if solution.col_value[duplicate_col] < self.duplicate_col_lower {
            // Prospective value exceeds the lower bound, so trim it to the
            // lower bound and force recalculation of col_value[col]
            solution.col_value[duplicate_col] = self.duplicate_col_lower;
            recompute_col = true;
            if basis.valid {
                basis.col_status[duplicate_col] = HighsBasisStatus::kLower;
            }
        } else if self.duplicate_col_integral {
            debug_assert!(!basis.valid);
            if fractionality(solution.col_value[duplicate_col], None) > options.mip_feasibility_tolerance {
                // Prospective value is not integer, so trim it to the integer
                // value and force recalculation of col_value[col]
                solution.col_value[duplicate_col] = solution.col_value[duplicate_col].floor();
                recompute_col = true;
            }
        }

        if recompute_col {
            // Determine the value of col_value[col] corresponding to
            // col_value[duplicateCol]
            solution.col_value[col] = merge_val - col_scale * solution.col_value[duplicate_col];
            if !self.duplicate_col_integral && self.col_integral {
                // If column is integral and duplicateCol is not we need to make sure
                // we split the values into an integral one for col
                debug_assert!(!basis.valid);
                solution.col_value[col] = if duplicate_col_at_upper == (col_scale > 0.0) {
                    (solution.col_value[col] - options.mip_feasibility_tolerance).ceil()
                } else {
                    (solution.col_value[col] + options.mip_feasibility_tolerance).floor()
                };
                solution.col_value[duplicate_col] = dbl((cd(merge_val) - solution.col_value[col]) / col_scale);
            }
        } else {
            // Have set col_value[col] to its lower bound (if finite),
            // otherwise min(0, upper), and if there is a basis, then
            // col_status[col] is kBasic.
            if basis.valid {
                // The basis is maintained by setting duplicateCol to be basic
                debug_assert!(basis.col_status[col] == HighsBasisStatus::kBasic);
                basis.col_status[duplicate_col] = basis.col_status[col];
                if self.col_lower != -kHighsInf {
                    debug_assert!(solution.col_value[col] == self.col_lower);
                    basis.col_status[col] = HighsBasisStatus::kLower;
                } else if self.col_upper <= 0.0 {
                    debug_assert!(solution.col_value[col] == self.col_upper);
                    basis.col_status[col] = HighsBasisStatus::kUpper;
                } else {
                    debug_assert!(solution.col_value[col] == 0.0);
                    basis.col_status[col] = HighsBasisStatus::kZero;
                    if self.col_upper < kHighsInf {
                        // Nonbasic at zero with bounds (-inf, colUpper)
                        highs_log_user(
                            &options.log_options,
                            HighsLogType::kWarning,
                            &format!(
                                "HighsPostsolveStack::DuplicateColumn::undo Col is nonbasic at zero with upper bound of {}\n",
                                crate::io::highs_io::c_format_g(self.col_upper, 6)
                            ),
                        );
                    }
                }
                debug_assert!(basis.col_status[duplicate_col] == HighsBasisStatus::kBasic);
            }
        }
        // Check that any basis status for duplicateCol has been set
        if basis.valid {
            debug_assert!(basis.col_status[duplicate_col] != HighsBasisStatus::kNonbasic);
        }

        let has_error = |solution: &HighsSolution| -> bool {
            let illegal_duplicate_col_lower =
                solution.col_value[duplicate_col] < self.duplicate_col_lower - options.mip_feasibility_tolerance;
            let illegal_duplicate_col_upper =
                solution.col_value[duplicate_col] > self.duplicate_col_upper + options.mip_feasibility_tolerance;
            let illegal_col_lower = solution.col_value[col] < self.col_lower - options.mip_feasibility_tolerance;
            let illegal_col_upper = solution.col_value[col] > self.col_upper + options.mip_feasibility_tolerance;
            let illegal_residual = !ok_residual(solution.col_value[col], solution.col_value[duplicate_col]);
            illegal_duplicate_col_lower
                || illegal_duplicate_col_upper
                || illegal_col_lower
                || illegal_col_upper
                || illegal_residual
        };

        if has_error(solution) {
            // Fix error due to undo
            self.undo_fix(options, solution, merge_val);
        } else {
            return;
        }
        // Following undoFix, set any basis status, ideally keeping col basic
        if basis.valid {
            let mut duplicate_col_basic = false;
            if self.duplicate_col_lower <= -kHighsInf && self.duplicate_col_upper >= kHighsInf {
                // duplicateCol is free, so may be zero
                if solution.col_value[duplicate_col] == 0.0 {
                    basis.col_status[col] = HighsBasisStatus::kBasic;
                    basis.col_status[duplicate_col] = HighsBasisStatus::kZero;
                } else {
                    duplicate_col_basic = true;
                }
            } else if is_at_bound(solution.col_value[duplicate_col], self.duplicate_col_lower) {
                basis.col_status[col] = HighsBasisStatus::kBasic;
                basis.col_status[duplicate_col] = HighsBasisStatus::kLower;
            } else if is_at_bound(solution.col_value[duplicate_col], self.duplicate_col_upper) {
                basis.col_status[col] = HighsBasisStatus::kBasic;
                basis.col_status[duplicate_col] = HighsBasisStatus::kUpper;
            } else {
                // duplicateCol is not free or at a bound, so must be basic
                duplicate_col_basic = true;
            }
            if duplicate_col_basic {
                // duplicateCol must be basic
                basis.col_status[duplicate_col] = HighsBasisStatus::kBasic;
                // Hopefully col can be nonbasic
                if is_at_bound(solution.col_value[col], self.col_lower) {
                    basis.col_status[col] = HighsBasisStatus::kLower;
                } else if is_at_bound(solution.col_value[col], self.col_upper) {
                    basis.col_status[col] = HighsBasisStatus::kUpper;
                } else {
                    basis.col_status[col] = HighsBasisStatus::kNonbasic;
                    if kAllowDeveloperAssert {
                        assert!(666 == 999);
                    }
                }
            }
        }
    }

    /// When merging x and y to x+a.y, not all values of a are permitted,
    /// since it must be possible to map back onto feasible values of x
    /// and y: see the C++ for the derivation of each case.
    pub fn ok_merge(&self, tolerance: f64) -> bool {
        let scale = self.col_scale;
        let x_int = self.col_integral;
        let y_int = self.duplicate_col_integral;
        let x_lo = if x_int { (self.col_lower - tolerance).ceil() } else { self.col_lower };
        let x_up = if x_int { (self.col_upper + tolerance).floor() } else { self.col_upper };
        let y_lo = if y_int { (self.duplicate_col_lower - tolerance).ceil() } else { self.duplicate_col_lower };
        let y_up = if y_int { (self.duplicate_col_upper + tolerance).floor() } else { self.duplicate_col_upper };
        let x_len = x_up - x_lo;
        let y_len = y_up - y_lo;
        let mut ok_merge = true;
        if scale == 0.0 {
            ok_merge = false;
        }
        let abs_scale = scale.abs();
        if x_int {
            if y_int {
                // Scale must be integer and not exceed (x_u-x_l)+1 in magnitude
                if fractionality(scale, None) > tolerance {
                    ok_merge = false;
                }
                let scale_limit = x_len + 1.0 + tolerance;
                if abs_scale > scale_limit {
                    ok_merge = false;
                }
            } else {
                // y is continuous
                // Scale must be at least 1/(y_u-y_l) in magnitude
                if y_len == 0.0 {
                    ok_merge = false;
                } else {
                    let scale_limit = 1.0 / y_len;
                    if abs_scale < scale_limit {
                        ok_merge = false;
                    }
                }
            }
        } else if y_int {
            // Scale must be at most (x_u-x_l) in magnitude
            let scale_limit = x_len;
            if abs_scale > scale_limit {
                ok_merge = false;
            }
        } else {
            // x and y are continuous
        }
        ok_merge
    }

    pub fn undo_fix(&self, options: &HighsOptions, solution: &mut HighsSolution, merge_value: f64) {
        let mip_feasibility_tolerance = options.mip_feasibility_tolerance;
        let primal_feasibility_tolerance = options.primal_feasibility_tolerance;
        let allow_assert = false;

        let is_integer = |v: f64| fractionality(v, None) <= mip_feasibility_tolerance;

        let is_feasible =
            |l: f64, v: f64, u: f64| v >= l - primal_feasibility_tolerance && v <= u + primal_feasibility_tolerance;
        let scale = self.col_scale;
        let x_int = self.col_integral;
        let y_int = self.duplicate_col_integral;
        let x_ix = self.col as usize;
        let y_ix = self.duplicate_col as usize;
        let x_lo = if x_int { (self.col_lower - mip_feasibility_tolerance).ceil() } else { self.col_lower };
        let x_up = if x_int { (self.col_upper + mip_feasibility_tolerance).floor() } else { self.col_upper };
        let y_lo = if y_int { (self.duplicate_col_lower - mip_feasibility_tolerance).ceil() } else { self.duplicate_col_lower };
        let y_up = if y_int { (self.duplicate_col_upper + mip_feasibility_tolerance).floor() } else { self.duplicate_col_upper };
        if kAllowDeveloperAssert {
            assert!(scale != 0.0);
        }
        let mut x_v = merge_value;
        let mut y_v = -kHighsInf;

        // returns (z_0, z_d, z_1, z_free)
        let check_int_var = |z_lo: f64, z_up: f64| -> (f64, f64, f64, bool) {
            let value_max = 1000.0;
            if z_lo <= -kHighsInf {
                if z_up >= kHighsInf {
                    // z is free
                    (0.0, 1.0, value_max, true)
                } else {
                    // z is (-int, u]
                    (z_up, -1.0, -value_max, false)
                }
            } else {
                // z is [l, u] or [l, inf) respectively
                (z_lo, 1.0, if z_up >= kHighsInf { value_max } else { z_up }, false)
            }
        };

        let compute_value = |value: f64| dbl((cd(merge_value) - value) / scale);

        let compute_inv_value = |value: f64| dbl(cd(merge_value) - cd(value) * scale);

        let find_value = |z_value: &mut f64,
                          z_0: f64,
                          z_1: f64,
                          z_delta: f64,
                          other_value: &mut f64,
                          other_lower: f64,
                          other_upper: f64,
                          other_int: bool|
         -> bool {
            let eps = 1e-8;
            *z_value = z_0;
            loop {
                *other_value = compute_value(*z_value);
                if is_feasible(other_lower, *other_value, other_upper) && (!other_int || is_integer(*other_value)) {
                    return true;
                }
                if z_delta > 0.0 && *z_value + z_delta >= z_1 + eps {
                    return false;
                }
                if z_delta < 0.0 && *z_value + z_delta <= z_1 - eps {
                    return false;
                }
                *z_value += z_delta;
            }
        };

        let set_x_value = |value: f64, x_v: &mut f64, y_v: &mut f64| {
            *x_v = value;
            *y_v = compute_value(value);
        };

        let set_y_value = |value: f64, x_v: &mut f64, y_v: &mut f64| {
            *y_v = value;
            *x_v = compute_inv_value(value);
        };

        if x_int {
            let (x_0, x_d, x_1, _x_free) = check_int_var(x_lo, x_up);
            // x is integer, so look through its possible values to find a
            // suitable y
            let found_y = find_value(&mut x_v, x_0, x_1, x_d, &mut y_v, y_lo, y_up, y_int);
            if allow_assert {
                assert!(found_y);
            }
        } else if y_int {
            let (y_0, y_d, y_1, _y_free) = check_int_var(y_lo, y_up);
            // y is integer, so look through its possible values to find a
            // suitable x
            let found_x = find_value(&mut y_v, y_0, y_1, y_d, &mut x_v, x_lo, x_up, x_int);
            if allow_assert {
                assert!(found_x);
            }
        } else {
            // x and y are both continuous
            let v_m_a_ylo = if y_lo <= -kHighsInf {
                if scale > 0.0 { kHighsInf } else { -kHighsInf }
            } else {
                compute_inv_value(y_lo)
            };
            let v_m_a_yup = if y_up >= kHighsInf {
                if scale > 0.0 { -kHighsInf } else { kHighsInf }
            } else {
                compute_inv_value(y_up)
            };
            // Need to ensure that y puts x in [x_l, x_u]
            if scale > 0.0 {
                // V-ay is in [V-a(y_u), V-a(y_l)] == [v_m_a_yup, v_m_a_ylo]
                if y_up < kHighsInf {
                    if kAllowDeveloperAssert {
                        assert!(x_up + primal_feasibility_tolerance >= v_m_a_yup);
                    }
                    // This assignment is OK unless x_v < x_lo-eps
                    set_y_value(y_up, &mut x_v, &mut y_v);
                    if x_v < x_lo - primal_feasibility_tolerance {
                        // Try y_v corresponding to x_lo
                        set_x_value(x_lo, &mut x_v, &mut y_v);
                        if y_v < y_lo - primal_feasibility_tolerance {
                            // Very tight: use x_v on its margin and hope!
                            set_x_value(x_lo - primal_feasibility_tolerance, &mut x_v, &mut y_v);
                        }
                    }
                } else if y_lo > -kHighsInf {
                    if kAllowDeveloperAssert {
                        assert!(x_lo - primal_feasibility_tolerance <= v_m_a_ylo);
                    }
                    // This assignment is OK unless x_v > x_up-eps
                    set_y_value(y_lo, &mut x_v, &mut y_v);
                    if x_v > x_up + primal_feasibility_tolerance {
                        // Try y_v corresponding to x_up
                        set_x_value(x_up, &mut x_v, &mut y_v);
                        if y_v > y_up + primal_feasibility_tolerance {
                            // Very tight: use x_v on its margin and hope!
                            set_x_value(x_up + primal_feasibility_tolerance, &mut x_v, &mut y_v);
                        }
                    }
                } else {
                    // y is free, so use x_v = max(0, x_lo)
                    set_x_value(f64::max(0.0, x_lo), &mut x_v, &mut y_v);
                }
            } else {
                // scale < 0
                // V-ay is in [V-a(y_l), V-a(y_u)] == [v_m_a_ylo, v_m_a_yup]
                if y_lo > -kHighsInf {
                    if kAllowDeveloperAssert {
                        assert!(x_up + primal_feasibility_tolerance >= v_m_a_ylo);
                    }
                    // This assignment is OK unless x_v < x_lo-eps
                    set_y_value(y_lo, &mut x_v, &mut y_v);
                    if x_v < x_lo - primal_feasibility_tolerance {
                        // Try y_v corresponding to x_lo
                        set_x_value(x_lo, &mut x_v, &mut y_v);
                        if y_v > y_up + primal_feasibility_tolerance {
                            // Very tight: use x_v on its margin and hope!
                            set_x_value(x_lo - primal_feasibility_tolerance, &mut x_v, &mut y_v);
                        }
                    }
                } else if y_up < kHighsInf {
                    if kAllowDeveloperAssert {
                        assert!(x_lo - primal_feasibility_tolerance <= v_m_a_yup);
                    }
                    // This assignment is OK unless x_v < x_lo-eps
                    set_y_value(y_up, &mut x_v, &mut y_v);
                    if x_v > x_up + primal_feasibility_tolerance {
                        // Try y_v corresponding to x_up
                        set_x_value(x_up, &mut x_v, &mut y_v);
                        if y_v < y_lo - primal_feasibility_tolerance {
                            // Very tight: use x_v on its margin and hope!
                            set_x_value(x_up + primal_feasibility_tolerance, &mut x_v, &mut y_v);
                        }
                    }
                } else {
                    // y is free, so use x_v = max(0, x_lo)
                    set_x_value(f64::max(0.0, x_lo), &mut x_v, &mut y_v);
                }
            }
        }
        let residual_tolerance = 1e-12;
        let residual = dbl(cd(x_v) - compute_inv_value(y_v)).abs();
        let x_y_ok = is_feasible(x_lo, x_v, x_up)
            && is_feasible(y_lo, y_v, y_up)
            && (!x_int || is_integer(x_v))
            && (!y_int || is_integer(y_v))
            && (x_v.abs() < kHighsInf)
            && (y_v.abs() < kHighsInf)
            && (residual <= residual_tolerance);

        // The C++ repeats each of these checks to report or assert on it;
        // both are off.
        if x_y_ok {
            solution.col_value[x_ix] = x_v;
            solution.col_value[y_ix] = y_v;
        }
    }

    pub fn transform_to_presolved_space(&self, primal_sol: &mut [f64]) {
        primal_sol[self.col as usize] = primal_sol[self.col as usize] + self.col_scale * primal_sol[self.duplicate_col as usize];
    }
}

impl FourierMotzkinObjCol {
    pub fn transform_to_presolved_space(&self, cost_entries: &[Nonzero], primal_sol: &mut [f64]) {
        let mut val = self.offset;
        for entry in cost_entries {
            val += entry.value * primal_sol[entry.index as usize];
        }
        primal_sol[self.col as usize] = val;
    }

    pub fn undo(&self, cost_entries: &[Nonzero], solution: &mut HighsSolution) {
        if !solution.dual_valid {
            return;
        }
        let z_dual = solution.col_dual[self.col as usize];
        for entry in cost_entries {
            solution.col_dual[entry.index as usize] += entry.value * z_dual;
        }
        solution.col_dual[self.col as usize] = 0.0;
    }
}

impl ZeroObjSingletonContinuousCol {
    pub fn undo(&mut self, options: &HighsOptions, row_values: &[Nonzero], solution: &mut HighsSolution, basis: &mut HighsBasis) {
        debug_assert!(self.orig_row_lower != -kHighsInf && self.orig_row_upper != kHighsInf);
        let col = self.col as usize;
        let row = self.row as usize;
        let coef = self.coef;

        let primal_tol = options.primal_feasibility_tolerance;
        let dual_tol = options.dual_feasibility_tolerance;
        // Get activity of row without removed singleton
        let mut act = cd(0.0);
        solution.col_value[col] = 0.0;
        for row_val in row_values {
            act += row_val.value * solution.col_value[row_val.index as usize];
        }

        // Find a suitable bound within the domain
        let mut col_value = kHighsInf;
        // Detemine whether the row was at its lower or upper bound by
        // virtue of basis status or value
        let mut row_at_lower = (basis.valid && basis.row_status[row] == HighsBasisStatus::kLower)
            || dbl(act - primal_tol) <= self.new_row_lb;
        let mut row_at_upper = (basis.valid && basis.row_status[row] == HighsBasisStatus::kUpper)
            || dbl(act + primal_tol) >= self.new_row_ub;
        let mut col_at_lower = false;
        let mut col_at_upper = false;
        if row_at_lower {
            if coef > 0.0 {
                col_at_upper = true;
            } else {
                col_at_lower = true;
            }
        } else if row_at_upper {
            if coef > 0.0 {
                col_at_lower = true;
            } else {
                col_at_upper = true;
            }
        } else {
            // Determine whether the column can be at its lower or upper bound
            // with the row between its bound basic
            let act_with_col_at_lower = dbl(act + coef * self.lb);
            let act_with_col_at_upper = dbl(act + coef * self.ub);
            if act_with_col_at_lower >= self.orig_row_lower - primal_tol
                && act_with_col_at_lower <= self.orig_row_upper + primal_tol
            {
                col_at_lower = true;
            } else if act_with_col_at_upper >= self.orig_row_lower - primal_tol
                && act_with_col_at_upper <= self.orig_row_upper + primal_tol
            {
                col_at_upper = true;
            } else {
                // Otherwise, there will be a column value for which the row is at a bound
                let col_value_for_lower = dbl((self.orig_row_lower - act) / coef);
                let col_value_for_upper = dbl((self.orig_row_upper - act) / coef);
                if col_value_for_lower >= self.lb - primal_tol && col_value_for_lower <= self.ub + primal_tol {
                    // Can set column basic at this value
                    col_value = col_value_for_lower;
                    row_at_lower = true;
                } else if col_value_for_upper >= self.lb - primal_tol && col_value_for_upper <= self.ub + primal_tol {
                    col_value = col_value_for_upper;
                    row_at_upper = true;
                }
            }
        }
        if col_at_lower || col_at_upper {
            col_value = if col_at_lower { self.lb } else { self.ub };
            if solution.dual_valid {
                solution.col_dual[col] = -coef * solution.row_dual[row];
            }
            if basis.valid {
                basis.col_status[col] = if col_at_lower { HighsBasisStatus::kLower } else { HighsBasisStatus::kUpper };
            }
        } else {
            // Column takes value between its bounds and inherits any basic status from
            // the row
            if solution.dual_valid {
                solution.col_dual[col] = 0.0;
                solution.row_dual[row] = 0.0;
            }
            if basis.valid {
                basis.row_status[row] = if row_at_lower { HighsBasisStatus::kLower } else { HighsBasisStatus::kUpper };
                basis.col_status[col] = HighsBasisStatus::kBasic;
            }
        }
        solution.col_value[col] = col_value;
    }
}

impl HighsPostsolveStack {
    pub fn pop_fourier_motzkin_block(stack: &mut HighsDataStack) -> Vec<FmeStepData> {
        let mut num_steps: HighsInt = 0;
        stack.pop(&mut num_steps);

        let mut steps: Vec<FmeStepData> = vec![FmeStepData::default(); num_steps as usize];

        // step headers
        for s in (0..num_steps as usize).rev() {
            stack.pop(&mut steps[s].header);
        }

        // new row origins
        for s in (0..num_steps as usize).rev() {
            stack.pop_vec(&mut steps[s].new_rows);
        }

        // descendants
        for s in (0..num_steps as usize).rev() {
            let num_minus = steps[s].header.num_minus as usize;
            steps[s].minus_rows.resize(num_minus, FmeParentRow::default());
            for m in (0..num_minus).rev() {
                stack.pop_vec(&mut steps[s].minus_rows[m].descendants);
            }
            let num_plus = steps[s].header.num_plus as usize;
            steps[s].plus_rows.resize(num_plus, FmeParentRow::default());
            for p in (0..num_plus).rev() {
                stack.pop_vec(&mut steps[s].plus_rows[p].descendants);
            }
        }

        // row data
        for s in (0..num_steps as usize).rev() {
            // minus row data
            let mut minus_headers: Vec<FmeRowHeader> = Vec::new();
            let mut minus_coefs: Vec<f64> = Vec::new();
            stack.pop_vec(&mut minus_headers);
            stack.pop_vec(&mut minus_coefs);
            let num_minus = minus_coefs.len();
            for r in 0..num_minus {
                steps[s].minus_rows[r].header = minus_headers[r];
                steps[s].minus_rows[r].coef = minus_coefs[r];
            }
            for r in (0..num_minus).rev() {
                stack.pop_vec(&mut steps[s].minus_rows[r].entries);
            }

            // plus row data
            let mut plus_headers: Vec<FmeRowHeader> = Vec::new();
            let mut plus_coefs: Vec<f64> = Vec::new();
            stack.pop_vec(&mut plus_headers);
            stack.pop_vec(&mut plus_coefs);
            let num_plus = plus_coefs.len();
            for r in 0..num_plus {
                steps[s].plus_rows[r].header = plus_headers[r];
                steps[s].plus_rows[r].coef = plus_coefs[r];
            }
            for r in (0..num_plus).rev() {
                stack.pop_vec(&mut steps[s].plus_rows[r].entries);
            }
        }

        steps
    }

    pub fn undo_fourier_motzkin_block(
        steps: &[FmeStepData],
        options: &HighsOptions,
        solution: &mut HighsSolution,
        basis: &mut HighsBasis,
    ) {
        let tol = options.primal_feasibility_tolerance;
        let dual_tol = options.dual_feasibility_tolerance;

        let num_steps = steps.len();

        // primal postsolve (Algorithm 3): process in reverse elimination order
        for s in (0..num_steps).rev() {
            let step = &steps[s];
            let col = step.header.col as usize;
            let mut lower = step.header.col_lower;
            let mut upper = step.header.col_upper;

            let tighten_bounds = |rows: &[FmeParentRow], lower_bound: &mut f64, upper_bound: &mut f64, col_value: &[f64]| {
                for row in rows {
                    let aij = row.coef;
                    let mut sum = cd(0.0);
                    for nz in &row.entries {
                        sum += cd(nz.value) * col_value[nz.index as usize];
                    }
                    let direction: f64 = if aij > 0.0 { 1.0 } else { -1.0 };
                    let rhs_upper = if direction > 0.0 { row.header.row_upper } else { row.header.row_lower };
                    let rhs_lower = if direction > 0.0 { row.header.row_lower } else { row.header.row_upper };
                    if direction * rhs_upper != kHighsInf {
                        let bound = dbl((rhs_upper - sum) / aij);
                        *upper_bound = f64::min(*upper_bound, bound);
                    }
                    if direction * rhs_lower != -kHighsInf {
                        let bound = dbl((rhs_lower - sum) / aij);
                        *lower_bound = f64::max(*lower_bound, bound);
                    }
                }
            };

            tighten_bounds(&step.plus_rows, &mut lower, &mut upper, &solution.col_value);
            tighten_bounds(&step.minus_rows, &mut lower, &mut upper, &solution.col_value);

            if lower <= tol && upper >= -tol {
                solution.col_value[col] = 0.0;
            } else if lower > 0.0 {
                solution.col_value[col] = lower;
            } else {
                solution.col_value[col] = upper;
            }
        }

        if !solution.dual_valid {
            return;
        }

        // dual postsolve (Algorithm 4): process in reverse elimination order
        for s in (0..num_steps).rev() {
            let step = &steps[s];
            let col = step.header.col as usize;

            // u_i = Σ_{k ∈ K^j_i} λ_k * scaleFactor
            let recover_dual = |rows: &[FmeParentRow], row_dual: &mut Vec<f64>| {
                for row in rows {
                    let mut dual = cd(0.0);
                    for desc in &row.descendants {
                        dual += cd(row_dual[desc.row as usize]) * desc.scale_factor;
                    }
                    row_dual[row.header.row as usize] += dbl(dual);
                }
            };
            recover_dual(&step.plus_rows, &mut solution.row_dual);
            recover_dual(&step.minus_rows, &mut solution.row_dual);

            // col_dual = -Σ a_{ij} * row_dual[i] (cost is zero after reformulation)
            let mut col_dual = cd(0.0);
            let mut visited: Vec<HighsBool> = vec![0; solution.row_dual.len()];
            for row in &step.plus_rows {
                col_dual -= cd(row.coef) * solution.row_dual[row.header.row as usize];
                visited[row.header.row as usize] = 1;
            }
            for row in &step.minus_rows {
                if visited[row.header.row as usize] != 0 {
                    continue;
                }
                col_dual -= cd(row.coef) * solution.row_dual[row.header.row as usize];
            }
            solution.col_dual[col] = dbl(col_dual);
        }

        // basis postsolve: use dual solution to determine basis status
        if !basis.valid {
            return;
        }

        // pre-compute lower and upper slacks for each row
        let compute_slacks = |col: usize, rows: &[FmeParentRow], col_value: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let n = rows.len();
            let mut lower_slacks = vec![0.0; n];
            let mut upper_slacks = vec![0.0; n];
            for r in 0..n {
                let mut activity = cd(rows[r].coef) * col_value[col];
                for nz in &rows[r].entries {
                    activity += cd(nz.value) * col_value[nz.index as usize];
                }
                let act = dbl(activity);
                lower_slacks[r] =
                    if rows[r].header.row_lower != -kHighsInf { act - rows[r].header.row_lower } else { kHighsInf };
                upper_slacks[r] =
                    if rows[r].header.row_upper != kHighsInf { rows[r].header.row_upper - act } else { kHighsInf };
            }
            (lower_slacks, upper_slacks)
        };

        let row_dual = &solution.row_dual;
        // row must be basic if it has zero dual and activity strictly
        // between bounds (complementary slackness)
        let row_must_be_basic = |row: HighsInt, lower_slack: f64, upper_slack: f64| -> bool {
            row_dual[row as usize].abs() <= dual_tol && lower_slack > tol && upper_slack > tol
        };

        // assign row as basic
        let assign_basic_row_status = |basis: &mut HighsBasis, row: HighsInt, basic_assigned: &mut HighsInt| -> bool {
            if basis.row_status[row as usize] == HighsBasisStatus::kBasic || row_dual[row as usize].abs() > dual_tol {
                return false;
            }
            basis.row_status[row as usize] = HighsBasisStatus::kBasic;
            *basic_assigned += 1;
            true
        };

        // assign row as non-basic
        let assign_non_basic_row_status = |basis: &mut HighsBasis, row: HighsInt, lower_slack: f64, upper_slack: f64| {
            let r = row as usize;
            if row_dual[r] > dual_tol {
                basis.row_status[r] = HighsBasisStatus::kLower;
            } else if row_dual[r] < -dual_tol {
                basis.row_status[r] = HighsBasisStatus::kUpper;
            } else {
                basis.row_status[r] =
                    if upper_slack < lower_slack { HighsBasisStatus::kUpper } else { HighsBasisStatus::kLower };
            }
        };

        // assign row status
        let assign_row_status = |basis: &mut HighsBasis,
                                 row: HighsInt,
                                 lower_slack: f64,
                                 upper_slack: f64,
                                 basic_assigned: &mut HighsInt,
                                 force_non_basic: bool| {
            if force_non_basic || !assign_basic_row_status(basis, row, basic_assigned) {
                assign_non_basic_row_status(basis, row, lower_slack, upper_slack);
            }
        };

        // collect a single candidate for basic assignment
        let collect_candidate = |basis: &mut HighsBasis,
                                 row: HighsInt,
                                 forced_non_basic: bool,
                                 lower_slack: f64,
                                 upper_slack: f64,
                                 entries: &[Nonzero],
                                 parent_index: HighsInt,
                                 is_minus: bool,
                                 candidates: &mut Vec<(HighsInt, HighsInt, bool)>| {
            if basis.row_status[row as usize] == HighsBasisStatus::kBasic {
                return;
            }
            if forced_non_basic || row_dual[row as usize].abs() > dual_tol {
                assign_non_basic_row_status(basis, row, lower_slack, upper_slack);
                return;
            }
            let mut non_basic_count: HighsInt = 0;
            for nz in entries {
                if basis.col_status[nz.index as usize] != HighsBasisStatus::kBasic {
                    non_basic_count += 1;
                }
            }
            candidates.push((non_basic_count, parent_index, is_minus));
        };

        for s in (0..num_steps).rev() {
            let step = &steps[s];
            let col = step.header.col as usize;
            let num_plus = step.header.num_plus as usize;
            let num_minus = step.header.num_minus as usize;

            // compute slacks
            let (plus_lower_slack, plus_upper_slack) = compute_slacks(col, &step.plus_rows, &solution.col_value);
            let (minus_lower_slack, minus_upper_slack) = compute_slacks(col, &step.minus_rows, &solution.col_value);

            // non-basic propagation: if a generated row is non-basic (with nonzero
            // dual), both its parents are forced non-basic. mark them so the greedy
            // passes skip them. only force if the parent doesn't must-be-basic.
            let mut forced_non_basic_plus: Vec<HighsBool> = vec![0; num_plus];
            let mut forced_non_basic_minus: Vec<HighsBool> = vec![0; num_minus];
            for nr in &step.new_rows {
                // get indices of parent rows
                let p = nr.plus_parent_idx;
                let m = nr.minus_parent_idx;
                // skip basic rows (zero dual) and degenerate non-basic rows (with zero
                // dual)
                if p < 0 || m < 0 || row_dual[nr.row as usize].abs() <= dual_tol {
                    continue;
                }
                let (p, m) = (p as usize, m as usize);
                // mark rows that do not have to be basic
                if !row_must_be_basic(step.plus_rows[p].header.row, plus_lower_slack[p], plus_upper_slack[p]) {
                    forced_non_basic_plus[p] = 1;
                }
                if !row_must_be_basic(step.minus_rows[m].header.row, minus_lower_slack[m], minus_upper_slack[m]) {
                    forced_non_basic_minus[m] = 1;
                }
            }

            // mark ranged rows (appearing in both plus and minus sets)
            let mut is_minus_row_ranged: Vec<HighsBool> = vec![0; num_minus];
            let mut num_ranged: HighsInt = 0;
            for m in 0..num_minus {
                for p in 0..num_plus {
                    if step.minus_rows[m].header.row == step.plus_rows[p].header.row {
                        is_minus_row_ranged[m] = 1;
                        num_ranged += 1;
                        break;
                    }
                }
            }

            // count number of basic new rows
            let num_new_rows = step.new_rows.len() as HighsInt;
            let mut num_basic_new_rows: HighsInt = 0;
            for nr in &step.new_rows {
                if basis.row_status[nr.row as usize] == HighsBasisStatus::kBasic {
                    num_basic_new_rows += 1;
                }
            }

            // how many basic variables are needed?
            let basic_needed =
                (num_plus as HighsInt + num_minus as HighsInt - num_ranged - num_new_rows) + num_basic_new_rows;
            let mut basic_assigned: HighsInt = 0;

            // determine col status
            let col_must_be_basic = solution.col_value[col] > step.header.col_lower + tol
                && solution.col_value[col] < step.header.col_upper - tol;
            let col_can_be_basic = col_must_be_basic || solution.col_dual[col].abs() <= dual_tol;

            // pass 1: assign all must-be-basic (col and rows)
            if col_must_be_basic {
                basis.col_status[col] = HighsBasisStatus::kBasic;
                basic_assigned += 1;
            }
            for p in 0..num_plus {
                if forced_non_basic_plus[p] != 0 {
                    continue;
                }
                if row_must_be_basic(step.plus_rows[p].header.row, plus_lower_slack[p], plus_upper_slack[p]) {
                    assign_basic_row_status(basis, step.plus_rows[p].header.row, &mut basic_assigned);
                }
            }
            for m in 0..num_minus {
                if is_minus_row_ranged[m] != 0 || forced_non_basic_minus[m] != 0 {
                    continue;
                }
                if row_must_be_basic(step.minus_rows[m].header.row, minus_lower_slack[m], minus_upper_slack[m]) {
                    assign_basic_row_status(basis, step.minus_rows[m].header.row, &mut basic_assigned);
                }
            }

            // pass 2: assign can-be-basic col (if not already assigned)
            if !col_must_be_basic {
                if col_can_be_basic && basic_assigned < basic_needed {
                    basis.col_status[col] = HighsBasisStatus::kBasic;
                    basic_assigned += 1;
                } else if solution.col_value[col] <= step.header.col_lower + tol {
                    basis.col_status[col] = HighsBasisStatus::kLower;
                } else {
                    basis.col_status[col] = HighsBasisStatus::kUpper;
                }
            }

            // pass 3: assign can-be-basic rows, sorted by non-basic support count
            // to reduce risk of rank deficiency in degenerate cases
            let mut candidates: Vec<(HighsInt, HighsInt, bool)> = Vec::new();
            for p in 0..num_plus {
                collect_candidate(
                    basis,
                    step.plus_rows[p].header.row,
                    forced_non_basic_plus[p] != 0,
                    plus_lower_slack[p],
                    plus_upper_slack[p],
                    &step.plus_rows[p].entries,
                    p as HighsInt,
                    false,
                    &mut candidates,
                );
            }
            for m in 0..num_minus {
                if is_minus_row_ranged[m] != 0 {
                    continue;
                }
                collect_candidate(
                    basis,
                    step.minus_rows[m].header.row,
                    forced_non_basic_minus[m] != 0,
                    minus_lower_slack[m],
                    minus_upper_slack[m],
                    &step.minus_rows[m].entries,
                    m as HighsInt,
                    true,
                    &mut candidates,
                );
            }
            // sort descending by non-basic support count
            pdqsort_by(&mut candidates, |a, b| a.0 > b.0);
            for cand in &candidates {
                let parent_index = cand.1 as usize;
                let force_non_basic = basic_assigned >= basic_needed;
                if cand.2 {
                    assign_row_status(
                        basis,
                        step.minus_rows[parent_index].header.row,
                        minus_lower_slack[parent_index],
                        minus_upper_slack[parent_index],
                        &mut basic_assigned,
                        force_non_basic,
                    );
                } else {
                    assign_row_status(
                        basis,
                        step.plus_rows[parent_index].header.row,
                        plus_lower_slack[parent_index],
                        plus_upper_slack[parent_index],
                        &mut basic_assigned,
                        force_non_basic,
                    );
                }
            }
        }
    }

    /// undo presolve steps for primal dual solution and basis
    pub fn undo(
        &mut self,
        options: &HighsOptions,
        solution: &mut HighsSolution,
        basis: &mut HighsBasis,
        num_reductions: usize,
        report_col: HighsInt,
        thread_safe: bool,
    ) {
        if thread_safe {
            return self.undo_shared(options, solution, basis, num_reductions, report_col);
        }
        // Serial postsolve reuses the stack's cursor and vector storage.
        let mut values = std::mem::take(&mut self.reduction_values);
        let mut cols = std::mem::take(&mut self.col_values);
        let mut rows = std::mem::take(&mut self.row_values);
        self.undo_with_values(options, solution, basis, num_reductions, report_col, &mut values, &mut cols, &mut rows);
        self.reduction_values = values;
        self.col_values = cols;
        self.row_values = rows;
    }

    fn undo_shared(
        &self,
        options: &HighsOptions,
        solution: &mut HighsSolution,
        basis: &mut HighsBasis,
        num_reductions: usize,
        report_col: HighsInt,
    ) {
        self.undo_with_values(
            options, solution, basis, num_reductions, report_col,
            &mut self.reduction_values.clone(), &mut self.col_values.clone(), &mut self.row_values.clone(),
        );
    }

    fn undo_with_values(
        &self,
        options: &HighsOptions,
        solution: &mut HighsSolution,
        basis: &mut HighsBasis,
        num_reductions: usize,
        report_col: HighsInt,
        reduction_values_: &mut HighsDataStack,
        col_values_: &mut Vec<Nonzero>,
        row_values_: &mut Vec<Nonzero>,
    ) {
        reduction_values_.reset_position();

        // Verify that undo can be performed
        debug_assert!(solution.value_valid);
        let perform_dual_postsolve = solution.dual_valid;
        let perform_basis_postsolve = basis.valid;

        // expand solution to original index space
        debug_assert!(self.next_col_index > 0);
        Self::undo_iterate_backwards(&mut solution.col_value, &self.orig_col_index, self.next_col_index, 0.0);

        debug_assert!(self.next_row_index >= 0);
        Self::undo_iterate_backwards(&mut solution.row_value, &self.orig_row_index, self.next_row_index, 0.0);

        if perform_dual_postsolve {
            // if dual solution is given, expand dual solution and basis to original
            // index space
            Self::undo_iterate_backwards(&mut solution.col_dual, &self.orig_col_index, self.next_col_index, 0.0);

            Self::undo_iterate_backwards(&mut solution.row_dual, &self.orig_row_index, self.next_row_index, 0.0);
        }

        if perform_basis_postsolve {
            // if basis is given, expand basis status values to original index space
            Self::undo_iterate_backwards(
                &mut basis.col_status,
                &self.orig_col_index,
                self.next_col_index,
                HighsBasisStatus::kNonbasic,
            );

            Self::undo_iterate_backwards(
                &mut basis.row_status,
                &self.orig_row_index,
                self.next_row_index,
                HighsBasisStatus::kNonbasic,
            );
        }

        // now undo the changes
        let mut i = self.reductions.len();
        while i > num_reductions {
            if report_col >= 0 {
                println!(
                    "Before  reduction {:2} (type {:2}): col_value[{:2}] = {}",
                    i - 1,
                    self.reductions[i - 1].0 as i32,
                    report_col,
                    crate::io::highs_io::c_format_g(solution.col_value[report_col as usize], 6)
                );
            }
            match self.reductions[i - 1].0 {
                ReductionType::kLinearTransform => {
                    let mut reduction = LinearTransform::default();
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, solution);
                }
                ReductionType::kFreeColSubstitution => {
                    let mut reduction = FreeColSubstitution::default();
                    reduction_values_.pop_vec(col_values_);
                    reduction_values_.pop_vec(row_values_);
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, row_values_, col_values_, solution, basis);
                }
                ReductionType::kDoubletonEquation => {
                    let mut reduction = DoubletonEquation::default();
                    reduction_values_.pop_vec(col_values_);
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, col_values_, solution, basis);
                }
                ReductionType::kEqualityRowAddition => {
                    let mut reduction = EqualityRowAddition::default();
                    reduction_values_.pop_vec(row_values_);
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, row_values_, solution, basis);
                }
                ReductionType::kEqualityRowAdditions => {
                    let mut reduction = EqualityRowAdditions::default();
                    reduction_values_.pop_vec(col_values_);
                    reduction_values_.pop_vec(row_values_);
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, row_values_, col_values_, solution, basis);
                }
                ReductionType::kSingletonRow => {
                    let mut reduction = SingletonRow::default();
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, solution, basis);
                }
                ReductionType::kFixedCol => {
                    let mut reduction = FixedCol::default();
                    reduction_values_.pop_vec(col_values_);
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, col_values_, solution, basis);
                }
                ReductionType::kRedundantRow => {
                    let mut reduction = RedundantRow::default();
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, solution, basis);
                }
                ReductionType::kImpliedEquation => {
                    let mut reduction = ImpliedEquation::default();
                    reduction_values_.pop_vec(row_values_);
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(row_values_, solution);
                }
                ReductionType::kForcingRow => {
                    let mut reduction = ForcingRow::default();
                    reduction_values_.pop_vec(row_values_);
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, row_values_, solution, basis);
                }
                ReductionType::kForcingColumn => {
                    let mut reduction = ForcingColumn::default();
                    reduction_values_.pop_vec(col_values_);
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, col_values_, solution, basis);
                }
                ReductionType::kForcingColumnRemovedRow => {
                    let mut reduction = ForcingColumnRemovedRow::default();
                    reduction_values_.pop_vec(row_values_);
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, row_values_, solution, basis);
                }
                ReductionType::kDuplicateRow => {
                    let mut reduction = DuplicateRow::default();
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, solution, basis);
                }
                ReductionType::kDuplicateColumn => {
                    let mut reduction = DuplicateColumn::default();
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, solution, basis);
                }
                ReductionType::kZeroObjSingletonContinuousCol => {
                    let mut reduction = ZeroObjSingletonContinuousCol::default();
                    reduction_values_.pop_vec(row_values_);
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(options, row_values_, solution, basis);
                }
                ReductionType::kFourierMotzkinBlock => {
                    let steps = Self::pop_fourier_motzkin_block(reduction_values_);
                    Self::undo_fourier_motzkin_block(&steps, options, solution, basis);
                }
                ReductionType::kFourierMotzkinObjCol => {
                    let mut cost_entries: Vec<Nonzero> = Vec::new();
                    reduction_values_.pop_vec(&mut cost_entries);
                    let mut reduction = FourierMotzkinObjCol::default();
                    reduction_values_.pop(&mut reduction);
                    reduction.undo(&cost_entries, solution);
                }
            }
            i -= 1;
        }

        solution.col_value.resize(self.orig_num_col as usize, 0.0);
        if perform_dual_postsolve {
            solution.col_dual.resize(self.orig_num_col as usize, 0.0);
        }
        if perform_basis_postsolve {
            basis.col_status.resize(self.orig_num_col as usize, HighsBasisStatus::kLower);
        }

        solution.row_value.resize(self.orig_num_row as usize, 0.0);
        if perform_dual_postsolve {
            solution.row_dual.resize(self.orig_num_row as usize, 0.0);
        }
        if perform_basis_postsolve {
            basis.row_status.resize(self.orig_num_row as usize, HighsBasisStatus::kLower);
        }
    }

    /// undo presolve steps for primal solution
    pub fn undo_primal(&mut self, options: &HighsOptions, solution: &mut HighsSolution, report_col: HighsInt, thread_safe: bool) {
        let mut basis = HighsBasis::default();
        basis.valid = false;
        solution.dual_valid = false;
        self.undo(options, solution, &mut basis, 0, report_col, thread_safe);
    }

    pub(crate) fn undo_primal_shared(&self, options: &HighsOptions, solution: &mut HighsSolution) {
        let mut basis = HighsBasis::default();
        basis.valid = false;
        solution.dual_valid = false;
        self.undo_shared(options, solution, &mut basis, 0, -1);
    }
}

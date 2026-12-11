//! Port of `highs/presolve/HPresolveCliqueTable.cpp`, `highs/presolve/HPresolveCliqueTable.h`.
//!
//! The state and the early returns the LP path takes are ported; the MIP work
//! (fixings, eliminations and substitutions in an active clique table) is
//! `todo!()` until the MIP presolve is ported.

use crate::mip::highs_clique_table::{CliqueVar, HighsCliqueTable};
use crate::util::highs_int::HighsInt;

/// `HPresolveCliqueTable::ColState::Value`.
#[repr(i8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColState {
    #[default]
    kActive,
    kFixedZero,
    kFixedOne,
    kEliminated,
}

impl ColState {
    pub fn is_active(self) -> bool {
        self == ColState::kActive
    }
    pub fn is_eliminated(self) -> bool {
        self == ColState::kEliminated
    }
    pub fn is_fixed(self) -> bool {
        self == ColState::kFixedOne || self == ColState::kFixedZero
    }
    pub fn is_fixed_to(self, val: bool) -> bool {
        self == if val { ColState::kFixedOne } else { ColState::kFixedZero }
    }
    pub fn fixed(val: bool) -> ColState {
        if val {
            ColState::kFixedOne
        } else {
            ColState::kFixedZero
        }
    }
}

pub struct HPresolveCliqueTable {
    // SAFETY: the clique table belongs to the MIP solver's data, which
    // outlives the presolve that uses it.
    pub table: *mut HighsCliqueTable,
    pub col_states: Vec<ColState>,
    pub fixing_queue: Vec<CliqueVar>,
    pub incident_cliques: Vec<HighsInt>,
    pub shortened_clique: Vec<CliqueVar>,
}

impl Default for HPresolveCliqueTable {
    fn default() -> Self {
        HPresolveCliqueTable {
            table: std::ptr::null_mut(),
            col_states: Vec::new(),
            fixing_queue: Vec::new(),
            incident_cliques: Vec::new(),
            shortened_clique: Vec::new(),
        }
    }
}

impl HPresolveCliqueTable {
    fn table(&self) -> &HighsCliqueTable {
        // SAFETY: see the field.
        unsafe { &*self.table }
    }

    pub fn set_clique_table(&mut self, table: *mut HighsCliqueTable) {
        self.table = table;
    }

    pub fn rebuild(&mut self, table: *mut HighsCliqueTable) {
        self.set_clique_table(table);
        let n = self.table().col_deleted.len();
        self.col_states.clear();
        self.col_states.resize(n, ColState::kActive);
    }

    /// The clique table has to be kept up to date as soon as it contains
    /// cliques (issue #3707).
    pub fn is_active(&self) -> bool {
        !self.table.is_null() && self.table().num_cliques() != 0
    }

    pub fn fix_col(&mut self, col: HighsInt, val: bool, implied_fixings: &mut Vec<CliqueVar>) -> bool {
        todo!("HPresolveCliqueTable::fixCol")
    }

    pub fn eliminate_col(&mut self, col: HighsInt) {
        if !self.is_active() {
            return;
        }
        todo!("HPresolveCliqueTable::eliminateCol on an active clique table")
    }

    pub fn substitute_col(&mut self, subst_col: HighsInt, replacement: CliqueVar, implied_fixings: &mut Vec<CliqueVar>) -> bool {
        todo!("HPresolveCliqueTable::substituteCol")
    }

    pub fn is_col_in_clique(&self, col: HighsInt) -> bool {
        let t = self.table();
        t.col_deleted[col as usize] == 0 && (t.num_cliques_col(col, false) != 0 || t.num_cliques_col(col, true) != 0)
    }
}

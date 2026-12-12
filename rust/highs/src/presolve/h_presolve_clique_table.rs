//! Port of `highs/presolve/HPresolveCliqueTable.cpp`, `highs/presolve/HPresolveCliqueTable.h`.

use crate::ext::pdqsort::pdqsort::{pdqsort, pdqsort_by};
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

    fn collect_incident(t: &HighsCliqueTable, index: usize, ids: &mut Vec<HighsInt>) {
        t.inverted_hash_list[index].for_each(|&id, _| ids.push(id));
        t.inverted_hash_list_size_two[index].for_each(|&id, _| ids.push(id));
    }

    fn check_compact_clique(t: &mut HighsCliqueTable, id: HighsInt, short: &mut Vec<CliqueVar>) {
        let q = &t.cliques[id as usize];
        let active = q.num_active();
        if active == 2 || q.num_zero_fixed >= 10.max((q.end - q.start) >> 1) {
            let (equality, origin) = (q.equality, q.origin);
            short.clear();
            short.reserve(active as usize);
            for &v in &t.cliqueentries[q.start as usize..q.end as usize] {
                if t.col_deleted[v.col() as usize] == 0 {
                    short.push(v);
                }
            }
            t.remove_clique(id, false);
            t.do_add_clique(short, equality, origin);
        }
    }

    pub fn fix_col(&mut self, col: HighsInt, val: bool, implied_fixings: &mut Vec<CliqueVar>) -> bool {
        if !self.is_active() {
            return true;
        }
        let state = self.col_states[col as usize];
        if !state.is_active() {
            return state.is_eliminated() || state.is_fixed_to(val);
        }
        // SAFETY: the MIP data owns the table, accessed exclusively during presolve.
        let t = unsafe { &mut *self.table };
        let first = CliqueVar::new(col, val as HighsInt);
        self.fixing_queue.clear();
        self.fixing_queue.push(first);
        let mut next = 0;
        while next < self.fixing_queue.len() {
            let v = self.fixing_queue[next];
            next += 1;
            let c = v.col() as usize;
            let state = self.col_states[c];
            if state.is_eliminated() || state.is_fixed_to(v.val() != 0) {
                continue;
            }
            if state.is_fixed() {
                return false;
            }
            self.col_states[c] = ColState::fixed(v.val() != 0);
            t.col_deleted[c] = 1;
            if v != first {
                implied_fixings.push(v);
            }
            self.incident_cliques.clear();
            Self::collect_incident(t, v.index() as usize, &mut self.incident_cliques);
            for &id in &self.incident_cliques {
                let q = &t.cliques[id as usize];
                if q.start == -1 {
                    continue;
                }
                for &other in &t.cliqueentries[q.start as usize..q.end as usize] {
                    if other.col() == v.col() {
                        continue;
                    }
                    let state = self.col_states[other.col() as usize];
                    if state.is_fixed_to(other.val() != 0) {
                        return false;
                    }
                    if state.is_active() {
                        self.fixing_queue.push(other.complement());
                    }
                }
                t.remove_clique(id, true);
            }
            let index = v.complement().index() as usize;
            self.incident_cliques.clear();
            Self::collect_incident(t, index, &mut self.incident_cliques);
            t.inverted_hash_list[index].clear();
            t.inverted_hash_list_size_two[index].clear();
            for &id in &self.incident_cliques {
                let q = &mut t.cliques[id as usize];
                if q.start == -1 {
                    continue;
                }
                q.num_zero_fixed += 1;
                if q.num_active() <= 1 {
                    if q.equality {
                        if q.num_active() == 0 {
                            return false;
                        }
                        for &other in &t.cliqueentries[q.start as usize..q.end as usize] {
                            if t.col_deleted[other.col() as usize] == 0 {
                                self.fixing_queue.push(other);
                                break;
                            }
                        }
                    }
                    t.remove_clique(id, true);
                } else if !t.in_presolve_probing {
                    Self::check_compact_clique(t, id, &mut self.shortened_clique);
                }
            }
        }
        true
    }

    pub fn eliminate_col(&mut self, col: HighsInt) {
        if !self.is_active() {
            return;
        }
        let c = col as usize;
        if self.col_states[c].is_eliminated() {
            return;
        }
        self.col_states[c] = ColState::kEliminated;
        // SAFETY: the MIP data owns the table throughout presolve.
        let t = unsafe { &mut *self.table };
        if t.col_deleted[c] != 0 {
            return;
        }
        t.col_deleted[c] = 1;
        self.incident_cliques.clear();
        for i in [2 * c, 2 * c + 1] {
            Self::collect_incident(t, i, &mut self.incident_cliques);
            t.inverted_hash_list[i].clear();
            t.inverted_hash_list_size_two[i].clear();
        }
        pdqsort(&mut self.incident_cliques);
        for &id in &self.incident_cliques {
            let q = &mut t.cliques[id as usize];
            if q.start == -1 {
                continue;
            }
            q.num_zero_fixed += 1;
            q.origin = -1;
            q.equality = false;
            if q.num_active() <= 1 {
                t.remove_clique(id, false);
            } else if !t.in_presolve_probing {
                Self::check_compact_clique(t, id, &mut self.shortened_clique);
            }
        }
    }

    pub fn substitute_col(
        &mut self,
        subst_col: HighsInt,
        replacement: CliqueVar,
        implied_fixings: &mut Vec<CliqueVar>,
    ) -> bool {
        if !self.is_active() {
            return true;
        }
        if subst_col == replacement.col() {
            return replacement.val() == 1;
        }
        if !self.col_states[subst_col as usize].is_active() {
            return true;
        }
        let state = self.col_states[replacement.col() as usize];
        if state.is_eliminated() {
            self.eliminate_col(subst_col);
            return true;
        }
        if state.is_fixed() {
            let val = state.is_fixed_to(replacement.val() != 0);
            implied_fixings.push(CliqueVar::new(subst_col, val as HighsInt));
            return self.fix_col(subst_col, val, implied_fixings);
        }
        // SAFETY: the caller owns the table; collect overlaps before editing its hash trees.
        let t = unsafe { &mut *self.table };
        let mut overlaps = Vec::new();
        for val in [0, 1] {
            let v = CliqueVar::new(subst_col, val);
            t.inverted_hash_list[v.index() as usize].for_each(|&id, &sub| {
                if let Some(&rep) = t.inverted_hash_list[replacement.index() as usize]
                    .find(&id)
                    .or_else(|| t.inverted_hash_list[replacement.complement().index() as usize].find(&id))
                {
                    overlaps.push((id, sub, rep));
                }
            });
            t.inverted_hash_list_size_two[v.index() as usize].for_each(|&id, _| {
                let mut sub = t.cliques[id as usize].start;
                let mut rep = sub + 1;
                if t.cliqueentries[rep as usize] == v {
                    std::mem::swap(&mut sub, &mut rep);
                }
                if t.cliqueentries[rep as usize].col() == replacement.col() {
                    overlaps.push((id, sub, rep));
                }
            });
        }
        pdqsort_by(&mut overlaps, |a, b| a.0 < b.0);
        let mut potential = Vec::new();
        for (id, sub, rep) in overlaps {
            let q = &mut t.cliques[id as usize];
            if q.start == -1 {
                continue;
            }
            q.origin = -1;
            let equality = q.equality;
            let subst = if t.cliqueentries[sub as usize].val() != 0 {
                replacement
            } else {
                replacement.complement()
            };
            let opposite = subst.val() != t.cliqueentries[rep as usize].val();
            if !opposite {
                potential.push(subst.complement());
            }
            self.shortened_clique.clear();
            for i in q.start..q.end {
                let v = t.cliqueentries[i as usize];
                if i == sub || i == rep || t.col_deleted[v.col() as usize] != 0 {
                    continue;
                }
                if opposite {
                    potential.push(v.complement());
                } else {
                    self.shortened_clique.push(v);
                }
            }
            t.remove_clique(id, false);
            if opposite {
                continue;
            }
            if self.shortened_clique.len() >= 2 {
                t.do_add_clique(&self.shortened_clique, equality, -1);
            } else if equality {
                if self.shortened_clique.is_empty() {
                    return false;
                }
                potential.push(self.shortened_clique[0]);
            }
        }
        t.replace_literal(CliqueVar::new(subst_col, 1), replacement);
        t.replace_literal(CliqueVar::new(subst_col, 0), replacement.complement());
        self.col_states[subst_col as usize] = ColState::kEliminated;
        t.col_deleted[subst_col as usize] = 1;
        for v in potential {
            let state = self.col_states[v.col() as usize];
            if state.is_eliminated() || state.is_fixed_to(v.val() != 0) {
                continue;
            }
            if state.is_fixed() {
                return false;
            }
            implied_fixings.push(v);
            if !self.fix_col(v.col(), v.val() != 0, implied_fixings) {
                return false;
            }
        }
        true
    }

    pub fn is_col_in_clique(&self, col: HighsInt) -> bool {
        let t = self.table();
        t.col_deleted[col as usize] == 0 && (t.num_cliques_col(col, false) != 0 || t.num_cliques_col(col, true) != 0)
    }
}

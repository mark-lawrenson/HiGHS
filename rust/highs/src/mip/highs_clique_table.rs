//! Port of `mip/HighsCliqueTable.h` and `mip/HighsCliqueTable.cpp`.
use crate::lp_data::h_const::kHighsIInf;
use crate::lp_data::highs_lp::HighsLp;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::presolve::highs_postsolve_stack::HighsPostsolveStack;
use crate::util::highs_hash::{HighsHashTable, HighsHashable};
use crate::util::highs_hash_tree::HighsHashTree;
use crate::util::highs_int::HighsInt;
use crate::util::highs_random::HighsRandom;
use std::collections::BTreeSet;
use crate::ext::pdqsort::pdqsort::{pdqsort, pdqsort_branchless_by, pdqsort_by};
use crate::mip::highs_domain::Reason;
use crate::mip::highs_redcost_fixing::OrdF64;

/// `HighsCliqueTable::CliqueVar`: the C++ bit field `col : 31, val : 1`,
/// packed into one `u32` as the compiler lays it out (col in the low 31
/// bits), so that hashing its bytes gives the C++ hash.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CliqueVar(pub u32);

impl CliqueVar {
    #[inline]
    pub fn new(col: HighsInt, val: HighsInt) -> Self {
        CliqueVar((col as u32 & 0x7fff_ffff) | ((val as u32 & 1) << 31))
    }
    #[inline]
    pub fn col(&self) -> HighsInt {
        (self.0 & 0x7fff_ffff) as HighsInt
    }
    #[inline]
    pub fn val(&self) -> HighsInt {
        (self.0 >> 31) as HighsInt
    }
    #[inline]
    pub fn set_col(&mut self, col: HighsInt) {
        self.0 = (self.0 & 0x8000_0000) | (col as u32 & 0x7fff_ffff);
    }
    #[inline]
    pub fn set_val(&mut self, val: HighsInt) {
        self.0 = (self.0 & 0x7fff_ffff) | ((val as u32 & 1) << 31);
    }
    #[inline]
    pub fn index(&self) -> HighsInt {
        2 * self.col() + self.val()
    }
    #[inline]
    pub fn weight(&self, sol: &[f64]) -> f64 {
        if self.val() != 0 { sol[self.col() as usize] } else { 1.0 - sol[self.col() as usize] }
    }
    #[inline]
    pub fn complement(&self) -> CliqueVar {
        CliqueVar::new(self.col(), 1 - self.val())
    }
}

impl HighsHashable for CliqueVar {
    const SIZE: usize = 4;
    const ALIGN: usize = 4;
    fn write_bytes(&self, out: &mut [u8]) {
        out[..4].copy_from_slice(&self.0.to_ne_bytes());
    }
}

/// `HighsCliqueTable::Clique`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Clique {
    pub start: HighsInt,
    pub end: HighsInt,
    pub origin: HighsInt,
    pub num_zero_fixed: HighsInt,
    pub equality: bool,
}

impl Clique {
    pub fn num_active(&self) -> HighsInt {
        self.end - self.start - self.num_zero_fixed
    }
}

/// `HighsCliqueTable::Substitution`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Substitution {
    pub substcol: HighsInt,
    pub replace: CliqueVar,
}

/// `HighsCliqueTable::SizeTwoLinks`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SizeTwoLinks {
    pub prev: HighsInt,
    pub next: HighsInt,
}

/// `HighsCliqueTable::BronKerboschData`.
pub struct BronKerboschData<'a> {
    pub sol: &'a [f64],
    pub p: Vec<CliqueVar>,
    pub r: Vec<CliqueVar>,
    pub z: Vec<CliqueVar>,
    pub cliques: Vec<Vec<CliqueVar>>,
    pub neighbourhood_inds: Vec<HighsInt>,
    pub w_r: f64,
    pub min_w: f64,
    pub feastol: f64,
    pub ncalls: HighsInt,
    pub maxcalls: HighsInt,
    pub maxcliques: HighsInt,
    pub max_neighbourhood_queries: i64,
    pub num_neighbourhood_queries: i64,
}

impl<'a> BronKerboschData<'a> {
    pub fn new(sol: &'a [f64]) -> Self {
        BronKerboschData {
            sol,
            p: Vec::new(),
            r: Vec::new(),
            z: Vec::new(),
            cliques: Vec::new(),
            neighbourhood_inds: Vec::new(),
            w_r: 0.0,
            min_w: 1.05,
            feastol: 1e-6,
            ncalls: 0,
            maxcalls: 10000,
            maxcliques: 100,
            max_neighbourhood_queries: i64::MAX,
            num_neighbourhood_queries: 0,
        }
    }

    pub fn stop(&self) -> bool {
        self.maxcalls == self.ncalls || self.cliques.len() as i32 == self.maxcliques || self.num_neighbourhood_queries > self.max_neighbourhood_queries
    }
}

pub struct HighsCliqueTable {
    pub cliqueentries: Vec<CliqueVar>,

    pub inverted_hash_list: Vec<HighsHashTree<HighsInt, HighsInt>>,
    pub inverted_hash_list_size_two: Vec<HighsHashTree<HighsInt>>,
    pub size_two_cliques: HighsHashTable<(CliqueVar, CliqueVar), HighsInt>,
    // the clique table may contain several size-two cliques on the same edge;
    // sizeTwoCliques stores one of them, and all of them are kept in a doubly
    // linked list (indexed by clique id, -1 marks the ends)
    pub size_two_links: Vec<SizeTwoLinks>,

    pub freespaces: BTreeSet<(HighsInt, HighsInt)>,
    pub freeslots: Vec<HighsInt>,
    pub cliques: Vec<Clique>,
    pub numcliquesvar: Vec<HighsInt>,
    pub infeasvertexstack: Vec<CliqueVar>,

    pub colsubstituted: Vec<HighsInt>,
    pub substitutions: Vec<Substitution>,
    pub deletedrows: Vec<HighsInt>,
    pub cliqueextensions: Vec<(HighsInt, CliqueVar)>,
    pub iscandidate: Vec<u8>,
    // position of each clique variable (by index()) in the vector that is
    // being partitioned into cliques, -1 for variables that are not being
    // partitioned; scratch storage of the partition functions
    pub clq_var_pos: Vec<HighsInt>,
    pub col_deleted: Vec<u8>,
    pub cliquehits: Vec<u32>,
    pub cliquehitinds: Vec<HighsInt>,

    pub randgen: HighsRandom,
    pub nfixings: HighsInt,
    pub num_entries: HighsInt,
    pub max_entries: HighsInt,
    pub min_entries_for_parallelism: HighsInt,
    pub in_presolve_probing: bool,
    pub allow_parallel: bool,

    pub num_neighbourhood_queries: i64,
}

impl HighsCliqueTable {
    pub fn new(ncols: HighsInt) -> Self {
        let mut s = HighsCliqueTable {
            cliqueentries: Vec::new(),
            inverted_hash_list: Vec::new(),
            inverted_hash_list_size_two: Vec::new(),
            size_two_cliques: HighsHashTable::new(),
            size_two_links: Vec::new(),
            freespaces: BTreeSet::new(),
            freeslots: Vec::new(),
            cliques: Vec::new(),
            numcliquesvar: Vec::new(),
            infeasvertexstack: Vec::new(),
            colsubstituted: Vec::new(),
            substitutions: Vec::new(),
            deletedrows: Vec::new(),
            cliqueextensions: Vec::new(),
            iscandidate: Vec::new(),
            clq_var_pos: Vec::new(),
            col_deleted: Vec::new(),
            cliquehits: Vec::new(),
            cliquehitinds: Vec::new(),
            randgen: HighsRandom::new(0),
            nfixings: 0,
            num_entries: 0,
            max_entries: kHighsIInf,
            min_entries_for_parallelism: kHighsIInf,
            in_presolve_probing: false,
            allow_parallel: true,
            num_neighbourhood_queries: 0,
        };
        s.resize(ncols as usize);
        s
    }

    pub fn resize(&mut self, ncols: usize) {
        self.inverted_hash_list.resize_with(2 * ncols, Default::default);
        self.inverted_hash_list_size_two.resize_with(2 * ncols, Default::default);
        self.numcliquesvar.resize(2 * ncols, 0);
        self.clq_var_pos.resize(2 * ncols, -1);
        self.colsubstituted.resize(ncols, 0);
        self.col_deleted.resize(ncols, 0);
    }

    pub fn set_in_presolve_probing_flag(&mut self, in_presolve_probing: bool) {
        self.in_presolve_probing = in_presolve_probing;
    }

    pub fn get_num_entries(&self) -> HighsInt {
        self.num_entries
    }

    pub fn get_randgen(&mut self) -> &mut HighsRandom {
        &mut self.randgen
    }

    pub fn get_num_neighbourhood_queries(&mut self) -> &mut i64 {
        &mut self.num_neighbourhood_queries
    }

    // ---- private methods of the C++ ----

    pub fn unlink(&mut self, pos: HighsInt, cliqueid: HighsInt) {
        debug_assert!(pos >= 0);
        let idx = self.cliqueentries[pos as usize].index() as usize;
        self.numcliquesvar[idx] -= 1;
        let cliquelen = self.cliques[cliqueid as usize].end - self.cliques[cliqueid as usize].start;
        if cliquelen == 2 {
            self.inverted_hash_list_size_two[idx].erase(&cliqueid);
        } else {
            self.inverted_hash_list[idx].erase(&cliqueid);
        }
    }

    pub fn link(&mut self, pos: HighsInt, cliqueid: HighsInt) {
        debug_assert!(pos >= 0);
        debug_assert!(self.col_deleted[self.cliqueentries[pos as usize].col() as usize] == 0);
        let idx = self.cliqueentries[pos as usize].index() as usize;
        self.numcliquesvar[idx] += 1;
        let cliquelen = self.cliques[cliqueid as usize].end - self.cliques[cliqueid as usize].start;
        if cliquelen == 2 {
            self.inverted_hash_list_size_two[idx].insert(cliqueid, ());
        } else {
            self.inverted_hash_list[idx].insert(cliqueid, pos);
        }
    }

    /// `findCommonCliqueId(numQueries, v1, v2) const`.
    pub fn find_common_clique_id_counted(&self, num_queries: &mut i64, v1: CliqueVar, v2: CliqueVar) -> HighsInt {
        *num_queries += 1;
        if !self.inverted_hash_list_size_two[v1.index() as usize].empty()
            && !self.inverted_hash_list_size_two[v2.index() as usize].empty()
        {
            if let Some(&id) = self.size_two_cliques.find(&sorted_edge(v1, v2)) {
                return id;
            }
        }
        let h1 = &self.inverted_hash_list[v1.index() as usize];
        let h2 = &self.inverted_hash_list[v2.index() as usize];
        match h1.find_common(h2) {
            Some(e) => *e.key(),
            None => -1,
        }
    }

    /// `findCommonCliqueId(v1, v2)`: counts in `numNeighbourhoodQueries`.
    pub fn find_common_clique_id(&mut self, v1: CliqueVar, v2: CliqueVar) -> HighsInt {
        let mut n = self.num_neighbourhood_queries;
        let r = self.find_common_clique_id_counted(&mut n, v1, v2);
        self.num_neighbourhood_queries = n;
        r
    }

    pub fn process_infeasible_vertices(&mut self, domain: &mut HighsDomain) {
        todo!("HighsCliqueTable::processInfeasibleVertices")
    }

    pub fn propagate_and_cleanup(&mut self, globaldom: &mut HighsDomain) {
        todo!("HighsCliqueTable::propagateAndCleanup")
    }

    pub fn add_size_two_clique(&mut self, cliqueid: HighsInt) {
        let start = self.cliques[cliqueid as usize].start;
        if self.cliques[cliqueid as usize].end - start != 2 {
            return;
        }
        let edge = sorted_edge(self.cliqueentries[start as usize], self.cliqueentries[start as usize + 1]);
        let prev = match self.size_two_cliques.find(&edge) {
            None => {
                // first clique on this edge
                self.size_two_cliques.insert(edge, cliqueid);
                self.size_two_links[cliqueid as usize] = SizeTwoLinks { prev: -1, next: -1 };
                return;
            }
            Some(&p) => p,
        };
        // insert the clique after the stored one
        let next = self.size_two_links[prev as usize].next;
        self.size_two_links[cliqueid as usize] = SizeTwoLinks { prev, next };
        self.size_two_links[prev as usize].next = cliqueid;
        if next != -1 {
            self.size_two_links[next as usize].prev = cliqueid;
        }
    }

    pub fn remove_size_two_clique(&mut self, cliqueid: HighsInt) {
        let start = self.cliques[cliqueid as usize].start;
        if self.cliques[cliqueid as usize].end - start != 2 {
            return;
        }
        let prev = self.size_two_links[cliqueid as usize].prev;
        let next = self.size_two_links[cliqueid as usize].next;
        if prev != -1 {
            self.size_two_links[prev as usize].next = next;
        } else {
            // the clique is the stored one, so store the next one if there is one
            let edge = sorted_edge(self.cliqueentries[start as usize], self.cliqueentries[start as usize + 1]);
            let id = self.size_two_cliques.find_mut(&edge);
            debug_assert!(id.as_ref().map_or(false, |x| **x == cliqueid));
            if next != -1 {
                *id.unwrap() = next;
            } else {
                self.size_two_cliques.erase(&edge);
            }
        }
        if next != -1 {
            self.size_two_links[next as usize].prev = prev;
        }
        self.size_two_links[cliqueid as usize] = SizeTwoLinks { prev: -1, next: -1 };
    }

    pub fn record_substitution(&mut self, substitution: Substitution) {
        self.substitutions.push(substitution);
        self.colsubstituted[substitution.substcol as usize] = self.substitutions.len() as HighsInt;

        self.replace_literal(CliqueVar::new(substitution.substcol, 1), substitution.replace);
        self.replace_literal(CliqueVar::new(substitution.substcol, 0), substitution.replace.complement());
    }

    pub fn replace_literal(&mut self, substituted_var: CliqueVar, replacement_var: CliqueVar) {
        let si = substituted_var.index() as usize;
        let ri = replacement_var.index() as usize;
        self.numcliquesvar[ri] += self.numcliquesvar[si];
        self.numcliquesvar[si] = 0;

        let subst_list = std::mem::take(&mut self.inverted_hash_list[si]);
        {
            let replace_list = &mut self.inverted_hash_list[ri];
            let entries = &mut self.cliqueentries;
            subst_list.for_each(|&cliqueid, &location| {
                replace_list.insert(cliqueid, location);
                entries[location as usize] = replacement_var;
            });
        }
        // subst_list is dropped: substList.clear()

        let subst_list_size_two = std::mem::take(&mut self.inverted_hash_list_size_two[si]);
        let mut ids: Vec<HighsInt> = Vec::new();
        subst_list_size_two.for_each(|&cliqueid, _| ids.push(cliqueid));
        for cliqueid in ids {
            let mut pos = self.cliques[cliqueid as usize].start;
            let mut other_pos = pos + 1;

            if self.cliqueentries[other_pos as usize] == substituted_var {
                std::mem::swap(&mut pos, &mut other_pos);
            }

            self.inverted_hash_list_size_two[ri].insert(cliqueid, ());
            self.remove_size_two_clique(cliqueid);
            self.cliqueentries[pos as usize] = replacement_var;
            self.add_size_two_clique(cliqueid);
        }
    }

    // ---- public methods ----

    pub fn partition_neighbourhood(&self, neighbourhood_inds: &mut Vec<HighsInt>, num_neighbourhood_queries: &mut i64, v: CliqueVar, q: &mut [CliqueVar]) -> HighsInt {
        self.query_neighbourhood(neighbourhood_inds, num_neighbourhood_queries, v, q);

        for i in 0..neighbourhood_inds.len() {
            q.swap(i, neighbourhood_inds[i] as usize);
        }

        neighbourhood_inds.len() as HighsInt
    }

    pub fn shrink_to_neighbourhood(&mut self, neighbourhood_inds: &mut Vec<HighsInt>, num_neighbourhood_queries: &mut i64, v: CliqueVar, q: &mut [CliqueVar]) -> HighsInt {
        self.query_neighbourhood(neighbourhood_inds, num_neighbourhood_queries, v, q);

        for i in 0..neighbourhood_inds.len() {
            q[i] = q[neighbourhood_inds[i] as usize];
        }

        neighbourhood_inds.len() as HighsInt
    }

    /// `fixCol(globaldom, v, doProcessInfeasibleVertices = false)`.
    pub fn fix_col(&mut self, globaldom: &mut HighsDomain, v: CliqueVar, do_process_infeasible_vertices: bool) -> bool {
        let wasfixed = globaldom.is_fixed(v.col());
        globaldom.fix_col(v.col(), (1 - v.val()) as f64, Reason::unspecified());
        if globaldom.infeasible() {
            return false;
        }
        if !wasfixed {
            self.nfixings += 1;
            self.infeasvertexstack.push(v);
            if do_process_infeasible_vertices {
                self.process_infeasible_vertices(globaldom);
            }
        }
        true
    }

    pub fn process_new_edge(&mut self, globaldom: &mut HighsDomain, mut v1: CliqueVar, mut v2: CliqueVar) -> bool {
        if v1.col() == v2.col() {
            if v1.val() == v2.val() {
                self.fix_col(globaldom, v1, true);
                return false;
            }
            return true;
        }

        if self.have_common_clique(v1.complement(), v2) {
            self.fix_col(globaldom, v2, true);
            false
        } else if self.have_common_clique(v2.complement(), v1) {
            self.fix_col(globaldom, v1, true);
            false
        } else {
            // return if complements are not in a clique
            if !self.found_cover(globaldom, v1.complement(), v2.complement()) {
                return false;
            }
            if globaldom.infeasible() {
                return true;
            }

            self.found_cover(globaldom, v1, v2);
            if globaldom.is_fixed(v1.col()) || globaldom.is_fixed(v2.col()) || globaldom.infeasible() {
                return true;
            }

            let substitution = if v2.col() < v1.col() {
                if v1.val() == 1 {
                    v2 = v2.complement();
                }
                Substitution { substcol: v1.col(), replace: v2 }
            } else {
                if v2.val() == 1 {
                    v1 = v1.complement();
                }
                Substitution { substcol: v2.col(), replace: v1 }
            };

            self.record_substitution(substitution);

            true
        }
    }

    /// `doAddClique(cliquevars, numcliquevars, equality = false, origin = kHighsIInf)`.
    pub fn do_add_clique(&mut self, cliquevars: &[CliqueVar], equality: bool, origin: HighsInt) {
        let numcliquevars = cliquevars.len() as HighsInt;
        let cliqueid: HighsInt;

        if self.freeslots.is_empty() {
            cliqueid = self.cliques.len() as HighsInt;
            self.cliques.push(Clique::default());
            self.size_two_links.push(SizeTwoLinks { prev: -1, next: -1 });
        } else {
            cliqueid = self.freeslots.pop().unwrap();
        }
        let cid = cliqueid as usize;

        self.cliques[cid].equality = equality;
        self.cliques[cid].origin = origin;

        let max_end: HighsInt;
        let found = if self.freespaces.is_empty() {
            None
        } else {
            self.freespaces.range((numcliquevars, -1)..).next().copied()
        };
        match found {
            None => {
                self.cliques[cid].start = self.cliqueentries.len() as HighsInt;
                self.cliques[cid].end = self.cliques[cid].start + numcliquevars;
                max_end = self.cliques[cid].end;
                self.cliqueentries.resize(self.cliques[cid].end as usize, CliqueVar::default());
            }
            Some(freespace) => {
                self.freespaces.remove(&freespace);
                self.cliques[cid].start = freespace.1;
                self.cliques[cid].end = self.cliques[cid].start + numcliquevars;
                max_end = self.cliques[cid].start + freespace.0;
            }
        }

        self.cliques[cid].num_zero_fixed = 0;

        let mut fixtozero = false;
        let mut k = self.cliques[cid].start;
        for i in 0..numcliquevars as usize {
            let mut v = cliquevars[i];

            self.resolve_substitution(&mut v);

            if fixtozero {
                self.infeasvertexstack.push(v);
                continue;
            }

            // due to substitutions the variable may occur together with its
            // complement in this clique and we can fix all other variables in the
            // clique to zero:
            //          x + ~x + ... <= 1
            //   <=> x + 1 - x + ... <= 1
            //   <=>             ... <= 0
            let clq_has_v_compl = if numcliquevars == 2 {
                self.inverted_hash_list_size_two[v.complement().index() as usize].contains(&cliqueid)
            } else {
                self.inverted_hash_list[v.complement().index() as usize].contains(&cliqueid)
            };

            if clq_has_v_compl {
                fixtozero = true;
                for j in self.cliques[cid].start..k {
                    if self.cliqueentries[j as usize].col() != v.col() {
                        self.infeasvertexstack.push(self.cliqueentries[j as usize]);
                    }
                    self.unlink(j, cliqueid);
                }
                k = self.cliques[cid].start;
                continue;
            }

            // due to substitutions the variable may occur twice in this clique and
            // we can fix it to zero:  x + x + ... <= 1  <=>  2x <= 1 <=> x <= 0.5
            // <=> x = 0
            let inserted = if numcliquevars == 2 {
                self.inverted_hash_list_size_two[v.index() as usize].insert(cliqueid, ())
            } else {
                self.inverted_hash_list[v.index() as usize].insert(cliqueid, k)
            };

            if !inserted {
                self.infeasvertexstack.push(v);
                continue;
            }

            self.cliqueentries[k as usize] = v;
            self.numcliquesvar[v.index() as usize] += 1;
            k += 1;
        }

        if max_end > k {
            if self.cliqueentries.len() as HighsInt == max_end {
                self.cliqueentries.truncate(k as usize);
            } else {
                self.freespaces.insert((max_end - k, k));
            }

            if self.cliques[cid].end > k {
                match k - self.cliques[cid].start {
                    0 => {
                        // clique empty, so just mark it as deleted
                        self.cliques[cid].start = -1;
                        self.cliques[cid].end = -1;
                        self.freeslots.push(cliqueid);
                        return;
                    }
                    1 => {
                        // size 1 clique is redundant, so unlink the single linked
                        // entry and mark it as deleted
                        self.unlink(self.cliques[cid].start, cliqueid);
                        self.cliques[cid].start = -1;
                        self.cliques[cid].end = -1;
                        self.freeslots.push(cliqueid);
                        return;
                    }
                    2 => {
                        // due to substitutions the clique became smaller and is now
                        // of size two as a result we need to link it to the size
                        // two cliqueset instead of the normal cliqueset
                        let start = self.cliques[cid].start;
                        self.unlink(start, cliqueid);
                        self.unlink(start + 1, cliqueid);

                        self.cliques[cid].end = k;

                        self.link(start, cliqueid);
                        self.link(start + 1, cliqueid);
                    }
                    _ => {
                        self.cliques[cid].end = k;
                    }
                }
            }
        }

        let clique_len = self.cliques[cid].end - self.cliques[cid].start;
        self.num_entries += clique_len;
        self.add_size_two_clique(cliqueid);
    }

    /// `addClique(mipsolver, cliquevars, numcliquevars, equality = false, origin = kHighsIInf)`.
    pub fn add_clique(&mut self, mipsolver: &HighsMipSolver, cliquevars: &mut [CliqueVar], equality: bool, origin: HighsInt) {
        // SAFETY: the C++ takes the global domain of the const solver's mipdata_;
        // the clique table is a different member of it.
        let globaldom: &mut HighsDomain = unsafe { (*mipsolver.mipdata_ptr()).get_domain_mut() };
        mipsolver.mipdata().debug_solution.check_clique(cliquevars);

        // lambda for checking the (complemented) clique
        let check_clique = |t: &mut HighsCliqueTable, cv: &mut [CliqueVar], gd: &mut HighsDomain, has_new_edge: &mut bool, complement: bool| {
            if complement {
                for v in cv.iter_mut() {
                    *v = v.complement();
                }
            }
            let done = t.fix_all_vars_in_clique(mipsolver, gd, cv, has_new_edge);
            if complement {
                for v in cv.iter_mut() {
                    *v = v.complement();
                }
            }
            done
        };

        // resolve substitutions
        for v in cliquevars.iter_mut() {
            self.resolve_substitution(v);
        }

        // initialise flag
        let mut has_new_edge = false;

        // check if all variables can be fixed or infeasibility is detected
        if check_clique(self, cliquevars, globaldom, &mut has_new_edge, false) {
            return;
        }
        if globaldom.infeasible() {
            return;
        }

        if cliquevars.len() == 2 && equality {
            // try complemented clique
            if check_clique(self, cliquevars, globaldom, &mut has_new_edge, true) {
                return;
            }
            if globaldom.infeasible() {
                return;
            }
        }

        if !has_new_edge && origin == kHighsIInf {
            return;
        }

        // processing the new edges above may have fixed an entry to one (e.g. a
        // column and its complement after resolving substitutions). then every
        // other entry is zero, and dropping the fixed entries below would leave a
        // wrong equality clique
        if self.fix_others_if_one_is_set(globaldom, cliquevars) {
            return;
        }

        let numcliquevars = remove_if_clq(cliquevars, |v| globaldom.is_fixed(v.col()));
        if numcliquevars < 2 {
            return;
        }

        self.do_add_clique(&cliquevars[..numcliquevars], equality, origin);
        self.process_infeasible_vertices(globaldom);
    }

    /// `removeClique(cliqueid, recordDeletedRow = true)`.
    pub fn remove_clique(&mut self, cliqueid: HighsInt, record_deleted_row: bool) {
        let cid = cliqueid as usize;
        if record_deleted_row && self.cliques[cid].origin != kHighsIInf && self.cliques[cid].origin != -1 {
            self.deletedrows.push(self.cliques[cid].origin);
        }

        let start = self.cliques[cid].start;
        debug_assert!(start != -1);
        let end = self.cliques[cid].end;
        let len = end - start;
        self.remove_size_two_clique(cliqueid);

        for i in start..end {
            self.unlink(i, cliqueid);
        }

        self.freeslots.push(cliqueid);
        self.freespaces.insert((len, start));

        self.cliques[cid].start = -1;
        self.cliques[cid].end = -1;
        self.num_entries -= len;
    }

    pub fn fix_last_active_and_remove(&mut self, globaldom: &mut HighsDomain, cliqueid: HighsInt) {
        let cid = cliqueid as usize;
        if self.cliques[cid].equality && self.cliques[cid].num_active() == 1 {
            for i in self.cliques[cid].start..self.cliques[cid].end {
                let e = self.cliqueentries[i as usize];
                if self.col_deleted[e.col() as usize] != 0 {
                    continue;
                }
                if !globaldom.is_fixed(e.col()) {
                    self.fix_col(globaldom, e.complement(), false);
                } else if globaldom.col_lower_[e.col() as usize] != e.val() as f64 {
                    globaldom.mark_infeasible(Reason::unspecified());
                }
                break;
            }
        }
        self.remove_clique(cliqueid, true);
    }

    /// `resolveSubstitution(CliqueVar& v)`.
    pub fn resolve_substitution(&self, v: &mut CliqueVar) {
        while self.colsubstituted[v.col() as usize] != 0 {
            let subst = self.substitutions[self.colsubstituted[v.col() as usize] as usize - 1];
            *v = if v.val() == 1 { subst.replace } else { subst.replace.complement() };
        }
    }

    /// `resolveSubstitution(col, val, rhs)`.
    pub fn resolve_substitution_col(&self, col: &mut HighsInt, val: &mut f64, offset: &mut f64) {
        while self.colsubstituted[*col as usize] != 0 {
            let subst = self.substitutions[self.colsubstituted[*col as usize] as usize - 1];
            if subst.replace.val() == 0 {
                *offset += *val;
                *val = -*val;
            }
            *col = subst.replace.col();
        }
    }

    pub fn get_deleted_rows(&mut self) -> &mut Vec<HighsInt> {
        &mut self.deletedrows
    }

    pub fn get_substitutions(&self) -> &Vec<Substitution> {
        &self.substitutions
    }

    pub fn clear_substitutions(&mut self) {
        for subst in self.substitutions.iter() {
            self.colsubstituted[subst.substcol as usize] = 0;
        }
        self.substitutions.clear();
    }

    pub fn get_substitution(&self, col: HighsInt) -> Option<&Substitution> {
        let c = self.colsubstituted[col as usize];
        if c != 0 { Some(&self.substitutions[c as usize - 1]) } else { None }
    }

    pub fn get_clique_extensions(&mut self) -> &mut Vec<(HighsInt, CliqueVar)> {
        &mut self.cliqueextensions
    }

    pub fn set_max_entries(&mut self, num_nz: HighsInt) {
        self.max_entries = 2000000 + 10 * num_nz;
    }

    pub fn set_min_entries_for_parallelism(&mut self, min_entries_for_parallelism: HighsInt) {
        self.min_entries_for_parallelism = min_entries_for_parallelism;
    }

    pub fn is_full(&self) -> bool {
        self.num_entries >= self.max_entries
    }

    pub fn get_num_fixings(&self) -> HighsInt {
        self.nfixings
    }

    /// `cliquePartition(clqVars, partitionStart)`.
    pub fn clique_partition(&mut self, clq_vars: &mut Vec<CliqueVar>, partition_start: &mut Vec<HighsInt>) {
        let n = clq_vars.len() as HighsInt;
        self.randgen.shuffle(clq_vars.as_mut_slice(), n);

        let mut neighbourhood_inds: Vec<HighsInt> = Vec::with_capacity(clq_vars.len());

        let num_clq_vars = n;
        partition_start.clear();
        partition_start.reserve(clq_vars.len());

        let mut vars = IndexedCliqueVars::new(std::mem::take(clq_vars), std::mem::take(&mut self.clq_var_pos));
        let mut pos = 0;
        while pos < num_clq_vars {
            partition_start.push(pos);
            pos = self.extend_clique(&mut neighbourhood_inds, &mut vars, pos, num_clq_vars, None);
        }
        partition_start.push(num_clq_vars);
        let (e, p) = vars.finish();
        *clq_vars = e;
        self.clq_var_pos = p;
    }

    /// `cliquePartition(objective, clqVars, partitionStart)`.
    pub fn clique_partition_objective(&mut self, objective: &[f64], clq_vars: &mut Vec<CliqueVar>, partition_start: &mut Vec<HighsInt>) {
        let n = clq_vars.len() as HighsInt;
        self.randgen.shuffle(clq_vars.as_mut_slice(), n);

        let mut objective_order = |v1: &CliqueVar, v2: &CliqueVar| {
            (2 * v1.val() - 1) as f64 * objective[v1.col() as usize] > (2 * v2.val() - 1) as f64 * objective[v2.col() as usize]
        };
        pdqsort_branchless_by(clq_vars.as_mut_slice(), |a, b| objective_order(a, b));

        let mut neighbourhood_inds: Vec<HighsInt> = Vec::with_capacity(clq_vars.len());

        let num_clq_vars = n;
        partition_start.clear();
        partition_start.reserve(clq_vars.len());
        let mut extension_end = num_clq_vars;
        partition_start.push(0);
        let mut last_swapped_index: HighsInt = 0;
        let mut vars = IndexedCliqueVars::new(std::mem::take(clq_vars), std::mem::take(&mut self.clq_var_pos));
        for i in 0..num_clq_vars {
            if i == extension_end {
                partition_start.push(i);
                extension_end = num_clq_vars;
                if last_swapped_index >= i {
                    vars.sort(i, last_swapped_index + 1, &mut objective_order);
                }
                last_swapped_index = 0;
            }
            let v = vars.entries[i as usize];
            let extension_start = i + 1;
            let mut nq = self.num_neighbourhood_queries;
            extension_end =
                self.partition_neighbourhood_indexed(&mut neighbourhood_inds, &mut nq, v, &mut vars, extension_start, extension_end)
                    + extension_start;
            self.num_neighbourhood_queries = nq;
            if let Some(&last) = neighbourhood_inds.last() {
                last_swapped_index = (last + extension_start).max(last_swapped_index);
            }
        }

        partition_start.push(num_clq_vars);
        let (e, p) = vars.finish();
        *clq_vars = e;
        self.clq_var_pos = p;
    }

    pub fn clique_cover(&mut self, clq_vars: &mut Vec<CliqueVar>, cover: &mut Vec<Vec<CliqueVar>>) {
        cover.clear();
        if clq_vars.is_empty() {
            return;
        }

        let numcliquesvar = self.numcliquesvar.clone();
        let mut candidate_order =
            |a: &CliqueVar, b: &CliqueVar| numcliquesvar[a.index() as usize] > numcliquesvar[b.index() as usize];

        let mut neighbourhood_inds: Vec<HighsInt> = Vec::with_capacity(clq_vars.len());

        let num_clq_vars = clq_vars.len() as HighsInt;
        let mut pos = 0;

        let mut vars = IndexedCliqueVars::new(std::mem::take(clq_vars), std::mem::take(&mut self.clq_var_pos));
        while pos < num_clq_vars {
            let clique_end = self.extend_clique(&mut neighbourhood_inds, &mut vars, pos, num_clq_vars, Some(&mut candidate_order));

            let mut clique: Vec<CliqueVar> = vars.entries[pos as usize..clique_end as usize].to_vec();

            for i in 0..pos as usize {
                let ci = vars.entries[i];
                let n0 = clique.len();
                let mut all = true;
                for k in 0..n0 {
                    if !self.have_common_clique(ci, clique[k]) {
                        all = false;
                        break;
                    }
                }
                if all {
                    clique.push(ci);
                }
            }

            cover.push(clique);
            pos = clique_end;
        }
        let (e, p) = vars.finish();
        *clq_vars = e;
        self.clq_var_pos = p;

        // count variable occurrences
        let mut count: HighsHashTable<HighsInt, HighsInt> = HighsHashTable::new();
        for clique in cover.iter() {
            for var in clique {
                if let Some(c) = count.find_mut(&var.index()) {
                    *c += 1;
                } else {
                    count.insert(var.index(), 1);
                }
            }
        }

        // remove cliques where every member appears in at least one other clique
        let mut kept = 0usize;
        for c in 0..cover.len() {
            let all = cover[c].iter().all(|var| count.find(&var.index()).map_or(0, |x| *x) >= 2);
            if all {
                for var in cover[c].iter() {
                    *count.find_mut(&var.index()).unwrap() -= 1;
                }
            } else {
                cover.swap(kept, c);
                kept += 1;
            }
        }
        cover.truncate(kept);
    }

    pub fn found_cover(&mut self, globaldom: &mut HighsDomain, v1: CliqueVar, v2: CliqueVar) -> bool {
        let mut commonclique = self.find_common_clique_id(v1, v2);
        if commonclique == -1 {
            return false;
        }

        while commonclique != -1 {
            let start = self.cliques[commonclique as usize].start;
            let end = self.cliques[commonclique as usize].end;

            for i in start..end {
                let e = self.cliqueentries[i as usize];
                if e == v1 || e == v2 || self.col_deleted[e.col() as usize] != 0 {
                    continue;
                }
                if !self.fix_col(globaldom, e, false) {
                    return true;
                }
            }

            self.remove_clique(commonclique, true);
            commonclique = self.find_common_clique_id(v1, v2);
        }

        self.process_infeasible_vertices(globaldom);
        true
    }

    /// `extractCliques(mipsolver, transformRows = true)`.
    pub fn extract_cliques(&mut self, mipsolver: &mut HighsMipSolver, transform_rows: bool) {
        todo!("HighsCliqueTable::extractCliques")
    }

    pub fn extract_cliques_from_cut(&mut self, mipsolver: &HighsMipSolver, inds: &[HighsInt], vals: &[f64], rhs: f64) {
        todo!("HighsCliqueTable::extractCliquesFromCut")
    }

    pub fn extract_obj_cliques(&mut self, mipsolver: &mut HighsMipSolver) {
        todo!("HighsCliqueTable::extractObjCliques")
    }

    pub fn vertex_infeasible(&mut self, globaldom: &mut HighsDomain, col: HighsInt, val: HighsInt) {
        todo!("HighsCliqueTable::vertexInfeasible")
    }

    pub fn have_common_clique(&mut self, v1: CliqueVar, v2: CliqueVar) -> bool {
        if v1.col() == v2.col() {
            return false;
        }
        self.find_common_clique_id(v1, v2) != -1
    }

    /// `haveCommonClique(numQueries, v1, v2) const`.
    pub fn have_common_clique_counted(&self, num_queries: &mut i64, v1: CliqueVar, v2: CliqueVar) -> bool {
        if v1.col() == v2.col() {
            return false;
        }
        self.find_common_clique_id_counted(num_queries, v1, v2) != -1
    }

    /// `findCommonClique(v1, v2)`: the entries of a common clique, empty if
    /// there is none.
    pub fn find_common_clique(&mut self, v1: CliqueVar, v2: CliqueVar) -> &[CliqueVar] {
        if v1 == v2 {
            return &[];
        }
        let clq = self.find_common_clique_id(v1, v2);
        if clq == -1 {
            return &[];
        }
        let c = &self.cliques[clq as usize];
        &self.cliqueentries[c.start as usize..c.end as usize]
    }

    pub fn separate_cliques(
        &mut self,
        mipsolver: &HighsMipSolver,
        sol: &[f64],
        cutpool: &mut HighsCutPool,
        feastol: f64,
        // the C++ passes the table's own randgen and query counter when the
        // parallel lock is off; that is `None` here, as two `&mut` would alias
        randgen_and_queries: Option<(&mut HighsRandom, &mut i64)>,
    ) {
        todo!("HighsCliqueTable::separateCliques")
    }

    /// `separateCliques(sol, globaldom, feastol)`.
    pub fn separate_cliques_dom(&mut self, sol: &[f64], globaldom: &HighsDomain, feastol: f64) -> Vec<Vec<CliqueVar>> {
        todo!("HighsCliqueTable::separateCliques")
    }

    pub fn compute_maximal_cliques(&mut self, vars: &[CliqueVar], feastol: f64) -> Vec<Vec<CliqueVar>> {
        todo!("HighsCliqueTable::computeMaximalCliques")
    }

    pub fn cleanup_fixed(&mut self, globaldom: &mut HighsDomain) {
        todo!("HighsCliqueTable::cleanupFixed")
    }

    // fixes the other column of each substitution with one fixed column. the
    // domain must be feasible and set up for propagation
    pub fn fix_substituted_cols(&mut self, globaldom: &mut HighsDomain) {
        todo!("HighsCliqueTable::fixSubstitutedCols")
    }

    pub fn add_implications(&mut self, domain: &mut HighsDomain, col: HighsInt, val: HighsInt) {
        todo!("HighsCliqueTable::addImplications")
    }

    pub fn get_num_implications(&self, col: HighsInt) -> HighsInt {
        todo!("HighsCliqueTable::getNumImplications")
    }

    /// `getNumImplications(col, val)`.
    pub fn get_num_implications_val(&self, col: HighsInt, val: bool) -> HighsInt {
        todo!("HighsCliqueTable::getNumImplications")
    }

    pub fn run_clique_merging(&mut self, globaldomain: &mut HighsDomain) {
        todo!("HighsCliqueTable::runCliqueMerging")
    }

    /// `runCliqueMerging(globaldomain, clique, equation = false)`.
    pub fn run_clique_merging_clique(&mut self, globaldomain: &mut HighsDomain, clique: &mut Vec<CliqueVar>, equation: bool) {
        todo!("HighsCliqueTable::runCliqueMerging")
    }

    pub fn rebuild(&mut self, ncols: HighsInt, post_solve_stack: &HighsPostsolveStack, globaldomain: &HighsDomain, c_index: &[HighsInt], r_index: &[HighsInt]) {
        todo!("HighsCliqueTable::rebuild")
    }

    pub fn build_from(&mut self, orig_model: &HighsLp, init: &HighsCliqueTable) {
        todo!("HighsCliqueTable::buildFrom")
    }

    pub fn num_cliques(&self) -> HighsInt {
        (self.cliques.len() - self.freeslots.len()) as HighsInt
    }

    /// `numCliques(CliqueVar v)`.
    pub fn num_cliques_var(&self, v: CliqueVar) -> HighsInt {
        self.numcliquesvar[v.index() as usize]
    }

    /// `numCliques(col, val)`.
    pub fn num_cliques_col(&self, col: HighsInt, val: bool) -> HighsInt {
        self.numcliquesvar[CliqueVar::new(col, val as HighsInt).index() as usize]
    }

    pub fn set_allow_parallel(&mut self, allow_parallel: bool) {
        self.allow_parallel = allow_parallel;
    }

    /// `runCliqueSubsumption(globaldom, clique)`.
    pub fn run_clique_subsumption(&mut self, globaldom: &HighsDomain, clique: &mut Vec<CliqueVar>) -> HighsInt {
        // remove deleted cols
        let n = remove_if_clq(clique, |v| self.col_deleted[v.col() as usize] != 0);
        clique.truncate(n);

        // return if clique does not have enough elements
        if clique.len() <= 2 {
            return 0;
        }

        // callback for removing cliques
        let mut nremoved: HighsInt = 0;
        let mut redundant = false;
        let mut dominating_origin = kHighsIInf;
        self.clique_subsumption(clique, &mut redundant, &mut dominating_origin, &mut |t: &mut HighsCliqueTable, cliqueid| {
            nremoved += 1;
            t.cliques[cliqueid as usize].origin = kHighsIInf;
            t.remove_clique(cliqueid, true);
        });

        if redundant {
            clique.clear();
        }

        if !self.infeasvertexstack.is_empty() {
            let n = remove_if_clq(clique, |v| globaldom.is_fixed(v.col()));
            clique.truncate(n);
        }

        nremoved
    }

    /// `cliqueSubsumption(clique, redundant, dominatingOrigin, removeCliqueCallback)`.
    pub fn clique_subsumption(
        &mut self,
        clique: &[CliqueVar],
        redundant: &mut bool,
        dominating_origin: &mut HighsInt,
        remove_clique_callback: &mut dyn FnMut(&mut HighsCliqueTable, HighsInt),
    ) {
        // collect indices of cliques that contain variables from the
        // provided vector
        self.collect_cliques(clique);

        // initialise
        *redundant = false;
        *dominating_origin = kHighsIInf;

        let hitinds = std::mem::take(&mut self.cliquehitinds);
        for &cliqueid in hitinds.iter() {
            let cid = cliqueid as usize;
            // remember hits and zero out vector
            let hits = self.cliquehits[cid] as HighsInt;
            self.cliquehits[cid] = 0;

            if hits == clique.len() as HighsInt {
                // clique is redundant
                *redundant = true;
                if self.cliques[cid].origin != kHighsIInf && self.cliques[cid].origin != -1 {
                    *dominating_origin = self.cliques[cid].origin;
                }
            } else if self.cliques[cid].num_active() == hits {
                // clique is subset of another clique
                if self.cliques[cid].equality {
                    // subset of clique is an equality clique (stored in the clique
                    // table), thus the remaining variables can be fixed
                    let size_two = self.cliques[cid].end - self.cliques[cid].start == 2;
                    for &v in clique {
                        let v_has_clq = if size_two {
                            self.inverted_hash_list_size_two[v.index() as usize].contains(&cliqueid)
                        } else {
                            self.inverted_hash_list[v.index() as usize].contains(&cliqueid)
                        };
                        if !v_has_clq {
                            self.infeasvertexstack.push(v);
                        }
                    }
                } else {
                    // clique from clique table contains a subset of the variables,
                    // thus it can be removed
                    remove_clique_callback(self, cliqueid);
                }
            }
        }
        // clear vector of cliques indices
        self.cliquehitinds = hitinds;
        self.cliquehitinds.clear();
    }

    /// `collectCliques(clique)`.
    pub fn collect_cliques(&mut self, clique: &[CliqueVar]) {
        // resize vector
        if self.cliquehits.len() < self.cliques.len() {
            self.cliquehits.resize(self.cliques.len(), 0);
        }
        let hits = &mut self.cliquehits;
        let inds = &mut self.cliquehitinds;
        for &v in clique {
            self.inverted_hash_list[v.index() as usize].for_each(|&cliqueid, _| {
                if hits[cliqueid as usize] == 0 {
                    inds.push(cliqueid);
                }
                hits[cliqueid as usize] += 1;
            });
            self.inverted_hash_list_size_two[v.index() as usize].for_each(|&cliqueid, _| {
                if hits[cliqueid as usize] == 0 {
                    inds.push(cliqueid);
                }
                hits[cliqueid as usize] += 1;
            });
        }
    }

    /// `bronKerboschRecurse(data, Plen, X, Xlen) const`.
    pub fn bron_kerbosch_recurse(&self, data: &mut BronKerboschData, mut plen: HighsInt, x: &[CliqueVar]) {
        let mut w = data.w_r;

        for i in 0..plen as usize {
            w += data.p[i].weight(data.sol);
        }

        if w < data.min_w - data.feastol {
            return;
        }

        if plen == 0 && x.is_empty() {
            let clique = data.r.clone();

            if data.min_w < w - data.feastol {
                data.maxcliques -= data.cliques.len() as HighsInt;
                data.cliques.clear();
                data.min_w = w;
            }
            data.cliques.push(clique);
            // do not further search for cliques that are violated less than this
            // current clique
            return;
        }

        data.ncalls += 1;

        if data.stop() {
            return;
        }

        let mut pivweight = -1.0;
        let mut pivot = CliqueVar::new(0, 0);

        for xi in x {
            if xi.weight(data.sol) > pivweight {
                pivweight = xi.weight(data.sol);
                pivot = *xi;
                if pivweight >= 1.0 - data.feastol {
                    break;
                }
            }
        }

        if pivweight < 1.0 - data.feastol {
            for i in 0..plen as usize {
                if data.p[i].weight(data.sol) > pivweight {
                    pivweight = data.p[i].weight(data.sol);
                    pivot = data.p[i];
                    if pivweight >= 1.0 - data.feastol {
                        break;
                    }
                }
            }
        }

        let mut pminus_nu: Vec<CliqueVar> = Vec::with_capacity(plen as usize);
        let mut ninds = std::mem::take(&mut data.neighbourhood_inds);
        self.query_neighbourhood(&mut ninds, &mut data.num_neighbourhood_queries, pivot, &data.p[..plen as usize]);
        ninds.push(plen);
        let mut k = 0usize;
        for &i in ninds.iter() {
            while (k as HighsInt) < i {
                pminus_nu.push(data.p[k]);
                k += 1;
            }
            k += 1;
        }
        data.neighbourhood_inds = ninds;

        let sol = data.sol;
        pdqsort_by(&mut pminus_nu, |a, b| (a.weight(sol), a.index()) > (b.weight(sol), b.index()));

        let mut local_x: Vec<CliqueVar> = x.to_vec();

        for &v in pminus_nu.iter() {
            let mut ninds = std::mem::take(&mut data.neighbourhood_inds);
            let new_plen =
                self.partition_neighbourhood(&mut ninds, &mut data.num_neighbourhood_queries, v, &mut data.p[..plen as usize]);
            let new_xlen = self.partition_neighbourhood(&mut ninds, &mut data.num_neighbourhood_queries, v, &mut local_x);
            data.neighbourhood_inds = ninds;

            // add v to R, update the weight, and do the recursive call
            data.r.push(v);
            let wv = v.weight(data.sol);
            data.w_r += wv;
            let xs = local_x[..new_xlen as usize].to_vec();
            self.bron_kerbosch_recurse(data, new_plen, &xs);
            if data.stop() {
                return;
            }

            // remove v from R restore the weight and continue the loop in this call
            data.r.pop();
            data.w_r -= wv;

            w -= wv;
            if w < data.min_w {
                return;
            }
            // find the position of v in the vertices removed from P for the
            // recursive call and also remove it from the set P for this call
            let mut vpos: HighsInt = -1;
            for i in new_plen..plen {
                if data.p[i as usize] == v {
                    vpos = i;
                    break;
                }
            }

            // do the removal by first swapping it to the end of P and reduce the
            // size of P accordingly
            debug_assert!(vpos != -1);

            plen -= 1;
            data.p.swap(vpos as usize, plen as usize);

            local_x.push(v);
        }
    }

    /// `queryNeighbourhood(neighbourhoodInds, numQueries, v, q, N) const`. The
    /// C++ splits the queries over the threads when the table is large and then
    /// sorts the indices, which gives the same indices and count as one loop.
    pub fn query_neighbourhood(&self, neighbourhood_inds: &mut Vec<HighsInt>, num_queries: &mut i64, v: CliqueVar, q: &[CliqueVar]) {
        neighbourhood_inds.clear();

        if self.num_cliques_var(v) == 0 {
            return;
        }

        for (i, &qi) in q.iter().enumerate() {
            if self.have_common_clique_counted(num_queries, v, qi) {
                neighbourhood_inds.push(i as HighsInt);
            }
        }
    }

    /// `findNeighbourhoodByCliques(neighbourhoodInds, numQueries, v, vars, start, end) const`.
    pub fn find_neighbourhood_by_cliques(
        &self,
        neighbourhood_inds: &mut Vec<HighsInt>,
        num_queries: &mut i64,
        v: CliqueVar,
        vars: &IndexedCliqueVars,
        start: HighsInt,
        end: HighsInt,
    ) -> bool {
        // count the entries of the cliques of v; enumerating them is only cheaper
        // than querying all candidates if there are at most as many as candidates
        let num_candidates = end - start;
        let mut num_clique_entries: HighsInt = 0;
        if self.inverted_hash_list[v.index() as usize].for_each_until(|&cliqueid, _| {
            num_clique_entries += self.cliques[cliqueid as usize].end - self.cliques[cliqueid as usize].start;
            num_clique_entries > num_candidates
        }) {
            return false;
        }
        if self.inverted_hash_list_size_two[v.index() as usize].for_each_until(|_, _| {
            num_clique_entries += 2;
            num_clique_entries > num_candidates
        }) {
            return false;
        }
        *num_queries += num_clique_entries as i64;

        // collect the candidates among the members of the cliques of v
        neighbourhood_inds.clear();
        let mut add_neighbours = |cliqueid: HighsInt| {
            let c = &self.cliques[cliqueid as usize];
            for i in c.start..c.end {
                let u = self.cliqueentries[i as usize];
                if u.col() == v.col() {
                    continue;
                }
                let pos = vars.pos[u.index() as usize];
                if pos >= start && pos < end {
                    neighbourhood_inds.push(pos - start);
                }
            }
        };
        self.inverted_hash_list[v.index() as usize].for_each(|&c, _| add_neighbours(c));
        self.inverted_hash_list_size_two[v.index() as usize].for_each(|&c, _| add_neighbours(c));

        // same order as queryNeighbourhood, without duplicates (a candidate may
        // share several cliques with v)
        pdqsort(neighbourhood_inds);
        neighbourhood_inds.dedup();
        true
    }

    /// `partitionNeighbourhood(neighbourhoodInds, numQueries, v, vars, start, end) const`.
    pub fn partition_neighbourhood_indexed(
        &self,
        neighbourhood_inds: &mut Vec<HighsInt>,
        num_queries: &mut i64,
        v: CliqueVar,
        vars: &mut IndexedCliqueVars,
        start: HighsInt,
        end: HighsInt,
    ) -> HighsInt {
        // the positions of the candidates are known, so the neighbourhood may be
        // found by enumerating the cliques of v instead of querying all candidates
        if !self.find_neighbourhood_by_cliques(neighbourhood_inds, num_queries, v, vars, start, end) {
            self.query_neighbourhood(neighbourhood_inds, num_queries, v, &vars.entries[start as usize..end as usize]);
        }

        // move the neighbours to the front of the candidates (keeping their
        // order), so that the remaining candidates are [start, start + number of
        // neighbours); swapping also updates the positions
        for i in 0..neighbourhood_inds.len() {
            vars.swap(start + i as HighsInt, start + neighbourhood_inds[i]);
        }

        neighbourhood_inds.len() as HighsInt
    }

    /// The lambda `fixOthersIfOneIsSet` of `addClique` (fix d6a9d7d): fixes
    /// every other entry to zero if an entry is fixed to one; returns true if it
    /// did, or if it detected infeasibility.
    fn fix_others_if_one_is_set(&mut self, globaldom: &mut HighsDomain, cliquevars: &[CliqueVar]) -> bool {
        let n = cliquevars.len();
        for i in 0..n {
            if !globaldom.is_fixed_to_val(cliquevars[i].col(), cliquevars[i].val()) {
                continue;
            }
            // column is fixed to 1, every other entry can be fixed to zero
            for k in 0..n {
                if k == i {
                    continue;
                }
                if !self.fix_col(globaldom, cliquevars[k], false) {
                    return true;
                }
            }
            self.process_infeasible_vertices(globaldom);
            return true;
        }
        false
    }

    /// The lambda `fixAllVarsInClique` of `addClique`.
    fn fix_all_vars_in_clique(
        &mut self,
        mipsolver: &HighsMipSolver,
        globaldom: &mut HighsDomain,
        cliquevars: &[CliqueVar],
        has_new_edge: &mut bool,
    ) -> bool {
        const MAX_NUM_CLIQUE_VARS: usize = 100;
        if self.fix_others_if_one_is_set(globaldom, cliquevars) {
            return !globaldom.infeasible();
        }

        let numcliquevars = cliquevars.len();
        if numcliquevars > MAX_NUM_CLIQUE_VARS {
            return false;
        }

        // todo, sort new clique to allow log n lookup of membership in size by
        // binary search

        let mut i = 0usize;
        while i + 1 < numcliquevars {
            if globaldom.is_fixed(cliquevars[i].col()) {
                i += 1;
                continue;
            }
            if self.num_cliques_var(cliquevars[i]) == 0 && self.num_cliques_var(cliquevars[i].complement()) == 0 {
                *has_new_edge = true;
                i += 1;
                continue;
            }

            for j in i + 1..numcliquevars {
                if globaldom.is_fixed(cliquevars[j].col()) {
                    continue;
                }

                if self.have_common_clique(cliquevars[i], cliquevars[j]) {
                    continue;
                }

                *has_new_edge = true;

                let iscover = self.process_new_edge(globaldom, cliquevars[i], cliquevars[j]);
                if globaldom.infeasible() {
                    return false;
                }

                // SAFETY: the C++ writes through the const solver's mipdata_.
                let md = unsafe { &mut *mipsolver.mipdata_ptr() };
                if !md.nodequeue.empty() {
                    let v1_nodes = if cliquevars[i].val() == 1 {
                        md.nodequeue.get_up_nodes(cliquevars[i].col())
                    } else {
                        md.nodequeue.get_down_nodes(cliquevars[i].col())
                    };
                    let v2_nodes = if cliquevars[j].val() == 1 {
                        md.nodequeue.get_up_nodes(cliquevars[j].col())
                    } else {
                        md.nodequeue.get_down_nodes(cliquevars[j].col())
                    };

                    if !v1_nodes.is_empty() && !v2_nodes.is_empty() {
                        // general integer variables can become binary during the
                        // search and the cliques might be discovered. The node
                        // sets then hold redundant bound changes too, so only the
                        // nodes fixing the variable to its clique value count:
                        // pairs (val, kHighsIInf) bracket them as in the C++.
                        let key1 = OrdF64(cliquevars[i].val() as f64);
                        let key2 = OrdF64(cliquevars[j].val() as f64);
                        let iinf = kHighsIInf as i64;
                        let r1: Vec<i64> = v1_nodes
                            .range((key1, iinf)..)
                            .take_while(|e| e.0 <= key1 && !(e.0 == key1 && e.1 > iinf))
                            .map(|e| e.1)
                            .collect();
                        let r2: Vec<i64> = v2_nodes
                            .range((key2, iinf)..)
                            .take_while(|e| e.0 <= key2 && !(e.0 == key2 && e.1 > iinf))
                            .map(|e| e.1)
                            .collect();

                        if !r1.is_empty() && !r2.is_empty() && (r1[0] <= *r2.last().unwrap() || r2[0] <= *r1.last().unwrap()) {
                            // node ranges overlap, check for nodes that can be pruned
                            let (mut a, mut b) = (0usize, 0usize);
                            let mut pruned: Vec<i64> = Vec::new();
                            while a < r1.len() && b < r2.len() {
                                if r1[a] < r2[b] {
                                    a += 1;
                                } else if r2[b] < r1[a] {
                                    b += 1;
                                } else {
                                    pruned.push(r2[b]);
                                    a += 1;
                                    b += 1;
                                }
                            }
                            for pruned_node in pruned {
                                let w = md.nodequeue.prune_node(pruned_node);
                                md.pruned_treeweight += w;
                            }
                        }
                    }
                }

                if iscover {
                    for k in 0..numcliquevars {
                        if k == i || k == j {
                            continue;
                        }
                        if !self.fix_col(globaldom, cliquevars[k], false) {
                            return false;
                        }
                    }
                    self.process_infeasible_vertices(globaldom);
                    return true;
                }
            }
            i += 1;
        }
        false
    }

    /// `extendClique<Sort>(neighbourhoodInds, vars, seedPos, extensionEnd, candidateOrder)`;
    /// `order` is `None` for the overload without sorting.
    fn extend_clique(
        &mut self,
        neighbourhood_inds: &mut Vec<HighsInt>,
        vars: &mut IndexedCliqueVars,
        seed_pos: HighsInt,
        mut extension_end: HighsInt,
        mut order: Option<&mut dyn FnMut(&CliqueVar, &CliqueVar) -> bool>,
    ) -> HighsInt {
        let mut i = seed_pos;
        while i < extension_end {
            if let Some(o) = order.as_mut() {
                vars.sort(i, extension_end, &mut |a: &CliqueVar, b: &CliqueVar| o(a, b));
            }
            let v = vars.entries[i as usize];
            let extension_start = i + 1;
            let mut nq = self.num_neighbourhood_queries;
            extension_end = self.partition_neighbourhood_indexed(neighbourhood_inds, &mut nq, v, vars, extension_start, extension_end)
                + extension_start;
            self.num_neighbourhood_queries = nq;
            i += 1;
        }
        extension_end
    }
}

/// `sortedEdge(v1, v2)`.
fn sorted_edge(v1: CliqueVar, v2: CliqueVar) -> (CliqueVar, CliqueVar) {
    if v1.col() > v2.col() {
        return (v2, v1);
    }
    (v1, v2)
}

/// `std::remove_if` as libstdc++ does it: the kept entries move to the front
/// in order, the tail keeps what was there. Returns the new end.
fn remove_if_clq(v: &mut [CliqueVar], mut pred: impl FnMut(CliqueVar) -> bool) -> usize {
    let mut first = match v.iter().position(|&x| pred(x)) {
        Some(p) => p,
        None => return v.len(),
    };
    for i in first + 1..v.len() {
        if !pred(v[i]) {
            v[first] = v[i];
            first += 1;
        }
    }
    first
}

/// `HighsCliqueTable::IndexedCliqueVars`. The C++ holds references to the
/// vector and to the table's `clqVarPos`; here it owns both while it lives
/// (taken with `mem::take`), and `finish` gives them back after resetting
/// the positions as the C++ destructor does.
pub struct IndexedCliqueVars {
    pub entries: Vec<CliqueVar>,
    pub pos: Vec<HighsInt>,
}

impl IndexedCliqueVars {
    pub fn new(entries: Vec<CliqueVar>, pos: Vec<HighsInt>) -> Self {
        let mut s = IndexedCliqueVars { entries, pos };
        let n = s.entries.len() as HighsInt;
        s.set_positions(0, n);
        s
    }
    pub fn finish(mut self) -> (Vec<CliqueVar>, Vec<HighsInt>) {
        for v in self.entries.iter() {
            self.pos[v.index() as usize] = -1;
        }
        (self.entries, self.pos)
    }
    pub fn sort(&mut self, start: HighsInt, end: HighsInt, order: &mut impl FnMut(&CliqueVar, &CliqueVar) -> bool) {
        pdqsort_branchless_by(&mut self.entries[start as usize..end as usize], |a, b| order(a, b));
        self.set_positions(start, end);
    }
    pub fn swap(&mut self, i: HighsInt, j: HighsInt) {
        self.entries.swap(i as usize, j as usize);
        self.pos[self.entries[i as usize].index() as usize] = i;
        self.pos[self.entries[j as usize].index() as usize] = j;
    }
    fn set_positions(&mut self, start: HighsInt, end: HighsInt) {
        for i in start..end {
            self.pos[self.entries[i as usize].index() as usize] = i;
        }
    }
}

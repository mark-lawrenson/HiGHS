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
        todo!("HighsCliqueTable::unlink")
    }

    pub fn link(&mut self, pos: HighsInt, cliqueid: HighsInt) {
        todo!("HighsCliqueTable::link")
    }

    /// `findCommonCliqueId(numQueries, v1, v2) const`.
    pub fn find_common_clique_id_counted(&self, num_queries: &mut i64, v1: CliqueVar, v2: CliqueVar) -> HighsInt {
        todo!("HighsCliqueTable::findCommonCliqueId")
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
        todo!("HighsCliqueTable::addSizeTwoClique")
    }

    pub fn remove_size_two_clique(&mut self, cliqueid: HighsInt) {
        todo!("HighsCliqueTable::removeSizeTwoClique")
    }

    pub fn record_substitution(&mut self, substitution: Substitution) {
        todo!("HighsCliqueTable::recordSubstitution")
    }

    pub fn replace_literal(&mut self, substituted_var: CliqueVar, replacement_var: CliqueVar) {
        todo!("HighsCliqueTable::replaceLiteral")
    }

    // ---- public methods ----

    pub fn partition_neighbourhood(&self, neighbourhood_inds: &mut Vec<HighsInt>, num_neighbourhood_queries: &mut i64, v: CliqueVar, q: &mut [CliqueVar]) -> HighsInt {
        todo!("HighsCliqueTable::partitionNeighbourhood")
    }

    pub fn shrink_to_neighbourhood(&mut self, neighbourhood_inds: &mut Vec<HighsInt>, num_neighbourhood_queries: &mut i64, v: CliqueVar, q: &mut [CliqueVar]) -> HighsInt {
        todo!("HighsCliqueTable::shrinkToNeighbourhood")
    }

    /// `fixCol(globaldom, v, doProcessInfeasibleVertices = false)`.
    pub fn fix_col(&mut self, globaldom: &mut HighsDomain, v: CliqueVar, do_process_infeasible_vertices: bool) -> bool {
        todo!("HighsCliqueTable::fixCol")
    }

    pub fn process_new_edge(&mut self, globaldom: &mut HighsDomain, v1: CliqueVar, v2: CliqueVar) -> bool {
        todo!("HighsCliqueTable::processNewEdge")
    }

    /// `doAddClique(cliquevars, numcliquevars, equality = false, origin = kHighsIInf)`.
    pub fn do_add_clique(&mut self, cliquevars: &[CliqueVar], equality: bool, origin: HighsInt) {
        todo!("HighsCliqueTable::doAddClique")
    }

    /// `addClique(mipsolver, cliquevars, numcliquevars, equality = false, origin = kHighsIInf)`.
    pub fn add_clique(&mut self, mipsolver: &HighsMipSolver, cliquevars: &mut [CliqueVar], equality: bool, origin: HighsInt) {
        todo!("HighsCliqueTable::addClique")
    }

    /// `removeClique(cliqueid, recordDeletedRow = true)`.
    pub fn remove_clique(&mut self, cliqueid: HighsInt, record_deleted_row: bool) {
        todo!("HighsCliqueTable::removeClique")
    }

    pub fn fix_last_active_and_remove(&mut self, globaldom: &mut HighsDomain, cliqueid: HighsInt) {
        todo!("HighsCliqueTable::fixLastActiveAndRemove")
    }

    /// `resolveSubstitution(CliqueVar& v)`.
    pub fn resolve_substitution(&self, v: &mut CliqueVar) {
        todo!("HighsCliqueTable::resolveSubstitution")
    }

    /// `resolveSubstitution(col, val, rhs)`.
    pub fn resolve_substitution_col(&self, col: &mut HighsInt, val: &mut f64, rhs: &mut f64) {
        todo!("HighsCliqueTable::resolveSubstitution")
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
        todo!("HighsCliqueTable::cliquePartition")
    }

    /// `cliquePartition(objective, clqVars, partitionStart)`.
    pub fn clique_partition_objective(&mut self, objective: &[f64], clq_vars: &mut Vec<CliqueVar>, partition_start: &mut Vec<HighsInt>) {
        todo!("HighsCliqueTable::cliquePartition")
    }

    pub fn clique_cover(&mut self, clq_vars: &mut Vec<CliqueVar>, cover: &mut Vec<Vec<CliqueVar>>) {
        todo!("HighsCliqueTable::cliqueCover")
    }

    pub fn found_cover(&mut self, globaldom: &mut HighsDomain, v1: CliqueVar, v2: CliqueVar) -> bool {
        todo!("HighsCliqueTable::foundCover")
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
}

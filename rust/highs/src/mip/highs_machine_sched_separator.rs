//! Port of `highs/mip/HighsMachineSchedSeparator.cpp`, `highs/mip/HighsMachineSchedSeparator.h`.

use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::{kHighsIInf, kHighsInf};
use crate::mip::highs_clique_table::CliqueVar;
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_lp_aggregator::HighsLpAggregator;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_mip_solver::HighsMipSolver;
use crate::mip::highs_separator::{kMachineSchedSepaString, HighsSeparator, Separator};
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_int::HighsInt;
use crate::util::highs_hash::HighsHashTable;
use crate::util::highs_random::HighsRandom;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum ArcType {
    #[default]
    kImplicationWhenOne,
    kImplicationWhenZero,
}

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

pub struct HighsMachineSchedSeparator {
    base: HighsSeparator,
    randgen: HighsRandom,
    has_single_machine_schedule: bool,
    already_tried: bool,
}

impl HighsMachineSchedSeparator {
    pub fn new(mipsolver: &HighsMipSolver) -> HighsMachineSchedSeparator {
        HighsMachineSchedSeparator {
            base: HighsSeparator::new(mipsolver, kMachineSchedSepaString),
            randgen: HighsRandom::new(mipsolver.options().random_seed as u32),
            has_single_machine_schedule: false,
            already_tried: false,
        }
    }
}

impl HighsMachineSchedSeparator {
    fn find_single_machine_schedule_clique(
        &mut self,
        vals: &mut Vec<Vec<f64>>,
        inds: &mut Vec<Vec<HighsInt>>,
        rhss: &mut Vec<f64>,
        globaldom: *const HighsDomain,
        mipsolver: &HighsMipSolver,
    ) -> bool {
        // SAFETY: the global domain lives in mipdata and outlives the call; the
        // clique table changes it while this reads it, as in the C++.
        let globaldom = || unsafe { &*globaldom };
        let mipdata = mipsolver.mipdata();
        let mut largest_degree: HighsInt = 0;
        let mut largest_degree_col: HighsInt = -1;
        let mut num_rows: HighsInt = 0;
        let mut degrees: Vec<HighsInt> = vec![0; mipsolver.num_col() as usize];
        let max_rows: HighsInt = std::cmp::min(50000, 2 * mipsolver.num_row());
        // keys are (j,i) to values (p_ji, y_ji, implication-when-one-or-zero)
        // entries map: y_ji = val -> s_i >= s_j + p_ji - M * val
        let mut adjacency: HighsHashTable<(HighsInt, HighsInt), (f64, HighsInt, ArcType)> =
            HighsHashTable::with_capacity((max_rows + 2) as u64);
        // Used to track binaries that imply the same order in both directions
        let mut arc_to_bin: HighsHashTable<(HighsInt, HighsInt), Vec<HighsInt>> = HighsHashTable::new();
        // The keys are triples of column indices (i, j, y); the values are
        // bit-fields: 1 -> (i,j) y = 0, 2 -> (i,j) y = 1, 4 -> (j,i) y = 0,
        // 8 -> (j,i) y = 1
        let mut job_order: HighsHashTable<(HighsInt, HighsInt, HighsInt), u8> = HighsHashTable::new();

        let mut add_entry = |pos_col: HighsInt, neg_col: HighsInt, bin_col: HighsInt, p: f64, t: ArcType| {
            // My_ji + s_i - s_j >= p_ji
            // Make an arc from negCol (j) to posCol (i)
            if p < 0. {
                return;
            }
            let existing = adjacency.find(&(neg_col, pos_col)).map(|v| v.0);
            if let Some(p_old) = existing {
                if p_old < p {
                    *adjacency.index_mut(&(neg_col, pos_col)) = (p, bin_col, t);
                }
            } else {
                let pc = pos_col as usize;
                degrees[pc] += 1;
                if degrees[pc] > largest_degree || (degrees[pc] == largest_degree && pos_col < largest_degree_col) {
                    largest_degree_col = pos_col;
                    largest_degree = degrees[pc];
                }
                adjacency.insert((neg_col, pos_col), (p, bin_col, t));
            }
            // Store binaries to later check if any two binaries imply the same
            // ordering of two jobs.
            let u = std::cmp::min(neg_col, pos_col);
            let v = std::cmp::max(neg_col, pos_col);
            if job_order.find(&(u, v, bin_col)).is_none() {
                *job_order.index_mut(&(u, v, bin_col)) = 0;
            }
            if neg_col < pos_col {
                arc_to_bin.index_mut(&(neg_col, pos_col)).push(bin_col);
                *job_order.index_mut(&(neg_col, pos_col, bin_col)) |=
                    if t == ArcType::kImplicationWhenOne { 2 } else { 1 };
            } else {
                *job_order.index_mut(&(pos_col, neg_col, bin_col)) |=
                    if t == ArcType::kImplicationWhenOne { 8 } else { 4 };
            }
        };

        let mut try_add_arc =
            |pos_col: HighsInt, neg_col: HighsInt, bin_col: HighsInt, rhs_0: f64, rhs_1: f64, num_rows: &mut HighsInt| {
                if rhs_0 > 0. || rhs_1 > 0. {
                    if rhs_0 > rhs_1 {
                        add_entry(pos_col, neg_col, bin_col, rhs_0, ArcType::kImplicationWhenZero);
                    } else {
                        add_entry(pos_col, neg_col, bin_col, rhs_1, ArcType::kImplicationWhenOne);
                    }
                    *num_rows += 1;
                }
            };

        let model = mipsolver.model();
        for row in 0..mipsolver.num_row() as usize {
            let row_lower = model.row_lower_[row];
            let row_upper = model.row_upper_[row];
            if row_lower == row_upper {
                continue;
            }
            let start = mipdata.ar_start_[row] as usize;
            let end = mipdata.ar_start_[row + 1] as usize;
            if end - start != 3 {
                continue;
            }
            let mut machine_sched_row = true;
            let mut pos_cont_col: HighsInt = -1;
            let mut neg_cont_col: HighsInt = -1;
            let mut bin_col: HighsInt = -1;
            let mut bin_coef = 0.;
            for i in start..end {
                let col = mipdata.ar_index_[i];
                if globaldom().col_lower_[col as usize] == -kHighsInf {
                    machine_sched_row = false;
                    break;
                }
                if globaldom().is_binary(col) {
                    if bin_col != -1 {
                        machine_sched_row = false;
                        break;
                    }
                    bin_col = col;
                    bin_coef = mipdata.ar_value_[i];
                } else if mipdata.ar_value_[i] == -1. {
                    if neg_cont_col != -1 {
                        machine_sched_row = false;
                        break;
                    }
                    neg_cont_col = col;
                } else if mipdata.ar_value_[i] == 1. {
                    if pos_cont_col != -1 {
                        machine_sched_row = false;
                        break;
                    }
                    pos_cont_col = col;
                } else {
                    machine_sched_row = false;
                    break;
                }
            }
            if !machine_sched_row || bin_col == -1 || neg_cont_col == -1 || pos_cont_col == -1 {
                continue;
            }
            // Put the row into the form My_ji + s_i - s_j >= p_ji, p_ji >= 0
            if row_upper != kHighsInf {
                try_add_arc(neg_cont_col, pos_cont_col, bin_col, -row_upper, -row_upper + bin_coef, &mut num_rows);
            }
            if row_lower != -kHighsInf {
                try_add_arc(pos_cont_col, neg_cont_col, bin_col, row_lower, row_lower - bin_coef, &mut num_rows);
            }
            if num_rows >= max_rows {
                break;
            }
        }
        drop(try_add_arc);

        // Extract binary variables that imply the same job ordering
        if !mipdata.parallel_lock_active() {
            let mut clique: Vec<CliqueVar> = vec![CliqueVar::default(); 2];
            // SAFETY: the C++ adds cliques through the const solver.
            let cliquetable = unsafe { &mut (*mipsolver.mipdata_ptr()).cliquetable };
            for entry in arc_to_bin.iter() {
                let arc = *entry.key();
                let mut base_bin_col: HighsInt = -1;
                let mut base_arc_implication_when_one = false;
                for &bin_col in entry.value() {
                    let mut arc_implication_when_one = false;
                    let mut implies_order = false;
                    let order = *job_order.index_mut(&(arc.0, arc.1, bin_col));
                    if (order & 9) == 9 {
                        implies_order = true;
                    } else if (order & 6) == 6 {
                        implies_order = true;
                        arc_implication_when_one = true;
                    }
                    if !implies_order || bin_col == base_bin_col {
                        continue;
                    }
                    if base_bin_col == -1 {
                        base_bin_col = bin_col;
                        base_arc_implication_when_one = arc_implication_when_one;
                        continue;
                    }
                    // Add cliques x1 + ~x2 <= 1 and ~x1 + x2 <= 1 which
                    // together imply x1 == x2 (or x1 == ~x2)
                    let stay_clique_var = CliqueVar::new(base_bin_col, base_arc_implication_when_one as HighsInt);
                    let subst_clique_var = CliqueVar::new(bin_col, arc_implication_when_one as HighsInt);
                    clique[0] = stay_clique_var;
                    clique[1] = subst_clique_var.complement();
                    cliquetable.add_clique(mipsolver, &mut clique, false, kHighsIInf);
                    clique[0] = stay_clique_var.complement();
                    clique[1] = subst_clique_var;
                    cliquetable.add_clique(mipsolver, &mut clique, false, kHighsIInf);
                    if globaldom().infeasible() {
                        return false;
                    }
                }
            }
        }

        // Skip any clique smaller than size 3
        if num_rows <= 5 {
            return false;
        }

        // Greedily search neighbours of largest degree column for a
        // double-sided clique (corresponds to a single machine schedule)
        let mut potential_neighbours: Vec<HighsInt> = Vec::with_capacity(largest_degree as usize);
        for entry in adjacency.iter() {
            let arc = *entry.key();
            if arc.1 == largest_degree_col {
                potential_neighbours.push(arc.0);
            }
        }
        pdqsort_by(&mut potential_neighbours, |&c1, &c2| degrees[c1 as usize] > degrees[c2 as usize]);

        let mut neighbours: Vec<HighsInt> = Vec::with_capacity(largest_degree as usize + 1);
        neighbours.push(largest_degree_col);
        let mut release_date = globaldom().col_lower_[largest_degree_col as usize];
        let mut processing_times: Vec<f64> = vec![kHighsInf; largest_degree as usize + 1];
        // Iterate over potential neighbours and greedily add valid ones
        for &col in &potential_neighbours {
            let mut valid_neighbour = true;
            for &neighbour in &neighbours {
                let from_arc = adjacency.find(&(col, neighbour));
                let to_arc = adjacency.find(&(neighbour, col));
                // Need to verify that the to and fromArc exist and are opposites
                match (from_arc, to_arc) {
                    (Some(f), Some(t)) if f.1 == t.1 && f.2 != t.2 => {}
                    _ => {
                        valid_neighbour = false;
                        break;
                    }
                }
            }
            if !valid_neighbour {
                continue;
            }
            let mut min_processing_time = kHighsInf;
            // Turn pair-wise dependent times p_ji into p_j = min{p_ji : i in N / j}
            for i in 0..neighbours.len() {
                let neighbour = neighbours[i];
                let from_arc = adjacency.find(&(col, neighbour)).unwrap();
                let to_arc = adjacency.find(&(neighbour, col)).unwrap();
                min_processing_time = min_f(min_processing_time, from_arc.0);
                processing_times[i] = min_f(processing_times[i], to_arc.0);
            }
            release_date = min_f(globaldom().col_lower_[col as usize], release_date);
            processing_times[neighbours.len()] = min_processing_time;
            neighbours.push(col);
        }
        if neighbours.len() < 3 {
            return false;
        }

        // Now populate the actual inequalities
        let n = neighbours.len();
        vals.resize(n, Vec::new());
        inds.resize(n, Vec::new());
        rhss.resize(n, 0.0);
        let mut bin_col_cut_positions: Vec<HighsInt> = vec![-1; mipsolver.num_col() as usize];
        for i in 0..n {
            vals[i].reserve(n);
            inds[i].reserve(n);
            rhss[i] -= release_date;
            let col = neighbours[i];
            for j in 0..n {
                if i == j {
                    continue;
                }
                let neighbour = neighbours[j];
                let to_arc = adjacency.find(&(neighbour, col));
                debug_assert!(to_arc.is_some());
                let to_arc = *to_arc.unwrap();
                let bin_col = to_arc.1;
                let mut val = processing_times[j];
                if to_arc.2 == ArcType::kImplicationWhenZero {
                    rhss[i] -= val;
                    val = -val;
                }
                let pos = &mut bin_col_cut_positions[bin_col as usize];
                if *pos == -1 {
                    *pos = inds[i].len() as HighsInt;
                    inds[i].push(bin_col);
                    vals[i].push(val);
                } else {
                    vals[i][*pos as usize] += val;
                }
            }
            // Drop any potential zeros (if the same binary sets the order of
            // many jobs)
            let mut j = 0;
            while j != inds[i].len() {
                bin_col_cut_positions[inds[i][j] as usize] = -1;
                if vals[i][j] == 0.0 {
                    let last = inds[i].len() - 1;
                    inds[i].swap(j, last);
                    vals[i].swap(j, last);
                    inds[i].pop();
                    vals[i].pop();
                } else {
                    j += 1;
                }
            }
            // Put the job start time on the LHS
            inds[i].push(col);
            vals[i].push(-1.);
        }

        true
    }
}

impl Separator for HighsMachineSchedSeparator {
    fn base(&self) -> &HighsSeparator {
        &self.base
    }
    fn base_mut(&mut self) -> &mut HighsSeparator {
        &mut self.base
    }

    fn separate_lp_solution(
        &mut self,
        lp_relaxation: &mut HighsLpRelaxation,
        lp_aggregator: &mut HighsLpAggregator,
        trans_lp: &mut HighsTransformedLp,
        cutpool: &mut HighsCutPool,
    ) {
        // Only try to separate once
        if self.already_tried {
            return;
        }
        // SAFETY: the solver outlives its LP relaxation.
        let mip: &HighsMipSolver = unsafe { &*(lp_relaxation.get_mip_solver() as *const HighsMipSolver) };
        let mut vals: Vec<Vec<f64>> = Vec::new();
        let mut inds: Vec<Vec<HighsInt>> = Vec::new();
        let mut rhss: Vec<f64> = Vec::new();
        let globaldom: *const HighsDomain = trans_lp.get_globaldom();
        self.has_single_machine_schedule =
            self.find_single_machine_schedule_clique(&mut vals, &mut inds, &mut rhss, globaldom, mip);
        if !self.has_single_machine_schedule {
            self.already_tried = true;
            return;
        }

        // Load the cuts
        let lp_solution = &lp_relaxation.get_solution().col_value;
        let feastol = mip.mipdata().feastol;
        for i in 0..inds.len() {
            let mut viol = -rhss[i];
            for j in 0..inds[i].len() {
                viol += lp_solution[inds[i][j] as usize] * vals[i][j];
            }
            if viol >= 10. * feastol {
                cutpool.add_cut(mip, &mut inds[i], &mut vals[i], rhss[i], false, true, true, false);
            }
        }
        self.already_tried = true;
    }
}

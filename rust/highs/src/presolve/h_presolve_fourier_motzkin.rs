//! Port of `highs/presolve/HPresolveFourierMotzkin.cpp`.
use super::h_presolve::{HPresolve, Result};
use super::highs_postsolve_stack::{
    FmeAncestryEntry, FmeBlockStep, FmeNewRow, FmeRowData, FmeRowHeader, FmeStepHeader, HighsPostsolveStack, Nonzero,
};
use crate::ext::pdqsort::pdqsort::pdqsort_by;
use crate::lp_data::h_const::*;
use crate::util::highs_c_double::HighsCDouble;
use crate::util::highs_int::HighsInt;
use crate::util::std_algo::UnorderedMap;
use std::collections::{BTreeMap, BTreeSet};

const UPPER: HighsInt = -2;
const LOWER: HighsInt = -3;
const OBJECTIVE: HighsInt = -4;
type Score = (i64, i64);

// Ties retain the heap order from HPresolve, including after a removal.
#[derive(Default)]
struct Heap {
    entries: Vec<(usize, Score)>,
    pos: Vec<usize>,
}
impl Heap {
    fn swap(&mut self, i: usize, j: usize) {
        self.entries.swap(i, j);
        self.pos[self.entries[i].0] = i;
        self.pos[self.entries[j].0] = j;
    }
    fn up(&mut self, mut i: usize) {
        while i > 0 && i < self.entries.len() {
            let p = (i - 1) / 2;
            if self.entries[i].1 <= self.entries[p].1 {
                break;
            }
            self.swap(i, p);
            i = p;
        }
    }
    fn down(&mut self, mut i: usize) {
        loop {
            let mut best = i;
            for j in [2 * i + 1, 2 * i + 2] {
                if j < self.entries.len() && self.entries[j].1 > self.entries[best].1 {
                    best = j;
                }
            }
            if best == i {
                break;
            }
            self.swap(i, best);
            i = best;
        }
    }
    fn remove(&mut self, c: usize) {
        let i = self.pos[c];
        if i == usize::MAX {
            return;
        }
        self.swap(i, self.entries.len() - 1);
        self.entries.pop();
        self.pos[c] = usize::MAX;
        self.up(i);
        self.down(i);
    }
    fn set(&mut self, c: usize, score: Score, building: bool) {
        let i = self.pos[c];
        if i == usize::MAX {
            self.pos[c] = self.entries.len();
            self.entries.push((c, score));
            if !building {
                self.up(self.pos[c]);
            }
        } else {
            self.entries[i].1 = score;
            self.up(i);
            self.down(i);
        }
    }
}

#[derive(Default)]
struct Pattern {
    rows: [Vec<HighsInt>; 2],
    marks: Vec<[i64; 2]>,
    affected: Vec<usize>,
}
impl Pattern {
    fn score(&mut self, h: &HPresolve, c: usize, obj: &[usize]) -> Score {
        let lp = h.model();
        let mut ne = [0i64; 2];
        self.rows[0].clear();
        self.rows[1].clear();
        self.affected.clear();
        for nz in h.get_column_vector(c) {
            let r = nz.index() as usize;
            if h.row_deleted[r] {
                continue;
            }
            let upper = lp.row_upper_[r] != kHighsInf;
            let ranged = upper && lp.row_lower_[r] != -kHighsInf;
            let side = usize::from(upper != (nz.value() > 0.));
            for s in 0..2 {
                if ranged || s == side {
                    self.rows[s].push(nz.index());
                    ne[s] += i64::from(h.rowsize[r]);
                }
            }
        }
        if lp.col_upper_[c] != kHighsInf {
            self.rows[0].push(UPPER);
            ne[0] += 1;
        }
        if lp.col_lower_[c] != -kHighsInf {
            self.rows[1].push(LOWER);
            ne[1] += 1;
        }
        if !obj.is_empty() && lp.col_cost_[c] != 0. {
            let s = usize::from(lp.col_cost_[c] < 0.);
            self.rows[s].push(OBJECTIVE);
            ne[s] += obj.len() as i64;
        }
        if self.rows.iter().any(Vec::is_empty) {
            return (0, 0);
        }
        for s in 0..2 {
            let mut mark = |j: usize| {
                if j != c {
                    if self.marks[j] == [0, 0] {
                        self.affected.push(j);
                    }
                    self.marks[j][s] += 1;
                }
            };
            for &row in &self.rows[s] {
                if row == OBJECTIVE {
                    for &j in obj {
                        mark(j);
                    }
                } else if row >= 0 {
                    for nz in h.get_row_vector(row as usize) {
                        mark(nz.index() as usize);
                    }
                }
            }
        }
        let mut correction = 0;
        for &j in &self.affected {
            correction += self.marks[j][0] * self.marks[j][1];
            self.marks[j] = [0, 0];
        }
        let p = self.rows[0].len() as i64;
        let m = self.rows[1].len() as i64;
        (
            ne[0] + ne[1] - (p * (ne[1] - m) + m * (ne[0] - p) - correction),
            p + m - p * m,
        )
    }
}

#[derive(Default)]
struct Block {
    steps: Vec<FmeBlockStep>,
    // libstdc++ iteration order determines the order of sums in dual postsolve.
    ancestry: UnorderedMap<HighsInt, Vec<FmeAncestryEntry>>,
    originals: BTreeMap<HighsInt, BTreeSet<HighsInt>>,
}
impl Block {
    fn finish(&mut self, stack: &mut HighsPostsolveStack) {
        if self.steps.is_empty() {
            return;
        }
        let ancestry = self.ancestry.iter().map(|(&r, a)| (r, a.clone())).collect::<Vec<_>>();
        stack.fourier_motzkin_block_finalise(&self.steps, &ancestry);
        self.steps.clear();
        self.ancestry.clear();
        self.originals.clear();
    }
    fn merge(&self, parents: [HighsInt; 2], col: HighsInt) -> BTreeSet<HighsInt> {
        let mut rows = BTreeSet::new();
        for row in parents {
            if row == UPPER {
                rows.insert(-(2 * col + 1));
            } else if row == LOWER {
                rows.insert(-(2 * col + 2));
            } else if let Some(orig) = self.originals.get(&row) {
                rows.extend(orig);
            } else {
                rows.insert(row);
            }
        }
        rows
    }
}

impl HPresolve {
    fn fm_candidate(&self, c: usize, reform: bool) -> bool {
        let lp = self.model();
        let accept = |v: f64| v == 0. || (1e-3..=1e3).contains(&v.abs());
        !self.col_deleted[c]
            && self.colsize[c] != 0
            && c as HighsInt != lp.fme_obj_col_
            && lp.integrality_[c] == HighsVarType::kContinuous
            && accept(lp.col_cost_[c])
            && (reform || lp.col_cost_[c] == 0.)
            && self.get_column_vector(c).all(|nz| {
                let r = nz.index() as usize;
                lp.row_lower_[r] != lp.row_upper_[r] && accept(nz.value())
            })
    }
    fn fm_heap(&self, pattern: &mut Pattern, obj: &[usize], reform: bool) -> Heap {
        let n = self.colsize.len();
        let mut candidates = (0..n).filter(|&c| self.fm_candidate(c, reform)).collect::<Vec<_>>();
        pdqsort_by(&mut candidates, |&a, &b| self.colsize[a] < self.colsize[b]);
        let mut heap = Heap {
            entries: Vec::new(),
            pos: vec![usize::MAX; n],
        };
        pattern.marks = vec![[0, 0]; n];
        let mut fails = 0;
        for c in candidates {
            let score = pattern.score(self, c, obj);
            if score <= (0, 0) {
                fails += 1;
                if fails > 100 {
                    break;
                }
                continue;
            }
            fails = 0;
            heap.set(c, score, true);
            if heap.entries.len() >= 10000 {
                break;
            }
        }
        for i in (0..heap.entries.len() / 2).rev() {
            heap.down(i);
        }
        heap
    }
    fn fm_reformulate_objective(&mut self, stack: &mut HighsPostsolveStack) {
        // SAFETY: presolve owns edits to this LP. Rebind all bound-array
        // pointers after growing the vectors and before adding the row.
        let lp = unsafe { &mut *self.model };
        let z = lp.num_col_;
        lp.num_col_ += 1;
        lp.a_matrix_.num_col_ += 1;
        lp.col_cost_.push(1.);
        lp.col_lower_.push(-kHighsInf);
        lp.col_upper_.push(kHighsInf);
        lp.integrality_.push(HighsVarType::kContinuous);
        lp.a_matrix_.start_.push(*lp.a_matrix_.start_.last().unwrap());
        if !lp.col_names_.is_empty() {
            lp.col_names_.push("fme_obj_z".into());
        }
        self.colhead.push(-1);
        self.colsize.push(0);
        self.col_deleted.push(false);
        self.impl_col_lower.push(-kHighsInf);
        self.impl_col_upper.push(kHighsInf);
        self.col_lower_source.push(-1);
        self.col_upper_source.push(-1);
        self.changed_col_flag.push(true);
        self.num_probes.push(0);
        self.implied_row_bounds.set_bound_arrays(
            lp.col_lower_.as_ptr(),
            lp.col_upper_.as_ptr(),
            self.impl_col_lower.as_ptr(),
            self.impl_col_upper.as_ptr(),
            self.col_lower_source.as_ptr(),
            self.col_upper_source.as_ptr(),
        );
        stack.append_col_to_model();
        let offset = lp.offset_;
        let mut indices = Vec::new();
        let mut values = Vec::new();
        for c in 0..z as usize {
            if !self.col_deleted[c] && lp.col_cost_[c] != 0. {
                indices.push(c as HighsInt);
                values.push(lp.col_cost_[c]);
            }
            lp.col_cost_[c] = 0.;
        }
        indices.push(z);
        values.push(-1.);
        lp.offset_ = 0.;
        self.add_row_to_matrix(stack, -kHighsInf, -offset, &indices, &values);
        let costs = indices
            .into_iter()
            .zip(values)
            .map(|(j, v)| Nonzero::new(j, v))
            .collect::<Vec<_>>();
        stack.fourier_motzkin_obj_col(z, offset, &costs);
        lp.fme_obj_col_ = z;
        self.shrink_problem(stack);
    }
    fn fm_row_data(&mut self, row: HighsInt, c: usize, mult: f64) -> (f64, f64, f64) {
        if row < 0 {
            return (
                1.,
                1.,
                if mult > 0. {
                    self.model().col_upper_[c]
                } else {
                    -self.model().col_lower_[c]
                },
            );
        }
        let r = row as usize;
        let p = self.find_nonzero(r, c as HighsInt).unwrap();
        let a = self.a_value[p];
        if mult * a > 0. {
            (a.abs(), 1., self.model().row_upper_[r])
        } else {
            (a.abs(), -1., -self.model().row_lower_[r])
        }
    }

    pub(super) fn fourier_motzkin(&mut self, stack: &mut HighsPostsolveStack) -> Result {
        // SAFETY: options remain live throughout presolve.
        let options = unsafe { &*self.options };
        let reform = options.presolve_fm_obj_reformulation;
        let on = self.start_rule(kPresolveRuleFourierMotzkin);
        let mut obj = Vec::new();
        if reform && self.model().fme_obj_col_ == -1 {
            obj.extend((0..self.colsize.len()).filter(|&c| !self.col_deleted[c] && self.model().col_cost_[c] != 0.));
        }
        let mut pattern = Pattern::default();
        let mut heap = self.fm_heap(&mut pattern, &obj, reform);
        let mut block = Block::default();
        let mut eliminated = 0;
        let mut mark = vec![usize::MAX; self.colsize.len()];
        let mut entries: Vec<(HighsInt, HighsCDouble)> = Vec::new();
        while let Some(&(c, _)) = heap.entries.first() {
            heap.remove(c);
            if self.model().fme_obj_col_ == -1 && self.model().col_cost_[c] != 0. {
                block.finish(stack);
                self.fm_reformulate_objective(stack);
                obj.clear();
                mark.resize(self.colsize.len(), usize::MAX);
                heap = self.fm_heap(&mut pattern, &obj, reform);
                continue;
            }
            let col = c as HighsInt;
            let score = pattern.score(self, c, &obj);
            debug_assert!(score > (0, 0));
            let mut indices = Vec::new();
            let mut values = Vec::new();
            let mut upper = Vec::new();
            let mut origins = Vec::new();
            for &p in &pattern.rows[0] {
                let (a, dp, bp) = self.fm_row_data(p, c, 1.);
                for &m in &pattern.rows[1] {
                    let (b, dm, bm) = self.fm_row_data(m, c, -1.);
                    let s = a * b / (a + b);
                    let sp = s / a;
                    let sm = s / b;
                    entries.clear();
                    for (row, scale) in [(p, dp * sp), (m, dm * sm)] {
                        if row < 0 {
                            continue;
                        }
                        for nz in self.get_row_vector(row as usize) {
                            if nz.index() == col {
                                continue;
                            }
                            let j = nz.index() as usize;
                            let v = scale * nz.value();
                            if mark[j] == usize::MAX {
                                mark[j] = entries.len();
                                entries.push((nz.index(), v.into()));
                            } else {
                                entries[mark[j]].1 += v;
                            }
                        }
                    }
                    for &(j, _) in &entries {
                        mark[j as usize] = usize::MAX;
                    }
                    entries.retain(|&(_, v)| v.abs() > options.small_matrix_value);
                    let rhs = (HighsCDouble::from(sp) * bp + HighsCDouble::from(sm) * bm).to_f64();
                    let lp = self.model();
                    let (mut lo, mut hi) = (Some(HighsCDouble::from(0.)), Some(HighsCDouble::from(0.)));
                    for &(j, v) in &entries {
                        let j = j as usize;
                        let (mut l, mut u) = (lp.col_lower_[j], lp.col_upper_[j]);
                        if v < 0. {
                            std::mem::swap(&mut l, &mut u);
                        }
                        if !l.is_finite() {
                            lo = None;
                        } else if let Some(x) = &mut lo {
                            *x += v * l;
                        }
                        if !u.is_finite() {
                            hi = None;
                        } else if let Some(x) = &mut hi {
                            *x += v * u;
                        }
                        if lo.is_none() && hi.is_none() {
                            break;
                        }
                    }
                    if lo.is_some_and(|x| x.to_f64() > rhs + self.primal_feastol) {
                        return Result::kPrimalInfeasible;
                    }
                    if hi.is_some_and(|x| x.to_f64() <= rhs + self.primal_feastol) {
                        continue;
                    }
                    let originals = block.merge([p, m], col);
                    if originals.len() > eliminated + 2 {
                        continue;
                    }
                    indices.push(entries.iter().map(|x| x.0).collect());
                    values.push(entries.iter().map(|x| x.1.to_f64()).collect());
                    upper.push(rhs);
                    origins.push(([(p, dp * sp), (m, dm * sm)], originals));
                }
            }
            let lp = self.model();
            let parents = pattern.rows.each_ref().map(|rows| {
                rows.iter()
                    .filter(|&&r| r >= 0)
                    .map(|&row| {
                        let r = row as usize;
                        FmeRowData {
                            header: FmeRowHeader {
                                row,
                                row_lower: lp.row_lower_[r],
                                row_upper: lp.row_upper_[r],
                            },
                            row_vec: self
                                .get_row_vector(r)
                                .map(|nz| (nz.index(), nz.value()))
                                .collect::<Vec<_>>(),
                        }
                    })
                    .collect::<Vec<_>>()
            });
            stack.fourier_motzkin_block_push_step(col, &parents[0], &parents[1]);
            let step = block.steps.len() as HighsInt;
            let header = FmeStepHeader {
                col_lower: lp.col_lower_[c],
                col_upper: lp.col_upper_[c],
                col,
                num_plus: parents[0].len() as HighsInt,
                num_minus: parents[1].len() as HighsInt,
            };
            let first = lp.num_row_;
            if !self.add_rows_to_matrix(stack, &vec![-kHighsInf; upper.len()], &upper, &indices, &values) {
                break;
            }
            let mut new_rows = Vec::new();
            for (k, (origin, originals)) in origins.into_iter().enumerate() {
                let row = first + k as HighsInt;
                let mut idx = [-1; 2];
                for (side, (parent, scale)) in origin.into_iter().enumerate() {
                    if parent < 0 {
                        continue;
                    }
                    idx[side] = parents[side].iter().position(|p| p.header.row == parent).unwrap() as HighsInt;
                    let inherited = block.ancestry.get(&parent).cloned().unwrap_or_default();
                    let ancestry = block.ancestry.get_or_default(row);
                    ancestry.extend(inherited.into_iter().map(|a| FmeAncestryEntry {
                        scale: a.scale * scale,
                        ..a
                    }));
                    ancestry.push(FmeAncestryEntry {
                        step,
                        parent_row_index: idx[side],
                        scale,
                        is_minus: side == 1,
                    });
                }
                block.originals.insert(row, originals);
                new_rows.push(FmeNewRow {
                    row,
                    plus_parent_idx: idx[0],
                    minus_parent_idx: idx[1],
                });
            }
            block.steps.push(FmeBlockStep { header, new_rows });
            self.mark_col_deleted(c);
            eliminated += 1;
            for &row in pattern.rows.iter().flatten() {
                if row >= 0 {
                    block.ancestry.erase(&row);
                    block.originals.remove(&row);
                    if !self.row_deleted[row as usize] {
                        self.remove_row(row as usize);
                    }
                }
            }
            for j in std::mem::take(&mut pattern.affected) {
                if !self.fm_candidate(j, reform) {
                    heap.remove(j);
                    continue;
                }
                let score = pattern.score(self, j, &obj);
                if score <= (0, 0) {
                    heap.remove(j);
                } else {
                    heap.set(j, score, false);
                }
            }
            if self.check_limits(stack) != Result::kOk {
                break;
            }
        }
        block.finish(stack);
        self.stop_rule(kPresolveRuleFourierMotzkin, on);
        self.check_limits(stack)
    }
}

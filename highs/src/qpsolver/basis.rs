//! Port of `highs/qpsolver/basis.cpp`, `highs/qpsolver/basis.hpp`.
use crate::util::highs_int::HighsInt;
use super::{
    a_asm::QpHotstartInformation,
    instance::Instance,
    matrix::MatrixBase,
    qpconst::BasisStatus::{self, *},
    qpvector::QpVector,
    snippets::remove,
};
use crate::{
    lp_data::h_const::kHighsDebugLevelMin,
    util::{h_factor::{FactorMatrix, HFactor}, h_factor_const::*, h_vector::HVector},
};

impl<'a> From<&'a MatrixBase> for FactorMatrix<'a> {
    fn from(matrix: &'a MatrixBase) -> Self {
        Self {
            num_col: matrix.num_col,
            num_row: matrix.num_row,
            start: &matrix.start,
            index: &matrix.index,
            value: &matrix.value,
        }
    }
}

pub struct Basis {
    pub active: Vec<HighsInt>,
    pub inactive: Vec<HighsInt>,
    pub status: Vec<BasisStatus>,
    pub pos: Vec<HighsInt>,
    pub atran: MatrixBase,
    base: Vec<HighsInt>,
    factor: HFactor,
    updates: HighsInt,
    pub reinvert: bool,
    pub weights: Vec<f64>,
    pub strategy: HighsInt,
}

fn vec2hvec(v: &QpVector) -> HVector {
    let mut h = HVector::default();
    h.setup(v.dim);
    h.count = v.num_nz;
    h.pack_flag = true;
    for k in 0..v.num_nz as usize {
        let i = v.index[k];
        h.index[k] = i;
        h.array[i as usize] = v.value[i as usize];
    }
    h
}
fn hvec2vec(h: &HVector) -> QpVector {
    let mut v = QpVector::new(h.size);
    v.num_nz = h.count;
    for k in 0..h.count as usize {
        let i = h.index[k];
        v.index[k] = i;
        v.value[i as usize] = h.array[i as usize];
    }
    v
}

impl Basis {
    pub fn new(inst: &mut Instance, start: &QpHotstartInformation) -> Self {
        let n = inst.lp.num_col_;
        let m = inst.lp.num_row_;
        let mut status = vec![kInactive; (n + m) as usize];
        for (&i, &s) in start.active.iter().zip(&start.status) {
            status[i as usize] = s;
        }
        for &i in &start.inactive {
            status[i as usize] = kInactiveInBasis;
        }
        let atran = inst.a.t().clone();
        let base: Vec<HighsInt> = start
            .inactive
            .iter()
            .chain(&start.active)
            .copied()
            .collect();
        let mut factor = HFactor::default();
        factor.setup_general(
            &atran,
            n,
            kDefaultPivotThreshold,
            kDefaultPivotTolerance,
            kHighsDebugLevelMin,
            None,
            true,
            kUpdateMethodFt,
        );
        let mut b = Self {
            active: start.active.clone(),
            inactive: start.inactive.clone(),
            status,
            pos: vec![-1; (n + m) as usize],
            atran,
            base,
            factor,
            updates: 0,
            reinvert: false,
            weights: vec![1.; n as usize],
            strategy: inst.options.simplex_primal_edge_weight_strategy,
        };
        b.rebuild();
        if b.strategy == 2 {
            for i in 0..n {
                let y = b.btran(&QpVector::unit(n, i));
                b.weights[i as usize] = y.dot(&y);
            }
        }
        b
    }
    pub fn rebuild(&mut self) {
        self.factor.build(&self.atran, &mut self.base, None);
        self.pos.fill(-1);
        for (i, &id) in self.base.iter().enumerate() {
            self.pos[id as usize] = i as HighsInt;
        }
        self.updates = 0;
        self.reinvert = false;
    }
    pub fn btran(&self, v: &QpVector) -> QpVector {
        let mut h = vec2hvec(v);
        self.factor.btran_call(&mut h, 1., None);
        hvec2vec(&h)
    }
    pub fn ftran(&self, v: &QpVector) -> QpVector {
        let mut h = vec2hvec(v);
        self.factor.ftran_call(&mut h, 1., None);
        hvec2vec(&h)
    }
    pub fn ztprod(&self, v: &QpVector) -> QpVector {
        self.ztprod_packed(v).0
    }
    pub fn ztprod_packed(&self, v: &QpVector) -> (QpVector, HVector) {
        let mut h = vec2hvec(v);
        self.factor.ftran_call(&mut h, 1., None);
        let full = hvec2vec(&h);
        let mut z = QpVector::new(self.inactive.len() as HighsInt);
        for (i, &id) in self.inactive.iter().enumerate() {
            z.value[i] = full.value[self.pos[id as usize] as usize];
        }
        z.resparsify();
        (z, h)
    }
    pub fn zprod(&self, v: &QpVector) -> QpVector {
        let mut z = QpVector::new(self.atran.num_row);
        z.num_nz = v.num_nz;
        for k in 0..v.num_nz as usize {
            let i = v.index[k] as usize;
            let j = self.pos[self.inactive[i] as usize];
            z.index[k] = j;
            z.value[j as usize] = v.value[i];
        }
        self.btran(&z)
    }
    pub fn deactivate(&mut self, id: HighsInt) {
        self.status[id as usize] = kInactiveInBasis;
        remove(&mut self.active, &id);
        self.inactive.push(id);
    }
    pub fn activate(
        &mut self,
        id: HighsInt,
        status: BasisStatus,
        drop: HighsInt,
        aq: Option<HVector>,
    ) -> bool {
        if self.active.contains(&id) {
            return false;
        }
        self.status[drop as usize] = kInactive;
        self.status[id as usize] = status;
        self.active.push(id);
        let row = self.pos[drop as usize];
        self.base[row as usize] = id;
        remove(&mut self.inactive, &drop);
        if id != drop {
            let aq = aq.unwrap();
            let mut ep = vec2hvec(&QpVector::unit(self.atran.num_row, row));
            self.factor.btran_call(&mut ep, 1., None);
            self.update_weights(&hvec2vec(&aq), &hvec2vec(&ep), row as usize);
            let mut hint = 99999;
            self.factor.update(&aq, &ep, row, &mut hint, &self.atran, &self.base);
            self.updates += 1;
            if self.updates >= 1000 || hint != 99999 {
                self.reinvert = true;
            }
        }
        if self.updates != 0 {
            self.pos[drop as usize] = -1;
            self.pos[id as usize] = row;
        }
        true
    }
    pub fn recomputex(&self, inst: &Instance) -> QpVector {
        let lp = inst.lp;
        let mut rhs = QpVector::new(lp.num_col_);
        for (k, &id) in self.active.iter().enumerate() {
            let i = id as usize;
            let (l, u) = if id < lp.num_row_ {
                (lp.row_lower_[i], lp.row_upper_[i])
            } else {
                let j = (id - lp.num_row_) as usize;
                (lp.col_lower_[j], lp.col_upper_[j])
            };
            rhs.value[self.pos[i] as usize] = if self.status[i] == kActiveAtLower {
                l
            } else {
                u
            };
            rhs.index[k] = k as HighsInt;
            rhs.num_nz += 1;
        }
        self.btran(&rhs)
    }
}

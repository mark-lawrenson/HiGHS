//! Port of `highs/pdlp/hipdlp/scaling.cc`, `highs/pdlp/hipdlp/scaling.hpp`.
use crate::lp_data::{h_const::*, highs_lp::HighsLp, highs_options::HighsOptions};
use crate::util::highs_int::HighsInt;

pub struct Scaling {
    pub col: Vec<f64>,
    pub row: Vec<f64>,
}
impl Scaling {
    pub fn scale_problem(lp: &mut HighsLp, o: &HighsOptions) -> Self {
        let mut scale = Self {
            col: vec![1.; lp.num_col_ as usize],
            row: vec![1.; lp.num_row_ as usize],
        };
        if o.pdlp_features_off & kPdlpScalingOff != 0 {
            return scale;
        }
        for mode in [kPdlpScalingRuiz, kPdlpScalingPC, kPdlpScalingL2] {
            if o.pdlp_scaling_mode & mode == 0 {
                continue;
            }
            let count = if mode == kPdlpScalingRuiz {
                o.pdlp_ruiz_iterations
            } else {
                1
            };
            for _ in 0..count {
                scale.apply_scaling(lp, mode);
            }
        }
        scale
    }
    fn apply_scaling(&mut self, lp: &mut HighsLp, mode: HighsInt) {
        let mut cols = vec![0f64; self.col.len()];
        let mut rows = vec![0f64; self.row.len()];
        let a = &mut lp.a_matrix_;
        for j in 0..cols.len() {
            for k in a.start_[j] as usize..a.start_[j + 1] as usize {
                let i = a.index_[k] as usize;
                let v = a.value_[k].abs();
                for s in [&mut cols[j], &mut rows[i]] {
                    if mode == kPdlpScalingRuiz {
                        *s = s.max(v);
                    } else if mode == kPdlpScalingPC {
                        *s += v;
                    } else {
                        *s += v * v;
                    }
                }
            }
        }
        for v in cols.iter_mut().chain(&mut rows) {
            *v = if *v == 0. {
                1.
            } else if mode == kPdlpScalingL2 {
                v.sqrt().sqrt()
            } else {
                v.sqrt()
            };
        }
        for (j, &s) in cols.iter().enumerate() {
            lp.col_cost_[j] /= s;
            lp.col_lower_[j] *= s;
            lp.col_upper_[j] *= s;
            self.col[j] *= s;
            for k in a.start_[j] as usize..a.start_[j + 1] as usize {
                a.value_[k] /= rows[a.index_[k] as usize] * s;
            }
        }
        for (i, &s) in rows.iter().enumerate() {
            lp.row_lower_[i] /= s;
            lp.row_upper_[i] /= s;
            self.row[i] *= s;
        }
    }
}

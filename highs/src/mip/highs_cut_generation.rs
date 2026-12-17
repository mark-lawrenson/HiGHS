//! Port of `highs/mip/HighsCutGeneration.cpp`, `highs/mip/HighsCutGeneration.h`.
//!
//! The C++ works on the row through two raw pointers, `vals` and `inds`, which
//! point either into the caller's vectors or into `tmpVals`/`tmpInds`. Here the
//! row being worked on is always the pair of vectors `self.vals`/`self.inds`:
//! the public entry points move the caller's vectors in and back out, and where
//! the C++ repoints `vals` at the copy, the vectors are swapped. The data every
//! step reads and writes is the same as in the C++.
#![forbid(unsafe_code)]

use crate::ext::pdqsort::pdqsort::{pdqsort, pdqsort_branchless_by, pdqsort_by};
use crate::lp_data::h_const::{kHighsInf, kHighsInvMacheps, kHighsTiny};
use crate::mip::highs_cut_pool::HighsCutPool;
use crate::mip::highs_domain::HighsDomain;
use crate::mip::highs_lp_relaxation::HighsLpRelaxation;
use crate::mip::highs_separator::CutView;
use crate::mip::highs_separator::SeparatorDomain;
use crate::mip::highs_transformed_lp::HighsTransformedLp;
use crate::util::highs_c_double::{std_frexp, std_ldexp, HighsCDouble};
use crate::util::highs_hash::HighsHashHelpers;
use crate::util::highs_int::{HighsInt, HighsUInt};
use crate::util::highs_integers::HighsIntegers;
use crate::util::highs_random::HighsRandom;
use crate::util::std_algo;

/// `std::min` on doubles: `(b < a) ? b : a`.
#[inline]
fn min_f(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `std::max` on doubles: `(a < b) ? b : a`.
#[inline]
fn max_f(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

#[inline]
fn cd(x: f64) -> HighsCDouble {
    HighsCDouble::from(x)
}

#[inline]
fn d(x: HighsCDouble) -> f64 {
    f64::from(x)
}

/// `kHighsIInf` as a double, as the C++ compares `upper[i] >= kHighsIInf`.
const kHighsIInfF64: f64 = HighsInt::MAX as f64;

fn fast_floor(x: f64) -> f64 {
    let t = x as i64;
    (t - (x < t as f64) as i64) as f64
}

/// `updateViolationAndNorm`
#[inline]
fn update_violation_and_norm(
    solval: &[f64],
    upper: &[f64],
    feastol: f64,
    index: HighsInt,
    aj: f64,
    violation: &mut f64,
    norm: &mut f64,
) {
    let index = index as usize;
    // update violation
    *violation += aj * solval[index];

    // update norm
    if aj > 0. && solval[index] <= feastol {
        return;
    }
    if aj < 0. && solval[index] >= upper[index] - feastol {
        return;
    }
    *norm += aj * aj;
}

/// Helper class to compute single-row relaxations from the current LP
/// relaxation by substituting bounds and aggregating rows
pub struct HighsCutGeneration<'a> {
    mipsolver: CutView<'a>,
    lp_relaxation: &'a HighsLpRelaxation,
    cutpool: &'a mut HighsCutPool,
    randgen: HighsRandom,
    cover: Vec<HighsInt>,
    coverweight: HighsCDouble,
    lambda: HighsCDouble,
    upper: Vec<f64>,
    solval: Vec<f64>,
    complementation: Vec<bool>,
    isintegral: Vec<bool>,
    feastol: f64,
    epsilon: f64,

    vals: Vec<f64>,
    inds: Vec<HighsInt>,
    rhs: HighsCDouble,
    integral_support: bool,
    integral_coefficients: bool,
    rowlen: HighsInt,
    initial_scale: f64,

    integerinds: Vec<HighsInt>,
    deltas: Vec<f64>,
    int_down_coef: Vec<f64>,
    int_frac_coef: Vec<f64>,

    tmp_vals: Vec<f64>,
    tmp_inds: Vec<HighsInt>,
    tmp_complementation: Vec<bool>,
    tmp_solval: Vec<f64>,
}

impl<'a> HighsCutGeneration<'a> {
    pub(super) fn new(mipsolver: impl Into<CutView<'a>>, lp_relaxation: &'a HighsLpRelaxation, cutpool: &'a mut HighsCutPool) -> Self {
        let mipsolver = mipsolver.into();
        // random_seed + numLpIterations + numCuts is an int64_t, converted to
        // the unsigned seed
        let seed = (mipsolver.options().random_seed as i64
            + lp_relaxation.get_num_lp_iterations()
            + cutpool.get_num_cuts() as i64) as HighsUInt;
        let progress = mipsolver.progress();
        HighsCutGeneration {
            mipsolver,
            lp_relaxation,
            cutpool,
            randgen: HighsRandom::new(seed),
            cover: Vec::new(),
            coverweight: cd(0.0),
            lambda: cd(0.0),
            upper: Vec::new(),
            solval: Vec::new(),
            complementation: Vec::new(),
            isintegral: Vec::new(),
            feastol: progress.feastol,
            epsilon: progress.epsilon,
            vals: Vec::new(),
            inds: Vec::new(),
            rhs: cd(0.0),
            integral_support: false,
            integral_coefficients: false,
            rowlen: 0,
            initial_scale: 0.0,
            integerinds: Vec::new(),
            deltas: Vec::new(),
            int_down_coef: Vec::new(),
            int_frac_coef: Vec::new(),
            tmp_vals: Vec::new(),
            tmp_inds: Vec::new(),
            tmp_complementation: Vec::new(),
            tmp_solval: Vec::new(),
        }
    }

    pub(super) fn cutpool(&self) -> &HighsCutPool {
        self.cutpool
    }

    pub(super) fn num_cuts(&self) -> HighsInt {
        self.cutpool.get_num_cuts()
    }

    fn determine_cover(&mut self, lp_sol: bool) -> bool {
        let feastol = self.feastol;
        if self.rhs <= 10. * feastol {
            return false;
        }

        self.cover.clear();
        self.cover.reserve(self.rowlen as usize);

        for j in 0..self.rowlen {
            if !self.isintegral[j as usize] {
                continue;
            }

            if lp_sol && self.solval[j as usize] <= feastol {
                continue;
            }

            self.cover.push(j);
        }

        let max_cover_size = self.cover.len();
        let mut coversize: usize = 0;
        let r: HighsInt = self.randgen.integer();
        self.coverweight = cd(0.0);
        let solval = &self.solval;
        let upper = &self.upper;
        let vals = &self.vals;
        let inds = &self.inds;
        if lp_sol {
            // take all variables that sit at their upper bound always into the
            // cover
            coversize = std_algo::partition(&mut self.cover, |&j| {
                solval[j as usize] >= upper[j as usize] - feastol
            });

            for i in 0..coversize {
                let j = self.cover[i] as usize;

                debug_assert!(solval[j] >= upper[j] - feastol);

                self.coverweight += vals[j] * upper[j];
            }

            // sort the remaining variables by the contribution to the rows
            // activity in the current solution
            pdqsort_by(&mut self.cover[coversize..max_cover_size], |&i, &j| {
                let (i, j) = (i as usize, j as usize);
                if upper[i] < 1.5 && upper[j] > 1.5 {
                    return true;
                }
                if upper[i] > 1.5 && upper[j] < 1.5 {
                    return false;
                }

                let contribution_a = solval[i] * vals[i];
                let contribution_b = solval[j] * vals[j];

                if contribution_a > contribution_b + feastol {
                    return true;
                }
                if contribution_a < contribution_b - feastol {
                    return false;
                }
                // for equal contributions take the larger coefficients first
                // because this makes some of the lifting functions more likely
                // to generate a facet
                // if the value is equal too, choose a random tiebreaker based
                // on hashing the column index and the current number of pool
                // cuts
                if (vals[i] - vals[j]).abs() <= feastol {
                    return HighsHashHelpers::hash(&(inds[i], r)) > HighsHashHelpers::hash(&(inds[j], r));
                }
                vals[i] > vals[j]
            });
        } else {
            // the current solution
            let CutView::Search(ms) = self.mipsolver else { unreachable!("only conflict cuts use node counts") };
            let nodequeue = ms.mipdata().nodequeue;
            let complementation = &self.complementation;

            pdqsort_by(&mut self.cover[coversize..max_cover_size], |&i, &j| {
                let (i, j) = (i as usize, j as usize);
                if solval[i] > feastol && solval[j] <= feastol {
                    return true;
                }
                if solval[i] <= feastol && solval[j] > feastol {
                    return false;
                }

                let num_nodes_a: i64 = if complementation[i] {
                    nodequeue.num_nodes_down(inds[i])
                } else {
                    nodequeue.num_nodes_up(inds[i])
                };

                let num_nodes_b: i64 = if complementation[j] {
                    nodequeue.num_nodes_down(inds[j])
                } else {
                    nodequeue.num_nodes_up(inds[j])
                };

                if num_nodes_a > num_nodes_b {
                    return true;
                }
                if num_nodes_a < num_nodes_b {
                    return false;
                }

                HighsHashHelpers::hash(&(inds[i], r)) > HighsHashHelpers::hash(&(inds[j], r))
            });
        }

        let minlambda = max_f(10. * feastol, feastol * d(self.rhs).abs());

        while coversize != max_cover_size {
            let lambda = d(self.coverweight - self.rhs);
            if lambda > minlambda {
                break;
            }

            let j = self.cover[coversize] as usize;
            self.coverweight += self.vals[j] * self.upper[j];
            coversize += 1;
        }
        if coversize == 0 {
            return false;
        }

        self.coverweight.renormalize();
        self.lambda = self.coverweight - self.rhs;

        if self.lambda <= minlambda {
            return false;
        }

        self.cover.truncate(coversize);
        debug_assert!(self.lambda > feastol);

        true
    }

    fn separate_lifted_knapsack_cover(&mut self) {
        let feastol = self.feastol;
        let epsilon = self.epsilon;
        let coversize = self.cover.len() as HighsInt;
        let rowlen = self.rowlen as usize;

        let mut s: Vec<f64> = vec![0.0; coversize as usize];
        let mut coverflag: Vec<i8> = vec![0; rowlen];
        {
            let vals = &self.vals;
            pdqsort_branchless_by(&mut self.cover, |&a, &b| vals[a as usize] > vals[b as usize]);
        }
        let vals = &mut self.vals;
        let cover = &self.cover;

        let mut abartmp = cd(vals[cover[0] as usize]);
        let mut sigma = self.lambda;
        for i in 1..coversize {
            let delta = abartmp - vals[cover[i as usize] as usize];
            let kdelta = i as f64 * delta;
            if d(kdelta) < d(sigma) {
                abartmp = cd(vals[cover[i as usize] as usize]);
                sigma -= kdelta;
            } else {
                abartmp -= sigma * (1.0 / i as f64);
                sigma = cd(0.0);
                break;
            }
        }

        if d(sigma) > 0. {
            abartmp = self.rhs / coversize as f64;
        }

        let abar = d(abartmp);

        let mut sum = cd(0.0);
        let mut cplussize: HighsInt = 0;
        for i in 0..coversize as usize {
            sum += min_f(abar, vals[cover[i] as usize]);
            s[i] = d(sum);

            if vals[cover[i] as usize] > abar + feastol {
                cplussize += 1;
                coverflag[cover[i] as usize] = 1;
            } else {
                coverflag[cover[i] as usize] = -1;
            }
        }
        debug_assert!((d(sum - self.rhs) / d(self.rhs)).abs() <= 1e-14);
        let mut halfintegral = false;

        /* define the lifting function */
        let mut g = |z: f64| -> f64 {
            let hfrac = z / abar;
            let mut coef = 0.0;

            let mut h = (hfrac + 0.5).floor() as HighsInt;
            if h != 0 && (hfrac - h as f64).abs() * max_f(1.0, abar) <= epsilon && h <= cplussize - 1 {
                halfintegral = true;
                coef = 0.5;
            }

            h = std::cmp::max(h - 1, 0);
            while h < coversize {
                if z <= s[h as usize] + feastol {
                    break;
                }
                h += 1;
            }

            coef + h as f64
        };

        self.rhs = cd((coversize - 1) as f64);

        for i in 0..rowlen {
            if vals[i] == 0.0 {
                continue;
            }
            if coverflag[i] == -1 {
                vals[i] = 1.;
            } else {
                vals[i] = g(vals[i]);
            }
        }

        if halfintegral {
            self.rhs *= 2.;
            for i in 0..rowlen {
                vals[i] *= 2.;
            }
        }

        // resulting cut is always integral
        self.integral_support = true;
        self.integral_coefficients = true;
    }

    fn separate_lifted_mixed_binary_cover(&mut self) -> bool {
        let epsilon = self.epsilon;
        // initialize indicators
        self.integral_support = false;
        self.integral_coefficients = false;

        let coversize = self.cover.len();
        let rowlen = self.rowlen as usize;
        let mut s: Vec<f64> = vec![0.0; coversize];
        let mut coverflag: Vec<bool> = vec![false; rowlen];

        if coversize == 0 {
            return false;
        }

        for i in 0..coversize {
            coverflag[self.cover[i] as usize] = true;
        }

        {
            let vals = &self.vals;
            pdqsort_branchless_by(&mut self.cover, |&a, &b| vals[a as usize] > vals[b as usize]);
        }
        let lambda = self.lambda;
        let mut sum = cd(0.0);

        let mut p = coversize;
        for i in 0..coversize {
            if self.vals[self.cover[i] as usize] - lambda <= epsilon {
                p = i;
                break;
            }
            sum += self.vals[self.cover[i] as usize];
            s[i] = d(sum);
        }
        if p == 0 {
            return false;
        }
        /* define the lifting function */
        let phi = |a: f64| -> f64 {
            for i in 0..p {
                if a <= s[i] - lambda {
                    return d(i as f64 * lambda);
                }

                if a <= s[i] {
                    return d((i + 1) as f64 * lambda + (cd(a) - s[i]));
                }
            }

            d(p as f64 * lambda + (cd(a) - s[p - 1]))
        };

        self.rhs = -lambda;

        self.integral_coefficients = false;
        self.integral_support = true;
        for i in 0..rowlen {
            if !self.isintegral[i] {
                if self.vals[i] < 0. {
                    self.integral_support = false;
                } else {
                    self.vals[i] = 0.;
                }
                continue;
            }

            if coverflag[i] {
                self.vals[i] = min_f(self.vals[i], d(lambda));
                self.rhs += self.vals[i];
            } else {
                self.vals[i] = phi(self.vals[i]);
            }
        }

        true
    }
}

impl HighsCutGeneration<'_> {
    fn separate_lifted_mixed_integer_cover(&mut self) -> bool {
        let feastol = self.feastol;
        let epsilon = self.epsilon;
        // initialize indicators
        self.integral_support = false;
        self.integral_coefficients = false;

        let coversize = self.cover.len();
        let rowlen = self.rowlen as usize;

        let mut coverflag: Vec<bool> = vec![false; rowlen];
        for &i in &self.cover {
            coverflag[i as usize] = true;
        }

        {
            let vals = &self.vals;
            pdqsort_branchless_by(&mut self.cover, |&a, &b| vals[a as usize] > vals[b as usize]);
        }

        let mut a: Vec<HighsCDouble> = vec![cd(0.0); coversize];
        let mut u: Vec<HighsCDouble> = vec![cd(0.0); coversize + 1];
        let mut m: Vec<HighsCDouble> = vec![cd(0.0); coversize + 1];

        let mut usum = cd(0.0);
        let mut msum = cd(0.0);
        // set up the partial sums of the upper bounds, and the contributions
        for c in 0..coversize {
            let i = self.cover[c] as usize;

            u[c] = usum;
            m[c] = msum;
            a[c] = cd(self.vals[i]);
            let ub = self.upper[i];
            usum += ub;
            msum += ub * a[c];
        }

        u[coversize] = usum;
        m[coversize] = msum;

        // determine which variable in the cover we want to create the MIR
        // inequality from which we lift we try to select a variable to have the
        // highest chance of satisfying the facet conditions for the superadditive
        // lifting function gamma to be satisfied.
        let mut lpos: HighsInt = -1;
        let mut bestl_cplusend: HighsInt = -1;
        let mut bestl_val = 0.0;
        let mut bestl_at_upper = true;

        for i in 0..coversize {
            let j = self.cover[i] as usize;
            let ub = self.upper[j];

            let at_upper = self.solval[j] >= ub - feastol;
            if at_upper && !bestl_at_upper {
                continue;
            }

            let mju = ub * self.vals[j];
            let mu = mju - self.lambda;

            if mu <= 10. * feastol {
                continue;
            }
            if self.vals[j].abs() < 1000. * feastol {
                continue;
            }

            let mudival = d(mu / self.vals[j]);
            if HighsIntegers::is_integral(mudival, feastol) {
                continue;
            }
            let eta = mudival.ceil();

            let ulminusetaplusone = cd(ub) - eta + 1.0;
            let cplusthreshold = ulminusetaplusone * self.vals[j];

            // std::upper_bound with comp(value, i) = threshold > vals[i] on the
            // cover sorted by decreasing value: the first i with threshold >
            // vals[i]. The predicate is monotone, so any binary search finds it.
            let thr = d(cplusthreshold);
            let vals = &self.vals;
            let cplusend = self.cover.partition_point(|&i| !(thr > vals[i as usize]));

            let mut mcplus = m[cplusend];
            if i < cplusend {
                mcplus -= mju;
            }

            let jl_val = d(mcplus + eta * self.vals[j]);

            if jl_val > bestl_val || (!at_upper && bestl_at_upper) {
                lpos = i as HighsInt;
                bestl_cplusend = cplusend as HighsInt;
                bestl_val = jl_val;
                bestl_at_upper = at_upper;
            }
        }

        if lpos == -1 {
            return false;
        }

        let l = self.cover[lpos as usize];
        let al = cd(self.vals[l as usize]);
        let upperl = self.upper[l as usize];
        let mlu = upperl * al;
        let mu = mlu - self.lambda;

        let bc = bestl_cplusend as usize;
        a.truncate(bc);
        self.cover.truncate(bc);
        u.truncate(bc + 1);
        m.truncate(bc + 1);

        let lp = lpos as usize;
        if lp < bc {
            a.remove(lp);
            self.cover.remove(lp);
            u.remove(lp + 1);
            m.remove(lp + 1);
            for i in lp + 1..bc {
                u[i] -= upperl;
                m[i] -= mlu;
            }
        }

        let cplussize = a.len();

        debug_assert!(mu > 10. * feastol);

        let mudival = d(mu / al);
        let eta = mudival.ceil();
        let mut r = mu - mudival.floor() * al;
        // we multiply with r and it is important that it does not flip the sign
        // so we safe guard against tiny numerical errors here
        if r < 0. {
            r = cd(0.);
        }

        let ulminusetaplusone = cd(upperl) - eta + 1.0;
        let cplusthreshold = ulminusetaplusone * al;

        let kmin = (eta - upperl - 0.5).floor() as HighsInt;

        let lambda = self.lambda;
        let phi_l = |a: f64| -> f64 {
            debug_assert!(a < 0.);

            let mut k: i64 = std::cmp::min((a / d(al)) as i64, -1);

            while k >= kmin as i64 {
                if a >= k as f64 * al + r {
                    debug_assert!(a < (k + 1) as f64 * al);
                    return d(a - (k + 1) as f64 * r);
                }

                if a >= k as f64 * al {
                    debug_assert!(a < k as f64 * al + r);
                    return d(k as f64 * (al - r));
                }
                k -= 1;
            }

            debug_assert!(a <= -lambda + epsilon);
            d(kmin as f64 * (al - r))
        };

        let kmax: i64 = (upperl - eta + 0.5).floor() as i64;

        let upper = &self.upper;
        let cover = &self.cover;
        let gamma_l = |z: f64| -> f64 {
            debug_assert!(z > 0.);
            for i in 0..cplussize {
                let upperi = upper[cover[i] as usize] as HighsInt;

                for h in 0..=upperi {
                    let mih = m[i] + h as f64 * a[i];
                    let uih = u[i] + h as f64;
                    let mihplusdeltai = mih + a[i] - cplusthreshold;
                    if z <= mihplusdeltai {
                        debug_assert!(mih <= z + epsilon);
                        return d(uih * ulminusetaplusone * (al - r));
                    }

                    let mut k: i64 = (d((z - mihplusdeltai) / al) as i64) - 1;
                    while k <= kmax {
                        if z <= mihplusdeltai + k as f64 * al + r {
                            return d((uih * ulminusetaplusone + k as f64) * (al - r));
                        }

                        if z <= mihplusdeltai + (k + 1) as f64 * al {
                            return d((uih * ulminusetaplusone) * (al - r) + z - mih - a[i] + cplusthreshold
                                - (k + 1) as f64 * r);
                        }
                        k += 1;
                    }
                }
            }

            let mut p: i64 = (d((z - m[cplussize]) / al) as i64) - 1;
            loop {
                if z <= m[cplussize] + p as f64 * al + r {
                    return d((u[cplussize] * ulminusetaplusone + p as f64) * (al - r));
                }

                if z <= m[cplussize] + (p + 1) as f64 * al {
                    return d((u[cplussize] * ulminusetaplusone) * (al - r) + z - m[cplussize]
                        - (p + 1) as f64 * r);
                }
                p += 1;
            }
        };

        let mut rhs = (cd(upperl) - eta) * r - lambda;
        let mut integral_support = true;
        let vals = &mut self.vals;
        for i in 0..rowlen {
            if vals[i] == 0.0 {
                continue;
            }
            if !self.isintegral[i] {
                if vals[i] < 0.0 {
                    integral_support = false;
                } else {
                    vals[i] = 0.0;
                }
                continue;
            }

            if coverflag[i] {
                vals[i] = -phi_l(-vals[i]);
                rhs += vals[i] * upper[i];
            } else {
                vals[i] = gamma_l(vals[i]);
            }
        }
        self.rhs = rhs;
        self.integral_support = integral_support;
        self.integral_coefficients = false;

        true
    }

    /// The efficacy of the cMIR cut with scale 1 / delta, or None where the C++
    /// `continue`s: the fractionality of the right hand side out of range.
    fn cmir_efficacy(&self, delta: f64, continuouscontribution: f64, continuoussqrnorm: f64) -> Option<f64> {
        let scale = 1.0 / delta;
        let scalrhs = d(self.rhs) * scale;
        let downrhs = fast_floor(scalrhs);

        let f0 = scalrhs - downrhs;
        if f0 < f0min || f0 > f0max {
            return None;
        }
        let oneoveroneminusf0 = 1.0 / (1.0 - f0);
        if oneoveroneminusf0 > maxCMirScale {
            return None;
        }

        let contscale = scale * oneoveroneminusf0;
        let mut sqrnorm = contscale * contscale * continuoussqrnorm;
        let mut viol = contscale * continuouscontribution - downrhs;

        for &j in &self.integerinds {
            let scalaj = self.vals[j as usize] * scale;
            let downaj = fast_floor(scalaj + kHighsTiny);
            let fj = scalaj - downaj;
            let aj = downaj + max_f(0.0, (fj - f0) * oneoveroneminusf0);
            update_violation_and_norm(&self.solval, &self.upper, self.feastol, j, aj, &mut viol, &mut sqrnorm);
        }

        Some(viol / sqrnorm.sqrt())
    }

    fn scale_integer_coef(&mut self, p: usize, bestscale: f64) {
        let scalaj = self.vals[self.integerinds[p] as usize] * bestscale;
        let downaj = fast_floor(scalaj + kHighsTiny);
        self.int_down_coef[p] = downaj;
        self.int_frac_coef[p] = scalaj - downaj;
    }

    fn cmir_cut_generation_heuristic(&mut self, min_efficacy: f64, only_initial_cmir_scale: bool) -> bool {
        let feastol = self.feastol;
        let rowlen = self.rowlen as usize;

        // initialize indicators
        self.integral_support = false;
        self.integral_coefficients = false;

        let mut continuouscontribution = 0.0;
        let mut continuoussqrnorm = 0.0;

        self.deltas.clear();
        self.deltas.reserve(rowlen + 3);
        self.integerinds.clear();
        self.integerinds.reserve(rowlen);

        let mut maxabsdelta = 0.0;

        self.complementation.resize(rowlen, false);

        for i in 0..self.rowlen {
            let iu = i as usize;
            if self.isintegral[iu] {
                self.integerinds.push(i);

                if self.upper[iu] < 2. * self.solval[iu] {
                    self.flip_complementation(i);
                }

                if only_initial_cmir_scale {
                    continue;
                }

                if self.solval[iu] > feastol {
                    let delta = self.vals[iu].abs();
                    if delta <= 1e-4 || delta == maxabsdelta {
                        continue;
                    }
                    maxabsdelta = max_f(maxabsdelta, delta);
                    self.deltas.push(delta);
                }
            } else {
                update_violation_and_norm(
                    &self.solval,
                    &self.upper,
                    feastol,
                    i,
                    self.vals[iu],
                    &mut continuouscontribution,
                    &mut continuoussqrnorm,
                );
            }
        }

        if continuoussqrnorm == 0. && self.deltas.len() > 1 {
            let int_scale = HighsIntegers::integral_scale(&self.deltas, feastol, kHighsTiny);

            if int_scale != 0.0 && int_scale <= 1e4 {
                let scalrhs = d(self.rhs) * int_scale;
                let downrhs = fast_floor(scalrhs);

                let f0 = scalrhs - downrhs;
                if f0 >= f0min && f0 <= f0max {
                    self.deltas.push(1.0 / int_scale);
                }
            }
        }

        self.deltas.push(min_f(1.0, self.initial_scale));
        if !only_initial_cmir_scale {
            self.deltas.push(maxabsdelta + min_f(1.0, self.initial_scale));
        }

        if self.deltas.is_empty() {
            return false;
        }

        pdqsort(&mut self.deltas);
        let mut curdelta = self.deltas[0];
        for i in 1..self.deltas.len() {
            if self.deltas[i] - curdelta <= 10. * feastol {
                self.deltas[i] = 0.0;
            } else {
                curdelta = self.deltas[i];
            }
        }

        // std::remove(..., 0.0) keeps the order of the others
        self.deltas.retain(|&x| x != 0.0);

        // An integer column at zero with a nonnegative coefficient adds exactly zero
        // to the violation and nothing to the norm at every scale tried below: its
        // rounded coefficient is nonnegative, and updateViolationAndNorm skips the
        // norm of a positive coefficient at zero. Nothing below flips such a column,
        // so it is left out of the sums. The bound on the scaled coefficient keeps
        // fast_floor exact; no scale below exceeds 1 / deltas[0].
        {
            let maxscale = 1.0 / self.deltas[0];
            let (solval, vals) = (&self.solval, &self.vals);
            // std::remove_if keeps the order of the others
            self.integerinds.retain(|&j| {
                let j = j as usize;
                !(solval[j] == 0.0 && vals[j] >= 0.0 && vals[j] * maxscale < 1e15)
            });
        }

        let mut bestdelta = -1.0;
        let mut bestefficacy = min_efficacy;

        for di in 0..self.deltas.len() {
            let delta = self.deltas[di];
            if let Some(efficacy) = self.cmir_efficacy(delta, continuouscontribution, continuoussqrnorm) {
                // TODO: Add some minimum violation check, e.g., 0.001 * feastol?
                if efficacy > bestefficacy {
                    bestdelta = delta;
                    bestefficacy = efficacy;
                }
            }
        }

        if bestdelta == -1. {
            return false;
        }

        /* try if multiplying best delta by 2 4 or 8 gives a better efficacy */
        let mut k = 1;
        while !only_initial_cmir_scale && k <= 3 {
            let delta = bestdelta * (1 << k) as f64;
            if let Some(efficacy) = self.cmir_efficacy(delta, continuouscontribution, continuoussqrnorm) {
                if efficacy > bestefficacy {
                    bestdelta = delta;
                    bestefficacy = efficacy;
                }
            }
            k += 1;
        }

        debug_assert!(bestdelta != -1.);

        // try to flip complementation of integers to increase efficacy. The scale
        // stays 1 / bestdelta throughout, so the rounded-down scaled coefficients
        // and their fractional parts are computed once and updated only for the
        // flipped column.
        let bestscale = 1.0 / bestdelta;
        let num_integers = self.integerinds.len();
        self.int_down_coef.resize(num_integers, 0.0);
        self.int_frac_coef.resize(num_integers, 0.0);
        for p in 0..num_integers {
            self.scale_integer_coef(p, bestscale);
        }

        for pk in 0..num_integers {
            let k = self.integerinds[pk];
            let ku = k as usize;
            if self.upper[ku] == kHighsInf {
                continue;
            }
            if self.solval[ku] <= feastol {
                continue;
            }

            self.flip_complementation(k);
            self.scale_integer_coef(pk, bestscale);

            let delta = bestdelta;
            let scale = 1.0 / delta;
            let scalrhs = d(self.rhs) * scale;
            let downrhs = fast_floor(scalrhs);

            let f0 = scalrhs - downrhs;
            if f0 < f0min || f0 > f0max {
                self.flip_complementation(k);
                self.scale_integer_coef(pk, bestscale);
                continue;
            }

            let oneoveroneminusf0 = 1.0 / (1.0 - f0);
            if oneoveroneminusf0 > maxCMirScale {
                self.flip_complementation(k);
                self.scale_integer_coef(pk, bestscale);
                continue;
            }

            let contscale = scale * oneoveroneminusf0;
            let mut sqrnorm = contscale * contscale * continuoussqrnorm;
            let mut viol = contscale * continuouscontribution - downrhs;

            for p in 0..num_integers {
                let aj = self.int_down_coef[p] + max_f(0.0, (self.int_frac_coef[p] - f0) * oneoveroneminusf0);
                update_violation_and_norm(
                    &self.solval,
                    &self.upper,
                    feastol,
                    self.integerinds[p],
                    aj,
                    &mut viol,
                    &mut sqrnorm,
                );
            }

            let efficacy = viol / sqrnorm.sqrt();
            if efficacy > bestefficacy {
                bestefficacy = efficacy;
            } else {
                self.flip_complementation(k);
                self.scale_integer_coef(pk, bestscale);
            }
        }

        let scale = 1.0 / cd(bestdelta);
        let scalrhs = self.rhs * scale;
        let downrhs = d(scalrhs).floor();

        let f0 = scalrhs - downrhs;
        let oneoveroneminusf0 = 1.0 / (1.0 - f0);

        self.rhs = cd(downrhs * bestdelta);
        self.integral_support = true;
        self.integral_coefficients = false;
        for j in 0..rowlen {
            if self.vals[j] == 0.0 {
                continue;
            }
            if !self.isintegral[j] {
                if self.vals[j] > 0.0 {
                    self.vals[j] = 0.0;
                } else {
                    self.vals[j] = d(self.vals[j] * oneoveroneminusf0);
                    self.integral_support = false;
                }
            } else {
                let scalaj = scale * self.vals[j];
                let downaj = d(scalaj + kHighsTiny).floor();
                let fj = scalaj - downaj;
                let mut aj = cd(downaj);
                if fj > f0 {
                    aj += (fj - f0) * oneoveroneminusf0;
                }

                self.vals[j] = d(aj * bestdelta);
            }
        }

        // Check if the computed cut has the correct efficacy (the C++ does this
        // only without NDEBUG)
        if cfg!(debug_assertions) {
            let mut checkviol = -downrhs * bestdelta;
            let mut checknorm = 0.0;
            for j in 0..rowlen {
                if self.vals[j] == 0.0 {
                    continue;
                }
                update_violation_and_norm(
                    &self.solval,
                    &self.upper,
                    feastol,
                    j as HighsInt,
                    self.vals[j],
                    &mut checkviol,
                    &mut checknorm,
                );
            }
            if checknorm != 0.0 {
                let checkefficacy = checkviol / checknorm.sqrt();
                // the efficacy can become infinite if the cut 0 <= -1 is derived
                debug_assert!((checkefficacy - bestefficacy).abs() < 0.001 || checkefficacy.abs() >= 1e30);
            }
        }

        true
    }

    fn scale(&mut self, val: f64) -> f64 {
        // Don't scale the coefficients by more than +1024 (violations can increase)
        let expshift = (-std_frexp(val).1).min(10);
        if expshift == 0 {
            return 1.0;
        }

        // Scale rhs
        self.rhs = self.rhs.ldexp(expshift);

        // A normal power of two scales every coefficient exactly as ldexp does.
        // Avoid multiplying by a subnormal factor on flush-to-zero systems.
        let factor = std_ldexp(1.0, expshift);
        if factor.is_normal() {
            for i in 0..self.rowlen as usize {
                self.vals[i] *= factor;
            }
        } else {
            for i in 0..self.rowlen as usize {
                self.vals[i] = std_ldexp(self.vals[i], expshift);
            }
        }
        factor
    }

    /// Removes the zeros of `vals` in place, moving the last entry into the
    /// hole, as the C++ does in several places.
    fn remove_zeros(&mut self) {
        let mut i = self.rowlen - 1;
        while i >= 0 {
            let iu = i as usize;
            if self.vals[iu] == 0.0 {
                self.rowlen -= 1;
                let rl = self.rowlen as usize;
                self.inds[iu] = self.inds[rl];
                self.vals[iu] = self.vals[rl];
            }
            i -= 1;
        }
    }

    fn postprocess_cut(&mut self, globaldom: &HighsDomain) -> bool {
        let feastol = self.feastol;
        let epsilon = self.epsilon;
        // right hand sides slightly below zero are likely due to numerical errors
        // and can cause numerical troubles with scaling, so set them to zero
        if self.rhs < 0. && self.rhs > -epsilon {
            self.rhs = cd(0.);
        }

        if self.integral_support && self.integral_coefficients {
            // if the cut is known to be integral no postprocessing is needed and
            // we simply remove zero coefficients
            self.remove_zeros();
            return true;
        }

        // determine maximal absolute coefficient
        let mut max_abs_value = 0.0;
        for i in 0..self.rowlen as usize {
            max_abs_value = max_f(self.vals[i].abs(), max_abs_value);
        }

        // determine minimal allowed coefficient
        let min_coefficient_value = 100. * feastol * max_f(max_abs_value, 1e-3);

        // remove small coefficients and check whether the remaining support is
        // integral
        self.integral_support = true;
        let mut i = self.rowlen - 1;
        while i >= 0 {
            let iu = i as usize;
            i -= 1;
            if self.vals[iu] == 0. {
                continue;
            }
            if self.vals[iu].abs() <= min_coefficient_value {
                if self.vals[iu] < 0. {
                    let ub = globaldom.col_upper_[self.inds[iu] as usize];
                    if ub == kHighsInf {
                        return false;
                    } else {
                        self.rhs -= ub * self.vals[iu];
                    }
                } else {
                    let lb = globaldom.col_lower_[self.inds[iu] as usize];
                    if lb == -kHighsInf {
                        return false;
                    } else {
                        self.rhs -= lb * self.vals[iu];
                    }
                }

                self.vals[iu] = 0.0;
                continue;
            }

            if self.integral_support && !self.lp_relaxation.is_col_integral(self.mipsolver, self.cutpool, self.inds[iu]) {
                self.integral_support = false;
            }
        }

        // remove zeros in place
        self.remove_zeros();

        if self.rowlen == 0 {
            return false;
        }

        let rowlen = self.rowlen as usize;
        if self.integral_support {
            // integral support -> determine scale to make all coefficients integral
            let intscale = HighsIntegers::integral_scale(&self.vals[..rowlen], feastol, epsilon);

            let mut scale_smallest_val_to_one = true;

            if intscale != 0.0 && intscale * max_f(1.0, max_abs_value) <= (1u64 << 52) as f64 {
                // A scale to make all value integral was found. The scale is
                // only rejected if it is in a range where not all integral values
                // are representable in double precision anymore or cannot be
                // correctly rounded by adding 0.5 and casting to an int. The
                // latter starts at 2^52 + 1 since adding 0.5 will round upwards to
                // the next even number for that magnitude. So the largest
                // acceptable value is 2^52 and when at most that value we want to
                // always use the scale to adjust the coefficients and right hand
                // side for numerical safety reasons. If the resulting integral
                // values are too large, however, we scale the cut down by shifting
                // the exponent.
                self.rhs.renormalize();
                self.rhs *= intscale;
                max_abs_value = HighsIntegers::nearest_integer(max_abs_value * intscale) as f64;
                for i in 0..rowlen {
                    let scaleval = intscale * cd(self.vals[i]);
                    let intval = HighsIntegers::nearest_integer(d(scaleval)) as f64;
                    let delta = d(scaleval - intval);

                    self.vals[i] = intval;

                    // if the coefficient would be strengthened by rounding, we add
                    // the upperbound constraint to make it exactly integral
                    // instead and therefore weaken the right hand side
                    if delta < 0.0 {
                        let ub = globaldom.col_upper_[self.inds[i] as usize];
                        if ub == kHighsInf {
                            return false;
                        }

                        self.rhs -= delta * ub;
                    } else {
                        let lb = globaldom.col_lower_[self.inds[i] as usize];
                        if lb == -kHighsInf {
                            return false;
                        }

                        self.rhs -= delta * lb;
                    }
                }

                // finally we can round down the right hand side. Therefore in
                // most cases small errors for which the upper bound constraints
                // where used and the right hand side was weakened, do not weaken
                // the final cut.
                self.rhs = (self.rhs + feastol).floor();

                if intscale * max_abs_value * feastol < 0.5 {
                    // integral scale leads to small enough values, accept scale
                    scale_smallest_val_to_one = false;
                    self.integral_coefficients = true;
                }
            }

            if scale_smallest_val_to_one {
                // integral scale lead to very large coefficient values. We now
                // shift the exactly integral values down such that the smallest
                // coefficient is around 1
                let mut min_abs_value = kHighsInf;
                for i in 0..rowlen {
                    min_abs_value = min_f(self.vals[i].abs(), min_abs_value);
                }

                self.scale(min_abs_value - epsilon);
            }
        } else {
            // the support is not integral, scale cut to have the largest
            // coefficient around 1.0
            self.scale(max_abs_value - epsilon);
        }

        true
    }

    fn preprocess_base_inequality(
        &mut self,
        has_unbounded_ints: &mut bool,
        has_general_ints: &mut bool,
        has_continuous: &mut bool,
    ) -> bool {
        let feastol = self.feastol;
        // preprocess the inequality before cut generation
        // 1. Determine the maximal activity to check for trivial redundancy and
        // tighten coefficients
        // 2. Check for presence of continuous variables and unbounded integers as
        // not all methods for cut generation are applicable in that case
        // 3. Remove coefficients that are below the feasibility tolerance to
        // avoid numerical troubles, use bound constraints to cancel them and
        // reject base inequalities where that is not possible due to unbounded
        // variables
        *has_unbounded_ints = false;
        *has_continuous = false;
        *has_general_ints = false;
        let mut num_zeros: HighsInt = 0;

        let mut maxact = -feastol;
        let mut max_abs_val = 0.0;
        let rowlen = self.rowlen as usize;
        for i in 0..rowlen {
            max_abs_val = max_f(self.vals[i].abs(), max_abs_val);
        }

        self.initial_scale = self.scale(max_abs_val);

        let lp_relaxation = self.lp_relaxation;
        self.isintegral.resize(rowlen, false);
        for i in 0..rowlen {
            // we do not want to have integral variables with small coefficients as
            // this may lead to numerical instabilities during cut generation
            // Therefore we relax integral variables with small coefficients to
            // continuous ones because they still might have a non-negligible
            // contribution e.g. when they come from integral rows with
            // coefficients on the larger side. When we relax them to continuous
            // variables they will be complemented so that their solution value is
            // closest to zero and then will be relaxed if their value is positive
            // or their maximal contribution is below feasibility tolerance.
            self.isintegral[i] =
                lp_relaxation.is_col_integral(self.mipsolver, self.cutpool, self.inds[i]) && self.vals[i].abs() > 10. * feastol;

            if !self.isintegral[i] {
                // complement non-integer variable (cmir separation heuristic
                // complements integral variables in the same way)
                if self.upper[i] < 2. * self.solval[i] {
                    if self.complementation.is_empty() {
                        self.complementation.resize(rowlen, false);
                    }

                    self.flip_complementation(i as HighsInt);
                }

                // relax positive continuous variables and those with small
                // contributions
                if self.vals[i] > 0. || self.vals[i].abs() * self.upper[i] <= 10. * feastol {
                    if self.vals[i] < 0. {
                        if self.upper[i] == kHighsInf {
                            return false;
                        }
                        self.rhs -= self.vals[i] * self.upper[i];
                    }

                    num_zeros += 1;
                    self.vals[i] = 0.0;
                    continue;
                }

                *has_continuous = true;
            } else {
                if self.upper[i] != kHighsInf && (self.vals[i] * self.upper[i]).abs() > kHighsInvMacheps {
                    return false;
                }
                if self.upper[i] >= kHighsIInfF64 {
                    *has_unbounded_ints = true;
                    *has_general_ints = true;
                } else if self.upper[i] != 1.0 {
                    *has_general_ints = true;
                }

                if self.vals[i] > 0. {
                    maxact += self.vals[i] * self.upper[i];
                }
            }
        }

        let max_len = (100.0 + 0.15 * lp_relaxation.num_cols() as f64) as HighsInt;

        if self.rowlen - num_zeros > max_len {
            let num_cancel = self.rowlen - num_zeros - max_len;
            // each candidate carries its absolute value, so that the sort compares
            // without loading it again; it compares exactly as on the indices alone
            let mut cancel_nzs: Vec<(f64, HighsInt)> = Vec::new();

            for i in 0..rowlen {
                let cancel_slack = if self.vals[i] > 0. { self.solval[i] } else { self.upper[i] - self.solval[i] };
                if cancel_slack <= feastol {
                    cancel_nzs.push((self.vals[i].abs(), i as HighsInt));
                }
            }

            if (cancel_nzs.len() as HighsInt) < num_cancel {
                return false;
            }
            if (cancel_nzs.len() as HighsInt) > num_cancel {
                std_algo::partial_sort_by(&mut cancel_nzs, num_cancel as usize, |a, b| a.0 < b.0);
            }

            for i in 0..num_cancel as usize {
                let j = cancel_nzs[i].1 as usize;

                if self.vals[j] < 0. {
                    self.rhs -= self.vals[j] * self.upper[j];
                } else {
                    maxact -= self.vals[j] * self.upper[j];
                }

                self.vals[j] = 0.0;
            }

            num_zeros += num_cancel;
        }

        if num_zeros != 0 {
            // remove zeros in place
            let with_complementation = !self.complementation.is_empty();
            let mut i = self.rowlen - 1;
            while i >= 0 {
                let iu = i as usize;
                if self.vals[iu] == 0.0 {
                    self.rowlen -= 1;
                    let rl = self.rowlen as usize;
                    self.inds[iu] = self.inds[rl];
                    self.vals[iu] = self.vals[rl];
                    self.upper[iu] = self.upper[rl];
                    self.solval[iu] = self.solval[rl];
                    self.isintegral[iu] = self.isintegral[rl];
                    if with_complementation {
                        self.complementation[iu] = self.complementation[rl];
                    }
                    num_zeros -= 1;
                    if num_zeros == 0 {
                        break;
                    }
                }
                i -= 1;
            }
        }

        maxact > self.rhs
    }

    /// separates the LP solution for the given single row relaxation
    pub fn generate_cut(
        &mut self,
        trans_lp: &mut HighsTransformedLp,
        domain: &mut SeparatorDomain<'_, '_>,
        inds_: &mut Vec<HighsInt>,
        vals_: &mut Vec<f64>,
        rhs_: &mut f64,
        only_initial_cmir_scale: bool,
    ) -> bool {
        let mut ints_positive = true;
        if !trans_lp.transform(self.mipsolver, self.cutpool, self.lp_relaxation, domain.global, vals_, &mut self.upper, &mut self.solval, inds_, rhs_, &mut ints_positive, false, false) {
            return false;
        }

        // the row is worked on as self.inds/self.vals, which the C++ has point
        // into inds_/vals_
        std::mem::swap(&mut self.inds, inds_);
        std::mem::swap(&mut self.vals, vals_);
        let result = self.generate_cut_on_row(trans_lp, domain, rhs_, only_initial_cmir_scale, ints_positive);
        std::mem::swap(&mut self.inds, inds_);
        std::mem::swap(&mut self.vals, vals_);
        result
    }

    fn generate_cut_on_row(
        &mut self,
        trans_lp: &mut HighsTransformedLp,
        domain: &mut SeparatorDomain<'_, '_>,
        rhs_: &mut f64,
        only_initial_cmir_scale: bool,
        ints_positive: bool,
    ) -> bool {
        let feastol = self.feastol;
        let mipsolver = self.mipsolver;

        self.rowlen = self.inds.len() as HighsInt;
        self.rhs = cd(*rhs_);
        self.complementation.clear();
        let mut has_unbounded_ints = false;
        let mut has_general_ints = false;
        let mut has_continuous = false;
        if !self.preprocess_base_inequality(&mut has_unbounded_ints, &mut has_general_ints, &mut has_continuous) {
            return false;
        }

        // it can happen that there is an unbounded integer variable during the
        // transform call so that the integers are not transformed to positive
        // values. Now the call to preprocessBaseInequality may have removed the
        // unbounded integer, e.g. due to a small coefficient value, so that we
        // can still use the lifted inequalities instead of cmir. We need to make
        // sure, however, that the cut values are transformed to positive
        // coefficients first, which we do below.
        if !has_unbounded_ints && !ints_positive {
            self.complementation.resize(self.rowlen as usize, false);

            for i in 0..self.rowlen {
                if self.vals[i as usize] > 0. || !self.isintegral[i as usize] {
                    continue;
                }

                self.flip_complementation(i);
            }
        }

        // try to generate a cut
        if !self.try_generate_cut(
            has_unbounded_ints,
            has_general_ints,
            has_continuous,
            10. * feastol,
            only_initial_cmir_scale,
            true,
            true,
        ) {
            return false;
        }

        // remove the complementation if exists
        self.remove_complementation();

        // remove zeros in place
        self.remove_zeros();

        // transform the cut back into the original space, i.e. remove the bound
        // substitution and replace implicit slack variables
        *rhs_ = d(self.rhs);
        self.vals.resize(self.rowlen as usize, 0.0);
        self.inds.resize(self.rowlen as usize, 0);
        if !trans_lp.untransform(self.mipsolver, self.cutpool, self.lp_relaxation, domain.global, &mut self.vals, &mut self.inds, rhs_, false) {
            return false;
        }

        self.rowlen = self.inds.len() as HighsInt;
        self.rhs = cd(*rhs_);

        mipsolver.plan().debug_solution.check_cut(&self.inds, &self.vals, *rhs_);
        // apply cut postprocessing including scaling and removal of small
        // coefficients
        if !self.postprocess_cut(domain.global) {
            return false;
        }
        *rhs_ = d(self.rhs);
        self.vals.resize(self.rowlen as usize, 0.0);
        self.inds.resize(self.rowlen as usize, 0);

        mipsolver.plan().debug_solution.check_cut(&self.inds, &self.vals, *rhs_);

        self.add_cut_if_violated(domain, rhs_)
    }

    /// The end of generateCut and finalizeAndAddCut: the violation of the cut in
    /// the original space, the tightening of its coefficients and its addition
    /// to the pool.
    fn add_cut_if_violated(&mut self, domain: &mut SeparatorDomain<'_, '_>, rhs_: &mut f64) -> bool {
        let lp_relaxation = self.lp_relaxation;
        let rowlen = self.rowlen as usize;

        // finally determine the violation of the cut in the original space
        let mut violation = cd(-*rhs_);
        let sol = &lp_relaxation.get_solution().col_value;
        for i in 0..rowlen {
            violation += sol[self.inds[i] as usize] * self.vals[i];
        }

        if violation <= 10. * self.feastol {
            return false;
        }

        domain.global.tighten_coefficients(&mut self.inds[..rowlen], &mut self.vals[..rowlen], rhs_);

        // if the cut is violated by a small factor above the feasibility
        // tolerance, add it to the cutpool
        let integral = self.integral_support && self.integral_coefficients;
        let cutindex = domain.add_cut(self.cutpool, &mut self.inds, &mut self.vals, *rhs_, integral);

        // only return true if cut was accepted by the cutpool, i.e. not a
        // duplicate of a cut already in the pool
        cutindex != -1
    }

    /// Return whether the caller should extract cliques from the sorted cut.
    pub(super) fn generate_conflict(
        &mut self,
        localdomain: &HighsDomain,
        globaldom: &HighsDomain,
        proofinds: &mut Vec<HighsInt>,
        proofvals: &mut Vec<f64>,
        proofrhs: &mut f64,
    ) -> bool {
        std::mem::swap(&mut self.inds, proofinds);
        std::mem::swap(&mut self.vals, proofvals);
        let result = self.generate_conflict_on_row(localdomain, globaldom, proofrhs);
        std::mem::swap(&mut self.inds, proofinds);
        std::mem::swap(&mut self.vals, proofvals);
        result && self.cutpool.index_ == 0 && proofinds.len() <= 100
    }

    fn generate_conflict_on_row(&mut self, localdomain: &HighsDomain, globaldom: &HighsDomain, proofrhs: &mut f64) -> bool {
        let feastol = self.feastol;
        let mipsolver = self.mipsolver;
        self.rhs = cd(*proofrhs);
        self.rowlen = self.inds.len() as HighsInt;
        let rowlen = self.rowlen as usize;

        mipsolver.plan().debug_solution.check_cut(&self.inds, &self.vals, *proofrhs);

        self.complementation.clear();
        self.complementation.resize(rowlen, false);

        self.upper.resize(rowlen, 0.0);
        self.solval.resize(rowlen, 0.0);

        let mut activity = 0.0;
        for i in 0..rowlen {
            let col = self.inds[i] as usize;

            self.upper[i] = globaldom.col_upper_[col] - globaldom.col_lower_[col];

            self.solval[i] = if self.vals[i] < 0. {
                min_f(globaldom.col_upper_[col], localdomain.col_upper_[col])
            } else {
                max_f(globaldom.col_lower_[col], localdomain.col_lower_[col])
            };
            if self.vals[i] < 0. && globaldom.col_upper_[col] != kHighsInf {
                self.rhs -= globaldom.col_upper_[col] * self.vals[i];
                self.vals[i] = -self.vals[i];
                self.complementation[i] = true;

                self.solval[i] = globaldom.col_upper_[col] - self.solval[i];
            } else {
                self.rhs -= globaldom.col_lower_[col] * self.vals[i];
                self.complementation[i] = false;
                self.solval[i] = self.solval[i] - globaldom.col_lower_[col];
            }

            activity += self.solval[i] * self.vals[i];
        }

        if activity > self.rhs {
            let sol_scale = d(self.rhs) / activity;
            for i in 0..rowlen {
                self.solval[i] *= sol_scale;
            }
        }

        let mut has_unbounded_ints = false;
        let mut has_general_ints = false;
        let mut has_continuous = false;

        if !self.preprocess_base_inequality(&mut has_unbounded_ints, &mut has_general_ints, &mut has_continuous) {
            return false;
        }

        // try to generate a cut
        if !self.try_generate_cut(
            has_unbounded_ints,
            has_general_ints,
            has_continuous,
            feastol,
            false,
            false,
            false,
        ) {
            return false;
        }

        // remove the complementation
        if !self.complementation.is_empty() {
            for i in 0..self.rowlen as usize {
                if self.complementation[i] {
                    self.rhs -= globaldom.col_upper_[self.inds[i] as usize] * self.vals[i];
                    self.vals[i] = -self.vals[i];
                } else {
                    self.rhs += globaldom.col_lower_[self.inds[i] as usize] * self.vals[i];
                }
            }
        }

        // apply cut postprocessing including scaling and removal of small
        // coefficients
        if !self.postprocess_cut(globaldom) {
            return false;
        }

        let rowlen = self.rowlen as usize;
        self.vals.resize(rowlen, 0.0);
        self.inds.resize(rowlen, 0);
        *proofrhs = d(self.rhs);

        let cutintegral = self.integral_support && self.integral_coefficients;

        globaldom.tighten_coefficients(&mut self.inds, &mut self.vals, proofrhs);

        let cutindex = self.cutpool.insert_cut(
            mipsolver.model(), mipsolver.plan().debug_solution, mipsolver.parallel_master_cuts(),
            &mut self.inds, &mut self.vals, *proofrhs, cutintegral, true, true,
        );

        // only return true if cut was accepted by the cutpool, i.e. not a
        // duplicate of a cut already in the pool
        cutindex != -1
    }

    /// applies postprocessing to an externally generated cut and adds it to the
    /// cutpool if it is violated enough
    pub fn finalize_and_add_cut(
        &mut self,
        domain: &mut SeparatorDomain<'_, '_>,
        inds_: &mut Vec<HighsInt>,
        vals_: &mut Vec<f64>,
        rhs_: &mut f64,
    ) -> bool {
        std::mem::swap(&mut self.inds, inds_);
        std::mem::swap(&mut self.vals, vals_);
        let result = self.finalize_and_add_cut_on_row(domain, rhs_);
        std::mem::swap(&mut self.inds, inds_);
        std::mem::swap(&mut self.vals, vals_);
        result
    }

    fn finalize_and_add_cut_on_row(&mut self, domain: &mut SeparatorDomain<'_, '_>, rhs_: &mut f64) -> bool {
        let lp_relaxation = self.lp_relaxation;
        let mipsolver = self.mipsolver;
        self.complementation.clear();
        self.rowlen = self.inds.len() as HighsInt;
        self.rhs = cd(*rhs_);

        self.integral_support = true;
        self.integral_coefficients = false;
        // remove zeros in place
        let mut i = self.rowlen - 1;
        while i >= 0 {
            let iu = i as usize;
            if self.vals[iu] == 0.0 {
                self.rowlen -= 1;
                let rl = self.rowlen as usize;
                self.inds[iu] = self.inds[rl];
                self.vals[iu] = self.vals[rl];
            } else {
                self.integral_support &= lp_relaxation.is_col_integral(self.mipsolver, self.cutpool, self.inds[iu]);
            }
            i -= 1;
        }

        self.vals.resize(self.rowlen as usize, 0.0);
        self.inds.resize(self.rowlen as usize, 0);

        mipsolver.plan().debug_solution.check_cut(&self.inds, &self.vals, *rhs_);
        // apply cut postprocessing including scaling and removal of small
        // coefficients
        if !self.postprocess_cut(domain.global) {
            return false;
        }
        *rhs_ = d(self.rhs);
        self.vals.resize(self.rowlen as usize, 0.0);
        self.inds.resize(self.rowlen as usize, 0);

        mipsolver.plan().debug_solution.check_cut(&self.inds, &self.vals, *rhs_);

        self.add_cut_if_violated(domain, rhs_)
    }

    fn flip_complementation(&mut self, index: HighsInt) {
        let i = index as usize;
        // only variables with finite upper bounds can be complemented
        debug_assert!(self.upper[i] != kHighsInf);

        // flip complementation
        self.complementation[i] = !self.complementation[i];
        self.solval[i] = self.upper[i] - self.solval[i];
        self.rhs -= self.upper[i] * self.vals[i];
        self.vals[i] = -self.vals[i];
    }

    fn remove_complementation(&mut self) {
        // remove the complementation if it exists
        if self.complementation.is_empty() {
            return;
        }
        for i in 0..self.rowlen {
            if self.complementation[i as usize] {
                self.flip_complementation(i);
            }
        }
    }

    /// `tryGenerateCut`. The caller's row is `self.inds`/`self.vals`; where the
    /// C++ points `inds`/`vals` at `tmpInds`/`tmpVals`, the vectors are swapped,
    /// so that on return `self.inds`/`self.vals` hold what the C++ leaves in the
    /// caller's vectors.
    fn try_generate_cut(
        &mut self,
        has_unbounded_ints: bool,
        has_general_ints: bool,
        has_continuous: bool,
        min_efficacy: f64,
        only_initial_cmir_scale: bool,
        allow_reject_cut: bool,
        lp_sol: bool,
    ) -> bool {
        // use cmir if there are unbounded integer variables
        if has_unbounded_ints {
            return self.cmir_cut_generation_heuristic(min_efficacy, only_initial_cmir_scale);
        }

        // 0. Save data before determining cover and applying lifting functions
        let rowlen = self.rowlen as usize;
        self.tmp_vals.clear();
        self.tmp_vals.extend_from_slice(&self.vals[..rowlen]);
        self.tmp_inds.clear();
        self.tmp_inds.extend_from_slice(&self.inds[..rowlen]);
        self.tmp_complementation.clone_from(&self.complementation);
        self.tmp_solval.clone_from(&self.solval);
        let mut tmp_rhs = self.rhs;

        // 1. Determine a cover, cover does not need to be minimal as neither of
        //    the lifting functions have minimality of the cover as necessary
        //    facet condition
        let mut success = false;
        let mut save_integal_support = false;
        let mut save_integral_coefficients = false;
        if self.determine_cover(lp_sol) {
            // 2. use superadditive lifting function depending on structure of
            //    base inequality:
            //    We have 3 lifting functions available for pure binary knapsack
            //    sets, for mixed-binary knapsack sets and for mixed integer
            //    knapsack sets.
            if !has_continuous && !has_general_ints {
                self.separate_lifted_knapsack_cover();
                success = true;
            } else if has_general_ints {
                success = self.separate_lifted_mixed_integer_cover();
            } else {
                debug_assert!(has_continuous);
                debug_assert!(!has_general_ints);
                success = self.separate_lifted_mixed_binary_cover();
            }
        }

        let mut min_mir_efficacy = min_efficacy;
        if success {
            // save data that might otherwise be overwritten when calling the cmir
            // separator
            save_integal_support = self.integral_support;
            save_integral_coefficients = self.integral_coefficients;

            // compute violation and squared norm
            let mut violation = -d(self.rhs);
            let mut sqrnorm = 0.0;
            for i in 0..self.rowlen {
                update_violation_and_norm(
                    &self.solval,
                    &self.upper,
                    self.feastol,
                    i,
                    self.vals[i as usize],
                    &mut violation,
                    &mut sqrnorm,
                );
            }

            // compute efficacy (distance cut off)
            let efficacy = violation / sqrnorm.sqrt();
            if allow_reject_cut && efficacy <= min_efficacy {
                // reject cut
                success = false;
                self.rhs = tmp_rhs;
            } else {
                // accept cut and increase minimum efficiency requirement for cmir
                // cut
                min_mir_efficacy += efficacy;
                std::mem::swap(&mut tmp_rhs, &mut self.rhs);
            }
        }

        // restore indices and values; lifting methods do not modify
        // complementation and, thus, complementation-related data does not have
        // to be restored here. (inds = tmpInds.data(); vals = tmpVals.data())
        std::mem::swap(&mut self.inds, &mut self.tmp_inds);
        std::mem::swap(&mut self.vals, &mut self.tmp_vals);

        if self.cmir_cut_generation_heuristic(min_mir_efficacy, only_initial_cmir_scale) {
            // take the cmir cut as it is better: the C++ swaps inds_ with
            // tmpInds, so the caller's vectors hold the cmir cut, which is where
            // self.inds/self.vals already are
            true
        } else if success {
            // take the previous lifted cut as cmir could not improve
            // we restore the old complementation vector, right hand side, and
            // values
            self.rhs = tmp_rhs;
            // note that the solution vector solval also needs to be restored
            // because it depends on the complementation. it would be OK not to
            // restore solval, if there would be a guarantee that it is not used
            // from here on.
            std::mem::swap(&mut self.complementation, &mut self.tmp_complementation);
            std::mem::swap(&mut self.solval, &mut self.tmp_solval);
            std::mem::swap(&mut self.inds, &mut self.tmp_inds);
            std::mem::swap(&mut self.vals, &mut self.tmp_vals);
            // restore indicators
            self.integral_support = save_integal_support;
            self.integral_coefficients = save_integral_coefficients;
            true
        } else {
            // neither cmir nor lifted cut successful; the caller's vectors keep
            // what the lifting left in them
            std::mem::swap(&mut self.inds, &mut self.tmp_inds);
            std::mem::swap(&mut self.vals, &mut self.tmp_vals);
            false
        }
    }
}

const maxCMirScale: f64 = 1e6;
const f0min: f64 = 0.005;
const f0max: f64 = 0.995;

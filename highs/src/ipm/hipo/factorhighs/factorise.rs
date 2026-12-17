//! Port of `highs/ipm/hipo/factorhighs/Factorise.cpp`, `Factorise.h`.
//!
//! Child cliques are always assembled in reverse sibling order, regardless
//! of which worker finishes first.
use super::clique_stack::CliqueStack;
use super::data_collector::DataCollector;
use super::factor_highs_options::FHoptions;
use super::factor_highs_settings::kDynamicDiagCoeff;
use super::format_handler::FormatHandler;
use super::numeric::Numeric;
use super::return_values::*;
use super::symbolic::Symbolic;
use crate::ipm::hipo::auxiliary::auxiliary::*;
use crate::ipm::hipo::auxiliary::int_config::Int;
use crate::ipm::hipo::auxiliary::logger::Logger;
use crate::lp_data::h_const::kHighsInf;
use crate::parallel::highs_parallel::TaskGroup;

/// Permuted lower triangle with sorted columns, and for each of its entries
/// the position of the input value it holds. Interior point iterations
/// factorise values on a fixed pattern, so FHsolver keeps this and rebuilds it
/// only when the input pattern or the permutation changes.
#[derive(Default)]
pub struct PermutedPattern {
    pub one_indexing: bool,
    pub input_ptr: Vec<Int>,
    pub input_rows: Vec<Int>,
    pub iperm: Vec<Int>,
    pub ptr: Vec<Int>,
    pub rows: Vec<Int>,
    pub source: Vec<Int>,
}

#[derive(Default)]
struct Node {
    frontal: Vec<f64>,
    clique: Vec<f64>,
    reg: Vec<f64>,
    swaps: Vec<Int>,
    pivots: Vec<f64>,
    failed: bool,
}

pub struct Factorise<'a> {
    pub rowsM_: Vec<Int>,
    pub ptrM_: Vec<Int>,
    pub valM_: Vec<f64>,
    pub n_: Int,
    pub nzM_: Int,
    S_: &'a std::sync::Arc<Symbolic>,
    first_child_reverse_: Vec<Int>,
    next_child_reverse_: Vec<Int>,
    schur_contribution_: Vec<Vec<f64>>,
    sn_columns_: &'a mut Vec<Vec<f64>>,
    swaps_: Vec<Vec<Int>>,
    pivot_2x2_: Vec<Vec<f64>>,
    max_diag_: f64,
    min_diag_: f64,
    M_norm1_: f64,
    total_reg_: Vec<f64>,
    flag_stop_: bool,
    logger_: Option<&'a Logger>,
    data_: &'a DataCollector,
    FH_opt_: &'a FHoptions,
    stack_: Option<&'a mut CliqueStack>,
}

impl<'a> Factorise<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        S: &'a std::sync::Arc<Symbolic>,
        n: Int,
        nz: Int,
        rowsM: &[Int],
        ptrM: &[Int],
        valM: &[f64],
        FH_opt: &'a FHoptions,
        logger: Option<&'a Logger>,
        data: &'a DataCollector,
        sn_columns: &'a mut Vec<Vec<f64>>,
        stack: Option<&'a mut CliqueStack>,
        pattern: &mut PermutedPattern,
    ) -> Self {
        let mut f = Factorise {
            rowsM_: Vec::new(),
            ptrM_: Vec::new(),
            valM_: Vec::new(),
            n_: n,
            nzM_: 0,
            S_: S,
            first_child_reverse_: Vec::new(),
            next_child_reverse_: Vec::new(),
            schur_contribution_: Vec::new(),
            sn_columns_: sn_columns,
            swaps_: Vec::new(),
            pivot_2x2_: Vec::new(),
            max_diag_: 0.0,
            min_diag_: 0.0,
            M_norm1_: 0.0,
            total_reg_: Vec::new(),
            flag_stop_: false,
            logger_: logger,
            data_: data,
            FH_opt_: FH_opt,
            stack_: stack,
        };

        if f.n_ != S.size() {
            if let Some(l) = logger {
                l.print_info("Matrix provided to Factorise has size incompatible with symbolic object.\n");
            }
            return f;
        }

        let nu = n as usize;
        let nzu = nz as usize;
        let same_pattern = pattern.one_indexing == FH_opt.one_indexing
            && pattern.input_ptr.len() == nu + 1
            && pattern.input_rows.len() == nzu
            && ptrM[..nu + 1] == pattern.input_ptr[..]
            && rowsM[..nzu] == pattern.input_rows[..]
            && pattern.iperm == *S.iperm();

        if !same_pattern {
            pattern.one_indexing = FH_opt.one_indexing;
            pattern.input_ptr.clear();
            pattern.input_ptr.extend_from_slice(&ptrM[..nu + 1]);
            pattern.input_rows.clear();
            pattern.input_rows.extend_from_slice(&rowsM[..nzu]);
            pattern.iperm.clone_from(S.iperm());

            pattern.rows.clone_from(&pattern.input_rows);
            pattern.ptr.clone_from(&pattern.input_ptr);

            // adjust data if one-based indexing is used
            if FH_opt.one_indexing {
                for i in pattern.rows.iter_mut() {
                    *i -= 1;
                }
                for i in pattern.ptr.iter_mut() {
                    *i -= 1;
                }
            }

            // Move the input positions as the values would move. Positions
            // are below 2^53, so they are exact as doubles.
            let mut position: Vec<f64> = (0..nzu).map(|el| el as f64).collect();

            // Permute the matrix.
            // This also removes any entry not in the lower triangle.
            permute_sym(S.iperm(), &mut pattern.ptr, &mut pattern.rows, &mut position, true);

            // double transpose to sort columns
            let nz_permuted = *pattern.ptr.last().unwrap() as usize;
            let mut temp_ptr = vec![0 as Int; nu + 1];
            let mut temp_rows = vec![0 as Int; nz_permuted];
            let mut temp_position = vec![0.0f64; nz_permuted];
            transpose_val_vec(
                &pattern.ptr,
                &pattern.rows,
                &position,
                &mut temp_ptr,
                &mut temp_rows,
                &mut temp_position,
            );
            transpose_val_vec(
                &temp_ptr,
                &temp_rows,
                &temp_position,
                &mut pattern.ptr,
                &mut pattern.rows,
                &mut position,
            );

            pattern.source.clear();
            pattern.source.extend(position[..nz_permuted].iter().map(|&p| p as Int));
        }

        // gather the values into the permuted pattern
        f.ptrM_.clone_from(&pattern.ptr);
        f.rowsM_.clone_from(&pattern.rows);
        f.nzM_ = *f.ptrM_.last().unwrap();
        f.valM_ = pattern.source[..f.nzM_ as usize].iter().map(|&el| valM[el as usize]).collect();

        // create linked lists of children in supernodal elimination tree
        children_linked_list(S.sn_parent(), &mut f.first_child_reverse_, &mut f.next_child_reverse_);
        reverse_linked_list(&mut f.first_child_reverse_, &mut f.next_child_reverse_);

        // compute largest diagonal entry in absolute value
        f.max_diag_ = 0.0;
        f.min_diag_ = kHighsInf;
        for col in 0..nu {
            let val = f.valM_[f.ptrM_[col] as usize].abs();
            f.max_diag_ = f.max_diag_.max(val);
            f.min_diag_ = f.min_diag_.min(val);
        }

        // infinity norm of the matrix (= one norm, symmetric)
        let mut one_norm_cols = vec![0.0f64; nu];
        for col in 0..nu {
            for el in f.ptrM_[col]..f.ptrM_[col + 1] {
                let row = f.rowsM_[el as usize] as usize;
                let val = f.valM_[el as usize];
                one_norm_cols[col] += val.abs();
                if row != col {
                    one_norm_cols[row] += val.abs();
                }
            }
        }
        f.M_norm1_ = one_norm_cols
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });
        data.set_norms(f.M_norm1_, f.max_diag_);
        f
    }

    fn children(&self, sn: usize) -> impl Iterator<Item = Int> + '_ {
        let first = self.first_child_reverse_[sn];
        std::iter::successors((first >= 0).then_some(first), |&child| {
            let next = self.next_child_reverse_[child as usize];
            (next >= 0).then_some(next)
        })
    }

    fn factor_node(&self, sn: usize, node: &mut Node, stack: Option<(&[f64], &mut [f64])>) -> bool {
        if self.FH_opt_.stop_requested() {
            return true;
        }
        let s = self.S_;
        let (mut children, clique) = stack.unwrap_or_else(|| {
            node.clique.resize(s.clique_size(sn as Int) as usize, 0.);
            (&[], &mut node.clique)
        });
        let mut fh = FormatHandler::new(s, sn as Int, self.data_, &mut node.frontal, clique, self.FH_opt_);
        let start = s.sn_start()[sn];
        for col in start..s.sn_start()[sn + 1] {
            for el in self.ptrM_[col as usize]..self.ptrM_[col as usize + 1] {
                fh.assemble_frontal(s.relind_cols(el), col - start, self.valM_[el as usize]);
            }
        }
        for child in self.children(sn) {
            let contribution = if self.FH_opt_.parallel_tree {
                &self.schur_contribution_[child as usize][..]
            } else {
                let (rest, data) = children.split_at(children.len() - s.clique_size(child) as usize);
                children = rest;
                data
            };
            fh.assemble_child(child, contribution);
        }
        let flag = fh.dense_factorise(self.M_norm1_ * kDynamicDiagCoeff);
        if flag != 0 {
            if let Some(logger) = self.logger_ {
                if flag == kRetInvalidInput {
                    logger.print_info("DenseFact: invalid input\n");
                } else if flag == kRetInvalidPivot {
                    logger.print_info("DenseFact: invalid pivot\n");
                }
            }
            return true;
        }
        fh.extreme_entries();
        (node.reg, node.swaps, node.pivots) = fh.terminate();
        false
    }

    fn store(&mut self, sn: usize, node: Node) {
        let start = self.S_.sn_start()[sn] as usize;
        self.total_reg_[start..start + node.reg.len()].copy_from_slice(&node.reg);
        self.sn_columns_[sn] = node.frontal;
        self.swaps_[sn] = node.swaps;
        self.pivot_2x2_[sn] = node.pivots;
        self.schur_contribution_[sn] = node.clique;
    }

    fn process_tree_serial(&mut self) {
        let Some(stack) = self.stack_.take() else {
            self.flag_stop_ = true;
            return;
        };
        stack.init(self.S_.max_stack_size());
        for sn in 0..self.S_.sn() as usize {
            let mut node = Node {
                frontal: std::mem::take(&mut self.sn_columns_[sn]),
                ..Node::default()
            };
            let mut reallocated = false;
            let work = stack.setup(self.S_.clique_size(sn as Int), &mut reallocated);
            if reallocated && let Some(logger) = self.logger_ {
                logger.print_info("Reallocation of CliqueStack\n");
            }
            if self.factor_node(sn, &mut node, Some(work)) {
                self.flag_stop_ = true;
                break;
            }
            stack.push_work(sn as Int, self.children(sn).count());
            self.store(sn, node);
        }
        self.stack_ = Some(stack);
    }

    fn process_tree_parallel(&mut self) {
        for level in super::symbolic::tree_levels(self.S_.sn_parent()).into_iter().rev() {
            let mut nodes: Vec<_> = level
                .iter()
                .map(|&sn| Node {
                    frontal: std::mem::take(&mut self.sn_columns_[sn]),
                    ..Node::default()
                })
                .collect();
            let matrix = &*self;
            TaskGroup::scope(|group| {
                for (&sn, node) in level.iter().zip(&mut nodes) {
                    group.spawn(move || node.failed = matrix.factor_node(sn, node, None));
                }
            });
            for (sn, node) in level.into_iter().zip(nodes) {
                if node.failed {
                    self.flag_stop_ = true;
                    return;
                }
                self.store(sn, node);
                let mut child = self.first_child_reverse_[sn];
                while child >= 0 {
                    free_vector(&mut self.schur_contribution_[child as usize]);
                    child = self.next_child_reverse_[child as usize];
                }
            }
        }
    }

    /// Returns true on failure, as the C++.
    pub fn run(&mut self, num: &mut Numeric) -> bool {
        let S = self.S_;
        let nsn = S.sn() as usize;
        self.total_reg_ = vec![0.0; self.n_ as usize];
        self.schur_contribution_.resize(nsn, Vec::new());
        self.swaps_.resize(nsn, Vec::new());
        self.pivot_2x2_.resize(nsn, Vec::new());
        self.sn_columns_.resize(nsn, Vec::new());

        if self.FH_opt_.parallel_tree {
            self.process_tree_parallel();
        } else {
            self.process_tree_serial();
        }

        if self.flag_stop_ {
            return true;
        }

        // move factorisation to numerical object
        permute_vector(&mut self.total_reg_, S.iperm());
        num.S_ = Some(S.clone());
        num.total_reg_ = std::mem::take(&mut self.total_reg_);
        num.swaps_ = std::mem::take(&mut self.swaps_);
        num.pivot_2x2_ = std::mem::take(&mut self.pivot_2x2_);
        if num.prepare(self.FH_opt_) != 0 {
            return true;
        }
        false
    }
}

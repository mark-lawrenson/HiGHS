//! Port of `mip/HighsConflictPool.h` and `mip/HighsConflictPool.cpp`.
use crate::lp_data::h_const::HighsVarType;
use crate::mip::highs_domain::{ConflictPoolPropagation, Frontier, HighsDomain};
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::util::highs_int::HighsInt;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU8, Ordering};

pub struct HighsConflictPool {
    pub agelim_: HighsInt,
    pub softlimit_: HighsInt,
    pub age_lock_: bool,
    pub age_distribution_: Vec<HighsInt>,
    pub ages_: Vec<i16>,
    pub modification_: Vec<u32>,
    /// `std::deque<std::atomic<uint8_t>>`
    pub age_reset_while_locked_: Vec<AtomicU8>,

    pub conflict_entries_: Vec<HighsDomainChange>,
    pub conflict_ranges_: Vec<(HighsInt, HighsInt)>,

    /// keep an ordered set of free spaces in the row arrays so that they can
    /// be reused efficiently
    pub free_spaces_: BTreeSet<(HighsInt, HighsInt)>,

    /// vector of deleted conflicts so that their indices can be reused
    pub deleted_conflicts_: Vec<HighsInt>,

    // SAFETY: each points at a boxed propagation object of a domain, which
    // unregisters itself here when dropped.
    pub propagation_domains: Vec<*mut ConflictPoolPropagation>,
}

impl HighsConflictPool {
    pub fn new(agelim: HighsInt, softlimit: HighsInt) -> Self {
        HighsConflictPool {
            agelim_: agelim,
            softlimit_: softlimit,
            age_lock_: false,
            age_distribution_: vec![0; agelim as usize + 1],
            ages_: Vec::new(),
            modification_: Vec::new(),
            age_reset_while_locked_: Vec::new(),
            conflict_entries_: Vec::new(),
            conflict_ranges_: Vec::new(),
            free_spaces_: BTreeSet::new(),
            deleted_conflicts_: Vec::new(),
            propagation_domains: Vec::new(),
        }
    }

    fn allocate_conflict(&mut self, conflict_len: HighsInt) -> (HighsInt, HighsInt) {
        let conflict_index: HighsInt;
        let start: HighsInt;
        let end: HighsInt;
        let found = if self.free_spaces_.is_empty() {
            None
        } else {
            self.free_spaces_.range((conflict_len, -1 as HighsInt)..).next().copied()
        };
        match found {
            None => {
                start = self.conflict_entries_.len() as HighsInt;
                end = start + conflict_len;
                self.conflict_entries_.resize(end as usize, HighsDomainChange::default());
            }
            Some(freeslot) => {
                self.free_spaces_.remove(&freeslot);
                start = freeslot.1;
                end = start + conflict_len;
                // if the space was not completely occupied, we register the
                // remainder of it again in the priority queue
                if freeslot.0 > conflict_len {
                    self.free_spaces_.insert((freeslot.0 - conflict_len, end));
                }
            }
        }

        // register the range of entries for this conflict with a reused or a
        // new index
        if let Some(c) = self.deleted_conflicts_.pop() {
            conflict_index = c;
            self.conflict_ranges_[c as usize] = (start, end);
        } else {
            conflict_index = self.conflict_ranges_.len() as HighsInt;
            self.conflict_ranges_.push((start, end));
            let n = self.conflict_ranges_.len();
            self.ages_.resize(n, 0);
            self.modification_.resize(n, 0);
            self.age_reset_while_locked_.resize_with(n, || AtomicU8::new(0));
        }

        let ci = conflict_index as usize;
        self.age_reset_while_locked_[ci].store(0, Ordering::Relaxed);
        self.modification_[ci] = self.modification_[ci].wrapping_add(1);
        self.ages_[ci] = 0;
        self.age_distribution_[self.ages_[ci] as usize] += 1;

        (conflict_index, start)
    }

    fn notify_conflict_added(&mut self, conflict_index: HighsInt) {
        for k in 0..self.propagation_domains.len() {
            let p = self.propagation_domains[k];
            // SAFETY: see the field.
            unsafe { (*p).conflict_added(conflict_index) };
        }
    }

    /// Copies the entries of a frontier from `start`, widening the bounds of
    /// continuous columns by the feasibility tolerance.
    fn store_frontier(&mut self, domain: &HighsDomain, frontier: &Frontier, mut i: HighsInt, end: HighsInt) {
        let feastol = domain.feastol();
        for (&pos, domchg) in frontier.iter() {
            debug_assert!(i < end);
            debug_assert!(pos >= 0);
            debug_assert!(pos < domain.get_domain_change_stack().len() as HighsInt);
            let e = &mut self.conflict_entries_[i as usize];
            *e = *domchg;
            if domain.variable_type(e.column) == HighsVarType::kContinuous {
                if e.boundtype == HighsBoundType::kLower {
                    e.boundval += feastol;
                } else {
                    e.boundval -= feastol;
                }
            }
            i += 1;
        }
    }

    pub fn add_conflict_cut(&mut self, domain: &HighsDomain, reason_side_frontier: &Frontier) {
        let conflict_len = reason_side_frontier.len() as HighsInt;
        let (conflict_index, start) = self.allocate_conflict(conflict_len);
        let end = start + conflict_len;
        self.store_frontier(domain, reason_side_frontier, start, end);
        self.notify_conflict_added(conflict_index);
    }

    pub fn add_reconvergence_cut(&mut self, domain: &HighsDomain, reconvergence_frontier: &Frontier, reconvergence_domchg: &HighsDomainChange) {
        let conflict_len = reconvergence_frontier.len() as HighsInt + 1;
        let (conflict_index, start) = self.allocate_conflict(conflict_len);
        let end = start + conflict_len;
        debug_assert!(start < end);
        self.conflict_entries_[start as usize] = domain.flip(reconvergence_domchg);
        self.store_frontier(domain, reconvergence_frontier, start + 1, end);
        self.notify_conflict_added(conflict_index);
    }

    pub fn remove_conflict(&mut self, conflict: HighsInt) {
        for k in 0..self.propagation_domains.len() {
            let p = self.propagation_domains[k];
            // SAFETY: see the field.
            unsafe { (*p).conflict_deleted(conflict) };
        }

        let c = conflict as usize;
        if self.ages_[c] >= 0 {
            self.age_distribution_[self.ages_[c] as usize] -= 1;
            self.ages_[c] = -1;
        }

        let (start, end) = self.conflict_ranges_[c];

        // register the space of the deleted row and the index so that it can
        // be reused
        self.deleted_conflicts_.push(conflict);
        self.free_spaces_.insert((end - start, start));

        // set the range to -1,-1 to indicate a deleted row
        self.conflict_ranges_[c] = (-1, -1);
        self.modification_[c] = self.modification_[c].wrapping_add(1);
    }

    /// `performAging(thread_safe = false)`.
    pub fn perform_aging(&mut self, thread_safe: bool) {
        if self.age_lock_ {
            return;
        }
        let conflict_max_index = self.conflict_ranges_.len() as HighsInt;
        let mut agelim = self.agelim_;
        let mut num_active_conflicts = self.get_num_conflicts();
        while agelim > 5 && num_active_conflicts > self.softlimit_ {
            num_active_conflicts -= self.age_distribution_[agelim as usize];
            agelim -= 1;
        }

        for i in 0..conflict_max_index {
            let iu = i as usize;
            if self.ages_[iu] < 0 {
                continue;
            }
            if thread_safe && self.age_reset_while_locked_[iu].load(Ordering::Relaxed) == 1 {
                self.reset_age(i);
            }

            self.age_distribution_[self.ages_[iu] as usize] -= 1;
            self.ages_[iu] += 1;
            self.age_reset_while_locked_[iu].store(0, Ordering::Relaxed);

            if self.ages_[iu] as HighsInt > agelim {
                self.ages_[iu] = -1;
                self.remove_conflict(i);
            } else {
                self.age_distribution_[self.ages_[iu] as usize] += 1;
            }
        }
    }

    pub fn add_conflict_from_other_pool(&mut self, conflict_entries: &[HighsDomainChange]) {
        let conflict_len = conflict_entries.len() as HighsInt;
        let (conflict_index, start) = self.allocate_conflict(conflict_len);
        let s = start as usize;
        self.conflict_entries_[s..s + conflict_entries.len()].copy_from_slice(conflict_entries);
        self.notify_conflict_added(conflict_index);
    }

    pub fn sync_conflict_pool(&mut self, syncpool: &mut HighsConflictPool) {
        let conflict_max_index = self.conflict_ranges_.len() as HighsInt;
        for i in 0..conflict_max_index {
            let iu = i as usize;
            if self.ages_[iu] < 0 {
                continue;
            }
            let (start, end) = self.conflict_ranges_[iu];
            debug_assert!(start >= 0 && end >= 0);
            syncpool.add_conflict_from_other_pool(&self.conflict_entries_[start as usize..end as usize]);
            self.remove_conflict(i);
        }
        self.deleted_conflicts_.clear();
        self.free_spaces_.clear();
        self.conflict_ranges_.clear();
        self.conflict_entries_.clear();
        self.modification_.clear();
        self.ages_.clear();
        self.age_reset_while_locked_.clear();
    }

    pub fn reset_age(&mut self, conflict: HighsInt) {
        let c = conflict as usize;
        if self.ages_[c] > 0 {
            if self.age_lock_ {
                self.age_reset_while_locked_[c].store(1, Ordering::Relaxed);
                return;
            }
            self.age_distribution_[self.ages_[c] as usize] -= 1;
            self.age_distribution_[0] += 1;
            self.ages_[c] = 0;
        }
    }

    pub fn set_age_limit(&mut self, agelim: HighsInt) {
        self.agelim_ = agelim;
        self.age_distribution_.resize(agelim as usize + 1, 0);
    }

    pub fn get_modification_count(&self, cut: HighsInt) -> u32 {
        self.modification_[cut as usize]
    }

    pub fn add_propagation_domain(&mut self, domain: *mut ConflictPoolPropagation) {
        self.propagation_domains.push(domain);
    }

    pub fn remove_propagation_domain(&mut self, domain: *mut ConflictPoolPropagation) {
        let mut k = self.propagation_domains.len() as HighsInt - 1;
        while k >= 0 {
            if self.propagation_domains[k as usize] == domain {
                self.propagation_domains.remove(k as usize);
                return;
            }
            k -= 1;
        }
    }

    pub fn get_conflict_entry_vector(&self) -> &Vec<HighsDomainChange> {
        &self.conflict_entries_
    }

    pub fn get_conflict_ranges(&self) -> &Vec<(HighsInt, HighsInt)> {
        &self.conflict_ranges_
    }

    pub fn get_num_conflicts(&self) -> HighsInt {
        (self.conflict_ranges_.len() - self.deleted_conflicts_.len()) as HighsInt
    }

    pub fn set_age_lock(&mut self, age_lock: bool) {
        self.age_lock_ = age_lock;
    }
}

//! Port of `mip/HighsConflictPool.h` and `mip/HighsConflictPool.cpp`.
use crate::lp_data::h_const::HighsVarType;
use crate::mip::highs_domain::{Frontier, HighsDomain, Registrations};
use crate::mip::highs_domain_change::{HighsBoundType, HighsDomainChange};
use crate::util::highs_int::HighsInt;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, RwLock};

pub struct HighsConflictPool {
    pub(super) propagation_domains: Arc<Registrations<ConflictEvent>>,
    pub(super) rows: Arc<RwLock<ConflictRows>>,
}

#[derive(Clone)]
pub(super) enum ConflictEvent {
    Added(HighsInt, Arc<[HighsDomainChange]>),
    Deleted(HighsInt),
}

pub(super) struct ConflictRows {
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
}

impl HighsConflictPool {
    pub fn new(agelim: HighsInt, softlimit: HighsInt) -> Self {
        HighsConflictPool {
            propagation_domains: Registrations::new(),
            rows: Arc::new(RwLock::new(ConflictRows::new(agelim, softlimit))),
        }
    }

    pub fn add_conflict_cut(&mut self, domain: &HighsDomain, frontier: &Frontier) {
        self.add_frontier(domain, frontier, None);
    }

    pub fn add_reconvergence_cut(&mut self, domain: &HighsDomain, frontier: &Frontier, change: &HighsDomainChange) {
        self.add_frontier(domain, frontier, Some(domain.flip(change)));
    }

    fn add_frontier(&mut self, domain: &HighsDomain, frontier: &Frontier, first: Option<HighsDomainChange>) {
        let mut rows = self.rows.write().unwrap();
        let len = frontier.len() as HighsInt + HighsInt::from(first.is_some());
        let (index, start) = rows.allocate_conflict(len);
        if let Some(change) = first {
            rows.conflict_entries_[start as usize] = change;
        }
        rows.store_frontier(domain, frontier, start + HighsInt::from(first.is_some()), start + len);
        self.propagation_domains.notify(ConflictEvent::Added(index, rows.entries(index).into()));
    }

    pub fn perform_aging(&mut self, thread_safe: bool) {
        self.rows.write().unwrap().perform_aging(thread_safe, &self.propagation_domains);
    }

    pub fn add_conflict_from_other_pool(&mut self, entries: &[HighsDomainChange]) {
        let mut rows = self.rows.write().unwrap();
        let (index, start) = rows.allocate_conflict(entries.len() as HighsInt);
        let s = start as usize;
        rows.conflict_entries_[s..s + entries.len()].copy_from_slice(entries);
        self.propagation_domains.notify(ConflictEvent::Added(index, entries.into()));
    }

    pub fn sync_conflict_pool(&mut self, syncpool: &mut HighsConflictPool) {
        self.rows.write().unwrap().sync_conflict_pool(syncpool, &self.propagation_domains);
    }

    pub fn get_num_conflicts(&self) -> HighsInt {
        self.rows.read().unwrap().get_num_conflicts()
    }

    pub fn get_conflict_ranges(&self) -> Vec<(HighsInt, HighsInt)> {
        self.rows.read().unwrap().conflict_ranges_.clone()
    }

    pub fn get_conflict_entry_vector(&self) -> Vec<HighsDomainChange> {
        self.rows.read().unwrap().conflict_entries_.clone()
    }

    pub fn remove_conflict(&mut self, conflict: HighsInt) {
        self.rows.write().unwrap().remove_conflict(conflict, &self.propagation_domains);
    }

    pub fn reset_age(&mut self, conflict: HighsInt) {
        ConflictRows::request_age_reset(&self.rows, conflict);
    }

    pub fn set_age_limit(&mut self, agelim: HighsInt) {
        let mut rows = self.rows.write().unwrap();
        rows.agelim_ = agelim;
        rows.age_distribution_.resize(agelim as usize + 1, 0);
    }

    pub fn get_modification_count(&self, cut: HighsInt) -> u32 {
        self.rows.read().unwrap().modification_[cut as usize]
    }

    pub fn set_age_lock(&mut self, age_lock: bool) {
        self.rows.write().unwrap().age_lock_ = age_lock;
    }
}

impl ConflictRows {
    fn new(agelim: HighsInt, softlimit: HighsInt) -> Self {
        Self {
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

    pub(super) fn entries(&self, index: HighsInt) -> &[HighsDomainChange] {
        let (start, end) = self.conflict_ranges_[index as usize];
        &self.conflict_entries_[start as usize..end as usize]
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

    fn remove_conflict(&mut self, conflict: HighsInt, domains: &Registrations<ConflictEvent>) {
        domains.notify(ConflictEvent::Deleted(conflict));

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
    fn perform_aging(&mut self, thread_safe: bool, domains: &Registrations<ConflictEvent>) {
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
                self.remove_conflict(i, domains);
            } else {
                self.age_distribution_[self.ages_[iu] as usize] += 1;
            }
        }
    }

    fn sync_conflict_pool(&mut self, syncpool: &mut HighsConflictPool, domains: &Registrations<ConflictEvent>) {
        let conflict_max_index = self.conflict_ranges_.len() as HighsInt;
        for i in 0..conflict_max_index {
            let iu = i as usize;
            if self.ages_[iu] < 0 {
                continue;
            }
            let (start, end) = self.conflict_ranges_[iu];
            debug_assert!(start >= 0 && end >= 0);
            syncpool.add_conflict_from_other_pool(&self.conflict_entries_[start as usize..end as usize]);
            self.remove_conflict(i, domains);
        }
        self.deleted_conflicts_.clear();
        self.free_spaces_.clear();
        self.conflict_ranges_.clear();
        self.conflict_entries_.clear();
        self.modification_.clear();
        self.ages_.clear();
        self.age_reset_while_locked_.clear();
    }

    pub(super) fn request_age_reset(rows: &RwLock<Self>, conflict: HighsInt) {
        let pool = rows.read().unwrap();
        let c = conflict as usize;
        if pool.age_lock_ {
            if pool.ages_[c] > 0 {
                pool.age_reset_while_locked_[c].store(1, Ordering::Relaxed);
            }
            return;
        }
        drop(pool);
        rows.write().unwrap().reset_age(conflict);
    }

    fn reset_age(&mut self, conflict: HighsInt) {
        let c = conflict as usize;
        if self.ages_[c] > 0 {
            self.age_distribution_[self.ages_[c] as usize] -= 1;
            self.age_distribution_[0] += 1;
            self.ages_[c] = 0;
        }
    }

    pub fn get_num_conflicts(&self) -> HighsInt {
        (self.conflict_ranges_.len() - self.deleted_conflicts_.len()) as HighsInt
    }
}

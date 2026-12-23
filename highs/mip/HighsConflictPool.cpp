/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include "mip/HighsConflictPool.h"

#include <algorithm>

#include "mip/HighsDomain.h"

std::pair<HighsInt, HighsInt> HighsConflictPool::allocateConflict(
    HighsInt conflictLen) {
  HighsInt conflictIndex;
  HighsInt start;
  HighsInt end;
  std::set<std::pair<HighsInt, HighsInt>>::iterator it;
  if (freeSpaces_.empty() ||
      (it = freeSpaces_.lower_bound(
           std::make_pair(conflictLen, HighsInt{-1}))) == freeSpaces_.end()) {
    start = conflictEntries_.size();
    end = start + conflictLen;
    conflictEntries_.resize(end);
  } else {
    std::pair<HighsInt, HighsInt> freeslot = *it;
    freeSpaces_.erase(it);
    start = freeslot.second;
    end = start + conflictLen;
    // if the space was not completely occupied, we register the remainder of
    // it again in the priority queue
    if (freeslot.first > conflictLen) {
      freeSpaces_.emplace(freeslot.first - conflictLen, end);
    }
  }

  // register the range of entries for this conflict with a reused or a new
  // index
  if (deletedConflicts_.empty()) {
    conflictIndex = conflictRanges_.size();
    conflictRanges_.emplace_back(start, end);
    ages_.resize(conflictRanges_.size());
    modification_.resize(conflictRanges_.size());
    ageResetWhileLocked_.resize(conflictRanges_.size());
  } else {
    conflictIndex = deletedConflicts_.back();
    deletedConflicts_.pop_back();
    conflictRanges_[conflictIndex].first = start;
    conflictRanges_[conflictIndex].second = end;
  }

  ageResetWhileLocked_[conflictIndex].store(0, std::memory_order_relaxed);
  modification_[conflictIndex] += 1;
  ages_[conflictIndex] = 0;
  ageDistribution_[ages_[conflictIndex]] += 1;

  return {conflictIndex, start};
}

void HighsConflictPool::addConflictCut(
    const HighsDomain& domain,
    const std::set<HighsDomain::ConflictSet::LocalDomChg>& reasonSideFrontier) {
  HighsInt conflictLen = reasonSideFrontier.size();
  auto alloc = allocateConflict(conflictLen);
  HighsInt conflictIndex = alloc.first;
  HighsInt start = alloc.second;
  HighsInt end = start + conflictLen;

  HighsInt i = start;
  const std::vector<HighsDomainChange>& domchgStack_ =
      domain.getDomainChangeStack();
  double feastol = domain.feastol();
  for (const HighsDomain::ConflictSet::LocalDomChg& domchg :
       reasonSideFrontier) {
    assert(i < end);
    assert(domchg.pos >= 0);
    assert(domchg.pos < (HighsInt)domchgStack_.size());
    conflictEntries_[i] = domchg.domchg;
    if (domain.variableType(conflictEntries_[i].column) ==
        HighsVarType::kContinuous) {
      if (conflictEntries_[i].boundtype == HighsBoundType::kLower)
        conflictEntries_[i].boundval += feastol;
      else
        conflictEntries_[i].boundval -= feastol;
    }
    ++i;
  }

  assert(deferredDomains_.empty());
  for (HighsDomain::ConflictPoolPropagation* conflictProp : propagationDomains)
    conflictProp->conflictAdded(conflictIndex, start, end);
}

void HighsConflictPool::addReconvergenceCut(
    const HighsDomain& domain,
    const std::set<HighsDomain::ConflictSet::LocalDomChg>&
        reconvergenceFrontier,
    const HighsDomainChange& reconvergenceDomchg) {
  HighsInt conflictLen = reconvergenceFrontier.size() + 1;
  auto alloc = allocateConflict(conflictLen);
  HighsInt conflictIndex = alloc.first;
  HighsInt start = alloc.second;
  HighsInt end = start + conflictLen;

  HighsInt i = start;
  const std::vector<HighsDomainChange>& domchgStack_ =
      domain.getDomainChangeStack();
  assert(i < end);
  conflictEntries_[i++] = domain.flip(reconvergenceDomchg);
  double feastol = domain.feastol();
  for (const HighsDomain::ConflictSet::LocalDomChg& domchg :
       reconvergenceFrontier) {
    assert(i < end);
    assert(domchg.pos >= 0);
    assert(domchg.pos < (HighsInt)domchgStack_.size());
    conflictEntries_[i] = domchg.domchg;
    if (domain.variableType(conflictEntries_[i].column) ==
        HighsVarType::kContinuous) {
      if (conflictEntries_[i].boundtype == HighsBoundType::kLower)
        conflictEntries_[i].boundval += feastol;
      else
        conflictEntries_[i].boundval -= feastol;
    }
    ++i;
  }

  assert(deferredDomains_.empty());
  for (HighsDomain::ConflictPoolPropagation* conflictProp : propagationDomains)
    conflictProp->conflictAdded(conflictIndex, start, end);
}

void HighsConflictPool::removeConflict(HighsInt conflict) {
  for (HighsDomain::ConflictPoolPropagation* conflictProp : propagationDomains)
    conflictProp->conflictDeleted(conflict);
  if (!deferredDomains_.empty())
    deferredChanges_.push_back({conflict, HighsInt{-1}, HighsInt{-1}});

  if (ages_[conflict] >= 0) {
    ageDistribution_[ages_[conflict]] -= 1;
    ages_[conflict] = -1;
  }

  HighsInt start = conflictRanges_[conflict].first;
  HighsInt end = conflictRanges_[conflict].second;

  // register the space of the deleted row and the index so that it can be
  // reused
  deletedConflicts_.push_back(conflict);
  freeSpaces_.emplace(end - start, start);

  // set the range to -1,-1 to indicate a deleted row
  conflictRanges_[conflict].first = -1;
  conflictRanges_[conflict].second = -1;
  ++modification_[conflict];
}

void HighsConflictPool::performAging(const bool thread_safe) {
  if (age_lock_) return;
  HighsInt conflictMaxIndex = conflictRanges_.size();
  HighsInt agelim = agelim_;
  HighsInt numActiveConflicts = getNumConflicts();
  while (agelim > 5 && numActiveConflicts > softlimit_) {
    numActiveConflicts -= ageDistribution_[agelim];
    --agelim;
  }

  // Without a lock since the last aging no age reset can be buffered, so
  // every flag of a live conflict is already clear
  const bool check_buffered = locked_since_aging_;
  locked_since_aging_ = false;
  for (HighsInt i = 0; i != conflictMaxIndex; ++i) {
    if (ages_[i] < 0) continue;
    if (check_buffered) {
      if (thread_safe &&
          ageResetWhileLocked_[i].load(std::memory_order_relaxed) == 1)
        resetAge(i);
      ageResetWhileLocked_[i].store(0, std::memory_order_relaxed);
    }

    ageDistribution_[ages_[i]] -= 1;
    ages_[i] += 1;

    if (ages_[i] > agelim) {
      ages_[i] = -1;
      removeConflict(i);
    } else
      ageDistribution_[ages_[i]] += 1;
  }
}

void HighsConflictPool::addConflictFromOtherPool(
    const HighsDomainChange* conflictEntries, const HighsInt conflictLen) {
  auto alloc = allocateConflict(conflictLen);
  HighsInt conflictIndex = alloc.first;
  HighsInt start = alloc.second;
  HighsInt end = start + conflictLen;

  for (HighsInt i = 0; i != conflictLen; ++i) {
    assert(start + i < end);
    conflictEntries_[start + i] = conflictEntries[i];
  }

  for (HighsDomain::ConflictPoolPropagation* conflictProp : propagationDomains)
    conflictProp->conflictAdded(conflictIndex, start, end);
  if (!deferredDomains_.empty())
    deferredChanges_.push_back({conflictIndex, start, end});
}

void HighsConflictPool::copyConflictsTo(HighsConflictPool& otherpool) const {
  HighsInt conflictMaxIndex = conflictRanges_.size();
  for (HighsInt i = 0; i != conflictMaxIndex; ++i) {
    if (ages_[i] < 0) continue;
    HighsInt start = conflictRanges_[i].first;
    HighsInt end = conflictRanges_[i].second;
    assert(start >= 0 && end >= 0);
    // use pointer arithmetic since start equals the number of entries for an
    // empty conflict at the end of the entries
    otherpool.addConflictFromOtherPool(conflictEntries_.data() + start,
                                       end - start);
  }
}

void HighsConflictPool::clear() {
  assert(deferredDomains_.empty());
  HighsInt conflictMaxIndex = conflictRanges_.size();
  for (HighsDomain::ConflictPoolPropagation* conflictProp : propagationDomains)
    for (HighsInt i = 0; i != conflictMaxIndex; ++i)
      if (ages_[i] >= 0) conflictProp->conflictDeleted(i);
  std::fill(ageDistribution_.begin(), ageDistribution_.end(), 0);
  deletedConflicts_.clear();
  freeSpaces_.clear();
  conflictRanges_.clear();
  conflictEntries_.clear();
  modification_.clear();
  ages_.clear();
  ageResetWhileLocked_.clear();
}

void HighsConflictPool::beginDeferral(
    const std::vector<const HighsDomain*>& domains) {
  assert(deferredDomains_.empty() && deferredChanges_.empty());
  auto isDeferred =
      [&](const HighsDomain::ConflictPoolPropagation* conflictProp) {
        return std::find(domains.begin(), domains.end(),
                         conflictProp->domain) != domains.end();
      };
  auto firstDeferred = std::stable_partition(
      propagationDomains.begin(), propagationDomains.end(),
      [&](const HighsDomain::ConflictPoolPropagation* conflictProp) {
        return !isDeferred(conflictProp);
      });
  deferredDomains_.assign(firstDeferred, propagationDomains.end());
  propagationDomains.erase(firstDeferred, propagationDomains.end());
}

void HighsConflictPool::tellDeferred(const HighsDomain& domain) const {
  for (HighsDomain::ConflictPoolPropagation* conflictProp : deferredDomains_) {
    if (conflictProp->domain != &domain) continue;
    for (const Change& change : deferredChanges_) {
      if (change.start == -1)
        conflictProp->conflictDeleted(change.conflict);
      else
        conflictProp->conflictAdded(change.conflict, change.start, change.end);
    }
  }
}

void HighsConflictPool::endDeferral() {
  // Runs while an exception passes, so it must not allocate: beginDeferral left
  // the room that these domains had
  assert(propagationDomains.capacity() >=
         propagationDomains.size() + deferredDomains_.size());
  propagationDomains.insert(propagationDomains.end(), deferredDomains_.begin(),
                            deferredDomains_.end());
  deferredDomains_.clear();
  deferredChanges_.clear();
}

//! libstdc++ unordered_map with unique keys and the default maximum load of 1.
//! Presolve iterates liftingOpportunities and rowAncestry in this order.

const PRIMES: &[u64] = include!("std_algo_primes.rs");
const END: usize = usize::MAX;

// libstdc++ puts a new bucket at the front of the global list and a
// collision at the front of that bucket. Store each bucket in reverse.
#[derive(Clone, Debug)]
struct Bucket<K, V> {
    entries: Vec<(K, V)>,
    prev: usize,
    next: usize,
}

#[derive(Clone, Debug)]
pub struct UnorderedMap<K, V> {
    buckets: Vec<Bucket<K, V>>,
    first: usize,
    len: usize,
    hash: fn(&K) -> usize,
}

impl<V> Default for UnorderedMap<crate::util::highs_int::HighsInt, V> {
    fn default() -> Self {
        Self::with_hash(|k| *k as usize)
    }
}

impl<K: Eq, V> UnorderedMap<K, V> {
    pub fn with_hash(hash: fn(&K) -> usize) -> Self {
        Self {
            buckets: vec![Bucket {
                entries: vec![],
                prev: END,
                next: END,
            }],
            first: END,
            len: 0,
            hash,
        }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        let mut i = self.first;
        std::iter::from_fn(move || {
            if i == END {
                return None;
            }
            let b = &self.buckets[i];
            i = b.next;
            Some(b)
        })
        .flat_map(|b| b.entries.iter().rev().map(|(k, v)| (k, v)))
    }
    pub fn clear(&mut self) {
        while self.first != END {
            let b = &mut self.buckets[self.first];
            b.entries.clear();
            self.first = b.next;
        }
        self.len = 0;
    }
    pub fn reserve(&mut self, n: usize) {
        self.try_reserve(n).expect("unordered_map reserve");
    }
    pub fn try_reserve(&mut self, n: usize) -> Result<(), std::collections::TryReserveError> {
        // rehash requires room for one more element, even when shrinking.
        let minimum = n.max(self.len + 1) as u64;
        // Let Vec report capacity overflow for requests beyond the table or address space.
        let count = PRIMES
            .get(PRIMES.partition_point(|&p| p < minimum))
            .and_then(|&p| usize::try_from(p).ok())
            .unwrap_or(usize::MAX);
        if count == self.bucket_count() {
            return Ok(());
        }
        let mut buckets = Vec::new();
        buckets.try_reserve_exact(count)?;
        buckets.resize_with(count, || Bucket {
            entries: vec![],
            prev: END,
            next: END,
        });
        let mut old = std::mem::replace(&mut self.buckets, buckets);
        let mut i = std::mem::replace(&mut self.first, END);
        self.len = 0;
        while i != END {
            for (k, v) in old[i].entries.drain(..).rev() {
                self.prepend(k, v);
            }
            i = old[i].next;
        }
        Ok(())
    }
    fn bucket(&self, k: &K) -> usize {
        (self.hash)(k) % self.bucket_count()
    }
    fn prepend(&mut self, k: K, v: V) -> &mut V {
        let i = self.bucket(&k);
        if self.buckets[i].entries.is_empty() {
            if self.first != END {
                self.buckets[self.first].prev = i;
            }
            self.buckets[i].next = self.first;
            self.buckets[i].prev = END;
            self.first = i;
        }
        self.len += 1;
        let entries = &mut self.buckets[i].entries;
        entries.push((k, v));
        &mut entries.last_mut().unwrap().1
    }
    fn find(&self, k: &K) -> Option<(usize, usize)> {
        let i = self.bucket(k);
        self.buckets[i]
            .entries
            .iter()
            .rposition(|(key, _)| key == k)
            .map(|j| (i, j))
    }
    pub fn get(&self, k: &K) -> Option<&V> {
        let (i, j) = self.find(k)?;
        Some(&self.buckets[i].entries[j].1)
    }
    pub fn get_mut(&mut self, k: &K) -> Option<&mut V> {
        let (i, j) = self.find(k)?;
        Some(&mut self.buckets[i].entries[j].1)
    }
    fn emplace(&mut self, k: K, v: impl FnOnce() -> V) -> (&mut V, bool) {
        if let Some((i, j)) = self.find(&k) {
            return (&mut self.buckets[i].entries[j].1, false);
        }
        let count = self.bucket_count();
        if count == 1 {
            self.reserve(12);
        } else if self.len == count {
            self.reserve(2 * count);
        }
        (self.prepend(k, v()), true)
    }
    pub fn get_or_default(&mut self, k: K) -> &mut V
    where
        V: Default,
    {
        self.emplace(k, V::default).0
    }
    pub fn insert(&mut self, k: K, v: V) -> bool {
        self.emplace(k, || v).1
    }
    pub fn erase(&mut self, k: &K) -> bool {
        let Some((i, j)) = self.find(k) else {
            return false;
        };
        let b = &mut self.buckets[i];
        b.entries.remove(j);
        self.len -= 1;
        if b.entries.is_empty() {
            let (prev, next) = (b.prev, b.next);
            if prev == END {
                self.first = next;
            } else {
                self.buckets[prev].next = next;
            }
            if next != END {
                self.buckets[next].prev = prev;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::UnorderedMap;
    use crate::util::highs_int::HighsInt;
    use crate::util::std_algo::Mt19937;

    #[test]
    fn oversized_reservation_preserves_entries() {
        let mut map = UnorderedMap::<HighsInt, HighsInt>::default();
        map.insert(7, 19);
        assert!(map.try_reserve(usize::MAX).is_err());
        assert_eq!(map.get(&7), Some(&19));
    }

    #[test]
    fn iteration_after_each_operation() {
        // g++ std::unordered_map<int,int> with the same mt19937 stream. Fold
        // bucket_count and every key/value pair after each mutation, in order.
        let recorded = [
            1540631335326677161u64,
            16712210371295892100,
            16712210371295892100,
            16472256201677163293,
            12819761607003742191,
            8913909422918592735,
        ];
        for (r, expected) in [-1, 0, 1, 13, 100, 800].into_iter().zip(recorded) {
            let mut map = UnorderedMap::<HighsInt, HighsInt>::default();
            if r >= 0 {
                map.reserve(r as usize);
            }
            let mut rng = Mt19937::new(17);
            let mut h = 0u64;
            for i in 0..3000 {
                let k = (rng.next_u32() % 500) as HighsInt - 250;
                if i == 1750 {
                    map.clear();
                }
                if i == 1000 {
                    map.reserve(5);
                }
                if rng.next_u32() % 3 != 0 {
                    *map.get_or_default(k) += 1;
                } else {
                    map.erase(&k);
                }
                h = h.wrapping_mul(31).wrapping_add(map.bucket_count() as u64);
                for (&k, &v) in map.iter() {
                    h = h
                        .wrapping_mul(31)
                        .wrapping_add(k as u64)
                        .wrapping_mul(31)
                        .wrapping_add(v as u64);
                }
            }
            assert_eq!(h, expected, "reserve {r}");
        }
    }

    #[test]
    fn colliding_keys() {
        let mut map = UnorderedMap::with_hash(|_: &i32| 0);
        assert!(map.insert(1, 10));
        assert!(map.insert(2, 20));
        assert!(!map.insert(1, 30));
        assert_eq!(map.get(&1), Some(&10));
        assert_eq!(map.iter().collect::<Vec<_>>(), [(&2, &20), (&1, &10)]);
        assert!(map.erase(&2));
        assert!(!map.erase(&2));
        assert_eq!(map.len(), 1);
    }
}

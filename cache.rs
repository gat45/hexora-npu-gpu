//! Expert residency and lookahead controller. This is a compact model of the cache and
//! prefetch policy: slots are grouped by layer, LRU/frequency eviction, causal transition
//! prediction, and prefetch quality accounting.

use std::collections::{HashMap, VecDeque};

#[derive(Clone, Debug, Default)]
pub struct CacheCounters {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefetch_queued: u64,
    pub prefetch_used: u64,
    pub prefetch_wasted: u64,
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    expert: u32,
    layer: u32,
    freq: u32,
    last_tick: u64,
    pinned: bool,
    prefetched: bool,
}

/// Small deterministic LRU+frequency slot map for a single layer arena.
pub struct ExpertCache {
    capacity: usize,
    tick: u64,
    slots: Vec<Option<Slot>>,
    index: HashMap<u32, usize>,
    free: VecDeque<usize>,
    pub counters: CacheCounters,
}

impl ExpertCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            tick: 0,
            slots: vec![None; capacity],
            index: HashMap::new(),
            free: (0..capacity).rev().collect(),
            counters: CacheCounters::default(),
        }
    }

    fn key(layer: u32, expert: u32) -> u32 {
        (layer << 16) | (expert & 0xffff)
    }

    pub fn contains(&self, layer: u32, expert: u32) -> bool {
        self.index.contains_key(&Self::key(layer, expert))
    }

    pub fn access(&mut self, layer: u32, expert: u32) -> bool {
        self.tick += 1;
        let k = Self::key(layer, expert);
        if let Some(&pos) = self.index.get(&k) {
            if let Some(s) = self.slots[pos].as_mut() {
                s.freq = s.freq.saturating_add(1);
                s.last_tick = self.tick;
                if s.prefetched {
                    s.prefetched = false;
                    self.counters.prefetch_used += 1;
                }
            }
            self.counters.hits += 1;
            return true;
        }
        self.counters.misses += 1;
        self.insert(layer, expert, false);
        false
    }

    fn victim(&self) -> Option<usize> {
        let mut best: Option<(usize, (u64, u32))> = None;
        for (i, slot) in self.slots.iter().enumerate() {
            let Some(s) = slot else { continue };
            if s.pinned { continue; }
            // CLOCK-like ordering: least recent tick, then lower frequency
            let score = (s.last_tick, s.freq);
            if best.as_ref().is_none_or(|(_, b)| score < *b) {
                best = Some((i, score));
            }
        }
        best.map(|(i, _)| i)
    }

    fn insert(&mut self, layer: u32, expert: u32, prefetched: bool) -> bool {
        if self.capacity == 0 { return false; }
        let pos = if let Some(p) = self.free.pop_back() {
            p
        } else if let Some(p) = self.victim() {
            if let Some(old) = self.slots[p].take() {
                self.index.remove(&Self::key(old.layer, old.expert));
                if old.prefetched {
                    self.counters.prefetch_wasted += 1;
                }
                self.counters.evictions += 1;
            }
            p
        } else {
            // no capacity and every slot pinned: do not claim success
            return false;
        };
        self.tick += 1;
        let slot = Slot { expert, layer, freq: 1, last_tick: self.tick, pinned: false, prefetched };
        self.slots[pos] = Some(slot);
        self.index.insert(Self::key(layer, expert), pos);
        true
    }

    /// Queue a prefetched slot if not already resident and a slot could be reserved.
    pub fn prefetch(&mut self, layer: u32, expert: u32) -> bool {
        if self.contains(layer, expert) { return false; }
        if !self.insert(layer, expert, true) { return false; }
        self.counters.prefetch_queued += 1;
        true
    }

    pub fn pin(&mut self, layer: u32, expert: u32, pinned: bool) {
        if let Some(&pos) = self.index.get(&Self::key(layer, expert)) {
            if let Some(s) = self.slots[pos].as_mut() { s.pinned = pinned; }
        }
    }
}

#[derive(Default)]
pub struct TransitionTable {
    /// previous-layer expert -> next-layer expert -> count
    counts: HashMap<(u32,u32), HashMap<u32, u32>>,
    last_layer: Option<(u32, Vec<u32>)>,
    max_entries: usize,
}

impl TransitionTable {
    pub fn with_limit(max_entries: usize) -> Self {
        Self { max_entries, ..Self::default() }
    }

    pub fn observe(&mut self, layer: u32, experts: &[u32]) {
        if let Some((prev_layer, prev_experts)) = &self.last_layer {
            if *prev_layer + 1 == layer {
                for &p in prev_experts {
                    if !self.counts.contains_key(&(layer,p)) && self.counts.len() >= self.max_entries.max(1) {
                        continue;
                    }
                    let row = self.counts.entry((layer,p)).or_default();
                    for &e in experts {
                        let c = row.entry(e).or_insert(0);
                        *c = c.saturating_add(1);
                    }
                }
            }
        }
        self.last_layer = Some((layer, experts.to_vec()));
    }

    pub fn predict(&self, layer: u32, limit: usize) -> Vec<u32> {
        let Some((prev_layer, prev)) = &self.last_layer else { return Vec::new() };
        if *prev_layer + 1 != layer { return Vec::new(); }
        let mut score: HashMap<u32, u32> = HashMap::new();
        for p in prev {
            if let Some(row) = self.counts.get(&(layer,*p)) {
                for (&e, &c) in row {
                    let v = score.entry(e).or_insert(0);
                    *v = v.saturating_add(c);
                }
            }
        }
        let mut v: Vec<(u32, u32)> = score.into_iter().collect();
        v.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.into_iter().take(limit).map(|(e, _)| e).collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefetchPlan {
    pub experts: Vec<u32>,
    pub allowed: bool,
}

/// Bounded lookahead planner combining caller prediction, causal transitions and pressure.
pub fn plan_prefetch(
    caller: &[u32],
    transitions: &TransitionTable,
    layer: u32,
    budget: usize,
    pressure_allows: bool,
) -> PrefetchPlan {
    if !pressure_allows || budget == 0 {
        return PrefetchPlan { experts: Vec::new(), allowed: false };
    }
    let mut out = transitions.predict(layer, budget.min(4));
    for &e in caller {
        if out.len() >= budget { break; }
        if !out.contains(&e) { out.push(e); }
    }
    out.truncate(budget);
    PrefetchPlan { experts: out, allowed: true }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_hits_evicts_and_counts_wasted_prefetch() {
        let mut c = ExpertCache::new(2);
        assert!(!c.access(0, 1));
        assert!(c.access(0, 1));
        assert!(c.prefetch(0, 2));
        c.pin(0, 1, true);
        assert!(!c.access(0, 3));
        assert_eq!(c.counters.evictions, 1);
        // pinned 1 survives; prefetched 2 is evicted when inserting 3
        assert!(c.contains(0, 1));
        assert!(!c.contains(0, 2));
        assert_eq!(c.counters.prefetch_wasted, 1);
    }
    #[test]
    fn zero_capacity_and_all_pinned_refuse_prefetch_without_counting() {
        let mut c = ExpertCache::new(0);
        assert!(!c.prefetch(0, 1));
        assert_eq!(c.counters.prefetch_queued, 0);
        let mut c2 = ExpertCache::new(1);
        assert!(!c2.access(0, 1));
        c2.pin(0, 1, true);
        assert!(!c2.prefetch(0, 2));
        assert_eq!(c2.counters.prefetch_queued, 0);
        assert_eq!(c2.counters.prefetch_wasted, 0);
    }
    #[test]
    fn transitions_predict_next_layer_and_pressure_blocks() {
        let mut t = TransitionTable::with_limit(16);
        t.observe(0, &[7]);
        t.observe(1, &[3, 9]);
        t.observe(0, &[7]);
        t.observe(1, &[9]);
        t.observe(0, &[7]);
        assert_eq!(t.predict(1, 2), vec![9, 3]);
        let p = plan_prefetch(&[4], &t, 1, 3, true);
        assert_eq!(p.experts[0], 9);
        assert_eq!(p.experts[1], 3);
        assert!(!plan_prefetch(&[4], &t, 1, 3, false).allowed);
    }
}


#[test]
fn same_expert_id_has_distinct_layer_transitions() {
    let mut t = TransitionTable::with_limit(10);
    t.observe(0, &[3]);
    t.observe(1, &[3]);
    t.observe(2, &[1]);
    t.observe(0, &[3]);
    assert_eq!(t.predict(1, 2), vec![3]);
    t.observe(1, &[3]);
    assert_eq!(t.predict(2, 2), vec![1]);
}

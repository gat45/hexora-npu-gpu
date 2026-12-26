//! Operation-graph scheduler: descriptors, dependency levels, batch grouping under a
//! byte budget, and a small compiled-graph cache. No DSP kernels are executed here.

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpKind {
    MatMul,
    MatMulId,
    Rope,
    Attention,
    GatedDeltaNet,
    Quantize,
    Copy,
    Softmax,
    Custom(u16),
}

impl OpKind {
    pub fn code(self) -> u64 {
        match self {
            OpKind::MatMul => 1,
            OpKind::MatMulId => 2,
            OpKind::Rope => 3,
            OpKind::Attention => 4,
            OpKind::GatedDeltaNet => 5,
            OpKind::Quantize => 6,
            OpKind::Copy => 7,
            OpKind::Softmax => 8,
            OpKind::Custom(v) => 0x1000 + v as u64,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OpDesc {
    pub id: u32,
    pub kind: OpKind,
    pub inputs: Vec<u32>,
    pub output_bytes: u64,
    pub estimated_us: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphBatch {
    pub ops: Vec<u32>,
    pub input_bytes: u64,
    pub estimated_us: u64,
}

/// Assigns each op a topological level (dependencies before dependants).
pub fn schedule(ops: &[OpDesc]) -> Vec<Vec<u32>> {
    let mut level: HashMap<u32, usize> = HashMap::new();
    for op in ops {
        let prev = op.inputs.iter().filter_map(|i| level.get(i).copied()).max();
        let l = prev.map_or(0, |p| p + 1);
        level.insert(op.id, l);
    }
    let max_l = level.values().copied().max().unwrap_or(0);
    let mut levels = vec![Vec::new(); max_l + 1];
    for op in ops {
        if let Some(&l) = level.get(&op.id) { levels[l].push(op.id); }
    }
    levels
}

/// Groups same-level ops into batches bounded by bytes and op count, preserving order.
/// Refuses impossible limits (zero) and ops individually larger than `max_bytes`.
pub fn group_batches(ops: &[OpDesc], max_bytes: u64, max_ops: usize) -> Vec<GraphBatch> {
    if max_bytes == 0 || max_ops == 0 { return Vec::new(); }
    let levels = schedule(ops);
    let by_id: HashMap<u32, &OpDesc> = ops.iter().map(|o| (o.id, o)).collect();
    let mut batches = Vec::new();
    for level in levels {
        let mut cur = GraphBatch { ops: Vec::new(), input_bytes: 0, estimated_us: 0 };
        for id in level {
            let Some(op) = by_id.get(&id) else { continue };
            let bytes = op.output_bytes;
            if bytes > max_bytes { continue; }
            if !cur.ops.is_empty() && (cur.input_bytes + bytes > max_bytes || cur.ops.len() >= max_ops) {
                batches.push(std::mem::replace(&mut cur, GraphBatch { ops: Vec::new(), input_bytes: 0, estimated_us: 0 }));
            }
            cur.ops.push(id);
            cur.input_bytes += bytes;
            cur.estimated_us += op.estimated_us.max(0.0).round() as u64;
        }
        if !cur.ops.is_empty() { batches.push(cur); }
    }
    batches
}

#[derive(Default)]
pub struct GraphCache {
    /// shape/pattern signature -> frozen batch list
    entries: HashMap<u64, Vec<GraphBatch>>,
}

impl GraphCache {
    pub fn signature(ops: &[OpDesc]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for op in ops {
            for b in [op.id as u64, op.kind.code(), op.output_bytes] {
                h ^= b;
                h = h.wrapping_mul(0x100000001b3);
            }
            for i in &op.inputs {
                h ^= *i as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    pub fn get_or_compile(&mut self, ops: &[OpDesc], max_bytes: u64, max_ops: usize) -> &[GraphBatch] {
        // The compiled plan depends on the budgets, not only on the op shapes.
        let mut sig = Self::signature(ops);
        for b in [max_bytes, max_ops as u64] {
            sig ^= b;
            sig = sig.wrapping_mul(0x100000001b3);
        }
        self.entries.entry(sig).or_insert_with(|| group_batches(ops, max_bytes, max_ops))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn op(id: u32, kind: OpKind, inputs: Vec<u32>, bytes: u64) -> OpDesc {
        OpDesc { id, kind, inputs, output_bytes: bytes, estimated_us: 10.0 }
    }
    #[test]
    fn dependencies_grouping_and_cache() {
        let ops = vec![
            op(1, OpKind::MatMul, vec![], 100),
            op(2, OpKind::MatMul, vec![], 100),
            op(3, OpKind::Attention, vec![1, 2], 200),
            op(4, OpKind::Softmax, vec![3], 50),
        ];
        let levels = schedule(&ops);
        assert_eq!(levels, vec![vec![1, 2], vec![3], vec![4]]);
        let batches = group_batches(&ops, 150, 8);
        // op 3 (200 bytes) exceeds the 150-byte budget: refused, never batched alone
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].ops, vec![1]);
        assert_eq!(batches[1].ops, vec![2]);
        assert_eq!(batches[2].ops, vec![4]);
        assert!(batches.iter().all(|b| !b.ops.contains(&3)));
        // zero limits refuse all work
        assert!(group_batches(&ops, 150, 0).is_empty());
        assert!(group_batches(&ops, 0, 8).is_empty());
        let mut gc = GraphCache::default();
        let n1 = gc.get_or_compile(&ops, 150, 8).len();
        let n2 = gc.get_or_compile(&ops, 150, 8).len();
        assert_eq!(n1, 3);
        assert_eq!(n2, 3);
        // same graph with a larger budget must give a distinct plan, not reuse the cached one
        let n3 = gc.get_or_compile(&ops, 1000, 8).len();
        assert_eq!(n3, 3);
        assert_eq!(gc.get_or_compile(&ops, 1000, 8)[0].ops, vec![1, 2]);
        assert_eq!(gc.get_or_compile(&ops, 150, 8)[0].ops, vec![1]);
    }
}

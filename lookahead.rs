//! Original Hexora implementation of expert look-ahead with residual correction.
//! Design inspired by the documented `predict_topk` mechanism observed in
//! MobiInfer 0.5.12 (see reverse/LOOKAHEAD_RESIDUAL.md): expert logits are
//! fused with a per-layer/slot residual score before selecting the top-k.
//! No source code was copied; this is a clean, deterministic Rust module.

/// Fuse `logits` with an optional residual vector:
/// `score[i] = logits[i] + alpha * residual[i]` (residual ignored when
/// `alpha <= 0` or the residual length/shape does not match).
/// Writes the top-k expert indices (descending score, lower index on ties)
/// into `out`, and fills unused entries with -1. Returns the number written.
pub fn topk_fused(
    logits: &[f32],
    residual: Option<&[f32]>,
    alpha: f32,
    k: usize,
    out: &mut Vec<i32>,
) -> usize {
    let n = logits.len();
    out.clear();
    if n == 0 || k == 0 {
        return 0;
    }
    let mut scores: Vec<(f32, u32)> = Vec::with_capacity(n);
    let use_res = alpha > 0.0 && residual.map(|r| r.len() == n).unwrap_or(false);
    for (i, &v) in logits.iter().enumerate() {
        let s = if use_res { v + alpha * residual.unwrap()[i] } else { v };
        scores.push((if s.is_finite() { s } else { f32::NEG_INFINITY }, i as u32));
    }
    scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let m = k.min(n);
    for &(_, i) in &scores[..m] {
        out.push(i as i32);
    }
    out.resize(k, -1);
    m
}

/// Residual score buffer indexed by (layer, slot) over `n_expert` experts.
/// The caller stores predicted scores (e.g. from the previous look-ahead
/// pass) and corrupts nothing when the residual is empty.
pub struct ResidualMomentum {
    n_layer: usize,
    n_slot: usize,
    n_expert: usize,
    pos_weight: [f32; 16],
    layer_coef: Vec<f32>,
    residual: Vec<f32>,
    valid: Vec<bool>,
}

impl ResidualMomentum {
    pub fn new(n_layer: usize, n_slot: usize, n_expert: usize) -> Self {
        let slots = n_slot.min(16);
        let mut pos_weight = [0.0f32; 16];
        for (i, w) in pos_weight.iter_mut().take(slots).enumerate() {
            *w = 1.0 / (1.0 + i as f32);
        }
        Self {
            n_layer,
            n_slot: slots,
            n_expert,
            pos_weight,
            layer_coef: vec![0.1f32; n_layer],
            residual: vec![0.0f32; n_layer * slots * n_expert],
            valid: vec![false; n_layer * slots],
        }
    }

    pub fn set_layer_coef(&mut self, layer: usize, coef: f32) {
        if layer < self.n_layer {
            self.layer_coef[layer] = if coef.is_finite() && coef > 0.0 { coef } else { 0.0 };
        }
    }

    pub fn set_pos_weight(&mut self, slot: usize, w: f32) {
        if slot < self.n_slot {
            self.pos_weight[slot] = if w.is_finite() && w > 0.0 { w } else { 0.0 };
        }
    }

    fn offset(&self, layer: usize, slot: usize) -> usize {
        (layer * self.n_slot + slot) * self.n_expert
    }

    /// Store a predicted score row as the residual for (layer, slot).
    pub fn store(&mut self, layer: usize, slot: usize, scores: &[f32]) {
        if layer >= self.n_layer || slot >= self.n_slot || scores.len() != self.n_expert {
            return;
        }
        let o = self.offset(layer, slot);
        self.residual[o..o + self.n_expert].copy_from_slice(scores);
        self.valid[layer * self.n_slot + slot] = true;
    }

    pub fn alpha(&self, layer: usize, slot: usize) -> f32 {
        if layer >= self.n_layer || slot >= self.n_slot {
            return 0.0;
        }
        self.layer_coef[layer] * self.pos_weight[slot]
    }

    /// Fused top-k for one routing row at (layer, slot).
    pub fn predict_topk(
        &self,
        layer: usize,
        slot: usize,
        logits: &[f32],
        k: usize,
        out: &mut Vec<i32>,
    ) -> usize {
        if layer >= self.n_layer || slot >= self.n_slot || logits.len() != self.n_expert {
            out.clear();
            out.resize(k, -1);
            return 0;
        }
        let idx = layer * self.n_slot + slot;
        let res = if self.valid[idx] {
            let o = self.offset(layer, slot);
            Some(&self.residual[o..o + self.n_expert])
        } else {
            None
        };
        topk_fused(logits, res, self.alpha(layer, slot), k, out)
    }
}

    /// Stateful predictor used by the engine: one residual slot per layer,
    /// updated with the observed router logits after each MoE block.
    pub struct Predictor {
        mom: ResidualMomentum,
        pending: Vec<Option<Vec<f32>>>,
        beta: Option<f32>,
    }

    impl Predictor {
        pub fn new(n_layer: usize, n_expert: usize) -> Self {
            let alpha = std::env::var("HEXORA_PREDICT_ALPHA")
                .ok().and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
                .unwrap_or(0.25);
            let mut mom = ResidualMomentum::new(n_layer, 1, n_expert);
            for l in 0..n_layer { mom.set_layer_coef(l, alpha); }
            mom.set_pos_weight(0, 1.0);
            let beta = std::env::var("HEXORA_RESIDUAL_BETA").ok()
                .and_then(|v| v.parse::<f32>().ok()).filter(|v| (0.0..1.0).contains(v));
            Self { mom, pending: vec![None; n_layer], beta }
        }

        /// Fused top-k expert ids for `layer` from look-ahead logits.
        pub fn predict(&mut self, layer: usize, logits: &[f32], k: usize) -> Vec<i32> {
            let mut out = Vec::new();
            self.mom.predict_topk(layer, 0, logits, k, &mut out);
            if self.beta.is_some() && layer < self.pending.len() {
                self.pending[layer] = Some(logits.to_vec());
            }
            out.into_iter().filter(|&i| i >= 0).collect()
        }

        /// Record the real router logits for this layer as next-step residual.
        pub fn observe(&mut self, layer: usize, logits: &[f32]) {
            if let Some(beta) = self.beta {
                let Some(Some(raw)) = self.pending.get_mut(layer).map(Option::take) else { return };
                if logits.len() != self.mom.n_expert || raw.len() != logits.len() { return; }
                let base = self.mom.offset(layer, 0);
                let mut error = Vec::with_capacity(logits.len());
                for (i, (&z, guess)) in logits.iter().zip(raw).enumerate() {
                    let delta = z - guess;
                    let v = if self.mom.valid[layer] {
                        beta * self.mom.residual[base+i] + (1.0-beta) * delta
                    } else { delta };
                    if !v.is_finite() { return; }
                    error.push(v);
                }
                self.mom.store(layer, 0, &error);
            } else {
                self.mom.store(layer, 0, logits);
            }
        }
    }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prediction_error_is_aligned_and_consumed_once() {
        let mut p = Predictor::new(2, 2);
        p.beta = Some(0.5);
        p.predict(1, &[1.,2.], 1);
        p.observe(1, &[3.,1.]);
        p.observe(1, &[9.,9.]);
        assert_eq!(p.mom.residual, [0.,0.,2.,-1.]);
        p.predict(1, &[1.,2.], 1);
        p.observe(1, &[1.,3.]);
        assert_eq!(p.mom.residual, [0.,0.,1.,0.]);
    }

    #[test]
    fn topk_fused_matches_plain_when_no_residual() {
        let logits = vec![0.1f32, 2.0, 1.5, -1.0];
        let mut a = Vec::new();
        let mut b = Vec::new();
        topk_fused(&logits, None, 0.0, 3, &mut a);
        topk_fused(&logits, Some(&[0.0; 4]), 0.0, 3, &mut b);
        assert_eq!(a, vec![1, 2, 0]);
        assert_eq!(a, b);
    }

    #[test]
    fn residual_can_promote_expert_and_fill_missing_slots() {
        let logits = vec![0.1f32, 2.0, 1.5, -1.0];
        let resid = vec![10.0f32, 0.0, 0.0, 0.0];
        let mut out = Vec::new();
        let n = topk_fused(&logits, Some(&resid), 0.5, 6, &mut out);
        assert_eq!(n, 4);
        assert_eq!(out, vec![0, 1, 2, 3, -1, -1]);
    }

    #[test]
    fn momentum_alpha_uses_layer_and_slot_weights() {
        let mut m = ResidualMomentum::new(2, 3, 4);
        m.set_layer_coef(0, 0.5);
        m.set_pos_weight(1, 0.5);
        m.store(0, 1, &[0.0, 8.0, 0.0, 0.0]);
        assert!((m.alpha(0, 1) - 0.25).abs() < 1e-6);
        let mut out = Vec::new();
        m.predict_topk(0, 1, &[1.0, 0.0, 0.9, 0.8], 2, &mut out);
        assert_eq!(out, vec![1, 0]);
    }


    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = ((*state >> 33) & 0x7fffffff) as f32 / 2147483648.0;
        x * 2.0 - 1.0
    }

    struct TraceReport { ahead: usize, useful: usize, issued: usize, hit8: usize, total: usize }

    fn simulate_trace(kind: u8) -> (TraceReport, TraceReport) {
        const E: usize = 64;
        const K: usize = 8;
        const KEEP: usize = 4;
        const T: usize = 32;
        let layers = 40usize;
        let mut base = vec![0.0f32; layers * E];
        for (i, v) in base.iter_mut().enumerate() { *v = ((i * 37 + 11) % 97) as f32 * 0.01; }
        let mut pred = Predictor::new(layers, E);
        let mut state = 0x1234_5678u64 ^ (kind as u64 + 1) * 0x9e37;
        // Bank layout with partial residency: first KEEP routes pinned per
        // layer, the remaining routes overflow and change every token.
        let mut cache = vec![vec![-1i32; KEEP]; layers];
        let mut out_plain = TraceReport { ahead: 0, useful: 0, issued: 0, hit8: 0, total: 0 };
        let mut out_res = TraceReport { ahead: 0, useful: 0, issued: 0, hit8: 0, total: 0 };
        let mut pred_plain = Predictor::new(layers, E);
        for l in 0..layers { pred_plain.mom.set_layer_coef(l, 0.0); }
        for t in 0..T {
            for l in 0..layers {
                let mut actual = vec![0.0f32; E];
                let mut plogits = vec![0.0f32; E];
                let shift = (t * 2) % E;
                for e in 0..E {
                    let rank = match kind {
                        0 => e % E,                 // stable experts
                        1 => (e + E - shift) % E,   // rotating, predictable
                        _ => e % E,                 // misleading below
                    };
                    let truth = base[l * E + e] + if rank < K { 0.8 } else { 0.0 };
                    // Persistent per-(layer, expert) systematic bias: residual
                    // correction removes it across tokens.
                    let bias = (((l * 13 + e * 7) % 11) as f32 - 5.0) * 0.05;
                    let n1 = lcg(&mut state) * 0.05;
                    let n2 = lcg(&mut state) * 0.30;
                    actual[e] = truth + n1;
                    plogits[e] = if kind == 2 {
                        lcg(&mut state) * 0.6
                    } else if kind == 1 {
                        // lookahead on a lagged hidden state: previous pattern
                        let prev_rank = (e + E - (((t as i32 - 1).max(0) as usize) * 2) % E) % E;
                        base[l * E + e] + if t > 0 && prev_rank < K { 0.8 } else { 0.0 } + bias + n2 * 0.2
                    } else {
                        truth + bias + n2 * 0.2
                    };
                }
                let actual_top = {
                    let mut o = Vec::new();
                    topk_fused(&actual, None, 0.0, K, &mut o);
                    o
                };
                let misses: Vec<i32> = actual_top.iter().copied()
                    .filter(|id| !cache[l].contains(id)).collect();
                // PR #6: only the overflow routes of the previous token are
                // replayed (the pinned prefix stays resident).
                let ahead_plain: Vec<i32> = actual_top[KEEP..].to_vec();
                for id in &ahead_plain {
                    if misses.contains(id) { out_plain.useful += 1; }
                }
                out_plain.issued += ahead_plain.len();
                // New: lookahead top-k fused with residual momentum.
                let p = pred.predict(l, &plogits, K);
                let p_plain = pred_plain.predict(l, &plogits, K);
                for id in &p_plain { if misses.contains(id as &i32) { out_plain.ahead += 1; } }
                for id in &p { if misses.contains(id as &i32) { out_res.useful += 1; } }
                out_res.issued += p.len();
                if t > 0 {
                    let s1: std::collections::HashSet<i32> = p_plain.iter().copied().collect();
                    let s2: std::collections::HashSet<i32> = p.iter().copied().collect();
                    let s3: std::collections::HashSet<i32> = actual_top.iter().copied().collect();
                    out_plain.hit8 += s1.intersection(&s3).count();
                    out_res.hit8 += s2.intersection(&s3).count();
                    out_plain.total += K;
                    out_res.total += K;
                }
                pred.observe(l, &actual);
                pred_plain.observe(l, &actual);
                cache[l] = actual_top[..KEEP].to_vec();
            }
        }
        (out_plain, out_res)
    }

    #[test]
    fn trace_report() {
        if std::env::var("HEXORA_TRACE_REPORT").ok().as_deref() != Some("1") { return; }
        for (kind, name) in [(0u8, "stable"), (1, "rotating"), (2, "misleading")] {
            let (plain, res) = simulate_trace(kind);
            let pct = |a: usize, b: usize| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
            let ov = |r: &TraceReport| if r.total == 0 { 0.0 } else { 100.0 * r.hit8 as f64 / r.total as f64 };
            println!("TRACE {name} pr6_ahead={}/{} ({:.1}%) predict_top8={}/{} ({:.1}%) residual_hit8={:.2}% plain_hit8={:.2}%",
                plain.useful, plain.issued, pct(plain.useful, plain.issued),
                res.useful, res.issued, pct(res.useful, res.issued), ov(&res), ov(&plain));
        }
    }
}


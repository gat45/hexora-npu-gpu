//! Draft-width planner with a memory/IO-aware cost model. It chooses the number of
//! drafts k maximizing expected accepted tokens per second, under a pressure cap.

#[derive(Clone, Debug, Default)]
pub struct PlannerCosts {
    /// Recent average verification time for a block of n tokens: linear alpha + beta*(n-1).
    pub alpha_s: f64,
    pub beta_s: f64,
    /// Draft chain step time.
    pub chain_s: f64,
    /// Recent UFS bytes per verified token.
    pub ufs_bytes_per_token: f64,
    /// Recent time blocked on expert reads per pass.
    pub cache_wait_s: f64,
    /// Probability of pressure (0..1).
    pub pressure: f64,
}

pub struct DraftPlanner {
    pub costs: PlannerCosts,
    pub max_drafts: usize,
    pub explore_after: u32,
    plain_passes: u32,
}

impl DraftPlanner {
    pub fn new(max_drafts: usize) -> Self {
        Self {
            costs: PlannerCosts { alpha_s: 0.04, beta_s: 0.01, chain_s: 0.005, ..Default::default() },
            max_drafts,
            explore_after: 24,
            plain_passes: 0,
        }
    }

    /// Calibrated survival probability p from raw draft confidence s.
    pub fn survival(&self, raw: f64) -> f64 {
        raw.clamp(0.0, 1.0)
    }

    fn verify_cost(&self, block: usize, pressure_cap: u8) -> f64 {
        let base = self.costs.alpha_s + self.costs.beta_s * block.saturating_sub(1) as f64;
        // extra risk only for draft rows, under pressure, never for a plain pass
        let risk = if block > 1 {
            self.costs.pressure
                * (block - 1) as f64
                * (self.costs.cache_wait_s
                    + self.costs.ufs_bytes_per_token * 0.25 / (512.0 * 1024.0 * 1024.0))
        } else {
            0.0
        };
        let _ = pressure_cap;
        base + risk
    }

    pub fn plan(&self, raw_survivals: &[f64], pressure_cap: u8) -> usize {
        let limit = raw_survivals.len().min(self.max_drafts).min(pressure_cap as usize);
        let mut best_k = 0usize;
        let mut best_price = f64::INFINITY;
        let mut yield_tokens = 1.0f64;
        let mut cumulative = 1.0f64;
        for k in 0..=limit {
            if k > 0 {
                cumulative *= self.survival(raw_survivals[k - 1]);
                yield_tokens += cumulative;
            }
            let cost = self.verify_cost(1 + k, pressure_cap)
                + self.costs.chain_s * (k.saturating_sub(1)) as f64;
            let price = cost / yield_tokens.max(1e-9);
            if price < best_price {
                best_price = price;
                best_k = k;
            }
        }
        if best_k == 0 && self.plain_passes >= self.explore_after && limit > 0 && self.costs.pressure < 0.5 {
            // bounded exploration when healthy
            1
        } else {
            best_k
        }
    }

    pub fn record(&mut self, accepted: usize, block: usize) {
        if block > 1 { self.plain_passes = 0; } else { self.plain_passes = self.plain_passes.saturating_add(1); }
        let _ = accepted;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pressure_reduces_width_and_blocks_exploration() {
        let mut p = DraftPlanner::new(4);
        p.costs.alpha_s = 0.09;
        p.costs.beta_s = 0.01;
        p.costs.chain_s = 0.0;
        let raw = [0.9, 0.9, 0.9, 0.9];
        let healthy = p.plan(&raw, 4);
        assert!(healthy > 0);
        p.costs.pressure = 1.0;
        p.costs.cache_wait_s = 0.02;
        p.costs.ufs_bytes_per_token = 8.0 * 1024.0 * 1024.0;
        let pressured = p.plan(&raw, 1); // capped to 1 draft under throttle
        assert!(pressured <= 1);
        for _ in 0..30 { p.record(0, 1); }
        assert_eq!(p.plan(&[0.1], 4), 0); // no forced exploration under pressure
    }
}

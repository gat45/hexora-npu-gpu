//! Memory-pressure controller with hysteresis. It consumes OS telemetry and produces a
//! bounded policy decision before an allocation, prefetch or speculative-width increase.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PressureLevel {
    Normal,
    Throttle,
    Critical,
}

#[derive(Clone, Copy, Debug)]
pub struct PressureSample {
    pub available_bytes: u64,
    pub swap_bytes: u64,
    pub rss_bytes: u64,
    pub now_ms: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct PressureConfig {
    pub low_water_bytes: u64,
    pub high_water_bytes: u64,
    pub reserve_bytes: u64,
    pub swap_jump_bytes: u64,
    pub cooldown_ms: u64,
    pub max_speculative_drafts: u8,
}

impl Default for PressureConfig {
    fn default() -> Self {
        Self {
            low_water_bytes: 1 << 30,
            high_water_bytes: 1536 << 20,
            reserve_bytes: 512 << 20,
            swap_jump_bytes: 32 << 20,
            cooldown_ms: 500,
            max_speculative_drafts: 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PressureDecision {
    pub level: PressureLevel,
    pub allow_prefetch: bool,
    pub allow_elastic_grow: bool,
    /// Additional cache slots that may be released; 0 means hold steady.
    pub release_steps: u32,
    pub max_speculative_drafts: u8,
}

pub struct PressureController {
    cfg: PressureConfig,
    level: PressureLevel,
    previous_swap: Option<u64>,
    last_change_ms: u64,
}

impl PressureController {
    pub fn new(cfg: PressureConfig) -> Self {
        Self { cfg, level: PressureLevel::Normal, previous_swap: None, last_change_ms: 0 }
    }

    pub fn level(&self) -> PressureLevel {
        self.level
    }

    pub fn update(&mut self, sample: PressureSample) -> PressureDecision {
        let swap_jump = self
            .previous_swap
            .is_some_and(|prev| sample.swap_bytes.saturating_sub(prev) >= self.cfg.swap_jump_bytes);
        self.previous_swap = Some(sample.swap_bytes);

        let target = if sample.available_bytes <= self.cfg.reserve_bytes || swap_jump {
            PressureLevel::Critical
        } else if sample.available_bytes <= self.cfg.low_water_bytes {
            PressureLevel::Throttle
        } else if sample.available_bytes >= self.cfg.high_water_bytes && self.level != PressureLevel::Normal {
            // hysteresis: return to normal only above high water
            PressureLevel::Normal
        } else {
            self.level
        };

        if target != self.level {
            if sample.now_ms.saturating_sub(self.last_change_ms) < self.cfg.cooldown_ms
                && target != PressureLevel::Critical
            {
                // avoid flapping on transient readings
            } else {
                self.level = target;
                self.last_change_ms = sample.now_ms;
            }
        }

        let (allow_prefetch, allow_elastic_grow, release_steps, max_drafts) = match self.level {
            PressureLevel::Normal => (true, true, 0, self.cfg.max_speculative_drafts),
            PressureLevel::Throttle => (true, false, 1, 2.min(self.cfg.max_speculative_drafts)),
            PressureLevel::Critical => (false, false, 4, 0),
        };
        PressureDecision {
            level: self.level,
            allow_prefetch,
            allow_elastic_grow,
            release_steps,
            max_speculative_drafts: max_drafts,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hysteresis_and_critical_with_swap_jump() {
        let mut c = PressureController::new(PressureConfig::default());
        let mk = |avail, swap, t| PressureSample { available_bytes: avail, swap_bytes: swap, rss_bytes: 0, now_ms: t };
        assert_eq!(c.update(mk(4 << 30, 0, 0)).level, PressureLevel::Normal);
        let d = c.update(mk(1 << 30, 0, 1000));
        assert_eq!(d.level, PressureLevel::Throttle);
        assert!(!d.allow_elastic_grow);
        assert_eq!(d.release_steps, 1);
        // above low water but below high water stays throttled
        assert_eq!(c.update(mk(1280 << 20, 0, 2000)).level, PressureLevel::Throttle);
        // above high water returns to normal after cooldown
        assert_eq!(c.update(mk(2 << 30, 0, 3000)).level, PressureLevel::Normal);
        // swap jump forces critical even with free memory
        let d = c.update(mk(4 << 30, 32 << 20, 4000));
        assert_eq!(d.level, PressureLevel::Critical);
        assert!(!d.allow_prefetch);
        assert_eq!(d.max_speculative_drafts, 0);
        assert_eq!(d.release_steps, 4);
    }
}

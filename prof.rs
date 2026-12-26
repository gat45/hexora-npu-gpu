use std::sync::atomic::{AtomicU64, Ordering};

pub static SSM_PROJ: AtomicU64 = AtomicU64::new(0);
pub static SSM_CONV: AtomicU64 = AtomicU64::new(0);
pub static SSM_DELTA: AtomicU64 = AtomicU64::new(0);
pub static SSM_OUT: AtomicU64 = AtomicU64::new(0);
pub static MOE_ROUTER: AtomicU64 = AtomicU64::new(0);
pub static MOE_TOPK: AtomicU64 = AtomicU64::new(0);
pub static MOE_GROUP: AtomicU64 = AtomicU64::new(0);
pub static MOE_SHARED: AtomicU64 = AtomicU64::new(0);
pub static MOE_REST: AtomicU64 = AtomicU64::new(0);
pub static ATTN_PROJ: AtomicU64 = AtomicU64::new(0);
pub static ATTN_CORE: AtomicU64 = AtomicU64::new(0);
pub static ATTN_OUT: AtomicU64 = AtomicU64::new(0);

pub fn add(c: &AtomicU64, t: std::time::Instant) { c.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed); }
pub fn take(c: &AtomicU64) -> u64 { c.swap(0, Ordering::Relaxed) }
pub static HC_NORM: AtomicU64 = AtomicU64::new(0);
pub static HC_INJ: AtomicU64 = AtomicU64::new(0);
pub static HC_DOWN: AtomicU64 = AtomicU64::new(0);
pub static HC_ACT: AtomicU64 = AtomicU64::new(0);
pub static HC_UP: AtomicU64 = AtomicU64::new(0);
pub static HC_COMB: AtomicU64 = AtomicU64::new(0);
pub static HC_COMBINE: AtomicU64 = AtomicU64::new(0);
pub static EMB: AtomicU64 = AtomicU64::new(0);
pub static PLE: AtomicU64 = AtomicU64::new(0);
pub static HEAD: AtomicU64 = AtomicU64::new(0);
pub static PRED: AtomicU64 = AtomicU64::new(0);

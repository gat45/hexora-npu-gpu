//! Device self-test: exercises the clean-room control plane without a backend.
//! Run on a phone with `adb shell /data/local/tmp/moteur-selftest`.

use moteur::cache::{plan_prefetch, TransitionTable};
use moteur::graph::{group_batches, schedule};
use moteur::*;

fn main() {
    let mut checks = 0usize;

    // 1. Identity is stable and keyed on backend/quant/context.
    let mut d = EngineDescriptor {
        model_id: "qwen4-35b-a3b".into(),
        architecture: "qwen4exp".into(),
        quantization: "q4_0".into(),
        backend: Backend::Htp,
        context_tokens: 8192,
    };
    let k0 = d.identity_key();
    d.context_tokens = 4096;
    assert_ne!(k0, d.identity_key());
    d.context_tokens = 8192;
    assert_eq!(k0, d.identity_key());
    checks += 1;

    // 2. Pressure: hysteresis, thresholds, swap-jump critical.
    let mut pc = PressureController::new(PressureConfig::default());
    let s = |avail: u64, swap: u64, t: u64| PressureSample {
        available_bytes: avail,
        swap_bytes: swap,
        rss_bytes: 0,
        now_ms: t,
    };
    assert_eq!(pc.update(s(4 << 30, 0, 0)).level, PressureLevel::Normal);
    let dec = pc.update(s(1 << 30, 0, 1000));
    assert_eq!(dec.level, PressureLevel::Throttle);
    assert!(!dec.allow_elastic_grow && dec.release_steps == 1);
    assert_eq!(pc.update(s(1280 << 20, 0, 2000)).level, PressureLevel::Throttle);
    assert_eq!(pc.update(s(2 << 30, 0, 3000)).level, PressureLevel::Normal);
    let dec = pc.update(s(4 << 30, 32 << 20, 4000));
    assert_eq!(dec.level, PressureLevel::Critical);
    assert!(!dec.allow_prefetch && dec.max_speculative_drafts == 0 && dec.release_steps == 4);
    checks += 1;

    // 3. Expert cache: residency, pinning, prefetch accounting.
    let mut ec = ExpertCache::new(2);
    assert!(!ec.access(0, 1));
    assert!(ec.access(0, 1));
    assert!(ec.prefetch(0, 2));
    ec.pin(0, 1, true);
    assert!(!ec.access(0, 3));
    assert!(ec.contains(0, 1) && !ec.contains(0, 2));
    assert_eq!(ec.counters.evictions, 1);
    assert_eq!(ec.counters.prefetch_wasted, 1);
    checks += 1;

    // 4. Causal transitions predict next layer; pressure gates lookahead.
    let mut tt = TransitionTable::with_limit(16);
    for _ in 0..2 {
        tt.observe(0, &[7]);
        tt.observe(1, &[3, 9]);
    }
    tt.observe(0, &[7]);
    assert_eq!(tt.predict(1, 2), vec![3, 9]);
    let plan = plan_prefetch(&[4], &tt, 1, 3, true);
    assert!(plan.allowed && plan.experts.len() <= 3);
    assert!(!plan_prefetch(&[4], &tt, 1, 3, false).allowed);
    checks += 1;

    // 5. Draft planner shrinks under pressure and does not explore while pressured.
    let mut dp = DraftPlanner::new(4);
    dp.costs.alpha_s = 0.09;
    dp.costs.beta_s = 0.01;
    dp.costs.chain_s = 0.0;
    let raw = [0.9, 0.9, 0.9, 0.9];
    assert!(dp.plan(&raw, 4) > 0);
    dp.costs.pressure = 1.0;
    dp.costs.cache_wait_s = 0.02;
    dp.costs.ufs_bytes_per_token = 8.0 * 1024.0 * 1024.0;
    assert!(dp.plan(&raw, 1) <= 1);
    for _ in 0..30 {
        dp.record(0, 1);
    }
    assert_eq!(dp.plan(&[0.1], 4), 0);
    checks += 1;

    // 6. Graph scheduler: levels, byte-bounded batches, cached compile.
    let op = |id: u32, kind: OpKind, inputs: Vec<u32>, bytes: u64| OpDesc {
        id,
        kind,
        inputs,
        output_bytes: bytes,
        estimated_us: 10.0,
    };
    let ops = vec![
        op(1, OpKind::MatMul, vec![], 100),
        op(2, OpKind::MatMulId, vec![], 100),
        op(3, OpKind::Attention, vec![1, 2], 200),
        op(4, OpKind::Softmax, vec![3], 50),
    ];
    assert_eq!(schedule(&ops), vec![vec![1, 2], vec![3], vec![4]]);
    let batches = group_batches(&ops, 150, 8);
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].ops, vec![1]);
    assert_eq!(batches[1].ops, vec![2]);
    assert!(batches.iter().all(|b| !b.ops.contains(&4)));
    let mut gc = GraphCache::default();
    assert_eq!(gc.get_or_compile(&ops, 150, 8).len(), 2);
    assert_eq!(gc.get_or_compile(&ops, 150, 8).len(), 2);
    // Budget change must invalidate: wider budget batches the two matmuls.
    assert_eq!(gc.get_or_compile(&ops, 250, 8)[0].ops, vec![1, 2]);
    assert_eq!(gc.get_or_compile(&ops, 150, 8)[0].ops, vec![1]);
    // max_ops change and op kind / output-bytes changes must also miss cache.
    assert_ne!(gc.get_or_compile(&ops, 250, 1)[0].ops, vec![1, 2]);
    let mut changed = ops.clone();
    changed[0].kind = OpKind::MatMulId;
    assert_ne!(GraphCache::signature(&changed), GraphCache::signature(&ops));
    let mut bytes_changed = ops.clone();
    bytes_changed[0].output_bytes = 101;
    assert_ne!(GraphCache::signature(&bytes_changed), GraphCache::signature(&ops));
    let plan = gc.get_or_compile(&changed, 150, 8);
    assert_eq!(plan.len(), group_batches(&changed, 150, 8).len());
    checks += 1;

    // 7. Control plane without backend reports BackendNotAttached cleanly.
    let mut cp = ControlPlane::new(d, PressureController::new(PressureConfig::default()));
    let mut got = 0usize;
    let r = cp.generate(
        Request { prompt: "bonjour".into(), config: GenerationConfig::default() },
        &mut |_| got += 1,
    );
    assert_eq!(r, Err(EngineError::BackendNotAttached));
    assert_eq!(got, 0);
    checks += 1;

    println!("MOTEUR_SELFTEST_OK checks={checks}");
}

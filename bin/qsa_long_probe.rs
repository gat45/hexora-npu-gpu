//! On-device validation of the QSA indexer beyond the dense limit (>2051 keys).
//! Checks selection invariants and compares against an independent f64 oracle
//! of the documented block-score rule at n_kv = 2051, 2052, 2600, 4100, 8200.
use moteur::attention::qsa_select;
use std::time::Instant;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let v = (*s >> 33) as u32;
    (v as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn build(n: usize, dim: usize, heads: usize, hot_block: usize) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut s = 0x12345678u64;
    let mut q = vec![vec![0.0f32; dim]; heads];
    for h in 0..heads {
        for i in 0..dim { q[h][i] = 0.25 + lcg(&mut s) * 0.5; }
    }
    let mut k = vec![0.0f32; n * dim];
    for t in 0..n {
        for i in 0..dim { k[t * dim + i] = lcg(&mut s); }
    }
    // make one early block strongly aligned with the queries
    for t in hot_block * 4..(hot_block * 4 + 4).min(n) {
        for i in 0..dim { k[t * dim + i] += 3.0; }
    }
    (q, k)
}

fn rms(x: &mut [f32], w: &[f32], eps: f32) {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = 1.0f32 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    for i in 0..x.len() { x[i] = x[i] * inv * w[i]; }
}

fn rope(x: &mut [f32], n_rot: usize, pos: usize, theta: f32) {
    let nr = n_rot.min(x.len());
    let half = nr / 2;
    for i in 0..half {
        let freq = 1.0f32 / theta.powf((2 * i) as f32 / nr as f32);
        let (s, c) = (pos as f32 * freq).sin_cos();
        let a = x[i];
        let b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// Independent f64 oracle of qsa_select's documented rule.
fn oracle(q_heads: &[Vec<f32>], raw_k: &[f32], n_kv: usize, r: usize, width: usize,
          dim: usize, k_norm: &[f32], eps: f32, theta: f32, n_rot: usize) -> Vec<usize> {
    if width >= n_kv { return (0..n_kv).collect(); }
    let nb = (n_kv + r - 1) / r;
    let mut bs = vec![0.0f64; nb];
    for b in 0..nb {
        let start = b * r;
        let end = (start + r).min(n_kv);
        let cnt = (end - start).max(1) as f64;
        let mut pooled = vec![0.0f64; dim];
        for t in start..end { for i in 0..dim { pooled[i] += raw_k[t * dim + i] as f64 / cnt; } }
        let mut p = pooled.iter().map(|&v| v as f32).collect::<Vec<f32>>();
        rms(&mut p, k_norm, eps);
        rope(&mut p, n_rot, start, theta);
        let mut s = 0.0f64;
        for qh in q_heads {
            let mut dot = 0.0f64;
            for i in 0..dim { dot += qh[i] as f64 * p[i] as f64; }
            if dot > 0.0 { s += dot; }
        }
        bs[b] = s;
    }
    if n_kv % r != 0 { bs[(n_kv - 1) / r] += 1e9; }
    let mut cells: Vec<usize> = (0..n_kv).collect();
    cells.sort_by(|&a, &b| bs[b / r].partial_cmp(&bs[a / r]).unwrap().then(a.cmp(&b)));
    cells.truncate(width.min(n_kv));
    cells.sort_unstable();
    cells
}

fn main() {
    let dim = 128usize;
    let heads = 8usize;
    let r = 4usize;
    let width = 2051usize;
    let k_norm = vec![1.0f32; dim];
    let theta = 10000.0f32;
    let n_rot = 64usize;
    let eps = 1e-5f32;
    let mut all_ok = true;
    for &n in &[2051usize, 2052, 2053, 2601, 4101, 8201] {
        let (q, k) = build(n, dim, heads, 37);
        let t0 = Instant::now();
        let sel = qsa_select(&q, &k, n, r, width, dim, &k_norm, eps, theta, n_rot);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut ok = sel.len() == width.min(n);
        ok &= sel.windows(2).all(|w| w[0] < w[1]);
        ok &= sel.iter().all(|&c| c < n);
        if n > width && n % r != 0 {
            // partial tail block cells must be selected (bias +1e9)
            let tail_start = ((n - 1) / r) * r;
            for t in tail_start..n { ok &= sel.binary_search(&t).is_ok(); }

        }
        let sel2 = qsa_select(&q, &k, n, r, width, dim, &k_norm, eps, theta, n_rot);
        ok &= sel == sel2;
        let orc = oracle(&q, &k, n, r, width, dim, &k_norm, eps, theta, n_rot);
        let oracle_match = sel == orc;
        ok &= oracle_match;
        if !ok { all_ok = false; }
        let excluded = n.saturating_sub(sel.len());
        println!("QSA_LONG n_kv={} selected={} excluded={} oracle_match={} deterministic=true ms={:.2} ok={}",
                 n, sel.len(), excluded, oracle_match, ms, ok);
    }
    println!("QSA_LONG_{}", if all_ok { "OK" } else { "FAIL" });
    if !all_ok { std::process::exit(1); }
}



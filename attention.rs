//! qwen4exp full-attention layers (every 4th layer: 3, 7, ..., 39).
//! Gated GQA with RMSNorm on q/k per head, partial RoPE (n_rot=64), Sigmoid
//! output gate from the second half of attn_q. For context <= indexer top_k
//! (2048) the QSA indexer selects every causal key, so dense causal attention
//! is equivalent; longer contexts need the indexer (next step).

use crate::qweights::WeightStore;
use crate::qwen4::Qwen4Config;
use std::sync::atomic::{AtomicU64, Ordering};

static ATTN_INIT_MASK: AtomicU64 = AtomicU64::new(0);

/// Reset DSP-side attention KV caches (called by Model::reset).
pub fn attn_reset() -> bool {
    ATTN_INIT_MASK.store(0, Ordering::Relaxed);
    if crate::npu::requested() { crate::npu::attn_reset() } else { true }
}

fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

#[derive(Clone)]
pub struct AttnState {
    pub k: Vec<Vec<f32>>, // [kv_head][pos * head_dim]
    pub v: Vec<Vec<f32>>,
    /// raw indexer keys [pos * idx_dim] for QSA block selection
    pub idx_k: Vec<f32>,
    pub idx_dim: usize,
    pub len: usize,
    pub cap: usize,
}

impl AttnState {
    pub fn new(cfg: &Qwen4Config, cap: usize) -> Self {
        let cap = cap.max(1);
        let k = (0..cfg.n_head_kv).map(|_| vec![0.0f32; cap * cfg.key_length]).collect();
        let v = (0..cfg.n_head_kv).map(|_| vec![0.0f32; cap * cfg.value_length]).collect();
        let idx_dim = cfg.indexer_key_length;
        Self { k, v, idx_k: vec![0.0f32; cap * idx_dim], idx_dim, len: 0, cap }
    }
}

/// QSA indexer cell selection (decode/batch<dense limit equivalent):
/// pools raw indexer keys over blocks of `r`, RMS-norms + partial-ROPEs pooled keys,
/// scores blocks by sum over query heads of relu(q_head . pooled_k_block),
/// adds +1e9 bias to the partial current block, then selects `width` cells
/// (cell score = its block score, ties prefer lower cell index).
#[allow(clippy::too_many_arguments)]
pub fn qsa_select(
    q_heads: &[Vec<f32>],
    raw_k: &[f32],
    n_kv: usize,
    r: usize,
    width: usize,
    dim: usize,
    k_norm: &[f32],
    eps: f32,
    theta: f32,
    n_rot: usize,
) -> Vec<usize> {
    if width >= n_kv {
        return (0..n_kv).collect();
    }
    let r = r.max(1);
    let n_blocks = n_kv.div_ceil(r);
    let mut block_score = vec![0.0f32; n_blocks];
    let mut pooled = vec![0.0f32; dim];
    for b in 0..n_blocks {
        let start = b * r;
        let end = (start + r).min(n_kv);
        let cnt = (end - start).max(1) as f32;
        for i in 0..dim { pooled[i] = 0.0; }
        for t in start..end {
            let k = &raw_k[t * dim..(t + 1) * dim];
            for i in 0..dim { pooled[i] += k[i]; }
        }
        for v in pooled.iter_mut() { *v /= cnt; }
        rms_norm_w(&mut pooled, k_norm, eps);
        // block position bias base = b*r
        rope_partial(&mut pooled, n_rot, start, theta);
        let mut s = 0.0f32;
        for qh in q_heads {
            let mut dot = 0.0f64;
            for i in 0..dim { dot += qh[i] as f64 * pooled[i] as f64; }
            let rel = (dot as f32).max(0.0);
            s += rel;
        }
        block_score[b] = s;
    }
    let tail_block = (n_kv - 1) / r; // partial current block
    if n_kv % r != 0 {
        block_score[tail_block] += 1e9;
    }
    // cell candidates: score = block_score[c/r], ties lower index first
    let mut cells: Vec<usize> = (0..n_kv).collect();
    cells.sort_by(|&a, &b| {
        let sa = block_score[a / r];
        let sb = block_score[b / r];
        sb.total_cmp(&sa).then(a.cmp(&b))
    });
    cells.truncate(width.min(n_kv));
    cells.sort_unstable();
    cells
}

fn rms_norm_w(x: &mut [f32], w: &[f32], eps: f32) {
    let mut ss = 0.0f64;
    for &v in x.iter() { ss += (v as f64) * (v as f64); }
    let inv = 1.0f32 / ((ss / x.len().max(1) as f64) as f32 + eps).sqrt();
    for i in 0..x.len() { x[i] = x[i] * inv * w.get(i).copied().unwrap_or(1.0); }
}

fn rope_partial(x: &mut [f32], n_rot: usize, pos: usize, theta: f32) {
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

fn softmax(v: &mut [f32]) {
    let mut mx = f32::NEG_INFINITY;
    for &x in v.iter() { if x > mx { mx = x; } }
    let mut sum = 0.0f32;
    for x in v.iter_mut() { *x = (*x - mx).exp(); sum += *x; }
    let inv = 1.0 / sum.max(1e-30);
    for x in v.iter_mut() { *x *= inv; }
}

/// One token through a qwen4exp full-attention layer.
pub fn attn_step(
    ws: &WeightStore,
    cfg: &Qwen4Config,
    layer: usize,
    st: &mut AttnState,
    xn: &[f32],
    pos: usize,
) -> Result<Vec<f32>, String> {
    let e = cfg.n_embd;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.key_length;
    let vd = cfg.value_length;
    if xn.len() != e { return Err(format!("attn input {} != {e}", xn.len())); }
    if st.len >= st.cap { return Err("attention KV cache full".into()); }
    if pos != st.len { return Err(format!("attn pos {pos} != cache len {}", st.len)); }
    let p = format!("blk.{layer}");
    // Opt-in exact full-attention layer on DSP: projections [q, k, v] +
    // norm/rope + KV cache (DSP heap) + dense causal attention + gate +
    // attn_output in ONE op (op=7). Dense range only (tlen <= indexer limit).
    if crate::npu::env_flag("HEXORA_ATTN_EXACT", false) && crate::npu::available() {
        let ratio = cfg.compress_ratios.get(layer).copied().unwrap_or(0) as usize;
        let dense_limit = cfg.indexer_top_k + ratio.max(1) - 1;
        let tlen = st.len + 1;
        if !(ratio <= 1 || tlen <= dense_limit) {
            return Err("HEXORA_ATTN_EXACT: contexte au-dela de l'indexeur (dense only)".into());
        }
        let bit = 1u64 << layer;
        if ATTN_INIT_MASK.load(Ordering::Relaxed) & bit == 0 {
            let qn = ws.tensor_f32(&format!("{p}.attn_q_norm.weight"))?;
            let kn = ws.tensor_f32(&format!("{p}.attn_k_norm.weight"))?;
            if qn.len() == hd && kn.len() == hd
                && crate::npu::attn_init(layer, nh, nkv, hd, vd, st.cap, &qn, &kn) {
                ATTN_INIT_MASK.fetch_or(bit, Ordering::Relaxed);
            }
        }
        if ATTN_INIT_MASK.load(Ordering::Relaxed) & bit != 0 {
            let hq = ws.dense_handle(&format!("{p}.attn_q.weight"));
            let hk = ws.dense_handle(&format!("{p}.attn_k.weight"));
            let hv = ws.dense_handle(&format!("{p}.attn_v.weight"));
            let ho = ws.dense_handle(&format!("{p}.attn_output.weight"));
            match (hq, hk, hv, ho) {
                (Some(hq), Some(hk), Some(hv), Some(ho)) => {
                    let nr = cfg.n_rot.min(hd);
                    let half = nr / 2;
                    let mut cosv = vec![0.0f32; half];
                    let mut sinv = vec![0.0f32; half];
                    for i in 0..half {
                        let freq = 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / nr as f32);
                        let (s, c) = (pos as f32 * freq).sin_cos();
                        sinv[i] = s;
                        cosv[i] = c;
                    }
                    let mut out = vec![0.0f32; e];
                    let tf = std::time::Instant::now();
                    let ok = crate::npu::attn_step_fused(layer, xn, nh, nkv, hd, vd, pos,
                        &cosv, &sinv, nr, cfg.rms_eps, hq, hk, hv, ho, &mut out);
                    crate::prof::add(&crate::prof::ATTN_CORE, tf);
                    if ok {
                        st.len = tlen;
                        return Ok(out);
                    }
                    return Err("HEXORA_ATTN_EXACT: DSP fused step failed".into());
                }
                _ => return Err("HEXORA_ATTN_EXACT: handles denses indisponibles".into()),
            }
        }
    }
    // 0. QSA indexer raw key (computed from the same block input as q/k/v)
    if st.idx_dim != cfg.indexer_key_length { return Err("indexer dim mismatch".into()); }
    let _tj = std::time::Instant::now();
    let [idx_k_raw, qfull, kraw, vraw] = ws.projections([
        format!("{p}.indexer.k_proj.weight"),
        format!("{p}.attn_q.weight"),
        format!("{p}.attn_k.weight"),
        format!("{p}.attn_v.weight"),
    ],xn)?;
    crate::prof::add(&crate::prof::ATTN_PROJ, _tj);
    let _tc = std::time::Instant::now();
    if idx_k_raw.len() != st.idx_dim { return Err(format!("indexer k_proj out {} != {}", idx_k_raw.len(), st.idx_dim)); }
    st.idx_k[pos * st.idx_dim..(pos + 1) * st.idx_dim].copy_from_slice(&idx_k_raw);
    if qfull.len() != 2 * nh * hd { return Err(format!("attn_q out {} != {}", qfull.len(), 2 * nh * hd)); }
    let q_norm = ws.tensor_f32(&format!("{p}.attn_q_norm.weight"))?;
    let k_norm = ws.tensor_f32(&format!("{p}.attn_k_norm.weight"))?;
    if q_norm.len() != hd || k_norm.len() != hd { return Err("q/k norm length mismatch".into()); }
    if kraw.len() != nkv * hd || vraw.len() != nkv * vd { return Err("k/v projection shape mismatch".into()); }

    // Split Q and gate per head: per head 2*hd values [Q hd | gate hd]
    let mut qs = vec![0.0f32; nh * hd];
    let mut gates = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let src = &qfull[h * 2 * hd..(h + 1) * 2 * hd];
        let q = &mut qs[h * hd..(h + 1) * hd];
        q.copy_from_slice(&src[..hd]);
        rms_norm_w(q, &q_norm, cfg.rms_eps);
        rope_partial(q, cfg.n_rot, pos, cfg.rope_theta);
        gates[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
    }
    let mut ks = vec![0.0f32; nkv * hd];
    let mut vs = vec![0.0f32; nkv * vd];
    for h in 0..nkv {
        let k = &mut ks[h * hd..(h + 1) * hd];
        k.copy_from_slice(&kraw[h * hd..(h + 1) * hd]);
        rms_norm_w(k, &k_norm, cfg.rms_eps);
        rope_partial(k, cfg.n_rot, pos, cfg.rope_theta);
        vs[h * vd..(h + 1) * vd].copy_from_slice(&vraw[h * vd..(h + 1) * vd]);
    }
    // append k/v to cache
    for h in 0..nkv {
        st.k[h][pos * hd..(pos + 1) * hd].copy_from_slice(&ks[h * hd..(h + 1) * hd]);
        st.v[h][pos * vd..(pos + 1) * vd].copy_from_slice(&vs[h * vd..(h + 1) * vd]);
    }
    st.len += 1;
    let tlen = st.len;
    // QSA selection: dense below top_k + ratio - 1, indexed above
    let ratio = cfg.compress_ratios.get(layer).copied().unwrap_or(0) as usize;
    let dense_limit = cfg.indexer_top_k + ratio.max(1) - 1;
    let selected: Vec<usize> = if ratio <= 1 || tlen <= dense_limit {
        (0..tlen).collect()
    } else {
        let q_raw = ws.matvec(&format!("{p}.indexer.q_proj.weight"), xn)?;
        let ih = cfg.indexer_heads;
        let idim = cfg.indexer_key_length;
        if q_raw.len() != ih * idim { return Err("indexer q_proj shape mismatch".into()); }
        let q_norm = ws.tensor_f32(&format!("{p}.indexer.q_norm.weight"))?;
        let k_norm = ws.tensor_f32(&format!("{p}.indexer.k_norm.weight"))?;
        if q_norm.len() != idim || k_norm.len() != idim { return Err("indexer norm length mismatch".into()); }
        let mut q_heads = Vec::with_capacity(ih);
        for h in 0..ih {
            let mut qh = q_raw[h * idim..(h + 1) * idim].to_vec();
            rms_norm_w(&mut qh, &q_norm, cfg.rms_eps);
            rope_partial(&mut qh, cfg.n_rot, pos, cfg.rope_theta);
            q_heads.push(qh);
        }
        qsa_select(&q_heads, &st.idx_k[..tlen * idim], tlen, ratio, dense_limit.min(tlen), idim, &k_norm, cfg.rms_eps, cfg.rope_theta, cfg.n_rot)
    };
    let scale = 1.0f32 / (hd as f32).sqrt();
    let n_rep = (nh / nkv).max(1);
    let mut attn = vec![0.0f32; nh * vd];
    let attn_ptr = attn.as_mut_ptr() as usize;
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(7).min(nh);
    let qs_s = &qs[..];
    let gates_s = &gates[..];
    let selected_s = &selected[..];
    let kc_all = &st.k[..];
    let vc_all = &st.v[..];
    crate::pool::run(workers, |tid, nthr| {
        let per = (nh + nthr - 1) / nthr;
        let h0 = tid * per;
        let h1 = (h0 + per).min(nh);
        for h in h0..h1 {
            let kvh = h / n_rep;
            let q = &qs_s[h * hd..(h + 1) * hd];
            let kc = &kc_all[kvh];
            let vc = &vc_all[kvh];
            let mut scores = Vec::with_capacity(selected_s.len());
            for &t in selected_s {
                let kt = &kc[t * hd..(t + 1) * hd];
                let mut acc = 0.0f64;
                for i in 0..hd { acc += q[i] as f64 * kt[i] as f64; }
                scores.push(acc as f32 * scale);
            }
            softmax(&mut scores);
            let o = unsafe { std::slice::from_raw_parts_mut((attn_ptr as *mut f32).add(h * vd), vd) };
            for (ti, &t) in selected_s.iter().enumerate() {
                let w = scores[ti];
                let vt = &vc[t * vd..(t + 1) * vd];
                for i in 0..vd.min(hd) { o[i] += w * vt[i]; }
            }
            for i in 0..vd.min(hd) { o[i] *= sigmoid(gates_s[h * hd + i]); }
        }
    });
    crate::prof::add(&crate::prof::ATTN_CORE, _tc);
    let _to = std::time::Instant::now();
    let out = ws.matvec(&format!("{p}.attn_output.weight"), &attn)?;
    crate::prof::add(&crate::prof::ATTN_OUT, _to);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_partial_only_touches_first_n_rot() {
        let mut x = vec![0.0f32; 8];
        x[0] = 1.0;
        x[1] = 2.0;
        let orig = x.clone();
        rope_partial(&mut x, 4, 1, 10000.0);
        // indices 4.. untouched
        assert_eq!(x[4..], orig[4..]);
        // index 2 (pair of 0) moved by sin(1)
        assert!((x[2] - orig[0] * (1.0f32).sin()).abs() < 1e-6);
    }

    #[test]
    fn qsa_dense_and_sparse_tail_selection() {
        let dim = 8usize;
        let q_heads = vec![vec![0.0f32; dim]];
        let raw_k = vec![0.0f32; 10 * dim];
        let k_norm = vec![1.0f32; dim];
        let all = qsa_select(&q_heads, &raw_k, 10, 4, 10, dim, &k_norm, 1e-5, 10000.0, 4);
        assert_eq!(all, (0..10).collect::<Vec<_>>());
        let sel = qsa_select(&q_heads, &raw_k, 10, 4, 4, dim, &k_norm, 1e-5, 10000.0, 4);
        assert_eq!(sel.len(), 4);
        assert!(sel.contains(&8) && sel.contains(&9));
        assert_eq!(sel, vec![0, 1, 8, 9]);
    }

    #[test]
    fn qsa_long_context_above_2051_sparse_selection() {
        let dim = 8usize;
        let heads = 2usize;
        let n = 2052usize;
        let width = 2051usize;
        let r = 4usize;
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut q = vec![vec![0.0f32; dim]; heads];
        for h in 0..heads { for i in 0..dim { s = s.wrapping_mul(6364136223846793005).wrapping_add(1); q[h][i] = ((s >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0; } }
        let mut k = vec![0.0f32; n * dim];
        for t in 0..n { for i in 0..dim { s = s.wrapping_mul(6364136223846793005).wrapping_add(1); k[t * dim + i] = ((s >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0; } }
        let kn = vec![1.0f32; dim];
        let sel = qsa_select(&q, &k, n, r, width, dim, &kn, 1e-5, 10000.0, 4);
        assert_eq!(sel.len(), width);
        assert!(sel.windows(2).all(|w| w[0] < w[1]));
        assert!(sel.iter().all(|&c| c < n));
        // partial tail block (2048..2051) biased +1e9 must be selected
        for t in 2048..2052 { assert!(sel.binary_search(&t).is_ok(), "tail cell {t} missing"); }
        // exactly one cell excluded and it is outside the tail block
        let excluded: Vec<usize> = (0..n).filter(|c| sel.binary_search(c).is_err()).collect();
        assert_eq!(excluded.len(), 1);
        assert!(excluded[0] < 2048);
        // deterministic
        let sel2 = qsa_select(&q, &k, n, r, width, dim, &kn, 1e-5, 10000.0, 4);
        assert_eq!(sel, sel2);
    }

    #[test]
    fn rms_norm_scales_per_vector() {
        let mut x = vec![3.0f32, 4.0];
        rms_norm_w(&mut x, &[1.0, 1.0], 0.0);
        // rms = sqrt((9+16)/2)=sqrt(12.5)
        let inv = 1.0f32 / 12.5f32.sqrt();
        assert!((x[0] - 3.0 * inv).abs() < 1e-6);
        assert!((x[1] - 4.0 * inv).abs() < 1e-6);
    }
}


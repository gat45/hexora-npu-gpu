//! qwen4exp PLE (per-layer embedding / n-gram) block, applied before the
//! attention mixer of layer 1. Implements hashed n-gram row selection over the
//! 16-head table, grouped RMS norms, per-stream signed-sqrt sigmoid gate,
//! dilated causal depthwise conv (kernel 4, dilation 3) and SiLU.

use crate::quant::dequantize;
use crate::qweights::WeightStore;
use crate::qwen4::Qwen4Config;

fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

#[derive(Clone)]
pub struct PleState {
    pub history: Vec<f32>, // [hist][cc], hist = (conv-1)*dilation
}

impl PleState {
    pub fn new(cfg: &Qwen4Config) -> Self {
        let cc = cfg.hc_count * cfg.n_embd;
        let hist = cfg.ple_conv.saturating_sub(1) * cfg.ple_ngram;
        Self { history: vec![0.0f32; hist * cc] }
    }
}

fn grouped_norm_inplace(x: &mut [f32], w: &[f32], dm: usize, hc: usize, eps: f32) {
    for s in 0..hc {
        let off = s * dm;
        let mut ss = 0.0f64;
        for i in 0..dm { let v = x[off + i] as f64; ss += v * v; }
        let inv = 1.0f32 / ((ss / dm as f64) as f32 + eps).sqrt();
        for i in 0..dm { x[off + i] = x[off + i] * inv * w.get(off + i).copied().unwrap_or(1.0); }
    }
}

pub fn ple_apply(
    ws: &WeightStore,
    cfg: &Qwen4Config,
    layer: usize,
    st: &mut PleState,
    res: &mut [f32],
    token_history: &[u32],
) -> Result<(), String> {
    let dm = cfg.n_embd;
    let hc = cfg.hc_count;
    let cc = hc * dm;
    let n_gram = cfg.ple_ngram;
    let per_gram = cfg.ple_heads_per_ngram;
    let n_heads = (n_gram - 1) * per_gram;
    let head_dim = cfg.ple_per_layer_input;
    if res.len() != cc { return Err(format!("ple res {} != {cc}", res.len())); }
    if token_history.is_empty() { return Err("ple: empty token history".into()); }

    // 1. n-gram context: ctx[0] = current token, ctx[1..] = predecessors or EOS on reset/missing
    let cur = *token_history.last().unwrap();
    let mut ctx = vec![cfg.ple_eos; n_gram];
    ctx[0] = cur;
    let mut cut = false;
    for s in 1..n_gram {
        let t = if token_history.len() > s { Some(token_history[token_history.len() - 1 - s]) } else { None };
        if !cut {
            match t {
                Some(tok) if tok != cfg.ple_eos => ctx[s] = tok,
                _ => cut = true,
            }
        }
        if cut { ctx[s] = cfg.ple_eos; }
    }
    // 2. hashed row indices, 16 heads
    let mut idx = vec![0u64; n_heads];
    for n in 2..=n_gram {
        let mut mixed: u64 = (ctx[0] as u64).wrapping_mul(cfg.ple_layer_multipliers[0]);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(cfg.ple_layer_multipliers[j]);
        }
        let base = (n - 2) * per_gram;
        for g in 0..per_gram {
            let hi = base + g;
            idx[hi] = mixed % cfg.ple_head_vocab_sizes[hi] + cfg.ple_head_offsets[hi];
        }
    }
    // 3. gather table rows (Q4_0 rows of head_dim) into emb [n_heads * head_dim] = dm
    let tinfo = ws.tensor_info("per_layer_token_embd.weight")?.clone();
    if tinfo.dims.len() < 2 || tinfo.dims[0] as usize != head_dim {
        return Err("per_layer_token_embd shape mismatch".into());
    }
    let mut emb = Vec::with_capacity(n_heads * head_dim);
    for h in 0..n_heads {
        let row = idx[h] as usize;
        let bytes = ws.row_bytes("per_layer_token_embd.weight", row)?;
        let vals = dequantize(tinfo.ty, bytes, head_dim).map_err(|e| format!("ple row {row}: {e}"))?;
        emb.extend_from_slice(&vals);
    }
    let p = format!("blk.{layer}");
    let key = ws.matvec(&format!("{p}.ple_key.weight"), &emb)?;
    let value = ws.matvec(&format!("{p}.ple_value.weight"), &emb)?;
    if key.len() != cc || value.len() != dm {
        return Err(format!("ple key/value {} / {} != {cc} / {dm}", key.len(), value.len()));
    }
    let norm_key = ws.tensor_f32(&format!("{p}.ple_norm_key.weight"))?;
    let norm_query = ws.tensor_f32(&format!("{p}.ple_norm_query.weight"))?;
    let norm_conv = ws.tensor_f32(&format!("{p}.ple_norm_conv.weight"))?;
    let conv_w = ws.tensor_f32(&format!("{p}.ple_conv1d.weight"))?;
    if norm_key.len() != cc || norm_query.len() != cc || norm_conv.len() != cc {
        return Err("ple norm weight length mismatch".into());
    }
    let kern = cfg.ple_conv;
    let dil = cfg.ple_ngram;
    let hist = kern.saturating_sub(1) * dil;
    if conv_w.len() != kern * cc { return Err(format!("ple_conv1d {} != {}", conv_w.len(), kern * cc)); }

    let mut key_n = key;
    grouped_norm_inplace(&mut key_n, &norm_key, dm, hc, cfg.rms_eps);
    let mut query_n = res.to_vec();
    grouped_norm_inplace(&mut query_n, &norm_query, dm, hc, cfg.rms_eps);

    // 4. per-stream gate
    let sscale = 1.0f32 / (dm as f32).sqrt();
    let mut gate = vec![0.0f32; hc];
    for s in 0..hc {
        let off = s * dm;
        let mut dot = 0.0f64;
        for i in 0..dm { dot += key_n[off + i] as f64 * query_n[off + i] as f64; }
        let sv = dot as f32 * sscale;
        let mag = sv.abs().max(1e-6).sqrt();
        let sg = if sv > 0.0 { 1.0 } else if sv < 0.0 { -1.0 } else { 0.0 };
        gate[s] = sigmoid(sg * mag);
    }
    let mut gated = vec![0.0f32; cc];
    for s in 0..hc {
        for i in 0..dm { gated[s * dm + i] = value[i] * gate[s]; }
    }
    let mut normed = gated.clone();
    grouped_norm_inplace(&mut normed, &norm_conv, dm, hc, cfg.rms_eps);

    // 5. dilated causal depthwise convolution: out[c] = sum_k w[k,c] * x[c, t-(K-1-k)*dil]
    let mut conv_out = vec![0.0f32; cc];
    for c in 0..cc {
        let mut acc = 0.0f32;
        for k in 0..kern {
            let back = (kern - 1 - k) * dil;
            let xv = if back == 0 {
                normed[c]
            } else if back <= hist {
                st.history[(hist - back) * cc + c]
            } else {
                0.0
            };
            acc += conv_w[c * kern + k] * xv;
        }
        conv_out[c] = silu(acc);
    }
    // 6. update history and add gated+conv to each stream
    if hist > 0 {
        if hist > 1 { st.history.copy_within(cc..hist * cc, 0); }
        st.history[(hist - 1) * cc..hist * cc].copy_from_slice(&normed);
    }
    for i in 0..cc { res[i] += gated[i] + conv_out[i]; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_norm_is_per_stream() {
        let mut x = vec![3.0f32, 4.0, 6.0, 8.0];
        grouped_norm_inplace(&mut x, &[1.0; 4], 2, 2, 0.0);
        let inv0 = 1.0f32 / 12.5f32.sqrt();
        let inv1 = 1.0f32 / 50.0f32.sqrt();
        assert!((x[0] - 3.0 * inv0).abs() < 1e-6);
        assert!((x[2] - 6.0 * inv1).abs() < 1e-6);
    }

    #[test]
    fn ple_state_history_size() {
        let mut cfg = Qwen4Config {
            n_layer: 1, n_embd: 8, n_head: 1, n_head_kv: 1, key_length: 8, value_length: 8,
            n_rot: 8, rope_sections: [4, 0, 0, 0], rope_theta: 1e4, rms_eps: 1e-5,
            n_expert: 1, n_used: 1, expert_ff: 8, shared_ff: 8, ssm_conv: 4, ssm_state: 8,
            ssm_groups: 1, ssm_time_step_rank: 1, ssm_inner: 8, full_attention_interval: 4,
            hc_count: 2, hc_rank: 4, indexer_heads: 1, indexer_key_length: 8, indexer_top_k: 8,
            compress_ratios: vec![0], ple_layers: vec![1], ple_ngram: 3, ple_heads_per_ngram: 8,
            ple_conv: 4, ple_eos: 0, ple_image: 0, ple_per_layer_input: 4,
            ple_layer_multipliers: vec![1, 2, 3], ple_head_offsets: vec![0; 16],
            ple_head_vocab_sizes: vec![10; 16], n_vocab: 16,
        };
        let st = PleState::new(&cfg);
        assert_eq!(st.history.len(), 9 * cfg.hc_count * cfg.n_embd);
        cfg.ple_conv = 2;
        let st2 = PleState::new(&cfg);
        assert_eq!(st2.history.len(), 3 * cfg.hc_count * cfg.n_embd);
    }
}

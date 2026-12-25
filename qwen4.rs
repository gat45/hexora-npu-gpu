//! qwen4exp (Qwen4 35B-A3B) architectural primitives and layout validation.
//! Reimplemented clean-room from observed GGUF layout and our own design notes.
//! Covers config parsing, exact tensor-layout validation, hyper-connection
//! mixing/combining, and MoE top-k routing. The full layer forward (DeltaNet /
//! gated attention + indexer / PLE n-gram / expert file streaming) builds on this.

use crate::gguf::Gguf;
use crate::infer::Tensor;
use crate::quant::{type_spec, type_name};

#[derive(Clone, Debug)]
pub struct Qwen4Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub n_rot: usize,
    pub rope_sections: [u32; 4],
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub expert_ff: usize,
    pub shared_ff: usize,
    pub ssm_conv: usize,
    pub ssm_state: usize,
    pub ssm_groups: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner: usize,
    pub full_attention_interval: usize,
    pub hc_count: usize,
    pub hc_rank: usize,
    pub indexer_heads: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<u32>,
    pub ple_layers: Vec<u32>,
    pub ple_ngram: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_conv: usize,
    pub ple_eos: u32,
    pub ple_image: u32,
    pub ple_per_layer_input: usize,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub n_vocab: usize,
}

impl Qwen4Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {
        let arch = g.str("general.architecture").ok_or("missing general.architecture")?;
        if arch != "qwen4exp" {
            return Err(format!("architecture {arch} is not qwen4exp"));
        }
        let k = |name: &str| format!("qwen4exp.{name}");
        let u = |name: &str| g.u64(&k(name)).ok_or_else(|| format!("missing {}", k(name)));
        let f = |name: &str| g.get(&k(name)).and_then(|v| v.as_f64()).map(|v| v as f32).ok_or_else(|| format!("missing {}", k(name)));
        let uarr = |name: &str| -> Result<Vec<u64>, String> {
            g.get(&k(name)).and_then(|v| v.as_array()).ok_or_else(|| format!("missing {}", k(name)))?
                .iter().map(|v| v.as_u64().ok_or_else(|| format!("non-integer in {}", k(name)))).collect()
        };
        let u32arr = |name: &str| -> Result<Vec<u32>, String> { Ok(uarr(name)?.into_iter().map(|v| v as u32).collect()) };
        let sec = uarr("rope.dimension_sections")?;
        if sec.len() != 4 { return Err("rope.dimension_sections must have 4 entries".into()); }
        let n_vocab = g.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len()).ok_or("missing tokenizer vocab")?;
        let cfg = Self {
            n_layer: u("block_count")? as usize,
            n_embd: u("embedding_length")? as usize,
            n_head: u("attention.head_count")? as usize,
            n_head_kv: u("attention.head_count_kv")? as usize,
            key_length: u("attention.key_length")? as usize,
            value_length: u("attention.value_length")? as usize,
            n_rot: u("rope.dimension_count")? as usize,
            rope_sections: [sec[0] as u32, sec[1] as u32, sec[2] as u32, sec[3] as u32],
            rope_theta: f("rope.freq_base")?,
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            n_expert: u("expert_count")? as usize,
            n_used: u("expert_used_count")? as usize,
            expert_ff: u("expert_feed_forward_length")? as usize,
            shared_ff: u("expert_shared_feed_forward_length")? as usize,
            ssm_conv: u("ssm.conv_kernel")? as usize,
            ssm_state: u("ssm.state_size")? as usize,
            ssm_groups: u("ssm.group_count")? as usize,
            ssm_time_step_rank: u("ssm.time_step_rank")? as usize,
            ssm_inner: u("ssm.inner_size")? as usize,
            full_attention_interval: u("full_attention_interval")? as usize,
            hc_count: u("hyper_connection.count")? as usize,
            hc_rank: u("hyper_connection.low_rank")? as usize,
            indexer_heads: u("attention.indexer.head_count")? as usize,
            indexer_key_length: u("attention.indexer.key_length")? as usize,
            indexer_top_k: u("attention.indexer.top_k")? as usize,
            compress_ratios: u32arr("attention.compress_ratios")?,
            ple_layers: u32arr("ple.layers")?,
            ple_ngram: u("ple.ngram_size")? as usize,
            ple_heads_per_ngram: u("ple.heads_per_ngram")? as usize,
            ple_conv: u("ple.conv_kernel")? as usize,
            ple_eos: u("ple.eos_token_id")? as u32,
            ple_image: u("ple.image_token_id")? as u32,
            ple_per_layer_input: u("embedding_length_per_layer_input")? as usize,
            ple_layer_multipliers: uarr("ple.layer_multipliers")?,
            ple_head_offsets: uarr("ple.head_offsets")?,
            ple_head_vocab_sizes: uarr("ple.head_vocab_sizes")?,
            n_vocab,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.full_attention_interval == 0 { return Err("full_attention_interval is zero".into()); }
        if self.rope_sections.iter().sum::<u32>() as usize != self.n_rot / 2 {
            return Err("rope.dimension_sections do not sum to rope.dimension_count / 2".into());
        }
        if self.n_used == 0 || self.n_used > self.n_expert { return Err("expert_used_count out of range".into()); }
        if self.compress_ratios.len() != self.n_layer { return Err("compress_ratios length != block_count".into()); }
        if self.ple_layer_multipliers.len() != 3 { return Err("ple.layer_multipliers length != 3".into()); }
        if self.ple_head_offsets.len() != 16 || self.ple_head_vocab_sizes.len() != 16 {
            return Err("PLE n-gram table must have 16 heads".into());
        }
        Ok(())
    }

    pub fn is_full_attention(&self, layer: usize) -> bool { (layer + 1) % self.full_attention_interval == 0 }
    pub fn is_ple_layer(&self, layer: usize) -> bool { self.ple_layers.contains(&(layer as u32)) }
    pub fn hc_width(&self) -> usize { self.hc_count * self.n_embd }

    /// Public MoE routing view of the model's router tensors.
    pub fn route(&self, logits: &[f32]) -> Vec<(usize, f32)> { moe_top_k(logits, self.n_used) }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutReport {
    pub layers: usize,
    pub ssm_layers: usize,
    pub full_attention_layers: usize,
    pub ple_layers: usize,
    pub tensors: usize,
    pub qtensors: usize,
    pub experts: usize,
    pub expected_expert_bytes: u64,
}

fn expect_tensor(g: &Gguf, name: &str, dims: &[u64]) -> Result<(), String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
    if t.dims != dims {
        return Err(format!("tensor {name}: dims {:?} != expected {:?}", t.dims, dims));
    }
    Ok(())
}

fn expert_bytes(cfg: &Qwen4Config) -> u64 {
    // Each expert holds gate/up/down; the tiled HTP file size is validated by probe on device.
    // Here we estimate from the Q4_0 block format used for expert data.
    let per_expert = (cfg.n_embd * cfg.expert_ff * 2 + cfg.expert_ff * cfg.n_embd) as u64;
    per_expert.div_ceil(32) * 18
}

/// Validate the full qwen4exp tensor table against the observed layout.
pub fn validate_layout(g: &Gguf, cfg: &Qwen4Config) -> Result<LayoutReport, String> {
    let e = cfg.n_embd as u64;
    let ff = cfg.shared_ff as u64;
    let hc = cfg.hc_count as u64;
    let hcw = hc * e;
    let rank = cfg.hc_rank as u64;
    let hd = cfg.key_length as u64;
    let kv = (cfg.n_head_kv * cfg.key_length) as u64;
    let nq = (cfg.n_head * cfg.key_length) as u64;

    expect_tensor(g, "token_embd.weight", &[e, cfg.n_vocab as u64])?;
    expect_tensor(g, "output.weight", &[e, cfg.n_vocab as u64])?;
    expect_tensor(g, "output_hc_down.weight", &[hcw, rank])?;
    expect_tensor(g, "output_hc_up.weight", &[rank, hcw])?;
    expect_tensor(g, "output_hc_norm.weight", &[hcw])?;
    let ple_total: u64 = cfg.ple_head_vocab_sizes.iter().sum();
    {
        let t = g.tensor("per_layer_token_embd.weight").ok_or("missing tensor per_layer_token_embd.weight")?;
        if t.dims.len() != 2 || t.dims[0] != cfg.ple_per_layer_input as u64 || t.dims[1] < ple_total {
            return Err(format!("per_layer_token_embd.weight: dims {:?} incompatible with [{}, >={}]",
                t.dims, cfg.ple_per_layer_input, ple_total));
        }
        if t.dims[1] > ple_total + 4096 {
            return Err(format!("per_layer_token_embd.weight: unexpected padding dims {:?}", t.dims));
        }
    }

    let mut full = 0usize;
    let mut ple = 0usize;
    for l in 0..cfg.n_layer {
        let p = format!("blk.{l}");
        // shared-expert FFN
        expect_tensor(g, &format!("{p}.ffn_gate_inp.weight"), &[e, cfg.n_expert as u64])?;
        expect_tensor(g, &format!("{p}.ffn_gate_inp_shexp.weight"), &[e])?;
        expect_tensor(g, &format!("{p}.ffn_gate_shexp.weight"), &[e, ff])?;
        expect_tensor(g, &format!("{p}.ffn_up_shexp.weight"), &[e, ff])?;
        expect_tensor(g, &format!("{p}.ffn_down_shexp.weight"), &[ff, e])?;
        // hyper-connection mixers (attention + FFN)
        for tag in ["attn", "ffn"] {
            expect_tensor(g, &format!("{p}.hc_{tag}_down.weight"), &[hcw, rank])?;
            expect_tensor(g, &format!("{p}.hc_{tag}_up.weight"), &[rank, hcw])?;
            expect_tensor(g, &format!("{p}.hc_{tag}_norm.weight"), &[hcw])?;
            expect_tensor(g, &format!("{p}.hc_{tag}_inject.weight"), &[hcw, hc])?;
        }
        if cfg.is_full_attention(l) {
            full += 1;
            expect_tensor(g, &format!("{p}.attn_q.weight"), &[e, 2 * nq])?;
            expect_tensor(g, &format!("{p}.attn_k.weight"), &[e, kv])?;
            expect_tensor(g, &format!("{p}.attn_v.weight"), &[e, kv])?;
            expect_tensor(g, &format!("{p}.attn_output.weight"), &[nq, e])?;
            expect_tensor(g, &format!("{p}.attn_q_norm.weight"), &[hd])?;
            expect_tensor(g, &format!("{p}.attn_k_norm.weight"), &[hd])?;
            let idx = (cfg.indexer_heads * cfg.indexer_key_length) as u64;
            let ik = cfg.indexer_key_length as u64;
            expect_tensor(g, &format!("{p}.indexer.q_proj.weight"), &[e, idx])?;
            expect_tensor(g, &format!("{p}.indexer.k_proj.weight"), &[e, ik])?;
            expect_tensor(g, &format!("{p}.indexer.q_norm.weight"), &[ik])?;
            expect_tensor(g, &format!("{p}.indexer.k_norm.weight"), &[ik])?;
        } else {
            let inner = cfg.ssm_inner as u64;
            expect_tensor(g, &format!("{p}.attn_qkv.weight"), &[e, 2 * inner])?;
            expect_tensor(g, &format!("{p}.attn_gate.weight"), &[e, inner])?;
            expect_tensor(g, &format!("{p}.ssm_a"), &[cfg.ssm_time_step_rank as u64])?;
            expect_tensor(g, &format!("{p}.ssm_alpha.weight"), &[e, cfg.ssm_time_step_rank as u64])?;
            expect_tensor(g, &format!("{p}.ssm_beta.weight"), &[e, cfg.ssm_time_step_rank as u64])?;
            expect_tensor(g, &format!("{p}.ssm_dt.bias"), &[cfg.ssm_time_step_rank as u64])?;
            expect_tensor(g, &format!("{p}.ssm_conv1d.weight"), &[cfg.ssm_conv as u64, 2 * inner])?;
            expect_tensor(g, &format!("{p}.ssm_norm.weight"), &[cfg.ssm_state as u64])?;
            expect_tensor(g, &format!("{p}.ssm_out.weight"), &[inner, e])?;
        }
        if cfg.is_ple_layer(l) {
            ple += 1;
            let pw = 2 * cfg.ssm_inner as u64;
            expect_tensor(g, &format!("{p}.ple_key.weight"), &[e, pw])?;
            expect_tensor(g, &format!("{p}.ple_value.weight"), &[e, e])?;
            expect_tensor(g, &format!("{p}.ple_norm_key.weight"), &[pw])?;
            expect_tensor(g, &format!("{p}.ple_norm_query.weight"), &[pw])?;
            expect_tensor(g, &format!("{p}.ple_norm_conv.weight"), &[pw])?;
            expect_tensor(g, &format!("{p}.ple_conv1d.weight"), &[cfg.ple_conv as u64, pw])?;
        }
    }
    let qtensors = g.tensors.iter().filter(|t| t.ty != 0).count();
    let bytes_per_expert = expert_bytes(cfg);
    Ok(LayoutReport {
        layers: cfg.n_layer,
        ssm_layers: cfg.n_layer - full,
        full_attention_layers: full,
        ple_layers: ple,
        tensors: g.tensors.len(),
        qtensors,
        experts: cfg.n_expert,
        expected_expert_bytes: bytes_per_expert * cfg.n_expert as u64 * cfg.n_layer as u64,
    })
}

/// Hyper-connection mixer: returns (mix, inject) for one token.
/// `res` is [hc][dm], `norm` is [hc][dm], `down` is [rank, hc*dm], `up` is [hc*dm, rank],
/// `inject` is [hc, hc*dm] (Tensor rows x cols).
pub fn hc_mix_one(
    res: &[f32], norm: &[f32], down: &Tensor, up: &Tensor, inject: &Tensor,
    hc: usize, dm: usize, eps: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let d = hc * dm;
    if res.len() != d || norm.len() != d { return Err("res/norm size mismatch".into()); }
    // per-stream RMS norm
    let mut xn = vec![0.0f32; d];
    for s in 0..hc {
        let r = &res[s * dm..(s + 1) * dm];
        let ss: f64 = r.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let scale = 1.0f32 / ((ss / dm as f64) as f32 + eps).sqrt();
        for i in 0..dm { xn[s * dm + i] = r[i] * scale * norm[s * dm + i]; }
    }
    let rank = down.rows();
    let mut lo = vec![0.0f32; rank];
    let inv = 1.0f32 / hc as f32;
    for r in 0..rank {
        let row = &down.data[r * d..(r + 1) * d];
        let mut acc = 0.0f64;
        for i in 0..d { acc += row[i] as f64 * xn[i] as f64; }
        let v = acc as f32 * inv;
        lo[r] = v / (1.0 + (-v).exp());
    }
    let mut g = vec![0.0f32; d];
    for r in 0..d {
        let row = &up.data[r * rank..(r + 1) * rank];
        let mut acc = 0.0f64;
        for i in 0..rank { acc += row[i] as f64 * lo[i] as f64; }
        g[r] = acc as f32;
    }
    // inject rows: hc rows, each cols=d
    let mut inj = vec![0.0f32; hc];
    for s in 0..hc {
        let row = &inject.data[s * d..(s + 1) * d];
        let mut acc = 0.0f64;
        for i in 0..d { acc += row[i] as f64 * xn[i] as f64; }
        inj[s] = acc as f32;
    }
    let mut mix = vec![0.0f32; dm];
    for c in 0..dm {
        let mut acc = 0.0f32;
        for s in 0..hc {
            let gate = 1.0f32 / (1.0 + (-g[s * dm + c]).exp());
            acc += xn[s * dm + c] * gate;
        }
        mix[c] = acc * inv;
    }
    Ok((mix, inj))
}

/// Scatter a block output into every residual stream:
/// res[s][k] += out[k] * 2 * sigmoid(inj[s] / hc).
pub fn hc_combine_one(res: &mut [f32], out: &[f32], inj: &[f32], hc: usize, dm: usize) {
    let inv = 1.0f32 / hc as f32;
    for s in 0..hc {
        let wt = 2.0f32 / (1.0 + (-inj[s] * inv).exp());
        for k in 0..dm {
            res[s * dm + k] += out[k] * wt;
        }
    }
}

/// Top-k MoE routing with softmax over the selected logits (descending score).
pub fn moe_top_k(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let k = k.min(idx.len());
    let sel = &idx[..k];
    let mut mx = f32::NEG_INFINITY;
    for &i in sel { if logits[i] > mx { mx = logits[i]; } }
    let exps: Vec<f64> = sel.iter().map(|&i| ((logits[i] - mx) as f64).exp()).collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-30);
    sel.iter().zip(exps.iter()).map(|(&i, &e)| (i, (e / sum) as f32)).collect()
}

/// Tensor type histogram summary useful for layout reports.
pub fn type_summary(g: &Gguf) -> Vec<(u32, &'static str, usize)> {
    let mut m = std::collections::BTreeMap::<u32, usize>::new();
    for t in &g.tensors { *m.entry(t.ty).or_insert(0) += 1; }
    m.into_iter().map(|(ty, n)| (ty, type_name(ty), n)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(rows: usize, cols: usize, data: Vec<f32>) -> Tensor {
        Tensor { dims: vec![cols, rows], data }
    }

    #[test]
    fn hc_mix_identity_like_and_combine() {
        let (hc, dm, rank) = (2usize, 4usize, 2usize);
        let d = hc * dm;
        let mut res = vec![0.0f32; d];
        for s in 0..hc { for i in 0..dm { res[s * dm + i] = (s + 1) as f32; } }
        let norm = vec![1.0f32; d];
        let down = tensor(rank, d, vec![0.0; rank * d]);
        let up = tensor(d, rank, vec![0.0; d * rank]);
        let inject = tensor(hc, d, vec![0.0; hc * d]);
        let (mix, inj) = hc_mix_one(&res, &norm, &down, &up, &inject, hc, dm, 1e-5).unwrap();
        // RMS norm makes both constant streams equal to 1; g=0 -> sigmoid=0.5, averaged over hc=2 => 0.5
        assert!(mix.iter().all(|&v| (v - 0.5).abs() < 1e-4));
        assert!(inj.iter().all(|&v| v == 0.0));
        let mut res2 = res.clone();
        let out = vec![2.0f32; dm];
        let inj2 = vec![0.0f32; hc];
        hc_combine_one(&mut res2, &out, &inj2, hc, dm);
        // wt = 2*sigmoid(0) = 1 -> each stream increases by 2
        for s in 0..hc { assert!((res2[s * dm] - (res[s * dm] + 2.0)).abs() < 1e-6); }
    }

    #[test]
    fn moe_top_k_normalizes_selected() {
        let logits = vec![1.0, 3.0, 2.0, -5.0];
        let r = moe_top_k(&logits, 2);
        assert_eq!(r[0].0, 1);
        assert_eq!(r[1].0, 2);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(r[0].1 > r[1].1);
    }
}

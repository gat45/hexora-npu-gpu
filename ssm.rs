//! qwen4exp recurrent SSM/GDN block (30 of the 40 layers).
//! Implements the causal depthwise conv1d + SiLU + L2 norm on q/k, the
//! gated delta-rule recurrence with f32 state, output RMSNorm and sigmoid(z)
//! gating over streamed weights (trunk mmap, no full model load).

use crate::qweights::WeightStore;
use crate::qwen4::Qwen4Config;
use std::sync::atomic::{AtomicU64, Ordering};

static INIT_MASK: AtomicU64 = AtomicU64::new(0);

/// Reset DSP-side GDN states (called by Model::reset).
pub fn gdn_reset() -> bool {
    INIT_MASK.store(0, Ordering::Relaxed);
    if crate::npu::requested() { crate::npu::gdn_reset() } else { true }
}

fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }
fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

/// Per-layer recurrent state: convolution window (dc-1 rows of cc channels)
/// and f32 delta-rule state (nv heads x ds x ds).
#[derive(Clone)]
pub struct SsmState {
    pub conv: Vec<f32>,
    pub ssm: Vec<f32>,
    pub conv_len: usize,
    pub nv: usize,
    pub ds: usize,
    pub cc: usize,
}

impl SsmState {
    pub fn new(cfg: &Qwen4Config) -> Self {
        let ds = cfg.ssm_state;
        let nv = cfg.ssm_time_step_rank;
        let kd = cfg.ssm_groups * ds;
        let cc = 2 * kd + cfg.ssm_inner;
        Self {
            conv: vec![0.0; (cfg.ssm_conv - 1).max(1) * cc],
            ssm: vec![0.0; nv * ds * ds],
            conv_len: cfg.ssm_conv,
            nv,
            ds,
            cc,
        }
    }
}

/// One gated delta-rule step for one value head.
/// State is `rows=dim` rows of `dim` floats; q/k/v are `dim` long.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta: f32,
    q_scale: f32,
    o: &mut [f32],
    dim: usize,
) -> Result<(), String> {
    if state.len() < dim * dim || q.len() < dim || k.len() < dim || v.len() < dim || o.len() < dim {
        return Err("delta_rule_step: buffer too small".into());
    }
    let mut j = 0usize;
    // Four independent rows at a time: every row keeps exactly the same f32
    // operation order as the scalar loop, but the four chains hide the
    // accumulator latency of the delta-rule recurrence.
    while j + 4 <= dim {
        let base = j * dim;
        let (r0, rest) = state[base..].split_at_mut(dim);
        let (r1, rest) = rest.split_at_mut(dim);
        let (r2, rest) = rest.split_at_mut(dim);
        let (r3, _) = rest.split_at_mut(dim);
        let (mut sk0, mut sk1, mut sk2, mut sk3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for p in 0..dim {
            let kp = k[p];
            r0[p] *= alpha; sk0 += r0[p] * kp;
            r1[p] *= alpha; sk1 += r1[p] * kp;
            r2[p] *= alpha; sk2 += r2[p] * kp;
            r3[p] *= alpha; sk3 += r3[p] * kp;
        }
        let d0 = (v[j] - sk0) * beta;
        let d1 = (v[j + 1] - sk1) * beta;
        let d2 = (v[j + 2] - sk2) * beta;
        let d3 = (v[j + 3] - sk3) * beta;
        let (mut so0, mut so1, mut so2, mut so3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for p in 0..dim {
            let kp = k[p];
            let qp = q[p];
            r0[p] += d0 * kp; so0 += r0[p] * qp;
            r1[p] += d1 * kp; so1 += r1[p] * qp;
            r2[p] += d2 * kp; so2 += r2[p] * qp;
            r3[p] += d3 * kp; so3 += r3[p] * qp;
        }
        o[j] = so0 * q_scale;
        o[j + 1] = so1 * q_scale;
        o[j + 2] = so2 * q_scale;
        o[j + 3] = so3 * q_scale;
        j += 4;
    }
    while j < dim {
        let row = &mut state[j * dim..(j + 1) * dim];
        let mut sk = 0.0f32;
        for p in 0..dim {
            row[p] *= alpha;
            sk += row[p] * k[p];
        }
        let d = (v[j] - sk) * beta;
        let mut so = 0.0f32;
        for p in 0..dim {
            row[p] += d * k[p];
            so += row[p] * q[p];
        }
        o[j] = so * q_scale;
        j += 1;
    }
    Ok(())
}

/// One token through a qwen4exp SSM/GDN layer; returns the layer output
/// (before adding to the residual stream).
pub fn ssm_step(
    ws: &WeightStore,
    cfg: &Qwen4Config,
    layer: usize,
    st: &mut SsmState,
    xn: &[f32],
) -> Result<Vec<f32>, String> {
    let e = cfg.n_embd;
    let ds = cfg.ssm_state;
    let nv = cfg.ssm_time_step_rank;
    let nkh = cfg.ssm_groups;
    let kd = nkh * ds;
    let inner = cfg.ssm_inner;
    let cc = 2 * kd + inner;
    let dc = cfg.ssm_conv;
    if xn.len() != e { return Err(format!("ssm input {} != {e}", xn.len())); }
    if st.cc != cc || st.ds != ds || st.nv != nv { return Err("ssm state shape mismatch".into()); }
    let p = format!("blk.{layer}");

    // Opt-in exact GDN/SSM opbatch on DSP: projections [qkv, gate, beta, alpha]
    // + conv/silu + L2 + delta-rule + norm/gate + ssm_out in ONE op (op=6 sub 3),
    // with table-exact exp/log and persistent state in DSP heap. Bit-identical.
    if crate::npu::env_flag("HEXORA_GDN_EXACT", false) && crate::npu::available() {
        let bit = 1u64 << layer;
        if INIT_MASK.load(Ordering::Relaxed) & bit == 0 {
            let cw = ws.tensor_f32(&format!("{p}.ssm_conv1d.weight"))?;
            let nw = ws.tensor_f32(&format!("{p}.ssm_norm.weight"))?;
            let dtb = ws.tensor_f32(&format!("{p}.ssm_dt.bias"))?;
            let aw = ws.tensor_f32(&format!("{p}.ssm_a"))?;
            if cw.len() == dc * cc && nw.len() == ds && dtb.len() == nv && aw.len() == nv
                && crate::npu::gdn_init(layer, dc, cc, ds, nv, nkh, inner, &cw, &nw, &dtb, &aw) {
                INIT_MASK.fetch_or(bit, Ordering::Relaxed);
            }
        }
        if INIT_MASK.load(Ordering::Relaxed) & bit != 0 {
            let hq = ws.dense_handle(&format!("{p}.attn_qkv.weight"));
            let hg = ws.dense_handle(&format!("{p}.attn_gate.weight"));
            let hb = ws.dense_handle(&format!("{p}.ssm_beta.weight"));
            let ha = ws.dense_handle(&format!("{p}.ssm_alpha.weight"));
            let ho = ws.dense_handle(&format!("{p}.ssm_out.weight"));
            match (hq, hg, hb, ha, ho) {
                (Some(hq), Some(hg), Some(hb), Some(ha), Some(ho)) => {
                    let mut out = vec![0.0f32; e];
                    let tf = std::time::Instant::now();
                    let ok = crate::npu::gdn_step_fused(layer, xn, e, cc, inner, nv,
                        hq, hg, hb, ha, ho, cfg.rms_eps, &mut out);
                    crate::prof::add(&crate::prof::SSM_DELTA, tf);
                    if ok { return Ok(out); }
                    return Err("HEXORA_GDN_EXACT: DSP fused step failed".into());
                }
                _ => return Err("HEXORA_GDN_EXACT: handles denses indisponibles (HEXORA_NPU_DENSE=1?)".into()),
            }
        }
    }

    let _tj = std::time::Instant::now();
    let [mixed, z, beta_logits, alpha_logits] = ws.projections([
        format!("{p}.attn_qkv.weight"),
        format!("{p}.attn_gate.weight"),
        format!("{p}.ssm_beta.weight"),
        format!("{p}.ssm_alpha.weight"),
    ],xn)?;
    crate::prof::add(&crate::prof::SSM_PROJ, _tj);
    let _tc = std::time::Instant::now();
    if mixed.len() != cc || z.len() != inner {
        return Err(format!("ssm projections {} / {} != {cc} / {inner}", mixed.len(), z.len()));
    }
    if beta_logits.len() != nv || alpha_logits.len() != nv {
        return Err(format!("ssm alpha/beta {} / {} != {nv}", alpha_logits.len(), beta_logits.len()));
    }
    let dt_bias = ws.tensor_f32(&format!("{p}.ssm_dt.bias"))?;
    let a = ws.tensor_f32(&format!("{p}.ssm_a"))?;
    if dt_bias.len() != nv || a.len() != nv { return Err("ssm dt_bias/a length mismatch".into()); }
    let mut beta = vec![0.0f32; nv];
    let mut alpha = vec![0.0f32; nv];
    for h in 0..nv {
        beta[h] = sigmoid(beta_logits[h]);
        let al = alpha_logits[h] + dt_bias[h];
        let sp = if al > 20.0 { al } else { (1.0 + al.exp()).ln() };
        alpha[h] = (sp * a[h]).exp();
    }
    let conv_w = ws.tensor_f32(&format!("{p}.ssm_conv1d.weight"))?;
    // GGUF dims [taps, channels] -> flat [channel][tap]
    if conv_w.len() != dc * cc { return Err(format!("ssm_conv1d {} != {}", conv_w.len(), dc * cc)); }
    let norm_w = ws.tensor_f32(&format!("{p}.ssm_norm.weight"))?;
    if norm_w.len() != ds { return Err(format!("ssm_norm {} != {ds}", norm_w.len())); }

    // 1. causal conv1d + SiLU + L2 norm on q/k (per key head)
    let mut conv_out = vec![0.0f32; cc];
    let keep = dc - 1;
    for c in 0..cc {
        let wrow = &conv_w[c * dc..(c + 1) * dc];
        let mut acc = 0.0f32;
        for r in 0..keep {
            acc += st.conv[r * cc + c] * wrow[r];
        }
        acc += mixed[c] * wrow[keep];
        conv_out[c] = silu(acc);
    }
    // shift window (oldest..newest) and append current mixed
    if keep > 0 {
        if keep > 1 {
            st.conv.copy_within(cc..keep * cc, 0);
        }
        st.conv[(keep - 1) * cc..keep * cc].copy_from_slice(&mixed);
    }
    // L2 norm q and k channels (2*kd total, heads of ds): 1 / sqrt(sum(x^2) + eps)
    let eps = cfg.rms_eps;
    for head in 0..nkh {
        for block in 0..2usize {
            let off = block * kd + head * ds;
            let mut ss = 0.0f64;
            for i in 0..ds { let v = conv_out[off + i] as f64; ss += v * v; }
            let inv = 1.0f32 / ((ss as f32) + eps).sqrt();
            for i in 0..ds { conv_out[off + i] *= inv; }
        }
    }

    crate::prof::add(&crate::prof::SSM_CONV, _tc);
    let _td = std::time::Instant::now();
    // 2. delta-rule recurrence per value head (persistent pool, built once)
    let q_scale = 1.0f32 / (ds as f32).sqrt();
    let mut att = vec![0.0f32; inner];
    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(7).min(nv);
    let err = std::sync::atomic::AtomicBool::new(false);
    let attp = att.as_mut_ptr() as usize;
    let stp = st.ssm.as_mut_ptr() as usize;
    let conv = &conv_out[..];
    let alpha_s = &alpha[..];
    let beta_s = &beta[..];
    let z_s = &z[..];
    let norm_s = &norm_w[..];
    crate::pool::run(workers, |tid, nthr| {
        let per = (nv + nthr - 1) / nthr;
        let h0 = tid * per;
        let h1 = (h0 + per).min(nv);
        for vh in h0..h1 {
            let kh = vh % nkh;
            let q = &conv[kh * ds..(kh + 1) * ds];
            let k = &conv[kd + kh * ds..kd + (kh + 1) * ds];
            let v = &conv[2 * kd + vh * ds..2 * kd + (vh + 1) * ds];
            let o = unsafe { std::slice::from_raw_parts_mut((attp as *mut f32).add(vh * ds), ds) };
            let state = unsafe { std::slice::from_raw_parts_mut((stp as *mut f32).add(vh * ds * ds), ds * ds) };
            if delta_rule_step(state, q, k, v, alpha_s[vh], beta_s[vh], q_scale, o, ds).is_err() {
                err.store(true, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            let mean = o.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / ds as f64;
            let rinv = 1.0f32 / ((mean as f32) + eps).sqrt();
            let zoff = vh * ds;
            for i in 0..ds {
                o[i] = o[i] * rinv * norm_s[i] * sigmoid(z_s[zoff + i]);
            }
        }
    });
    if err.load(std::sync::atomic::Ordering::Relaxed) { return Err("delta_rule_step buffer error".into()); }

    crate::prof::add(&crate::prof::SSM_DELTA, _td);
    let _to = std::time::Instant::now();
    // 4. output projection [inner -> embd]
    let out = ws.matvec(&format!("{p}.ssm_out.weight"), &att)?;
    crate::prof::add(&crate::prof::SSM_OUT, _to);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_rule_identity_first_step() {
        let dim = 4usize;
        let mut state = vec![0.0f32; dim * dim];
        let q = [1.0f32, 0.0, 0.0, 0.0];
        let k = [1.0f32, 0.0, 0.0, 0.0];
        let v = [1.0f32, 2.0, 3.0, 4.0];
        let mut o = vec![0.0f32; dim];
        delta_rule_step(&mut state, &q, &k, &v, 1.0, 1.0, 1.0, &mut o, dim).unwrap();
        // state row j = v[j] * k, output = state . q = v
        assert_eq!(o, v);
        assert_eq!(state[0], 1.0);
        assert_eq!(state[dim], 2.0);
        // second step with alpha=0, beta=0 leaves output 0 and state unchanged? alpha=0 zeroes state
        let mut o2 = vec![0.0f32; dim];
        delta_rule_step(&mut state, &q, &k, &v, 0.0, 0.0, 1.0, &mut o2, dim).unwrap();
        assert_eq!(o2, [0.0f32; 4]);
        assert!(state.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn delta_rule_four_row_block_matches_scalar_bits() {
        let dim = 12usize;
        let mut st_a: Vec<f32> = (0..dim * dim).map(|i| ((i * 7 % 31) as f32 - 15.0) * 0.013).collect();
        let mut st_b = st_a.clone();
        let q: Vec<f32> = (0..dim).map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.07).collect();
        let k: Vec<f32> = (0..dim).map(|i| ((i * 3 % 19) as f32 - 9.0) * 0.05).collect();
        let v: Vec<f32> = (0..dim).map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.03).collect();
        let mut oa = vec![0.0f32; dim];
        let mut ob = vec![0.0f32; dim];
        delta_rule_step(&mut st_a, &q, &k, &v, 0.73, 0.91, 0.37, &mut oa, dim).unwrap();
        for j in 0..dim {
            let row = &mut st_b[j * dim..(j + 1) * dim];
            let mut sk = 0.0f32;
            for p in 0..dim { row[p] *= 0.73; sk += row[p] * k[p]; }
            let d = (v[j] - sk) * 0.91;
            let mut so = 0.0f32;
            for p in 0..dim { row[p] += d * k[p]; so += row[p] * q[p]; }
            ob[j] = so * 0.37;
        }
        assert_eq!(oa.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   ob.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        assert_eq!(st_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                   st_b.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }

    #[test]
    fn delta_rule_decays_and_writes_back() {
        let dim = 2usize;
        let mut state = vec![0.0f32; 4];
        let q = [1.0f32, 1.0];
        let k = [1.0f32, 0.0];
        let v = [2.0f32, 0.0];
        let mut o = vec![0.0f32; 2];
        delta_rule_step(&mut state, &q, &k, &v, 1.0, 1.0, 0.5, &mut o, dim).unwrap();
        // row0: [2,0]; row1: [0,0]; dot with q = 2 * 0.5 = 1; o[1]=0
        assert!((o[0] - 1.0).abs() < 1e-6);
        assert_eq!(o[1], 0.0);
        assert_eq!(state[0], 2.0);
        assert_eq!(state[2], 0.0);
    }
}


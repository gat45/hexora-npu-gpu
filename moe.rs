//! qwen4exp routed+shared MoE block over streamed weights:
//! router top-k softmax over 256 experts + shared expert gated by sigmoid.
//! All weights stay in the mmap'd trunk/expert files; only rows touched are read.

use crate::experts::ExpertLayer;
use crate::qwen4::moe_top_k;
use crate::qweights::WeightStore;

fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }
fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

pub struct MoeResult {
    pub output: Vec<f32>,
    pub routes: Vec<(usize, f32)>,
    pub shared_gate: f32,
    /// Actual router logits (used only to update look-ahead residual state).
    pub router_logits: Vec<f32>,
    /// Optional next-layer router logits computed in the same dense batch
    /// (look-ahead prediction projection, same input `xn`).
    pub next_router_logits: Option<Vec<f32>>,
}

/// Router + shared gate/up projections for one layer.  When `next_router` is
/// given, its logits are computed in the same dense batch (all read the same
/// hidden vector), so look-ahead prediction costs no extra DSP roundtrip.
pub struct MoePre {
    pub logits: Vec<f32>,
    pub gate: Option<Vec<f32>>,
    pub up: Option<Vec<f32>>,
    pub next_logits: Option<Vec<f32>>,
}

pub fn moe_router_pre(
    ws: &WeightStore,
    layer: usize,
    xn: &[f32],
    next_router: Option<&str>,
) -> Result<MoePre, String> {
    let e = xn.len();
    if e == 0 { return Err("empty hidden".into()); }
    let p = format!("blk.{layer}");
    // 1. router logits + shared expert gate/up in one batched request: all
    // three tensors read the same hidden vector and none depends on routing.
    let ti = std::time::Instant::now();
    let dense = crate::npu::dense_requested() && crate::npu::flag("HEXORA_DENSE_BATCH");
    let (logits, gate, up, next_logits) = if dense {
        let rname = format!("{p}.ffn_gate_inp.weight");
        let gname = format!("{p}.ffn_gate_shexp.weight");
        let uname = format!("{p}.ffn_up_shexp.weight");
        if let Some(nn) = next_router {
            let names = [rname.clone(), gname.clone(), uname.clone(), nn.to_string()];
            if let Some([lg, gt, upv, nl]) = ws.try_batch(&names, xn) {
                (lg, Some(gt), Some(upv), Some(nl))
            } else if let Some([lg, gt, upv]) = ws.try_batch(&[rname.clone(), gname, uname], xn) {
                (lg, Some(gt), Some(upv), None)
            } else {
                (ws.matvec(&rname, xn)?, None, None, None)
            }
        } else {
            let names = [rname.clone(), gname, uname];
            if let Some([lg, gt, upv]) = ws.try_batch(&names, xn) {
                (lg, Some(gt), Some(upv), None)
            } else {
                (ws.matvec(&rname, xn)?, None, None, None)
            }
        }
    } else {
        (ws.matvec(&format!("{p}.ffn_gate_inp.weight"), xn)?, None, None, None)
    };
    crate::prof::add(&crate::prof::MOE_ROUTER, ti);
    Ok(MoePre { logits, gate, up, next_logits })
}

/// Compute one qwen4exp MoE FFN block for one token hidden vector `xn` using
/// projections already computed by `moe_router_pre`.
pub fn moe_block_pre(
    ws: &WeightStore,
    experts: &ExpertLayer,
    layer: usize,
    xn: &[f32],
    n_expert: usize,
    n_used: usize,
    expert_ff: usize,
    pre: MoePre,
) -> Result<MoeResult, String> {
    let e = xn.len();
    if e == 0 { return Err("empty hidden".into()); }
    let p = format!("blk.{layer}");
    let logits = pre.logits;
    let gate = pre.gate;
    let up = pre.up;
    let ti = std::time::Instant::now();
    if logits.len() != n_expert { return Err(format!("router produced {} logits, expected {n_expert}", logits.len())); }
    let routes = moe_top_k(&logits, n_used);
    crate::expert_trace::record(layer, &routes);
    crate::prof::add(&crate::prof::MOE_TOPK, ti);

    // 2. shared expert gate/up + activation (independent of routing, so the
    // down projection can be queued with the routed experts in one opbatch).
    let ti = std::time::Instant::now();
    let sh_gate_w = ws.tensor_f32(&format!("{p}.ffn_gate_inp_shexp.weight"))?;
    if sh_gate_w.len() != e { return Err(format!("shexp gate vector {} != {e}", sh_gate_w.len())); }
    let mut dot = 0.0f64;
    for i in 0..e { dot += sh_gate_w[i] as f64 * xn[i] as f64; }
    let shared_gate = sigmoid(dot as f32);
    let [gate, up] = if let (Some(g), Some(u)) = (gate, up) {
        [g, u]
    } else {
        ws.projections([
            format!("{p}.ffn_gate_shexp.weight"),
            format!("{p}.ffn_up_shexp.weight"),
        ],xn)?
    };
    // The shared expert FFN width is its own tensor width (shared_ff), not necessarily expert_ff.
    let shared_ff = gate.len();
    if shared_ff == 0 || up.len() != shared_ff {
        return Err(format!("shared expert shape {} / {} mismatch", gate.len(), up.len()));
    }
    let mut act = vec![0.0f32; shared_ff];
    for i in 0..shared_ff { act[i] = silu(gate[i]) * up[i]; }
    crate::prof::add(&crate::prof::MOE_SHARED, ti);

    // 3. routed experts (weighted sum) + shared down in one DSP opbatch
    let mut out = vec![0.0f32; e];
    let npu_ready = crate::npu::available();
    let ti = std::time::Instant::now();
    let mut sh_done: Option<Vec<f32>> = None;
    let grouped = if npu_ready && crate::npu::group_requested() {
        let ids:Vec<u32>=routes.iter().map(|r| r.0 as u32).collect();
        let layers=ws.gguf.str("general.architecture")
            .and_then(|a| ws.gguf.u64(&format!("{a}.block_count"))).unwrap_or(0);
        let mut gs = None;
        let fragment = std::env::var("HEXORA_MOE_FRAGMENT").ok()
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let overlap = crate::npu::env_flag("HEXORA_MOE_OVERLAP", true);
        if !overlap && !(1..ids.len()).contains(&fragment) && crate::npu::env_flag("HEXORA_OPBATCH", true) {
            if let Some(h) = ws.dense_handle(&format!("{p}.ffn_down_shexp.weight")) {
                if let Some((gr, sh)) = crate::npu::routed_group_shared(
                    &experts.path_str(), layer, layers as usize, &ids, experts.expert_stride(),
                    xn, expert_ff, h, shared_ff, e, &act) {
                    sh_done = Some(sh);
                    gs = Some(gr);
                }
            }
        }
        gs.or_else(|| crate::npu::routed_group(&experts.path_str(),layer,layers as usize,&ids,experts.expert_stride(),xn,expert_ff))
    } else {None};
    crate::prof::add(&crate::prof::MOE_GROUP, ti);
    let ti = std::time::Instant::now();
    for (rank,&(ex, wt)) in routes.iter().enumerate() {
        let y = if let Some(batch)=&grouped {
            batch[rank*e..(rank+1)*e].to_vec()
        } else if npu_ready {
            let stride = experts.expert_stride();
            let path = experts.path_str();
            let off = (ex * stride) as u64;
            match crate::npu::tiled_ffn_file(&path, off, stride, xn, e, expert_ff) {
                Ok(y) => y,
                Err(_msg) => match experts.expert_bytes(ex) {
                    Some(w) => match crate::npu::tiled_ffn(w, xn, e, expert_ff) {
                        Ok(y) => y,
                        Err(msg) => {
                            eprintln!("HEXORA_NPU: expert {ex} echec ({msg}) -> CPU");
                            crate::npu::note_fallback();
                            experts.ffn(ex, xn)?
                        }
                    },
                    None => { crate::npu::note_fallback(); experts.ffn(ex, xn)? }
                },
            }
        } else {
            experts.ffn(ex, xn)?
        };
        let y = if npu_ready && std::env::var("HEXORA_NPU_EXPERT_CHECK").ok().as_deref() == Some("1") {
            let reference = experts.ffn(ex, xn)?;
            if y.len() != reference.len() || !y.iter().zip(&reference).all(|(a,b)| a.to_bits() == b.to_bits()) {
                crate::npu::note_fallback();
                reference
            } else { y }
        } else { y };
        if y.len() != e { return Err(format!("expert {ex}: output {} != {e}", y.len())); }
        for i in 0..e { out[i] += wt * y[i]; }
    }

    crate::prof::add(&crate::prof::MOE_REST, ti);
    let ti = std::time::Instant::now();
    // 4. shared expert down (already computed by the opbatch when available)
    let sh = match sh_done {
        Some(v) => v,
        None => ws.matvec(&format!("{p}.ffn_down_shexp.weight"), &act)?,
    };
    if sh.len() != e { return Err(format!("shared down {} != {e}", sh.len())); }
    for i in 0..e { out[i] += shared_gate * sh[i]; }
    crate::prof::add(&crate::prof::MOE_SHARED, ti);

    Ok(MoeResult { output: out, routes, shared_gate, router_logits: logits,
        next_router_logits: pre.next_logits })
}

/// Compute one complete qwen4exp MoE FFN block (no look-ahead projection).
pub fn moe_block(
    ws: &WeightStore,
    experts: &ExpertLayer,
    layer: usize,
    xn: &[f32],
    n_expert: usize,
    n_used: usize,
    expert_ff: usize,
) -> Result<MoeResult, String> {
    let pre = moe_router_pre(ws, layer, xn, None)?;
    moe_block_pre(ws, experts, layer, xn, n_expert, n_used, expert_ff, pre)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mmap::MappedFile;
    use crate::qwen4::Qwen4Config;
    use std::fs::File;
    use std::io::Write;

    fn put_str(b: &mut Vec<u8>, s: &str) { b.extend_from_slice(&(s.len() as u64).to_le_bytes()); b.extend_from_slice(s.as_bytes()); }
    fn put_kv_str(b: &mut Vec<u8>, k: &str, v: &str) { put_str(b, k); b.extend_from_slice(&8u32.to_le_bytes()); put_str(b, v); }
    fn put_kv_u64(b: &mut Vec<u8>, k: &str, v: u64) { put_str(b, k); b.extend_from_slice(&10u32.to_le_bytes()); b.extend_from_slice(&v.to_le_bytes()); }
    fn put_kv_f32(b: &mut Vec<u8>, k: &str, v: f32) { put_str(b, k); b.extend_from_slice(&6u32.to_le_bytes()); b.extend_from_slice(&v.to_le_bytes()); }

    #[test]
    fn moe_block_routes_and_adds_shared_expert() {
        // tiny synthetic trunk: embd=64, experts=2 (top1), ff=32
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target").join("test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let (e, ff, n_exp) = (64usize, 32usize, 2usize);
        let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        fn add(tensors: &mut Vec<(String, Vec<u64>, Vec<f32>)>, name: &str, dims: &[usize], val: f32) -> usize {
            let n: usize = dims.iter().product();
            let idx = tensors.len();
            tensors.push((name.to_string(), dims.iter().map(|&d| d as u64).collect(), vec![val; n]));
            idx
        }
        let ri = add(&mut tensors, "blk.0.ffn_gate_inp.weight", &[e, n_exp], 0.0);
        for i in 0..e { tensors[ri].2[i] = 1.0; } // row 0 cols 0..e = 1.0
        add(&mut tensors, "blk.0.ffn_gate_inp_shexp.weight", &[e], 0.0);
        add(&mut tensors, "blk.0.ffn_gate_shexp.weight", &[e, ff], 0.0);
        add(&mut tensors, "blk.0.ffn_up_shexp.weight", &[e, ff], 0.0);
        add(&mut tensors, "blk.0.ffn_down_shexp.weight", &[ff, e], 0.0);
        let mut gg = Vec::new();
        gg.extend_from_slice(b"GGUF"); gg.extend_from_slice(&3u32.to_le_bytes());
        gg.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        gg.extend_from_slice(&1u64.to_le_bytes());
        put_kv_str(&mut gg, "general.architecture", "qwen4exp");
        let mut off = 0u64;
        for (name, dims, data) in &tensors {
            put_str(&mut gg, name); gg.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims { gg.extend_from_slice(&d.to_le_bytes()); }
            gg.extend_from_slice(&0u32.to_le_bytes()); gg.extend_from_slice(&off.to_le_bytes());
            off += (data.len() * 4) as u64;
        }
        while gg.len() % 32 != 0 { gg.push(0); }
        for (_, _, data) in &tensors { for v in data { gg.extend_from_slice(&v.to_le_bytes()); } }
        let gp = dir.join(format!("moe_trunk_test_{}.gguf", std::process::id()));
        File::create(&gp).unwrap().write_all(&gg).unwrap();
        // tiled expert file: 2 experts, all weights +1 (nibbles 9, d=1)
        let ep = dir.join(format!("moe_expert_test_{}.bin", std::process::id()));
        let bpt = e * ff / 32 * 18;
        let stride = bpt * 3;
        let mut eb = vec![0u8; stride * n_exp];
        for x in 0..n_exp {
            for t in 0..3 {
                let base = x * stride + t * bpt;
                for tile_i in 0..bpt / 576 {
                    let tile = &mut eb[base + tile_i * 576..base + (tile_i + 1) * 576];
                    for v in &mut tile[..512] { *v = 0x99; }
                    for r in 0..32 { tile[512 + 2 * r] = 0x00; tile[512 + 2 * r + 1] = 0x3c; }
                }
            }
        }
        File::create(&ep).unwrap().write_all(&eb).unwrap();
        let ws = WeightStore::open(&gp).unwrap();
        let ly = ExpertLayer::open(&ep, n_exp, e, ff).unwrap();
        let x = vec![1.0f32; e];
        let r = moe_block(&ws, &ly, 0, &x, n_exp, 1, ff).unwrap();
        assert_eq!(r.routes.len(), 1);
        assert_eq!(r.routes[0].0, 0);
        assert!((r.shared_gate - 0.5).abs() < 1e-6);
        assert!(r.output.iter().all(|v| (v - 131072.0).abs() < 1.0), "out0={}", r.output[0]);
        let _ = Qwen4Config::from_gguf;
        let _ = MappedFile::open;
        let _ = std::fs::remove_file(&gp);
        let _ = std::fs::remove_file(&ep);
    }
}

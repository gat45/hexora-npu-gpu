//! Full qwen4exp 40-layer forward assembly over streamed weights:
//! token embedding (Q4_K) -> 4 hyper-connection streams -> per layer
//! [PLE if layer 1] -> HC mix -> SSM/GDN or full attention -> HC combine ->
//! HC mix FFN -> MoE (top-8 experts from tiled files + shared expert) ->
//! HC combine -> final HC head mixer -> output head logits.

use crate::attention::{attn_step, AttnState};
use crate::experts::ExpertLayer;
use crate::moe::moe_projected;
use crate::ple::{ple_apply, PleState};
use crate::descriptor::{Backend, EngineDescriptor};
use crate::engine::{Engine, EngineError, GenerationConfig, Request, TokenEvent};
use crate::pressure::{PressureController, PressureDecision, PressureSample};
use crate::qweights::WeightStore;
use crate::qwen4::{validate_layout, Qwen4Config};
use crate::ssm::{ssm_step, SsmState};
use crate::tokenizer::Tokenizer;
use crate::quant::dequantize;
use std::path::{Path, PathBuf};

struct LayerStates {
    ssm: Option<SsmState>,
    attn: Option<AttnState>,
}

pub struct Qwen4Model {
    pub ws: WeightStore,
    pub cfg: Qwen4Config,
    pub tokenizer: Tokenizer,
    experts_dir: PathBuf,
    expert_layers: Vec<Option<ExpertLayer>>,
    layers: Vec<LayerStates>,
    ple_state: Option<PleState>,
    transitions: Option<crate::TransitionTable>,
    predictor: Option<crate::lookahead::Predictor>,
    tokens: Vec<u32>,
    pos: usize,
    pub max_ctx: usize,
}

fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

impl Qwen4Model {
    pub fn new(path: &Path, experts_dir: &Path, max_ctx: usize) -> Result<Self, String> {
        let ws = WeightStore::open(path)?;
        let cfg = Qwen4Config::from_gguf(&ws.gguf)?;
        let rep = validate_layout(&ws.gguf, &cfg)?;
        if rep.experts != cfg.n_expert { return Err("expert count mismatch".into()); }
        let tokenizer = Tokenizer::from_gguf(&ws.gguf)?;
        if tokenizer.vocab_size() != cfg.n_vocab { return Err("vocab size mismatch".into()); }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer { layers.push(LayerStates { ssm: None, attn: None }); }
        let ple_state = if cfg.ple_layers.is_empty() { None } else { Some(PleState::new(&cfg)) };
        let stride = (cfg.n_embd / 32) * (cfg.expert_ff / 32) * 1728;
        let transitions = crate::npu::flag("HEXORA_TRANSITIONS")
            .then(|| crate::TransitionTable::with_limit(16384));
        let predictor = if transitions.is_none() && crate::npu::flag("HEXORA_PREDICT") && cfg.n_expert > 0
            && (Self::bank_has_overflow(cfg.n_layer, cfg.n_expert, stride)
                || crate::npu::flag("HEXORA_PREDICT_ALWAYS")) {
            Some(crate::lookahead::Predictor::new(cfg.n_layer, cfg.n_expert))
        } else { None };
        Ok(Self {
            ws, cfg, tokenizer,
            experts_dir: experts_dir.to_path_buf(),
            expert_layers: (0..0).map(|_| None).collect(),
            layers, ple_state, transitions, predictor, tokens: Vec::new(), pos: 0, max_ctx,
        })
    }

    fn init_vectors(&mut self) {
        if self.expert_layers.is_empty() {
            self.expert_layers = (0..self.cfg.n_layer).map(|_| None).collect();
        }
    }

    pub fn reset(&mut self) {
        crate::ssm::gdn_reset();
        crate::attention::attn_reset();
        self.layers = (0..self.cfg.n_layer).map(|_| LayerStates { ssm: None, attn: None }).collect();
        self.ple_state = if self.cfg.ple_layers.is_empty() { None } else { Some(PleState::new(&self.cfg)) };
        if self.predictor.is_some() {
            self.predictor = Some(crate::lookahead::Predictor::new(self.cfg.n_layer, self.cfg.n_expert));
        }
        if self.transitions.is_some() {
            self.transitions = Some(crate::TransitionTable::with_limit(16384));
        }
        self.tokens.clear();
        self.pos = 0;
    }

    pub fn cfg_arch(&self) -> &str { "qwen4exp" }

    fn token_embedding(&self, token: u32) -> Result<Vec<f32>, String> {
        let name = "token_embd.weight";
        let t = self.ws.tensor_info(name)?.clone();
        if t.dims.len() < 2 || t.dims[0] as usize != self.cfg.n_embd {
            return Err("token_embd shape mismatch".into());
        }
        let row = token as usize;
        let rows = (t.elements() / self.cfg.n_embd as u64) as usize;
        if row >= rows { return Err(format!("token {token} >= vocab {rows}")); }
        let bytes = self.ws.row_bytes(name, row)?;
        dequantize(t.ty, bytes, self.cfg.n_embd).map_err(|e| format!("token_embd row {row}: {e}"))
    }

    fn hc_mix(
        &self,
        prefix: &str,
        res: &[f32],
        inject_name: Option<&str>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let dm = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let d = hc * dm;
        if res.len() != d { return Err(format!("hc res {} != {d}", res.len())); }
        let tn = std::time::Instant::now();
        let norm = self.ws.tensor_f32(&format!("{prefix}_norm.weight"))?;
        if norm.len() != d { return Err(format!("{prefix}_norm {} != {d}", norm.len())); }
        let mut xn = vec![0.0f32; d];
        for s in 0..hc {
            let off = s * dm;
            let mut ss = 0.0f64;
            for i in 0..dm { let v = res[off + i] as f64; ss += v * v; }
            let inv = 1.0f32 / ((ss / dm as f64) as f32 + self.cfg.rms_eps).sqrt();
            for i in 0..dm { xn[off + i] = res[off + i] * inv * norm[off + i]; }
        }
        crate::prof::add(&crate::prof::HC_NORM, tn);
        let inv_hc = 1.0f32 / hc as f32;
        if crate::npu::flag("HEXORA_DSPQUEUE") && crate::npu::flag("HEXORA_HC_FUSE") && dm <= 2048 && hc <= 4 {
            let down = format!("{prefix}_down.weight");
            let up = format!("{prefix}_up.weight");
            if let (Some(dh), Some(uh)) = (self.ws.dense_handle(&down), self.ws.dense_handle(&up)) {
                if let Some(iname) = inject_name {
                    if let Some(ih) = self.ws.dense_handle(iname) {
                        let mut mix = vec![0.0f32; dm];
                        let mut inj = vec![0.0f32; hc];
                        if crate::npu::hc_mix_inj(dh, uh, ih, &xn, dm, hc, &mut mix, &mut inj) {
                            return Ok((mix, inj));
                        }
                    }
                } else {
                    let mut mix = vec![0.0f32; dm];
                    if crate::npu::hc_mix(dh, uh, &xn, dm, hc, &mut mix) {
                        return Ok((mix, vec![0.0f32; hc]));
                    }
                }
            }
        }
        // Batch the two projections that both read xn: the down projection
        // and the inject vector (one dspqueue request instead of a CPU matvec
        // plus a DSP matvec). Falls back to separate calls when unsupported.
        let mut down_pre: Option<Vec<f32>> = None;
        let mut inj_pre: Option<Vec<f32>> = None;
        if let Some(iname) = inject_name {
            // Batch the inject vector with the down projection in one request.
            // Small Q4_K tensors (rows < 32) use a DSP exact-f32 dot kernel
            // (kind 4) that matches the host row_dot bit for bit, so this
            // preserves the logits while removing the CPU matvec.
            if crate::npu::env_flag("HEXORA_HC_BATCH", false) && crate::npu::dense_requested() && crate::npu::flag("HEXORA_DENSE_BATCH") {
                let names = [format!("{prefix}_down.weight"), iname.to_string()];
                if let Some([dn, ij]) = self.ws.try_batch(&names, &xn) {
                    if ij.len() == hc { inj_pre = Some(ij); down_pre = Some(dn); }
                }
            }
        }
        let ti = std::time::Instant::now();
        let inj = match inj_pre {
            Some(v) => v,
            None => match inject_name {
                Some(name) => self.ws.matvec(name, &xn)?,
                None => vec![0.0f32; hc],
            },
        };
        crate::prof::add(&crate::prof::HC_INJ, ti);
        if inj.len() != hc { return Err(format!("hc inject {} != {hc}", inj.len())); }
        let td = std::time::Instant::now();
        let mut lo = match down_pre {
            Some(v) => v,
            None => self.ws.matvec(&format!("{prefix}_down.weight"), &xn)?,
        };
        crate::prof::add(&crate::prof::HC_DOWN, td);
        let ta = std::time::Instant::now();
        for v in lo.iter_mut() { let x = *v * inv_hc; *v = silu(x); }
        crate::prof::add(&crate::prof::HC_ACT, ta);
        let tu = std::time::Instant::now();
        let g = self.ws.matvec(&format!("{prefix}_up.weight"), &lo)?;
        crate::prof::add(&crate::prof::HC_UP, tu);
        if g.len() != d { return Err(format!("{prefix}_up output {} != {d}", g.len())); }
        let tmc = std::time::Instant::now();
        let mut mix = vec![0.0f32; dm];
        for c in 0..dm {
            let mut acc = 0.0f32;
            for s in 0..hc {
                acc += xn[s * dm + c] * sigmoid(g[s * dm + c]);
            }
            mix[c] = acc * inv_hc;
        }
        crate::prof::add(&crate::prof::HC_COMB, tmc);
        Ok((mix, inj))
    }

    fn hc_combine(res: &mut [f32], out: &[f32], inj: &[f32], hc: usize, dm: usize) {
        let inv = 1.0f32 / hc as f32;
        for s in 0..hc {
            let wt = 2.0f32 * sigmoid(inj[s] * inv);
            let off = s * dm;
            for i in 0..dm { res[off + i] += out[i] * wt; }
        }
    }

    // Current top-k capacity does not imply residence of future routes.
    fn bank_has_overflow(layers: usize, experts: usize, stride: usize) -> bool {
        let mib = std::env::var("HEXORA_BANK_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let size = stride.saturating_add(8191) & !4095;
        let slots = mib.saturating_mul(1 << 20) / size;
        mib > 0 && slots.min(3519) < layers.saturating_mul(experts)
    }

    fn expert_layer(&mut self, layer: usize) -> Result<&ExpertLayer, String> {
        self.init_vectors();
        if self.expert_layers[layer].is_none() {
            let path = self.experts_dir.join(format!("layer_{layer:03}.bin"));
            let el = ExpertLayer::open(&path, self.cfg.n_expert, self.cfg.n_embd, self.cfg.expert_ff)?;
            self.expert_layers[layer] = Some(el);
        }
        Ok(self.expert_layers[layer].as_ref().unwrap())
    }

    /// Forward one token, updating all recurrent/KV/PLE states; returns logits [n_vocab].
    pub fn forward_token(&mut self, token: u32) -> Result<Vec<f32>, String> {
        self.forward_token_impl(token, true)
    }

    /// Forward one token. When `want_logits` is false the final HC head mixer
    /// and the huge output projection are skipped (logits are only needed for
    /// the last token of a prompt, not for every prefill token).
    pub fn forward_token_impl(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, String> {
        self.forward_chunk(&[token], want_logits)
    }

    fn forward_chunk(&mut self, ids: &[u32], want_logits: bool) -> Result<Vec<f32>, String> {
        if ids.is_empty() { return Ok(Vec::new()); }
        if ids.len() > self.max_ctx.saturating_sub(self.pos) { return Err(format!("context full at {}", self.max_ctx)); }
        self.init_vectors();
        let dm = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let prof = std::env::var("HEXORA_PROF").map(|v| v == "1").unwrap_or(false);
        let mut t_emb = std::time::Duration::ZERO;
        let mut t_ple = std::time::Duration::ZERO;
        let mut t_hc1 = std::time::Duration::ZERO;
        let mut t_core = std::time::Duration::ZERO;
        let mut t_hc2 = std::time::Duration::ZERO;
        let mut t_moe = std::time::Duration::ZERO;
        let mut t_head = std::time::Duration::ZERO;
        let _t0 = std::time::Instant::now();
        let mut rows = Vec::with_capacity(ids.len());
        for &token in ids {
            let emb = self.token_embedding(token)?;
            rows.push(emb.repeat(hc));
        }
        t_emb += _t0.elapsed();
        crate::prof::add(&crate::prof::EMB, _t0);
        let pos = self.pos;
        self.tokens.extend_from_slice(ids);
        let debug_pred = crate::npu::flag("HEXORA_PREDICT_DEBUG");
        let mut pending_pred: Vec<u32> = Vec::new();
        let mut pred_us = 0u128;
        for l in 0..self.cfg.n_layer {
            let p = format!("blk.{l}");
            let mut mixes = Vec::with_capacity(ids.len());
            let mut injections = Vec::with_capacity(ids.len());
            for (offset, res) in rows.iter_mut().enumerate() {
                let pos = self.pos + offset;
                let _tp = std::time::Instant::now();
                if self.cfg.is_ple_layer(l) {
                    if let Some(ps) = self.ple_state.as_mut() {
                        ple_apply(&self.ws, &self.cfg, l, ps, res, &self.tokens[..=pos])?;
                    }
                }
                t_ple += _tp.elapsed();
                crate::prof::add(&crate::prof::PLE, _tp);
                let _tc1 = std::time::Instant::now();
                let (mix, inj) = self.hc_mix(&format!("{p}.hc_attn"), res, Some(&format!("{p}.hc_attn_inject.weight")))?;
                t_hc1 += _tc1.elapsed();
                let _tcore = std::time::Instant::now();
                let out = if self.cfg.is_full_attention(l) {
                    if self.layers[l].attn.is_none() {
                        self.layers[l].attn = Some(AttnState::new(&self.cfg, self.max_ctx));
                    }
                    attn_step(&self.ws, &self.cfg, l, self.layers[l].attn.as_mut().unwrap(), &mix, pos)?
                } else {
                    if self.layers[l].ssm.is_none() {
                        self.layers[l].ssm = Some(SsmState::new(&self.cfg));
                    }
                    ssm_step(&self.ws, &self.cfg, l, self.layers[l].ssm.as_mut().unwrap(), &mix)?
                };
                Self::hc_combine(res, &out, &inj, hc, dm);
                t_core += _tcore.elapsed();

                let _tc2 = std::time::Instant::now();
                let (mix2, inj2) = self.hc_mix(&format!("{p}.hc_ffn"), res, Some(&format!("{p}.hc_ffn_inject.weight")))?;
                t_hc2 += _tc2.elapsed();
                mixes.push(mix2);
                injections.push(inj2);
            }
            // Keep the native dense dispatch when enabled. A CPU substitution
            // for a quantized DSP projection can change the router top-k.
            let mut projected = Vec::new();
            if ids.len() > 1 && !crate::npu::dense_requested() {
                let start = std::time::Instant::now();
                let lg = self.ws.project_rows(&format!("{p}.ffn_gate_inp.weight"), &mixes)?;
                let gt = self.ws.project_rows(&format!("{p}.ffn_gate_shexp.weight"), &mixes)?;
                let up = self.ws.project_rows(&format!("{p}.ffn_up_shexp.weight"), &mixes)?;
                projected = lg.into_iter().zip(gt).zip(up).map(|((l,g),u)| [l,g,u]).collect();
                t_moe += start.elapsed();
                crate::prof::add(&crate::prof::MOE_ROUTER, start);
            }
            if ids.len()>1 && crate::npu::dense_requested() && crate::npu::flag("HEXORA_DENSE_BATCH")
                && crate::npu::flag("HEXORA_DSPQUEUE") && crate::npu::flag("HEXORA_PREFILL_DSP") {
                let start=std::time::Instant::now();
                match self.ws.prefill_moe(&p,&mixes) {
                    Some(batch) => projected=batch,
                    None => crate::npu::note_batch_error(),
                }
                if prof { eprintln!("HX_PREFILL_DSP layer={l} rows={} us={}",projected.len(),start.elapsed().as_micros()); }
                t_moe+=start.elapsed();
                crate::prof::add(&crate::prof::MOE_ROUTER,start);
            }
            let mut projected = projected.into_iter();
            self.expert_layer(l)?;
            let experts = self.expert_layers[l].as_ref().unwrap();
            for ((res, mix2), inj2) in rows.iter_mut().zip(&mixes).zip(&injections) {
                let previous = std::mem::take(&mut pending_pred);
                let _tmo = std::time::Instant::now();
                let r = moe_projected(&self.ws, experts, l, mix2, self.cfg.n_expert,
                    self.cfg.n_used, self.cfg.expert_ff, projected.next())?;
                if let Some(pred) = self.predictor.as_mut() {
                    pred.observe(l, &r.router_logits);
                }
                if debug_pred && !previous.is_empty() {
                    let hit = r.routes.iter().filter(|(i, _)| previous.contains(&(*i as u32))).count();
                    eprintln!("HX_PRED pos={pos} layer={l} k={} overlap={hit} pred={:?} actual={:?}",
                        previous.len(), previous, r.routes.iter().map(|(i, _)| *i as u32).collect::<Vec<_>>());
                }
                Self::hc_combine(res, &r.output, inj2, hc, dm);
                t_moe += _tmo.elapsed();
                // Submit only after consuming the previous staging job.
                if ids.len() == 1 && (self.predictor.is_some() || self.transitions.is_some())
                    && crate::npu::available() && crate::npu::group_requested() {
                    let start = std::time::Instant::now();
                    let next = l + 1;
                    let predicted = if let Some(table) = self.transitions.as_mut() {
                        let actual: Vec<_> = r.routes.iter().map(|r| r.0 as u32).collect();
                        table.observe(l as u32, &actual);
                        table.predict(next as u32, self.cfg.n_used)
                    } else if next < self.cfg.n_layer {
                        let name = format!("blk.{next}.ffn_gate_inp.weight");
                        match (self.predictor.as_mut(), self.ws.matvec(&name, mix2)) {
                            (Some(pred), Ok(scores)) => pred.predict(next, &scores, self.cfg.n_used)
                                .into_iter().map(|id| id as u32).collect(),
                            _ => Vec::new(),
                        }
                    } else { Vec::new() };
                    if next < self.cfg.n_layer && !predicted.is_empty() {
                        let path = self.experts_dir.join(format!("layer_{next:03}.bin"));
                        let ok = crate::npu::advise(&path.to_string_lossy(), next,
                            self.cfg.n_layer, &predicted, experts.expert_stride());
                        if debug_pred && ok { pending_pred = predicted; }
                    }
                    pred_us += start.elapsed().as_micros();
                }
            }
        }
        let res = rows.last().unwrap();
        if prof { eprintln!("HX_CHUNK pos={pos} rows={} predict_us={pred_us}", ids.len()); }
        // final hyper-connection head mixer (no inject) + output projection;
        // skipped for intermediate prompt tokens where logits are discarded.
        let mut logits = Vec::new();
        if want_logits {
            let _th = std::time::Instant::now();
            let (cur, _inj) = self.hc_mix("output_hc", &res, None)?;
            logits = self.ws.matvec("output.weight", &cur)?;
            t_head += _th.elapsed();
            crate::prof::add(&crate::prof::HEAD, _th);
        }
        if prof {
            let t = |c: &std::sync::atomic::AtomicU64| crate::prof::take(c) as f64 / 1000.0;
            eprintln!("HEXORA_P2 emb={:.1} ple={:.1} hc_norm={:.1} hc_inj={:.1} hc_down={:.1} hc_act={:.1} hc_up={:.1} hc_comb={:.1} ssm_proj={:.1} ssm_conv={:.1} ssm_delta={:.1} ssm_out={:.1} attn_proj={:.1} attn_core={:.1} attn_out={:.1} moe_router={:.1} moe_topk={:.1} moe_group={:.1} moe_shared={:.1} moe_rest={:.1} head={:.1}",
                t(&crate::prof::EMB), t(&crate::prof::PLE), t(&crate::prof::HC_NORM), t(&crate::prof::HC_INJ),
                t(&crate::prof::HC_DOWN), t(&crate::prof::HC_ACT), t(&crate::prof::HC_UP), t(&crate::prof::HC_COMB),
                t(&crate::prof::SSM_PROJ), t(&crate::prof::SSM_CONV), t(&crate::prof::SSM_DELTA), t(&crate::prof::SSM_OUT),
                t(&crate::prof::ATTN_PROJ), t(&crate::prof::ATTN_CORE), t(&crate::prof::ATTN_OUT),
                t(&crate::prof::MOE_ROUTER), t(&crate::prof::MOE_TOPK), t(&crate::prof::MOE_GROUP),
                t(&crate::prof::MOE_SHARED), t(&crate::prof::MOE_REST), t(&crate::prof::HEAD));
            eprintln!("HX_PHASE pos={pos} emb={} ple={} hc1={} core={} hc2={} moe={} head={}",t_emb.as_micros(),t_ple.as_micros(),t_hc1.as_micros(),t_core.as_micros(),t_hc2.as_micros(),t_moe.as_micros(),t_head.as_micros());
            eprintln!("HEXORA_PROF emb={}ms ple={}ms hc1={}ms core={}ms hc2={}ms moe={}ms head={}ms",
                t_emb.as_millis(), t_ple.as_millis(), t_hc1.as_millis(), t_core.as_millis(),
                t_hc2.as_millis(), t_moe.as_millis(), t_head.as_millis());
        }
        self.pos += ids.len();
        Ok(logits)
    }

    /// Forward a prompt: only the last token computes logits; earlier tokens
    /// advance state without running the output projection. Returns the last
    /// token's logits (empty only if `tokens` is empty).
    pub fn forward_tokens(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if tokens.is_empty() { return Ok(Vec::new()); }
        let width = std::env::var("HEXORA_PREFILL_BATCH").ok()
            .and_then(|s| s.parse::<usize>().ok()).unwrap_or(1).clamp(1, 32);
        self.prefill(tokens, width)
    }

    fn prefill(&mut self, tokens: &[u32], width: usize) -> Result<Vec<f32>, String> {
        if tokens.len() > self.max_ctx.saturating_sub(self.pos) {
            return Err("prompt exceeds remaining context".into());
        }
        // The current PLE history is shared by layers.
        let width = if self.cfg.ple_layers.len() > 1 { 1 } else { width };
        let mut chunks = tokens.chunks(width).peekable();
        let mut logits = Vec::new();
        while let Some(chunk) = chunks.next() {
            logits = self.forward_chunk(chunk, chunks.peek().is_none())?;
        }
        Ok(logits)
    }
}

fn sample_logits(logits: &[f32], temperature: f32, top_p: f32, seed: u64) -> u32 {
    if temperature <= 0.0 {
        let mut best = 0usize;
        for i in 1..logits.len() { if logits[i] > logits[best] { best = i; } }
        return best as u32;
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let mx = logits[idx[0]];
    let mut probs = Vec::with_capacity(idx.len());
    let mut sum = 0.0f64;
    for &i in &idx {
        let p = ((logits[i] - mx) / temperature).exp() as f64;
        probs.push(p);
        sum += p;
    }
    let mut cutoff = idx.len();
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        for (k, &p) in probs.iter().enumerate() {
            cum += p / sum;
            if cum >= top_p as f64 { cutoff = k + 1; break; }
        }
    }
    let keep: f64 = probs[..cutoff].iter().sum();
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    x ^= x >> 33; x = x.wrapping_mul(0xff51afd7ed558ccd); x ^= x >> 33;
    let r = (x as f64 / u64::MAX as f64) * keep;
    let mut acc = 0.0f64;
    for k in 0..cutoff { acc += probs[k]; if r <= acc { return idx[k] as u32; } }
    idx[cutoff - 1] as u32
}

/// Full qwen4exp engine behind the common `Engine` trait (streaming mmap weights).
pub struct Qwen4Engine {
    descriptor: EngineDescriptor,
    model: Qwen4Model,
    pressure: PressureController,
}

impl Qwen4Engine {
    pub fn load(
        model_path: &Path,
        experts_dir: &Path,
        context_tokens: usize,
        pressure: PressureController,
    ) -> Result<Self, String> {
        let model = Qwen4Model::new(model_path, experts_dir, context_tokens)?;
        let be = if crate::npu::available() { Backend::Htp } else { Backend::Cpu };
        let descriptor = EngineDescriptor {
            model_id: model_path.file_stem().and_then(|s| s.to_str()).unwrap_or("qwen4").to_string(),
            architecture: model.cfg_arch().to_string(),
            quantization: "gguf+mixed".into(),
            backend: be,
            context_tokens: context_tokens as u32,
        };
        Ok(Self { descriptor, model, pressure })
    }
    pub fn model_mut(&mut self) -> &mut Qwen4Model { &mut self.model }
}

impl Engine for Qwen4Engine {
    fn descriptor(&self) -> &EngineDescriptor { &self.descriptor }
    fn pressure(&mut self, sample: PressureSample) -> PressureDecision { self.pressure.update(sample) }
    fn generate(&mut self, request: Request, sink: &mut dyn FnMut(TokenEvent)) -> Result<(), EngineError> {
        let text = if request.prompt.contains("<|im_start|>") {
            request.prompt.clone()
        } else {
            Tokenizer::chatml(None, &request.prompt)
        };
        let ids = self.model.tokenizer.try_encode(&text, false).map_err(EngineError::InvalidRequest)?;
        if ids.is_empty() { return Err(EngineError::InvalidRequest("empty prompt".into())); }
        let cfg: GenerationConfig = request.config;
        if cfg.max_tokens == 0 {
            sink(TokenEvent::Finished { tokens: 0 });
            return Ok(());
        }
        self.model.reset();
        let mut logits = self.model.forward_tokens(&ids).map_err(EngineError::InvalidRequest)?;
        let mut out_ids = Vec::new();
        let mut sent_len = 0usize;
        for step in 0..cfg.max_tokens.max(1) {
            let next = sample_logits(&logits, cfg.temperature, 0.95, 42 + step as u64);
            if self.model.tokenizer.is_eog(next) { break; }
            out_ids.push(next);
            let full = self.model.tokenizer.decode(&out_ids);
            if full.len() > sent_len && full.is_char_boundary(sent_len) {
                let delta = full[sent_len..].to_string();
                sent_len = full.len();
                sink(TokenEvent::Text(delta));
            }
            if step + 1 < cfg.max_tokens {
                logits = self.model.forward_token(next).map_err(EngineError::InvalidRequest)?;
            }
        }
        sink(TokenEvent::Finished { tokens: out_ids.len() as u32 });
        Ok(())
    }
}


#[cfg(test)]
#[path = "tests/fixtures/prefill_fixture.rs"]
mod prefill_fixture;

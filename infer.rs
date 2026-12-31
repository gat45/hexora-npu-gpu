//! First real inference backend: dense decoder-only transformer on CPU (f32 math),
//! loading weights from GGUF through our own reader/tokenizer/quant primitives.
//!
//! Supported architecture subset: Llama/Qwen2/Qwen3-style dense layers with
//! RMSNorm, GQA attention, RoPE (half-rotation), SwiGLU FFN, tied or explicit
//! output head. Exotic Qwen4exp blocks (hyper-connections, PLE n-gram, hybrid
//! SSM/GDN, indexer, MoE expert streaming) are separate next-stage modules.

use crate::engine::{Engine, EngineError, GenerationConfig, Request, TokenEvent};
use crate::gguf::Gguf;
use crate::pressure::{PressureController, PressureDecision, PressureSample};
use crate::quant::dequantize;
use crate::tokenizer::Tokenizer;
use crate::descriptor::{Backend, EngineDescriptor};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub context_length: usize,
}

impl ModelConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {
        let arch = g.str("general.architecture").ok_or("missing general.architecture")?.to_string();
        let get = |k: &str| g.u64(&format!("{arch}.{k}")).ok_or_else(|| format!("missing {arch}.{k}")) as Result<u64, String>;
        let n_layer = get("block_count")? as usize;
        let n_embd = get("embedding_length")? as usize;
        let n_head = get("attention.head_count")? as usize;
        let n_head_kv = g.u64(&format!("{arch}.attention.head_count_kv")).unwrap_or(n_head as u64) as usize;
        let head_dim = g.u64(&format!("{arch}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or_else(|| n_embd / n_head.max(1));
        let n_ff = g.u64(&format!("{arch}.feed_forward_length")).unwrap_or((n_embd * 4) as u64) as usize;
        let n_vocab = g.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len()).ok_or("missing tokenizer tokens")?;
        let rope_theta = g.get(&format!("{arch}.rope.freq_base")).and_then(|v| v.as_f64()).unwrap_or(10000.0) as f32;
        let rms_eps = g.get(&format!("{arch}.attention.layer_norm_rms_epsilon")).and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32;
        let context_length = g.u64(&format!("{arch}.context_length")).unwrap_or(2048) as usize;
        if n_head == 0 || n_head_kv == 0 || head_dim == 0 || head_dim % 2 != 0 || n_head % n_head_kv != 0 || n_head.checked_mul(head_dim) != Some(n_embd) {
            return Err(format!("unsupported attention config heads={n_head} kv={n_head_kv} head_dim={head_dim} embd={n_embd}"));
        }
        Ok(Self { arch, n_layer, n_embd, n_head, n_head_kv, head_dim, n_ff, n_vocab, rope_theta, rms_eps, context_length })
    }
    pub fn kv_dim(&self) -> usize { self.n_head_kv * self.head_dim }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn cols(&self) -> usize { self.dims.first().copied().unwrap_or(0) }
    pub fn rows(&self) -> usize { if self.dims.is_empty() { 0 } else { self.data.len() / self.dims[0].max(1) } }
}

pub struct Model {
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    tensors: HashMap<String, Tensor>,
}

struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((self.0 >> 40) as u32 & 0xffffff) as f32 / 16777216.0;
        v * 2.0 - 1.0
    }
}

fn read_exact_at(f: &mut File, offset: u64, len: usize) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; len];
    f.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

impl Model {
    /// Load all tensors as f32 (bounded by max_weight_bytes to avoid accidental huge loads).
    pub fn load(path: &Path, max_weight_bytes: u64) -> Result<Self, String> {
        let g = Gguf::open(path).map_err(|e| e.to_string())?;
        let config = ModelConfig::from_gguf(&g)?;
        let tokenizer = Tokenizer::from_gguf(&g)?;
        let mut total_bytes = 0u64;
        let mut tensors = HashMap::with_capacity(g.tensors.len());
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        for t in &g.tensors {
            if !t.name.starts_with("blk.") && !matches!(t.name.as_str(), "token_embd.weight" | "output.weight" | "output_norm.weight") {
                continue;
            }
            let elems = t.elements() as usize;
            let spec = crate::quant::type_spec(t.ty).ok_or_else(|| format!("{}: unsupported quant type {}", t.name, t.ty))?;
            let nbytes = ((t.elements() + spec.block - 1) / spec.block * spec.bytes) as usize;
            // Dense CPU storage is f32 (4 bytes/element), not the quantized size.
            let dense_bytes = (elems as u64).checked_mul(4).ok_or_else(|| format!("{}: element count overflow", t.name))?;
            total_bytes = total_bytes.checked_add(dense_bytes)
                .ok_or_else(|| "model weight byte count overflow".to_string())?;
            if total_bytes > max_weight_bytes {
                return Err(format!("model dense f32 weights exceed CPU limit ({max_weight_bytes} bytes) at {}", t.name));
            }
            let bytes = read_exact_at(&mut f, g.data_offset + t.offset, nbytes)?;
            let data = dequantize(t.ty, &bytes, elems).map_err(|e| format!("{}: {e}", t.name))?;
            tensors.insert(t.name.clone(), Tensor { dims: t.dims.iter().map(|&d| d as usize).collect(), data });
        }
        Ok(Self { config, tokenizer, tensors })
    }

    fn tensor(&self, name: &str) -> Result<&Tensor, String> {
        self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))
    }

    fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let t = self.tensor(name)?;
        let cols = t.cols();
        if cols != x.len() { return Err(format!("{name}: cols {cols} != input {}", x.len())); }
        let rows = t.rows();
        let mut out = vec![0.0f32; rows];
        for r in 0..rows {
            let row = &t.data[r * cols..(r + 1) * cols];
            let mut acc = 0.0f64;
            for i in 0..cols { acc += row[i] as f64 * x[i] as f64; }
            out[r] = acc as f32;
        }
        Ok(out)
    }

    fn embedding(&self, token: u32) -> Result<Vec<f32>, String> {
        let t = self.tensor("token_embd.weight")?;
        let n_embd = self.config.n_embd;
        if t.cols() != n_embd { return Err("token_embd weight shape mismatch".into()); }
        let tok = token as usize;
        if tok >= t.rows() { return Err(format!("token {tok} out of vocab {}", t.rows())); }
        Ok(t.data[tok * n_embd..(tok + 1) * n_embd].to_vec())
    }

    fn rms_norm(x: &[f32], w: Option<&Tensor>, eps: f32) -> Vec<f32> {
        let mean = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len().max(1) as f64;
        let inv = 1.0f32 / ((mean as f32) + eps).sqrt();
        let mut out: Vec<f32> = x.iter().map(|&v| v * inv).collect();
        if let Some(w) = w {
            for i in 0..out.len().min(w.data.len()) { out[i] *= w.data[i]; }
        }
        out
    }

    fn attention_weights(x: &mut [f32], bias: Option<&Tensor>, norm: Option<&Tensor>,
                         width: usize, eps: f32) -> Result<(), String> {
        if let Some(b)=bias {
            if b.data.len()!=x.len() { return Err("invalid attention bias".into()); }
            for (v,w) in x.iter_mut().zip(&b.data) { *v+=w; }
        }
        if let Some(w)=norm {
            if w.data.len()!=width { return Err("invalid attention head norm".into()); }
            for head in x.chunks_exact_mut(width) {
                let normalized=Self::rms_norm(head,Some(w),eps);
                head.copy_from_slice(&normalized);
            }
        }
        Ok(())
    }

    fn rope(x: &mut [f32], head_dim: usize, pos: usize, theta: f32, adjacent: bool) {
        let half = head_dim / 2;
        for i in 0..half {
            let freq = 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            let (s, c) = angle.sin_cos();
            let (j,k)=if adjacent {(2*i,2*i+1)} else {(i,i+half)};
            let (a,b)=(x[j],x[k]);
            x[j]=a*c-b*s;
            x[k]=a*s+b*c;
        }
    }

    fn softmax_inplace(v: &mut [f32]) {
        let mut max = f32::NEG_INFINITY;
        for &x in v.iter() { if x > max { max = x; } }
        let mut sum = 0.0f32;
        for x in v.iter_mut() { *x = (*x - max).exp(); sum += *x; }
        let inv = 1.0 / sum.max(1e-20);
        for x in v.iter_mut() { *x *= inv; }
    }

    pub fn new_session(&self, max_ctx: usize) -> Session {
        let cap = max_ctx.min(self.config.context_length).max(1);
        let kv_dim = self.config.kv_dim();
        let mut layers = Vec::with_capacity(self.config.n_layer);
        for _ in 0..self.config.n_layer {
            layers.push(LayerKv { k: vec![0.0; cap * kv_dim], v: vec![0.0; cap * kv_dim], len: 0, cap });
        }
        Session { layers, max_ctx: cap }
    }

    /// Run one token at absolute position `pos`, updating KV cache; returns logits.
    pub fn forward_token(&self, token: u32, pos: usize, sess: &mut Session) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        if pos >= sess.max_ctx { return Err(format!("position {pos} exceeds context {}", sess.max_ctx)); }
        let mut x = self.embedding(token)?;
        let kv_dim = cfg.kv_dim();
        for layer in 0..cfg.n_layer {
            let prefix = format!("blk.{layer}");
            let norm_w = self.tensor(&format!("{prefix}.attn_norm.weight"))?;
            let xn = Self::rms_norm(&x, Some(norm_w), cfg.rms_eps);
            let q = self.matvec(&format!("{prefix}.attn_q.weight"), &xn)?;
            let mut k = self.matvec(&format!("{prefix}.attn_k.weight"), &xn)?;
            let mut v = self.matvec(&format!("{prefix}.attn_v.weight"), &xn)?;
            if q.len() != cfg.n_embd || k.len() != kv_dim || v.len() != kv_dim {
                return Err(format!("layer {layer}: attention projection shape mismatch q={} k={} v={} expected {} {}", q.len(), k.len(), v.len(), cfg.n_embd, kv_dim));
            }
            let mut q = q;
            for (name,values) in [("q",&mut q),("k",&mut k),("v",&mut v)] {
                let bias=self.tensors.get(&format!("{prefix}.attn_{name}.bias"));
                let norm=self.tensors.get(&format!("{prefix}.attn_{name}_norm.weight"));
                Self::attention_weights(values,bias,norm,cfg.head_dim,cfg.rms_eps)?;
            }
            for h in 0..cfg.n_head {
                let off = h * cfg.head_dim;
                Self::rope(&mut q[off..off + cfg.head_dim], cfg.head_dim, pos, cfg.rope_theta, cfg.arch=="llama");
            }
            for h in 0..cfg.n_head_kv {
                let off = h * cfg.head_dim;
                Self::rope(&mut k[off..off + cfg.head_dim], cfg.head_dim, pos, cfg.rope_theta, cfg.arch=="llama");
            }
            // append to cache
            {
                let lk = &mut sess.layers[layer];
                if lk.len >= lk.cap { return Err("KV cache full".into()); }
                lk.k[lk.len * kv_dim..(lk.len + 1) * kv_dim].copy_from_slice(&k);
                lk.v[lk.len * kv_dim..(lk.len + 1) * kv_dim].copy_from_slice(&v);
                lk.len += 1;
            }
            let n_rep = cfg.n_head / cfg.n_head_kv;
            let mut attn = vec![0.0f32; cfg.n_embd];
            let lk = &sess.layers[layer];
            let t_len = lk.len;
            let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
            for h in 0..cfg.n_head {
                let kvh = h / n_rep.max(1);
                let qoff = h * cfg.head_dim;
                let koff = kvh * cfg.head_dim;
                let mut scores = vec![0.0f32; t_len];
                for t in 0..t_len {
                    let kk = &lk.k[t * kv_dim + koff..t * kv_dim + koff + cfg.head_dim];
                    let mut acc = 0.0f64;
                    for i in 0..cfg.head_dim { acc += q[qoff + i] as f64 * kk[i] as f64; }
                    scores[t] = (acc as f32) * scale;
                }
                Self::softmax_inplace(&mut scores);
                let out = &mut attn[qoff..qoff + cfg.head_dim];
                for t in 0..t_len {
                    let w = scores[t];
                    let vv = &lk.v[t * kv_dim + koff..t * kv_dim + koff + cfg.head_dim];
                    for i in 0..cfg.head_dim { out[i] += w * vv[i]; }
                }
            }
            let attn_proj = self.matvec(&format!("{prefix}.attn_output.weight"), &attn)?;
            for i in 0..x.len() { x[i] += attn_proj[i]; }

            let ffn_norm_w = self.tensor(&format!("{prefix}.ffn_norm.weight"))?;
            let xn2 = Self::rms_norm(&x, Some(ffn_norm_w), cfg.rms_eps);
            let gate = self.matvec(&format!("{prefix}.ffn_gate.weight"), &xn2)?;
            let up = self.matvec(&format!("{prefix}.ffn_up.weight"), &xn2)?;
            if gate.len() != cfg.n_ff || up.len() != cfg.n_ff {
                return Err(format!("layer {layer}: ffn shape mismatch"));
            }
            let mut act = vec![0.0f32; cfg.n_ff];
            for i in 0..cfg.n_ff {
                let g = gate[i];
                let silu = g / (1.0 + (-g).exp());
                act[i] = silu * up[i];
            }
            let down = self.matvec(&format!("{prefix}.ffn_down.weight"), &act)?;
            for i in 0..x.len() { x[i] += down[i]; }
        }
        let out_norm = self.tensor("output_norm.weight").ok();
        let xn = Self::rms_norm(&x, out_norm, cfg.rms_eps);
        let logits = if self.tensors.contains_key("output.weight") {
            self.matvec("output.weight", &xn)?
        } else {
            // tied output head
            let t = self.tensor("token_embd.weight")?;
            let cols = t.cols();
            let rows = t.rows();
            if cols != xn.len() { return Err("tied output shape mismatch".into()); }
            let mut out = vec![0.0f32; rows];
            for r in 0..rows {
                let row = &t.data[r * cols..(r + 1) * cols];
                let mut acc = 0.0f64;
                for i in 0..cols { acc += row[i] as f64 * xn[i] as f64; }
                out[r] = acc as f32;
            }
            out
        };
        if logits.len() != cfg.n_vocab { return Err(format!("logits {} != vocab {}", logits.len(), cfg.n_vocab)); }
        Ok(logits)
    }

    pub fn argmax(logits: &[f32]) -> u32 {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v { best_v = v; best = i; }
        }
        best as u32
    }

    pub fn sample(logits: &[f32], temperature: f32, seed: u64) -> u32 {
        if temperature <= 0.0 { return Self::argmax(logits); }
        let mut mx = f32::NEG_INFINITY;
        for &v in logits { if v > mx { mx = v; } }
        let mut rng = Rng(seed ^ 0x9e3779b97f4a7c15);
        let mut probs = Vec::with_capacity(logits.len());
        let mut sum = 0.0f64;
        for &v in logits {
            let p = ((v - mx) / temperature).exp() as f64;
            probs.push(p);
            sum += p;
        }
        let mut r = ((rng.next_f32() + 1.0) * 0.5) as f64 * sum;
        for (i, p) in probs.iter().enumerate() {
            r -= *p;
            if r <= 0.0 { return i as u32; }
        }
        (probs.len().saturating_sub(1)) as u32
    }

    /// Simple greedy/temperature generation with fresh KV cache.
    pub fn generate_tokens(&self, prompt: &str, cfg: &GenerationConfig, max_new: usize, seed: u64) -> Result<Vec<u32>, String> {
        let ids = self.tokenizer.try_encode(prompt, true)?;
        if ids.is_empty() { return Err("empty prompt".into()); }
        let mut sess = self.new_session(ids.len() + max_new + 1);
        let mut logits = Vec::new();
        for (pos, &id) in ids.iter().enumerate() {
            logits = self.forward_token(id, pos, &mut sess)?;
        }
        let mut out = Vec::new();
        let mut pos = ids.len();
        let mut last = logits;
        for _ in 0..max_new {
            let next = Self::sample(&last, cfg.temperature, seed.wrapping_add(out.len() as u64));
            if self.tokenizer.is_eog(next) { break; }
            out.push(next);
            if out.len() >= max_new { break; }
            last = self.forward_token(next, pos, &mut sess)?;
            pos += 1;
        }
        Ok(out)
    }
}

pub struct LayerKv {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub len: usize,
    pub cap: usize,
}

pub struct Session {
    pub layers: Vec<LayerKv>,
    pub max_ctx: usize,
}

/// Engine adapter over the dense CPU model.
pub struct CpuEngine {
    descriptor: EngineDescriptor,
    model: Model,
    pressure: PressureController,
}

impl CpuEngine {
    pub fn load(path: &Path, context_tokens: u32, max_weight_bytes: u64, pressure: PressureController) -> Result<Self, String> {
        let model = Model::load(path, max_weight_bytes)?;
        let descriptor = EngineDescriptor {
            model_id: path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string(),
            architecture: model.config.arch.clone(),
            quantization: "gguf".into(),
            backend: Backend::Cpu,
            context_tokens,
        };
        Ok(Self { descriptor, model, pressure })
    }
    pub fn model(&self) -> &Model { &self.model }
}

impl Engine for CpuEngine {
    fn descriptor(&self) -> &EngineDescriptor { &self.descriptor }
    fn pressure(&mut self, sample: PressureSample) -> PressureDecision { self.pressure.update(sample) }
    fn generate(&mut self, request: Request, sink: &mut dyn FnMut(TokenEvent)) -> Result<(), EngineError> {
        let max_new = request.config.max_tokens.min(64) as usize;
        let ids = self.model.generate_tokens(&request.prompt, &request.config, max_new, 42)
            .map_err(EngineError::InvalidRequest)?;
        let text = self.model.tokenizer.decode(&ids);
        if !text.is_empty() { sink(TokenEvent::Text(text)); }
        sink(TokenEvent::Finished { tokens: ids.len() as u32 });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;

    fn put_str(b: &mut Vec<u8>, s: &str) { b.extend_from_slice(&(s.len() as u64).to_le_bytes()); b.extend_from_slice(s.as_bytes()); }
    fn put_kv_u32(b: &mut Vec<u8>, k: &str, v: &[u32]) {
        put_str(b, k); b.extend_from_slice(&5u32.to_le_bytes()); b.extend_from_slice(&(v.len() as u64).to_le_bytes());
        for x in v { b.extend_from_slice(&x.to_le_bytes()); }
    }
    fn put_kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
        put_str(b, k); b.extend_from_slice(&6u32.to_le_bytes()); b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
        put_str(b, k); b.extend_from_slice(&8u32.to_le_bytes()); put_str(b, v);
    }
    fn put_kv_u64(b: &mut Vec<u8>, k: &str, v: u64) {
        put_str(b, k); b.extend_from_slice(&10u32.to_le_bytes()); b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_kv_str_array(b: &mut Vec<u8>, k: &str, vals: &[String]) {
        put_str(b, k); b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes()); b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals { put_str(b, s); }
    }

    fn gpt2_byte_unicode() -> [char; 256] {
        let mut bs = Vec::new();
        for b in 33u16..=126 { bs.push(b as u8); }
        for b in 161u16..=172 { bs.push(b as u8); }
        for b in 174u16..=255 { bs.push(b as u8); }
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u16..=255 { if !bs.contains(&(b as u8)) { bs.push(b as u8); cs.push(256 + n); n += 1; } }
        let mut out = ['\0'; 256];
        for (i, &b) in bs.iter().enumerate() { out[b as usize] = char::from_u32(cs[i]).unwrap(); }
        out
    }

    fn build_tiny_gguf(path: &Path) -> (usize, usize, usize) {
        let n_embd = 8usize; let n_head = 2; let kv_dim = 4; let n_ff = 16; let vocab = 257usize;
        let b2c = gpt2_byte_unicode();
        let mut tokens: Vec<String> = (0..256).map(|b| b2c[b].to_string()).collect();
        tokens.push("<|end|>".to_string());
        // deterministic weights
        let mut seed = 123456789u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (((seed >> 33) as u32) as f32 / u32::MAX as f32 * 0.4 - 0.2) };
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let mut add = |name: &str, dims: &[usize], scale: f32, norm: bool| {
            let elems: usize = dims.iter().product();
            let data: Vec<f32> = if norm { vec![1.0; elems] } else { (0..elems).map(|_| rnd() * scale).collect() };
            tensors.push((name.to_string(), dims.to_vec(), data));
        };
        add("token_embd.weight", &[n_embd, vocab], 1.0, false);
        add("blk.0.attn_norm.weight", &[n_embd], 1.0, true);
        add("blk.0.attn_q.weight", &[n_embd, n_embd], 1.0, false);
        add("blk.0.attn_k.weight", &[n_embd, kv_dim], 1.0, false);
        add("blk.0.attn_v.weight", &[n_embd, kv_dim], 1.0, false);
        add("blk.0.attn_output.weight", &[n_embd, n_embd], 1.0, false);
        add("blk.0.ffn_norm.weight", &[n_embd], 1.0, true);
        add("blk.0.ffn_gate.weight", &[n_embd, n_ff], 1.0, false);
        add("blk.0.ffn_up.weight", &[n_embd, n_ff], 1.0, false);
        add("blk.0.ffn_down.weight", &[n_ff, n_embd], 1.0, false);
        add("output_norm.weight", &[n_embd], 1.0, true);
        add("output.weight", &[n_embd, vocab], 1.0, false);

        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF"); b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let kv_count = 12u64; b.extend_from_slice(&kv_count.to_le_bytes());
        put_kv_str(&mut b, "general.architecture", "llama");
        put_kv_u64(&mut b, "llama.block_count", 1);
        put_kv_u64(&mut b, "llama.embedding_length", n_embd as u64);
        put_kv_u64(&mut b, "llama.attention.head_count", n_head as u64);
        put_kv_u64(&mut b, "llama.attention.head_count_kv", 1);
        put_kv_u64(&mut b, "llama.feed_forward_length", n_ff as u64);
        put_kv_f32(&mut b, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        put_kv_f32(&mut b, "llama.rope.freq_base", 10000.0);
        put_kv_u64(&mut b, "llama.context_length", 64);
        put_kv_str_array(&mut b, "tokenizer.ggml.tokens", &tokens);
        put_kv_str_array(&mut b, "tokenizer.ggml.merges", &[]);
        put_kv_u64(&mut b, "tokenizer.ggml.eos_token_id", 256);
        // tensor infos, offsets relative to aligned data start
        let mut offsets = Vec::new();
        let mut cur = 0u64;
        for (name, dims, data) in &tensors {
            put_str(&mut b, name);
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims { b.extend_from_slice(&(*d as u64).to_le_bytes()); }
            b.extend_from_slice(&0u32.to_le_bytes()); // F32
            b.extend_from_slice(&cur.to_le_bytes());
            offsets.push(cur);
            cur += (data.len() * 4) as u64;
        }
        while b.len() % 32 != 0 { b.push(0); }
        for (data, _) in tensors.iter().map(|t| (&t.2, ())) {
            for v in data { b.extend_from_slice(&v.to_le_bytes()); }
        }
        File::create(path).unwrap().write_all(&b).unwrap();
        (n_embd, n_ff, vocab)
    }

    #[test]
    fn dense_forward_and_generation_deterministic() {
        let mut p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        p.push("target");
        p.push("test-tmp");
        let _ = std::fs::create_dir_all(&p);
        p.push(format!("moteur_dense_tiny_{}.gguf", std::process::id()));
        let (_e, _f, vocab) = build_tiny_gguf(&p);
        let model = Model::load(&p, 64 << 20).expect("tiny model loads");
        assert_eq!(model.config.n_layer, 1);
        assert_eq!(model.config.n_vocab, vocab);
        let mut sess = model.new_session(16);
        let logits = model.forward_token(97, 0, &mut sess).unwrap();
        assert_eq!(logits.len(), vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
        // second position exercises KV cache
        let logits2 = model.forward_token(98, 1, &mut sess).unwrap();
        assert!(logits2.iter().all(|v| v.is_finite()));
        let gen = GenerationConfig { max_tokens: 4, temperature: 0.0, speculative_width: 0 };
        let out1 = model.generate_tokens("ab", &gen, 4, 7).unwrap();
        let out2 = model.generate_tokens("ab", &gen, 4, 7).unwrap();
        assert_eq!(out1, out2);
        assert!(out1.len() <= 4);
        let _ = std::fs::remove_file(&p);
    }
}


#[test]
fn hx55_attention_weights_and_rope() {
    let mut x=[1.,0.,0.,0.];
    let mut y=x;
    Model::rope(&mut x,4,1,10000.,true);
    Model::rope(&mut y,4,1,10000.,false);
    assert_eq!(x[1],1f32.sin());
    assert_eq!(y[2],x[1]);
    let b=Tensor{dims:vec![4],data:vec![0.,1.,0.,2.]};
    let w=Tensor{dims:vec![2],data:vec![2.,1.]};
    let mut v=[1.,0.,2.,0.];
    Model::attention_weights(&mut v,Some(&b),Some(&w),2,0.).unwrap();
    assert_eq!(v,[2.,1.,2.,1.]);
}

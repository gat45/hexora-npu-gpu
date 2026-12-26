//! Full qwen4exp runner for device tests.
//! usage:
//!   qwen4_run <model.gguf> <experts-dir> --token <id> [--steps N]
//!   qwen4_run <model.gguf> <experts-dir> --prompt "text" [--chat] [--max-new N]
//!               [--temperature T] [--top-p P]

use moteur::qwen4_model::Qwen4Model;
use std::path::Path;
use std::time::Instant;
use std::io::Write;

fn sample(logits: &[f32], temperature: f32, top_p: f32, seed: u64) -> u32 {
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
    let top_p = top_p.clamp(0.0, 1.0);
    let mut cutoff = idx.len();
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f64;
        for (k, &p) in probs.iter().enumerate() {
            cum += p / sum;
            if cum >= top_p as f64 { cutoff = k + 1; break; }
        }
    }
    let keep_sum: f64 = probs[..cutoff].iter().sum();
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) as u64;
    x ^= x >> 33; x = x.wrapping_mul(0xff51afd7ed558ccd); x ^= x >> 33;
    let r = (x as f64 / u64::MAX as f64) * keep_sum;
    let mut acc = 0.0f64;
    for k in 0..cutoff {
        acc += probs[k];
        if r <= acc { return idx[k] as u32; }
    }
    idx[cutoff - 1] as u32
}

fn report_npu(require: bool) {
    let (calls, fails, fallbacks) = moteur::npu::stats();
    let (regs, dense, dense_fails) = moteur::npu::dense_stats();
    println!("QWEN4_NPU calls={calls} fails={fails} fallbacks={fallbacks} dense_regs={regs} dense_calls={dense} dense_fails={dense_fails}");
    let (batches,dma,bad,protected)=moteur::npu::batch_stats();
    println!("QWEN4_DENSE batches={batches} dma={dma} errors={bad} sensitive_cpu={protected}");
    if require && moteur::npu::flag("HEXORA_DENSE_BATCH") &&
       (bad!=0 || batches==0 || (moteur::npu::flag("HEXORA_DMA") && dma!=batches)) {
        eprintln!("Requested dense execution incomplete");std::process::exit(1);
    }
    let (groups,errors)=moteur::npu::group_stats();
    println!("QWEN4_BANK groups={groups} errors={errors}");
    let (pred_calls,pred_errors)=moteur::npu::pred_stats();
    if moteur::npu::flag("HEXORA_PREDICT") {
        println!("QWEN4_PRED calls={pred_calls} errors={pred_errors}");
        if require && pred_errors!=0 {
            eprintln!("QWEN4_PRED_REQUIRED: look-ahead advice failed"); std::process::exit(1);
        }
    }
    if require && moteur::npu::group_requested() && (groups==0 || errors!=0) {
        eprintln!("Requested bank execution incomplete"); std::process::exit(1);
    }
    if require && (calls == 0 || fails != 0 || fallbacks != 0 ||
        (moteur::npu::dense_requested() && (dense == 0 || dense_fails != 0))) {
        eprintln!("QWEN4_NPU_REQUIRED: unavailable, failed or CPU fallback; benchmark rejected");
        std::process::exit(1);
    }
}

fn main() {
    moteur::npu::reset_stats();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <model.gguf> <experts-dir> [--token id --steps N | --prompt text [--chat] [--max-new N] [--temperature T] [--top-p P]]", args[0]);
        std::process::exit(2);
    }
    let model_path = Path::new(&args[1]);
    let experts_dir = Path::new(&args[2]);
    let mut token: u32 = 248045; // <|im_start|>
    let mut steps: usize = 1;
    let mut passes: usize = 1;
    let mut prompt: Option<String> = None;
    let mut chat = false;
    let mut max_new: usize = 8;
    let mut temperature: f32 = 0.0;
    let mut top_p: f32 = 0.95;
    let mut ctx: usize = 1024;
    let mut tokenizer_only = false;
    let mut require_npu = false;
    let mut logits_dir: Option<std::path::PathBuf> = None;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--token" if i + 1 < args.len() => { token = args[i + 1].parse().unwrap_or(token); i += 2; }
            "--steps" if i + 1 < args.len() => { steps = args[i + 1].parse().unwrap_or(1); i += 2; }
            "--prompt" if i + 1 < args.len() => { prompt = Some(args[i + 1].clone()); i += 2; }
            "--prompt-file" if i + 1 < args.len() => {
                let text = std::fs::read_to_string(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("cannot read prompt file {}: {e}", args[i + 1]); std::process::exit(1);
                });
                prompt = Some(text); i += 2;
            }
            "--ctx" if i + 1 < args.len() => { ctx = args[i+1].parse().expect("invalid --ctx"); i += 2; }
            "--passes" if i + 1 < args.len() => { passes = args[i+1].parse().unwrap_or(1); i += 2; }
            "--logits-dir" if i + 1 < args.len() => { logits_dir = Some(args[i+1].clone().into()); i += 2; }
            "--require-npu" => { require_npu = true; i += 1; }
            "--tokenizer-only" => { tokenizer_only = true; i += 1; }
            "--chat" => { chat = true; i += 1; }
            "--max-new" if i + 1 < args.len() => { max_new = args[i + 1].parse().unwrap_or(8); i += 2; }
            "--temperature" if i + 1 < args.len() => { temperature = args[i + 1].parse().unwrap_or(0.0); i += 2; }
            "--top-p" if i + 1 < args.len() => { top_p = args[i + 1].parse().unwrap_or(0.95); i += 2; }
            _ => i += 1,
        }
    }
    if tokenizer_only {
        let prompt = prompt.as_deref().expect("--tokenizer-only requires --prompt");
        let text = if chat { moteur::Tokenizer::chatml(None, prompt) } else { prompt.to_owned() };
        let g = moteur::gguf::Gguf::open(model_path).expect("GGUF metadata");
        let tok = moteur::Tokenizer::from_gguf(&g).expect("tokenizer metadata");
        let ids = tok.try_encode(&text, false).expect("tokenizer encoding");
        println!("QWEN4_TOKENIZER model={:?} pre={:?} vocab={} eos={}", g.str("tokenizer.ggml.model"), g.str("tokenizer.ggml.pre"), tok.vocab_size(), tok.eos_id);
        println!("QWEN4_PROMPT_IDS {:?}", ids);
        println!("QWEN4_ROUNDTRIP {}", tok.decode(&ids) == text);
        return;
    }
    let pin_off = std::env::var("HEXORA_PIN_NONPRIME").map(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off")
    }).unwrap_or(false);
    if !pin_off {
        match moteur::pin::pin_current_non_prime() {
            Ok(cpus) => println!("QWEN4_PIN cpus={:?}", cpus),
            Err(e) => eprintln!("QWEN4_PIN_SKIP {e}"),
        }
    }
    let t0 = Instant::now();
    let mut m = match Qwen4Model::new(model_path, experts_dir, ctx) {
        Ok(m) => m,
        Err(e) => { eprintln!("QWEN4_OPEN_FAIL {e}"); std::process::exit(1); }
    };
    println!("QWEN4_OPEN_OK open_ms={} layers={} experts={} top_k={}",
        t0.elapsed().as_millis(), m.cfg.n_layer, m.cfg.n_expert, m.cfg.n_used);

    if let Some(ptext) = prompt {
        let text = if chat { moteur::Tokenizer::chatml(None, &ptext) } else { ptext };
        let ids = m.tokenizer.try_encode(&text, false).unwrap_or_else(|e| { eprintln!("QWEN4_TOKENIZER_FAIL {e}"); std::process::exit(1); });
        if ids.is_empty() { eprintln!("QWEN4_EMPTY_PROMPT"); std::process::exit(1); }
        println!("QWEN4_PROMPT_IDS {:?}", ids);
        if ids.len().saturating_add(max_new) > ctx { eprintln!("prompt + generation exceeds --ctx"); std::process::exit(1); }
        let audit=logits_dir.is_some() || ["HEXORA_FEXP_PROFILE","HEXORA_BATCH_CHECK","HEXORA_NPU_DENSE_CHECK","HEXORA_NPU_EXPERT_CHECK","HEXORA_PROF"].iter().any(|k|moteur::npu::flag(k)) || std::env::var_os("HEXORA_EXPERT_TRACE").is_some();
        println!("HX_MODE audit={audit} batch={} dma={} vocab={} temperature={temperature} max_new={max_new}",moteur::npu::flag("HEXORA_DENSE_BATCH"),moteur::npu::flag("HEXORA_DMA"),m.cfg.n_vocab);
        let tp = Instant::now();
        let mut logits = match m.forward_tokens(&ids) {
            Ok(v) => v,
            Err(e) => { println!("QWEN4_PREFILL_FAIL {e}"); std::process::exit(1); }
        };
        let pms = tp.elapsed().as_millis().max(1);
        println!("QWEN4_PREFILL_OK prompt_tokens={} ms={} tok_s={:.3}",
            ids.len(), pms, ids.len() as f64 * 1000.0 / pms as f64);
        if let Some(dir) = &logits_dir { std::fs::create_dir(dir).expect("--logits-dir must be a new directory"); }
        let mut out_ids = Vec::new();
        let mut seed = 42u64;
        for step in 0..max_new {
            if logits.len()!=m.cfg.n_vocab || !logits.iter().all(|v|v.is_finite()) {eprintln!("invalid logits step={step}");std::process::exit(1);}
            let hash = logits.iter().fold(0xcbf29ce484222325u64, |h,v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
            println!("QWEN4_LOGITS step={step} hash={hash:016x} finite={}", logits.iter().all(|v| v.is_finite()));
            if let Some(dir) = &logits_dir {
                let file = std::fs::OpenOptions::new().write(true).create_new(true)
                    .open(dir.join(format!("{step:06}.f32le"))).expect("new logits file");
                let mut out = std::io::BufWriter::new(file);
                for v in &logits { out.write_all(&v.to_bits().to_le_bytes()).expect("write logits"); }
                out.flush().expect("flush logits");
            }
            let next = sample(&logits, temperature, top_p, seed);
            seed = seed.wrapping_add(1);
            if m.tokenizer.is_eog(next) { println!("QWEN4_EOS step={step}"); break; }
            out_ids.push(next);
            let txt = m.tokenizer.token_text(next).unwrap_or("?");
            println!("QWEN4_GEN_TOKEN step={step} id={next} text={:?}", txt);
            if step + 1 < max_new {
                let td = Instant::now();
                logits = match m.forward_token(next) {
                    Ok(v) => v,
                    Err(e) => { println!("QWEN4_DECODE_FAIL {e}"); std::process::exit(1); }
                };
                println!("QWEN4_DECODE_STEP step={} ms={:.3}", step+1, td.elapsed().as_secs_f64()*1000.0);
            }
        }
        println!("QWEN4_GEN_OK tokens={} text={:?}", out_ids.len(), m.tokenizer.decode(&out_ids));
        report_npu(require_npu);
        println!("QWEN4_RUN_DONE");
        moteur::npu::shutdown();
        return;
    }

    for pass in 0..passes.max(1) {
        if pass > 0 {
            if let Err(e) = m.reset() { println!("QWEN4_RESET_FAIL {e}"); std::process::exit(1); }
        }
        let mut cur = token;
        for step in 0..steps {
            let t = Instant::now();
            let logits = match m.forward_token(cur) {
                Ok(v) => v,
                Err(e) => { println!("QWEN4_STEP_FAIL pass={pass} step={step} {e}"); std::process::exit(1); }
            };
            let finite = logits.iter().all(|v| v.is_finite());
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let top: Vec<String> = idx.iter().take(5).map(|&i| {
                let txt = m.tokenizer.token_text(i as u32).unwrap_or("?").replace('\n', "\\n");
                format!("{}:{:.3}:{}", i, logits[i], txt)
            }).collect();
            println!("QWEN4_STEP_OK pass={pass} step={step} token_in={cur} ms={} vocab={} finite={} top5=[{}]",
                t.elapsed().as_millis(), logits.len(), finite, top.join(","));
            cur = idx[0] as u32;
        }
    }
    report_npu(require_npu);
    println!("QWEN4_RUN_DONE");
    moteur::npu::shutdown();
}

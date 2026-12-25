//! CPU inference CLI for our clean-room engine.
//! usage: moteur_infer <model.gguf> <prompt> [max_tokens] [temperature]

use moteur::{GenerationConfig, Model};
use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <model.gguf> <prompt> [max_tokens] [temperature]", args[0]);
        std::process::exit(2);
    }
    let path = Path::new(&args[1]);
    let prompt = &args[2];
    let max_tokens: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let temperature: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let max_bytes: u64 = std::env::var("MOTEUR_MAX_WEIGHT_MB").ok().and_then(|s| s.parse::<u64>().ok()).map(|m| m << 20).unwrap_or(4u64 << 30);
    let t0 = Instant::now();
    let model = match Model::load(path, max_bytes) {
        Ok(m) => m,
        Err(e) => { eprintln!("MOTEUR_LOAD_FAIL {e}"); std::process::exit(1); }
    };
    let load_ms = t0.elapsed().as_millis();
    let cfg = model.config.clone();
    println!("MODEL_OK arch={} layers={} hidden={} heads={} kv={} head_dim={} ff={} vocab={} ctx={} load_ms={}",
        cfg.arch, cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_ff, cfg.n_vocab, cfg.context_length, load_ms);
    let gen = GenerationConfig { max_tokens, temperature, speculative_width: 0 };
    let t1 = Instant::now();
    let ids = match model.generate_tokens(prompt, &gen, max_tokens as usize, 42) {
        Ok(v) => v,
        Err(e) => { eprintln!("MOTEUR_GEN_FAIL {e}"); std::process::exit(1); }
    };
    let ms = t1.elapsed().as_millis().max(1);
    let text = model.tokenizer.decode(&ids);
    let ids_s: Vec<String> = ids.iter().take(24).map(|i| i.to_string()).collect();
    println!("GEN_OK tokens={} ms={} tok_s={:.2} ids=[{}] text={:?}",
        ids.len(), ms, ids.len() as f64 * 1000.0 / ms as f64, ids_s.join(","), text);
}

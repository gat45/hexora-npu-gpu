//! On-device probe for the real MobiInfer Qwen4 GGUF and expert files.
//! Exercises our clean-room GGUF reader, tokenizer, quant primitives and
//! expert layout checks. It does not run the full 35B forward yet.

use moteur::gguf::{Gguf, Value};
use moteur::quant::{dequantize, row_dot, type_name, type_spec};
use moteur::tokenizer::Tokenizer;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: {} <model.gguf> [--experts <experts-dir>] [--prompt <text>]", args[0]);
        std::process::exit(2);
    }
    let path = Path::new(&args[1]);
    let mut experts_dir: Option<String> = None;
    let mut prompt_text = "Bonjour, réponds en une phrase en français.".to_string();
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--experts" if i + 1 < args.len() => { experts_dir = Some(args[i + 1].clone()); i += 2; }
            "--prompt" if i + 1 < args.len() => { prompt_text = args[i + 1].clone(); i += 2; }
            _ => { i += 1; }
        }
    }

    let g = Gguf::open(path).unwrap_or_else(|e| { eprintln!("GGUF_OPEN_FAIL {e}"); std::process::exit(1); });
    let arch = g.str("general.architecture").unwrap_or("?");
    let name = g.str("general.name").unwrap_or("?");
    println!("GGUF_OK version={} tensors={} kv={} arch={} name={} data_offset={}",
        g.version, g.tensors.len(), g.kv_order.len(), arch, name, g.data_offset);
    let blocks = g.u64(&format!("{arch}.block_count")).unwrap_or(0);
    let embd = g.u64(&format!("{arch}.embedding_length")).unwrap_or(0);
    let experts = g.u64(&format!("{arch}.expert_count")).unwrap_or(0);
    let used = g.u64(&format!("{arch}.expert_used_count")).unwrap_or(0);
    println!("CONFIG layers={blocks} hidden={embd} experts={experts} top_k={used} ctx={}",
        g.u64(&format!("{arch}.context_length")).unwrap_or(0));

    // Quantization inventory.
    let mut hist: BTreeMap<u32, (usize, u64)> = BTreeMap::new();
    let mut max_end = 0u64;
    for t in &g.tensors {
        let spec = type_spec(t.ty);
        let bytes = spec.map(|s| (t.elements() + s.block - 1) / s.block * s.bytes).unwrap_or(0);
        max_end = max_end.max(t.offset.saturating_add(bytes));
        let e = hist.entry(t.ty).or_insert((0, 0));
        e.0 += 1;
        e.1 += bytes;
    }
    println!("TENSOR_BYTES total={} file_data_start={} expected_file_min={}", max_end, g.data_offset, g.data_offset + max_end);
    for (ty, (count, bytes)) in &hist {
        println!("QUANT type={}({}) tensors={} bytes={}", ty, type_name(*ty), count, bytes);
    }

    // Tokenizer from real metadata.
    let tok = Tokenizer::from_gguf(&g).unwrap_or_else(|e| { eprintln!("TOKENIZER_FAIL {e}"); std::process::exit(1); });
    println!("TOKENIZER_OK vocab={} merges_present={} eos={} pad={} specials={}",
        tok.vocab_size(), g.get("tokenizer.ggml.merges").is_some(), tok.eos_id, tok.pad_id, tok.special_tokens.len());
    let chat = Tokenizer::chatml(Some("Tu es un assistant concis."), &prompt_text);
    let ids = tok.try_encode(&chat, false).unwrap_or_else(|e| { eprintln!("TOKENIZE_FAIL {e}"); std::process::exit(1); });
    let decoded = tok.decode(&ids);
    let roundtrip = decoded == chat;
    let mut preview_ids = String::new();
    let mut preview_text = String::new();
    for (n, &id) in ids.iter().take(12).enumerate() {
        if n > 0 { preview_ids.push(','); preview_text.push('|'); }
        preview_ids.push_str(&id.to_string());
        preview_text.push_str(tok.token_text(id).unwrap_or("?"));
    }
    println!("TOKENIZE_OK chars={} tokens={} roundtrip={} first_ids=[{}] first_tokens={}",
        chat.chars().count(), ids.len(), roundtrip, preview_ids,
        ascii(&preview_text));
    if !roundtrip {
        println!("TOKENIZE_MISMATCH decoded_first={}", ascii(&decoded.chars().take(120).collect::<String>()));
    }

    // Read real weight rows from the file and exercise our quant math.
    let mut f = File::open(path).unwrap_or_else(|e| { eprintln!("OPEN_FAIL {e}"); std::process::exit(1); });
    for (tname, row_elems) in [("blk.0.ssm_a", 32usize), ("blk.1.ple_conv1d.weight", 4), ("per_layer_token_embd.weight", 128)] {
        if let Some(t) = g.tensor(tname) {
            let Some(spec) = type_spec(t.ty) else { continue; };
            let n_blocks = (row_elems as u64 + spec.block - 1) / spec.block;
            let need = (n_blocks * spec.bytes) as usize;
            let row_idx = 0u64;
            let total_bytes = t.elements().div_ceil(spec.block) * spec.bytes;
            let rows = (t.elements() / t.dims[0].max(1)).max(1);
            let row_bytes_total = total_bytes / rows;
            let row_off = row_idx * row_bytes_total;
            let file_pos = g.data_offset + t.offset + row_off;
            let mut buf = vec![0u8; need.min(row_bytes_total as usize)];
            let read_ok = f.seek(SeekFrom::Start(file_pos))
                .and_then(|_| f.read_exact(&mut buf));
            if let Err(e) = read_ok {
                println!("READ_FAIL {tname} {e}");
                continue;
            }
            if buf.len() < need { println!("WEIGHT_SKIP {tname} short_read"); continue; }
            match dequantize(t.ty, &buf, row_elems) {
                Ok(vals) => {
                    let norm = vals.iter().map(|v| v * v).sum::<f32>().sqrt();
                    let finite = vals.iter().all(|v| v.is_finite());
                    let ones = vec![1.0f32; row_elems];
                    let dot_ok = row_dot(t.ty, &buf, &ones).map(|d| d.is_finite()).unwrap_or(false);
                    println!("WEIGHT_OK {} type={} elems={} bytes={} norm={:.6} finite={} dot_ok={} first={:.6}",
                        tname, type_name(t.ty), row_elems, need, norm, finite, dot_ok, vals.first().copied().unwrap_or(0.0));
                }
                Err(e) => println!("WEIGHT_UNSUPPORTED {} type={} err={}", tname, type_name(t.ty), e),
            }
        }
    }

    // Expert tiled layout check (40 layers x 432 MiB).
    if let Some(dir) = experts_dir {
        let p = Path::new(&dir);
        let mut present = 0usize;
        let mut exact = 0usize;
        let mut total = 0u64;
        for layer in 0..40 {
            let fp = p.join(format!("layer_{layer:03}.bin"));
            if let Ok(md) = std::fs::metadata(&fp) {
                present += 1;
                total += md.len();
                if md.len() == 452_984_832 { exact += 1; }
            }
        }
        let manifest = p.join("manifest.json");
        let manifest_len = std::fs::metadata(&manifest).map(|m| m.len()).unwrap_or(0);
        let manifest_text = std::fs::read_to_string(&manifest).unwrap_or_default();
        let manifest_sha_hits = manifest_text.matches("sha256").count();
        println!("EXPERTS_OK dir={} present={}/40 exact_size={}/40 total_bytes={} manifest_bytes={} sha256_keys~={}",
            p.display(), present, exact, total, manifest_len, manifest_sha_hits);
    }

    // qwen4exp-specific layout validation (902 tensors, exact shapes).
    if arch == "qwen4exp" {
        match moteur::qwen4::Qwen4Config::from_gguf(&g) {
            Ok(cfg) => {
                println!("QWEN4_CONFIG_OK layers={} hidden={} heads={} kv={} head_dim={} experts={} top_k={} hc={}x{} rank={} full_attn_every={} ple_layers={:?}",
                    cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.key_length, cfg.n_expert, cfg.n_used,
                    cfg.hc_count, cfg.n_embd, cfg.hc_rank, cfg.full_attention_interval, cfg.ple_layers);
                match moteur::qwen4::validate_layout(&g, &cfg) {
                    Ok(rep) => println!("QWEN4_LAYOUT_OK tensors={} ssm_layers={} full_attn_layers={} ple_layers={} expected_expert_bytes_total={}",
                        rep.tensors, rep.ssm_layers, rep.full_attention_layers, rep.ple_layers, rep.expected_expert_bytes),
                    Err(e) => println!("QWEN4_LAYOUT_FAIL {e}"),
                }
            }
            Err(e) => println!("QWEN4_CONFIG_FAIL {e}"),
        }
    }

    // Optional metadata summary for a few model-specific fields.
    if let Some(Value::Array(ratios)) = g.get(&format!("{arch}.attention.compress_ratios")) {
        println!("ATTN_COMPRESS_RATIOS count={}", ratios.len());
    }
    println!("PROBE_DONE");
}

fn ascii(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii() && !c.is_control() { c } else { '?' }).collect()
}

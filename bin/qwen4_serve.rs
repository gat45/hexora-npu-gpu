//! Minimal OpenAI-compatible local HTTP server for the full qwen4exp engine.
//! Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions.
//! usage: qwen4_serve <model.gguf> <experts-dir> [port]

use moteur::qwen4_model::Qwen4Model;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
const READ_TIMEOUT: Duration = Duration::from_secs(15);

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn parse_json_string_at(bytes: &[u8], start: usize) -> Option<(String, usize)> {
    // start points at opening quote
    if bytes.get(start) != Some(&b'"') { return None; }
    let mut out = String::new();
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' { return Some((out, i + 1)); }
        if b == b'\\' {
            i += 1;
            let esc = *bytes.get(i)?;
            match esc {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'u' => {
                    if i + 4 >= bytes.len() { return None; }
                    let hex = std::str::from_utf8(&bytes[i + 1..i + 5]).ok()?;
                    let cp = u32::from_str_radix(hex, 16).ok()?;
                    if let Some(c) = char::from_u32(cp) { out.push(c); }
                    i += 4;
                }
                other => out.push(other as char),
            }
            i += 1;
        } else {
            // copy UTF-8 char
            let s = std::str::from_utf8(&bytes[i..]).ok()?;
            let c = s.chars().next()?;
            out.push(c);
            i += c.len_utf8();
        }
    }
    None
}

fn find_key(bytes: &[u8], key: &str, from: usize) -> Option<usize> {
    let pat = format!("\"{}\"", key);
    let p = pat.as_bytes();
    if from >= bytes.len() { return None; }
    bytes[from..].windows(p.len()).position(|w| w == p).map(|x| x + from)
}

fn extract_number(bytes: &[u8], key: &str) -> Option<f32> {
    let pos = find_key(bytes, key, 0)?;
    let mut i = pos + key.len() + 2;
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b':' || bytes[i] == b'\t' || bytes[i] == b'\n' || bytes[i] == b'\r') { i += 1; }
    let start = i;
    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.' || bytes[i] == b'-' || bytes[i] == b'e' || bytes[i] == b'E') { i += 1; }
    std::str::from_utf8(&bytes[start..i]).ok()?.parse().ok()
}

fn extract_bool(bytes: &[u8], key: &str) -> Option<bool> {
    let pos = find_key(bytes, key, 0)?;
    let mut i = pos + key.len() + 2;
    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b':' || bytes[i] == b'\t' || bytes[i] == b'\n' || bytes[i] == b'\r') { i += 1; }
    if bytes[i..].starts_with(b"true") { Some(true) } else if bytes[i..].starts_with(b"false") { Some(false) } else { None }
}

fn parse_messages(bytes: &[u8]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let Some(mpos) = find_key(bytes, "messages", 0) else { return out; };
    let mut i = mpos + 10;
    while i < bytes.len() {
        let Some(rpos) = find_key(bytes, "role", i) else { break; };
        // role value
        let mut j = rpos + 6;
        while j < bytes.len() && bytes[j] != b':' { j += 1; }
        j += 1;
        while j < bytes.len() && bytes[j].is_ascii_whitespace() { j += 1; }
        let Some((role, after_role)) = parse_json_string_at(bytes, j) else { break; };
        let Some(cpos) = find_key(bytes, "content", after_role) else { break; };
        let mut k = cpos + 9;
        while k < bytes.len() && bytes[k] != b':' { k += 1; }
        k += 1;
        while k < bytes.len() && bytes[k].is_ascii_whitespace() { k += 1; }
        if k < bytes.len() && bytes[k] == b'"' {
            if let Some((content, after)) = parse_json_string_at(bytes, k) {
                out.push((role, content));
                i = after;
                continue;
            }
        } else if k < bytes.len() && bytes[k] == b'[' {
            // content array: collect "text" fields until matching ]
            let mut depth = 0usize;
            let mut p = k;
            let mut text = String::new();
            while p < bytes.len() {
                if bytes[p] == b'[' { depth += 1; }
                if bytes[p] == b']' { depth -= 1; if depth == 0 { p += 1; break; } }
                if let Some(tpos) = find_key(bytes, "text", p) {
                    if tpos < bytes.len() {
                        let mut q = tpos + 6;
                        while q < bytes.len() && bytes[q] != b':' { q += 1; }
                        q += 1;
                        while q < bytes.len() && bytes[q].is_ascii_whitespace() { q += 1; }
                        if let Some((t, after)) = parse_json_string_at(bytes, q) {
                            if !text.is_empty() { text.push('\n'); }
                            text.push_str(&t);
                            p = after;
                            continue;
                        }
                    }
                }
                p += 1;
            }
            out.push((role, text));
            i = p;
            continue;
        }
        i = after_role;
    }
    out
}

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

fn send(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn handle_conn(mut stream: TcpStream, shared: Arc<Mutex<Qwen4Model>>, model_id: String, ctx: usize) {
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(READ_TIMEOUT));
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let mut header_end = None;
    let mut content_len: Option<usize> = None;
    let mut complete = false;
    let hard_limit = MAX_HEADER_BYTES.saturating_add(MAX_BODY_BYTES);
    loop {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                if buf.len().saturating_add(n) > hard_limit {
                    send(&mut stream, "413 Payload Too Large", "{\"error\":{\"message\":\"request too large\"}}");
                    return;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none() {
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let he = p + 4;
                        if he > MAX_HEADER_BYTES {
                            send(&mut stream, "431 Request Header Fields Too Large", "{\"error\":{\"message\":\"headers too large\"}}");
                            return;
                        }
                        header_end = Some(he);
                        let head = String::from_utf8_lossy(&buf[..p]).to_lowercase();
                        let mut cl = 0usize;
                        for line in head.lines() {
                            if let Some(v) = line.strip_prefix("content-length:") {
                                cl = match v.trim().parse::<usize>() {
                                    Ok(x) => x,
                                    Err(_) => { send(&mut stream, "400 Bad Request", "{\"error\":{\"message\":\"invalid content-length\"}}"); return; }
                                };
                            }
                        }
                        if cl > MAX_BODY_BYTES {
                            send(&mut stream, "413 Payload Too Large", "{\"error\":{\"message\":\"body too large\"}}");
                            return;
                        }
                        content_len = Some(cl);
                    } else if buf.len() > MAX_HEADER_BYTES {
                        send(&mut stream, "431 Request Header Fields Too Large", "{\"error\":{\"message\":\"headers too large\"}}");
                        return;
                    }
                }
                if let (Some(he), Some(cl)) = (header_end, content_len) {
                    let need = match he.checked_add(cl) {
                        Some(v) if v <= hard_limit => v,
                        _ => { send(&mut stream, "413 Payload Too Large", "{\"error\":{\"message\":\"request too large\"}}"); return; }
                    };
                    if buf.len() >= need { complete = true; break; }
                }
            }
            Err(_) => break,
        }
    }
    let Some(he) = header_end else {
        if !buf.is_empty() {
            send(&mut stream, "400 Bad Request", "{\"error\":{\"message\":\"incomplete or invalid request\"}}");
        }
        return;
    };
    let cl = content_len.unwrap_or(0);
    let need = match he.checked_add(cl) {
        Some(v) => v,
        None => { send(&mut stream, "400 Bad Request", "{\"error\":{\"message\":\"invalid content-length\"}}"); return; }
    };
    if !complete || buf.len() < need {
        send(&mut stream, "400 Bad Request", "{\"error\":{\"message\":\"incomplete request\"}}");
        return;
    }
    let head = String::from_utf8_lossy(&buf[..he]).to_string();
    let first = head.lines().next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");
    let body = &buf[he..need];
    if let Ok(required) = std::env::var("MOTEUR_API_KEY") {
        if !required.is_empty() {
            let ok = head.lines().skip(1).filter_map(|line| line.split_once(':')).any(|(name, val)| {
                let val = val.trim();
                if name.eq_ignore_ascii_case("x-api-key") { return val == required; }
                if !name.eq_ignore_ascii_case("authorization") { return false; }
                val.split_once(' ').is_some_and(|(scheme, token)| scheme.eq_ignore_ascii_case("bearer") && token.trim() == required)
            });
            if !ok {
                send(&mut stream, "401 Unauthorized", "{\"error\":{\"message\":\"Invalid API Key\",\"type\":\"authentication_error\"}}");
                return;
            }
        }
    }
    if method == "GET" && (path == "/health" || path == "/v1/health") {
        send(&mut stream, "200 OK", "{\"status\":\"ok\",\"engine\":\"hexora\",\"tool_protocol\":\"text\",\"max_tokens\":128}");
        return;
    }
    if method == "GET" && path == "/v1/models" {
        let b = format!("{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"hexora\"}}]}}", json_escape(&model_id));
        send(&mut stream, "200 OK", &b);
        return;
    }
    if !(method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
        send(&mut stream, "404 Not Found", "{\"error\":{\"message\":\"not found\",\"type\":\"not_found_error\"}}");
        return;
    }
    let msgs = parse_messages(body);
    let max_tokens = extract_number(body, "max_tokens").unwrap_or(16.0).clamp(1.0, 128.0) as usize;
    let temperature = extract_number(body, "temperature").unwrap_or(0.0);
    let top_p = extract_number(body, "top_p").unwrap_or(0.95);
    let stream_flag = extract_bool(body, "stream").unwrap_or(false);
    let mut prompt = String::new();
    if msgs.is_empty() {
        if let Some(pp) = find_key(body, "prompt", 0) {
            let mut q = pp + 8;
            while q < body.len() && body[q] != b':' { q += 1; }
            q += 1;
            while q < body.len() && body[q].is_ascii_whitespace() { q += 1; }
            if let Some((s, _)) = parse_json_string_at(body, q) { prompt = s; }
        }
    } else {
        for (role, content) in &msgs {
            prompt.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", role, content));
        }
        prompt.push_str("<|im_start|>assistant\n");
    }
    let mut model = match shared.lock() {
        Ok(g) => g,
        Err(_) => { send(&mut stream, "500 Internal Server Error", "{\"error\":{\"message\":\"model lock poisoned\"}}"); return; }
    };
    let ids = match model.tokenizer.try_encode(&prompt, false) {
        Ok(v) => v,
        Err(e) => { send(&mut stream, "400 Bad Request", &format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(&e))); return; }
    };
    if ids.is_empty() {
        send(&mut stream, "400 Bad Request", "{\"error\":{\"message\":\"empty prompt\",\"type\":\"invalid_request_error\"}}");
        return;
    }
    if ids.len() >= ctx {
        send(&mut stream, "400 Bad Request", "{\"error\":{\"message\":\"prompt exceeds Hexora context\"}}");
        return;
    }
    let max_tokens = max_tokens.min(ctx - ids.len());
    let prior_stats = moteur::npu::snapshot();
    if let Err(e) = model.reset() {
        send(&mut stream, "500 Internal Server Error", &format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}", json_escape(&e)));
        return;
    }
    let t0 = Instant::now();
    let mut logits = match model.forward_tokens(&ids) {
        Ok(v) => v,
        Err(e) => {
            send(&mut stream, "500 Internal Server Error", &format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}", json_escape(&e)));
            return;
        }
    };
    let mut out_ids = Vec::new();
    let mut seed = 42u64;
    let mut decode_failed = None;
    if stream_flag {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(header.as_bytes()).is_err() { return; }
        let mut sent_len = 0usize;
        for step in 0..max_tokens {
            let next = sample(&logits, temperature, top_p, seed);
            seed = seed.wrapping_add(1);
            if model.tokenizer.is_eog(next) { break; }
            out_ids.push(next);
            let full = model.tokenizer.decode(&out_ids);
            if full.len() > sent_len && full.is_char_boundary(sent_len) {
                let delta = &full[sent_len..];
                sent_len = full.len();
                let chunk = format!(
                    "data: {{\"id\":\"chatcmpl-hexora\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                    json_escape(&model_id), json_escape(delta)
                );
                if stream.write_all(chunk.as_bytes()).is_err() { return; }
                let _ = stream.flush();
            }
            if step + 1 < max_tokens {
                match model.forward_token(next) {
                    Ok(v) => logits = v,
                    Err(e) => { decode_failed = Some(e); break; }
                }
            }
        }
        if let Some(e) = decode_failed {
            let msg = format!("data: {{\"error\":{{\"message\":\"{}\"}}}}\n\n", json_escape(&e));
            let _ = stream.write_all(msg.as_bytes());
            return;
        }
        let finish = if out_ids.len() == max_tokens { "length" } else { "stop" };
        let done = format!(
            "data: {{\"id\":\"chatcmpl-hexora\",\"object\":\"chat.completion.chunk\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish}\"}}]}}\n\ndata: [DONE]\n\n",
            json_escape(&model_id)
        );
        let _ = stream.write_all(done.as_bytes());
        let _ = stream.flush();
        println!("CHAT_STREAM_OK prompt_tokens={} out_tokens={} ms={}", ids.len(), out_ids.len(), t0.elapsed().as_millis());
        return;
    }
    for step in 0..max_tokens {
        let next = sample(&logits, temperature, top_p, seed);
        seed = seed.wrapping_add(1);
        if model.tokenizer.is_eog(next) { break; }
        out_ids.push(next);
        if step + 1 < max_tokens {
            match model.forward_token(next) {
                Ok(v) => logits = v,
                Err(e) => { decode_failed = Some(e); break; }
            }
        }
    }
    if let Some(e) = decode_failed {
        send(&mut stream, "500 Internal Server Error", &format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}", json_escape(&e)));
        return;
    }
    let text = model.tokenizer.decode(&out_ids);
    let ms = t0.elapsed().as_millis();
    println!("CHAT_OK prompt_tokens={} out_tokens={} ms={ms}", ids.len(), out_ids.len());
    let delta = moteur::npu::snapshot().delta(&prior_stats);
    let batches = delta.batches;
    let dma = delta.dma_batches;
    let bad = delta.batch_errors;
    let protected = delta.protected;
    let finish = if out_ids.len() == max_tokens { "length" } else { "stop" };
    let groups = delta.groups;
    let errors = delta.group_errors;
    let fallbacks = delta.fallbacks;
    let resp = format!(
        "{{\"hexora\":{{\"dense_batches\":{batches},\"dma_batches\":{dma},\"dense_errors\":{bad},\"sensitive_cpu\":{protected},\"groups\":{groups},\"group_errors\":{errors},\"expert_fallbacks\":{fallbacks},\"elapsed_ms\":{ms}}},\"id\":\"chatcmpl-hexora\",\"object\":\"chat.completion\",\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{finish}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
        json_escape(&model_id), json_escape(&text), ids.len(), out_ids.len(), ids.len() + out_ids.len()
    );
    send(&mut stream, "200 OK", &resp);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <model.gguf> <experts-dir> [port]", args[0]);
        std::process::exit(2);
    }
    let model_path = Path::new(&args[1]);
    let experts_dir = Path::new(&args[2]);
    let port: u16 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8080);
    let ctx = std::env::var("HEXORA_CTX").ok().and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(1024);
    let model = match Qwen4Model::new(model_path, experts_dir, ctx) {
        Ok(m) => m,
        Err(e) => { eprintln!("SERVE_OPEN_FAIL {e}"); std::process::exit(1); }
    };
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(e) => { eprintln!("SERVE_BIND_FAIL {e}"); std::process::exit(1); }
    };
    let model_id = model_path.file_stem().and_then(|s| s.to_str()).unwrap_or("qwen4").to_string();
    let shared = Arc::new(Mutex::new(model));
    println!("SERVE_OK port={port} model={model_id}");
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue; };
        let shared = Arc::clone(&shared);
        let id = model_id.clone();
        std::thread::spawn(move || handle_conn(stream, shared, id, ctx));
    }
}


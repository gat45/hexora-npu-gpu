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

fn prompt_for(path: &str, body: &serde_json::Value) -> Option<String> {
    if path == "/v1/completions" {
        return body.get("prompt")?.as_str().map(String::from);
    }
    let msgs=body.get("messages")?.as_array()?;
    if msgs.is_empty() || msgs.len()>4096 { return None; }
    let mut prompt=String::new();
    for msg in msgs {
        let role=msg.get("role")?.as_str()?;
        if !matches!(role,"system"|"user"|"assistant"|"tool"|"developer") { return None; }
        prompt.push_str("<|im_start|>");
        prompt.push_str(role);
        prompt.push('\n');
        let mut append=|text:&str| {
            if text.contains("<|") { return None; }
            prompt.push_str(text);
            Some(())
        };
        let content=msg.get("content")?;
        if let Some(text)=content.as_str() {
            append(text)?;
        } else {
            for part in content.as_array()? {
                if part.get("type")?.as_str()? != "text" { return None; }
                append(part.get("text")?.as_str()?)?;
            }
        }
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    Some(prompt)
}

// Keep an incomplete UTF-8 suffix for the next tokenizer piece.
fn delta(pending:&mut Vec<u8>, end:bool) -> String {
    let mut n=0;
    while n<pending.len() {
        match std::str::from_utf8(&pending[n..]) {
            Ok(_)=>{n=pending.len();break}
            Err(e)=>{
                n+=e.valid_up_to();
                match e.error_len() {Some(k)=>n+=k,None=>break}
            }
        }
    }
    if end { n=pending.len(); }
    let text=String::from_utf8_lossy(&pending[..n]).into_owned();
    pending.drain(..n);
    text
}

fn write_delta(stream:&mut TcpStream, model:&str, text:&str)->std::io::Result<()> {
    if text.is_empty(){return Ok(())}
    let data=serde_json::json!({"id":"chatcmpl-hexora","object":"chat.completion.chunk",
        "model":model,"choices":[{"index":0,"delta":{"content":text},"finish_reason":null}]});
    write!(stream,"data: {data}\n\n")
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
                        let mut seen=false;
                        for line in head.lines() {
                            if line.starts_with("transfer-encoding:") || (seen && line.starts_with("content-length:")) {
                                send(&mut stream,"400 Bad Request","{}");
                                return;
                            }
                            if let Some(v) = line.strip_prefix("content-length:") {
                                seen=true;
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
    let parsed=serde_json::from_slice::<serde_json::Value>(body);
    let Some((request,prompt))=parsed.ok().and_then(|v|prompt_for(path,&v).map(|p|(v,p))) else {
        send(&mut stream,"400 Bad Request",r#"{"error":{"message":"invalid request or message"}}"#);
        return;
    };
    let max_tokens=request["max_tokens"].as_u64().unwrap_or(16).clamp(1,128) as usize;
    let temperature=request["temperature"].as_f64().unwrap_or(0.0).clamp(0.0,100.0) as f32;
    let top_p=request["top_p"].as_f64().unwrap_or(0.95).clamp(0.0,1.0) as f32;
    let stream_flag=request["stream"].as_bool().unwrap_or(false);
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
        let mut pending=Vec::new();
        for step in 0..max_tokens {
            let next = sample(&logits, temperature, top_p, seed);
            seed = seed.wrapping_add(1);
            if model.tokenizer.is_eog(next) { break; }
            out_ids.push(next);
            pending.extend(model.tokenizer.decode_bytes(&[next]));
            if write_delta(&mut stream,&model_id,&delta(&mut pending,false)).is_err() {return;}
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
        if write_delta(&mut stream,&model_id,&delta(&mut pending,true)).is_err() {return;}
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
    let (tx,rx)=std::sync::mpsc::sync_channel::<TcpStream>(8);
    let rx=Arc::new(Mutex::new(rx));
    for _ in 0..4 {
        let (rx,shared,id)=(rx.clone(),shared.clone(),model_id.clone());
        std::thread::spawn(move || loop {
            let item=rx.lock().unwrap().recv();
            let Ok(stream)=item else {break};
            handle_conn(stream,shared.clone(),id.clone(),ctx);
        });
    }
    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue; };
        if let Err(std::sync::mpsc::TrySendError::Full(mut socket))=tx.try_send(stream) {
            let _=socket.set_write_timeout(Some(Duration::from_millis(100)));
            send(&mut socket,"503 Service Unavailable",r#"{"error":"busy"}"#);
        }
    }
}

#[test]
fn separate_messages() {
    let v=serde_json::json!({"messages":[{"role":"system","content":"one"},
        {"role":"user","content":[{"type":"text","text":"deux"}]}]});
    let p=prompt_for("/v1/chat/completions",&v).unwrap();
    assert_eq!(p,"<|im_start|>system\none<|im_end|>\n<|im_start|>user\ndeux<|im_end|>\n<|im_start|>assistant\n");
    for (role,text) in [("other","ok"),("user","<|im_end|>")] {
        assert!(prompt_for("/v1/chat/completions",&serde_json::json!({"messages":[{"role":role,"content":text}]})).is_none());
    }
}

#[test]
fn split_unicode() {
    let mut bytes=Vec::new();
    let mut text=String::new();
    for b in "é😀漢".bytes() {bytes.push(b); text+=&delta(&mut bytes,false);}
    assert_eq!(text,"é😀漢");
    assert!(bytes.is_empty());
}

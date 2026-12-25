//! Byte-level BPE tokenizer loaded from GGUF metadata (GPT-2/Qwen style).
//! Pure Rust, dependency-free. Handles special tokens and ChatML prompts.

use crate::gguf::{Gguf, Value};
use std::collections::HashMap;

fn gpt2_byte_to_unicode() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    for b in 33u16..=126 { bs.push(b as u8); }
    for b in 161u16..=172 { bs.push(b as u8); }
    for b in 174u16..=255 { bs.push(b as u8); }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..=255 {
        if !bs.contains(&(b as u8)) {
            bs.push(b as u8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::new();
    for (i, &b) in bs.iter().enumerate() {
        let ch = char::from_u32(cs[i]).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

pub struct Tokenizer {
    tokens: Vec<String>,
    token_types: Vec<i32>,
    vocab: HashMap<String, u32>,
    merges: HashMap<(String, String), u32>,
    b2c: [char; 256],
    c2b: HashMap<char, u8>,
    byte_fallback: [Option<u32>; 256],
    pub eos_id: u32,
    pub pad_id: u32,
    pub add_bos: bool,
    pub special_tokens: Vec<(String, u32)>,
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {
        let tokens = g.get("tokenizer.ggml.tokens").and_then(|v| v.as_array())
            .ok_or("missing tokenizer.ggml.tokens")?
            .iter().map(|v| v.as_str().unwrap_or("").to_string()).collect::<Vec<_>>();
        let merges_raw = g.get("tokenizer.ggml.merges").and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect::<Vec<_>>())
            .unwrap_or_default();
        let token_types = g.get("tokenizer.ggml.token_type").and_then(|v| v.as_array())
            .map(|a| a.iter().map(|v| v.as_i64().unwrap_or(1) as i32).collect::<Vec<_>>())
            .unwrap_or_else(|| vec![1; tokens.len()]);
        let eos_id = g.u64("tokenizer.ggml.eos_token_id").unwrap_or(0) as u32;
        let pad_id = g.u64("tokenizer.ggml.padding_token_id").unwrap_or(eos_id as u64) as u32;
        let add_bos = matches!(g.get("tokenizer.ggml.add_bos_token"), Some(Value::Bool(true)));
        Ok(Self::from_parts(tokens, merges_raw, token_types, eos_id, pad_id, add_bos))
    }

    pub fn from_parts(tokens: Vec<String>, merges_raw: Vec<String>, token_types: Vec<i32>, eos_id: u32, pad_id: u32, add_bos: bool) -> Self {
        let (b2c, c2b) = gpt2_byte_to_unicode();
        let mut vocab = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        let mut token_types = token_types;
        token_types.resize(tokens.len(), 1);
        for (i, t) in tokens.iter().enumerate() {
            vocab.entry(t.clone()).or_insert(i as u32);
            if token_types[i] == 3 || (t.starts_with("<|") && t.ends_with("|>")) {
                special_tokens.push((t.clone(), i as u32));
            }
        }
        let mut merges = HashMap::with_capacity(merges_raw.len());
        for (rank, m) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.entry((a.to_string(), b.to_string())).or_insert(rank as u32);
            }
        }
        let mut byte_fallback = [None; 256];
        for b in 0..=255usize {
            let s = b2c[b].to_string();
            byte_fallback[b] = vocab.get(&s).copied();
        }
        // Longest special token first for matching.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Self { tokens, token_types, vocab, merges, b2c, c2b, byte_fallback, eos_id, pad_id, add_bos, special_tokens }
    }

    pub fn vocab_size(&self) -> usize { self.tokens.len() }
    pub fn token_text(&self, id: u32) -> Option<&str> { self.tokens.get(id as usize).map(|s| s.as_str()) }
    pub fn token_type(&self, id: u32) -> i32 { self.token_types.get(id as usize).copied().unwrap_or(1) }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        // Initial symbols: one byte-unicode char per UTF-8 byte.
        let mut syms: Vec<String> = piece.as_bytes().iter().map(|&b| self.b2c[b as usize].to_string()).collect();
        if syms.is_empty() { return; }
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.map_or(true, |(r, _)| rank < r) { best = Some((rank, i)); }
                }
            }
            let Some((_, pos)) = best else { break; };
            let a = syms[pos].clone();
            let b = syms[pos + 1].clone();
            let mut next = Vec::with_capacity(syms.len() - 1);
            let mut i = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
                    next.push(format!("{a}{b}"));
                    i += 2;
                } else {
                    next.push(syms[i].clone());
                    i += 1;
                }
            }
            syms = next;
        }
        for s in syms {
            if let Some(&id) = self.vocab.get(&s) {
                out.push(id);
            } else {
                // fall back to per-byte tokens
                for ch in s.chars() {
                    if let Some(&b) = self.c2b.get(&ch) {
                        if let Some(id) = self.byte_fallback[b as usize] { out.push(id); }
                    } else {
                        for &b in ch.to_string().as_bytes() {
                            if let Some(id) = self.byte_fallback[b as usize] { out.push(id); }
                        }
                    }
                }
            }
        }
    }

    /// Approximate GPT-2/Qwen pre-tokenization: optional leading space + letters,
    /// digit runs, punctuation runs, and whitespace runs (newlines separated).
    fn pretokenize(text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let start = i;
            let (ch, clen) = next_char(text, i);
            if ch == '\n' || ch == '\r' {
                while i < bytes.len() {
                    let (c, _) = next_char(text, i);
                    if c == '\n' || c == '\r' { i += c.len_utf8(); } else { break; }
                }
            } else if ch.is_whitespace() {
                while i < bytes.len() {
                    let (c, _) = next_char(text, i);
                    if c.is_whitespace() && c != '\n' && c != '\r' { i += c.len_utf8(); } else { break; }
                }
            } else {
                let mut j: usize;
                // keep one leading space attached to a word/punct chunk
                if ch == ' ' && i + 1 < bytes.len() {
                    let (c2, l2) = next_char(text, i + 1);
                    j = if !c2.is_whitespace() { i + 1 + l2 } else { i + 1 };
                } else {
                    j = i + clen;
                }
                // category of first substantive char
                let first_char = if i < bytes.len() && ch == ' ' && i + 1 < bytes.len() { next_char(text, i + 1).0 } else { ch };
                while j < bytes.len() {
                    let (c, l) = next_char(text, j);
                    let same = if first_char.is_alphabetic() { c.is_alphabetic() }
                        else if first_char.is_ascii_digit() { c.is_ascii_digit() }
                        else if c.is_whitespace() { false }
                        else { !c.is_alphanumeric() && !c.is_whitespace() };
                    if !same { break; }
                    j += l;
                }
                i = j;
            }
            if i == start { i += next_char(text, i).1.max(1); }
            out.push(&text[start..i]);
        }
        out
    }

    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            if let Some((_, id)) = self.special_tokens.iter().find(|(s, _)| s == "<|im_start|>") {
                out.push(*id);
            } else if let Some(id) = self.byte_fallback[b' ' as usize] { let _ = id; }
        }
        let mut rest = text;
        while !rest.is_empty() {
            // find earliest special token occurrence
            let mut best: Option<(usize, &str, u32)> = None;
            for (sp, id) in &self.special_tokens {
                if let Some(pos) = rest.find(sp.as_str()) {
                    if best.map_or(true, |(p, _, _)| pos < p) { best = Some((pos, sp.as_str(), *id)); }
                }
            }
            let (plain, special) = match best {
                Some((pos, sp, id)) => (&rest[..pos], Some((pos, sp, id))),
                None => (rest, None),
            };
            if !plain.is_empty() {
                for piece in Self::pretokenize(plain) {
                    self.bpe_piece(piece, &mut out);
                }
            }
            match special {
                Some((pos, sp, id)) => { out.push(id); rest = &rest[pos + sp.len()..]; }
                None => break,
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(t) = self.tokens.get(id as usize) else { continue; };
            // special tokens are plain ASCII wrappers; still passed through c2b
            for ch in t.chars() {
                if let Some(&b) = self.c2b.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn chatml(system: Option<&str>, user: &str) -> String {
        let mut s = String::new();
        if let Some(sys) = system {
            s.push_str("<|im_start|>system\n");
            s.push_str(sys);
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>user\n");
        s.push_str(user);
        s.push_str("<|im_end|>\n<|im_start|>assistant\n");
        s
    }
}

fn next_char(s: &str, i: usize) -> (char, usize) {
    if i >= s.len() { return ('\0', 1); }
    let ch = s[i..].chars().next().unwrap_or('\0');
    (ch, ch.len_utf8())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Value;
    use std::collections::HashMap;

    #[test]
    fn byte_unicode_is_bijective() {
        let (b2c, c2b) = gpt2_byte_to_unicode();
        for b in 0..=255u16 {
            let ch = b2c[b as usize];
            assert_eq!(c2b.get(&ch), Some(&(b as u8)));
        }
        assert_eq!(b2c[b' ' as usize], '\u{0120}');
    }

    #[test]
    fn encodes_merges_and_roundtrips() {
        // minimal byte-level vocab: single byte tokens + merged tokens
        let (b2c, _) = gpt2_byte_to_unicode();
        let mut tokens: Vec<String> = Vec::new();
        for b in 0..=255u8 { tokens.push(b2c[b as usize].to_string()); }
        let mut types = vec![1i32; tokens.len()];
        for sp in ["<|im_start|>", "<|im_end|>"] {
            tokens.push(sp.to_string());
            types.push(3);
        }
        let merges = vec![format!("{} {}", b2c[b'a' as usize], b2c[b'b' as usize])];
        // add merged token "ab" at end
        tokens.push(format!("{}{}", b2c[b'a' as usize], b2c[b'b' as usize]));
        types.push(1);
        let tok = Tokenizer::from_parts(tokens, merges, types, 0, 0, false);
        let ids = tok.encode("ab", false);
        assert_eq!(ids.len(), 1);
        assert_eq!(tok.decode(&ids), "ab");
        let prompt = Tokenizer::chatml(Some("system"), "ab");
        let enc = tok.encode(&prompt, false);
        assert_eq!(tok.decode(&enc), prompt);
        assert!(tok.special_tokens.iter().any(|(s, _)| s == "<|im_start|>"));
    }

    #[allow(dead_code)]
    fn _unused(_m: HashMap<String, Value>) {}
}

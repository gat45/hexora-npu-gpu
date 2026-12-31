//! Byte-level BPE tokenizer loaded from GGUF metadata (GPT-2/Qwen style).
//! Pure Rust, dependency-free. Handles special tokens and ChatML prompts.

use crate::gguf::{Gguf, Value};
use std::collections::HashMap;
#[path = "tokenizer_unicode.rs"]
mod unicode;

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
    merges: HashMap<String, HashMap<String, u32>>,
    qwen: bool,
    ignore_merges: bool,
    bos_id: Option<u32>,
    eog_ids: Vec<u32>,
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
            .iter().map(|v| v.as_str().map(str::to_owned).ok_or("non-string tokenizer token"))
            .collect::<Result<Vec<_>, _>>()?;
        if tokens.is_empty() || tokens.len() > u32::MAX as usize { return Err("invalid vocabulary size".into()); }
        let model = g.str("tokenizer.ggml.model");
        let pre = g.str("tokenizer.ggml.pre");
        let is_qwen4 = g.str("general.architecture").map_or(false, |s| s.starts_with("qwen4"));
        if model.is_some() && model != Some("gpt2") { return Err(format!("unsupported tokenizer model: {model:?}")); }
        if is_qwen4 && !matches!(pre, Some("qwen4" | "qwen35")) {
            return Err(format!("Qwen4 tokenizer pre metadata unsupported: {pre:?}; inspect GGUF"));
        }
        let qwen = matches!(pre, Some("qwen4" | "qwen35"));
        let merges_raw = match g.get("tokenizer.ggml.merges") {
            Some(v) => v.as_array().ok_or("invalid merges array")?.iter()
                .map(|v| v.as_str().filter(|s| s.split_once(' ').map_or(false, |(a,b)| !a.is_empty() && !b.is_empty()))
                    .map(str::to_owned).ok_or("invalid BPE merge")).collect::<Result<Vec<_>,_>>()?,
            None if qwen => return Err("missing Qwen BPE merges".into()),
            None => Vec::new(),
        };
        let token_types = match g.get("tokenizer.ggml.token_type") {
            Some(v) => v.as_array().ok_or("invalid token types")?.iter()
                .map(|v| v.as_i64().filter(|n| (0..=6).contains(n)).map(|n| n as i32).ok_or("invalid token type"))
                .collect::<Result<Vec<_>,_>>()?,
            None => vec![1; tokens.len()],
        };
        if token_types.len() != tokens.len() { return Err("token type count mismatch".into()); }
        let id = |key: &str| -> Result<Option<u32>, String> {
            match g.get(key) {
                None => Ok(None),
                Some(v) => v.as_u64().filter(|&n| n < tokens.len() as u64)
                    .map(|n| Some(n as u32)).ok_or_else(|| format!("invalid {key}")),
            }
        };
        let eos_id = id("tokenizer.ggml.eos_token_id")?.ok_or("missing EOS ID")?;
        let pad_id = id("tokenizer.ggml.padding_token_id")?.unwrap_or(eos_id);
        let bos_id = id("tokenizer.ggml.bos_token_id")?;
        let add_bos = matches!(g.get("tokenizer.ggml.add_bos_token"), Some(Value::Bool(true)));
        if add_bos && bos_id.is_none() { return Err("add_bos without BOS ID".into()); }
        let mut eog = vec![eos_id];
        for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            if let Some(n) = id(key)? { eog.push(n); }
        }
        let mut tok = Self::from_parts(tokens, merges_raw, token_types, eos_id, pad_id, add_bos);
        tok.qwen = qwen;
        tok.ignore_merges = pre == Some("qwen4");
        tok.bos_id = bos_id;
        if qwen {
            if tok.byte_fallback.iter().any(Option::is_none) { return Err("Qwen BPE vocabulary lacks byte tokens".into()); }
            if let Some(&n) = tok.vocab.get("<|im_end|>") { eog.push(n); }
        }
        tok.eog_ids = eog;
        Ok(tok)
    }

    pub fn from_parts(tokens: Vec<String>, merges_raw: Vec<String>, token_types: Vec<i32>, eos_id: u32, pad_id: u32, add_bos: bool) -> Self {
        let (b2c, c2b) = gpt2_byte_to_unicode();
        let mut vocab = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        let mut token_types = token_types;
        token_types.resize(tokens.len(), 1);
        for (i, t) in tokens.iter().enumerate() {
            vocab.entry(t.clone()).or_insert(i as u32);
            if !t.is_empty() && (token_types[i] == 3 || token_types[i] == 4 || (t.starts_with("<|") && t.ends_with("|>"))) {
                special_tokens.push((t.clone(), i as u32));
            }
        }
        let mut merges: HashMap<String, HashMap<String,u32>> = HashMap::new();
        for (rank, m) in merges_raw.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merges.entry(a.to_string()).or_default().entry(b.to_string()).or_insert(rank as u32);
            }
        }
        let mut byte_fallback = [None; 256];
        for b in 0..=255usize {
            let s = b2c[b].to_string();
            byte_fallback[b] = vocab.get(&s).copied();
        }
        // Longest special token first for matching.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Self { tokens, token_types, vocab, merges, b2c, c2b, byte_fallback, eos_id, pad_id, add_bos, special_tokens, qwen: false, ignore_merges: false, bos_id: None, eog_ids: vec![eos_id] }
    }

    pub fn vocab_size(&self) -> usize { self.tokens.len() }
    pub fn token_text(&self, id: u32) -> Option<&str> { self.tokens.get(id as usize).map(|s| s.as_str()) }
    pub fn token_type(&self, id: u32) -> i32 { self.token_types.get(id as usize).copied().unwrap_or(1) }

    pub fn is_eog(&self, id: u32) -> bool { self.eog_ids.contains(&id) }
    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<(), String> {
        let encoded: String = piece.bytes().map(|b| self.b2c[b as usize]).collect();
        if self.ignore_merges {
            if let Some(&id) = self.vocab.get(&encoded) { out.push(id); return Ok(()); }
        }
        let mut syms: Vec<String> = encoded.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&rank) = self.merges.get(&syms[i]).and_then(|m| m.get(&syms[i+1])) {
                    if best.map_or(true, |(r, _)| rank < r) { best = Some((rank, i)); }
                }
            }
            let Some((_, pos)) = best else { break; };
            let right = syms.remove(pos + 1);
            syms[pos].push_str(&right);
        }
        for sym in syms {
            if let Some(&id) = self.vocab.get(&sym) { out.push(id); continue; }
            for ch in sym.chars() {
                let b = *self.c2b.get(&ch).ok_or("invalid BPE byte symbol")?;
                out.push(self.byte_fallback[b as usize].ok_or_else(|| format!("missing byte token 0x{b:02x}"))?);
            }
        }
        Ok(())
    }

    /// Qwen4 pre-tokenizer, ordered Unicode category scanner.
    fn qwen_pieces(text: &str) -> Vec<&str> {
        let chars: Vec<(usize,char)> = text.char_indices().collect();
        let n = chars.len();
        let at = |i: usize| chars.get(i).map(|p| p.1);
        let letter = |c| unicode::letter(c);
        let number = |c| unicode::number(c);
        let lm = |c| letter(c) || unicode::mark(c);
        let newline = |c| c == '\n' || c == '\r';
        let punct = |c: char| !c.is_whitespace() && !lm(c) && !number(c);
        let mut i = 0;
        let mut out = Vec::new();
        while i < n {
            let start = i;
            let c = chars[i].1;
            let tail = &text[chars[i].0..];
            let contraction = if c == '\'' {
                ["'s","'t","'re","'ve","'m","'ll","'d"].iter().find(|p|
                    tail.get(..p.len()).map_or(false, |v| v.eq_ignore_ascii_case(p))).map(|p| p.len())
            } else { None };
            if let Some(k) = contraction { i += k; }
            else if lm(c) || (!newline(c) && !letter(c) && !number(c) && at(i+1).map_or(false, lm)) {
                if !lm(c) { i += 1; }
                while at(i).map_or(false, lm) { i += 1; }
            } else if number(c) { i += 1; }
            else if punct(c) || (c == ' ' && at(i+1).map_or(false, punct)) {
                if c == ' ' { i += 1; }
                while at(i).map_or(false, punct) { i += 1; }
                while at(i).map_or(false, newline) { i += 1; }
            } else if c.is_whitespace() {
                let mut end = i;
                let mut last_nl = None;
                while at(end).map_or(false, char::is_whitespace) {
                    if newline(chars[end].1) { last_nl = Some(end+1); }
                    end += 1;
                }
                i = last_nl.unwrap_or_else(|| if end < n && end > start+1 { end-1 } else { end });
            } else { i += 1; }
            let end = chars.get(i).map_or(text.len(), |p| p.0);
            out.push(&text[chars[start].0..end]);
        }
        out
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
            } else if ch.is_whitespace() && !(ch == ' ' && i+1 < bytes.len() && !next_char(text,i+1).0.is_whitespace()) {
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
        self.try_encode(text, add_special).expect("tokenizer encoding failed")
    }

    pub fn try_encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>, String> {
        let mut out = Vec::new();
        if add_special && self.add_bos {
            out.push(self.bos_id.ok_or("BOS requested but not defined")?);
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
                for piece in if self.qwen { Self::qwen_pieces(plain) } else { Self::pretokenize(plain) } {
                    self.bpe_piece(piece, &mut out)?;
                }
            }
            match special {
                Some((pos, sp, id)) => { out.push(id); rest = &rest[pos + sp.len()..]; }
                None => break,
            }
        }
        let prefix = if add_special && self.add_bos { 1 } else { 0 };
        if self.decode(&out[prefix..]) != text { return Err("tokenizer round-trip mismatch; no inference performed".into()); }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(t) = self.tokens.get(id as usize) else { continue; };
            if matches!(self.token_type(id), 3 | 4) || self.special_tokens.iter().any(|(_, n)| *n == id) { bytes.extend_from_slice(t.as_bytes()); continue; }
            for ch in t.chars() {
                if let Some(&b) = self.c2b.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        bytes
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

    #[test]
    fn qwen_boundaries_and_errors() {
        assert_eq!(Tokenizer::qwen_pieces("The capital of France is"), ["The"," capital"," of"," France"," is"]);
        assert_eq!(Tokenizer::qwen_pieces("Café e\u{301} 123!\r\n  x I'M"), ["Café"," e\u{301}"," ","1","2","3","!\r\n"," "," x"," I","'M"]);
        let tok = Tokenizer::from_parts(vec!["a".into(), "".into()], vec![], vec![1,3],0,0,false);
        assert!(tok.try_encode("ab",false).is_err());
        assert_eq!(tok.try_encode("a",false).unwrap(), vec![0]);
    }

    #[test]
    fn qwen4_reference_boundaries() {
        fn unhex(hex: &str) -> String {
            String::from_utf8((0..hex.len()).step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i+2],16).unwrap()).collect()).unwrap()
        }
        for line in include_str!("tests/qwen4_boundaries.tsv").lines() {
            let (input, expected) = line.split_once('\t').unwrap();
            let input = unhex(input);
            let expected: Vec<String> = expected.split_whitespace().map(unhex).collect();
            let actual: Vec<String> = Tokenizer::qwen_pieces(&input).into_iter().map(str::to_owned).collect();
            assert_eq!(actual, expected, "input: {input:?}");
        }
    }

    #[allow(dead_code)]
    fn _unused(_m: HashMap<String, Value>) {}
}

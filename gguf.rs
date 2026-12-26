//! Minimal, dependency-free GGUF (v2/v3) metadata and tensor-index reader.
//! Reads only the header/metadata/tensor table; tensor payloads stay on disk.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U8(v) => Some(*v as u64),
            Value::U16(v) => Some(*v as u64),
            Value::U32(v) => Some(*v as u64),
            Value::I32(v) if *v >= 0 => Some(*v as u64),
            Value::U64(v) => Some(*v),
            Value::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::U8(v) => Some(*v as i64),
            Value::I8(v) => Some(*v as i64),
            Value::U16(v) => Some(*v as i64),
            Value::I16(v) => Some(*v as i64),
            Value::U32(v) => Some(*v as i64),
            Value::I32(v) => Some(*v as i64),
            Value::U64(v) => Some(*v as i64),
            Value::I64(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F32(v) => Some(*v as f64),
            Value::F64(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub offset: u64,
}

impl TensorInfo {
    /// Checked element count: returns None on dimension overflow.
    pub fn checked_elements(&self) -> Option<u64> {
        self.dims.iter().try_fold(1u64, |a, &b| a.checked_mul(b))
    }
    pub fn elements(&self) -> u64 {
        self.checked_elements().unwrap_or(0)
    }
}

pub const MAX_GGUF_STRING_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_GGUF_ARRAY_ELEMS: u64 = 16_000_000;
pub const MAX_GGUF_ITEMS: u64 = 1_000_000;
pub const MAX_GGUF_METADATA_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct Gguf {
    pub version: u32,
    pub metadata: HashMap<String, Value>,
    pub kv_order: Vec<String>,
    pub tensors: Vec<TensorInfo>,
    pub tensor_index: HashMap<String, usize>,
    pub alignment: u64,
    pub data_offset: u64,
}

struct ByteReader<R: Read> {
    inner: R,
    budget: usize,
}

impl<R: Read> ByteReader<R> {
    fn new(inner: R) -> Self {
        Self { inner, budget: MAX_GGUF_METADATA_BYTES }
    }
    fn charge(&mut self, bytes: u64) -> io::Result<()> {
        let n = usize::try_from(bytes).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "metadata size overflow"))?;
        self.budget = self.budget.checked_sub(n).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "GGUF metadata budget exceeded"))?;
        Ok(())
    }
    fn exact<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.inner.read_exact(&mut b)?;
        Ok(b)
    }
    fn u8(&mut self) -> io::Result<u8> { Ok(self.exact::<1>()?[0]) }
    fn i8(&mut self) -> io::Result<i8> { Ok(self.exact::<1>()?[0] as i8) }
    fn u16(&mut self) -> io::Result<u16> { Ok(u16::from_le_bytes(self.exact()?)) }
    fn i16(&mut self) -> io::Result<i16> { Ok(i16::from_le_bytes(self.exact()?)) }
    fn u32(&mut self) -> io::Result<u32> { Ok(u32::from_le_bytes(self.exact()?)) }
    fn i32(&mut self) -> io::Result<i32> { Ok(i32::from_le_bytes(self.exact()?)) }
    fn u64(&mut self) -> io::Result<u64> { Ok(u64::from_le_bytes(self.exact()?)) }
    fn i64(&mut self) -> io::Result<i64> { Ok(i64::from_le_bytes(self.exact()?)) }
    fn f32(&mut self) -> io::Result<f32> { Ok(f32::from_le_bytes(self.exact()?)) }
    fn f64(&mut self) -> io::Result<f64> { Ok(f64::from_le_bytes(self.exact()?)) }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()?;
        if n > MAX_GGUF_STRING_BYTES { return Err(io::Error::new(io::ErrorKind::InvalidData, "string too large")); }
        self.charge(n)?;
        let n = n as usize;
        let mut buf = vec![0u8; n];
        self.inner.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }
    fn value(&mut self, ty: u32, depth: usize) -> io::Result<Value> {
        if depth > 16 { return Err(io::Error::new(io::ErrorKind::InvalidData, "value nesting too deep")); }
        Ok(match ty {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.i8()?),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.i16()?),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.i32()?),
            6 => Value::F32(self.f32()?),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let count_u64 = self.u64()?;
                if count_u64 > MAX_GGUF_ARRAY_ELEMS { return Err(io::Error::new(io::ErrorKind::InvalidData, "array too large")); }
                let count = count_u64 as usize;
                self.charge(count_u64.saturating_mul(std::mem::size_of::<Value>() as u64))?;
                let mut v = Vec::with_capacity(count.min(1_000_000));
                for _ in 0..count { v.push(self.value(elem_ty, depth + 1)?); }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.i64()?),
            12 => Value::F64(self.f64()?),
            other => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unknown GGUF value type {other}"))),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut r = ByteReader::new(&mut f);
        let magic = r.exact::<4>()?;
        if &magic != b"GGUF" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a GGUF file"));
        }
        let version = r.u32()?;
        if version != 2 && version != 3 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unsupported GGUF version {version}")));
        }
        let tensor_count_u64 = r.u64()?;
        let kv_count_u64 = r.u64()?;
        if tensor_count_u64 > MAX_GGUF_ITEMS || kv_count_u64 > MAX_GGUF_ITEMS {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "GGUF item count too large"));
        }
        let tensor_count = tensor_count_u64 as usize;
        let kv_count = kv_count_u64 as usize;
        let mut metadata = HashMap::with_capacity(kv_count);
        let mut kv_order = Vec::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = r.string()?;
            let ty = r.u32()?;
            let val = r.value(ty, 0)?;
            kv_order.push(key.clone());
            metadata.insert(key, val);
        }
        let mut tensors = Vec::with_capacity(tensor_count);
        let mut tensor_index = HashMap::with_capacity(tensor_count);
        for i in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            if n_dims > 8 { return Err(io::Error::new(io::ErrorKind::InvalidData, "tensor rank too high")); }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = r.u64()?;
                if d > usize::MAX as u64 { return Err(io::Error::new(io::ErrorKind::InvalidData, "tensor dimension overflows usize")); }
                dims.push(d);
            }
            let ty = r.u32()?;
            let offset = r.u64()?;
            let elems = dims.iter().try_fold(1u64, |a, &b| a.checked_mul(b))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "tensor element count overflow"))?;
            if elems > usize::MAX as u64 { return Err(io::Error::new(io::ErrorKind::InvalidData, "tensor element count overflows usize")); }
            tensor_index.insert(name.clone(), i);
            tensors.push(TensorInfo { name, dims, ty, offset });
        }
        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(32)
            .max(1);
        let pos = r.inner.seek(SeekFrom::Current(0))?;
        let data_offset = pos.checked_add(alignment - 1)
            .and_then(|v| (v / alignment).checked_mul(alignment))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "GGUF data offset overflow"))?;
        Ok(Self { version, metadata, kv_order, tensors, tensor_index, alignment, data_offset })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }
    pub fn u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(|v| v.as_u64())
    }
    pub fn str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn put_str(buf: &mut Vec<u8>, s: &str) { buf.extend_from_slice(&(s.len() as u64).to_le_bytes()); buf.extend_from_slice(s.as_bytes()); }

    #[test]
    fn parses_minimal_gguf_v3() {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // tensors
        b.extend_from_slice(&3u64.to_le_bytes()); // kvs
        // general.architecture = "qwen4exp"
        put_str(&mut b, "general.architecture");
        b.extend_from_slice(&8u32.to_le_bytes()); put_str(&mut b, "qwen4exp");
        // qwen4exp.block_count = 40u32
        put_str(&mut b, "qwen4exp.block_count");
        b.extend_from_slice(&4u32.to_le_bytes()); b.extend_from_slice(&40u32.to_le_bytes());
        // token list array of 2 strings
        put_str(&mut b, "tokenizer.ggml.tokens");
        b.extend_from_slice(&9u32.to_le_bytes()); // array
        b.extend_from_slice(&8u32.to_le_bytes()); // string elements
        b.extend_from_slice(&2u64.to_le_bytes());
        put_str(&mut b, "a"); put_str(&mut b, "b");
        // tensor info
        put_str(&mut b, "blk.0.attn_q.weight");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        b.extend_from_slice(&2u32.to_le_bytes()); // Q4_0
        b.extend_from_slice(&0u64.to_le_bytes());
        let mut dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        dir.push("target");
        dir.push("test-tmp");
        let _ = std::fs::create_dir_all(&dir);
        let mut path = dir;
        path.push(format!("moteur_gguf_test_{}.gguf", std::process::id()));
        File::create(&path).unwrap().write_all(&b).unwrap();
        let g = Gguf::open(&path).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.str("general.architecture"), Some("qwen4exp"));
        assert_eq!(g.u64("qwen4exp.block_count"), Some(40));
        assert_eq!(g.tensors[0].name, "blk.0.attn_q.weight");
        assert_eq!(g.tensors[0].elements(), 16);
        assert_eq!(g.tensors[0].ty, 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_dimension_overflow_oversized_string_and_array() {
        fn base(tensors: u64, kvs: u64) -> Vec<u8> {
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&tensors.to_le_bytes());
            b.extend_from_slice(&kvs.to_le_bytes());
            b
        }
        fn check(tag: &str, b: Vec<u8>) -> io::Result<()> {
            let mut path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            path.push("target");
            path.push("test-tmp");
            let _ = std::fs::create_dir_all(&path);
            path.push(format!("moteur_gguf_bad_{}_{}.gguf", tag, std::process::id()));
            File::create(&path).unwrap().write_all(&b).unwrap();
            let r = Gguf::open(&path).map(|_| ());
            let _ = std::fs::remove_file(&path);
            r
        }
        // tensor dims u64::MAX * 2 overflow
        let mut b = base(1, 0);
        put_str(&mut b, "t");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&u64::MAX.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        assert!(check("dims", b).is_err());
        // single string declared above the 16 MiB cap
        let mut b = base(0, 1);
        put_str(&mut b, "k");
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&(MAX_GGUF_STRING_BYTES + 1).to_le_bytes());
        assert!(check("string", b).is_err());
        // array count above cap and array byte budget
        let mut b = base(0, 1);
        put_str(&mut b, "k");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&(MAX_GGUF_ARRAY_ELEMS + 1).to_le_bytes());
        assert!(check("array", b).is_err());
        let mut b = base(0, 1);
        put_str(&mut b, "k");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&(MAX_GGUF_METADATA_BYTES as u64 / 8 + 1).to_le_bytes());
        assert!(check("budget", b).is_err());
    }
}

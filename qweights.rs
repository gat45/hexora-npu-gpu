//! Lazy, memory-mapped, quantized weight access over a GGUF file.
//! Avoids dequantizing the whole model to f32: rows are read straight from
//! the mapping and dotted in their native block format.

use crate::gguf::{Gguf, TensorInfo};
use crate::mmap::MappedFile;
use crate::quant::{dequantize, row_bytes, row_dot, type_spec};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

pub struct WeightStore {
    pub gguf: Gguf,
    pub map: MappedFile,
    /// Raw expert files (layer_000.bin ...) mapped on demand.
    experts: Vec<Option<MappedFile>>,
    /// Dense NPU tensor handles keyed by tensor name (negative = disabled).
    npu_handles: Mutex<HashMap<String, i32>>,
}

impl WeightStore {
    pub fn open(path: &Path) -> Result<Self, String> {
        let gguf = Gguf::open(path).map_err(|e| e.to_string())?;
        let map = MappedFile::open(path).map_err(|e| e.to_string())?;
        Ok(Self { gguf, map, experts: Vec::new(), npu_handles: Mutex::new(HashMap::new()) })
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.gguf.tensor(name).ok_or_else(|| format!("missing tensor {name}"))
    }

    /// Byte range of a whole tensor inside the mapping.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        let t = self.tensor_info(name)?;
        let spec = type_spec(t.ty).ok_or_else(|| format!("{name}: unsupported quant type {}", t.ty))?;
        let nb = (t.elements() + spec.block - 1) / spec.block * spec.bytes;
        let start = self.gguf.data_offset + t.offset;
        self.map.slice(start, nb as usize).ok_or_else(|| format!("{name}: range outside mapped file"))
    }

    /// Raw bytes of one row (dims[0] elements) of a tensor.
    pub fn row_bytes(&self, name: &str, row: usize) -> Result<&[u8], String> {
        let t = self.tensor_info(name)?;
        let cols = *t.dims.first().ok_or_else(|| format!("{name}: no dims"))?;
        let rows = t.elements() / cols.max(1);
        if (row as u64) >= rows { return Err(format!("{name}: row {row} out of {rows}")); }
        let spec = type_spec(t.ty).ok_or_else(|| format!("{name}: unsupported quant type {}", t.ty))?;
        let total = (t.elements() + spec.block - 1) / spec.block * spec.bytes;
        let row_len = total / rows.max(1);
        let start = self.gguf.data_offset + t.offset + row as u64 * row_len;
        self.map.slice(start, row_len as usize).ok_or_else(|| format!("{name}: row outside mapped file"))
    }

    /// Matrix-vector product with a lazily dequantized row-major tensor:
    /// tensor dims [cols, rows] (GGML ne0=cols), y[r] = dot(row r, x).
    /// Large products are split over CPU threads (rows are independent).
    pub fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let t = self.tensor_info(name)?;
        let cols = *t.dims.first().ok_or_else(|| format!("{name}: no dims"))? as usize;
        if x.len() != cols { return Err(format!("{name}: cols {cols} != input {}", x.len())); }
        let rows = (t.elements() as usize) / cols.max(1);
        let ty = t.ty;
        let row_len = crate::quant::row_bytes(ty, cols as u64)
            .ok_or_else(|| format!("{name}: cols {cols} not aligned to block size"))? as usize;
        let data = self.tensor_bytes(name)?;
        if rows.saturating_mul(row_len) > data.len() {
            return Err(format!("{name}: tensor data {} < {} rows x {} bytes", data.len(), rows, row_len));
        }
        let data = &data[..rows * row_len];
        // Dense HTP path (HEXORA_NPU=1): tensor tiled once into host rpcmem and
        // mapped zero-copy into the DSP, then dense matvec by handle.
        if crate::npu::dense_requested()
            && matches!(ty, crate::quant::GGML_TYPE_Q4_K | crate::quant::GGML_TYPE_Q6_K | crate::quant::GGML_TYPE_Q4_0)
            && rows >= 32 && cols >= 32 && rows.saturating_mul(cols) >= 65_536
        {
            let cached = self.npu_handles.lock().ok().and_then(|m| m.get(name).copied());
            let handle = match cached {
                Some(h) => h,
                None => {
                    let h = match crate::npu::dense_register(ty, rows, cols, data) {
                        Ok(h) => h,
                        Err(e) => { eprintln!("HEXORA_NPU dense register {name}: {e}"); -1 }
                    };
                    if let Ok(mut m) = self.npu_handles.lock() { m.insert(name.to_string(), h); }
                    h
                }
            };
            if handle >= 0 {
                match crate::npu::dense_matvec(handle, x, rows, cols) {
                    Ok(y) => {
                        if std::env::var("HEXORA_NPU_DENSE_CHECK").map(|v| v == "1").unwrap_or(false) {
                            let mut yc = vec![0.0f32; rows];
                            for r in 0..rows {
                                let rb = &data[r * row_len..(r + 1) * row_len];
                                yc[r] = row_dot(ty, rb, x).map_err(|e| format!("{name}[{r}]: {e}"))?;
                            }
                            let (mut num, mut den, mut mx) = (0.0f64, 0.0f64, 0.0f64);
                            for r in 0..rows {
                                let d = (y[r] - yc[r]) as f64;
                                num += d * d; den += (yc[r] as f64) * (yc[r] as f64);
                                mx = mx.max(d.abs());
                            }
                            let rel = (num / den.max(1e-30)).sqrt();
                            eprintln!("HEXORA_NPU_DENSE_CHECK {name} ty={} rows={rows} cols={cols} rel={rel:.3e} max={mx:.3e}", crate::quant::type_name(ty));
                            if !yc.iter().zip(&y).all(|(a,b)| a.to_bits() == b.to_bits()) {
                                crate::npu::note_fallback();
                                return Ok(yc);
                            }
                        }
                        return Ok(y);
                    }
                    Err(e) => {
                        crate::npu::note_fallback();
                        eprintln!("HEXORA_NPU dense matvec {name}: {e} -> CPU");
                    }
                }
            }
        }
        let mut y = vec![0.0f32; rows];
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1);
        // Spawn only for workloads large enough to amortize thread startup.
        let work = rows.saturating_mul(cols);
        if threads > 1 && work >= 262_144 && rows >= threads {
            let per = rows.div_ceil(threads);
            let mut err: Option<String> = None;
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (ci, chunk) in y.chunks_mut(per).enumerate() {
                    let start = ci * per;
                    handles.push(scope.spawn(move || -> Result<(), String> {
                        for (i, slot) in chunk.iter_mut().enumerate() {
                            let r = start + i;
                            let rb = &data[r * row_len..(r + 1) * row_len];
                            *slot = row_dot(ty, rb, x).map_err(|e| format!("{name}[{r}]: {e}"))?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) if err.is_none() => err = Some(e),
                        Err(_) if err.is_none() => err = Some(format!("{name}: worker panicked")),
                        _ => {}
                    }
                }
            });
            if let Some(e) = err { return Err(e); }
            return Ok(y);
        }
        for r in 0..rows {
            let rb = &data[r * row_len..(r + 1) * row_len];
            y[r] = row_dot(ty, rb, x).map_err(|e| format!("{name}[{r}]: {e}"))?;
        }
        Ok(y)
    }

    /// Dequantize a full tensor (only for small tensors like norms/biases).
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.tensor_info(name)?;
        let b = self.tensor_bytes(name)?;
        dequantize(t.ty, b, t.elements() as usize).map_err(|e| format!("{name}: {e}"))
    }

    pub fn tensor_type(&self, name: &str) -> Result<&'static str, String> {
        let t = self.tensor_info(name)?;
        Ok(crate::quant::type_name(t.ty))
    }

    /// Map an external per-layer expert file (layer_000.bin ...).
    pub fn map_expert_layer(&mut self, layer: usize, path: &Path) -> Result<&[u8], String> {
        if self.experts.len() <= layer { self.experts.resize_with(layer + 1, || None); }
        if self.experts[layer].is_none() {
            self.experts[layer] = Some(MappedFile::open(path).map_err(|e| e.to_string())?);
        }
        Ok(self.experts[layer].as_ref().unwrap().as_slice())
    }

    pub fn expected_bytes(&self, name: &str) -> Result<u64, String> {
        let t = self.tensor_info(name)?;
        let nb = row_bytes(t.ty, t.elements()).ok_or_else(|| format!("{name}: unsupported shape/type"))?;
        Ok(nb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;

    fn put_str(b: &mut Vec<u8>, s: &str) { b.extend_from_slice(&(s.len() as u64).to_le_bytes()); b.extend_from_slice(s.as_bytes()); }

    #[test]
    fn lazy_matvec_matches_f32_reference() {
        // GGUF with one F32 2x3 tensor [[1,2,3],[4,5,6]] (dims [3,2]) and one Q4_0 row
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target").join("test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!("qweights_test_{}.gguf", std::process::id()));
        let vals: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF"); b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // no metadata needed
        // tensor 0: F32 [3,2]
        put_str(&mut b, "f32mat"); b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes()); b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); b.extend_from_slice(&0u64.to_le_bytes());
        // tensor 1: Q4_0 [32,2], d=1 all nibbles 0 => each row all -8
        put_str(&mut b, "q4mat"); b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&32u64.to_le_bytes()); b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&2u32.to_le_bytes()); b.extend_from_slice(&24u64.to_le_bytes());
        while b.len() % 32 != 0 { b.push(0); }
        for v in vals { b.extend_from_slice(&v.to_le_bytes()); }
        let mut qblk = vec![0u8; 18]; qblk[1] = 0x3c;
        for _ in 0..2 { b.extend_from_slice(&qblk); }
        File::create(&p).unwrap().write_all(&b).unwrap();

        let ws = WeightStore::open(&p).unwrap();
        let y = ws.matvec("f32mat", &[1.0, 1.0, 1.0]).unwrap();
        assert_eq!(y, vec![6.0, 15.0]);
        let yq = ws.matvec("q4mat", &vec![1.0; 32]).unwrap();
        assert_eq!(yq, vec![-256.0, -256.0]);
        let owner = p.parent().unwrap().join("q4_owner_test");
        std::fs::create_dir_all(&owner).unwrap();
        let _ = std::fs::remove_file(&p);
    }
}

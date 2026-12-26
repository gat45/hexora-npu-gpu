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
    /// Dense NPU handles keyed by tensor name, with the NPU session epoch
    /// so a close/reopen cycle cannot reuse stale DSP slots.
    npu_handles: Mutex<HashMap<String, (u64, i32)>>,
    small_q4k: Mutex<HashMap<String, std::sync::Arc<crate::quant::Q4KPrepared>>>,
}

impl WeightStore {
    pub fn open(path: &Path) -> Result<Self, String> {
        let gguf = Gguf::open(path).map_err(|e| e.to_string())?;
        let map = MappedFile::open(path).map_err(|e| e.to_string())?;
        Ok(Self { gguf, map, experts: Vec::new(), npu_handles: Mutex::new(HashMap::new()), small_q4k: Mutex::new(HashMap::new()) })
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

    fn protected(name:&str,cols:usize)->bool {
        (cols==256 && name.contains("hc_") && name.ends_with("_up.weight"))
            || name.ends_with(".attn_output.weight")
    }

    fn batch_plan<const N:usize>(&self,names:&[String;N],cols:usize)->Option<([i32;N],[usize;N])> {
        let mut sizes=[0usize;N];
        let mut handles=[0i32;N];
        if cols<32 || cols%32!=0 {return None;}
        for (i,name) in names.iter().enumerate() {
            let t=self.tensor_info(name).ok()?;
            if t.dims.len()!=2 || t.dims[0]!=cols as u64 || Self::protected(name,cols) ||
                !matches!(t.ty,crate::quant::GGML_TYPE_Q4_0|crate::quant::GGML_TYPE_Q4_K|crate::quant::GGML_TYPE_Q6_K|crate::quant::GGML_TYPE_F32) {return None;}
            let rows=usize::try_from(t.dims[1]).ok()?;
            if rows==0 {return None;}
            let bytes=usize::try_from(row_bytes(t.ty,cols as u64)?).ok()?.checked_mul(rows)?;
            let data=self.tensor_bytes(name).ok()?.get(..bytes)?;
            sizes[i]=rows;
            let epoch=crate::npu::epoch();
            let h={
                let mut cache=self.npu_handles.lock().ok()?;
                match cache.get(name).copied() {
                    Some((e,h)) if e==epoch && h>=0 => h,
                    _ => match crate::npu::dense_register(t.ty,rows,cols,data) {
                        Ok(h)=>{cache.insert(name.clone(),(epoch,h));h}
                        Err(e)=>{eprintln!("HEXORA_NPU dense register {name}: {e}");-1}
                    }
                }
            };
            if h<0 {crate::npu::note_batch_error();return None;}
            handles[i]=h;
        }
        Some((handles,sizes))
    }

    pub(crate) fn prefill_moe(&self, prefix:&str, xs:&[Vec<f32>])->Option<Vec<[Vec<f32>;3]>> {
        let names=["ffn_gate_inp","ffn_gate_shexp","ffn_up_shexp"].map(|s|format!("{prefix}.{s}.weight"));
        let (handles,sizes)=self.batch_plan(&names,xs.first()?.len())?;
        let rows=sizes.iter().try_fold(0usize,|s,&r|s.checked_add(r))?;
        let flat=crate::npu::prefill(&handles,xs,rows,crate::npu::flag("HEXORA_DMA"))?;
        Some(flat.chunks_exact(rows).map(|row|{
            let mut start=0;
            sizes.map(|size|{let a=start;start+=size;row[a..start].to_vec()})
        }).collect())
    }

    pub(crate) fn try_batch<const N:usize>(&self,names:&[String;N],x:&[f32])->Option<[Vec<f32>;N]> {
        let cols=x.len();
        let (handles,sizes)=self.batch_plan(names,cols)?;
        let total=sizes.iter().try_fold(0usize,|s,&r|s.checked_add(r))?;
        let start=std::time::Instant::now();
        let Some(flat)=crate::npu::batch(&handles,x,total,crate::npu::flag("HEXORA_DMA")) else {
            crate::npu::note_batch_error(); return None;
        };
        if crate::npu::flag("HEXORA_PROF") {
            eprintln!("HX_BATCH names={} cols={} rows={} dma={} us={}",names.join(","),cols,total,crate::npu::flag("HEXORA_DMA"),start.elapsed().as_micros());
        }
        let mut pos=0;
        Some(std::array::from_fn(|i|{let a=pos;pos+=sizes[i];flat[a..pos].to_vec()}))
    }

    pub fn projections<const N:usize>(&self,names:[String;N],x:&[f32])->Result<[Vec<f32>;N],String> {
        let candidate=if crate::npu::dense_requested() && crate::npu::flag("HEXORA_DENSE_BATCH") {
            self.try_batch(&names,x)
        } else {None};
        if let Some(batch)=candidate {
            if !crate::npu::flag("HEXORA_NPU_DENSE_CHECK") && !crate::npu::flag("HEXORA_BATCH_CHECK") {
                return Ok(batch);
            }
            for (i,name) in names.iter().enumerate() {
                let serial=self.matvec(name,x)?;
                if serial.len()!=batch[i].len() || !serial.iter().zip(&batch[i]).all(|(a,b)|a.to_bits()==b.to_bits()) {
                    crate::npu::note_batch_error();
                    return Err(format!("dense batch mismatch at {name}"));
                }
            }
            return Ok(batch);
        }
        let mut out=std::array::from_fn(|_|Vec::new());
        for (i,name) in names.iter().enumerate() {out[i]=self.matvec(name,x)?;}
        Ok(out)
    }

    /// Resolve/register a supported dense tensor and return its NPU handle.
    /// Used by fused DSP operations (e.g. HC mix) that call several matvecs
    /// inside one dspqueue request.
    pub fn dense_handle(&self, name: &str) -> Option<i32> {
        if !crate::npu::dense_requested() { return None; }
        let t = self.tensor_info(name).ok()?;
        if t.dims.len() != 2 { return None; }
        let cols = usize::try_from(t.dims[0]).ok()?;
        if cols < 32 || cols % 32 != 0 || cols > i32::MAX as usize { return None; }
        let rows = usize::try_from(t.dims[1]).ok()?;
        if rows == 0 || rows > i32::MAX as usize { return None; }
        if !matches!(t.ty, crate::quant::GGML_TYPE_Q4_0 | crate::quant::GGML_TYPE_Q4_K | crate::quant::GGML_TYPE_Q6_K) { return None; }
        let guard = crate::npu::flag("HEXORA_SENSITIVE_CPU")
            || (crate::npu::flag("HEXORA_DENSE_BATCH") && std::env::var("HEXORA_SENSITIVE_CPU").as_deref() != Ok("0"));
        if Self::protected(name, cols) && guard { return None; }
        let row_len = usize::try_from(row_bytes(t.ty, cols as u64)?).ok()?;
        let bytes = rows.checked_mul(row_len)?;
        let data = self.tensor_bytes(name).ok()?;
        if bytes > data.len() { return None; }
        let epoch = crate::npu::epoch();
        let mut cache = self.npu_handles.lock().ok()?;
        match cache.get(name).copied() {
            Some((e, h)) if e == epoch && h >= 0 => Some(h),
            _ => match crate::npu::dense_register(t.ty, rows, cols, &data[..bytes]) {
                Ok(h) => { cache.insert(name.to_string(), (epoch, h)); Some(h) }
                Err(e) => { eprintln!("HEXORA_NPU dense register {name}: {e}"); None }
            }
        }
    }

    /// Matrix-vector product with a lazily dequantized row-major tensor:
    /// tensor dims [cols, rows] (GGML ne0=cols), y[r] = dot(row r, x).
    /// Large products are split over CPU threads (rows are independent).
    pub fn matvec(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        if !crate::npu::flag("HEXORA_PROF") || !crate::npu::flag("HEXORA_PROF_MATRIX") {return self.project_one(name,x);}
        let start=std::time::Instant::now();
        let before=crate::npu::dense_stats();
        let result=self.project_one(name,x);
        eprintln!("HX_MATRIX name={} cols={} us={} dense_calls={} ok={}",name,x.len(),start.elapsed().as_micros(),
            crate::npu::dense_stats().1-before.1,result.is_ok());
        result
    }

    /// Compute X W^T with M input rows. Traverse each weight row once
    /// across the microbatch and retain the reference dot reduction order.
    pub(crate) fn project_rows(&self, name: &str, xs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
        let t = self.tensor_info(name)?;
        let cols = t.dims.first().copied().unwrap_or(0) as usize;
        if cols == 0 || xs.iter().any(|x| x.len() != cols) {
            return Err(format!("{name}: invalid input width"));
        }
        let rows = t.elements() as usize / cols;
        let stride = row_bytes(t.ty, cols as u64).ok_or("unsupported row layout")? as usize;
        let data = self.tensor_bytes(name)?;
        if stride == 0 || rows > data.len() / stride { return Err(format!("{name}: truncated")); }
        let mut ys = vec![vec![0.0; rows]; xs.len()];
        for (r, row) in data.chunks_exact(stride).take(rows).enumerate() {
            for (x, y) in xs.iter().zip(&mut ys) {
                y[r] = row_dot(t.ty, row, x)?;
            }
        }
        Ok(ys)
    }

    fn project_one(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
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
        // Small Q4_K tensors (HC inject vectors etc.) stay on CPU but use a
        // predecoded exact copy: same per-row f32 operations and order as
        // row_dot, without re-extracting nibbles on every token.
        if ty == crate::quant::GGML_TYPE_Q4_K && rows <= 8 && cols % 256 == 0 {
            let prep = {
                let mut cache = self.small_q4k.lock().map_err(|_| "small q4k lock poisoned")?;
                match cache.get(name) {
                    Some(p) => p.clone(),
                    None => {
                        let p = std::sync::Arc::new(
                            crate::quant::Q4KPrepared::from_rows(data, rows, cols)
                                .ok_or_else(|| format!("{name}: Q4K prepare failed"))?);
                        cache.insert(name.to_string(), p.clone());
                        p
                    }
                }
            };
            let mut y = vec![0.0f32; rows];
            prep.dot_rows(&x[..cols], &mut y);
            return Ok(y);
        }
        // Dense HTP path (HEXORA_NPU=1): tensor tiled once into host rpcmem and
        // mapped zero-copy into the DSP, then dense matvec by handle.
        let protect=crate::npu::dense_requested() && Self::protected(name,cols)
            && (crate::npu::flag("HEXORA_SENSITIVE_CPU") || (crate::npu::flag("HEXORA_DENSE_BATCH") && std::env::var("HEXORA_SENSITIVE_CPU").as_deref()!=Ok("0")));
        if protect {crate::npu::note_sensitive();}
        if !protect && crate::npu::dense_requested()
            && matches!(ty, crate::quant::GGML_TYPE_Q4_K | crate::quant::GGML_TYPE_Q6_K | crate::quant::GGML_TYPE_Q4_0 | crate::quant::GGML_TYPE_F32)
            && rows >= 32 && cols >= 32 && rows.saturating_mul(cols) >= 65_536
        {
            let epoch = crate::npu::epoch();
            let handle = {
                let mut cache = self.npu_handles.lock().map_err(|_| "dense handle lock poisoned")?;
                match cache.get(name).copied() {
                    Some((e, h)) if e == epoch && h >= 0 => h,
                    _ => match crate::npu::dense_register(ty, rows, cols, data) {
                        Ok(h) => { cache.insert(name.to_string(), (epoch, h)); h }
                        Err(e) => { eprintln!("HEXORA_NPU dense register {name}: {e}"); -1 }
                    },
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
                                let d = y[r] as f64 - yc[r] as f64;
                                num += d * d; den += (yc[r] as f64) * (yc[r] as f64);
                                mx = mx.max(d.abs());
                            }
                            if yc.iter().any(|v|!v.is_finite()) {return Err(format!("nonfinite CPU reference {name}"));}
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
        // Parallelise large CPU projections on the persistent pool (no thread
        // spawn/join per matvec).  Rows are independent so bitwise results are
        // unchanged; the pool caller participates as worker 0.
        let work = rows.saturating_mul(cols);
        if threads > 1 && work >= 262_144 && rows >= threads {
            let failed = std::sync::atomic::AtomicBool::new(false);
            let yp = y.as_mut_ptr() as usize;
            let want = threads.min(rows);
            crate::pool::run(want, |tid, nthr| {
                let r0 = (rows as u64 * tid as u64 / nthr as u64) as usize;
                let r1 = (rows as u64 * (tid as u64 + 1) / nthr as u64) as usize;
                let out = yp as *mut f32;
                for r in r0..r1 {
                    let rb = &data[r * row_len..(r + 1) * row_len];
                    match row_dot(ty, rb, x) {
                        Ok(v) => unsafe { *out.add(r) = v; },
                        Err(_) => { failed.store(true, std::sync::atomic::Ordering::Relaxed); return; }
                    }
                }
            });
            if failed.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(format!("{name}: CPU row_dot failed"));
            }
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

#[cfg(test)]
mod sensitive_tests {
    use super::WeightStore;
    #[test]
    fn protected_names() {
        for name in ["blk.0.hc_attn_up.weight","blk.39.hc_ffn_up.weight","output_hc_up.weight"] {
            assert!(WeightStore::protected(name,256));
            assert!(!WeightStore::protected(name,2048));
        }
        assert!(WeightStore::protected("blk.7.attn_output.weight",2048));
        assert!(!WeightStore::protected("blk.1.ffn_up_shexp.weight",256));
    }
}

impl Drop for WeightStore {
    fn drop(&mut self) {
        let epoch = crate::npu::epoch();
        let cache = self.npu_handles.get_mut().unwrap_or_else(|e| e.into_inner());
        for (_, (e, handle)) in cache.drain() {
            if handle >= 0 && e == epoch { crate::npu::dense_release(handle); }
        }
    }
}

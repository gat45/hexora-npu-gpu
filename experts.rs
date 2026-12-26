//! Expert weight files (`experts-htp-tiled/layer_XXX.bin`, layout
//! `hexagon-tiled-v1`): 256 Q4_0 experts per layer, each expert = gate + up +
//! down. Data is stored as 32x32 4-bit HTP tiles (576 B: 512 B transposed
//! nibble planes + 32 FP16 row scales), not raw row-major Q4_0. This module
//! decodes those tiles on CPU for reference/exactness checks.

use crate::mmap::MappedFile;
use crate::quant::{f16_to_f32, row_dot, GGML_TYPE_Q4_0};
use std::path::{Path, PathBuf};

pub const Q4_0_BLOCK: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18;
pub const HTP_TILE_BYTES: usize = 576;
pub const HTP_TILE_ROWS: usize = 32;

pub struct ExpertLayer {
    path: PathBuf,
    map: MappedFile,
    n_expert: usize,
    n_embd: usize,
    expert_ff: usize,
    bytes_per_tensor: usize,
    expert_stride: usize,
}

impl ExpertLayer {
    pub fn open(path: &Path, n_expert: usize, n_embd: usize, expert_ff: usize) -> Result<Self, String> {
        if n_embd % 32 != 0 || expert_ff % 32 != 0 {
            return Err("expert dimensions must be multiples of 32".into());
        }
        let map = MappedFile::open(path).map_err(|e| format!("{path:?}: {e}"))?;
        let bytes_per_tensor = n_embd * expert_ff / 32 * 18;
        let expert_stride = bytes_per_tensor * 3;
        let need = expert_stride * n_expert;
        if map.len() < need {
            return Err(format!("expert layer {:?}: {} bytes < expected {}", path, map.len(), need));
        }
        Ok(Self { path: path.to_path_buf(), map, n_expert, n_embd, expert_ff, bytes_per_tensor, expert_stride })
    }

    pub fn len(&self) -> usize { self.map.len() }
    pub fn path_str(&self) -> String { self.path.to_string_lossy().into_owned() }
    pub fn expert_stride(&self) -> usize { self.expert_stride }
    /// Contiguous bytes of one expert (gate+up+down tiles) for the NPU backend.
    pub fn expert_bytes(&self, expert: usize) -> Option<&[u8]> {
        if expert >= self.n_expert { return None; }
        self.map.slice((expert * self.expert_stride) as u64, self.expert_stride)
    }

    /// Decode one Q4_0 block (32 weights) for output row `row`, k-block `kt`
    /// from a tiled matrix [ne0 cols, ne1 rows].
    fn tiled_block_dot(&self, mat_base: usize, ne0: usize, row: usize, kt: usize, x_block: &[f32]) -> Result<f32, String> {
        let n_k_tiles = ne0 / 32;
        let ct = row / HTP_TILE_ROWS;
        let r = row % HTP_TILE_ROWS;
        let tile_idx = ct * n_k_tiles + kt;
        let tile_off = mat_base + tile_idx * HTP_TILE_BYTES;
        let tile = self.map.slice(tile_off as u64, HTP_TILE_BYTES).ok_or("tile outside expert file")?;
        // unpack_tile_row_4bit: qs[2i] = low nibble of plane i + high nibble of plane i+8, etc.
        let mut qs = [0u8; 16];
        for i in 0..8 {
            let lo = tile[i * 32 + r];
            let hi = tile[(i + 8) * 32 + r];
            qs[2 * i] = (lo & 0x0f) | ((hi & 0x0f) << 4);
            qs[2 * i + 1] = (lo >> 4) | (hi & 0xf0);
        }
        let d = &tile[512 + 2 * r..512 + 2 * r + 2];
        let mut block = [0u8; 18];
        block[0] = d[0]; block[1] = d[1];
        block[2..18].copy_from_slice(&qs);
        row_dot(GGML_TYPE_Q4_0, &block, x_block)
    }

    fn matvec_tiled(&self, mat_base: usize, ne0: usize, ne1: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != ne0 { return Err(format!("cols {ne0} != input {}", x.len())); }
        if ne0 == 0 || ne1 == 0 || ne0 % 32 != 0 || ne1 % 32 != 0 {
            return self.matvec_tiled_reference(mat_base, ne0, ne1, x);
        }
        let bytes = (ne0 / 32).checked_mul(ne1 / 32)
            .and_then(|n| n.checked_mul(HTP_TILE_BYTES)).ok_or("matrix size overflow")?;
        let w = self.map.slice(mat_base as u64, bytes).ok_or("matrix outside expert file")?;
        crate::adaptive_q4::run(w, ne0, ne1, x, || self.matvec_tiled_reference(mat_base, ne0, ne1, x))
    }

    fn matvec_tiled_reference(&self, mat_base: usize, ne0: usize, ne1: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        if x.len() != ne0 { return Err(format!("cols {ne0} != input {}", x.len())); }
        let n_k_tiles = ne0 / 32;
        let mut y = vec![0.0f32; ne1];
        for row in 0..ne1 {
            let mut acc = 0.0f32;
            for kt in 0..n_k_tiles {
                let xb = &x[kt * 32..(kt + 1) * 32];
                acc += self.tiled_block_dot(mat_base, ne0, row, kt, xb)?;
            }
            y[row] = acc;
        }
        Ok(y)
    }

    /// Compute one expert FFN from hexagon-tiled data:
    /// down(silu(gate(x)) * up(x)).
    pub fn ffn(&self, expert: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        if expert >= self.n_expert { return Err(format!("expert {expert} >= {}", self.n_expert)); }
        if x.len() != self.n_embd { return Err(format!("input {} != embd {}", x.len(), self.n_embd)); }
        let base = expert * self.expert_stride;
        // gate/up: matrix shape [ne0=embd cols, ne1=ff rows]
        let gate = self.matvec_tiled(base, self.n_embd, self.expert_ff, x)?;
        let up = self.matvec_tiled(base + self.bytes_per_tensor, self.n_embd, self.expert_ff, x)?;
        let mut act = vec![0.0f32; self.expert_ff];
        for i in 0..self.expert_ff {
            let g = gate[i];
            act[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
        // down: matrix shape [ne0=ff cols, ne1=embd rows]
        self.matvec_tiled(base + 2 * self.bytes_per_tensor, self.expert_ff, self.n_embd, &act)
    }

    /// Unpack a whole expert tensor (gate/up/down index 0/1/2) to raw Q4_0
    /// row-major bytes for verification against GGUF extraction.
    pub fn unpack_tensor_raw(&self, expert: usize, tensor_idx: usize) -> Result<Vec<u8>, String> {
        if expert >= self.n_expert || tensor_idx > 2 { return Err("expert/tensor out of range".into()); }
        let (ne0, ne1) = if tensor_idx == 2 { (self.expert_ff, self.n_embd) } else { (self.n_embd, self.expert_ff) };
        let base = expert * self.expert_stride + tensor_idx * self.bytes_per_tensor;
        let n_k = ne0 / 32;
        let n_c = ne1.div_ceil(32);
        let mut out = vec![0u8; ne1 * n_k * 18];
        for r in 0..ne1 {
            for kt in 0..n_k {
                let tile_off = base + ((r / 32) * n_k + kt) * HTP_TILE_BYTES;
                let tile = self.map.slice(tile_off as u64, HTP_TILE_BYTES).ok_or("tile outside file")?;
                let rr = r % 32;
                let mut qs = [0u8; 16];
                for i in 0..8 {
                    let lo = tile[i * 32 + rr];
                    let hi = tile[(i + 8) * 32 + rr];
                    qs[2 * i] = (lo & 0x0f) | ((hi & 0x0f) << 4);
                    qs[2 * i + 1] = (lo >> 4) | (hi & 0xf0);
                }
                let o = (r * n_k + kt) * 18;
                out[o] = tile[512 + 2 * rr];
                out[o + 1] = tile[512 + 2 * rr + 1];
                out[o + 2..o + 18].copy_from_slice(&qs);
            }
        }
        let _ = n_c;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;

    #[test]
    fn synthetic_tiled_expert_ffn_all_ones_weights() {
        // n_expert=2, embd=64, ff=32; every tile has nibbles 0x9 (weight +1) and scale d=1.0
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target").join("test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!("expert_tiled_test_{}.bin", std::process::id()));
        let (n_expert, n_embd, ff) = (2usize, 64usize, 32usize);
        let bpt = n_embd * ff / 32 * 18; // 1152
        let tiles_per_tensor = bpt / HTP_TILE_BYTES; // 2
        let stride = bpt * 3;
        let mut b = vec![0u8; stride * n_expert];
        for e in 0..n_expert {
            for t in 0..3 {
                let base = e * stride + t * bpt;
                for ti in 0..tiles_per_tensor {
                    let tile = &mut b[base + ti * HTP_TILE_BYTES..base + (ti + 1) * HTP_TILE_BYTES];
                    for v in &mut tile[..512] { *v = 0x99; } // nibble 9 -> +1
                    for row in 0..32 {
                        tile[512 + 2 * row] = 0x00; tile[512 + 2 * row + 1] = 0x3c; // d=1.0
                    }
                }
            }
        }
        File::create(&p).unwrap().write_all(&b).unwrap();
        let ly = ExpertLayer::open(&p, n_expert, n_embd, ff).unwrap();
        let x = vec![1.0f32; n_embd];
        let y = ly.ffn(1, &x).unwrap();
        // gate = up = 64; silu(64)*64 ~= 4096; down = 32 * 4096 = 131072
        assert_eq!(y.len(), n_embd);
        assert!(y.iter().all(|v| (v - 131072.0).abs() < 1.0), "y0={} ", y[0]);
        let raw = ly.unpack_tensor_raw(1, 0).unwrap();
        assert_eq!(raw.len(), 32 * 2 * 18);
        let v = crate::quant::dequantize(GGML_TYPE_Q4_0, &raw[..18], 32).unwrap();
        assert!(v.iter().all(|&q| (q - 1.0).abs() < 1e-3));
        let _ = std::fs::remove_file(&p);
    }
}

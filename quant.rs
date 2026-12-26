//! Quantized tensor primitives for GGUF data: f16/bf16, Q4_0, Q8_0 dequantization
//! and dot products. Only CPU reference math; no backend intrinsics yet.

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q8_1: u32 = 9;
pub const GGML_TYPE_Q2_K: u32 = 10;
pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_Q8_K: u32 = 15;
pub const GGML_TYPE_IQ2_XXS: u32 = 16;
pub const GGML_TYPE_IQ2_XS: u32 = 17;
pub const GGML_TYPE_IQ3_XXS: u32 = 18;
pub const GGML_TYPE_IQ1_S: u32 = 19;
pub const GGML_TYPE_IQ4_NL: u32 = 20;
pub const GGML_TYPE_IQ3_S: u32 = 21;
pub const GGML_TYPE_IQ2_S: u32 = 22;
pub const GGML_TYPE_IQ4_XS: u32 = 23;
pub const GGML_TYPE_I8: u32 = 24;
pub const GGML_TYPE_I16: u32 = 25;
pub const GGML_TYPE_I32: u32 = 26;
pub const GGML_TYPE_I64: u32 = 27;
pub const GGML_TYPE_F64: u32 = 28;
pub const GGML_TYPE_IQ1_M: u32 = 29;
pub const GGML_TYPE_BF16: u32 = 30;
pub const GGML_TYPE_TQ1_0: u32 = 34;
pub const GGML_TYPE_TQ2_0: u32 = 35;

#[derive(Clone, Copy, Debug)]
pub struct BlockSpec {
    pub block: u64,
    pub bytes: u64,
    pub name: &'static str,
}

pub fn type_spec(ty: u32) -> Option<BlockSpec> {
    let (block, bytes, name) = match ty {
        GGML_TYPE_F32 => (1, 4, "f32"),
        GGML_TYPE_F16 => (1, 2, "f16"),
        GGML_TYPE_BF16 => (1, 2, "bf16"),
        GGML_TYPE_Q4_0 => (32, 18, "q4_0"),
        GGML_TYPE_Q4_1 => (32, 20, "q4_1"),
        GGML_TYPE_Q5_0 => (32, 22, "q5_0"),
        GGML_TYPE_Q5_1 => (32, 24, "q5_1"),
        GGML_TYPE_Q8_0 => (32, 34, "q8_0"),
        GGML_TYPE_Q8_1 => (32, 36, "q8_1"),
        GGML_TYPE_Q2_K => (256, 84, "q2_k"),
        GGML_TYPE_Q3_K => (256, 110, "q3_k"),
        GGML_TYPE_Q4_K => (256, 144, "q4_k"),
        GGML_TYPE_Q5_K => (256, 176, "q5_k"),
        GGML_TYPE_Q6_K => (256, 210, "q6_k"),
        GGML_TYPE_Q8_K => (256, 292, "q8_k"),
        GGML_TYPE_IQ2_XXS => (256, 66, "iq2_xxs"),
        GGML_TYPE_IQ2_XS => (256, 74, "iq2_xs"),
        GGML_TYPE_IQ3_XXS => (256, 98, "iq3_xxs"),
        GGML_TYPE_IQ1_S => (256, 50, "iq1_s"),
        GGML_TYPE_IQ4_NL => (32, 18, "iq4_nl"),
        GGML_TYPE_IQ3_S => (256, 110, "iq3_s"),
        GGML_TYPE_IQ2_S => (256, 82, "iq2_s"),
        GGML_TYPE_IQ4_XS => (256, 136, "iq4_xs"),
        GGML_TYPE_I8 => (1, 1, "i8"),
        GGML_TYPE_I16 => (1, 2, "i16"),
        GGML_TYPE_I32 => (1, 4, "i32"),
        GGML_TYPE_I64 => (1, 8, "i64"),
        GGML_TYPE_F64 => (1, 8, "f64"),
        GGML_TYPE_IQ1_M => (256, 56, "iq1_m"),
        GGML_TYPE_TQ1_0 => (256, 54, "tq1_0"),
        GGML_TYPE_TQ2_0 => (256, 66, "tq2_0"),
        _ => return None,
    };
    Some(BlockSpec { block, bytes, name })
}

pub fn type_name(ty: u32) -> &'static str {
    type_spec(ty).map(|s| s.name).unwrap_or("unknown")
}

pub fn row_bytes(ty: u32, elements: u64) -> Option<u64> {
    let s = type_spec(ty)?;
    if elements % s.block != 0 { return None; }
    Some(elements / s.block * s.bytes)
}

/// IEEE 754 binary16 -> f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 { sign << 31 } else {
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 { f <<= 1; e -= 1; }
            f &= 0x3ff;
            (sign << 31) | ((e as u32) << 23) | (f << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn load_f16(bytes: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
}

/// Dequantize a row of `n` elements of the given GGML type into f32.
pub fn dequantize(ty: u32, bytes: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let spec = type_spec(ty).ok_or_else(|| format!("unsupported quant type {ty}"))?;
    if n as u64 % spec.block != 0 { return Err(format!("element count {n} not divisible by block {}", spec.block)); }
    let need = (n as u64 / spec.block * spec.bytes) as usize;
    if bytes.len() < need { return Err(format!("need {need} bytes, got {}", bytes.len())); }
    let mut out = vec![0.0f32; n];
    match ty {
        GGML_TYPE_F32 => {
            for i in 0..n { out[i] = f32::from_le_bytes([bytes[i*4], bytes[i*4+1], bytes[i*4+2], bytes[i*4+3]]); }
        }
        GGML_TYPE_F16 => {
            for i in 0..n { out[i] = load_f16(bytes, i*2); }
        }
        GGML_TYPE_BF16 => {
            for i in 0..n { out[i] = bf16_to_f32(u16::from_le_bytes([bytes[i*2], bytes[i*2+1]])); }
        }
        GGML_TYPE_Q4_0 => {
            let blocks = n / 32;
            for b in 0..blocks {
                let base = b * 18;
                let d = load_f16(bytes, base);
                let qs = &bytes[base + 2..base + 18];
                for j in 0..16 {
                    let q = qs[j];
                    out[b*32 + j] = ((q & 0x0f) as i32 - 8) as f32 * d;
                    out[b*32 + j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GGML_TYPE_Q8_0 => {
            let blocks = n / 32;
            for b in 0..blocks {
                let base = b * 34;
                let d = load_f16(bytes, base);
                for j in 0..32 {
                    out[b*32 + j] = (bytes[base + 2 + j] as i8) as f32 * d;
                }
            }
        }
        GGML_TYPE_Q4_K => {
            let blocks = n / 256;
            for b in 0..blocks {
                let base = b * 144;
                let d = load_f16(bytes, base) as f32;
                let dmin = load_f16(bytes, base + 2) as f32;
                let scales = &bytes[base + 4..base + 16];
                let qs = &bytes[base + 16..base + 144];
                let get_sm = |j: usize| -> (f32, f32) {
                    let (sc, m) = if j < 4 {
                        ((scales[j] & 63) as f32, (scales[j + 4] & 63) as f32)
                    } else {
                        (
                            ((scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4)) as f32,
                            ((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)) as f32,
                        )
                    };
                    (d * sc, dmin * m)
                };
                for j in 0..4usize {
                    let (s1, m1) = get_sm(2 * j);
                    let (s2, m2) = get_sm(2 * j + 1);
                    let q = &qs[j * 32..j * 32 + 32];
                    let out_base = b * 256 + j * 64;
                    for l in 0..32usize {
                        out[out_base + l] = s1 * ((q[l] & 0x0f) as f32) - m1;
                        out[out_base + l + 32] = s2 * ((q[l] >> 4) as f32) - m2;
                    }
                }
            }
        }
        GGML_TYPE_Q6_K => {
            let blocks = n / 256;
            for b in 0..blocks {
                let base = b * 210;
                let ql = &bytes[base..base + 128];
                let qh = &bytes[base + 128..base + 192];
                let sc = &bytes[base + 192..base + 208];
                let d = load_f16(bytes, base + 208) as f32;
                for half in 0..2usize {
                    let yb = b * 256 + half * 128;
                    let ql_h = &ql[half * 64..half * 64 + 64];
                    let qh_h = &qh[half * 32..half * 32 + 32];
                    let sc_h = &sc[half * 8..half * 8 + 8];
                    for l in 0..32usize {
                        let is = l / 16;
                        let q1 = ((ql_h[l] & 0x0f) | (((qh_h[l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32;
                        out[yb + l] = d * (sc_h[is] as i8 as f32) * q1 as f32;
                        out[yb + l + 32] = d * (sc_h[is + 2] as i8 as f32) * q2 as f32;
                        out[yb + l + 64] = d * (sc_h[is + 4] as i8 as f32) * q3 as f32;
                        out[yb + l + 96] = d * (sc_h[is + 6] as i8 as f32) * q4 as f32;
                    }
                }
            }
        }
        GGML_TYPE_I8 => for i in 0..n { out[i] = (bytes[i] as i8) as f32; },
        GGML_TYPE_I16 => for i in 0..n { out[i] = i16::from_le_bytes([bytes[i*2], bytes[i*2+1]]) as f32; },
        GGML_TYPE_I32 => for i in 0..n { out[i] = i32::from_le_bytes([bytes[i*4], bytes[i*4+1], bytes[i*4+2], bytes[i*4+3]]) as f32; },
        GGML_TYPE_F64 => for i in 0..n { out[i] = f64::from_le_bytes(bytes[i*8..i*8+8].try_into().unwrap()) as f32; },
        _ => return Err(format!("dequantize not implemented for {} ({ty})", spec.name)),
    }
    Ok(out)
}

/// Dot product of a quantized row with an f32 vector, without allocating a full row.
pub fn row_dot(ty: u32, bytes: &[u8], x: &[f32]) -> Result<f32, String> {
    let spec = type_spec(ty).ok_or_else(|| format!("unsupported quant type {ty}"))?;
    let n = x.len();
    if n as u64 % spec.block != 0 { return Err("vector length not block aligned".into()); }
    let need = (n as u64 / spec.block * spec.bytes) as usize;
    if bytes.len() < need { return Err("row too short".into()); }
    if matches!(ty, GGML_TYPE_Q4_0 | GGML_TYPE_Q8_0) {
        let mut acc = 0.0f32;
        let blocks = n / 32;
        for b in 0..blocks {
            let base = b * if ty == GGML_TYPE_Q4_0 { 18 } else { 34 };
            let d = load_f16(bytes, base);
            let mut isum = 0.0f32;
            if ty == GGML_TYPE_Q4_0 {
                let qs = &bytes[base + 2..base + 18];
                for j in 0..16 {
                    let q = qs[j];
                    isum += ((q & 0x0f) as i32 - 8) as f32 * x[b*32 + j];
                    isum += ((q >> 4) as i32 - 8) as f32 * x[b*32 + j + 16];
                }
            } else {
                for j in 0..32 {
                    isum += (bytes[base + 2 + j] as i8) as f32 * x[b*32 + j];
                }
            }
            acc += d * isum;
        }
        Ok(acc)
    } else if ty == GGML_TYPE_Q4_K && n % 256 == 0 {
        // f32 accumulation per sub-block: raw integer nibble dot and plain sum
        // are computed in f32, the scale/min are applied once per 32 elements.
        let mut acc = 0.0f32;
        for b in 0..n / 256 {
            let base = b * 144;
            let d = load_f16(bytes, base);
            let dmin = load_f16(bytes, base + 2);
            let scales = &bytes[base + 4..base + 16];
            let qs = &bytes[base + 16..base + 144];
            let mut sc = [0.0f32; 8];
            let mut mn = [0.0f32; 8];
            for j in 0..8usize {
                let (s, m) = if j < 4 {
                    ((scales[j] & 63) as u32, (scales[j + 4] & 63) as u32)
                } else {
                    (
                        (scales[j + 4] & 0x0f) as u32 | (((scales[j - 4] >> 6) as u32) << 4),
                        ((scales[j + 4] >> 4) as u32) | (((scales[j] >> 6) as u32) << 4),
                    )
                };
                sc[j] = d * s as f32;
                mn[j] = dmin * m as f32;
            }
            let xb = &x[b * 256..b * 256 + 256];
            for j in 0..4usize {
                let q = &qs[j * 32..j * 32 + 32];
                let xlo = &xb[j * 64..j * 64 + 32];
                let xhi = &xb[j * 64 + 32..j * 64 + 64];
                let mut s_lo = 0.0f32;
                let mut s_hi = 0.0f32;
                let mut sx_lo = 0.0f32;
                let mut sx_hi = 0.0f32;
                for l in 0..32usize {
                    let qv = q[l];
                    let a = xlo[l];
                    let c = xhi[l];
                    s_lo += (qv & 0x0f) as f32 * a;
                    s_hi += (qv >> 4) as f32 * c;
                    sx_lo += a;
                    sx_hi += c;
                }
                let s1 = sc[2 * j];
                let s2 = sc[2 * j + 1];
                let m1 = mn[2 * j];
                let m2 = mn[2 * j + 1];
                acc += s1 * s_lo - m1 * sx_lo + s2 * s_hi - m2 * sx_hi;
            }
        }
        Ok(acc)
    } else if ty == GGML_TYPE_Q6_K && n % 256 == 0 {
        let mut acc = 0.0f32;
        for b in 0..n / 256 {
            let base = b * 210;
            let ql = &bytes[base..base + 128];
            let qh = &bytes[base + 128..base + 192];
            let sc = &bytes[base + 192..base + 208];
            let d = load_f16(bytes, base + 208);
            let mut scf = [0.0f32; 16];
            for i in 0..16usize { scf[i] = d * (sc[i] as i8) as f32; }
            for half in 0..2usize {
                let xb = &x[b * 256 + half * 128..b * 256 + half * 128 + 128];
                let ql_h = &ql[half * 64..half * 64 + 64];
                let qh_h = &qh[half * 32..half * 32 + 32];
                let mut s1 = [0.0f32; 2];
                let mut s2 = [0.0f32; 2];
                let mut s3 = [0.0f32; 2];
                let mut s4 = [0.0f32; 2];
                for l in 0..32usize {
                    let qhb = qh_h[l];
                    let q1 = ((ql_h[l] & 0x0f) | ((qhb & 3) << 4)) as i32 - 32;
                    let q2 = ((ql_h[l + 32] & 0x0f) | (((qhb >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql_h[l] >> 4) | (((qhb >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql_h[l + 32] >> 4) | (((qhb >> 6) & 3) << 4)) as i32 - 32;
                    let is = l >> 4;
                    s1[is] += q1 as f32 * xb[l];
                    s2[is] += q2 as f32 * xb[l + 32];
                    s3[is] += q3 as f32 * xb[l + 64];
                    s4[is] += q4 as f32 * xb[l + 96];
                }
                for is in 0..2usize {
                    let bi = half * 8 + is;
                    acc += scf[bi] * s1[is] + scf[bi + 2] * s2[is]
                         + scf[bi + 4] * s3[is] + scf[bi + 6] * s4[is];
                }
            }
        }
        Ok(acc)
    } else {
        let v = dequantize(ty, bytes, n)?;
        Ok(v.iter().zip(x).map(|(a, b)| a * b).sum())
    }
}

/// Predecoded small Q4_K matrix (e.g. the 4-row hyper-connection inject
/// tensors): nibbles as exact f32 integers in x order plus per-sub-block
/// scale/min.  Dotting it reproduces row_dot's f32 grouping bit for bit while
/// avoiding repeated bit extraction and per-block scale decoding.
pub struct Q4KPrepared {
    pub rows: usize,
    pub cols: usize,
    q: Vec<f32>,
    sc: Vec<f32>,
    mn: Vec<f32>,
}

impl Q4KPrepared {
    pub fn from_rows(bytes: &[u8], rows: usize, cols: usize) -> Option<Self> {
        if rows == 0 || cols % 256 != 0 { return None; }
        let blocks = cols / 256;
        let row_len = blocks * 144;
        if bytes.len() < rows * row_len { return None; }
        let mut q = vec![0.0f32; rows * cols];
        let mut sc = vec![0.0f32; rows * blocks * 8];
        let mut mn = vec![0.0f32; rows * blocks * 8];
        for r in 0..rows {
            let row = &bytes[r * row_len..(r + 1) * row_len];
            for b in 0..blocks {
                let base = b * 144;
                let d = load_f16(row, base);
                let dmin = load_f16(row, base + 2);
                let scales = &row[base + 4..base + 16];
                let qs = &row[base + 16..base + 144];
                for j in 0..8usize {
                    let (s, m) = if j < 4 {
                        ((scales[j] & 63) as u32, (scales[j + 4] & 63) as u32)
                    } else {
                        (
                            (scales[j + 4] & 0x0f) as u32 | (((scales[j - 4] >> 6) as u32) << 4),
                            ((scales[j + 4] >> 4) as u32) | (((scales[j] >> 6) as u32) << 4),
                        )
                    };
                    sc[(r * blocks + b) * 8 + j] = d * s as f32;
                    mn[(r * blocks + b) * 8 + j] = dmin * m as f32;
                }
                let qb = &mut q[r * cols + b * 256..r * cols + (b + 1) * 256];
                for j in 0..4usize {
                    let q8 = &qs[j * 32..j * 32 + 32];
                    for l in 0..32usize {
                        let qv = q8[l];
                        qb[j * 64 + l] = (qv & 0x0f) as f32;
                        qb[j * 64 + 32 + l] = (qv >> 4) as f32;
                    }
                }
            }
        }
        Some(Self { rows, cols, q, sc, mn })
    }

    pub fn dot_rows(&self, x: &[f32], y: &mut [f32]) {
        let blocks = self.cols / 256;
        for r in 0..self.rows {
            let qrow = &self.q[r * self.cols..(r + 1) * self.cols];
            let scr = &self.sc[r * blocks * 8..(r + 1) * blocks * 8];
            let mnr = &self.mn[r * blocks * 8..(r + 1) * blocks * 8];
            let mut acc = 0.0f32;
            for b in 0..blocks {
                let xb = &x[b * 256..b * 256 + 256];
                let qb = &qrow[b * 256..b * 256 + 256];
                for j in 0..4usize {
                    let q = &qb[j * 64..j * 64 + 64];
                    let xlo = &xb[j * 64..j * 64 + 32];
                    let xhi = &xb[j * 64 + 32..j * 64 + 64];
                    let mut s_lo = 0.0f32;
                    let mut s_hi = 0.0f32;
                    let mut sx_lo = 0.0f32;
                    let mut sx_hi = 0.0f32;
                    for l in 0..32usize {
                        let a = xlo[l];
                        let c = xhi[l];
                        s_lo += q[l] * a;
                        s_hi += q[32 + l] * c;
                        sx_lo += a;
                        sx_hi += c;
                    }
                    let s1 = scr[b * 8 + 2 * j];
                    let s2 = scr[b * 8 + 2 * j + 1];
                    let m1 = mnr[b * 8 + 2 * j];
                    let m2 = mnr[b * 8 + 2 * j + 1];
                    acc += s1 * s_lo - m1 * sx_lo + s2 * s_hi - m2 * sx_hi;
                }
            }
            y[r] = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4k_prepared_rows_match_row_dot_bits() {
        let rows = 4usize;
        let cols = 512usize;
        let blocks = cols / 256;
        let mut bytes = vec![0u8; rows * blocks * 144];
        let mut s = 0x12345678u32;
        let mut rnd = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); s };
        for r in 0..rows {
            for b in 0..blocks {
                let base = (r * blocks + b) * 144;
                let blk = &mut bytes[base..base + 144];
                for v in blk.iter_mut() { *v = (rnd() >> 16) as u8; }
                blk[0] = 0x00; blk[1] = 0x38; // d ~ 0.5
                blk[2] = 0x00; blk[3] = 0x30; // dmin ~ 0.125
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.017).sin()) * 0.7).collect();
        let prep = Q4KPrepared::from_rows(&bytes, rows, cols).unwrap();
        let mut y = vec![0.0f32; rows];
        prep.dot_rows(&x, &mut y);
        for r in 0..rows {
            let rb = &bytes[r * blocks * 144..(r + 1) * blocks * 144];
            let refv = row_dot(GGML_TYPE_Q4_K, rb, &x).unwrap();
            assert_eq!(y[r].to_bits(), refv.to_bits(), "row {r}");
        }
    }

    #[test]
    fn f16_roundtrip_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3555), 0.33325195);
    }

    #[test]
    fn q4_0_block_dequant_and_dot() {
        // d = 1.0 (0x3c00), all nibbles = 0 => weights = -8
        let mut b = vec![0u8; 18];
        b[0] = 0x00; b[1] = 0x3c;
        let v = dequantize(GGML_TYPE_Q4_0, &b, 32).unwrap();
        assert!(v.iter().all(|&x| x == -8.0));
        let x = vec![1.0f32; 32];
        assert_eq!(row_dot(GGML_TYPE_Q4_0, &b, &x).unwrap(), -256.0);
    }

    #[test]
    fn q4_k_and_q6_k_zero_point_math() {
        // Q4_K: d=1 (0x3c00), dmin=0, all scales=1 (12 bytes low nibbles), qs=0
        let mut b = vec![0u8; 144];
        b[0] = 0x00; b[1] = 0x3c; // d = 1.0
        for i in 0..12 { b[4 + i] = 1; } // scale=1, min=0 for all subblocks
        let v = dequantize(GGML_TYPE_Q4_K, &b, 256).unwrap();
        // q nibble 0 -> 0 * 1 - 0 = 0 everywhere
        assert!(v.iter().all(|&x| x == 0.0));
        // Q6_K: d=1, scales all 2, ql=0, qh=0 -> q = -32 => -32*2*1 = -64
        let mut b6 = vec![0u8; 210];
        b6[208] = 0x00; b6[209] = 0x3c;
        for i in 192..208 { b6[i] = 2; }
        let v6 = dequantize(GGML_TYPE_Q6_K, &b6, 256).unwrap();
        assert!(v6.iter().all(|&x| (x + 64.0).abs() < 1e-3), "got {} first={}", v6.len(), v6[0]);
    }

    #[test]
    fn q4k_q6k_row_dot_matches_dequant_oracle() {
        let mut s = 0x1234_5678_9abc_def1u64;
        let mut rnd = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u32 };
        let x: Vec<f32> = (0..512).map(|i| ((rnd() % 2001) as f32 - 1000.0) * 1e-3 + (i % 7) as f32 * 1e-4).collect();
        for &(ty, bsize) in &[(GGML_TYPE_Q4_K, 144usize), (GGML_TYPE_Q6_K, 210usize)] {
            let mut bytes = vec![0u8; bsize * 2];
            for b in 0..2usize {
                let blk = &mut bytes[b * bsize..(b + 1) * bsize];
                for v in blk.iter_mut() { *v = (rnd() & 0x7f) as u8; }
                if ty == GGML_TYPE_Q4_K {
                    blk[0] = 0x00; blk[1] = 0x2c; // d = 0.0625
                    blk[2] = 0x00; blk[3] = 0x2c; // dmin = 0.0625
                    for i in 4..16 { blk[i] = (rnd() & 0x7f) as u8; }
                } else {
                    blk[208] = 0x00; blk[209] = 0x2c; // d = 0.0625
                }
            }
            let v = dequantize(ty, &bytes, 512).unwrap();
            let oracle: f64 = v.iter().zip(&x).map(|(&w, &q)| w as f64 * q as f64).sum();
            let got = row_dot(ty, &bytes, &x).unwrap() as f64;
            let tol = 1e-3 * oracle.abs().max(1.0);
            assert!((got - oracle).abs() <= tol, "ty={ty} got={got} oracle={oracle} diff={}", (got - oracle).abs());
        }
    }

    #[test]
    fn q8_0_block_dequant_and_dot() {
        let mut b = vec![0u8; 34];
        b[0] = 0x00; b[1] = 0x3c; // d=1
        for i in 0..32 { b[2 + i] = (i as i8) as u8; }
        let v = dequantize(GGML_TYPE_Q8_0, &b, 32).unwrap();
        let expect: f32 = (0..32).map(|i| i as f32).collect::<Vec<_>>().iter().sum();
        let got: f32 = v.iter().sum();
        assert!((got - expect).abs() < 1e-4);
        let x = vec![1.0f32; 32];
        assert!((row_dot(GGML_TYPE_Q8_0, &b, &x).unwrap() - expect).abs() < 1e-4);
    }
}

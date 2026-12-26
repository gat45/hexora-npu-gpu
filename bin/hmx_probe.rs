//! Small on-device probe for the HMX fp16 32x32 tile matvec path.
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s == "deqtile" || s == "deqtile0").unwrap_or(false) {
        let q4k = args[1] == "deqtile";
        let f32_to_f16 = |x: f32| -> u16 {
            let b = x.to_bits();
            let sign = ((b >> 16) & 0x8000) as u16;
            let mut e = ((b >> 23) & 0xff) as i32 - 127 + 15;
            let mut m = b & 0x7fffff;
            if e <= 0 { return sign; }
            if e >= 31 { return sign | 0x7c00; }
            // round to nearest even
            let round = (m >> 13) & 1;
            let mut h = ((e as u32) << 10) | (m >> 13);
            if round == 1 && (m & 0x1fff) != 0 { h += 1; if h >= 0x7c00 { h = 0x7c00; } }
            e = 0;
            sign | (h as u16)
        };
        let f16_to_f32 = |h: u16| -> f32 {
            let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
            let e = ((h >> 10) & 0x1f) as i32;
            let m = (h & 0x3ff) as f32;
            if e == 0 { sign * m * 2.0f32.powi(-24) }
            else if e == 31 { f32::NAN }
            else { sign * (1.0 + m / 1024.0) * 2.0f32.powi(e - 15) }
        };
        let mut tile = vec![0u8; 640];
        let mut s = 0x9e3779b9u32;
        let mut rnd = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 16) & 0xff };
        for i in 0..512 { tile[i] = rnd() as u8; }
        let mut sf = vec![0.0f32; 32];
        let mut bf = vec![0.0f32; 32];
        for r in 0..32 {
            sf[r] = f16_to_f32(f32_to_f16(0.002 + 0.00003 * r as f32));
            bf[r] = if q4k { f16_to_f32(f32_to_f16(0.0005 + 0.00002 * r as f32)) } else { 0.0 };
            let h = f32_to_f16(0.002 + 0.00003 * r as f32);
            tile[512 + 2 * r] = h as u8; tile[513 + 2 * r] = (h >> 8) as u8;
            let h2 = if q4k { f32_to_f16(0.0005 + 0.00002 * r as f32) } else { 0 };
            tile[576 + 2 * r] = h2 as u8; tile[577 + 2 * r] = (h2 >> 8) as u8;
        }
        // pass full tile by using n = tile length (client supports <= 1024)
        let out = match moteur::npu::hvx_probe(&tile, if q4k { 100 } else { 101 }) {
            Some(v) => v,
            None => { println!("DEQTILE FAIL"); std::process::exit(1); }
        };
        let mut max_err = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut worst = 0usize;
        for j in 0..512usize {
            let n = j & 31;
            let byte = tile[j];
            let (lo, hi) = (byte & 15, byte >> 4);
            let (vlo, vhi) = if q4k {
                ((lo as f32) * sf[n] - bf[n], (hi as f32) * sf[n] - bf[n])
            } else {
                ((lo as f32 - 8.0) * sf[n], (hi as f32 - 8.0) * sf[n])
            };
            let got_lo = u16::from_le_bytes([out[4 * j], out[4 * j + 1]]);
            let got_hi = u16::from_le_bytes([out[4 * j + 2], out[4 * j + 3]]);
            for (got, want) in [(got_lo, vlo), (got_hi, vhi)] {
                let g = f16_to_f32(got);
                let e = (g - want).abs();
                let rel = e / want.abs().max(1e-4);
                if e > max_err { max_err = e; worst = j; }
                if rel > max_rel { max_rel = rel; }
            }
        }
        println!("DEQTILE q4k={} max_abs_err={:.6e} max_rel={:.4e} worst_j={} out0={:.6} out1={:.6}",
            q4k, max_err, max_rel, worst,
            f16_to_f32(u16::from_le_bytes([out[0], out[1]])),
            f16_to_f32(u16::from_le_bytes([out[2], out[3]])));
        return;
    }
    if args.get(1).map(|s| s == "hvx").unwrap_or(false) {
        let byte_tests: [u32; 6] = [1, 2, 4, 5, 8, 9];
        {
            let mut inp = vec![0u8; 256];
            for i in 0..64usize {
                let x = i as f32;
                let b = x.to_bits();
                let sign = ((b >> 16) & 0x8000) as u16;
                let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
                let m = b & 0x7fffff;
                let a: u16 = if e <= 0 { sign } else { sign | (((e as u32) << 10) | (m >> 13)) as u16 };
                inp[2 * i] = a as u8; inp[2 * i + 1] = (a >> 8) as u8;
            }
            let out = match moteur::npu::hvx_probe(&inp, 20) {
                Some(v) => v,
                None => { println!("HVX_T20 FAIL"); vec![0u8; 2048] }
            };
            for vi in 0..2usize {
                let vals: Vec<String> = out[vi * 128..vi * 128 + 128].chunks(4).map(|c| {
                    let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    format!("{f:.0}")
                }).collect();
                println!("HVX_T20 V{vi} f32: {}", vals.join(" "));
            }
        }
        let half_tests: [u32; 10] = [3, 6, 7, 10, 11, 12, 13, 14, 15, 16];
        {
            let mut inp = vec![0u8; 256];
            for i in 0..32usize {
                let a = i as f32; let b = 100.0 + i as f32;
                inp[4 * i..4 * i + 4].copy_from_slice(&a.to_le_bytes());
                inp[128 + 4 * i..128 + 4 * i + 4].copy_from_slice(&b.to_le_bytes());
            }
            let out = match moteur::npu::hvx_probe(&inp, 19) {
                Some(v) => v,
                None => { println!("HVX_T19 FAIL"); vec![0u8; 2048] }
            };
            let vals: Vec<String> = out[..128].chunks(2).map(|c| {
                let h = u16::from_le_bytes([c[0], c[1]]);
                format!("{h:04x}")
            }).collect();
            println!("HVX_T19 V0 u16: {}", vals.join(" "));
        }
        for &t in byte_tests.iter().chain(half_tests.iter()) {
            let mut inp = vec![0u8; 256];
            if byte_tests.contains(&t) {
                for i in 0..128 { inp[i] = i as u8; inp[128 + i] = 128 + i as u8; }
            } else {
                for i in 0..64usize {
                    let a: u16 = i as u16;
                    let b: u16 = 0x4000 + i as u16;
                    inp[2 * i] = a as u8; inp[2 * i + 1] = (a >> 8) as u8;
                    inp[128 + 2 * i] = b as u8; inp[128 + 2 * i + 1] = (b >> 8) as u8;
                }
            }
            let out = match moteur::npu::hvx_probe(&inp, t) {
                Some(v) => v,
                None => { println!("HVX_T{t} FAIL"); continue; }
            };
            for (vi, v) in out[..256].chunks(128).enumerate() {
                if byte_tests.contains(&t) {
                    let s: Vec<String> = v.iter().map(|b| format!("{b:02x}")).collect();
                    println!("HVX_T{t} V{vi} bytes: {}", s.join(" "));
                } else if t == 7 {
                    let vals: Vec<String> = v.chunks(2).map(|c| {
                        let h = u16::from_le_bytes([c[0], c[1]]);
                        format!("{h:04x}")
                    }).collect();
                    println!("HVX_T{t} V{vi} u16: {}", vals.join(" "));
                } else {
                    let vals: Vec<String> = v.chunks(2).map(|c| {
                        let h = u16::from_le_bytes([c[0], c[1]]);
                        if h < 64 { format!("a{h}") }
                        else if (0x4000..0x4040).contains(&h) { format!("b{}", h - 0x4000) }
                        else { format!("{h:04x}") }
                    }).collect();
                    println!("HVX_T{t} V{vi} lanes: {}", vals.join(" "));
                }
            }
        }
        return;
    }
    if args.get(1).map(|s| s == "diag").unwrap_or(false) {
        let k = 64usize;
        let n = 64usize;
        let tests = [(0usize, 0usize), (1, 0), (2, 0), (31, 0), (32, 0), (0, 1), (0, 2), (0, 31), (0, 32)];
        for (ki, ni) in tests {
            let mut x = vec![0.0f32; k];
            let mut w = vec![0.0f32; k * n];
            x[ki] = (ki as f32) + 10.0;
            w[ni * k + ki] = 1.0;
            let y = match moteur::npu::hmx_probe(&x, &w, k, n) {
                Some(y) => y,
                None => { println!("diag ki={ki} ni={ni} FAIL"); continue; }
            };
            let mut nz = Vec::new();
            for (i, &v) in y.iter().enumerate() {
                if v.abs() > 1e-3 { nz.push(format!("y[{i}]={v}")); }
            }
            println!("diag ki={ki} ni={ni} -> {}", nz.join(" "));
        }
        return;
    }
    let k: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(64);
    let n: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let mut x = vec![0.0f32; k];
    let mut w = vec![0.0f32; k * n];
    let mut s = 0x12345678u32;
    let mut rnd = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 8) as f32 / 16777216.0) * 2.0 - 1.0 };
    for v in x.iter_mut() { *v = rnd() * 0.5; }
    for v in w.iter_mut() { *v = rnd() * 0.5; }
    let warm = match moteur::npu::hmx_probe(&x, &w, k, n) {
        Some(y) => y,
        None => { eprintln!("HMX_PROBE_FAIL k={k} n={n}"); std::process::exit(1); }
    };
    let iters = 10u32;
    let t0 = Instant::now();
    let mut y = warm;
    for _ in 0..iters {
        y = match moteur::npu::hmx_probe(&x, &w, k, n) {
            Some(y) => y,
            None => { eprintln!("HMX_PROBE_FAIL k={k} n={n}"); std::process::exit(1); }
        };
    }
    let us = t0.elapsed().as_micros() / iters as u128;
    let mut max_err = 0.0f32;
    let mut max_ref = 0.0f32;
    for ni in 0..n {
        let mut acc = 0.0f32;
        for ki in 0..k { acc += x[ki] * w[ni * k + ki]; }
        max_ref = max_ref.max(acc.abs());
        max_err = max_err.max((acc - y[ni]).abs());
    }
    println!("HMX_PROBE k={k} n={n} us={us} max_err={max_err:.6e} max_ref={max_ref:.4} y0={:.5} y_last={:.5}",
        y[0], y[n - 1]);
    if !(max_err < 0.05) { std::process::exit(2); }
}

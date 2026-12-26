//! Small on-device probe for the HMX fp16 32x32 tile matvec path.
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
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

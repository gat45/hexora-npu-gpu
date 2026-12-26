fn main() {
    let mut s: u32 = 0x12345678;
    let mut xs = Vec::new();
    for _ in 0..4000 {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        xs.push((s as f32 / u32::MAX as f32) * 160.0 - 80.0);
    }
    let mut bad = [0usize; 4];
    let mut off = 0;
    while off < xs.len() {
        let n = 4096.min(xs.len() - off);
        let out = moteur::npu::math_probe(&xs[off..off + n]).expect("probe");
        for i in 0..n {
            let x = xs[off + i];
            let r = [x.exp(), x.ln(), 1.0f32 / (1.0f32 + (-x).exp()), x / (1.0f32 + (-x).exp())];
            for j in 0..4 {
                if j == 1 && x <= 0.0 { continue; }
                if out[i * 4 + j].to_bits() != r[j].to_bits() {
                    bad[j] += 1;
                    if bad[j] <= 3 { println!("MISMATCH j={} x={} dsp={:08x} rust={:08x}", j, x, out[i*4+j].to_bits(), r[j].to_bits()); }
                }
            }
        }
        off += n;
    }
    println!("mismatches exp={} ln={} sig={} silu={} of {}", bad[0], bad[1], bad[2], bad[3], xs.len());
}



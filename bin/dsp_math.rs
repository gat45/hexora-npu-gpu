fn main() {
    let xs: Vec<f32> = vec![-30.0,-20.0,-10.0,-7.0,-5.0,-3.0,-2.0,-1.5,-1.0,-0.5,-0.25,-0.1,-0.01,
        0.001,0.01,0.1,0.25,0.5,1.0,1.5,2.0,3.0,5.0,7.0,10.0,20.0,30.0,0.123456,2.7182817,
        1.0000001,1.0001,0.9999,3.14159,6.28318,12.345,100.0,0.0001,1000.0];
    let out = moteur::npu::math_probe(&xs).expect("probe failed");
    let mut bad = [0usize;4];
    for (i,&x) in xs.iter().enumerate() {
        let e = x.exp(); let s = 1.0f32/(1.0e0f32+e); let sig = 1.0f32/(1.0f32+(-x).exp());
        let _ = s;
        let r = [e, x.ln(), sig, x/(1.0f32+(-x).exp())];
        let names = ["exp","ln","sig","silu"];
        for j in 0..4 {
            if j==1 && x<=0.0 { continue; }
            let d = out[i*4+j];
            if r[j].to_bits() != d.to_bits() {
                bad[j] += 1;
                if bad[j] <= 8 {
                    println!("MISMATCH {} x={} rust={:.9e}({:08x}) dsp={:.9e}({:08x}) ulp={}",
                        names[j], x, r[j], r[j].to_bits(), d, d.to_bits(),
                        (r[j].to_bits() as i64 - d.to_bits() as i64));
                }
            }
        }
    }
    println!("mismatches exp={} ln_pos={} sig={} silu={}", bad[0],bad[1],bad[2],bad[3]);
}

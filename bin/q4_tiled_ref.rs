//! Build a reference expert FFN output for the NPU tiled-Q4_0 kernel check.
//! usage: q4_tiled_ref <expert_blob.bin> <out_dir> [embd] [ff] [n_expert]
//! The blob is one `hexagon-tiled-v1` expert (gate+up+down). A sparse layer
//! file of the real size is built so the existing CPU ExpertLayer decodes it.

use moteur::ExpertLayer;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} <expert_blob.bin> <out_dir> [embd] [ff] [n_expert]", args[0]);
        std::process::exit(2);
    }
    let blob_path = PathBuf::from(&args[1]);
    let out_dir = PathBuf::from(&args[2]);
    let embd: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let ff: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(512);
    let n_expert: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(256);
    fs::create_dir_all(&out_dir).unwrap();

    let blob = fs::read(&blob_path).expect("read blob");
    let bytes_per_tensor = embd * ff / 32 * 18;
    let stride = bytes_per_tensor * 3;
    assert_eq!(blob.len(), stride, "blob size mismatch");

    let layer_path = out_dir.join("layer_ref.bin");
    let mut f = OpenOptions::new().create(true).read(true).write(true).truncate(true).open(&layer_path).unwrap();
    f.write_all(&blob).unwrap();
    f.set_len((stride * n_expert) as u64).unwrap();
    f.flush().unwrap();
    drop(f);

    let ly = ExpertLayer::open(&layer_path, n_expert, embd, ff).expect("open reference layer");
    let x: Vec<f32> = (0..embd).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
    let y = ly.ffn(0, &x).expect("cpu ffn");

    let write_f32 = |name: &str, v: &[f32]| {
        let p = out_dir.join(name);
        let mut file = File::create(&p).unwrap();
        let mut bytes = Vec::with_capacity(v.len() * 4);
        for q in v {
            bytes.extend_from_slice(&q.to_le_bytes());
        }
        file.write_all(&bytes).unwrap();
        p
    };
    let xp = write_f32("x.bin", &x);
    let yp = write_f32("yref.bin", &y);
    let norm = y.iter().map(|v| v * v).sum::<f32>().sqrt();
    println!("REF_OK blob={} bytes embd={} ff={} yref={} out={} norm={:.6} first={:.6}",
        blob.len(), embd, ff, yp.display(), y.len(), norm, y[0]);
    let _ = xp;
}

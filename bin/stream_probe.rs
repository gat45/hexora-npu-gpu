//! On-device streaming probe: maps a multi-GB GGUF without loading it all,
//! then runs lazy quantized matvecs on real Qwen4 tensors and MoE routing.

use moteur::{moe_top_k, ExpertLayer, WeightStore};
use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: {} <model.gguf> [--experts <experts-htp-tiled dir>]", args[0]);
        std::process::exit(2);
    }
    let mut experts_dir: Option<String> = None;
    let mut ai = 2;
    while ai < args.len() {
        if args[ai] == "--experts" && ai + 1 < args.len() { experts_dir = Some(args[ai + 1].clone()); ai += 2; } else { ai += 1; }
    }
    let t0 = Instant::now();
    let ws = match WeightStore::open(Path::new(&args[1])) {
        Ok(w) => w,
        Err(e) => { eprintln!("STREAM_OPEN_FAIL {e}"); std::process::exit(1); }
    };
    println!("STREAM_OK mapped_bytes={} tensors={} data_offset={} open_ms={}",
        ws.map.len(), ws.gguf.tensors.len(), ws.gguf.data_offset, t0.elapsed().as_millis());

    // 1) Router: blk.0.ffn_gate_inp.weight [2048, 256] F32 -> 256 expert logits -> top-8
    let hidden = 2048usize;
    let x: Vec<f32> = (0..hidden).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
    let t1 = Instant::now();
    let mut top_expert = None;
    match ws.matvec("blk.0.ffn_gate_inp.weight", &x) {
        Ok(logits) => {
            let top = moe_top_k(&logits, 8);
            let ids: Vec<String> = top.iter().map(|(i, w)| format!("{i}:{w:.4}")).collect();
            top_expert = top.first().map(|(i, _)| *i);
            println!("ROUTER_OK experts={} ms={} top8=[{}]", logits.len(), t1.elapsed().as_millis(), ids.join(","));
        }
        Err(e) => println!("ROUTER_FAIL {e}"),
    }
    if let (Some(dir), Some(eid)) = (experts_dir, top_expert) {
        let path = Path::new(&dir).join("layer_000.bin");
        let t = Instant::now();
        match ExpertLayer::open(&path, 256, 2048, 512) {
            Ok(ly) => {
                println!("EXPERT_MAP_OK file_bytes={} stride={} open_ms={}", ly.len(), ly.expert_stride(), t.elapsed().as_millis());
                let t2 = Instant::now();
                match ly.ffn(eid, &x) {
                    Ok(y) => {
                        let norm = y.iter().map(|v| v * v).sum::<f32>().sqrt();
                        let finite = y.iter().all(|v| v.is_finite());
                        println!("EXPERT_FFN_OK layer=0 expert={} ms={} out={} norm={:.4} finite={} first={:.5}",
                            eid, t2.elapsed().as_millis(), y.len(), norm, finite, y.first().copied().unwrap_or(0.0));
                    }
                    Err(e) => println!("EXPERT_FFN_FAIL {e}"),
                }
                // Full MoE block: router + top-8 experts + gated shared expert
                let t3 = Instant::now();
                match moteur::moe_block(&ws, &ly, 0, &x, 256, 8, 512) {
                    Ok(r) => {
                        let norm = r.output.iter().map(|v| v * v).sum::<f32>().sqrt();
                        let finite = r.output.iter().all(|v| v.is_finite());
                        println!("MOE_BLOCK_OK layer=0 ms={} out={} norm={:.4} finite={} shared_gate={:.4} routes={} first={:.5}",
                            t3.elapsed().as_millis(), r.output.len(), norm, finite, r.shared_gate, r.routes.len(),
                            r.output.first().copied().unwrap_or(0.0));
                    }
                    Err(e) => println!("MOE_BLOCK_FAIL {e}"),
                }
            }
            Err(e) => println!("EXPERT_MAP_FAIL {e}"),
        }
    }

    // 2) Hyper-connection down projection: blk.0.hc_attn_down.weight [8192, 256] Q4_K
    let d = 8192usize;
    let xs: Vec<f32> = (0..d).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
    let t2 = Instant::now();
    match ws.matvec("blk.0.hc_attn_down.weight", &xs) {
        Ok(y) => {
            let norm = y.iter().map(|v| v * v).sum::<f32>().sqrt();
            let finite = y.iter().all(|v| v.is_finite());
            println!("HC_DOWN_OK type={} rows={} cols={} ms={} norm={:.4} finite={} first={:.5}",
                ws.tensor_type("blk.0.hc_attn_down.weight").unwrap_or("?"), y.len(), d,
                t2.elapsed().as_millis(), norm, finite, y.first().copied().unwrap_or(0.0));
        }
        Err(e) => println!("HC_DOWN_FAIL {e}"),
    }

    // 3) Shared expert gate: blk.0.ffn_gate_shexp.weight [2048, 512] Q4_K
    let t3 = Instant::now();
    match ws.matvec("blk.0.ffn_gate_shexp.weight", &x) {
        Ok(y) => {
            let finite = y.iter().all(|v| v.is_finite());
            println!("SHEXP_GATE_OK rows={} ms={} finite={} first={:.5}",
                y.len(), t3.elapsed().as_millis(), finite, y.first().copied().unwrap_or(0.0));
        }
        Err(e) => println!("SHEXP_GATE_FAIL {e}"),
    }

    // 5) SSM/GDN layer 0 on real weights: qwen4exp layer 0 is recurrent
    if let Ok(cfg) = moteur::Qwen4Config::from_gguf(&ws.gguf) {
        let t4 = Instant::now();
        let mut st = moteur::SsmState::new(&cfg);
        match moteur::ssm_step(&ws, &cfg, 0, &mut st, &x) {
            Ok(y) => {
                let norm = y.iter().map(|v| v * v).sum::<f32>().sqrt();
                let finite = y.iter().all(|v| v.is_finite());
                println!("SSM_STEP_OK layer=0 ms={} out={} norm={:.5} finite={} first={:.5}",
                    t4.elapsed().as_millis(), y.len(), norm, finite, y.first().copied().unwrap_or(0.0));
                // second token to exercise conv window + state update
                let t5 = Instant::now();
                match moteur::ssm_step(&ws, &cfg, 0, &mut st, &y) {
                    Ok(y2) => println!("SSM_STEP2_OK ms={} norm={:.5} finite={}",
                        t5.elapsed().as_millis(), y2.iter().map(|v| v*v).sum::<f32>().sqrt(), y2.iter().all(|v| v.is_finite())),
                    Err(e) => println!("SSM_STEP2_FAIL {e}"),
                }
            }
            Err(e) => println!("SSM_STEP_FAIL {e}"),
        }
    }

    // 4) Small F32 vector tensor: blk.0.ssm_a [32]
    match ws.matvec("blk.0.ssm_a", &vec![1.0f32; 32]) {
        Ok(y) => println!("SSM_A_OK sum={:.6} first={:.6}", y.iter().sum::<f32>(), y.first().copied().unwrap_or(0.0)),
        Err(e) => println!("SSM_A_FAIL {e}"),
    }
    println!("STREAM_PROBE_DONE");
}

// Small deterministic two-layer SSM model. No user weights or device required.
use super::*;

fn fixture() -> (Qwen4Model, PathBuf) {
    let dir = std::env::temp_dir().join(format!("hx-batch-{}-{:?}",std::process::id(),std::thread::current().id()));
    std::fs::create_dir(&dir).unwrap();
    let mut weights = Vec::new();
    let mut add = |name:String, cols:usize, rows:usize| weights.push((name,cols,rows));
    add("token_embd.weight".into(),32,16);
    add("output.weight".into(),32,16);
    for l in 0..2 {
        let p=format!("blk.{l}");
        for (name,c,r) in [
            ("attn_qkv.weight",32,24), ("attn_gate.weight",32,8),
            ("ssm_alpha.weight",32,1), ("ssm_beta.weight",32,1),
            ("ssm_a",1,1), ("ssm_dt.bias",1,1), ("ssm_norm.weight",8,1),
            ("ssm_conv1d.weight",4,24), ("ssm_out.weight",8,32),
            ("ffn_gate_inp.weight",32,4), ("ffn_gate_inp_shexp.weight",32,1),
            ("ffn_gate_shexp.weight",32,32), ("ffn_up_shexp.weight",32,32),
            ("ffn_down_shexp.weight",32,32)
        ] { add(format!("{p}.{name}"),c,r); }
        let mut data=vec![0u8;4*1728];
        for (i,tile) in data.chunks_exact_mut(576).enumerate() {
            tile[..512].fill(0x99+(i/3) as u8);
            for d in tile[512..].chunks_exact_mut(2) { d.copy_from_slice(&0x2400u16.to_le_bytes()); }
        }
        std::fs::write(dir.join(format!("layer_{l:03}.bin")),data).unwrap();
    }
    for p in ["blk.0.hc_attn","blk.0.hc_ffn","blk.1.hc_attn","blk.1.hc_ffn","output_hc"] {
        for (name,c,r) in [("norm",64,1),("down",64,4),("up",4,64),("inject",64,2)] {
            add(format!("{p}_{name}.weight"),c,r);
        }
    }
    let mut header=b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend((weights.len() as u64).to_le_bytes());
    header.extend(0u64.to_le_bytes());
    let mut data=Vec::new();
    for (name,c,r) in weights {
        header.extend((name.len() as u64).to_le_bytes());
        header.extend(name.as_bytes());
        header.extend(2u32.to_le_bytes());
        header.extend((c as u64).to_le_bytes());
        header.extend((r as u64).to_le_bytes());
        header.extend(0u32.to_le_bytes());
        header.extend((data.len() as u64).to_le_bytes());
        for i in 0..c*r {
            let v=if name.contains("norm") {1.0f32} else { ((i*13+3)%37) as f32/200.0-0.09 };
            data.extend(v.to_le_bytes());
        }
        while data.len()%32!=0 {data.push(0);}
    }
    while header.len()%32!=0 {header.push(0);}
    header.extend(data);
    let path=dir.join("fixture.gguf");
    std::fs::write(&path,header).unwrap();
        let cfg = Qwen4Config {
            n_layer: 2, n_embd: 32, n_head: 1, n_head_kv: 1, key_length: 8, value_length: 8,
            n_rot: 8, rope_sections: [4, 0, 0, 0], rope_theta: 1e4, rms_eps: 1e-5,
            n_expert: 4, n_used: 2, expert_ff: 32, shared_ff: 32, ssm_conv: 4, ssm_state: 8,
            ssm_groups: 1, ssm_time_step_rank: 1, ssm_inner: 8, full_attention_interval: 4,
            hc_count: 2, hc_rank: 4, indexer_heads: 1, indexer_key_length: 8, indexer_top_k: 8,
            compress_ratios: vec![0], ple_layers: vec![], ple_ngram: 3, ple_heads_per_ngram: 8,
            ple_conv: 4, ple_eos: 0, ple_image: 0, ple_per_layer_input: 4,
            ple_layer_multipliers: vec![1, 2, 3], ple_head_offsets: vec![0; 16],
            ple_head_vocab_sizes: vec![10; 16], n_vocab: 16,
        };
    let mut model=Qwen4Model {
        cfg, ws:WeightStore::open(&path).unwrap(), experts_dir:dir.clone(),
        tokenizer:Tokenizer::from_parts(vec![],vec![],vec![],0,0,false),
        expert_layers:vec![], layers:vec![], ple_state:None, predictor:None,
        transitions:None, tokens:vec![], pos:0, max_ctx:576
    };
    model.reset().unwrap();
    (model,dir)
}

fn bits(v:&[f32])->Vec<u32> {v.iter().map(|x|x.to_bits()).collect()}

#[test]
fn prefill_matches_serial_and_following_decode() {
    let (mut model,dir)=fixture();
    let tokens:Vec<_>=(0..500).map(|i|i%16).collect();
    let mut reference=None;
    for width in [1,2,3,8,16,32] {
        model.reset().unwrap();
        let logits=model.prefill(&tokens,width).unwrap();
        assert!(logits.iter().all(|v|v.is_finite()) && logits[0]!=logits[1]);
        let mut snapshot=bits(&logits);
        for layer in &model.layers {
            let state=layer.ssm.as_ref().unwrap();
            snapshot.extend(bits(&state.conv));
            snapshot.extend(bits(&state.ssm));
        }
        snapshot.extend(bits(&model.forward_token(7).unwrap()));
        assert_eq!(model.pos,501);
        if let Some(expected)=&reference {assert_eq!(expected,&snapshot);} else {reference=Some(snapshot);}
        assert!(model.prefill(&[0;100],width).is_err());
        assert_eq!(model.pos,501);
    }
    drop(model);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "CPU microbenchmark; run in release mode without profiling"]
fn bench_prefill() {
    let (mut model,dir)=fixture();
    let tokens:Vec<_>=(0..500).map(|i|i%16).collect();
    let mut decode=[Vec::new(),Vec::new()];
    let mut samples=[Vec::new(),Vec::new()];
    for i in 0..22 {
        for j in [i%2,1-i%2] {
            model.reset().unwrap();
            let start=std::time::Instant::now();
            std::hint::black_box(model.prefill(&tokens,[1,8][j]).unwrap());
            if i>=1 { samples[j].push(start.elapsed().as_secs_f64()); }
            let start=std::time::Instant::now();
            for &id in &tokens[..64] { std::hint::black_box(model.forward_token(id).unwrap()); }
            if i>=1 { decode[j].push(start.elapsed().as_secs_f64()); }
        }
    }
    for v in &mut samples {v.sort_by(f64::total_cmp);}
    let [a,b]=samples.map(|v|500.0/v[10]);
    for v in &mut decode {v.sort_by(f64::total_cmp);}
    let [da,db]=decode.map(|v|64.0/v[10]);
    println!("CPU synthetic decode control tok/s after serial={da:.2} after batch8={db:.2} delta={:.2}%",100.0*(db/da-1.0));
    println!("CPU synthetic median tok/s serial={a:.2} batch8={b:.2} gain={:.2}%",100.0*(b/a-1.0));
    drop(model);
    std::fs::remove_dir_all(dir).unwrap();
}

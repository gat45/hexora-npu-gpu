# Ã‰tat final du moteur Hexora (Qwen4exp)

## TerminÃ© et testÃ©

- **27 tests unitaires** `cargo test --offline` dans `I:\hexora\moteur`.
- **API `Engine` complÃ¨te** : `Qwen4Engine` implÃ©mente `Engine` (descriptor,
  pression, `generate` streamÃ©) au-dessus de `Qwen4Model`.
- **ModÃ¨le complet 40 couches** exÃ©cutÃ© sur CPH2747 avec les vrais poids
  MobiInfer (33 Go, mmap/streaming, ~4,1 s/token CPU) :
  - embeddings Q4_K, 4 flux hyper-connections (`hc_mix`/`hc_combine`) ;
  - 30 couches SSM/GDN (conv causale, L2 q/k, delta-rule f32, norme gatÃ©e) ;
  - 10 couches d'attention complÃ¨te (Q+gate, RMSNorm, RoPE partiel, GQA 16/2,
    gate sigmoÃ¯de, cache KV) + indexeur QSA sparse (pooling ratio 4, top-k 2051) ;
  - PLE n-gram couche 1 (16 tÃªtes hashÃ©es, conv dilatÃ©e 4Ã—3) ;
  - MoE top-8 + expert partagÃ© sur les 40 couches (dÃ©codeur `hexagon-tiled-v1`) ;
  - tÃªte `output` 248 320 logits, mixeur HC final.
- **Outils** : `qwen_probe`, `stream_probe`, `qwen4_run` (prompt/ChatML/temp/top-p),
  `qwen4_serve` (OpenAI-compatible, SSE, auth optionnelle), `moteur_infer`,
  `selftest`.
- **IntÃ©gration Nexus-Hexora** : `HexoraLocalEngine.kt` + `ActiveEngine.HEXORA_LOCAL`
  + chip Â« Hexora Â» ; pointe sur `http://127.0.0.1:8081/v1`.
- **NPU Hexagon : opÃ©rations rÃ©elles validÃ©es sur CPH2747** â€” notre skeleton
  non signÃ© `libhexora_npu_skel.so` (ELF32 DSP v81, compile Hexagon v81) est
  chargÃ© en **Unsigned PD** et exÃ©cute : `ping`, `add`, `matmul` f32 tuilÃ©
  8 lignes (11 GFLOP/s en 256Â³), `tiled_matvec` Q4_0 `hexagon-tiled-v1`, et
  **l'expert FFN complet rÃ©el du modÃ¨le** (`gate/up -> silu*up -> down`,
  embd 2048, ff 512, expert 0 de `layer_000.bin`) avec
  `maxerr=1.86e-9`, `rel_l2=2.67e-7` contre la rÃ©fÃ©rence CPU Rust ;
  **4,1 ms/expert** en noyau HVX f32 (0,33 GFLOP/s en scalaire DSP).
  Preuves : `reverse/NPU_UNSIGNED_PD_OK.md`, `reverse/NPU_MATMUL_OK.md`,
  `reverse/NPU_EXPERT_FFN_OK.md`. Sources dans `npu/`.
- **NPU branchÃ© dans le moteur Rust** (`HEXORA_NPU=1`) : `src/npu.rs` charge
  `libhexora_npu_client.so` (dlopen), `moe.rs` envoie les experts routÃ©s sur
  `hexora_npu_tiled_ffn`, fallback CPU comptÃ© et journalisÃ©. Forward complet
  rÃ©el 1 token sur CPH2747 : `HEXORA_NPU: backend Hexagon pret`, 4 997 ms,
  top-5 identique Ã  la rÃ©fÃ©rence CPU (`reverse/NPU_FORWARD_OK.md`).
- **QSA > 2051 validÃ© sur device** : `qsa_long_probe` (aarch64) compare
  `qsa_select` Ã  un oracle f64 indÃ©pendant pour n_kv = 2051/2052/2053/2601/
  4101/8201 : `QSA_LONG_OK`, 2051 cellules, dÃ©terministe, biais bloc partiel
  vÃ©rifiÃ© (`reverse/QSA_LONG_OK.md`) ; test unitaire ajoutÃ© (28 tests Rust).
- **DFlash2/MTP** : mÃ©tadonnÃ©es du draft embarquÃ© relevÃ©es (`Qwen4-35B-A3B-
  Dflash2-Q4_0.gguf`, 328 MB, 83 tenseurs, 5 couches, attention non causale
  fenÃªtre 2048, conv noyau 2, fc 10240->2048, selector rank 256/top_k 16,
  target_layers [20,24,28,32,36]) ; forward draft non implÃ©mentÃ©.

## Reste ouvert (pas encore branchÃ© au moteur)

- **NPU : ops hors experts routÃ©s** : les matvec denses Q4_K/Q4_0 (embeddings,
  HC, QKV/GDN/attention, routeur, shared expert, tÃªte) restent CPU ; Ã 
  4,1 ms/expert + copie 1,77 Mo, le run NPU 1 token est Ã  4 997 ms (vs
  5 784 ms CPU mono-run), loin des 8 tok/s de MobiInfer. Il faut rÃ©duire le
  coÃ»t par tuile (~4Ã—), garder les poids rÃ©sidents/slabs et utiliser
  l'opbatch (`reverse/HTP_WIRE_PROTOCOL.md`).
- **DFlash2/MTP** : le draft GGUF est prÃ©sent sur le tÃ©lÃ©phone mais son
  forward (bloc-diffusion, injection KV, conv, sÃ©lecteur) et la vÃ©rification
  spÃ©culative ne sont pas branchÃ©s.
- Validation longue contexte QSA > 2051 faite sur l'indexeur synthÃ©tique
  (`qsa_long_probe`) ; prefill rÃ©el du modÃ¨le au-delÃ  de 2051 tokens non
  rejouÃ© sur tÃ©lÃ©phone (coÃ»t CPU ~4 s/token).
- Build Gradle de Nexus-Hexora pour valider les ajouts Kotlin.


# moteur — moteur d’inférence réécrit proprement (clean-room)

Réécriture Rust (serde_json pour le serveur HTTP) du cœur d’un moteur d’inférence
pour modèles MoE/transformers, dans le cadre de ToRc/Hexora. **Aucun code MobiInfer
n’est copié** : les structures, API et algorithmes sont réimplémentés à partir des
observations (APK, désassemblage, documentation publique).

## Modules (racine et `bin/`)

| Module | Rôle |
| --- | --- |
| `descriptor.rs` | Identité modèle / architecture / quantification / backend / contexte |
| `pressure.rs` | Contrôleur pression mémoire à hystérésis, cooldown, saut de swap |
| `cache.rs` | Cache d’experts LRU/fréquence, épinglage, prélecture, transitions causales |
| `planner.rs` | Planificateur de largeur de brouillons MTP avec coûts mémoire/UFS/cache |
| `graph.rs` | Ordonnancement topologique, lots bornés, cache de graphes |
| `gguf.rs` | Lecteur GGUF v2/v3 (métadonnées, table des tenseurs, alignement) |
| `quant.rs` | Déquantification F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q6_K + dot product |
| `tokenizer.rs` | Tokenizer byte-level BPE depuis GGUF, tokens spéciaux, ChatML |
| `infer.rs` | **Backend CPU dense** : embeddings, RMSNorm, GQA + KV cache, RoPE, SwiGLU, lm_head, sampling, génération |
| `engine.rs` | Trait `Engine`, `ControlPlane` (sans backend), `CpuEngine` |
| `qwen4.rs` | `qwen4exp` : config complète, validation exacte des 902 tenseurs, mixage/combinaison hyper-connections, routage MoE top-k |
| `mmap.rs` | Mapping lecture seule (Windows `MapViewOfFile`, Android/Linux `mmap`) sans dépendance |
| `qweights.rs` | Accès poids quantifiés paresseux sur le GGUF mappé : `matvec` ligne par ligne, `tensor_f32`, mapping des fichiers experts |
| `experts.rs` | Décodeur CPU du layout `hexagon-tiled-v1` (tuiles 32×32 Q4_0, 576 B) + FFN d’expert complet mappé depuis `layer_XXX.bin` |
| `moe.rs` | Bloc MoE complet : routeur top-k, somme pondérée des experts, expert partagé avec porte sigmoïde |
| `ssm.rs` | Bloc récurrent SSM/GDN qwen4exp (conv1d causale + SiLU + L2 q/k, delta-rule f32, RMSNorm + sigmoid(z), `ssm_out`) |
| `attention.rs` | Couches d’attention complète qwen4exp : Q gaté (moitié gate), RMSNorm q/k, RoPE partiel (64 dims), GQA 16/2 + cache KV, sortie gatée sigmoïde, sélection sparse **QSA indexer** (blocs ratio 4, top-k 2048+3) |
| `ple.rs` | Couche PLE n-gram (16 têtes hashées, grouped RMS, porte signe√, conv dilatée 4×3, SiLU) |
| `qwen4_model.rs` | Assemblage complet 40 couches qwen4exp : hyper-connections, SSM/attention, PLE, MoE top-8, tête finale, logits ; **`Qwen4Engine` implémente le trait `Engine`** (génération streamée) |

## Ce qui fonctionne et est testé

- **Tests unitaires** (`cargo test --offline`) : contrôleurs, GGUF, quant (dont
  blocs Q4_K/Q6_K et `row_dot` direct), tokenizer round-trip, forward dense,
  DeltaNet, hyper-connections, PLE, attention/RoPE.
- `qwen4_run` exécuté sur le CPH2747 : **forward complet 40 couches qwen4exp**
  sur le vrai modèle 33 Go en streaming mmap, ~4,3 s/token CPU multi-thread,
  prefill ChatML + génération greedy (`" thinkingThe user"`).
- `qwen4_serve` : serveur HTTP local OpenAI-compatible (`/health`, `/v1/models`,
  `/v1/chat/completions` streaming SSE et non-streaming, `/v1/completions`),
  clé API optionnelle via `MOTEUR_API_KEY`, testé sur CPH2747.
- Intégration Nexus-Hexora : `ActiveEngine.HEXORA_LOCAL` + `HexoraLocalEngine.kt`
  + chip « Hexora » dans `ModelesIaPage.kt` (pointe sur `http://127.0.0.1:8081/v1`).
- Binaire Android `selftest` exécuté sur CPH2747 : `MOTEUR_SELFTEST_OK checks=7`.
- `qwen_probe` exécuté sur le vrai Qwen4 MobiInfer du CPH2747 : GGUF 902 tenseurs,
  tokenizer 248 320 tokens/247 587 merges, poids F32/F16/Q4_0 réels, experts 40/40.
- `moteur_infer <model.gguf> <prompt>` : inférence CPU de bout en bout pour modèles
  denses GGUF (Llama/Qwen2/Qwen3-style) chargés en f32.

## Limites actuelles

- Le backend CPU dense charge les poids en f32 (plafond `MOTEUR_MAX_WEIGHT_MB`,
  défaut 4 Go) : pas encore de mmap/streaming ni d’experts sur disque.
- `qwen4exp` (hyper-connections, PLE n-gram, hybride SSM/GDN + full attention,
  indexer, experts top-8, DFlash2) n’est pas encore exécuté par `infer.rs` ;
  `qwen_probe` valide déjà son chargement/tokenizer/layout.
- Backend Hexagon/HTP, kernels NEON et FastRPC pas encore branchés.
- `CpuEngine::generate` borne la génération à 64 tokens et ne streame pas encore
  les tokens un par un.

## Commandes

```sh
cargo fetch --locked
cargo build --locked --offline
cargo test --locked --offline
cargo run --locked --offline --bin selftest
cargo run --offline --release --bin moteur_infer -- model.gguf "Bonjour" 32 0.0
cargo run --offline --release --bin qwen_probe -- model.gguf --experts <dir>
cargo run --offline --release --bin qwen4_run -- model.gguf <dir> --chat --prompt "Bonjour" --max-new 4
cargo run --offline --release --bin qwen4_serve -- model.gguf <dir> 8081
```

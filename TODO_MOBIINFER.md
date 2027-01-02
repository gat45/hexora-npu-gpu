# TODO — audit différentiel Hexora vs MobiInfer (Qwen4-35B-A3B, CPH2747)

Références : `I:\hexora\Nouveau Document texte (3).txt`, reverse `rvs-snap/reverse`,
source publique MobiInfer (`IPADS-SAI/Mobiinfer-Android` : `src/llama-moe-*`,
`ggml/src/ggml-hexagon/htp/*`).

## 0. Résultat décisif du test « disque éliminé » (mesuré CPH2747)
- Banque 1536 Mio, politique globale LFU, sans prefetch/prédiction :
  - pass 0 (froid, 832 misses) : step3 = 293 ms/token ;
  - pass 1 après `model.reset()` sur la même séquence (0 miss, 100 % hits) :
    **216–219 ms/token** (step3 = 219 ms).
- Profil chaud (100 % hits) : `hc1=25 ms`, `core=70 ms`, `hc2=25 ms`,
  `moe=61 ms`, `head=17 ms`, `ple=1 ms`, reste ~20 ms.
- Conclusion : le disque/les misses ne sont plus le goulot principal
  (~75 ms max). **~150 ms de compute/dispatch restent** à récupérer pour
  atteindre les 66 ms MobiInfer : cœur GDN/attention CPU (~70 ms), HC (~50 ms),
  kernels experts + routeur/shared (~61 ms), tête (~17 ms).
- Prochaine action prioritaire : porter/vectoriser ces composants sur DSP
  (HVX/PWL/command-group), pas plus de tuning de cache/prédiction.

## 1. Préchargement : distinguer les 4 catégories (compteurs)
- [x] `pred_late` : expert correctement prédit mais encore en vol à l'arrivée
  de la demande (compté sur les offsets demandés, + `pred_late_wait_us`).
- [x] `pred_unused_loaded` : expert préchargé dans un slot mais non demandé
  par les routes réelles de la couche (complété `pred_wasted_bytes`).
- [x] `pred_evicted_unused` : slot préchargé évincé/écrasé avant usage.
- [x] `pred_dup_skipped` : préchargement ignoré car une lecture du même offset
  est déjà en vol.
- [ ] Réduire le gaspillage (`unused_loaded` + `evicted_unused`) via un score
  de valeur prédictive / admission I/O (voir MobiInfer `llama-moe-io-admission.h`,
  `llama-moe-adaptive-prefetch.h`), pas seulement une profondeur fixe.

## 2. Décodage des opcodes/descripteurs HTP (fait pour 84/85)
Source publique `ggml/src/ggml-hexagon/htp/htp-ops.h` (enum `htp_op_code`),
`ggml-hexagon.cpp`, `htp-fusion.cpp`, `matmul-ops.c` :
- 84 = `HTP_OP_MUL_MAT_ID_SLAB_NX` : fusion de **deux** MUL_MAT_ID à adressage
  slab (poids gate + up partageant activation et ids) en une op, N=2 sorties
  (`fuse_mul_mat_id_slab_nx`, commentaire « gate/up sharing act/ids »).
- 85 = `HTP_OP_MUL_MAT_ID_SLAB_N` : MUL_MAT_ID à adressage slab « multi-poids »
  (`meta.group.size()>1`, table de chunks inline, `slab_n_weights`) ; dans le
  paquet [84,85] il porte l'autre projection experte de la couche
  (probablement down — à confirmer par décodage des params Frida).
- 86 = `HTP_OP_MUL_MAT_ID_REGISTRY` ; 87/88 = `MUL_MAT_ID_CHUNKS(_NX)` ;
  89 = `MOE_MAP_SLOTS` ; 79/80 = `DSV4_HC_PRE/POST` ; 81 = `TOP_K_MASK` ;
  82 = `LIGHTNING_INDEXER`.
- `struct htp_op_desc` (232 o) : `opcode u32, flags u32, params[16] i32,
  kernel_params[32] i32, src[10] u16, dst[4] u16, pad[2] u16`.
- [x] Corriger la table reverse (ancien décalage +1 : 84 annoncé
  `matmul_id_impl`, 85 `registry`).
- [ ] Rejouer une trace Frida réelle et décoder les `params/kernel_params` des
  paquets `[84,85]` pour confirmer N (gate/up vs down), `slab_n_slots`,
  `slab_n_local0/1`, `slab_n_weights`, et documenter le layout exact.
- [ ] Reproduire la fragmentation adaptative `llama-moe-decode-split.h` :
  hits calculés pendant le chargement des misses ; conserver l'ordre top-k
  original avec indices masqués -1 ; accumulation dans l'ordre du routeur.

## 3. Mécanismes MobiInfer à reproduire ensuite (priorisés)
- [ ] P0 split dynamique hits/misses + calcul des hits pendant I/O des misses.
- [ ] P0 promotion des requêtes (`priority::needed_prefetch`) quand le routeur
  exact confirme une prédiction en attente (clé layer/expert/binding/generation).
- [ ] P0 lecture directe dans les slots (sans buffer intermédiaire) ; O_DIRECT
  testé sur rpcmem = EFAULT, donc prévoir buffer hôte aligné ou DMA bounce.
- [ ] P0 pool global de slots + cache élastique (`llama-moe-global-slot-pool.h`,
  `llama-moe-chunk-pager.h`) au lieu du découpage fixe par couche.
- [ ] P1 LUT couche 0 (4096 entrées, 48 Kio) pour lancer les lectures avant la
  fin de l'attention initiale.
- [ ] P1 cache de plans OpBatch (<0,05 ms/layer) et command-group par couche.
- [ ] P1 correction résiduelle prédictive : historique circulaire 16 positions,
  SIMD, rollback par position (actuel : 1 slot, alpha global).
- [ ] P1 TinyLFU / politiques de résidence pilotées par traces (les traces
  Hexora montrent LRU 83,96 %, LFU 83,69 %, TinyLFU 82,83 % ; statique 86,13 %,
  Belady 91,25 %).
- [ ] P2 oracle MILP Inkling hors-ligne pour le placement/résidence.
- [ ] P2 LUT/décode de la mémoire DMA régulée (`dma_pace`).

## 4. Garde-fous
- Toujours : même modèle Qwen4/weights/prompt, top-5/logits comparés, 0 erreur,
  pas de copies de code MobiInfer (s'inspirer uniquement).
- Mesurer froid/chaud et par phase (HEXORA_P2/PROF) ; ne pas attribuer à une
  optimisation un gain déjà compté ailleurs.

## 2026-12-26 (implementation) - corrections moteur et mesures CPH2747

- Cache maintenance DSP (`npu/hexora_group_dsp.h`) : nettoyage des poids experts
  uniquement lors d'un changement (handle, version), plus de flush global par
  appel routed_group. Meme top5/logits (verifie device 4 steps) ; step3
  244 -> 239 ms (~-2.0 %, +0.2 tok/s). Gains inclus dans le meme run baseline.
- Fragmentation MoE dynamique opt-in (`HEXORA_MOE_FRAGMENT=3|4`) dans
  `hexora_banks.h`/`moe.rs` : top-k decoupe en paquets, shared down separe.
  255-260 ms vs 239-248 ms ; top5 identique, 0 erreur ; desactivee par defaut
  (surcout de roundtrips).
- Promotion des requetes necessaires (`needed_prefetch`) : les prefetchs
  correspondant aux routes courantes passent en tete, les prefetchs errones de
  la couche sont annules, attente conditionnelle ; compteurs `priority_hits`,
  `needed_waits` (`HEXORA_GOV`). Correctif d'eviction des slots `busy`.
- Gouverneur de profondeur prefetch (`HEXORA_IO_GOVERNOR=1`) : ajuste la
  profondeur sur gaspillage/attentes, hysteresis par token ; 4 -> 2 en run
  froid sans gain mesurable (248 vs 248 ms), opt-in.
- Predicteur transitions par couche (`HEXORA_TRANSITIONS=1`) et lissage
  residuel (`HEXORA_RESIDUAL_BETA=0.75`) portes sur main : top5 identique mais
  couverture faible/attentes accrues (274/264 ms), opt-in.
- HC fusion hybride bit-exacte (`HEXORA_HC_FUSE=1`) : op4 DSP renvoie g, la
  sigmoide reste CPU (pas d'emulation double DSP). Protocol HCMR/HCMS
  (`hexora_client_hc_mix_g` / `_inj_g`). Mesure 269 ms (-48 ms de gain, plus
  lent) ; conserve opt-in en attendant optimisation du contexte queue worker.
- Outils : `tools/placement_oracle.py` (layout coactivation Hexora + MILP
  Inkling couts UFS/DDR/DMA/contention) et `tools/dflash_probe.py` (GGUF
  DFlash2 separe : 5 couches, block_size=8, target_layers 20/24/28/32/36,
  selector 256/16, sliding_window 2048, non causal ; 83 tenseurs).
- Tests : `cargo test --offline` OK (0 echec) ; `tests/predict_advice_test.py`
  PASS ; tools executes ; 44 bugs streaming/benchmark corriges et pousses dans
  inkling-2-mini (364d6cc) et hexora (5d893c9, cb0e309).
- Reste : 15 tok/s non atteint ; plancher compute ~219 ms (core 70, hc 50,
  moe 61, head 16). Plan : noyaux v81/HMX 4-bit exacts, fusion command-group
  par couche, prefill batch, DFlash draft separe.


## HX84 ? GPU/CPU/HTP sans duplication RAM (2027-01-02)

Source des mesures : `hexora-beta` docs/156-HX84-GPU-CPU-HTP-TODO-20270102.md et commit moteur `Mobiinfer-Fix 40810d697e9ce5b05cc08c2b9af5d3ca4aabe55e`.

- [ ] Ne pas dupliquer poids/KV en RAM : partager les buffers DMA-BUF, le GPU ne traite que des taches independantes (preparation tensorielle, dequant/repack, experts residents).
- [ ] Mesurer le cout complet GPU : transferts DMA-BUF, fences, contention DDR avec le NPU HTP, thermique ; ne retenir que si gain net positif.
- [ ] Corriger/r?pliquer le contrat de propriete fd DMA-BUF (fd ouvert jusqu'a liberation du buffer importe) pour tout backend GPU/Vulkan/OpenCL ajoute ici.
- [ ] Ajouter un mode de mesure CPU idle/spin separe du temps DSP (OPPOLL 0/1/2 cote GGML, sans supprimer les synchronisations necessaires).
- [ ] Tests physiques CPH2747 : multi-passes A/B/B/A, identite tokens, plateau memoire 100 cycles load/unload.

# AUDIT_72_STATUS - Hexora Rust (I:\hexora\moteur)

Date : 2026-12-25. Depot local `I:\hexora\moteur` n'est pas un depot git
(pas de HEAD local ; le snapshot audite est le commit GitHub 8aee541).
Instruction proprietaire : appliquer les corrections en parallele du travail
NPU. Aucun fichier du reverse, modele, APK ou backup n'a ete modifie.

Statuts : FIXED (corrige + test), PARTIAL (partie corrigee), OPEN, DEFERRED.

## Corrections appliquees dans cette passe

| ID | Statut | Preuve / modification | Test |
|---:|---|---|---|
| 10 | FIXED | graph.rs: `group_batches` refuse `max_bytes==0`/`max_ops==0` et n'inclut jamais un op seul > `max_bytes` | graph::tests etendu (op 200 o hors budget 150 refuse, limites 0 -> vide) |
| 11 | FIXED | graph.rs: cle de cache inclut `max_bytes` et `max_ops` | graph::tests: meme graphe, budget 1000 vs 150 -> plans differents |
| 25 | FIXED | cache.rs: `insert` retourne bool ; `prefetch` n'incremente `prefetch_queued` que si l'insertion reussit (capacite 0 / tous pins = false) | cache::tests::zero_capacity_and_all_pinned_refuse_prefetch_without_counting |
| 52 | FIXED | infer.rs: `max_weight_bytes` compte le stockage dense f32 (4 o/element, checked add) au lieu des octets quantifies | cargo check/test ; refus explicite avant dequant |
| 57 | FIXED | moe.rs: l'expert partage utilise la largeur reelle de `ffn_gate_shexp`/`ffn_up_shexp` (shared_ff) au lieu de `expert_ff` | compilation + suite ; fixture dediee a ajouter |
| 64 | PARTIAL | qwen4_model.rs: `max_tokens == 0` renvoie 0 token (Finished 0) au lieu de forcer 1 | suite ; politiques CPU/serveur (cap 64, clamp 128) non unifiees |

## Etat des autres IDs (non corriges dans cette passe)

- 01/02/04/06 : PARTIAL/FIXED cote preuve NPU - notre skeleton non signe
  (Unsigned PD) execute `ping`, `add`, `matmul` HVX (11 GFLOP/s 256^3),
  `tiled_matvec` et l'expert FFN Q4_0 reel (maxerr 1,86e-9, 4,1 ms/expert) ;
  branche dans le moteur (`HEXORA_NPU=1`, forward 1 token 4 997 ms, top-5
  identique CPU). Preuves sous `adb shell` + `su -c` uniquement : execution
  sous UID APK ordinaire non prouvee (A_VERIFIER) ; HMX non prouve.
  IDL reste un contrat distinct de l'ABI 8 (pas de compatibilite annoncee).
- 03/39 : OPEN backend NPU optionnel branche pour les experts seulement ;
  pas de machine d'etats complete (ready/failed/draining).
- 05/40 : OPEN scripts de build encore localises (chemins WSL/NDK).
- 07/08/09/12 : OPEN (validation DAG/cycles, budgets 'input_bytes',
  cle de cache structurelle).
- 13 : FIXED par conception (OpKind::code est interne, distinct des opcodes
  HTP ; aucun mapping ABI 8 n'est annonce).
- 14/16/17/18/30 : OPEN/DEFERRED (I/O physique, RPCMEM/DMA-BUF, cache,
  instrumentation) - voir reverse/MOBIINFER_GAP_AND_PLAN.md et rapport UFS.
- 15/21/28/29/32/26/27 : OPEN (propriete physique du cache, generation de
  slot, leases, manifeste/checksums experts, tuiles natives NPU).
- 19/20/35/36/46-51/53/54 : OPEN/OPPORTUNITE (perf, threads, quant, MTP,
  cache de prefixe, HTTP concurrence).
- 22 : OPEN (transaction/rollback des etats par token).
- 23/50/51 : OPEN (MTP/planner non branche ; DFlash2 draft GGUF present mais
  forward non implemente).
- 24/70 : OPEN (instrumentation TTFT/prefill/decode, parametre ctx).
- 31/38 : OPEN (boucle de pression non branchee, statut thermique).
- 33 : OPEN (type_spec annonce plus de types que dequantize n'implemente).
- 34/56/58/59/60/61/67/71/72 : OPEN (validations preflight, bornes GGUF,
  shared_ff/attention dims, PLE multi-couches, HTTP, compteurs, pression).
- 37 : OPEN (fixture tuile asymetrique non uniforme a ajouter).
- 41/42/43/44/45/55/62/63/65/66/68/69 :
  - 45/69 : l'indexeur QSA > 2051 est valide on-device (`qsa_long_probe`,
    QSA_LONG_OK) ; le decodage stream UTF-8 incremental reste OPEN.
  - 41 /health, 42-44 tokenizer, 55 finish_reason, 62 auth, 63 JSON,
    65 cap contexte, 66 identite modele, 68 politique NaN/Inf : OPEN.

## Mesures de reference (inchangees par cette passe)

- 29 tests Rust OK (etait 27 : +qsa_long_context_above_2051_sparse_selection,
  +cache zero/all-pinned).
- NPU expert FFN : 4,08 ms/iter (mesure interne) / 4,93 ms avec copie ;
  matmul HVX 256^3 : ~3,05 ms.
- Forward Qwen4 1 token avec NPU (experts) : 4 997 ms, top-5 identique CPU.

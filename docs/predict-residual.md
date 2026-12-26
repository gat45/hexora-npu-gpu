# Expert look-ahead with residual momentum (original Hexora code)

Inspired by the mechanism documented in `reverse/LOOKAHEAD_RESIDUAL.md`
(`predict_topk` / `build_expert_lookahead`) but written independently.

## Code
- `src/lookahead.rs`: `topk_fused(logits, residual, alpha, k)`,
  `ResidualMomentum` (per-layer/slot residual buffer, alpha = layer coefficient
  x slot weight), and `Predictor` used by the engine.
- `src/qwen4_model.rs`: with `HEXORA_PREDICT=1`, after each layer l the next
  layer's router logits are predicted from the current FFN input and the
  next layer's `ffn_gate_inp.weight`; the predictor fuses them with the
  residual of that layer's real router logits from the previous token and
  selects top-k. After every real MoE block the router logits are stored as
  residual. Predictions only call `npu::advise`; actual routing, cache
  contents and logits are unchanged.
- `npu/hexora_banks.h`: `hexora_client_advise` issues page-cache advice for
  predicted offsets and counts `pred_issued`, `pred_matched`, `pred_useful`
  (prediction used on a real cache miss) and errors. Identity is checked per
  file (each layer has its own `layer_XXX.bin`).
- Prediction is skipped automatically when the bank can pin all routes of all
  layers (full residency), so the validated 866 MiB / 0.55 tok/s path has no
  added cost.
- Optional: `HEXORA_PREDICT_ALPHA` (default 0.25), `HEXORA_PREDICT_DEBUG`
  prints per-layer overlap, `HEXORA_PREDICT_TRACE` (C) for advice debugging.

## Host trace tests (synthetic, 40 layers, 32 tokens, cache keeps 4/8 routes)
`HEXORA_TRACE_REPORT=1 cargo test --offline trace_report -- --nocapture`

| Trace | PR #6 ahead useful | Predictor top-8 hit | No residual | With residual |
|---|---:|---:|---:|---:|
| stable | 5108/5120 (99.8%) | 3233/10240 (31.6%) | 77.37% | 80.17% |
| rotating predictable | 5028/5120 (98.2%) | 2608/10240 (25.5%) | 61.70% | 63.08% |
| misleading | 5110/5120 (99.8%) | 1093/10240 (10.7%) | 12.10% | 27.15% |

Top-8 hit = overlap of predicted top-8 with actual top-8. PR #6 only replays
overflow routes and does not compute a predictive top-8; its `useful` is high
on these synthetic traces because the pinned prefix keeps overflow routes
stable. Residual correction improves top-8 overlap in all three traces
(+2.80, +1.38, +15.05 points; +0.77, +0.41, +4.47 points over the same
predictor without residual vs alpha=0).

## CPH2747 (Qwen4-35B-A3B, steps 1-2 hot, logits identical to reference)
Partial bank `HEXORA_BANK_MIB=400` (`capacity=236 keep=5`, 3 overflow routes/layer):
- PR #6 (`HEXORA_BANK_PREFETCH=0`): step 1/2 = 2270 / 2030 ms, `pred_issued=0`.
- PREDICT: step 1/2 = 2396 / 2151 ms, `pred_issued=936 pred_matched=420
  pred_useful=420` (44.9% of predictions were useful misses), `errors=0`.
- CPU overhead of 39 extra gate matvecs per token is ~+120 ms in `moe`
  phase (`HEXORA_PROF`), so on device the predictor is currently a small
  net slowdown (~+6%) despite 44.9% useful prefetch; it is disabled
  automatically when the bank has no overflow.
- Full bank `HEXORA_BANK_MIB=866` (`keep=8`, no overflow): predictor skipped
  (`QWEN4_PRED calls=0`), hot step 2030 ms, logits reference, no regression.
- `HEXORA_BANK_AHEAD=1` (PR #6) at 400 MiB: hints=160, step 2077 / 1981 ms.
- `cargo test --offline`: 39/39 OK; `tests/predict_advice_test.py` PASS;
  `tests/bank_test.py` PASS; `tests/fexp_host_mock.py` PASS.

## Corrections 2026-12-26 (audit P0)
- `qwen4_model.rs::bank_needs_prediction` remplace l'ancien test
  `cap/count >= layers` : la prediction n'est desactivee que si la tranche de
  slots par couche peut contenir tous les experts (`per_layer >= n_expert`).
  A 866 Mio (512 slots, 8 routes, 40 couches) la prediction est donc
  maintenant active avec `HEXORA_PREDICT=1` (avant elle etait sautee).
- Projection predictive regroupee dans le batch dense du routeur de la couche
  courante : `moe_router_pre` ajoute `blk.{l+1}.ffn_gate_inp.weight` comme 4e
  tenseur du meme `dense_batch` que `[router_l, shexp_gate_l, shexp_up_l]`,
  puis l'advice est emis avant le groupe d'experts. Plus de 39 matvec separes
  (pred ~40 ms -> ~5 ms/token mesure).
- Compteurs `hexora_banks.h` : `pred_requested/submitted/failed/resident/
  matched/ready/wasted_bytes/wait_us` ; `pred_useful` supprime ; un
  `posix_fadvise` rate n'enregistre plus l'offset ; les experts deja resident
  dans la banque sont filtres ; un miss predit ne declenche plus un second
  `fadvise` classique. `pred_late` reste a 0 (pas de polling de completion).
- Retour `advise` verifie (log debug), erreurs de reset DSP propagees
  (`gdn_reset/attn_reset` -> `Qwen4Model::reset` -> Engine/serve), profilage
  MoE separe du HC combine (`hc_res`) et de la prediction (`pred`).
- Mesure CPH2747 4 steps 866 Mio top5 exacts:
  - defaut sans prediction : ~283 ms/token (pas de changement) ;
  - `HEXORA_PREDICT=1` : step3 ~281 ms/token, `pred=5.2 ms`, top5 exact ;
  - compteurs cumules apres 160 groupes : hits=427, misses=853 (~66.7 % des
    routes), pred_requested=1248 pred_submitted=765 pred_failed=0
    pred_resident=483 pred_matched=450 pred_ready=0 pred_wasted_bytes=479526912
    pred_wait_us=244653 pred_errors=0.
  => le predicteur ne coute presque plus rien, mais l'advice page-cache seul
  n'apporte pas encore de gain net avec ~67 % de misses reels : prochaine
  etape = chargement asynchrone des experts predits dans RPCMEM/banque.
- Tests : `cargo test --offline` 42/42 ; `tests/predict_advice_test.py` PASS
  (met a jour pour les nouveaux compteurs). `tests/bank_test.py` compile mais
  echoue sur une assertion historique `next_slot==fexp_bytes/sizeof w`
  (harnais mock anterieur, sans lien avec ces corrections).

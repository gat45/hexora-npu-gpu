# Prefill, expert streaming and cross-engine review

Base 94e8f5d. Experimental paths are opt-in. The original source tree uses
root-level Rust files, so the manifest now points there. Build the client and
DSP skeleton together for opcode 12. Keep the existing GGUF and expert files
read-only. Use fresh output directories for every comparison.

## Run matrix

Use identical greedy prompts, weights, power settings and context. Evaluate
one change per run with the existing Qwen4 CLI. Start with a reference using
HEXORA_DSPQUEUE=1 HEXORA_NPU=1 HEXORA_NPU_DENSE=1 HEXORA_DENSE_BATCH=1
HEXORA_DMA=1 HEXORA_BANK_MIB=866. Repeat at 400 MiB. Keep sensitive
projections and all approximation flags identical. Require NPU execution.

| Variable | Effect |
|---|---|
| HEXORA_PREFILL_BATCH=8 | Layer-major microbatches, clamped to 1..32. CPU computes router, shared gate and shared up with a multi-row weight traversal. Multiple PLE layers force width one. |
| HEXORA_PREFILL_DSP=1 | Combine the three projections across multiple tokens in one queue request per layer and chunk. Preserves single-row kernels and DMA. No HMX GEMM claim. Failed dispatch increments batch errors and uses the existing path. |
| HEXORA_MOE_FRAGMENT=3 | Reserve all real routes once, then dispatch 3+3+2 for top-8. Shared down runs separately. Extra dispatches may cost more than they save. No overlap between fragments yet. |
| HEXORA_PREDICT=1 | Next-layer gate projection. Enabled for changing working sets even when one top-k per layer fits. |
| HEXORA_RESIDUAL_BETA=0.75 | With PREDICT, smooth actual minus predicted logits, consuming each raw prediction once. |
| HEXORA_TRANSITIONS=1 | Takes precedence over PREDICT. Learn transitions keyed by destination layer and previous expert. Avoid extra gate projections. Cold start on reset. |
| HEXORA_ASYNC=1 | With either predictor, one background reader stages at most 64 MiB privately. Ready data is copied into real slots on demand. Late reads fall back to synchronous pread. A busy reader declines new jobs. |

Multi-row prefill skips speculative lookahead. Neither predictor changes
routing. The next prediction is submitted after the current group consumes
its staging job. The worker never writes a DSP mapping. The staging limit is
additional to the bank budget. A slow reader can duplicate demand I/O.

For profiles enable HEXORA_PROF=1 HEXORA_FEXP_PROFILE=1 and optionally
HEXORA_EXPERT_TRACE with a new CSV. HX_CHUNK is aggregated over input rows.
HX_ASYNC unconsumed_bytes includes pending rows. Only a drained snapshot can
be interpreted as unused completed bytes. These count host reads, not physical
UFS traffic. pred_useful counts completed copies, not estimated time saved.
QWEN4_BANK groups counts logical groups. HX_FRAGMENT shows dispatch fanout.

Run paired --logits-dir captures separately from timing. Use
`python tools/compare_decode.py ref.log trial.log --require-npu --baseline-logits ref-dir --candidate-logits trial-dir`.
Repeat without dumps and without profiling for timing. Compare at least 64
generated tokens, alternating order. Reject any changed logits, fallback,
incomplete profile or execution error. Verify HX_PREFILL_DSP, HX_ASYNC and
HX_FRAGMENT in the instrumented run before interpreting any timing.

## Host results

45 Rust tests passed. The separate release benchmark ran with
`cargo test --release --offline --lib bench_prefill -- --ignored --nocapture`.
Six Python harnesses passed including the fault-injected mapping lifecycle,
packet widths 2..32 with a stub kernel, async stale-file rejection, 3+3+2
fragment order and oracle rejection cases. The profiler emitted 81 chunks
on the synthetic parity test. Widths 1, 2, 3, 8, 16 and 32 agreed bitwise on
final logits, recurrent and convolution states, and next-token logits.
This two-layer SSM fixture does not exercise attention, PLE or real hardware.

Three consecutive CPU runs, 64 input tokens, 21 alternating pairs after warmup.
Decode uses the same serial path in both arms and serves as a noise control.

| Run | Serial prefill tok/s | Batch 8 tok/s | Change | Decode control change |
|---|---:|---:|---:|---:|
| 1 | 3769.91 | 3459.93 | -8.22% | -8.20% |
| 2 | 3956.08 | 4148.82 | +4.87% | +6.75% |
| 3 | 4008.08 | 4377.06 | +9.21% | -3.75% |

Earlier exploratory runs yielded +18.99% and +11.96%. No reliable speedup
established. No CPH2747, Qualcomm SDK or full Qwen4 weights were available.
No hardware accuracy or throughput claim. DSP QSA beyond dense contexts,
full-layer fusion, native HMX GEMM and concurrent model isolation remain open.

## Cross-engine findings

- [Hexora grouped Belady](https://github.com/gat45/hexora/blob/f06ca27f/hexora/oracle.py).
  Replayed [316 top-2 accesses](https://github.com/gat45/hexora/blob/f06ca27f/profiler/qwen4/top2.csv)
  with `python tools/group_oracle.py top2.csv --k 2 --slots 2 3 4 --per-layer`.
  LRU/Belady misses were 221/221, 87/80, 8/8. At three slots per
  layer the theoretical saving is 7/87 (8.05%). This is a fixed partition,
  not a model of shared overflow. Future knowledge stays offline.
- [ToRc causal transitions](https://github.com/gat45/ToRc-Android/blob/63add9cd/model/src/runtime/ecache_own.rs).
  Motivated the optional layer-aware predictor. Compare CPU cost, ready
  bytes and duplicate reads with projection-based prediction.
- [Inkling trace workflow](https://github.com/gat45/inkling-2-mini/blob/116b85ca/tools/inkling-profiler/README.md).
  Next experiment: learn pinned experts on a disjoint calibration prompt and
  evaluate on unseen prompts with the same memory budget.
- [Inkling VTCM and HMX](https://github.com/gat45/inkling-2-mini/blob/d3a2f143/reports/VTCM_MICROBENCH_20261207.md).
  Recalibrate separately for prefill and decode. Its measurements concern
  Qwen3.5-0.8B, so they cannot predict Qwen4-35B performance.
- [Nexus phase counters](https://github.com/gat45/nexus-hexora/blob/3237e99d/app/src/main/java/com/nexus/assistant/TorcMetrics.kt).
  Extend deployment checks with phase-level actual DSP work and bytes.
- [ToRc unsupported async handling](https://github.com/gat45/ToRc-Android/blob/692cbd7f/android/v81/host.c).
  Remember unsupported FastRPC modes per session separately from storage I/O.

These are differentiators to test against MobiInfer. Available traces do
not establish that proprietary implementations lack equivalent mechanisms.

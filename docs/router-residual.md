# Advisory next-router experiment

Baseline PR 6 fea64a61f38b330bf19fb2806c3ae25c6e8d98c1. Disabled by default.
Only the next F32 router is projected on the current MoE input. Before ranking,
add half the previous position's actual minus raw score for each target expert.
Weight 0.5 is experimental. At position zero discard all corrections.
No prediction at the last layer for the next token. No change to weights,
sampling, logits, accumulation order, immutable mappings or the DSP ABI.
At most two nonresident candidates get POSIX_FADV_WILLNEED. This is a hint,
not a completed read. A pause suppresses hints, not the extra projection.

Evidence for the concept, not for the coefficient or active runtime settings:
https://github.com/gat45/rvs-snap/blob/3f8e0b0129ecc29c268b76290d5f1bfb233ba2b1/reverse/disasm/arm64/libllama.asm.gz
Git blob b4ecf8f83a2f8c08c83aa8724c517d12afbd2a78. ARM64 build_expert_lookahead
0x200278, top-k 0x200fd0, observe_cur_logits 0x2dc804, predict_topk 0x2dc8b8,
fused score 0x2e41b8, precision filtering 0x2db348 and arm 0x2dc640.

## Reproduce

Run python3 tests/router_test.py. For an isolated baseline run the same test
in a fresh copy of the PR 6 tree. It detects the absence of the forecast header.
Synthetic 64x8 probe, 12 positions x 40 layers x 8 routes, reduced real files,
mock FastRPC, UBSan. No model or storage throughput estimate.
Seven alternating runs measured median host process CPU time per trace.

| Trace | PR6 matched/hints | Residual matched/hints | PR6 ms | Residual ms |
| --- | --- | --- | --- | --- |
| Stable | 880/882 | 897/936 | 5.27 | 6.80 |
| Rotating, predictable | 0/242 | 897/936 | 9.21 | 10.05 |
| Misleading | 0/242 | 0/312 | 8.06 | 9.28 |

The first two traces deliberately add a fixed bias. Raw top-8 overlap
3276/3744, corrected 3705/3744. Misleading trace 0 for both. The oracle checks
122880 synthetic output elements per trace and policy. Demand reads unchanged.
The synthetic projection is much smaller than a 256x2048 production router.

## Device gate

Build both client and runner per dense-validation.md separately for each tree.
Use identical model, prompt, context, warmup and expert files. Set HEXORA_NPU=1,
HEXORA_BANK_MIB=433, HEXORA_FEXP_SLOTS=0, HEXORA_BANK_PREFETCH=1,
HEXORA_SENSITIVE_CPU=1 and --require-npu --chat --temperature 0 --max-new 128.
PR 6 uses HEXORA_BANK_AHEAD=1. Candidate uses HEXORA_BANK_AHEAD=0 and
HEXORA_ROUTER_AHEAD=1. For phase costs set HEXORA_PROF=1 and
HEXORA_FEXP_PROFILE=1, capture stderr and stdout. HX_PREDICT is included
in the MoE duration. Check HX_FORECAST and HEXORA_BANK counters.
Run each with --logits-dir pointing at separate new directories. Compare:

    python3 tools/compare_decode.py old.log new.log --require-npu --require-forecast --baseline-logits old_fp --candidate-logits new_fp

Repeat at >2051 context positions. For timing remove all profiling, traces,
dumps and checks except --require-npu. Alternate runs with identical settings.

    python3 tools/compare_decode.py old_time.log new_time.log --require-npu --require-forecast

Reject changes if logits differ or the median sustained device throughput drops.

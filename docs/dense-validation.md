# Dense projections on v81 (experimental)

Build both sides from the same IDL with HEXAGON_SDK, HEXAGON_TOOLS, QAIC and ANDROID_CC
set, using sh npu/build_banks_v81.sh NEW_OUTPUT. Keep all old binaries and models.
The DMA path requires a 32-bit DSP and 2 MiB contiguous VTCM per active group.
Only immutable registered dense tiles qualify. No expert slot is used as a DMA source.
The two banks alternate, with at most one outstanding copy. Target compilation,
coherency, DMA errors and actual overlap still require hardware validation.

Use HEXORA_NPU=1 HEXORA_SENSITIVE_CPU=1 on both sides. Hold GGUF, expert files,
bank settings, prompt, context, greedy sampling and thread count constant.
Compare serial, HEXORA_DENSE_BATCH=1, then add HEXORA_DMA=1.
Use qwen4_run with --require-npu --chat --prompt "The capital of France is"
--max-new 128 and a sufficient --ctx. Capture stdout and stderr together.
Use a fresh log and a new --logits-dir per precision run. Enable
HEXORA_BATCH_CHECK=1 for candidate serial checks. Run CPU-only separately
without --require-npu to evaluate absolute fidelity.

    python3 tools/compare_decode.py serial.log batch.log --require-npu --baseline-logits serial_fp --candidate-logits batch_fp

Repeat with long prompts beyond 2051 positions. An early EOS under 64 output
tokens cannot certify a 64-token test. In a separate diagnostic run set
HEXORA_PROF=1 for phase and per-projection times. HEXORA_NPU_DENSE_CHECK=1
with HEXORA_SENSITIVE_CPU=0 and batching off prints CPU errors per matrix and
substitutes CPU on differences. This diagnostic intentionally fails strict parity.
For timing remove all checks, dumps, profiling and traces. Alternate configurations
and run the comparator without dump arguments. Fingerprints only screen timing runs.
Use only the new runner format. Preserve logs, including failed comparisons.

Host experiments use synthetic inputs only. The scheduler test substitutes the
DMA and arithmetic backends. The centered Q4_K calculation in q8_isolation is
an experiment and is never selected by the runtime.

    cc -O3 -Wall -Wextra -Werror -I npu tests/prepare_bench.c -lm -o /tmp/prep && /tmp/prep

This isolates repeated Q8 preparation on the CPU, excluding matvec and FastRPC.

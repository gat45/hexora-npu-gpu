# Adaptive Q4_0 and Inkling instrumentation (experimental)

Initial base: 8aee541a2df8a335c2aca32b5289543373fa61f9.
Synchronized with upstream 938adbb4bc9721b72bf11eb00de6c2285cd76d58, preserving its newly uploaded NPU pipeline.
No saved builds, history, model weights, or existing NPU generated files changed.

## Integration
The Rust CPU/fallback routed-expert gate/up/down path calls three native candidates:
repack (16 bytes), direct (nibbles), hybrid (tile-wise plane unpack + vectorisable across rows).
The existing Rust reference stays intact. The tile is 576 bytes, no quantization
change and no additional weight copy in the caller. FP32 order stays j then j+16,
one FP16 scale per block, sequential block accumulation, contraction disabled.
No shared-expert, non-Q4, attention or router math changed.

The selector is per (cols, rows, requested mode) in the process: reference warmup,
three median timings, bitwise rejection, minimum 5% time improvement vs Rust in
auto mode. An explicit forced candidate must still match the reference.
The first call returns the Rust result. Non-finite native results fall back.
By default EVERY later call also checks the reference bitwise and permanently
falls back for that shape after a discrepancy; this strict commissioning mode
is deliberately slower. Only after full-model equivalence testing, set
HEXORA_Q4_VERIFY=0 to time the selected path without the redundant reference.
No device-wide or persistent tuning cache is written.

- HEXORA_Q4_MODE=legacy: bypass native path (original Rust)
- HEXORA_Q4_MODE=auto (default): calibrate and choose
- HEXORA_Q4_MODE=repack/direct/hybrid: force a candidate, still accuracy-gated
- HEXORA_Q4_VERIFY=1 (default): bitwise compare each call
- HEXORA_Q4_VERIFY=0: performance mode, opt-in after model validation
- HEXORA_Q4_PROFILE=1: selection, shape, reference and selected median ns
- HEXORA_EXPERT_TRACE=/new/path/trace.csv: append ordered planned routes
  (layer, expert); use a new file, single process, no trace during timed tests.

Run on a supported Unix host with Rust >=1.82 and C compiler/ar:
    cargo test --offline --all-targets
    cargo test --offline --no-default-features --lib
    cargo build --offline --release
The native C build is enabled by default; --no-default-features uses Rust
only. Cross compilation requires target CC and AR (CC_aarch64_linux_android,
AR_aarch64_linux_android for Android). MSVC native C build is not supported.
Use release, identical model/context/thread count, adversarial and real prompts,
fixed decode and token/logit checks, after warmup. Compare with legacy (strict)
and each native mode, then auto (verification off only after validation).

## Actual host C measurements (2026-12-26)
AMD EPYC 9V74, GCC 14.2, -O3, -fno-fast-math, -ffp-contract=off.
Seven interleaved timing samples, median. Native repack baseline, NOT Rust,
NOT DSP, NOT end-to-end inference. See q4-host-bench.csv.
158720 bitwise comparisons (direct and hybrid against C repack), zero mismatches;
signed zeros, subnormal and normal FP16 scales, negative and max finite.
Invalid dimensions/mode/truncated buffer rejected. UBSan run also passed.
The Rust test against row_dot is included but compiler was unavailable locally.
Rows/cols follow the C API (cols first). Rate gain = old/new-1;
latency reduction = 1-new/old.

| cols x rows | repack ns | direct ns | hybrid ns | selected | rate gain |
|---|---:|---:|---:|---|---:|
|32 x 32|881.1|874.6|655.8|hybrid|34.350%|
|64 x 64|4958.9|3438.4|4126.6|direct|44.223%|
|2048 x 512|1440217.9|1724660.6|1368857.9|repack|0% (5% margin)|
|512 x 2048|1690500.3|1735164.5|1582503.2|hybrid|6.824%|

Run the reproducible host benchmark:
    cc -O3 -std=c11 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off npu/q4_adaptive.c tests/q4_adaptive_bench.c -o /tmp/hexora-q4-bench
    /tmp/hexora-q4-bench

## Inkling
Replay the user's genuine simulator, not a duplicated or fabricated implementation:
https://github.com/gat45/inkling-2-mini/blob/a2b6540100118a0acf624329b2bd124c724cae77/tools/inkling-profiler/inkling_expert_cache.py

    python tools/inkling_q4_trace.py --inkling /path/to/inkling-2-mini --trace /new/path/trace.csv --layers 40 --expert-bytes 1769472 --slots 256 512

Set actual physical bytes per expert (including padding if applicable) and layer
count. For 2048x512 Q4_0 gate/up/down tiles without padding it is 1769472 bytes.
Simulator replays LRU, LFU and per-layer policies, counts demand misses and
logical traffic; not actual UFS or FastRPC counters. No live cache policy changed.
Smoke test with 3 synthetic identical tokens (40 layers x 8 experts): 256 slots
0/960 hits; 512 slots 640/960 hits (66.67%, traffic -66.67% for this hypothetical
trace only; 0% gain asserted on real model). Use the actual trace to decide.

## HVX limitations and attribution
The hybrid C path includes a conditional 128-byte compiler-vector variant; it
has NOT been compiled or run with Qualcomm SDK. The newly uploaded upstream
contains dense_ffn, rpcmem, 640-byte padded Q4 tiles, and an existing multi-worker
HVX implementation with Q8 activation quantization. It is preserved byte for byte.
The strict FP32 CPU candidates are NOT numerically equivalent by construction to
that Q8-activation algorithm; no dispatch between them is enabled in the DSP.
There is no new FastRPC method or skeleton ABI change, no assertion of real HVX
performance. The native selector is used on the CPU path or NPU error fallback.
Experimental object build (new output directory only):
    HEXAGON_CC=/path/to/hexagon-clang sh npu/build_q4_v81.sh /tmp/new-hexora-v81-q4
Requires the Qualcomm SDK/toolchain. Inspect disassembly and verify on Snapdragon
before attaching to dense_ffn; compare against the existing Q8 activation pipeline
separately and do not assume that host FP32 results predict DSP throughput. A vector expression alone does not establish HVX
FP32 speed, concurrency, or VTCM/DMA behavior.

Tile compatibility mapping credits MobiInfer's unpack_tile_row_4bit:
https://github.com/IPADS-SAI/Mobiinfer-Android/blob/974cd7620e7a67b546a79d72af76a9060b1bfe13/ggml/src/ggml-hexagon/htp-repack.cpp#L41-L50
This change does not certify the provenance or license of the whole repository.

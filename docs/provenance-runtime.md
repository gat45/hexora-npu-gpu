# Provenance and runtime corrections, 2026-12-26

Audit base: Hexora main 938adbb4bc9721b72bf11eb00de6c2285cd76d58.
Integration also retains prior adaptive Q4 branch 396fa792bf23959a23db31b58ad3b61ac93d815b.
No history rewritten, generated QAIC sources and all npu/build files unchanged.
This is a technical comparison, not a clean-room or legal certification.

## Evidence and corrective action

- A1, CPU Q4 tile decode: two instances in experts.rs (base lines 60-67, 121-127)
  implement the same named nibble extraction as MobiInfer htp-repack.cpp:41-50.
  New CPU reference reads weight by column directly (same GGML j, j+16 accumulation);
  export writes nibble weights into the required GGML storage individually.
  Original source and history retained as evidence, attribution not removed.
  https://github.com/gat45/hexora-npu-gpu/blob/938adbb4bc9721b72bf11eb00de6c2285cd76d58/experts.rs#L58-L71
  https://github.com/IPADS-SAI/Mobiinfer-Android/blob/974cd7620e7a67b546a79d72af76a9060b1bfe13/ggml/src/ggml-hexagon/htp-repack.cpp#L41-L50
- A2, DSP helper: base hexora_npu_impl.c:192-199 and MobiInfer
  hvx-mm-kernels-tiled.h:604-611 have identical intrinsic dataflow, and first
  29 lexical tokens match. The variable renamings do not constitute a distinct
  implementation. Replaced with lane-index-defined compiler shuffle, not the
  same sequence of HVX unpack/interleave operations. All callers changed.
  https://github.com/gat45/hexora-npu-gpu/blob/938adbb4bc9721b72bf11eb00de6c2285cd76d58/npu/hexora_npu_impl.c#L192-L199
  https://github.com/IPADS-SAI/Mobiinfer-Android/blob/974cd7620e7a67b546a79d72af76a9060b1bfe13/ggml/src/ggml-hexagon/htp/hvx-mm-kernels-tiled.h#L604-L611
- Matching imports, HVX zero accumulators, HAP mapping fields, standard
  quantization math, GGUF names and QAIC generated code are not sufficient
  evidence of copying. Do not rewrite these purely for similarity.
- The DSP Q8/vrmpy strategy and tile interoperability are acknowledged
  inspiration. Root upstream license is Apache-2.0 at the audited revision:
  https://github.com/IPADS-SAI/Mobiinfer-Android/blob/974cd7620e7a67b546a79d72af76a9060b1bfe13/LICENSE
  Do not remove upstream notices or assume all dependency-specific licensing
  is covered by this review. Hexora has no LICENSE at the base inspected.
  No license chosen on behalf of the owner.

## Latest comparisons

56 fetched files: 42 Hexora text files and 14 selected MobiInfer files
(including license; see scan). Exact token matching of C/C++ and Rust files
against 13 MobiInfer relevant sources, excluding comments and whitespace,
minimum 18 tokens: one strong DSP helper correspondence plus generic snippets
(imports, mapping fields, zero accumulators, pthread/QuRT setup, FD check).
The earlier explicit Rust adaptation is independently confirmed by the
semantic mapping. This is not exhaustive proof of absence of other borrowing.
The previous line-level audit covered base 8aee541, not the newer DSP additions.

## Runtime corrections (separate from provenance)
- Worker barrier counts ALL awakened workers, not just active workers: inactive
  workers also acknowledge the generation. Failure from a worker is propagated.
- Four-tile stores require 128 valid rows; tail handled separately.
- Dense mapped weight range checked against rows, columns, tile stride and
  mapped length before computation. FFN stage failure returns AEE_EFAILED.
- Raw tile scale load reads 64 bytes rather than 128 beyond last 576-byte tile.
- FFN shape/length checked before Rust FFI; nonfinite results rejected.
- Error on expert file read retains mapping state consistently; validates bytes
  against expected geometry. Disabled file-cache hits deliberately not enabled:
  non-shared mapping coherency needs device validation.
- HEXORA_NPU_DENSE_CHECK=1 returns CPU reference on any bit mismatch (previously
  only logged). HEXORA_NPU_EXPERT_CHECK=1 does the same for routed experts.
  The approximate Q8 fast path remains opt-in via HEXORA_NPU=1; check mode
  may be slow. Prior adaptive FP32 selector retained for CPU fallback.
- Server advertises its text-only tool protocol at /health; exact API-key
  matching instead of substring/case-folding. Native tools NOT implemented.

## Test evidence and limits
Compile host lane contract test with GCC:
    cc -O3 -std=c11 -Wall -Wextra -Werror tests/provenance_layout_test.c -o /tmp/hx-layout
    /tmp/hx-layout
10,948,608 byte comparisons against per-weight indexing: zero differences.
UBSan passed. Shape/stride and partial-tile bounds checks passed.
This does NOT prove codegen on Qualcomm: compile the new skeleton in a separate
directory and compare actual device lane dumps, Q8 outputs and logits to existing
binaries. No claim of gain on device; the new shuffle can be compiled less
efficiently by the SDK. No Rust compiler/device in this environment.
Previously measured native FP32 microbenchmarks still refer to that earlier
implementation, not to this DSP transformation.

## Nexus and Inkling cross-check
Nexus: 88518e89536132e28bd30ae7ea6bf766560dfb60
https://github.com/gat45/nexus-hexora/blob/88518e89536132e28bd30ae7ea6bf766560dfb60/app/src/main/java/com/nexus/assistant/OpenAiCompatibleEngine.kt
https://github.com/gat45/nexus-hexora/blob/88518e89536132e28bd30ae7ea6bf766560dfb60/docs/STATUS-0.1.10.md
Nexus is Kotlin application/orchestration (MediaPipe, API client), not a copy
of Hexora's Rust/DSP runtime. Direct API client sends native tools but Hexora
server parses content strings and generates text, ignores tools; server default
16 tokens and Nexus 120s network read timeout can truncate or fail slow replies.
The text tool protocol is already implemented in Nexus InferenceEngine.kt.
A companion change in Nexus can negotiate Hexora's explicit health capability.
No benchmark of either Nexus runtime or physical device was available.

Inkling-2-mini cache simulator integration from prior adaptive branch:
https://github.com/gat45/inkling-2-mini/blob/a2b6540100118a0acf624329b2bd124c724cae77/tools/inkling-profiler/inkling_expert_cache.py
Replay is instrumentation, not a borrowed DSP kernel; preserve attribution.
The simulator does not prove a real cache hit rate or tokens/s.

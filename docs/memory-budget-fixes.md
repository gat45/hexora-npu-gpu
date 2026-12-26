# NPU memory budget, close/reopen cycle, DMA/VTCM and predictor cost (2026-12-26)

## Unified DSP map budget (issue #8 P1)
Before: host allowed 2 048 dense handles + 512 expert slots while the DSP
table was 1 024 shared slots, so dense registrations could starve expert
banks or fail with `ENOMEMORY` and fall back to CPU.

Now: one budget of 1 024 DSP slots split explicitly in `npu/hexora_dense_impl.c`
and mirrored in `npu/hexora_npu_client.c`:
- dense tensors: `[0, 512)` (`HEX_DENSE_MAX = 512`)
- expert banks + compact staging: `[512, 1024)` (`HEX_FEXP_POOL = 511`, +1 staging)

The Qwen4-35B-A3B model registers 485 dense tensors (measured CPH2747), leaving
27 free dense slots; 866 MiB banks use 511 slots (capacity 511, keep=8) and fit
with the staging slot exactly. No dense-map or expert-map failure on device.

## Close/reopen cycle and stale NPU ids
- Rust `npu.rs`: `shutdown()` now holds the NPU mutex; `hexora_client_close()`
  returns failure if a DSP or host unmap fails, and the session is then kept
  open for retry instead of closing with a live mapping.
- `OPENED` + `EPOCH` (Rust) and `dense_release_all` + `fexp_release_all` (C):
  a clean close releases every dense and expert rpcmem mapping, clears the host
  tables, increments the epoch; the next call reopens through `ensure_open()`.
- `WeightStore` caches dense handles with the epoch and releases them in
  `Drop`; handles from a previous epoch are never reused after reopen.
- PR #9 fixes ported: dense register validation of source length and
  overflow, failed DSP/host unmap quarantine (`used=2`) with delayed cleanup,
  release of all dense handles on close, concurrent double-registration locked
  with a single `or_insert` path.

## DMA/VTCM status and leaks
- `hexora_dense_batch.h::hx_wait` now checks the `dmwait` status register
  (must be 0) as well as the descriptor done bit; any error fails the batch
  and falls back through the normal counted path.
- `hx_open`/`hx_close` release the VTCM lease on every path; `hx_stream` waits
  an outstanding transfer before returning on kernel failure.
- Verified on CPH2747: `QWEN4_DENSE batches=160 dma=160 errors=0`, logits
  identical to the reference.

## Predictor suspended cost
- With `HEXORA_PREDICT=1` the predictor is not constructed at all when the
  bank has no overflow (full residency), so the 866 MiB validated path pays
  zero projection cost (`QWEN4_PRED calls=0`).
- When disabled (`HEXORA_PREDICT=0`), no gate matvec and no advice call occurs.

## Reverse comparison
MobiInfer 0.5.12 reverse (`reverse/MOBIINFER_0.5.12_MASTER_REVERSE.md`,
`HTP_WIRE_PROTOCOL.md`) uses chunk paging/slab banks with a decode window and
lookahead prefetch inside a negotiated HTP mmap budget, plus ABI-8 opbatch and
dspqueue. Hexora still uses a static 1 024-slot table and one FastRPC call per
layer; the union budget removes the host/DSP mismatch but does not implement
chunk paging or opbatch.

## Tests
`cargo test --offline` 39/39, `tests/dense_lifetime.py`,
`tests/reverse_mcp_test.py`, `tests/predict_advice_test.py`,
`tests/bank_test.py`, `tests/fexp_host_mock.py`, `tests/dense_pipeline.c` PASS.

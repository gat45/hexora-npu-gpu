# Audit issue #8 follow-up (P0/P1/P2)

## GGUF parser (`src/gguf.rs`)
- `TensorInfo::checked_elements` uses checked multiplication; `Gguf::open`
  rejects any tensor whose dimensions or element count overflow `u64`/`usize`.
- Header counts (`tensor_count`, `kv_count`) and array counts are bounded and
  converted with explicit limits (`MAX_GGUF_ITEMS`, `MAX_GGUF_ARRAY_ELEMS`).
- Single strings capped at 16 MiB (`MAX_GGUF_STRING_BYTES`).
- A global metadata byte budget (`MAX_GGUF_METADATA_BYTES = 256 MiB`) is
  charged for every string and array element, including nested arrays.
- `data_offset` alignment uses checked arithmetic.
- Tests: dimension overflow, oversized string, oversized array and budget
  rejection.

## HTTP server (`src/bin/qwen4_serve.rs`)
- Header limit 64 KiB, body limit 8 MiB, checked `header_end + content_len`.
- Incomplete headers/body and invalid Content-Length return HTTP 400 instead
  of being silently accepted; oversized requests return 413/431.
- Read/write timeouts (15 s) and one thread per connection; the model is
  shared through `Arc<Mutex<Qwen4Model>>`, so a slow client cannot block other
  requests while reading its body.
- Per-response NPU statistics use one `npu::snapshot()` delta instead of
  separate incoherent counter reads.

## NPU runtime (`src/npu.rs`, `src/qwen4_model.rs`)
- Unified `env_flag` parser (`1/true/yes/on`, `0/false/no/off`) for
  `HEXORA_NPU`, `HEXORA_NPU_DENSE`, and other boolean flags.
- `NpuStats` snapshot/delta + `reset_stats()`; `qwen4_run` resets at start and
  `qwen4_serve` reports per-request deltas.
- Dynamic library cycle: the client library is loaded once per process
  (function pointers are process-lifetime); sessions are closed and reopened
  cleanly with `OPENED`/`EPOCH`, dense handle cache invalidation and
  `WeightStore::Drop`; no repeated `dlopen` leak.

## Tests
- `cargo test --offline`: 40/40.
- `cargo run --offline --bin selftest`: `MOTEUR_SELFTEST_OK checks=7`
  (graph cache invalidation on budget, max_ops, op kind and output bytes).
- Host C/Python tests: dense lifecycle, MCP confinement, predictor advice,
  banks, expert LRU, dense pipeline.

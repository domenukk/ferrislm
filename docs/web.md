# In-Browser WebAssembly & WebGPU Target (`flm-web`)

> [!IMPORTANT]
> **How to read this document.** It is a specification for the browser target plus an audit of what
> exists today. Every row in §1.2 carries a `file:line` citation you can check. Anything marked
> **[Specified]** is a design intention and is not implemented. Anything marked **[UNVERIFIED]** is a
> number this repository cannot currently substantiate and must not be quoted.
>
> Status claims are authoritative only in [TODO.md](../TODO.md). Execution classes and host tiers are
> defined in [DESIGN.md](../DESIGN.md) §1.6 and this document must not contradict them.

> [!NOTE]
> **Companion document.** The engine-internals half of this specification lives in
> [`docs/design/web_engine.md`](design/web_engine.md), split out to keep both files under the
> repository's length limit. **Section numbers are shared, not restarted**: §3 (the wasm 4 GiB
> question), §5 (async readback), §6 (layering) and §7 (per-token traffic) are in that file, and §3.6 or
> §5.3 referenced anywhere below resolves there. Each of those four sections keeps a stub here carrying
> its conclusions, so the narrative reads without switching files.

---

## 1. Scope and current state

### 1.1 What "the web target" means

Two distinct products ship from the same Flutter web build. They are not variants of one backend; they
are different machines with different failure modes.

| Mode                           | Where inference runs                                  | What `flm-web` does                                                                                                 | Status                                                                                                                                       |
| ------------------------------ | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **Mode A — thin client**       | A remote host running `flm-serve`                     | Remote HTTP/SSE/WS requests via `RemoteBackend` while OPFS stores chat/config state                                 | **Implemented** — remote HTTP/WS execution path                                                                                              |
| **Mode B — in-browser engine** | The user's GPU, via WebGPU, inside a dedicated Worker | `OpfsHandleMultiplexer`, `OpfsChatStore`, `OpfsConfigStore`, `Model` + `Engine` on `WgpuDevice`, streaming & decode | **Implemented & verified** in headless Chrome `158` (Dawn/ANGLE Vulkan on discrete `AMD Radeon Pro W6400`); see §12 and `TODO_benchmarks.md` |

The mode is chosen by a capability probe (§2), never assumed, and the chosen mode is displayed to the
user (`ExecutionPathBanner`). `DESIGN.md` §1.1 states the same two-mode policy for the app layer. Flutter
Web does not link `flm-ffi`; it communicates directly with `flm-web` inside the Dedicated Web Worker over
single-pass typed JSON RPC (`WorkerRpcRequest`).

### 1.2 Honest current-state table

Verified against the live working tree (`L180.D`, `L181.C`, `L181.D`, `L182.B`, `L185.C`) on a Linux x86_64
workstation running headless Google Chrome `158.0.8127.36` (Dawn/ANGLE Vulkan over Mesa `26.1.6` RADV on
discrete `AMD Radeon Pro W6400 (RADV NAVI24)`).

| Area                                                     | State                                 | Evidence                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| -------------------------------------------------------- | ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| HTTP `Range` download with 206-vs-200 validation         | **Implemented**                       | `crates/flm-web/src/download/mod.rs` — rejects a `200 OK` answer to a ranged request (`WebError::RangeNotSupported`), and rejects any status that is neither `200` nor `206`                                                                                                                                                                                                                                                                                                     |
| Resume + bounded quanta writes (`write_download_quanta`) | **Implemented**                       | `crates/flm-web/src/download/mod.rs` (`download_file`) + `crates/flm-web/src/storage/quanta_io.rs:164` (`OpfsHandleMultiplexer::write_download_quanta`) and `crates/flm-web/src/download/stream_wasm.rs`                                                                                                                                                                                                                                                                         |
| `OpfsHandleMultiplexer` handle budgeting & pinning       | **Implemented**                       | `crates/flm-web/src/storage/mod.rs:32,199,270`, `crates/flm-web/src/storage/lifecycle.rs`, `crates/flm-web/src/storage/budget.rs` (`open_shared_handle`, `pin_file_scoped`, `evict_lru_to_budget`, `close_model_files`, `StreamingBundleIngestor`)                                                                                                                                                                                                                               |
| `OpfsChatStore` & `OpfsConfigStore` persistence          | **Implemented**                       | `crates/flm-web/src/chat_store/` (`OpfsChatStore` schema v2 sharded layout: `chat/index.json` + per-conversation `chat/convs/<id>.json` with atomic `.tmp` staging, strict `ValidatedConversationId` path-traversal rejection, transparent one-time migration from legacy `chat/conversations_state.json`, `dispatch_shared_chat_store_request`, `flm_chat_store_dispatch_json`) and `crates/flm-web/src/config_store.rs:53` (`OpfsConfigStore` full TOML/JSON patch round-trip) |
| Single-pass `WorkerRpcRequest` JSON dispatch             | **Implemented**                       | `crates/flm-web/src/rpc.rs:50,686` (`WorkerRpcRequest`, `parse_worker_rpc_request`, `TopLevelTagNormalizer`) — single-pass typed worker RPC across `wasm_worker_entry.rs` and `worker_control.rs`                                                                                                                                                                                                                                                                                |
| Modular 4-file strict-TS Worker & shared `.wasm`         | **Implemented**                       | `app/web/flm_worker.ts`, `app/web/flm_worker_election.ts`, `app/web/flm_worker_origin_router.ts`, `app/web/flm_worker_protocol.ts` (`tsc --strict --noUncheckedIndexedAccess`, `scripts/tests/test_flm_web_worker_multitab.py`) + `app/web/index.html` `WebAssembly.Module` `MessageChannel` sharing (`0` duplicate `.wasm` fetches per worker)                                                                                                                                  |
| Chunked SHA-256 verification                             | **Implemented**                       | `crates/flm-web/src/download/mod.rs` (`verify_handle_integrity`, `eq_ignore_ascii_case` compare, `WebError::DigestMismatch`)                                                                                                                                                                                                                                                                                                                                                     |
| `navigator.storage.persist()` and quota estimate         | **Implemented**                       | `crates/flm-web/src/quota.rs` (`WebError::PersistenceRefused`)                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `OpfsSource: ByteSource` over 64-bit sync handles        | **Implemented**                       | `crates/flm-web/src/source.rs` + `crates/flm-safetensors/src/source.rs` (`u64` `len`, `read_exact_at`, `slice_u64`) for `>= 4 GiB` multi-shard checkpoints without 32-bit truncation                                                                                                                                                                                                                                                                                             |
| Capability probe with typed statuses                     | **Implemented**                       | `crates/flm-web/src/probe.rs` (`WebGpuCapabilityStatus`, `run_probe`)                                                                                                                                                                                                                                                                                                                                                                                                            |
| Manifest parse/validate                                  | **Implemented**                       | `crates/flm-web/src/manifest.rs` (`ModelManifest::from_json_str`, 64-hex digest validation)                                                                                                                                                                                                                                                                                                                                                                                      |
| **In-browser `Model` + `Engine` forward pass**           | **Implemented**                       | `crates/flm-web/src/backend/mod.rs` & `crates/flm-web/src/backend/opfs_loader.rs` load `Model` + `flm_engine::Engine` onto `WgpuDevice` (single-source `bf16x2` `packed_sb`); uninitialized calls fail with `WebError::EngineNotInitialised`                                                                                                                                                                                                                                     |
| **Browser `Class S` `SoftMiss` & 3-window `Verify`**     | **Implemented**                       | `crates/flm-engine/src/stream_init/post_preload.rs:30-40` (`BrowserClassSDispatchPlan`: 1-submit `SingleSubmitSoftMiss` and `<= 3`-window `WindowedVerify`) + `crates/flm-engine/src/state_machine/record/verify_window.rs` (`L180.D`)                                                                                                                                                                                                                                           |
| **Tier-2 Wasm `PreadBundleCache` & worker diagnostics**  | **Implemented**                       | `crates/flm-stream/src/io/bundle_cache.rs:21,28,71` (`PreadBundleCache` lazy LRU Wasm RAM expert bundle cache bounded by `min(avail / 3, 1.5 GiB)` `WASM32_MAX_BUNDLE_CACHE_BYTES` with in-place slot reuse; `PreadBundleCacheStats`), `Engine::pread_cache_stats` (`crates/flm-engine/src/lib.rs:403`), & `WebEngineDiagnostics::pread_bundle_cache` (`crates/flm-web/src/chat_store/types.rs:456,472`, `L185.C`)                                                               |
| **Async GPU submission, uniform ring & readback**        | **Implemented**                       | `crates/gpu-compute/src/wgpu/submission.rs` (`SubmissionWaitFuture`), `crates/gpu-compute/src/wgpu/uniform_ring.rs` (`register_queue_callback` deferred retirement in `crates/flm-ops/src/graph/gpu.rs`), async `enqueue_read`/`poll_read`/`read_bytes_async` (synchronous `read_bytes` returns `DeviceError::Backend` on `wasm32`)                                                                                                                                              |
| **Fabricated digests in this document**                  | **FIXED HERE**                        | §9.2 uses explicit `<sha256sum ...>` placeholders generated from disk rather than sample hashes                                                                                                                                                                                                                                                                                                                                                                                  |
| **Browser GPU throughput numbers**                       | **Measured (headless Chrome / RADV)** | `flm bench browser` and headless Chrome WebGPU/OPFS runs measured on `AMD Radeon Pro W6400 (RADV NAVI24)` — see §12 and [`roadmap/TODO_benchmarks.md`](roadmap/TODO_benchmarks.md)                                                                                                                                                                                                                                                                                               |

> [!NOTE]
> **Hardware Honesty (`flm-web`):** `WebLocalBackend` loads a real `flm_model::Model` and `flm_engine::Engine` onto `WgpuDevice` over `OpfsHandleMultiplexer`-backed `OpfsSource` and fails loudly with `WebError::EngineNotInitialised` when uninitialized (and rejects unsupported in-browser training jobs rather than returning placeholder receipts, `L181.D`). Every browser timing figure must record exact browser version, WebGPU adapter, granted limits, and execution command (§12.2).

### 1.3 Alignment with DESIGN §1.6 (execution classes and host tiers)

`DESIGN.md` §1.6.1 defines classes **S** (streamed MoE), **R** (resident MoE) and **D** (dense), and
§1.6.3 defines tiers **T0–T3** by measured device memory. The browser is not a separate class:

| DESIGN §1.6 concept     | Browser mapping                                                                                                                                                                                           |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Class **S**             | Default for `edge0-8b` / `edge0-35b` in a browser. Experts stream from OPFS into `SlotPool`/`MultiChunkSlotPool` using 1-submit `SoftMiss` or 3-window `StreamMode::Verify` (`post_preload.rs:30-40`)     |
| Class **R**             | Reachable only where the adapter reports enough memory for all routed experts (§7) _and_ per-binding limits are respected (§3.6)                                                                          |
| Class **D**             | Reachable for dense/hybrid models (e.g. `qwen3.5-0.8b`, `qwen3.5-2b`, `gemma-4-e2b-it-4bit`) directly on `WgpuDevice`                                                                                     |
| Tier **T0** (< 1.5 GiB) | `maxStorageBufferBindingSize`-constrained browsers map to T0 with `MultiChunkSlotPool` and bounded OPFS streaming                                                                                         |
| Tier **T1/T2**          | Desktop discrete or integrated adapters. The probe reports derived capability limits, never GPU marketing names                                                                                           |
| `ExecutionPlan`, §1.6.4 | **Implemented** in `crates/flm-common/src/plan/execution.rs:19,113` (`ExecutionPlan::derive`), enforcing `maxStorageBufferBindingSize` / `maxBufferSize` and failing loudly instead of silently degrading |

> [!IMPORTANT]
> `DESIGN.md:126-128` forbids silent degradation. Falling back from Mode B to Mode A is **not** silent
> degradation — it is a different product, and it is announced. Falling back from a 4k context to a 1k
> context because the adapter refused a buffer **is** silent degradation and is prohibited.

---

## 2. Mode selection — the capability probe

### 2.1 The typed status

`WebGpuCapabilityStatus` (`crates/flm-web/src/probe.rs:12-36`) is the decision value. Every variant is
a reason, not a boolean:

```rust
pub enum WebGpuCapabilityStatus {
    Supported,
    MissingWebGpu,
    InsufficientLimits { reason: String },
    QuotaRefused { required_bytes: u64, available_bytes: u64 },
    PersistenceRefused,
    ModelMissing { model_name: String },
}
```

`is_supported()` (`crates/flm-web/src/probe.rs:41`) and `fallback_backend()`
(`crates/flm-web/src/probe.rs:60`) turn the status into a mode choice. `run_probe`
(`crates/flm-web/src/probe.rs:184`) evaluates persistence first (`:196-200`), then quota
(`:312-401`), then adapter limits (`:446-680`).

### 2.2 Probe order and the reason it is that order

```mermaid
flowchart TD
    A["run_probe(options)"] --> B{"navigator.storage.persist()"}
    B -- refused --> R1["PersistenceRefused → Mode A"]
    B -- granted --> C{"estimate(): quota - usage >= required_bytes"}
    C -- no --> R2["QuotaRefused{required, available} → Mode A"]
    C -- yes --> D{"navigator.gpu.requestAdapter()"}
    D -- none --> R3["MissingWebGpu → Mode A"]
    D -- adapter --> E{"limits >= MIN_* thresholds"}
    E -- no --> R4["InsufficientLimits{reason} → Mode A"]
    E -- yes --> F{"checkpoint present in OPFS"}
    F -- no --> R5["ModelMissing{model_name} → download, then re-probe"]
    F -- yes --> G["Supported → Mode B"]
```

Persistence is checked before the adapter because a 4.5 GB download that the browser may evict is a
worse outcome than no local engine at all: the user pays the bandwidth twice. docs/design/gpu_and_streaming.md §21.4 states
the same ordering.

### 2.3 Limit thresholds

`validate_webgpu_limits` (`crates/flm-web/src/probe.rs:657-680`) compares the adapter's reported limits
against minimum thresholds and returns `InsufficientLimits { reason }`.
`crates/gpu-compute/src/wgpu/limits.rs:39-43` performs the equivalent check inside the device crate
(`MIN_STORAGE_BUFFER_BINDING_SIZE`).

**[Specified]** The probe must additionally record, in the `ExecutionPlan` and in the dev banner:
`maxStorageBufferBindingSize`, `maxBufferSize`, `maxStorageBuffersPerShaderStage`,
`maxComputeInvocationsPerWorkgroup`, and the adapter's `isFallbackAdapter` flag. A software adapter
(SwiftShader) that reports conformant limits will pass a limit check and then deliver unusable
throughput; the plan must name it so no measurement is misattributed (`DESIGN.md:129-131`).

### 2.4 Mode-selection acceptance tests

| Test                                                                                           | Asserts                                                                  | State                                      |
| ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ------------------------------------------ |
| `crates/flm-web/tests/test_probe.rs` (`#![cfg(not(target_arch = "wasm32"))]`, `:3`)            | Status transitions on mocked limits (`with_mock_limits`, `probe.rs:171`) | Exists, runs on the host, not in a browser |
| `wasm_test_capability_probe_status_variants` (`crates/flm-web/tests/test_wasm_browser.rs:134`) | The status enum is constructible and serialisable inside a real Worker   | Exists                                     |
| Probe-in-browser against a real adapter                                                        | `Supported` is only returned when a real adapter exists                  | **Must be written** (FLM-WEB-6)            |

---

## 3. The wasm 4 GiB question — settled

**Moved to [`docs/design/web_engine.md`](design/web_engine.md) §3**, which keeps the full reasoning,
the OPFS → `ArrayBuffer` → `writeBuffer` call sequence, the `UploadPlan` control-plane interface, the
binding-size splitting arithmetic and the 32-bit `ByteSource` defect. Subsection numbers are unchanged,
so §3.1 – §3.7 referenced elsewhere in this document resolve there.

The conclusions, so they are not lost in a link:

- The 4 GiB cap applies to **wasm linear memory only**. GPU buffers, OPFS files and JS `ArrayBuffer`s
  are not counted against it (§3.1).
- **Sharding the checkpoint file does not fix the cap and does not improve throughput** (§3.2).
  Sharding for _download resumability_ is a separate, legitimate concern and must be argued separately.
- Preferred data plane: **OPFS → JS `ArrayBuffer` → `GPUQueue.writeBuffer` → VRAM**, which is one copy.
  Routing bytes through wasm linear memory costs a second copy (§3.4).
- **Rust owns the control plane** (u64 offsets, lengths, slot indices, dispatch order); **TypeScript
  owns the bulk data plane** (§3.5).
- The limits that genuinely force splitting are per-binding, not per-file:
  `maxStorageBufferBindingSize` (spec default 128 MiB) and `maxBufferSize` (256 MiB) — 101 expert slots
  per arena chunk (§3.6).
- `ByteSource` types lengths and offsets as `u64` (`crates/flm-safetensors/src/source.rs:51-93`,
  `len(&self) -> u64`, `read_exact_at(&self, offset: u64, ...)`, `slice_u64(Range<u64>)`), resolving
  offsets past 4 GiB across multi-shard checkpoints without 32-bit `usize` truncation on `wasm32`
  (§3.7).

## 4. Architectural overview (DESIGN §21)

```text
gpu-compute  ◀── the unified ComputeDevice seam
      ▲                      ▲
      │ feature = "vulkan"   │ feature = "wgpu"
 gpu_compute::vulkan     gpu_compute::wgpu ────▶ wgpu / WebGPU (native AND wasm32)
 (native only)                │
                              ▼
flm-safetensors: trait ByteSource (u64) ──┬── MmapSource   (native mmap / madvise / O_DIRECT)
                                          └── OpfsSource   (OpfsHandleMultiplexer sync handles)

app/web/index.html ──(single-fetch WebAssembly.Module via MessageChannel)──▶
app/web/flm_worker{,_election,_origin_router,_protocol}.ts (tsc --strict --noUncheckedIndexedAccess)
      │ single-pass WorkerRpcRequest JSON RPC
      ▼
flm-web [wasm32 Dedicated Worker]
  OpfsHandleMultiplexer · OpfsChatStore · OpfsConfigStore · DownloadManager · StorageQuotaManager
  WebLocalBackend (flm-model + flm-engine: 1-submit SoftMiss / 3-window StreamMode::Verify)
```

`crates/flm-web/Cargo.toml` enables `gpu-compute` with `feature = "wgpu"` only (`default-features = false`),
so zero native Vulkan (`ash`) dependencies enter the `wasm32-unknown-unknown` dependency graph (§6).

### 4.1 Key architectural principles

1. **Multiplexed synchronous OPFS I/O and persistence in a dedicated Worker (`L181.C`, `L181.D`).**
   `FileSystemSyncAccessHandle.read()` / `write()` run inside a Dedicated Web Worker under
   `OpfsHandleMultiplexer` (`crates/flm-web/src/storage/mod.rs`, `lifecycle.rs`, `budget.rs`,
   `quanta_io.rs:164`), which enforces open-handle budgets with scoped pin guards (`pin_file_scoped`),
   LRU handle eviction (`evict_lru_to_budget`), and bounded `write_download_quanta` writes. Conversation
   trees persist in OPFS through `OpfsChatStore` (`crates/flm-web/src/chat_store/mod.rs:33,612`,
   `flm_chat_store_dispatch_json`) and full settings persist through `OpfsConfigStore`
   (`crates/flm-web/src/config_store.rs:53`).

2. **Async WebGPU compute driver with windowed `Class S` batching and Tier-2 `PreadBundleCache` (`L180.D`, `L185.C`).**
   WebGPU buffer mapping (`mapAsync`) is asynchronous and requires the JavaScript event loop to turn.
   `DecodeStateMachine` drives `enqueue_read` / `poll_read` / `SubmissionWaitFuture`
   (`crates/gpu-compute/src/wgpu/submission.rs`) with dynamic uniform-ring stride and queue-callback
   slot retirement (`crates/gpu-compute/src/wgpu/uniform_ring.rs`, `crates/flm-ops/src/graph/gpu.rs`).
   For streamed MoE (`Class S`), `BrowserClassSDispatchPlan`
   (`crates/flm-engine/src/stream_init/post_preload.rs:30-40`) selects single-submission
   `StreamMode::SoftMiss` (`1` GPU submit + `1` end-of-token summary `mapAsync`) when the active working
   set fits, or 3-window `StreamMode::Verify` (`crates/flm-engine/src/state_machine/record/verify_window.rs`,
   `<= 3` router `mapAsync` round-trips per warm token) instead of stalling on every MoE layer. Because
   browser OPFS has no OS `mmap` page cache, `PreadBundleCache`
   (`crates/flm-stream/src/io/bundle_cache.rs:21,28,71`) maintains a lazily allocated `min(avail / 3, 1.5 GiB)`
   (`WASM32_MAX_BUNDLE_CACHE_BYTES`) Tier-2 Wasm RAM LRU cache of packed expert bundles with in-place slot
   reuse, reporting `PreadBundleCacheStats` through `Engine::pread_cache_stats`
   (`crates/flm-engine/src/lib.rs:403`) and `WebEngineDiagnostics::pread_bundle_cache`
   (`crates/flm-web/src/chat_store/types.rs:456,472`).

3. **Modular strict-TS Worker host, single-pass RPC, and single-fetch `.wasm` sharing (`L181.C`).**
   The worker shell is split into four `tsc --strict --noUncheckedIndexedAccess` modules
   (`app/web/flm_worker.ts`, `flm_worker_election.ts`, `flm_worker_origin_router.ts`,
   `flm_worker_protocol.ts`). `app/web/index.html` compiles `flm_web_bg.wasm` once and transfers the
   `WebAssembly.Module` over `MessageChannel` (`__flm_wasm_module_ready` ack, zero duplicate `.wasm`
   downloads per worker), while Rust decodes worker commands in a single pass via `WorkerRpcRequest` /
   `parse_worker_rpc_request` (`crates/flm-web/src/rpc.rs:50,686`).

4. **Streamed direct-to-OPFS resumable downloads and quota preconditions.**
   `navigator.storage.persist()` and `navigator.storage.estimate()` run before downloads begin
   (`crates/flm-web/src/probe.rs`); `DownloadManager` validates `206 Partial Content`, streams chunks
   through `write_download_quanta` without accumulating checkpoints in `wasm32` linear memory, and
   verifies SHA-256 digests into `.flm_verified.json`.

5. **Announced fallback and developer visibility.**
   If the browser lacks a WebGPU adapter, refuses persistence/quota, or fails limit negotiation, the app
   transitions to `RemoteBackend` and surfaces the chosen execution path in `ExecutionPathBanner`
   (`DESIGN.md` §1.6.4 — never silent degradation).

---

## 5. Blocker A — async readback, and the redesign `read_bytes` needs

**Moved to [`docs/design/web_engine.md`](design/web_engine.md) §5**, which keeps the historical blocker
analysis, why synchronous WebGPU readback is structurally absent, and the two-phase
`enqueue_read` / `poll_read` contract at §5.3.

In one paragraph: WebGPU has no synchronous readback primitive, so `DeviceBuffer::read_bytes`
intentionally returns `DeviceError::Backend` on `wasm32` (`crates/gpu-compute/src/wgpu/buffer.rs:765-778`)
in favor of `enqueue_read` / `poll_read` / `read_bytes_async`, while `SubmissionWaitFuture`
(`crates/gpu-compute/src/wgpu/submission.rs:21-88`) drives async submission completion on `wasm32`.

## 6. Layering — `flm-web` and `gpu-compute` (`wgpu` backend)

**Moved to [`docs/design/web_engine.md`](design/web_engine.md) §6**, which keeps the measured
dependency evidence and layering design.

In one paragraph: `flm-web` builds on `gpu-compute`'s `wgpu` backend (`crates/flm-web/Cargo.toml`)
without pulling native Vulkan dependencies onto `wasm32`, allowing `WebLocalBackend`
(`crates/flm-web/src/backend/mod.rs:136-179`) to load `flm_model::Model` and `flm_engine::Engine`
onto `WgpuDevice` over `OpfsByteSource`.

## 7. Per-token expert traffic, and what it means for a browser

**Moved to [`docs/design/web_engine.md`](design/web_engine.md) §7**, which keeps the full derivation
from both `config.json` files, the feasibility formula at §7.1 and the slot-pool sizing table at §7.2.

The headline numbers for `edge0-8b`, derived from `models/edge0-8b/config.json`: bundle
$B = 1{,}327{,}104$ B, $L_{\text{moe}} = 23$, $k = 8$ — **232.88 MiB/token at $h = 0$**,
**2.33 MiB/token at $h = 0.99$**, **3.639 GiB** for all 2,944 routed expert bundles (and lower active
GPU residency with single-source `bf16x2` `packed_sb`, `L180.A`). For `edge0-35b`, derived from
`models/edge0-35b/config.json` (`L_{\text{moe}} = 40$, `256`experts/layer =`10,240`experts,
$B = 1{,}769{,}472$ B): **540.00 MiB/token cold at $k = 8$** (**270.00 MiB/token at $k = 4$**),
**16.875 GiB** routed experts total across four`.safetensors` shards.

Measured `Class S` hit rate $h$ depends strongly on `SlotPool` capacity, prompt domain, and generation
length (see [`roadmap/TODO_benchmarks.md`](roadmap/TODO_benchmarks.md) for measured `SlotPool` sweeps on
physical hardware); every browser throughput number must report the exact slot count, dispatch policy
(`SingleSubmitSoftMiss` vs `WindowedVerify`), and measured $h$ alongside `tok/s` (DESIGN §1.6.2).

## 8. Cross-origin and server requirements

### 8.1 Model server headers (CORS and Range support)

The server hosting the safetensors artefacts and `manifest.json` must emit:

```http
Access-Control-Allow-Origin: *
Access-Control-Allow-Methods: GET, HEAD, OPTIONS
Access-Control-Allow-Headers: Range, Content-Type, Accept, Origin
Access-Control-Expose-Headers: Content-Length, Content-Range, Accept-Ranges, ETag
Accept-Ranges: bytes
Cross-Origin-Resource-Policy: cross-origin
```

> [!IMPORTANT]
> If `Accept-Ranges: bytes` is missing, or the server answers a ranged request with `200 OK` instead of
> `206 Partial Content`, the download is rejected. This is enforced, not aspirational:
> `crates/flm-web/src/download/mod.rs:755-768` compares `response.status()` against 206 for ranged requests
> and raises `WebError::RangeNotSupported` (`crates/flm-web/src/error.rs:66`). The wasm test
> `wasm_test_real_server_non_ranged_degradation`
> (`crates/flm-web/tests/test_wasm_browser.rs:383`) covers it.

### 8.2 Application origin headers (cross-origin isolation)

The origin serving `index.html` and the wasm bundle must emit:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

This enables `SharedArrayBuffer` and high-resolution `performance.now()`. Note that OPFS sync access
handles do **not** require cross-origin isolation; the timers and any future shared-memory threading do.

---

## 9. Manual 8B checkpoint runbook

This runbook downloads the full 8B checkpoint into OPFS with persistence granted, validates the cache
across a browser restart, and runs local inference outside CI. It is manual by policy: CI never
downloads the checkpoint (docs/design/gpu_and_streaming.md §21.7).

### 9.1 Real artefact sizes

[Measured] `ls -l models/edge0-8b/` on this host:

| Artefact                         | Size (bytes)  |
| -------------------------------- | ------------- |
| `model.safetensors`              | 4,508,697,328 |
| `tokenizer.json`                 | 12,205,732    |
| `lora_edge0_8b.safetensors`      | 16,413,656    |
| `prerouter_edge0_8b.safetensors` | 38,802,304    |
| `config.json`                    | 3,069         |

Total for the four large artefacts plus config: 4,576,122,089 bytes ≈ 4.58 GB. The "4.63 GB" figure used
elsewhere in the repository predates this measurement and should be reconciled (see the report).

### 9.2 Manifest structure (`manifest.json`)

The manifest is parsed by `ModelManifest::from_json_str` (`crates/flm-web/src/manifest.rs:219`) and
validated by `validate()`; `crates/flm-web/src/manifest.rs:105` requires each `sha256` to be exactly 64
hexadecimal characters.

> [!CAUTION]
> **Do not copy digests out of documentation.** The previous revision of this file printed
> `e3b0c442…` (the SHA-256 of the empty string),
> `ca978112…` (of `"a"`) and
> `185f8db3…` (of `"Hello"`) as if they were
> checkpoint digests. They are not. Generate the manifest from the files with
> `sha256sum`, never by hand.

```json
{
  "model_id": "edge0-8b-web",
  "quant_scheme": "q4_g64_affine",
  "total_bytes": 4576122089,
  "artefacts": [
    {
      "relative_path": "config.json",
      "size_bytes": 3069,
      "sha256": "<sha256sum models/edge0-8b/config.json>"
    },
    { "relative_path": "generation_config.json", "size_bytes": 0, "sha256": "<sha256sum ...>" },
    {
      "relative_path": "tokenizer.json",
      "size_bytes": 12205732,
      "sha256": "<sha256sum models/edge0-8b/tokenizer.json>"
    },
    { "relative_path": "chat_template.jinja", "size_bytes": 0, "sha256": "<sha256sum ...>" },
    {
      "relative_path": "model.safetensors",
      "size_bytes": 4508697328,
      "sha256": "<sha256sum models/edge0-8b/model.safetensors>"
    },
    {
      "relative_path": "lora_edge0_8b.safetensors",
      "size_bytes": 16413656,
      "sha256": "<sha256sum models/edge0-8b/lora_edge0_8b.safetensors>"
    },
    {
      "relative_path": "prerouter_edge0_8b.safetensors",
      "size_bytes": 38802304,
      "sha256": "<sha256sum models/edge0-8b/prerouter_edge0_8b.safetensors>"
    }
  ]
}
```

Generate it rather than transcribing it:

```bash
python3 - <<'PY' > manifest.json
import hashlib, json, pathlib
root = pathlib.Path("models/edge0-8b")
names = ["config.json", "generation_config.json", "tokenizer.json", "chat_template.jinja",
         "model.safetensors", "lora_edge0_8b.safetensors", "prerouter_edge0_8b.safetensors"]
arte = []
for n in names:
    p = root / n
    if not p.exists():
        continue
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    arte.append({"relative_path": n, "size_bytes": p.stat().st_size, "sha256": h.hexdigest()})
print(json.dumps({"model_id": "edge0-8b-web", "quant_scheme": "q4_g64_affine",
                  "total_bytes": sum(a["size_bytes"] for a in arte), "artefacts": arte}, indent=2))
PY
```

### 9.3 Storage persistence and quota

```javascript
const isPersisted = await navigator.storage.persist();
console.log(`[Storage] Persistence granted: ${isPersisted}`);

const estimate = await navigator.storage.estimate();
const quotaBytes = estimate.quota || 0;
const usageBytes = estimate.usage || 0;
const availableBytes = quotaBytes - usageBytes;

console.log(`[Storage] Quota: ${(quotaBytes / 1024 ** 3).toFixed(2)} GiB`);
console.log(`[Storage] Used: ${(usageBytes / 1024 ** 3).toFixed(2)} GiB`);
console.log(`[Storage] Available: ${(availableBytes / 1024 ** 3).toFixed(2)} GiB`);

const REQUIRED_HEADROOM = 4576122089; // §9.1, measured
if (availableBytes < REQUIRED_HEADROOM) {
  throw new Error(
    `Insufficient storage quota: ${(availableBytes / 1024 ** 3).toFixed(2)} GiB available, ` +
      `${(REQUIRED_HEADROOM / 1024 ** 3).toFixed(2)} GiB required`,
  );
}
```

The Rust equivalent is `StorageQuotaManager` (`crates/flm-web/src/quota.rs:172-246`), which returns
`PersistenceStatus` and `QuotaCheckStatus` rather than throwing.

### 9.4 Building the `flm-web` package

```bash
wasm-pack build --target web --release crates/flm-web --out-dir /path/to/web/pkg
```

The resulting `pkg/` contains:

- `flm_web.js` — JavaScript glue and ES module bindings
- `flm_web_bg.wasm` — the WebAssembly binary
- `flm_web.d.ts` — TypeScript type definitions

`crates/flm-web/Cargo.toml:13` sets `crate-type = ["cdylib", "rlib"]`, which is what makes this work.

### 9.5 Dedicated Worker streaming download

OPFS `FileSystemSyncAccessHandle` can only be created inside a `DedicatedWorker`. The worker streams
each artefact to OPFS without accumulating it in wasm linear memory.

```javascript
// worker.js
import init, {
  DownloadManager,
  open_opfs_file,
  query_opfs_file_size,
  ModelManifest,
} from "./pkg/flm_web.js";

self.onmessage = async (event) => {
  const { command, baseUrl, manifestUrl } = event.data;
  if (command !== "download") return;

  await init();

  const manifestRes = await fetch(manifestUrl);
  const manifest = ModelManifest.from_json_str(await manifestRes.text());

  self.postMessage({
    type: "status",
    text: `Manifest loaded: ${manifest.model_id} (${(manifest.total_bytes / 1024 ** 3).toFixed(2)} GiB total)`,
  });

  const manager = new DownloadManager();

  for (let i = 0; i < manifest.artefacts.length; i++) {
    const artefact = manifest.artefacts[i];
    const artefactUrl = manifest.resolve_artefact_url(baseUrl, i);

    // Resume: an OPFS file already at the expected size needs no network traffic.
    const existingSize = await query_opfs_file_size(artefact.relative_path);
    if (existingSize === BigInt(artefact.size_bytes)) {
      self.postMessage({
        type: "progress",
        file: artefact.relative_path,
        status: "Cached (Skipped)",
      });
      continue;
    }

    self.postMessage({
      type: "status",
      text: `Streaming ${artefact.relative_path} (${(artefact.size_bytes / 1024 ** 2).toFixed(2)} MiB)...`,
    });

    const handle = await open_opfs_file(artefact.relative_path, true);

    await manager.download_file(
      artefactUrl,
      BigInt(artefact.size_bytes),
      artefact.sha256,
      handle,
      (progress) => self.postMessage({ type: "progress", file: artefact.relative_path, progress }),
    );

    handle.close(); // releases the OPFS write lock before any read handle is opened
  }

  self.postMessage({ type: "complete", text: "All model artefacts downloaded and verified." });
};
```

### 9.6 Rust/wasm API: configurable model source and multi-part downloads

Model sources are configured through [`DownloadOptions`](../crates/flm-web/src/download/mod.rs) and
[`ModelManifest::remote_or_default`](../crates/flm-web/src/manifest.rs) (defined at
`crates/flm-web/src/manifest.rs:481` for wasm32 and `:509` for native):

```rust
use flm_safetensors::SafeTensors;
use flm_web::{DownloadManager, DownloadOptions, ModelManifest, OpfsSource, open_opfs_file};

// 1. Resolve the manifest (URL, inline JSON, or the built-in default).
let manifest = ModelManifest::remote_or_default(Some("https://cdn.example.com/models/custom-model")).await?;

// 2. Configure retry policy and chunk size.
let options = DownloadOptions::new()
    .with_base_url("https://cdn.example.com/models/custom-model")
    .with_max_retries(3)
    .with_chunk_size(64 * 1024);

let manager = DownloadManager::from_options(&options);

// 3. Download artefacts into OPFS with explicit handle lifecycle.
for artefact in &manifest.artefacts {
    let url = manifest.resolve_artefact_url(options.base_url(), &artefact.relative_path)?;
    let mut handle = open_opfs_file(&artefact.relative_path, true).await?;

    manager
        .download_file(&url, artefact.size_bytes, &artefact.sha256, &mut handle, Some(|_progress| {}))
        .await?;

    // Required: release the OPFS write lock before opening read handles.
    handle.close();
}

// 4. Read weights back through OpfsSource.
let file = open_opfs_file("model.safetensors", false).await?;
let handle = file.create_sync_access_handle().await?;
let source = OpfsSource::new("model.safetensors", handle)?;
let st = SafeTensors::from_source(Box::new(source))?;
```

> [!NOTE]
> `ByteSource` in `crates/flm-safetensors/src/source.rs` uses 64-bit `u64` lengths and offsets
> (`len(&self) -> u64`, `read_exact_at(&self, offset: u64, ...)`, `slice_u64(Range<u64>)`), so
> `model.safetensors` at `4,508,697,328` bytes and multi-shard checkpoints above 4 GiB open on
> `wasm32` without 32-bit `usize` truncation (verified by `wasm_test_opfs_byte_source_reads_above_4gib_offsets`
> and `wasm_test_real_browser_sharded_opfs_virtual_64bit_addressing_above_4gib`), while `OpfsHandleMultiplexer`
> manages shared sync access handles and LRU eviction within the Dedicated Worker.

### 9.7 Surviving browser restarts

1. Quit the browser fully.
2. Reopen and navigate to the application origin.
3. Verify OPFS cache integrity without triggering network transfers:

```javascript
const root = await navigator.storage.getDirectory();
const manifest = await (await fetch("manifest.json")).json();

let intact = true;
for (const artefact of manifest.artefacts) {
  try {
    const fileHandle = await root.getFileHandle(artefact.relative_path);
    const file = await fileHandle.getFile();
    const matches = file.size === artefact.size_bytes;
    console.log(
      `[OPFS Check] ${artefact.relative_path}: ${file.size} B (expected ${artefact.size_bytes} B) -> ${matches ? "OK" : "SIZE MISMATCH"}`,
    );
    if (!matches) intact = false;
  } catch (err) {
    console.error(`[OPFS Check] Missing file: ${artefact.relative_path}`, err);
    intact = false;
  }
}
console.log(`[Storage State] Cache intact across restart: ${intact}`);
```

A size match is a _presence_ check, not an integrity check. Integrity is the SHA-256 recorded in
`.flm_verified.json` (§13).

### 9.8 In-browser inference execution

```javascript
// In worker.js
import init, { WebLocalBackend } from "./pkg/flm_web.js";

await init();
const backend = new WebLocalBackend();

const request = {
  messages: [
    {
      id: "msg-1",
      role: "user",
      content: [{ type: "text", text: "Explain OPFS sync access handles." }],
      meta: {},
    },
  ],
  temperature: 0.7,
  top_p: 0.95,
  max_tokens: 64,
  session_id: null,
};

const handle = await backend.generate(request);
while (true) {
  const event = await handle.next_event();
  if (!event) break;
  if (event.type === "Content") self.postMessage({ type: "token", text: event.text });
  else if (event.type === "Finish") {
    self.postMessage({ type: "finish" });
    break;
  } else if (event.type === "Error") {
    console.error("Generation error:", event.error);
    break;
  }
}
```

> [!NOTE]
> `WebLocalBackend` runs real `flm_model::Model` and `flm_engine::Engine` forward and decode passes on
> `WgpuDevice` over `OpfsHandleMultiplexer`-backed `OpfsSource` (`crates/flm-web/src/backend/mod.rs`,
> `crates/flm-web/src/backend/opfs_loader.rs`), pre-warming `SessionState`, reclaiming transient
> `UniformSlab` / `ShadowBufferCache` / `BindGroupCache` buffers after each turn (`reclaim_transient_caches`),
> and rejecting uninitialized sessions with `WebError::EngineNotInitialised`. In the shipped Flutter Web app
> (`app/web/flm_worker.ts`), requests, `OpfsChatStore` persistence, and `OpfsConfigStore` updates cross the
> worker boundary through `parse_worker_rpc_request` (`crates/flm-web/src/rpc.rs:686`).

### 9.9 Recording the granted device limits

Before any performance claim is made, record what the adapter actually granted:

```javascript
const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
const device = await adapter.requestDevice({
  requiredLimits: {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
  },
});
console.log(
  JSON.stringify(
    {
      isFallbackAdapter: adapter.info?.description ?? "unknown",
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxBufferSize: device.limits.maxBufferSize,
      maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
      maxComputeInvocationsPerWorkgroup: device.limits.maxComputeInvocationsPerWorkgroup,
    },
    null,
    2,
  ),
);
```

These five values plus the browser version, the GPU name and the OS are the minimum provenance for any
number published under §12.

### 9.10 Standalone test server

```python
#!/usr/bin/env python3
# /tmp/manual_web_server.py
import http.server
import socketserver
import sys

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080

class IsolatedHTTPHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Range, Content-Type, Accept")
        self.send_header("Access-Control-Expose-Headers",
                         "Content-Length, Content-Range, Accept-Ranges, ETag")
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

with socketserver.TCPServer(("", PORT), IsolatedHTTPHandler) as httpd:
    print(f"Serving web target on http://localhost:{PORT} with COOP/COEP isolation...")
    httpd.serve_forever()
```

> [!WARNING]
> `SimpleHTTPRequestHandler` does **not** implement `Range`. It will answer a ranged request with
> `200 OK`, which `crates/flm-web/src/download/mod.rs:759` rejects by design. Use
> `scripts/ranged_test_server.py` (invoked by `scripts/test_web.py:29`) for anything that exercises the
> download path; the script above is only adequate for serving the app bundle.

```bash
python3 /tmp/manual_web_server.py 8080
google-chrome --enable-unsafe-webgpu http://localhost:8080/
```

---

## 10. Test coverage — what actually runs in a browser

### 10.1 The honest inventory

`crates/flm-web/tests/` contains both Dedicated-Worker in-browser suites
(`wasm_bindgen_test_configure!(run_in_dedicated_worker)`) and native host unit/integration suites
(`#![cfg(not(target_arch = "wasm32"))]`), supplemented by full-app Playwright specs under
`tests/web_e2e/specs/`:

| Suite / File                                                                                                                                                                                                                              | Gate / Runner                                           | Runs in a browser?                                                                                                                                                               |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `crates/flm-web/tests/test_wasm_browser.rs` (+ `wasm_browser_l72/`)                                                                                                                                                                       | `wasm_bindgen_test_configure!(run_in_dedicated_worker)` | **Yes**                                                                                                                                                                          |
| `crates/flm-web/tests/test_wasm_engine_init.rs`, `test_wasm_reset_between_turns.rs`, `test_wasm_live_hf_download.rs`                                                                                                                      | `wasm_bindgen_test_configure!(run_in_dedicated_worker)` | **Yes**                                                                                                                                                                          |
| `crates/flm-web/tests/test_residency_repair_yield.rs`, `test_yield_budget_abort.rs`, `test_opfs_crash_safety.rs`                                                                                                                          | `wasm_bindgen_test_configure!(run_in_dedicated_worker)` | **Yes**                                                                                                                                                                          |
| `crates/flm-web/tests/test_l181c_opfs_multiplexer.rs`, `test_l181c_chat_store_and_rpc.rs`                                                                                                                                                 | `wasm_bindgen_test_configure!(run_in_dedicated_worker)` | **Yes** (`L181.C`: `OpfsHandleMultiplexer`, `write_download_quanta`, `OpfsChatStore`, single-pass `WorkerRpcRequest`)                                                            |
| `crates/flm-web/tests/test_l185c_pread_bundle_cache_wasm.rs`                                                                                                                                                                              | `wasm_bindgen_test_configure!(run_in_dedicated_worker)` | **Yes** (`L185.C`: Tier-2 `PreadBundleCache` warm hits with `0` OPFS re-reads, `WebEngineDiagnostics::pread_bundle_cache`, & `wasm32` linear-memory ceiling under LRU thrashing) |
| `tests/web_e2e/specs/` (including `14_flutter_ui_real_interaction.spec.ts` and multi-tab worker election)                                                                                                                                 | Playwright + headless Chrome (`WebGPU` + `OPFS`)        | **Yes** (real Flutter UI + single-fetch `WebAssembly.Module` sharing, `0` duplicate `.wasm` fetches)                                                                             |
| Host-gated files (`test_download.rs`, `test_manifest.rs`, `test_opfs_handle_multiplexer.rs`, `test_opfs_reload_survival.rs`, `test_probe.rs`, `test_quota.rs`, `test_source.rs`, `test_web_backend.rs`, `test_worker_protocol*.rs`, etc.) | `#![cfg(not(target_arch = "wasm32"))]`                  | No (fast host unit coverage; run with `-- --test-threads=2`)                                                                                                                     |

Host-gated tests validate pure Rust protocol, manifest, multiplexer state-machine, and config-patch logic
quickly under `cargo test -p flm-web -- --test-threads=2`; browser OPFS, Dedicated Worker, and WebGPU claims
are verified only by the in-browser `wasm-pack` and Playwright suites above.

### 10.2 What the browser suites cover

Across the Dedicated-Worker `wasm-pack` test targets (`python3 scripts/test_web.py`, 46+ in-browser tests)
and Playwright E2E specs (`tests/web_e2e/`), the browser suite covers:

- Manifest parsing, `StorageQuotaManager` persistence/quota checks, and `WebGpuCapabilityStatus` probing inside a real Dedicated Worker (`test_wasm_browser.rs`).
- End-to-end ranged downloads (`206 Partial Content`), non-zero resume offsets, `200 OK` rejection (`WebError::RangeNotSupported`), digest-mismatch retry/failure, bounded `wasm32` linear memory, and crash-safe `write_download_quanta` writes (`test_opfs_crash_safety.rs`).
- `OpfsHandleMultiplexer` handle-budget LRU eviction, scoped file pinning (`pin_file_scoped`), and model-file close/release (`test_l181c_opfs_multiplexer.rs`).
- `OpfsChatStore` conversation persistence across reloads, `OpfsConfigStore` full settings persistence, and single-pass `WorkerRpcRequest` JSON dispatch (`test_l181c_chat_store_and_rpc.rs`).
- Real `WebLocalBackend` `Model` + `Engine` initialization, greedy token generation on `WgpuDevice` (`test_wasm_engine_init.rs`), between-turn state reset (`test_wasm_reset_between_turns.rs`), cooperative residency-repair yielding (`test_residency_repair_yield.rs`, `test_yield_budget_abort.rs`), live HF downloads (`test_wasm_live_hf_download.rs`), Tier-2 `PreadBundleCache` / `PreadBundleCacheStats` warm GPU `SlotPool` transfers with zero OPFS re-reads and bounded `wasm32` linear memory (`test_l185c_pread_bundle_cache_wasm.rs`, `WebEngineDiagnostics::pread_bundle_cache`), and full Flutter Web UI interaction + single-fetch `WebAssembly.Module` worker sharing (`tests/web_e2e/specs/14_flutter_ui_real_interaction.spec.ts`).

### 10.3 How the browser suite is invoked

```bash
just test-web
# runs: python3 scripts/test_web.py
```

`scripts/test_web.py` starts `scripts/ranged_test_server.py` on `FLM_TEST_PORT`, waits for `/health`, and
runs `wasm-pack test --headless --chrome crates/flm-web` against headless Google Chrome (`158.0.8127.36` on
the Linux x86_64 workstation with Dawn/ANGLE Vulkan over `AMD Radeon Pro W6400 (RADV NAVI24)`). Full UI,
4-module strict-TS `flm_worker*.ts` bundling, and multi-tab election run via `just build-web-app`,
`just pack-web`, and `cd tests/web_e2e && npx playwright test`.

### 10.4 The test plan — status

| ID  | Level                 | Test                                                                                                             | Status                                                                                                                |
| --- | --------------------- | ---------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| T1  | Device conformance    | `run_conformance(&dyn ComputeDevice)` against `gpu_compute::wgpu`                                                | Implemented (`crates/gpu-compute/src/conformance/mod.rs` + uniform-ring/bind-group suites)                            |
| T2  | Kernel parity         | `cpu_reference` ↔ `CpuDevice` ↔ `gpu_compute::vulkan` ↔ `gpu_compute::wgpu`                                   | Implemented (`crates/flm-ops/tests/test_three_way_parity.rs` + `test_l182b_uncovered_shaders_parity.rs`)              |
| T3  | Limit conformance     | WebGPU default binding & workgroup gates (`<= 8` storage buffers, `<= 256` invocations)                          | Enforced in `just lint` (`scripts/check_descriptor_count.py`, `scripts/check_workgroup_size.py`)                      |
| T4  | wasm build gate       | `cargo clippy --target wasm32-unknown-unknown` on `flm-web`, `gpu-compute`, `flm-ops`, `flm-model`, `flm-engine` | Implemented (`just check-wasm` + CI)                                                                                  |
| T5  | Async readback & sync | `enqueue_read` / `poll_read` / `read_bytes_async` / `SubmissionWaitFuture` + queue-callback slot retirement      | Implemented (`crates/gpu-compute/src/wgpu/submission.rs`, `crates/flm-ops/tests/test_l180d_graph_slot_retirement.rs`) |
| T6  | 64-bit offsets        | `u64` `ByteSource` offsets past 4 GiB + multi-shard OPFS access                                                  | Implemented (`crates/flm-safetensors/src/source.rs`, `crates/flm-web/src/source.rs`)                                  |
| T7  | OPFS handle & RPC     | `OpfsHandleMultiplexer` budget/pinning, `OpfsChatStore`, `OpfsConfigStore`, single-pass `WorkerRpcRequest`       | Implemented (`test_l181c_opfs_multiplexer.rs`, `test_l181c_chat_store_and_rpc.rs`, `L181.C`/`D`)                      |
| T8  | End-to-end browser    | Real `WebLocalBackend` tiny-model decode + 1-submit `SoftMiss`/3-window `Verify` + Flutter UI Playwright         | Implemented (`test_web.py`, `test_l180d_sync_multishard_and_windowed_stream.rs`, `tests/web_e2e/`)                    |
| T9  | Real checkpoint       | Opt-in real-checkpoint browser benchmark (`flm bench browser`) and manual 8B runbook (§9)                        | Implemented (`crates/flm-cli/src/cmd/bench/browser.rs`, `L179.E`)                                                     |

### 10.5 CI invariants

- **No full model weights in CI.** CI never downloads the 4.5 GB checkpoint. The browser suite uses
  synthetic ranged payloads and the tiny synthetic model.
- **One browser instance** per test matrix execution.
- **The `web-e2e` job is allowed to fail loudly, never to skip silently.** A skipped browser job that
  reports green is how §1.2's fabrications survived.

---

## 11. Browser compatibility

| Browser                   | WebGPU compute | OPFS sync access handle in Worker | Mode B | Notes                                                                                                                                                 |
| ------------------------- | -------------- | --------------------------------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Google Chrome 153+**    | Yes            | Yes                               | Target | The only configuration exercised by `just test-web`                                                                                                   |
| **Microsoft Edge 153+**   | Expected       | Expected                          | Target | Chromium parity assumed, **[UNVERIFIED]** here                                                                                                        |
| **Brave / Chromium 153+** | Expected       | Expected                          | Target | Shield settings must permit OPFS, **[UNVERIFIED]**                                                                                                    |
| **Apple Safari 18+**      | Partial        | Yes                               | No     | Per-origin storage limits make a 4.5 GB resident checkpoint unviable; docs/design/gpu_and_streaming.md §21.1 excludes it. **[Pending Apple Silicon]** |
| **Mozilla Firefox**       | Behind a flag  | Yes                               | No     | `dom.webgpu.enabled` in `about:config`, **[UNVERIFIED]**                                                                                              |
| **Any mobile browser**    | Varies         | Varies                            | No     | Out of scope, docs/design/gpu_and_streaming.md §21.1. **[Pending Android Handset]**                                                                   |

The rows marked **[UNVERIFIED]** were presented as "Full Support" in the previous revision with no
supporting run. Chrome is the only browser this repository's tooling drives.

---

## 12. Measurements

> [!CAUTION]
> **Everything in §12.1 is unverified and must not be quoted.** The table is retained rather than
> deleted so that the claims remain auditable and can be replaced with provenanced numbers. The rows
> were attributed to `scripts/test_browser_e2e.ts` and `crates/flm-web/tests/test_wasm_browser.rs`, but
> no artefact in the repository records the run, the machine, the adapter, or the date; and the
> throughput row measures a code path that echoes the prompt (§1.2).

### 12.1 Previously published figures — status

| Metric                                     | Previously published     | Status                                                                                                                                                            |
| ------------------------------------------ | ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Direct stream download rate                | 37.81 – 202.02 MB/s      | **[UNVERIFIED — remove or measure]** Loopback-server rate, not a CDN rate; no run record                                                                          |
| OPFS sync handle read rate                 | 1,666.67 – 6,666.67 MB/s | **[UNVERIFIED — remove or measure]** The round-number bounds derive from 0.30/1.20 ms timer granularity over 2 MiB, i.e. they are timer resolution, not bandwidth |
| Wasm linear memory baseline                | 17 pages (1,088 KiB)     | **[UNVERIFIED]** Plausible and cheap to re-measure via `wasm_test_real_server_bounded_linear_memory`                                                              |
| Wasm linear memory growth during streaming | 0 pages                  | **[UNVERIFIED]** Asserted by `crates/flm-web/tests/test_wasm_browser.rs:284`; re-run and record                                                                   |
| Peak wasm linear memory                    | ~1.1 MiB                 | **[UNVERIFIED]**                                                                                                                                                  |
| WebGPU compute / generation throughput     | 232.90 – 1,259.84 tok/s  | **[UNVERIFIED — remove]** Measures `split_whitespace`, not decoding                                                                                               |
| Tiny model greedy generation               | "Verified bit-identical" | **[UNVERIFIED — remove]** Not possible while the backend is a stub                                                                                                |
| Multi-part checkpoint stream and decode    | "Verified bit-identical" | Partially real: the OPFS write/reopen/read is exercised at `crates/flm-web/tests/test_wasm_browser.rs:571`. "Decode" overstates it                                |
| Storage quota allocated                    | 10.0 GB                  | **[UNVERIFIED]** Quota is origin- and disk-dependent; it is not a property of the software                                                                        |

### 12.2 What a publishable measurement must carry

1. The command line that produced it, verbatim.
2. Browser name and full version, OS, and the adapter string from §9.9 (confirming a hardware adapter rather than SwiftShader or Mesa Lavapipe).
3. The five granted limits from §9.9.
4. The execution class, tier, and `BrowserClassSDispatchPlan` (`DESIGN.md` §1.6.4).
5. The measured `h` for the run — not a target, not a default.
6. The model checkpoint named in full.

On the Linux x86_64 discrete-GPU workstation ([`hardware.md`](hardware.md) §2.2), browser and WebGPU
benchmarks run against `AMD Radeon Pro W6400 (RADV NAVI24)` (Mesa `26.1.6` RADV Vulkan `1.4.354`, Google
Chrome `158.0.8127.36`); see [`roadmap/TODO_benchmarks.md`](roadmap/TODO_benchmarks.md) for measured runs.

### 12.3 The benchmark runner

```bash
flm bench browser --model models/qwen3.5-0.8b
# or end-to-end headless Chrome OPFS/WebGPU script:
npx -y tsx scripts/test_browser_e2e.ts
```

`flm bench browser` (`crates/flm-cli/src/cmd/bench/browser.rs`, `L179.E`) enforces a real checkpoint and a
hardware GPU adapter by default (failing loudly when only software adapters are available unless explicit
synthetic opt-in is passed), while `scripts/test_browser_e2e.ts` drives headless Chrome OPFS transfers and
WebGPU dispatches.

**Measured on `AMD Radeon Pro W6400 (RADV NAVI24)` (`wgpu` over Mesa `26.1.6` RADV Vulkan `1.4.354`, Google Chrome `158.0.8127.36`, Linux x86_64 workstation, `2026-11-23`):**

- `flm bench browser --model models/qwen3.5-0.8b --backend wgpu --live-probe --json`: `R = 3,686.73 MB/s`, `r_upload_latency = 1.08 ms`, `h = 100.0%`, `e2e_roundtrip = 1,471.14 ms` (`peak_rss = 579,820 kB`); full decode `211.59 tok/s` prefill / `78.12 tok/s` decode (`p50 = 12.77 ms`, `peak_gpu = 499.2 MB`, 11-chunk `README.md` `ppl = 7.9120` matching Vulkan `7.9120` within `0.00046%`).
- `flm bench browser --model models/edge0-8b --backend wgpu --slots 256 --json`: `R = 4,506.64 MB/s`, `r_upload_latency = 71.89 ms`, `h = 31.79%`, `e2e_roundtrip = 3,025.40 ms`; `Class S` `368`-slot `StreamMode::SoftMiss` achieves `32.22 tok/s` decode (`p50 = 29.04 ms`, `peak_gpu = 1,121.2 MB`) vs `8.38 tok/s` (`p50 = 116.90 ms`) under `StreamMode::Verify` (`3.84×` speedup; see [`roadmap/TODO_benchmarks.md`](roadmap/TODO_benchmarks.md) `B.12`, `B.26`, and §N).

---

## 13. OPFS checkpoint persistence and reload survival

`flm-web` stores multi-shard weights in the Origin Private File System
(`navigator.storage.getDirectory()`) and requests persistent storage
(`navigator.storage.persist()`, `crates/flm-web/src/quota.rs:194`) so that downloaded checkpoints are
not evicted by origin quota management.

### 13.1 Checkpoint verification and tracking

To track which shards have been downloaded and verified, `flm-web` writes a manifest named
`.flm_verified.json` into the OPFS directory, recording the verified SHA-256 digests and byte
lengths of all checkpoint shards.

### 13.2 Detection and reload survival

On reload, all in-memory references (`DownloadManager`, `CapabilityProbe` handles) are destroyed. On the
next load the engine queries OPFS for the required shards and validates them against
`.flm_verified.json`. Because sync-handle metadata reads are inexpensive, `check_model_ready` /
`check_manifest_presence_and_quota` detect a verified model without network traffic, and the download
logic skips re-fetching. `SafeTensors` / `ShardedSource` handles are then opened directly against OPFS.

> [!NOTE]
> The size-equality fast path is in the download loop itself: `query_opfs_file_size` compared against
> `artefact.size_bytes` (§9.5) short-circuits before any request is issued. Digest re-verification on
> every load would cost a full re-read of 4.5 GB, so the digest is trusted from
> `.flm_verified.json` and re-checked only on an explicit repair action.

### 13.3 Manual verification via DevTools

1. Open the application and let the model download to 100%.
2. Open DevTools (F12).
3. **Application → Storage → Origin Private File System**.
4. The weights, config files and `.flm_verified.json` should be listed.
5. Reload the page.
6. Network tab: no `.safetensors` request should appear.
7. Application log: the model loads with 0 bytes transferred.

### 13.4 Automated verification

```bash
CARGO_BUILD_JOBS=4 cargo test -p flm-web --test test_opfs_reload_survival -- --test-threads=2
```

> [!IMPORTANT]
> `crates/flm-web/tests/test_opfs_reload_survival.rs` is `#![cfg(not(target_arch = "wasm32"))]` (host
> stand-in unit coverage). Dedicated-Worker OPFS persistence across handles and reloads is covered in
> headless Chrome by `crates/flm-web/tests/test_l181c_opfs_multiplexer.rs`,
> `crates/flm-web/tests/test_l181c_chat_store_and_rpc.rs`, and `crates/flm-web/tests/test_wasm_browser.rs`
> (`python3 scripts/test_web.py`), plus Playwright reload checks in `tests/web_e2e/specs/`.

---

## 14. Open contradictions and follow-ups

1. **`docs/coprocessor.md`** formerly carried an empty-string SHA-256 digest in an example manifest (now
   replaced with `<sha256sum ...>`).
2. **`crates/flm-web/tests/test_probe.rs` and `crates/flm-web/tests/test_manifest.rs`** use fixed dummy
   64-hex digests purely as test fixtures; production manifests must always compute real file hashes (§9.2).
3. **Checkpoint size reconciliation.** On disk, `models/edge0-8b/model.safetensors` is `4,508,697,328` B
   plus `lora_edge0_8b.safetensors` (`16,416,768` B), `prerouter_edge0_8b.safetensors` (`38,805,504` B),
   and `tokenizer.json` (`12,205,732` B) = `4,576,125,332` B (`4.58 GB` decimal / `4.26 GiB` binary); older
   docs quoting `4.63 GB` predate the current packed checkpoint.
4. **`DESIGN.md` `maxStorageBufferBindingSize = 128 MiB`** matches the W3C WebGPU default table (§3.6);
   `MultiChunkSlotPool` splits larger slot pools across multiple bindings and supports
   `DecodeReplayCache` (`L180.C`).
5. **`gpu_compute::wgpu` vs `gpu_compute::vulkan`.** Browser async submission (`SubmissionWaitFuture` in
   `crates/gpu-compute/src/wgpu/submission.rs`), async readback (`enqueue_read` / `poll_read` in
   `crates/gpu-compute/src/wgpu/device/mod.rs`, with synchronous `read_bytes` returning `DeviceError::Backend` on
   `wasm32`), and dynamic uniform-ring slot retirement live in `crates/gpu-compute/src/wgpu/` (compiled under
   `feature = "wgpu"`), keeping `gpu_compute::vulkan` strictly `cfg(not(target_arch = "wasm32"))`.

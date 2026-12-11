# The in-browser engine — data plane, readback and layering

> [!IMPORTANT]
> This document is the engine-internals half of [`docs/web.md`](../web.md), split out because the
> combined file exceeded the repository's file-length limit. **Section numbers are deliberately
> preserved**: §3, §5, §6 and §7 here are the same §3, §5, §6 and §7 that `docs/web.md` refers to, so a
> cross-reference written as "§3.6" resolves against this file.
>
> `docs/web.md` retains the browser-facing material: current state (§1), the capability probe (§2), the
> architectural overview (§4), server headers (§8), the manual runbook (§9), test coverage (§10),
> browser compatibility (§11), measurements (§12), OPFS persistence (§13) and open contradictions (§14).
>
> Conventions are the same: **[Specified]** is an intention, **[UNVERIFIED]** is a number this
> repository cannot substantiate, **[Pending …]** needs hardware absent from this host.

---

## 3. The wasm 4 GiB question — settled

This section exists because the question "should we shard the checkpoint in Flutter/TypeScript, or
preprocess it server-side, so that wasm can handle it?" has been asked repeatedly and answered
inconsistently. The answer is below, with the reasoning, so it does not have to be re-litigated.

### 3.1 What the 4 GiB cap actually applies to

wasm32 linear memory is addressed by 32-bit pointers. The cap is **4 GiB of wasm linear memory**. It is
not a cap on:

- **GPU buffers.** A `GPUBuffer` lives in driver/VRAM allocations. Its contents are never addressable
  from wasm linear memory, so they are not counted against it.
- **OPFS files.** An OPFS file is bytes on the user's disk. `FileSystemSyncAccessHandle.read()` copies a
  requested range into a buffer you supply; the file's total size is irrelevant to the address space.
- **JS `ArrayBuffer`s.** These live in the JavaScript heap, which is not wasm linear memory.

Consequence: a 4.5 GB checkpoint is not, by itself, a wasm problem. It becomes one the moment the bytes
are routed _through_ wasm linear memory.

### 3.2 Sharding the checkpoint file does not fix the limit

Splitting `model.safetensors` into N files changes nothing about the address space, because the address
space was never asked to hold the whole file. What determines wasm memory use is the size of the
**staging buffer**, not the size of the source file. A 1-byte staging buffer streaming a 4.5 GB file
uses 1 byte of linear memory.

Sharding also does not improve throughput. The bytes still traverse the same disk, the same copy, and
the same `writeBuffer` call. It adds: N file handles, N open/close round trips, N places for a partial
write to leave inconsistent state, and a manifest that must stay in sync with the tensor index.

> [!WARNING]
> **Sharding for download resumability is a different, legitimate concern and must not be conflated with
> this one.** A CDN that terminates connections, a server that mishandles `Range` on very large objects,
> or a user on a metered link all argue for splitting the _download_ into pieces. That argument is about
> transfer reliability and is settled independently — and note that the resume path
> (`crates/flm-web/src/download/mod.rs:498-549`) already resumes a single large file from its OPFS size, so
> the reliability argument is weaker than it looks. Whatever is decided for download shape, it has no
> bearing on the 4 GiB cap.

### 3.3 Server-side preprocessing does not fix it either

Re-packing the checkpoint server-side (re-ordering experts, aligning bundles, pre-splitting per layer) is
worthwhile for I/O locality — that is the re-packing work already discussed for the native streaming
path. It is not a remedy for the address space, for exactly the reason in §3.2: the address space is a
function of the _staging strategy_, not the file layout.

### 3.4 The preferred data plane: one copy

```mermaid
flowchart LR
    OPFS["OPFS file<br/>FileSystemSyncAccessHandle"] -->|"read(range) into ArrayBuffer"| AB["JS ArrayBuffer<br/>(JS heap)"]
    AB -->|"queue.writeBuffer(dst, off, view)"| VRAM["GPUBuffer (VRAM)"]
    WASM["Rust/wasm control plane<br/>u64 offsets, lengths, slot ids"] -.->|"issues offsets, never bytes"| AB
    WASM -.->|"dispatch order"| VRAM
```

The exact call sequence, in the Worker:

```ts
// One-time, at load:
const root = await navigator.storage.getDirectory();
const fh = await root.getFileHandle("model.safetensors");
const access = await fh.createSyncAccessHandle(); // Worker-only API

// Per expert bundle. `plan` comes from Rust/wasm and carries u64 offsets.
const staging = new Uint8Array(BUNDLE_BYTES); // 1_327_104 for flm-8b, see §7
const read = access.read(staging, { at: Number(plan.fileOffset) });
if (read !== BUNDLE_BYTES) throw new Error(`short read: ${read}`);

device.queue.writeBuffer(
  slotArena, // GPUBuffer created once, see §3.6
  Number(plan.slotByteOffset), // destination offset, multiple of 4
  staging, // source: a JS-heap ArrayBuffer view
  0, // source offset
  BUNDLE_BYTES, // source length
);
```

That is **one copy** (disk → `ArrayBuffer`) plus the driver's own upload, which `writeBuffer` performs
out of a queue-owned staging allocation. The bytes never enter wasm linear memory.

The alternative — `OpfsSource::read_exact_at` into a Rust `Vec<u8>`, then
`wgpu::Queue::write_buffer(&self, buffer, offset, data)` from wasm — costs a **second** copy (linear
memory → JS heap, performed by the `wasm-bindgen` boundary) and reintroduces the 32-bit width problem of
§3.7. It is the path the current `OpfsSource` takes, which is correct for the native build and wrong for
the browser data plane.

> [!NOTE]
> `writeBuffer`'s destination offset and size must both be multiples of 4 (WebGPU validation). The
> expert bundle geometry satisfies this by construction: every component size in
> `crates/flm-stream/src/store.rs:14-56` is a multiple of 4,096.

### 3.5 Control plane in Rust, data plane in TypeScript

| Plane       | Owner             | Carries                                                                                                        | Width         |
| ----------- | ----------------- | -------------------------------------------------------------------------------------------------------------- | ------------- |
| **Control** | Rust → wasm       | file identity, `u64` byte offsets, `u64` lengths, slot index, layer/expert ids, dispatch order, barrier points | `u64` / `u32` |
| **Data**    | TypeScript glue   | the bytes                                                                                                      | `ArrayBuffer` |
| **Results** | TypeScript → Rust | sampled token id, router top-k indices (small, `u32`), timing counters                                         | `Int32Array`  |

**[Specified] The control-plane interface.** `flm-web` exposes a plan object rather than a byte-moving
API:

```rust
/// One staged upload. Emitted by the residency policy, consumed by the TS data plane.
#[wasm_bindgen]
pub struct UploadPlan {
    /// Index into the manifest's artefact list.
    artefact: u32,
    /// Byte offset of the bundle inside that artefact. 64-bit on every target.
    file_offset: u64,
    /// Always `BUNDLE_BYTES` for an expert bundle; explicit so KV pages can reuse the type.
    length: u64,
    /// Destination slot in the arena.
    slot: u32,
    /// Destination byte offset inside the arena buffer, `slot * slot_stride`.
    slot_byte_offset: u64,
}

#[wasm_bindgen]
impl UploadPlan {
    /// `u64` crosses the boundary as a JS `BigInt`; the TS side narrows once, at the call site.
    #[wasm_bindgen(getter)] pub fn file_offset(&self) -> u64 { self.file_offset }
    #[wasm_bindgen(getter)] pub fn slot_byte_offset(&self) -> u64 { self.slot_byte_offset }
}
```

Invariant **CP-1**: no function in the browser data path accepts or returns `&[u8]` of bundle size
across the wasm boundary. Enforced by review plus the acceptance test in §11 (FLM-WEB-3).

### 3.6 The limits that genuinely force splitting — at binding granularity

These are per-**binding** and per-**buffer** limits, not per-file limits. They are the reason the arena
must be chunked, and they are unrelated to §3.1.

| Limit                               | Spec default                    | Source                                                                                            |
| ----------------------------------- | ------------------------------- | ------------------------------------------------------------------------------------------------- |
| `maxStorageBufferBindingSize`       | **134,217,728 bytes (128 MiB)** | [Cited: W3C WebGPU spec, §3.6.2 "supported limits" table, <https://www.w3.org/TR/webgpu/#limits>] |
| `maxBufferSize`                     | **268,435,456 bytes (256 MiB)** | [Cited: same table]                                                                               |
| `maxStorageBuffersPerShaderStage`   | 8                               | [Cited: same table]                                                                               |
| `maxComputeInvocationsPerWorkgroup` | 256                             | [Cited: same table]                                                                               |
| `minStorageBufferOffsetAlignment`   | 256 bytes                       | [Cited: same table]                                                                               |

> [!NOTE]
> These are the **spec defaults**, which is what an adapter is guaranteed to offer without
> `requestDevice({ requiredLimits })`. Chrome's _supported_ maxima are higher on most desktop adapters
> and must be requested explicitly and then re-read from the granted device. The repository already
> assumes 128 MiB as the default in `crates/flm-web/tests/test_probe.rs:191` and `DESIGN.md:475`.
> **[UNVERIFIED]** for this host: no browser adapter enumeration was performed here, because the machine
> has no GPU. The runbook step that records the real granted limits is §9.9.

**Splitting strategy.** Let `S = min(granted maxStorageBufferBindingSize, granted maxBufferSize)`.

1. **Expert arena.** Slot stride is `BUNDLE_BYTES = 1_327_104` (`crates/flm-stream/src/store.rs:14`).
   Slots per arena chunk is `floor(S / 1_327_104)`. At the 128 MiB default that is **101 slots per
   chunk** (101 × 1,327,104 = 134,037,504 ≤ 134,217,728). The slot pool is therefore a _vector of
   arena buffers_, and a `SlotId` decomposes as `(chunk = id / slots_per_chunk, index = id % slots_per_chunk)`.
2. **Bind-group implication.** A kernel binds **one** arena chunk at a time plus a `u32` push-equivalent
   offset. This is already how the native slot pool binds (`crates/flm-stream/src/slots.rs:253-286`:
   `slot_offset`, `slot_slice`), so the change is the chunk index, not the addressing model.
3. **Gathering across chunks.** A decode step whose 8 experts land in different chunks must either
   (a) issue one dispatch per chunk and accumulate, or (b) constrain the residency policy so that a
   layer's admitted experts share a chunk. **(a) is the specified behaviour**; (b) is an optimisation
   that must not be assumed, because it biases eviction and would corrupt the hit-rate measurement.
4. **Embedding and LM head.** `vocab_size` is 157,184 (`models/edge0-8b/config.json:` field
   `vocab_size`) × `hidden_size` 1536. At 4-bit that is ~120.7 MB of packed weight, which fits under a
   128 MiB binding but leaves no headroom for scales and biases in the same buffer. They must be
   separate bindings, which the ≤ 8-binding budget permits.

### 3.7 The 32-bit width defect (not a capacity defect)

```text
crates/flm-safetensors/src/source.rs:13:    fn len(&self) -> usize;
crates/flm-safetensors/src/source.rs:29:    fn read_exact_at(&self, offset: usize, buf: &mut [u8]) -> Result<()>;
crates/flm-safetensors/src/source.rs:34:    fn slice(&self, range: Range<usize>) -> Result<&[u8]>;
```

On wasm32 `usize` is 32 bits. A safetensors archive larger than 4 GiB — which `model.safetensors` is,
at **4,508,697,328 bytes** on this host ([Measured] `ls -l models/edge0-8b/model.safetensors`) — has
tensor offsets that exceed `u32::MAX`. The header parser reads those offsets as `u64` from JSON and then
narrows them to `usize`.

This is an **arithmetic-width bug**: the truncation is silent, it produces a _valid-looking_ smaller
offset, and the read then succeeds against the wrong bytes. The failure mode is not an error; it is a
model that emits fluent nonsense. It is not fixed by sharding the file (a shard boundary does not change
the type), and it is not fixed by more memory.

**[Specified] fix (FLM-WEB-2).** Widen the trait:

```rust
pub trait ByteSource: Send + Sync + Debug {
    fn len_u64(&self) -> u64;
    fn read_exact_at_u64(&self, offset: u64, buf: &mut [u8]) -> Result<()>;
    fn slice_u64(&self, range: Range<u64>) -> Result<&[u8]>;   // native/mmap only
}
```

`OpfsSource` already carries the 64-bit path — `total_bytes: u64`
(`crates/flm-web/src/source.rs:15`) and `read_exact_at_u64`
(`crates/flm-web/src/source.rs:56`) — so the defect is confined to the trait and to `MmapSource`, whose
`usize` is 64-bit on every native target and therefore unaffected at runtime.

**Acceptance test:** construct a synthetic safetensors archive whose header declares a tensor at offset
`0x1_0000_0100` (> 4 GiB) backed by a sparse file, compile the test for
`wasm32-unknown-unknown`, and assert the read returns the correct bytes rather than the bytes at
`0x0000_0100`. A test that only runs on a 64-bit host cannot catch this.

---

## 5. Blocker A — async readback, and the redesign `read_bytes` needs (Resolved via `read_bytes_async`)

### 5.1 Historical baseline before `read_bytes_async`

```rust
// crates/gpu-compute/src/wgpu/buffer.rs:224-228
#[cfg(target_arch = "wasm32")]
{
    Err(DeviceError::Backend {
        message: "synchronous read_bytes is unsupported on wasm32".to_owned(),
    })
}
```

```rust
// crates/gpu-compute/src/wgpu/submission.rs:68-72
#[cfg(target_arch = "wasm32")]
{
    self.completed = true;
    Ok(())
}
```

```rust
// crates/gpu-compute/src/wgpu/submission.rs:91-93
#[cfg(target_arch = "wasm32")]
{
    Ok(true)
}
```

`wait()` claims completion without waiting and `is_complete()` claims completion without checking. On
native both call `device.poll(...)` (`crates/gpu-compute/src/wgpu/submission.rs:56-66`, `:81-88`). The wasm
arms are not a partial implementation — they are an assertion that is false. Any code that reads a
buffer after `wait()` on wasm32 reads whatever was there before the dispatch, and the only reason this
has not produced a visible corruption is that `read_bytes` refuses to run at all (the guard at
`crates/flm-web/src/backend/mod.rs:133-141` is `#[cfg(not(target_arch = "wasm32"))]`).

### 5.2 Why this is structural, not a missing feature

WebGPU readback is `GPUBuffer.mapAsync()`, which resolves on the event loop. A Worker can block with
`Atomics.wait`, but blocking the Worker prevents the event-loop turn that would resolve the mapping:
the naive port deadlocks rather than being slow. There is no synchronous readback primitive in WebGPU
to implement `read_bytes` against. The engine's assumption — "the host can read a GPU buffer inside a
synchronous function" — is therefore the thing that must change.

### 5.3 The redesign

**[Specified]** Split the `ComputeDevice` readback contract into a two-phase, poll-based form that both
backends can satisfy:

```rust
/// A readback in flight. Created by `enqueue_read`, resolved by the platform driver.
pub struct ReadbackTicket(u64);

pub trait ComputeDevice {
    /// Copy `len` bytes from `src` at `offset` into a device-owned readback staging buffer and
    /// return a ticket. Never blocks on either target.
    fn enqueue_read(&self, src: &dyn DeviceBufferRef, offset: u64, len: u64)
        -> Result<ReadbackTicket, DeviceError>;

    /// Non-blocking. `Ok(None)` means "not yet"; the caller must yield.
    /// Native: polls the fence. Wasm: checks whether the `mapAsync` promise has settled.
    fn poll_read(&self, ticket: ReadbackTicket, out: &mut [u8])
        -> Result<Option<usize>, DeviceError>;

    /// Native-only convenience, retained so the native decode loop is unchanged.
    /// Must be `#[cfg(not(target_arch = "wasm32"))]` at the trait-impl level, not a runtime error.
    #[cfg(not(target_arch = "wasm32"))]
    fn read_bytes_blocking(&self, src: &dyn DeviceBufferRef, offset: u64, out: &mut [u8])
        -> Result<(), DeviceError>;
}
```

Rules this imposes:

1. **`WgpuSubmission::wait()` on wasm32 must return a typed error, not `Ok(())`.** A no-op that reports
   success is worse than an unimplemented one. Proposed variant:
   `DeviceError::Unsupported { operation: "blocking submission wait", target: "wasm32" }`.
2. **`is_complete()` on wasm32 must return the real state** by tracking an `onSubmittedWorkDone()`
   promise, or return the same typed error. `Ok(true)` unconditionally is a correctness hazard.
3. **Zero Per-Layer `mapAsync` Stalls in Browser `Class S` (`StreamMode::SoftMiss` Single-Submission & Windowed `Verify`, `Track L103.B`)**:
   - **Why per-layer `mapAsync` fails in WebGPU**: Unlike native Vulkan `HOST_CACHED` mapped memory (`L100.C.3`), WebGPU forbids CPU/JS reads of a `GPUBuffer` without `queue.submit()` + `await staging.mapAsync(GPUMapMode.READ)`. Stopping after each of the 23 MoE layers to check `miss_mask` forces **23 Dawn IPC + browser event-loop turns per token (`20–35 ms/token` floor)** even when `miss_mask == 0`!
   - **Default Browser `Class S` Path (`StreamMode::SoftMiss`, `1` Submission & `1` `mapAsync` per Token)**:
     - All 24 layers + `lm_head` + `sample_reduce` + `DeviceBatchedPrerouter` record into **one single `GPUCommandBuffer` per token**.
     - In `router_resolve_slots.tmpl.wgsl`, any non-resident slot maps to `pool.overflow_slot_id()` (Trap T8 zeroed slot). Because naive $\ell_1$ weight renormalization ($\tilde{w}_i = w_i / \sum_{j \in \text{hit}} w_j$) inflates activation variance $\propto (\sum_{\text{hit}} w_i^2)/(\sum_{\text{hit}} w_i)^2$ when $1 \le m < k$ experts miss and collapses to zero when all $k=8$ miss, `SoftMiss` applies **Shared-Expert Variance-Preserving Residual Compensation**:
       $$y_{\text{MoE}}(x) = E_{\text{shared}}(x) \cdot \left(1 + \alpha_{\text{layer}} \sum_{j \notin \text{hit}} w_j\right) + \beta_{\text{hit}} \sum_{j \in \text{hit}} w_j E_j(x), \qquad \beta_{\text{hit}} = \sqrt{\frac{\sum_{j=1}^k w_j^2}{\sum_{j \in \text{hit}} w_j^2 + \epsilon}}$$
       Since `E_shared(x)` (`shared_experts`) is permanently resident on every MoE layer in `edge0-8b` and `edge0-35b`, scaling `E_shared(x)` by $(1 + \alpha_{\text{layer}} M_{\text{miss}})$ while scaling the hit subset by $\beta_{\text{hit}}$ preserves both the first moment and $\ell_2$ activation variance across all 23 MoE layers even when $m = 8$ on cold start.
     - Each layer appends `{ miss_mask, indices[0..8] }` (`36 B/layer`) into an **832-byte Token Routing Summary (`23 × 36 B + 4 B token_id`)**.
     - At the **single `AwaitToken` `mapAsync`**, the Worker reads the `4 B` token ID + `828 B` summary and immediately streams all missed experts $\bigcup_l \mathcal{M}_l$ from OPFS into `MultiChunkSlotPool` before token $t+1$ begins (`1` `mapAsync`/token, **never 23**).
   - **Bit-Exact Browser `StreamMode::Verify` Path (`3` Window Submissions per Token)**:
     - When bit-exact `Verify` parity is requested on WebGPU, MoE layers are grouped into **3 speculative windows** (`1..7`, `8..15`, `16..23`) that checkpoint `h_a` (`6 KiB`) + `kda_state` at window entry and OR `window_miss_mask |= layer_miss_mask`. When `window_miss_mask == 0`, an entire 8-layer window completes in `1` `mapAsync` (`3` per token instead of `23`); only when `window_miss_mask != 0` does the Worker repair the earliest missed layer $l^_$ and replay from $l^_$'s checkpoint.
4. **The native path keeps its blocking call** so that [`docs/design/application_surface.md`](application_surface.md) §15.4's no-`.await`-in-native-decode
   rule survives unchanged.

**Acceptance test:** `crates/gpu-compute/tests/` gains a readback test that runs on both native and
`wasm32` (`wasm-pack test --headless --chrome`): dispatch a kernel that writes a known pattern, then
assert `poll_read` eventually yields that pattern. On wasm32 the test must fail today because
`wait()` lies; it must pass after the redesign.

---

---

### 5.4 Execution-model constraints the `SoftMiss` / windowed `Verify` redesign must respect

Verified against the tree on 2026-09-23 (`L103.B.1` review); each rule names the code fact it follows from.

1. **The Worker is single-threaded.** Nothing in `app/web`, `crates/flm-web`, `scripts/` or the `justfile` sets
   `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy`, so there is no `SharedArrayBuffer`, no Wasm
   atomics and no `wasm-bindgen-rayon`; `IoPool` runs in its sequential mode. The only latency levers are
   therefore (a) fewer `mapAsync` round-trips per token, (b) fewer OPFS reads per miss and (c) overlapping the OPFS
   read for token $t+1$ with the GPU work of token $t$ — never a second CPU thread.
2. **No mid-token readback on `WgpuDevice`.** The `UploadTimelineGate` mailbox is attached only under
   `cfg(feature = "vulkan")` after a downcast to `vulkan::Context` (`crates/flm-engine/src/state_machine/sync.rs`),
   so on wgpu — the browser, and iOS once `L111.A.2` lands — every GPU-to-host signal arrives in the single
   end-of-token `TokenRoutingSummary` readback. `L103.D.1`'s early candidates (`CASCADE_M_EARLY_TOP_K` per cascade
   layer, `crates/flm-model/src/modules/prerouter/cascade.rs`) ride in that buffer as an appended section, not in
   a second readback.
3. **The `Verify` window count is adaptive, not `3`.** Checkpointing a window costs a device-to-device copy of
   `h_a` (`6 KiB`) plus the active `kda_state` per checkpointed layer, and the right count depends on the measured
   miss rate: `1` window (the whole token) once `miss_mask == 0` has held for the previous $N$ tokens, `3` under
   moderate miss rates, per-layer only while the cache is warming up. Hard-coding `3` optimizes one point of the
   curve.
4. **WebGPU limits are floors, not targets.** `crates/gpu-compute/src/wgpu/limits.rs` enforces the WebGPU default
   of `16 KiB` `maxComputeWorkgroupStorageSize`; a kernel that wants more (`L110.C.1`'s chunkwise WY, whose
   `64 × 64` `f32` block alone is `16 KiB`) must carry a `chunk_size = 32` variant selected from the probed limit.
   naga 30 already parses `dot4I8Packed` (`L110.A.2`), so the integer-dot path needs a
   `packed_4x8_integer_dot_product` capability probe to know whether the hardware path was taken, not a polyfill.
5. **Quality is gated by perplexity, not by norm ratios alone.** `SoftMiss`'s $\ell_2$-ratio acceptance
   (`L103.B.1`) bounds energy, not meaning; `L111.A.4` adds `flm eval --ppl` so `SoftMiss`, speculative decoding
   (`L110.E.1`) and bit-plane splitting (`L103.F.1`) are accepted against a perplexity delta on a fixed corpus.

---

## 6. Layering — Unified `crates/gpu-compute` (`vulkan` vs `wgpu`) & Zero-Copy-Paste Engine Sharing

`crates/gpu-compute` unifies the device seam traits (`ComputeDevice`, `DeviceBuffer`, `CommandRecorder`) and the `gpu_compute::vulkan` and `gpu_compute::wgpu` backends into a single workspace crate:

- Native Vulkan (`gpu_compute::vulkan`, `ash`, `libc`) is strictly target-gated behind `[target.'cfg(not(target_arch = "wasm32"))'.dependencies]` and `#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]`.
- WebGPU (`gpu_compute::wgpu`) and the backend-neutral `ComputeDevice` / `DeviceBuffer` / `ExternalMemoryStreamer` traits compile on both native and `wasm32-unknown-unknown`.
- `scripts/check_layering.py` enforces that `wasm32-unknown-unknown` dependency trees (`flm-web`, `flm-ffi`, `flm-engine --no-default-features`) never pull `ash` or native Vulkan symbols.

### 6.1 What this implies

By depending on `gpu-compute` (`default-features = false, features = ["wgpu"]` on `wasm32`, and `features = ["vulkan", "wgpu"]` on native), `flm-ops`, `flm-stream`, `flm-model`, and `flm-engine` share **one single engine implementation** across Vulkan and WebGPU:

| Option                                                                  | Consequence                                                                                                                                                                                       | Verdict                                                    |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| **A. Unified `crates/gpu-compute` with `vulkan` gated off on `wasm32`** | `flm-ops`, `flm-stream`, `flm-model`, and `flm-engine` compile for `wasm32-unknown-unknown` against `gpu_compute::ComputeDevice` and `gpu_compute::wgpu`. Zero duplicated decode loops or shaders | **Chosen & Landed.** Keeps one engine across all platforms |
| **B. Duplicate a browser engine inside `flm-web`**                      | Two decode loops; the `layer.py` failure mode docs/design/gpu_and_streaming.md §7.4 exists to prevent                                                                                             | Rejected                                                   |
| **C. Relax the layering gate**                                          | The gate exists to stop a Vulkan symbol reaching wasm. Relaxing it converts a build error into a runtime error in a browser                                                                       | Rejected                                                   |

**[Specified] Option A acceptance test:**
`cargo check -p gpu-compute -p flm-ops -p flm-stream -p flm-model -p flm-engine --no-default-features --features wgpu --target wasm32-unknown-unknown` succeeds with 0 warnings, and `python3 scripts/check_layering.py` passes (FLM-WEB-1).

---

---

## 7. Per-token expert traffic, and what it means for a browser

`DESIGN.md` §1.6.2 gives the equation:

$$\text{bytes/token} = (1 - h)\times k \times B \times L_{\text{moe}}$$

Derived here from the authoritative configs (`models/edge0-8b/config.json` and
`models/edge0-35b/config.json`, matching `ModelSpec::expert_bundle_bytes` in `crates/flm-common/src/spec/expert_bundle.rs`):

| Quantity                    | `flm-8b`                                          | `flm-35b`                                                    |
| --------------------------- | ------------------------------------------------- | ------------------------------------------------------------ |
| `hidden_size`               | 1536 (`models/edge0-8b/config.json:20`)           | 2048 (`text_config.hidden_size`)                             |
| `moe_intermediate_size`     | 512 (`models/edge0-8b/config.json:30`)            | 512 (`text_config.moe_intermediate_size`)                    |
| `num_experts`               | 128 (`models/edge0-8b/config.json:39`)            | 256 (`text_config.num_experts`)                              |
| `num_experts_per_tok` (`k`) | 8 (`models/edge0-8b/config.json:40`)              | 8 (`text_config.num_experts_per_tok`)                        |
| `num_hidden_layers`         | 24 (`models/edge0-8b/config.json:41`)             | 40 (`text_config.num_hidden_layers`)                         |
| `first_k_dense_replace`     | 1 (`models/edge0-8b/config.json:15`)              | absent — every layer is MoE                                  |
| `L_moe`                     | **23** (= 24 − 1)                                 | **40** (40 layers carry `mlp.gate` in `quantization_config`) |
| quantisation                | 4-bit, group 64 (`quantization.bits/group_size`)  | 4-bit, group 64 (`quantization_config.bits/group_size`)      |
| Bundle `B`                  | **1,327,104 B** = 3 × (393,216 + 24,576 + 24,576) | **1,769,472 B** = 3 × (524,288 + 32,768 + 32,768)            |
| Traffic at `h = 0`          | 244,187,136 B = **232.88 MiB/token**              | 566,231,040 B = **540.00 MiB/token**                         |
| Traffic at `h = 0.99`       | **2.33 MiB/token**                                | **5.40 MiB/token**                                           |
| All routed experts resident | **3.639 GiB**                                     | **16.875 GiB**                                               |
| One layer's experts         | 162.0 MiB                                         | 432.0 MiB                                                    |

The `flm-8b` bundle figure is corroborated in-tree: `crates/flm-stream/src/store.rs:14` declares
`BUNDLE_BYTES = 1_327_104` and `crates/flm-stream/tests/test_real_checkpoint.rs:53` asserts it against a
real checkpoint.

**Arithmetic check on the brief's figures.** The 8B numbers (233 MiB at h=0, 2.3 MiB at h=0.99,
3.64 GiB resident) reproduce. The 35B figure "~566 MB/token cold" also reproduces — 566,231,040 bytes —
and is 540 MiB, not 566 MiB; the two units differ by 5.5% and the doc states both.

> [!CAUTION]
> **`h` has never been measured.** It was a hardcoded `0.9375` literal in a benchmark report.
> `crates/flm-stream/src/residency_tickets.rs:264` (`StreamingMetrics::hit_rate`) computes it at runtime, and
> `crates/flm-stream/src/tuning.rs` defines static pool/prefetch bounds — policy inputs, not measurements. Every
> statement below about browser feasibility, slot-pool size, or tok/s is **conditional on an unmeasured
> `h`** and may not be quoted as a capacity claim (`DESIGN.md:104-108`).

### 7.1 The browser feasibility bound, stated as a formula and not as a number

Given a measured effective OPFS→VRAM bandwidth `R` (bytes/s), measured end to end in a browser, the
I/O-bound ceiling is:

$$\text{tok/s}_{\max} = \frac{R}{(1 - h)\,k\,B\,L_{\text{moe}}}$$

For `flm-8b` this is `R / 244,187,136` at `h = 0` and `R / 2,441,871` at `h = 0.99`. Both `R` and `h`
are **[Pending Physical GPU Target]**. The entry gate in
[`docs/design/gpu_and_streaming.md`](gpu_and_streaming.md) §21.9 exists to obtain `R`; TODO
L39.1 exists to obtain `h`. Until both exist, this document publishes the formula and no evaluation of
it.

### 7.2 Slot-pool sizing in the browser

Slots per arena chunk is `floor(S / BUNDLE_BYTES)` from §3.6 — 101 at the 128 MiB default. Total pool
size is a policy decision that depends on `h`, so:

| Tier (DESIGN §1.6.3) | Chunks | Slots | Resident fraction of 2,944 expert bundles | Justification                                                           |
| -------------------- | ------ | ----- | ----------------------------------------- | ----------------------------------------------------------------------- |
| T0                   | 1      | 101   | 3.4%                                      | Smallest pool that holds one layer's top-k for 12 layers simultaneously |
| T1                   | 4      | 404   | 13.7%                                     | **[Specified]**, conditional on `h`                                     |
| T2                   | 16     | 1,616 | 54.9%                                     | **[Specified]**, conditional on `h`                                     |
| T3 / class R         | 30     | 3,030 | 100% (2,944 needed)                       | 3.639 GiB of arena; requires an adapter that grants it                  |

The "2,944" figure is `128 experts × 23 MoE layers` from §7. None of the T1/T2 rows may be presented as
a recommendation until `h` is measured on the browser path.

---

## 8. The Ideal Browser Data Plane: Zero-Wasm-Heap Direct-to-VRAM Streaming, `MultiChunkSlotPool`, & Browser-Native Model Acquisition

### 8.1 Why Wasm 32-bit Linear Memory Must Never Touch Model Weights

WebAssembly (`wasm32-unknown-unknown`) has native 64-bit integer (`i64` / Rust `u64`) registers and arithmetic instructions (`i64.add`, `i64.mul`), so 64-bit byte offsets inside multi-gigabyte checkpoints (`4.63 GiB` for `flm-8b`, `~21 GiB` for `flm-35b`) are computed natively in Rust without overflow once `flm_safetensors::ByteSource` uses `u64` offsets (§3.7).

However, **Wasm linear memory pointers (`usize` / `&[u8]`) are strictly 32-bit (`4 GiB` ceiling)**. Routing MoE expert bundles (`1.33 MiB` on 8B, `1.77 MiB` on 35B) through Wasm linear memory (`OPFS -> JS ArrayBuffer -> Wasm Vec<u8> -> JS GPUBuffer`) incurs two fatal penalties:

1. **Triple-Copy Bandwidth Collapse**: Every streamed expert is copied from disk into a JS `Uint8Array`, copied a second time across the `wasm-bindgen` boundary into Wasm linear memory, and copied a third time by `queue.writeBuffer` from Wasm memory into Dawn/WebGPU IPC shared memory.
2. **Wasm Heap Fragmentation & OOM**: Allocating transient multi-megabyte buffers inside Wasm linear memory fragments the 32-bit address space and risks hitting browser tab OOM limits.

**[Specified] The Zero-Wasm-Heap Direct-to-VRAM Architecture (`ExternalMemoryStreamer` + `MappedGpuStagingRing` + `UploadBatchPlan` + `MultiChunkSlotPool`)**:
To achieve maximum hardware RAM/VRAM utilization (`2–8 GiB` resident slot pools) while keeping Wasm linear memory footprint `< 128 MiB`, the Rust control plane never receives or allocates weight bytes on `wasm32`. Instead, `gpu_compute::ExternalMemoryStreamer` defines a batched, multi-chunk DMA contract:

```rust
/// Single expert or KV page transfer descriptor in a batched upload plan.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct UploadTransferItem {
    pub source_artefact: u32,
    pub dst_chunk_index: u32,
    pub file_offset: u64,
    pub dst_byte_offset: u64,
    pub byte_len: u32,
    pub _pad: u32,
}

/// Backend-neutral DMA / host-to-device expert streamer in `crates/gpu-compute`.
pub trait ExternalMemoryStreamer: Send + Sync {
    /// Stream a batch of ranges from `source_artefact` at 64-bit `file_offset` directly into
    /// the target `dst_chunks[item.dst_chunk_index]` at `dst_byte_offset`, bypassing Wasm heap copies.
    fn stream_batch_to_device(
        &self,
        items: &[UploadTransferItem],
        dst_chunks: &[&dyn DeviceBuffer],
    ) -> Result<(), DeviceError>;
}
```

On the browser target (`gpu_compute::wgpu` inside a dedicated Web Worker), `MappedGpuStagingRing` (`flm_stream::MappedGpuStagingRing`, re-exported by `flm-web`) paired with `OpfsSource` (`crates/flm-web/src/source.rs`) and `OpfsHandleMultiplexer` (`crates/flm-web/src/storage/mod.rs`) implements `ExternalMemoryStreamer` with three key optimizations:

1. **Double-Buffered Mapped `GPUBuffer` Staging Ring (`MappedGpuStagingRing`, `MAP_WRITE | COPY_SRC`)**:
   - Calling `device.queue.writeBuffer` from a JS `ArrayBuffer` still forces the browser's WebGPU implementation (Dawn / wgpu-core) to copy bytes from the V8 JS heap into Dawn's IPC shared memory.
   - Instead, the TypeScript Worker bridge maintains a **double-buffered ring of `MAP_WRITE | COPY_SRC` `GPUBuffer`s** (`2 × 16 MiB`) alongside a fallback pinned JS `ArrayBuffer`.
   - For each batch of expert transfers, the Worker acquires the currently mapped ring buffer `stagingBuf.getMappedRange()`, passes that `Uint8Array` view directly to `syncAccessHandle.read(mappedView, { at: fileOffset })` (or `FileReaderSync.readAsArrayBuffer(blob.slice(...))`), calls `stagingBuf.unmap()`, and encodes `commandEncoder.copyBufferToBuffer(stagingBuf, srcOff, slotArenaChunks[dstChunkIdx], dstByteOffset, byteLen)`. As soon as the GPU submission finishes, `stagingBuf.mapAsync(GPUMapMode.WRITE)` re-maps it for the next layer.
2. **Batched Layer / Lookahead Upload Plans (`UploadBatchPlan`)**:
   - Instead of crossing the Wasm$\leftrightarrow$TypeScript boundary once per expert (`8 experts × 40 layers = 320` FFI calls per token), Rust packs all required expert transfers for layer $L$ (plus speculative lookahead transfers for layer $L+1$) into a single `UploadTransferItem` slice (`1` FFI call per layer).
3. **Multi-Chunk `SlotPool` (`MultiChunkSlotPool` in `crates/flm-stream/src/slots.rs`) to Use Maximum System/Graphics RAM (`2–8 GiB`)**:
   - Because WebGPU limits a single storage buffer binding (`maxStorageBufferBindingSize`) to `128 MiB`–`256 MiB` (`101` slots of `flm-8b` or `75` slots of `flm-35b`), a single-buffer `SlotPool` cannot utilize a user's `8–32 GiB` GPU/unified memory.
   - `MultiChunkSlotPool` allocates $C$ independent `GPUBuffer` arena chunks (`chunks: Vec<Arc<dyn DeviceBuffer>>`, e.g., $C = 16 \times 128\text{ MiB} = 2.0\text{ GiB}$ holding `1,616` slots, or $C = 30 \times 128\text{ MiB} = 3.84\text{ GiB}$ holding **100% of `flm-8b`'s 2,944 experts resident in VRAM!**).
   - Each `SlotId` maps deterministically to `(chunk_index = slot_id / slots_per_chunk, byte_offset = (slot_id % slots_per_chunk) * BUNDLE_BYTES)`. When a layer's routed experts span multiple chunks, `GraphRecorder` groups them by `chunk_index` and accumulates across at most $\min(k, C)$ fast dispatches.
4. **Tier-2 Wasm RAM `PreadBundleCache` (`crates/flm-stream/src/io/bundle_cache.rs:21,28,71`, `L185.C`)**:
   - Because browser OPFS `ByteSource` handles lack an OS `mmap` page cache, `PreadBundleCache` maintains a lazily populated, fixed-capacity LRU cache of packed MoE expert bundles in Wasm RAM bounded by `min(avail / 3, 1.5 GiB)` (`WASM32_AVAIL_CACHE_DIVISOR = 3`, `WASM32_MAX_BUNDLE_CACHE_BYTES = 1_536 * 1024 * 1024`, `compute_bundle_cache_entries`) with in-place slot reuse and zero steady-state heap growth. Live `PreadBundleCacheStats` surface through `Engine::pread_cache_stats` (`crates/flm-engine/src/lib.rs:403`) and `WebEngineDiagnostics::pread_bundle_cache` (`crates/flm-web/src/chat_store/types.rs:456,472`), verified in Dedicated-Worker headless Chrome by `crates/flm-web/tests/test_l185c_pread_bundle_cache_wasm.rs`.

### 8.2 Unified Model Storage & Browser-Internal Download APIs (`flm-get::BrowserDownloadBridge` + OPFS + `BlobSliceSource`)

Browser model storage and ingestion is unified with the native CLI/Desktop model manager (`crates/flm-get`) via three complementary mechanisms:

1. **Browser-Internal Download Manager & Background Fetch (`BrowserDownloadBridge` in `flm-get`)**:
   - Standard tab `fetch()` requests are killed by the browser if the user closes the tab, refreshes, or locks their mobile screen during a `4.63 GB` (`edge0-8b`) or `21 GB` (`edge0-35b`) download.
   - `flm-get` defines `BrowserDownloadBridge` which calls out to browser-native download primitives:
     - **Tier 1 — `BackgroundFetchManager` (`ServiceWorkerRegistration.backgroundFetch.fetch`)**: On Chromium/Desktop/Android PWA, hands multi-gigabyte `.safetensors` shard URLs to the **browser's native OS download engine** (displaying native OS download progress, surviving tab closure or browser restarts, and automatically pausing/resuming across Wi-Fi transitions). As each shard or range completes in the Service Worker, it is written directly into OPFS (`navigator.storage.getDirectory()`).
     - **Tier 2 — Resumable Worker `ReadableStream` + Zero-Extra-Copy `EXPERT_BUNDLE_PACKED` OPFS Stream Transpose (`StreamingBundleIngestor`, `1.00×` OPFS Quota)**: Inside the Dedicated Worker, fetches `Range: bytes=0-262143` (`256 KiB`) first to parse the upstream `.safetensors` JSON header, pre-allocates the single `model.safetensors` OPFS file at its final 16 KiB-aligned `EXPERT_BUNDLE_PACKED` size, and streams each layer's `162 MiB` span in `16 MiB` strip buffers—scattering each expert's 9 slices directly to `syncAccessHandle.write(slice, { at: layer_base + e * BUNDLE_BYTES + off })` (`1.00×` disk space, `0` temporary repack files, turning every future cold OPFS expert read from `9` scattered reads into `1` contiguous `1.33 MiB` read).
     - **Single-Worker Exclusive `FileSystemSyncAccessHandle` Ownership & Priority Read/Write Multiplexing**: Because Chromium and WebKit enforce an **exclusive per-Worker file lock** on `createSyncAccessHandle()` (throwing `InvalidStateError` if a second Worker attempts to open the same OPFS file concurrently), the **single Dedicated Inference/Storage Worker (`app/web/flm_worker.ts`) exclusively owns the `FileSystemSyncAccessHandle` instance** via `OpfsHandleMultiplexer` (`crates/flm-web/src/storage/mod.rs`) for both `StreamingBundleIngestor` writes and `OpfsSource` / `MappedGpuStagingRing` reads. During Progressive Tier-Up (when inference runs on already-ingested layers while remaining layers download), `OpfsHandleMultiplexer` gives `P0` (`CriticalRepair`) decode repair reads strict priority over `StreamingBundleIngestor` `16 MiB` strip flushes (`256 KiB` `P1` write quanta) over the same handle.
     - **Pre-Flight Storage Quota & Eviction Protection (`navigator.storage.estimate()` + `navigator.storage.persist()`)**: Before initiating any download, `flm-get` queries `navigator.storage.estimate()` (`quota - usage`), requests persistent storage via `navigator.storage.persist()` so the browser never evicts weights under disk pressure, and warns the user immediately if Incognito quota caps would block the model.

2. **Direct Local Disk Drag-and-Drop / File Picker (`BlobSliceSource`)**:
   - Users can drag-and-drop existing `.safetensors` files or model directories from their local filesystem directly into the browser window (or select them via `<input type="file" webkitdirectory>` / `window.showDirectoryPicker()`).
   - A browser `File` object is a `Blob` backed directly by the OS file on disk. Crucially, `file.slice(start, end)` is a **zero-copy metadata operation** ($O(1)$ time and $0$ bytes of RAM) that accepts 64-bit `f64` byte offsets up to $2^{53} - 1$ (`9 Petabytes`).
   - Inside the Web Worker, `BlobSliceSource` reads arbitrary 64-bit byte ranges on demand via `new FileReaderSync().readAsArrayBuffer(file.slice(offset, offset + len))` directly into `MappedGpuStagingRing` and into WebGPU `GPUBuffer`s.
   - **Consequence**: A user can run a local `21 GB` `edge0-35b` checkpoint from disk in their browser **instantly with 0 seconds of import delay and 0 bytes of duplicate OPFS disk consumption**, or optionally click _"Pin to Browser Storage"_ to copy it into OPFS in the background.

### 8.3 DRY, Zero-Copy-Paste WebGPU Architecture

By placing `ExternalMemoryStreamer`, `MultiChunkSlotPool`, `BindingSlice` (automatic 128 MiB storage buffer row-block tiling, §3.6), and `ScratchRegionPool` (per-ordinal region buffers respecting WebGPU's exclusive `STORAGE_READ_WRITE` aliasing rule) inside `crates/gpu-compute` and `crates/flm-stream`:

- **100% of the model graph (`flm-model`)**,
- **100% of the decode state machine (`flm-engine`)**,
- **100% of the MoE LRU slot pool and lookahead prerouter (`flm-stream`)**, and
- **100% of the 42 WGSL compute shaders (`flm-ops`, lowered via `wgsl-tmpl` `TargetDialect::WebGpu`)**
  are shared without a single duplicated shader or decode loop between Vulkan and WebGPU.

---

## 9. Lookahead MoE Expert Prefetching (`MoePrefetchStrategy`) & Cross-Layer Router Prediction

On sparse Mixture-of-Experts models such as `edge0-35b` (`Qwen3.5-MoE` / `Qwen3.6-35B-A3B` with 256 experts and top-8 routing per token), cold-cache expert misses stall the GPU decode pipeline while weights stream from OPFS (`OpfsSource` + `OpfsHandleMultiplexer` + `MappedGpuStagingRing`) or host memory into the VRAM LRU slot pool.

### 9.1 Cross-Layer Speculative Gate Lookahead (`MoePrefetchStrategy`)

Residual stream hidden states exhibit high directional coherence across adjacent transformer blocks ($\cos(h_L, h_{L+1}) \approx 0.88\text{--}0.94$). Crucially, while the 256 expert MLP weights at layer $L+1$ occupy hundreds of megabytes, the **router gate matrix $W\_{\text{gate}}^{(L+1)} \in \mathbb{R}^{256 \times d\_{\text{model}}}$ occupies only $\approx 1\text{ MiB}$** (`f16`) and is permanently pinned in resident VRAM across all layers.

The engine exploits this via the strongly-typed `MoePrefetchStrategy` enum (`crates/flm-stream/src/prefetch.rs`; on how it is selected today, see the note below this list):

1. **`Disabled`**: Baseline synchronous on-demand LRU slot population at layer $L$ router evaluation.
2. **`LookaheadGate` (Default when streaming from OPFS/Host RAM)**:
   - Immediately after computing the pre-MLP hidden state $h_L$ at layer $L$, the GPU dispatches a tiny speculative lookahead projection against layer $L+1$'s resident gate matrix:
     $$\hat{g}_{L+1} = h_L \cdot \left(W_{\text{gate}}^{(L+1)}\right)^\top \in \mathbb{R}^{256}$$
   - The top-$K_{\text{prefetch}}$ (e.g., $K_{\text{prefetch}} = 10$) predicted expert IDs for layer $L+1$ are read back asynchronously via a 64-byte mapped staging ring buffer **before layer $L$'s 8 active routed experts and shared expert begin executing**.
   - For any predicted expert $(L+1, e_i)$ not currently present in the VRAM LRU slot pool, `PrefetchCoordinator` immediately issues a non-blocking `ExternalMemoryStreamer::stream_range_to_buffer()` (Web Worker OPFS/Blob slice $\rightarrow$ `queue.writeBuffer`) or Vulkan async DMA transfer (`VK_QUEUE_TRANSFER_BIT`) into free/evictable LRU staging slots.
   - Compute execution of layer $L$'s heavy MoE MLPs overlaps 100% with the I/O transfer of layer $L+1$'s experts.
3. **Bit-Exact Numerical Parity Guarantee**:
   - Lookahead prefetching **only warms the LRU slot cache**. When execution reaches layer $L+1$, the router evaluates exact gate logits $g_{L+1} = h_{L+1} \cdot (W_{\text{gate}}^{(L+1)})^\top$.
   - Predicted experts that match exact routing become instantaneous **VRAM cache hits ($0\text{ ms}$ stall)**; any unpredicted expert falls back to standard on-demand slot fetch. Output tokens remain **100% bit-exact** with `MoePrefetchStrategy::Disabled`.

> [!IMPORTANT]
> **How the strategy is selected, corrected 2026-09-21.** This section previously named a config field
> `RuntimeConfig::moe_prefetch_strategy` and a CLI flag `--moe-prefetch <disabled|lookahead-gate|early-async>`.
> **Neither exists.** There is no `RuntimeConfig` type at all — the runtime's options struct is
> `RuntimeOptions` (`crates/flm-runtime/src/config.rs:236`) — and `rg -n 'moe_prefetch_strategy' crates/`
> returns 0 hits, as does `rg -n 'long = "moe|--moe' crates/`.
>
> What is true instead: **the strategy is not selectable at runtime by any means.** It is hard-wired to
> `MoePrefetchStrategy::LookaheadGate` in `PrefetchCoordinator::with_optional_io`
> (`crates/flm-stream/src/prefetch.rs:169`), which is also the enum's `#[default]` (`:59`). The only callers
> of `PrefetchCoordinator::set_strategy` (`prefetch.rs:410`) are the benchmark
> (`crates/flm-cli/src/cmd/bench/moe_prefetch.rs:177,189,211`), the parity suite
> (`crates/flm-stream/tests/test_prefetch.rs`), and `Engine::set_moe_prefetch_strategy`
> (`crates/flm-engine/src/lib.rs:397`).
>
> So this section splits in two. The **algorithm** in items 1–3 ships and runs by default on every streaming
> decode. The **selection mechanism** — a config field and a `--moe-prefetch` flag letting an operator pick
> `Disabled` / `LookaheadGate` / `AsyncEarlyGate` — is a **design target, not implemented**. `AsyncEarlyGate`
> is consequently unreachable outside the benchmark and the parity harness. Read items 1–3 as a description
> of the default path, not of a configurable one.

### 9.2 Prefetch Benchmarking & Verification Suite (`flm bench moe-prefetch`)

- **`flm bench moe-prefetch --model models/edge0-35b --slot-budget-mb <N>`**:
  - Measures: (a) Top-8 / Top-10 cross-layer prediction recall (%), (b) DMA/OPFS cache-miss stall time per token (ms), and (c) end-to-end TPOT speedup across constrained VRAM budgets (e.g., 64 slots / 128 slots).
- **Automated Parity Test (`test_moe_prefetch_bit_exact_parity`)**:
  - Asserts that multi-turn decoding with `MoePrefetchStrategy::LookaheadGate` produces identical token IDs and identical final layer logits (`max_abs_diff == 0.0`) as `MoePrefetchStrategy::Disabled`.

> [!IMPORTANT]
> **Checked 2026-09-21.** The subcommand is real: `#[command(name = "moe-prefetch")]` at
> `crates/flm-cli/src/main.rs:447`, dispatched to `cmd::run_moe_prefetch_benchmark` at `:829`, with CLI
> parsing pinned by `crates/flm-cli/src/main_tests.rs:24-26`. `--model` (default `models/edge0-35b`),
> `--cold-cache` and `--tokens` all work. The parity tests live in
> `crates/flm-stream/tests/test_prefetch.rs` and
> `crates/flm-runtime/tests/test_coalesced_multi_session_moe_routing.rs`.
>
> **`--slot-budget-mb <N>` is parsed and then thrown away.** It is declared at
> `crates/flm-cli/src/main.rs:457`, but the dispatch destructures it as `slot_budget_mb: _`
> (`main.rs:818`) and unconditionally substitutes
> `slot_budgets: cmd::DEFAULT_MOE_PREFETCH_SLOT_BUDGETS.to_vec()` (`main.rs:825`), i.e. the fixed
> `[32, 64, 128]` from `crates/flm-cli/src/cmd/bench/moe_prefetch.rs:18`. Passing the flag changes nothing;
> claim (c) above, "TPOT speedup across constrained VRAM budgets", is therefore only ever measured at those
> three hard-coded budgets. Do not quote a number from this benchmark as if the budget were the one you
> asked for.

---

## 10. Unified Radix-Tree Prefix Caching (`RadixKvCache`) & Continuous Micro-Batching Window (`X` ms)

To maximize multi-agent concurrency, instantaneous system-prompt prefill, and parallel subagent branching, `flm-runtime` unifies in-VRAM Copy-on-Write (CoW) paging and persistent disk/OPFS snapshotting into a single **Hybrid Radix-Tree Prefix Cache (`RadixKvCache`)** paired with a **Continuous Micro-Batching Coalescing Scheduler**.

### 10.1 Hybrid GQA + KDA Recurrent Radix Tree (`RadixKvCache`)

Standard RadixAttention caches only KV cache pages. Because `edge0-35b` and hybrid architectures interleave `GqaAttention` layers (paged KV cache) with `KdaAttention` linear-attention layers (recurrent state $S_t \in \mathbb{R}^{H \times D_k \times D_v}$ and causal conv1d state $C_t$), every node in `RadixKvCache` at token block boundary $t$ (block size $B = 16$ tokens) encapsulates a **`HybridPrefixNode`**:

- **`gqa_pages: Vec<Arc<KvPageBlock>>`**: Reference-counted VRAM KV page blocks. Forking a trajectory or spawning $K$ parallel subagents increments `Arc` reference counts (`O(1)` zero-copy CoW). A page is duplicated only when a branch mutates it.
- **`kda_checkpoint: Option<Arc<RecurrentStateCheckpoint>>`**: Checkpointed recurrent state matrices (`conv_state` + `s_state`) stored at structural boundaries (end of system prompt, end of tool definitions, turn boundaries, and every $4B = 64$ tokens).
- **Tiered Eviction & Persistence (`KvSnapshotStore`)**:
  - When VRAM page pressure rises, cold radix tree nodes serialize their `HybridPrefixNode` asynchronously to Host RAM or OPFS/SQLite (`KvSnapshotStore`) keyed by `SHA-256(model_id || token_prefix)`.
  - **Consequence**: System prompts (`<subagent_identity>`, tool schemas, workspace context) and resumed sessions achieve **$<15\text{ ms}$ Time-To-First-Token (TTFT)** with zero redundant prefill compute.

> [!NOTE]
> **§10.1, unlike §10.2, is reachable (verified 2026-09-21).** `SessionRegistry` owns the cache
> (`crates/flm-runtime/src/session/registry/mod.rs`), writes it via `register_radix_entry` from
> `insert_or_update_scoped` (`:447`, `:454`) and `:577`, and reads it in `find_prefix_match` (`:755`) at
> `radix_cache.fork_snapshot` (`:797`, `:860`); `find_prefix_match` is called from the production worker at
> `crates/flm-runtime/src/worker/prepare/mod.rs:326` and `:393`. The field names above match
> `crates/flm-runtime/src/prefix_cache/radix/mod.rs:144-160`.
>
> One correction: **the `O(1)` zero-copy CoW fork does not reach the caller.** `fork_snapshot` does return
> an `Arc`, but both production call sites immediately deep-copy it — `snap.0.snapshot()` at
> `registry.rs:809` and `:864` — so spawning $K$ subagents costs $K$ full state copies, not $K$ refcount
> increments. Sharing is a property of the call site, not of the returned type; the fix belongs in the
> consumer. The `$<15\text{ ms}$` TTFT figure is a design target and is not produced by any benchmark
> named in this section.

### 10.2 Continuous Micro-Batching Coalescing Scheduler (`BatchCoalescingWindow`)

When multiple agents (e.g., an orchestrator spawning 4 concurrent subagents, or concurrent HTTP/SSE requests hitting `flm serve`) submit inference requests nearly simultaneously:

1. **Coalescing Window (default `10 ms`; there is no CLI flag — see the note below)**:
   - The `ContinuousBatchScheduler` opens a micro-batching window of duration $X\text{ ms}$ upon receiving the first active request (or triggers immediately if `pending_requests >= max_batch_size`).
2. **Radix Prefix Deduplication Across the Batch**:
   - All requests collected within window $X$ are inserted into the `RadixKvCache`. If 4 concurrent subagents share a 3,500-token parent conversation prefix and each appends a 150-token subagent task prompt, the shared 3,500-token prefix is resolved via a single CoW radix lookup (or single shared prefill pass), and only the $4 \times 150 = 600$ divergent suffix tokens are evaluated in a coalesced batch!
3. **Coalesced Multi-Token MoE Routing**:
   - During batched decode/prefill across $M$ concurrent agent streams, the MoE router gathers the union of activated experts $\bigcup_{m=1}^M \text{Top8}(x_m)$ once per layer, loading each unique expert weight tensor from VRAM/OPFS only once and evaluating all matching tokens in a single batched matrix-matrix/matrix-vector dispatch.
4. **Verification Gate (`test_concurrent_subagent_batching`)**:
   - Spawns 4 concurrent subagent requests within a $5\text{ ms}$ window against `ContinuousBatchScheduler`, verifying: (a) coalescing into a single batched GPU execution pass, (b) $>2.8\times$ throughput speedup over serial execution, and (c) numerical output parity within `1e-5` of isolated single-stream execution.

> [!IMPORTANT]
> **§10.2 is a design target, not shipped behaviour (verified 2026-09-22).** Both `ContinuousBatchScheduler` and `BatchCoalescingWindow` are absent (not implemented) in `crates/flm-runtime/src/scheduler.rs`, which instead provides `ResidencyGate`, `QuantumPolicy`, `HardwareTier`, and `ChunkedPrefillPolicy`. What actually runs concurrent sessions today is the **serial time-sliced round-robin** loop in `crates/flm-runtime/src/worker/slice/mod.rs` (`QuantumPolicy`, `round_robin_queue`), which interleaves sessions a quantum at a time rather than batching them into one dispatch.

---

## 11. WebGPU & Vulkan Subgroup (`enable subgroups;`) & Shader-F16 Fast-Path (`wgsl-tmpl`)

To extract maximum hardware performance on modern GPUs (Apple Silicon M1–M4, AMD RDNA3/4, NVIDIA Ampere/Ada/Blackwell, Qualcomm Adreno) without sacrificing browser portability:

1. **Compile-Time Template Specialization (`wgsl-tmpl`)**:
   - `wgsl-tmpl` adds strongly-typed hardware capability directives: `{{#if HAS_SUBGROUPS}}` and `{{#if HAS_F16}}`.
   - In `rms_norm.tmpl.wgsl`, `softmax.tmpl.wgsl`, `qmv.tmpl.wgsl`, `moe_router.tmpl.wgsl`, and `kda_recurrent.tmpl.wgsl`:
     - **Subgroup Fast-Path (`HAS_SUBGROUPS == true`)**: Workgroup tree reductions over `var<workgroup> scratch: array<f32, 256>` (requiring 8 sequential `workgroupBarrier()` stalls) are replaced with single-cycle register warp reductions via `subgroupAdd(val)` and `subgroupMax(val)`, requiring at most **one** cross-subgroup shared-memory exchange.
     - **Shader-F16 Fast-Path (`HAS_F16 == true`)**: Enables `enable f16;` native half-precision vector loads (`vec4<f16>`) and matrix tile accumulators while retaining `f32` master variance/sum accumulators to guarantee zero precision loss.
2. **Runtime Capability Probing (`DeviceCapabilities`)**:
   - At startup, `VkDevice` and `WgpuDevice` probe `wgpu::Features::SUBGROUPS | wgpu::Features::SHADER_F16` (or Vulkan `VkPhysicalDeviceSubgroupProperties`) and select the highest-tier precompiled pipeline cache entry automatically.

---

## 12. Multi-Tab / Multi-Frontend Shared Engine (`navigator.locks` + `BroadcastChannel` + `MultiFrontendSessionHub`)

### 12.1 Browser Multi-Tab Shared Engine Architecture (Testing Assumptions & Legal Web Standards)

- **Architectural Reality Check**: While the W3C WebGPU draft allows `navigator.gpu` inside `SharedWorker`, browser implementations (Chromium/WebKit) frequently restrict `navigator.gpu` to `Window` and `DedicatedWorker` contexts or tie GPU device lifetimes to top-level document visibility.
- **Waterproof Leader-Follower Web Architecture (`app/web/flm_worker.ts` Web Locks + `BroadcastChannel`)**:
  1. Every open ferrisLM browser tab attempts to acquire an exclusive Web Lock via the standard Web Locks API:

     ```ts
     navigator.locks.request("ferrislm_gpu_engine_leader", { mode: "exclusive" }, async (lock) => {
       // Elected as Leader Tab! Spawns DedicatedWorker holding WgpuDevice & RadixKvCache.
       await runLeaderEngineLoopUntilTabClosed();
     });
     ```

  2. **Follower Tabs** (which wait on the lock queue) immediately connect to the active Leader Tab via `BroadcastChannel('ferrislm_engine_rpc_bus')` (using `MessagePort` transfer for high-throughput token streaming).
  3. **Seamless Failover**: If the user closes the Leader Tab, the browser kernel automatically releases `'ferrislm_gpu_engine_leader'` within $<1\text{ ms}$. The next Follower Tab in queue acquires the lock, initializes `WgpuDevice`, restores the hot conversation state from `RadixKvCache` / `KvSnapshotStore` in OPFS ($<15\text{ ms}$), and resumes streaming without dropping any active trajectory.

### 12.2 Generalized "One Agent, Multiple Frontends" (`MultiFrontendSessionHub`)

Because all conversation state is persisted in `TrajectoryRepository` and live runtime events (`InferenceTelemetryEvent`, token deltas, subagent tree updates, `ask_question` prompts, and `CommandApprovalCard` requests) flow through `EngineEventBus`:

- **Simultaneous Multi-Frontend Attachment**: A user can run an agent session and attach multiple frontends concurrently—for example:
  - Multiple browser tabs or detached AuxPanes viewing the same active trajectory.
  - A Desktop Flutter GUI window alongside a terminal running `flm attach <conversation_id>`.
  - A Mobile app monitoring a long-running local Desktop daemon session over LAN/Tailscale.
- Any attached frontend can view real-time 10Hz telemetry, inspect subagent trees, or submit the response to a pending `ask_question` / safety approval prompt, with immediate state synchronization across all connected views.

---

## 13. Ideal End-to-End Browser Execution: HuggingFace-to-OPFS Acquisition, Async WebGPU `flm-engine` Driver, & Flutter Web Worker Integration (Track L66)

To run real transformer and Mixture-of-Experts (`edge0-8b`, `edge0-35b`, `edge0-9b`) inference end-to-end in the browser—from entering a HuggingFace repository ID in the Flutter Web UI, streaming `.safetensors` shards into OPFS, to decoding real tokens on WebGPU—five architectural seams must connect without a single toy shader or mock fallback.

```mermaid
sequenceDiagram
    participant UI as Flutter Web UI<br/>(WebGpuWorkerBackendService)
    participant Lock as Web Worker Leader Election<br/>(navigator.locks + BroadcastChannel)
    participant W as Dedicated Web Worker<br/>(flm-web WASM + WorkerHost)
    participant HF as HuggingFace Hub CDN<br/>(API + LFS Range Stream)
    participant OPFS as Browser OPFS<br/>(FileSystemSyncAccessHandle)
    participant GPU as WebGPU Device<br/>(WgpuDevice + MultiChunkSlotPool)

    UI->>Lock: Connect / Elect Leader Worker
    UI->>W: WorkerRequest::DownloadHfModel { repo_id, revision, hf_token }
    W->>HF: GET /api/models/{repo_id}/revision/{rev} (CORS)
    HF-->>W: JSON siblings[] + LFS { oid (SHA-256), size }
    W->>OPFS: Check .flm_verified.json & quota/persist()
    loop Each unverified file (config.json, tokenizer.json, *.safetensors)
        W->>HF: GET /resolve/{rev}/{file} (Range: bytes=offset-)
        HF-->>W: 206 Partial Content ReadableStream
        W->>OPFS: Stream 256 KiB chunks -> syncAccessHandle.write() + RollingSha256Verifier
        W-->>UI: WorkerResponse::DownloadProgress { done_bytes, total_bytes, bytes_per_s, eta_secs }
    end
    W->>OPFS: Write .flm_verified.json
    UI->>W: WorkerRequest::Initialize { model_dir }
    W->>OPFS: Open ShardedSource<OpfsSource> (64-bit ByteSource)
    W->>GPU: Model::from_safetensors + upload_static_weights + MultiChunkSlotPool
    W-->>UI: WorkerResponse::InitResult { success: true }
    UI->>W: WorkerRequest::Generate { messages, temperature, max_tokens }
    W->>W: ChatTemplate::render + BpeTokenizer::encode
    W->>GPU: Engine::prefill_async (batched layer forward + async KV sync)
    loop Per generated token (Engine::decode_step_async)
        W->>GPU: Dispatch Attention + MoE Router (record_layer_router)
        GPU-->>W: read_bytes_async(router_topk_buf) [64B mapAsync]
        W->>OPFS: On slot miss: OpfsSource + MappedGpuStagingRing -> MultiChunkSlotPool
        W->>GPU: Dispatch MoE Experts (record_layer_moe_finish)
        W->>GPU: After Layer N-1: Dispatch tiled lm_head + argmax
        GPU-->>W: read_bytes_async(sampled_token_buf) [4B mapAsync]
        W-->>UI: WorkerResponse::TokenChunk + InferenceTelemetryEvent + TurnNerdStats
    end
    W-->>UI: WorkerResponse::Finish { reason: "stop" }
```

### 13.1 Zero-OS-Crate `wasm32-unknown-unknown` Dependency Graph (`L66.1`)

Every crate in the in-browser inference stack (`gpu-compute`, `flm-common`, `flm-quant`, `flm-safetensors`, `flm-tokenizer`, `flm-ops`, `flm-stream`, `flm-model`, `flm-engine`, `flm-get`, `flm-web`) must compile cleanly for `--target wasm32-unknown-unknown`:

1. **`crates/flm-get/Cargo.toml`**:
   - Gate native HTTP and POSIX disk-space dependencies (`ureq`, `fs4` $\rightarrow$ `rustix` $\rightarrow$ `errno`) behind `[target.'cfg(not(target_arch = "wasm32"))'.dependencies]`.
   - On `wasm32`, `flm-get` exposes the target-neutral `StorageBackend`, `BrowserDownloadBridge`, and manifest verification types while delegating HTTP/OPFS transport to `flm-web`.
2. **`crates/flm-safetensors/Cargo.toml`**:
   - Gate `memmap2` and `libc` behind `[target.'cfg(not(target_arch = "wasm32"))'.dependencies]`.
   - On `wasm32`, `SafeTensors::from_byte_source(Arc<dyn ByteSource>)` and `ShardedSafeTensors` operate over any 64-bit `ByteSource` (`OpfsSource`, `BlobSliceSource`, or `BufferSource`) with zero `mmap` calls.
3. **Permanent CI / Lint Gate**:
   - `cargo check --target wasm32-unknown-unknown -p gpu-compute -p flm-ops -p flm-safetensors -p flm-stream -p flm-model -p flm-engine -p flm-get -p flm-web --no-default-features --features wgpu` must exit `0` with zero warnings.

### 13.2 Direct HuggingFace Hub Browser Resolver & Zero-Wasm-Heap OPFS Downloader (`HfHubBrowserClient`, `L66.2`)

Instead of relying on a custom mirror (`https://models.flm.org/v1`) or pre-baked static manifests, `crates/flm-web/src/hf_hub/client.rs` implements `HfHubBrowserClient` to download any model repository (`<org>/<repo>`, e.g. `Edge0-AI/edge0-8b`, `Edge0-AI/edge0-35b`, `Edge0-AI/edge0-9b`, or custom HuggingFace repos) directly from HuggingFace Hub into OPFS:

1. **Repository Metadata & LFS SHA-256 Discovery**:
   - Calls `GET https://huggingface.co/api/models/{repo_id}/revision/{revision}` (with optional `Authorization: Bearer {hf_token}` header for gated repositories).
   - Parses `siblings[]` from the HuggingFace Hub API response. Required inference artefacts are selected deterministically:
     - `config.json`
     - `tokenizer.json`, `tokenizer_config.json`, and optional `chat_template.jinja` / `generation_config.json`
     - `model.safetensors.index.json` (if sharded) and all `*.safetensors` weight files.
   - Extracts each file's authoritative **64-bit `size`** and **SHA-256 hex digest** (`lfs.oid` for LFS weight shards; `x-linked-etag` or streaming digest for small JSON config files) to synthesize a strongly-typed `ModelManifest`.
2. **Resumable Zero-Wasm-Heap Streaming to OPFS**:
   - Opens OPFS sub-directory `models/{sanitized_repo_id}/` (`navigator.storage.getDirectory()`).
   - Verifies quota (`navigator.storage.estimate()`) and persistence (`navigator.storage.persist()`).
   - For each artefact in the synthesized `ModelManifest`:
     - If already recorded in `models/{sanitized_repo_id}/.flm_verified.json` and `syncAccessHandle.getSize() == artefact.size_bytes`, skips network fetch immediately (`0` bytes transferred).
     - Otherwise, fetches `https://huggingface.co/{repo_id}/resolve/{revision}/{rfilename}` with `Range: bytes={existing_len}-`, pumps chunks from `ReadableStreamDefaultReader` through `RollingSha256Verifier` into `FileSystemSyncAccessHandle.write()` at 64-bit offsets, emits real-time `DownloadProgress` telemetry (`done_bytes`, `total_bytes`, `bytes_per_s`, `eta_secs`, `current_file`), and commits the verified entry to `.flm_verified.json`.

### 13.3 First-Class Async WebGPU Decode & Prefill Driver in `flm-engine` (`L66.3`)

On `wasm32-unknown-unknown`, browser WebGPU forbids blocking the Worker thread while waiting for GPU command queues (`WgpuSubmission::wait` returns `DeviceError::Unsupported` by design, §5.3). To run the real `flm-engine` decode state machine on WebGPU without duplicating a single line of model graph logic:

1. **Device-Neutral Async Buffer Readback (`ComputeDevice::read_bytes_async`)**:
   - `ComputeDevice` exposes `read_bytes_async(&self, src: BufferRef<'_>) -> ReadBytesFuture<'_>`.
   - On `WgpuDevice` (`crates/gpu-compute/src/wgpu/device/mod.rs`), `read_bytes_async` copies `src` into a `MAP_READ | COPY_DST` staging buffer, submits the encoder, and awaits `WgpuBuffer::read_bytes_async` (`GPUBuffer.mapAsync(GPUMapMode.READ)` resolved via `wasm_bindgen_futures::JsFuture` on `wasm32` or `device.poll` on native).
   - On native `VulkanContext` and `CpuDevice`, `read_bytes_async` resolves immediately via synchronous `read_bytes`.
2. **Unified Async Decode Step & Prefill (`Engine::decode_step_async`, `Engine::prefill_async`, `Engine::generate_async`)**:
   - `crates/flm-engine/src/decode/mod.rs` adds `decode_step_async(&self, state: &mut SessionState, token: u32) -> Result<u32>`:
     - Loops over layers `0..model.num_layers()`:
       - For **Dense layers** (`LayerMlp::Dense`): calls `recorder.record_layer(layer_idx, pos, ...)` with **zero host readbacks**.
       - For **MoE layers** (`LayerMlp::Moe`):
         1. Encodes attention + router gate via `recorder.record_layer_router(...)` and submits.
         2. Reads back the 64-byte top-$k$ router buffer via `device.read_bytes_async(router_out_ref).await?` (`DecodeStep::AwaitRouting`).
         3. Records the activated `(layer_idx, expert_id)` pairs into `state.nerd_stats.record_routed_experts(...)` for the 2D MoE routing heatmap.
         4. Resolves expert residency in `MultiChunkSlotPool` (`ResidencyManager::resolve_layer_experts_async`), streaming any missing expert bundle from OPFS (`OpfsSource` + `OpfsHandleMultiplexer` + `MappedGpuStagingRing`) directly into the target `MultiChunkSlotPool` `GPUBuffer` chunk.
         5. Encodes expert projections + T1 hidden-clip guard via `recorder.record_layer_moe_finish(...)`.
     - After all layers complete, encodes final RMSNorm, row-block tiled `lm_head` (`BindingSlice` $\le 128\text{ MiB}$), repetition penalty, and GPU `argmax` / sampler into `sampled_token_buf`, submits, and awaits `device.read_bytes_async(sampled_token_ref).await?` (`DecodeStep::AwaitToken`) to return the next generated `u32` token ID.
   - `crates/flm-engine/src/prefill/mod.rs` adds `prefill_async(&self, state: &mut SessionState, prompt_tokens: &[u32]) -> Result<u32>` driving multi-token prompt evaluation and yielding to the browser event loop between chunks so progress telemetry (`LiveInferencePhase::PrefillingPrompt`) streams smoothly at 60fps.

### 13.4 Deleting the `0x5A` XOR Toy Shader & Wiring `flm-web` (`WebLocalBackend` & `WorkerHost`) to Real `flm-engine` (`L66.4`)

1. **Complete Removal of Toy Stubs**:
   - Delete the toy `inference.tmpl.wgsl` from the former `flm-web` shader directory (`output_logits[idx] = in_val ^ 0x5Au;`). Done — file and directory are gone (last present at `9142041a`). `crates/flm-ops/shaders/` holds the real kernels and stays.
   - Delete `WEB_VOCABULARY` (`<tok:alpha>`, `<tok:beta>`, ...) and `WEBGPU_INFERENCE_SHADER` in `crates/flm-web/src/backend/mod.rs`.
   - Delete the prompt-word `split_whitespace()` echo loop in `crates/flm-web/src/worker/mod.rs:179-202` and `crates/flm-web/src/backend/mod.rs:487-502`.
2. **Real Checkpoint Loading & `Engine` Execution in `WebLocalBackend` and `WorkerHost`**:
   - `WebLocalBackend::from_opfs_model_dir(model_dir: &str, device: Arc<WgpuDevice>)` and `WorkerHost::handle_request(WorkerRequest::Initialize { model_name, .. })`:
     1. Read `config.json` and `tokenizer.json` from OPFS (`OpfsSyncHandle` / `ByteSource`).
     2. Construct `BpeTokenizer::from_bytes(&tokenizer_bytes)?` and `ModelConfig::from_json_bytes(&config_bytes)?`.
     3. Open all `.safetensors` shards in OPFS as `Arc<dyn ByteSource>` (`OpfsSource` or `BlobSliceSource` with 64-bit offsets), build `ShardedSafeTensors`, and load `flm_model::Model::from_safetensors_sharded(&config, &safetensors, &device)?`.
     4. Initialize `flm_engine::Engine::new(model, device)` with `SessionState`.
   - On `WorkerRequest::Generate` / `WebLocalBackend::generate`:
     1. Format messages via `ChatTemplate::render_with_tools(&req.messages, &[], req.enable_thinking.unwrap_or(false))?`.
     2. Encode prompt tokens via `tokenizer.encode(&rendered_prompt, false)`.
     3. Run `engine.prefill_async(&mut session_state, &prompt_tokens).await?`, emitting the first decoded token piece and TTFT telemetry.
     4. Loop `engine.decode_step_async(&mut session_state, prev_token).await?` up to `max_tokens` or EOS token (`tokenizer.eos_token_id()`), decoding each token via `tokenizer.decode(&[tok_id])`, parsing `<think>...</think>` deltas via `StreamingToolParser`, and streaming `WorkerResponse::TokenChunk`, `InferenceTelemetryEvent`, and final `TurnNerdStats`!

### 13.5 Dedicated Web Worker Bundle + Multi-Tab Web Locks Coordination + Flutter Web `WebGpuWorkerBackendService` (`L66.5` & `L66.6`)

1. **Worker Protocol Extensions (`crates/flm-web/src/protocol.rs`)**:
   - Extend `WorkerRequest` with:
     - `DownloadHfModel { repo_id: String, revision: String, hf_token: Option<String> }`
     - `ListCachedOpfsModels`
     - `DeleteOpfsModel { repo_id: String }`
   - Extend `WorkerResponse` with:
     - `DownloadProgress(DownloadProgress)` (including `repo_id`, `current_file`, `done_bytes`, `total_bytes`, `bytes_per_s`, `eta_secs`)
     - `CachedModelsList { models: Vec<OpfsCachedModelInfo> }`
     - `Telemetry(InferenceTelemetryEvent)` and `NerdStats(TurnNerdStats)`
2. **WASM Worker Entrypoint (`crates/flm-web/src/wasm_worker_entry.rs` & `app/web/flm_worker.ts`)**:
   - Export `#[wasm_bindgen] pub struct BrowserWorkerRuntime` in `crates/flm-web` so `app/web/flm_worker.ts` (compiled to `app/web/flm_worker.js`) loads `flm_web.js` + `flm_web_bg.wasm` inside a Dedicated Web Worker, coordinates leader election via `navigator.locks` (`ferrislm_gpu_engine_leader`) + `BroadcastChannel` (`ferrislm_engine_leader_coord`), dispatches JSON `WorkerRequest`s into `WorkerHost::handle_request`, and posts `WorkerResponse`s back to `self.postMessage` and across `BroadcastChannel('ferrislm_engine_rpc_bus')` for follower tabs.
3. **Flutter Web `WebGpuWorkerBackendService` (`app/lib/src/core/services/webgpu_worker_backend_service.dart`)**:
   - Implements `BackendService` on Flutter Web:
     - Spawns or attaches to `flm_worker.js` with `navigator.locks` + `BroadcastChannel` multi-tab leader coordination.
     - Implements `downloadHuggingFaceModel(repoId, {revision, hfToken})` streaming `DownloadProgress` to `ModelDownloadNotifier` in `ModelsScreen` and `OnboardingWizardModal`.
     - Implements `startTurn` / `streamEvents` by sending `WorkerRequest::Generate` to the Worker and yielding `ChatEvent`s (`TokenDelta`, `ReasoningDelta`, `PhaseChanged`, `TelemetryUpdated`, `TurnCompleted` with `TurnNerdStats`).
   - Update [`app/lib/src/core/services/backend_service_provider.dart`](../../app/lib/src/core/services/backend_service_provider.dart) so that when `detector.isWeb && settings.backendMode == InferenceBackendMode.webGpuBrowser`, it returns `WebGpuWorkerBackendService` instead of `RemoteBackendService`!

### 13.6 End-to-End Browser Verification Gate (`L66.7`)

To guarantee that the browser pipeline can never regress to stubs or mocks (`AGENTS.md` §0 Rules 19–21):

1. **`wasm-pack test --headless --chrome crates/flm-web` (`test_wasm_e2e_hf_download_and_real_engine_inference`)**:
   - Serves a real miniature Transformer/MoE checkpoint (`config.json`, `tokenizer.json`, `model.safetensors`, plus `/api/models/test-org/edge0-tiny/revision/main` HuggingFace API metadata endpoint) from `scripts/ranged_test_server.py`.
   - Inside headless Chrome's Dedicated Worker:
     1. `HfHubBrowserClient` queries the HF API endpoint, verifies LFS SHA-256 digests, and streams `config.json`, `tokenizer.json`, and `model.safetensors` into real browser OPFS (`FileSystemSyncAccessHandle`).
     2. `WorkerHost` initializes `flm_engine::Engine` + `flm_model::Model` + `BpeTokenizer` on `WgpuDevice` from the OPFS checkpoint.
     3. Runs a real multi-token generation turn (`WorkerRequest::Generate`) through `Engine::prefill_async` and `Engine::decode_step_async`, asserting that the generated tokens match the native `flm-engine` greedy output **bit-for-bit**!
2. **Playwright Full Flutter Web E2E Spec (`tests/web_e2e/specs/07_webgpu_hf_download_and_inference.spec.ts`)**:
   - Opens the Flutter Web app in Chromium with WebGPU enabled, selects `WebGPU (Browser)` mode, triggers a HuggingFace model download into OPFS, verifies the live progress bar reaches `100% Verified in OPFS`, sends a chat message, and verifies real tokens and `TurnNerdStats` render in the chat UI.

# Prefix Cache & Multi-Agent CoW Prefix Sharing

Design for a deterministic, multi-process-safe disk prefix cache supporting multi-agent concurrent reasoning workloads.

> Companion to docs/design/serve.md §16.4 and `docs/agent_core.md`. Tracked by TODO Track L33.

---

## 0. Scope, ownership and supersession

### 0.1 Supersession notice — L15.12 / L15.24 item 1 is superseded by L33

> [!IMPORTANT]
> An earlier audited decision (L15.12, recorded in [`docs/runtime.md`](../runtime.md) §12 item 1)
> **rejected** a cross-process, on-disk prefix cache. Track L33 (`TODO.md` line 45:
> `- [x] **L33** Zero-Copy Disk-Backed Prefix Cache`) reopened that decision and implemented the design
> specified below. The rejection is **superseded, not silently reversed**.
>
> The two objections that carried the original rejection are answered here, and the answers are the
> load-bearing constraints of this design — removing either reinstates the rejection:
>
> | Original objection (L15.12)                     | Where L33 answers it                                                                                                       |
> | ----------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
> | Unbounded SSD/NAND wear                         | §3.3 write-back policy: commit on fork reuse or history > 1024 tokens, never per token; §3.4 retention limits              |
> | Secondary invalidation hazards, cache poisoning | §2.3 `PrefixCompatibilityKey` + payload checksum; §5 Anonymous-mode prohibition; principal scoping in `docs/runtime.md` §9 |
>
> The third L15.24 item (radix-tree / block-level KV sharing) and the fourth (trusting client-supplied
> hashes) remain **rejected**, and L33 does not violate either: it clones whole KDA anchors and shares
> only append-only MLA pages (§1), and it derives every key locally (§2.3).
>
> The reciprocal note lives in [`docs/runtime.md`](../runtime.md) §12. Two documents asserting opposite
> conclusions is the defect; if these two ever diverge again, fix the pair, not one side.

### 0.2 Ownership boundary

| Document                                 | Owns                                                                                           |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------- |
| **This file**                            | Container format, I/O backends, on-disk layout, CoW fork mechanics, storage platform matrix    |
| [`docs/runtime.md`](../runtime.md)       | In-memory session registry, tiering ladder, match classification, principal scoping, telemetry |
| [`docs/design/serve.md`](serve.md)       | Where `x-flm-session` enters the system and what the server is allowed to trust                |
| [`docs/agent_core.md`](../agent_core.md) | When an agent run forks, and Anonymous-mode run semantics (§7.7)                               |

---

## 1. Zero-Copy Subagent Forking

The multi-agent architecture isolates context structures across parallel subagents to maximize shared state.

| State Type              | Structure                                  | Shareable (Parallel Runs)?                      |
| ----------------------- | ------------------------------------------ | ----------------------------------------------- |
| **MLA KV Cache**        | Append-only token blocks                   | **Yes (CoW)** via `Arc<[f32]>` shared memory    |
| **KDA Recurrent State** | Irreversible sequential matrix accumulator | **No (Fork)** requires an $O(1)$ fixed `memcpy` |

### 1.1 State Footprint and Derivations

The marginal memory cost for $N$ parallel subagents forking a shared prefix relies entirely on the precise layer distributions.

**`edge0-8b` Derivation:**

Derived from `models/edge0-8b/config.json`:

- **MLA Latent KV:** 6 MLA layers (`num_hidden_layers`: 24 / `layer_group_size`: 4). Each token stores `kv_lora_rank` (512) + `qk_rope_head_dim` (64) = 576 elements per MLA layer (see `crates/flm-common/src/spec/mod.rs` around line 881). At `bf16` (2 bytes), this is 6 layers $\times$ 576 $\times$ 2 = **6,912 bytes / token**.
- **KDA State:** 18 KDA layers. The recurrent state per layer is `s_bytes` + `conv_bytes`. With
  `num_attention_heads`: 16, `head_dim`: 128, and `short_conv_kernel_size`: 4:
  - `s_bytes` = 16 $\times$ 128 $\times$ 128 $\times$ 4 = 1,048,576 B = **1.00 MiB**; for 18 layers,
    **18,874,368 B = 18.00 MiB**. This is the origin of the "~18 MiB" figure used in
    [`docs/runtime.md`](../runtime.md) §3.1 and `docs/agent_core.md` §7.5.
  - `conv_bytes` = 3 projections (Q, K, V) $\times$ 2048 channels $\times$ **3 frames** $\times$ 4 B
    = 73,728 B = **72 KiB** per layer, i.e. **1,327,104 B = 1.265 MiB** for 18 layers.
  - Per-session KDA total: **20,201,472 B = 19.265 MiB**.

> [!WARNING]
> **Correction (2026-09-21): the conv state holds `kernel_size - 1` frames, not `kernel_size`.**
> A causal depthwise convolution retains only the history frames, and the allocator says so:
> `KdaConvState::with_dim` allocates `vec![0.0f32; KDA_CONV_STATE_FRAMES * proj_dim]`
> (`crates/flm-model/src/modules/kda/state.rs:41-47`) where
> `KDA_CONV_STATE_FRAMES = KDA_CONV_KERNEL_SIZE - 1 = 3` (`crates/flm-model/src/constants.rs:70,73`),
> and the struct doc reads "`(kernel_size - 1) = 3` frames of 2048 channels" (`state.rs:21`).
> Earlier revisions of this section multiplied by 4 taps and reported **19.69 MiB**; that figure is
> **too large by 442,368 B** and must not be cited. `crates/flm-runtime/src/config.rs:99`
> (`KDA_CONV_STATE_BYTES = 18 * 3 * 2048 * 3 * 4 = 1,327,104`) is the constant that matches the
> allocator. `SpecV1::recurrent_state_bytes` (`crates/flm-common/src/spec/sizing.rs:157-160`) multiplies
> by `kda.conv_kernel_size` and is the symbol that over-counts. See
> [`docs/runtime.md`](../runtime.md) §3.1 for the reciprocal correction.

- A 4,096-token shared prefix incurs 27.0 MiB MLA (bf16) + 19.265 MiB KDA = **46.265 MiB**.
- $N$ parallel subagents marginal cost: $N \times 19.265\text{ MiB} + 0\text{ MiB}$ shared MLA.

> [!NOTE]
> **Errata swept 2026-09-21.** The pre-correction figures **19.69 / 46.69 / 73.69 MiB** previously
> appeared in §1.3, §2.2, §4.2, §7 Q1 and §8. Every one has been replaced with
> **19.265 / 46.265 / 73.265 MiB**. The only places the old numbers still appear in this file are the
> correction notice above and this note, both of which exist to name the value that was wrong.
> Checkable invariant — if any of these exceeds its stated count, a stale figure has been
> reintroduced:
>
> ```text
> $ grep -c '19\.69' docs/design/prefix_cache.md   # expect 2 (correction notice + this note)
> $ grep -c '46\.69' docs/design/prefix_cache.md   # expect 1 (this note)
> $ grep -c '73\.69' docs/design/prefix_cache.md   # expect 1 (this note)
> ```

**`edge0-35b` Derivation:**

The `models/edge0-35b` checkpoint is not in the tree (blocked behind TODO `L11.1`).

- Let $L_{mla}$ = `num_hidden_layers` / `layer_group_size`, $L_{kda}$ = `num_hidden_layers` - $L_{mla}$.
- **MLA Latent KV Rate:** $L_{mla} \times (\text{kv\_lora\_rank} + \text{qk\_rope\_head\_dim}) \times 2$ bytes.
- **KDA Recurrent Size:** $L_{kda} \times (\text{num\_attention\_heads} \times \text{head\_dim}^2 \times 4 + 3 \times \text{num\_attention\_heads} \times \text{head\_dim} \times \text{short\_conv\_kernel\_size} \times 4)$ bytes.

### 1.2 KDA Precision Decision

The Warm tier previously down-quantized recurrent matrices to `bf16`. The KDA state computes an irreversible accumulator. Intermediate `bf16` truncation compounds errors.
**Decision:** KDA state must remain `f32` in both Warm tier and Cold disk spill environments. Preserving exact representations prevents divergent trajectories across restarts. MLA latent pages remain `bf16`.
_Measurement Gate:_ The parity test `continue-from-hot` VS `spill -> reload -> continue` must measure `diff = 0` logits.

### 1.3 GPU-Side Sharing Policy

On the device (Hot tier VRAM state), CoW memory initializes as a shared read-only device buffer across the active execution queue. Individual sequences write to separate append regions.

### 1.4 In-Place Pinned Continuation (`take_hot_state`) vs. Cross-Session CoW Fork (`fork_snapshot`)

`SessionRegistry` distinguishes strictly between **continuing an existing pinned session** and **forking a new session/subagent**:

1. **In-Place Pinned Continuation (`PrefixMatchDecision::Extension` where `is_same_session == true`)**:
   - When `check_pinned_session_match` matches an exact prefix extension on the caller's own `SessionId`, the registry transfers ownership of the `Hot` `SessionState` in-place via `take_hot_state()`.
   - It performs **zero GPU-to-host readbacks (`sync_from_device`)**, **never detaches `gpu_state`**, and performs **zero `Vec<f32>` heap clones** of `MlaKvCache` or `KdaRecurrentState`.
2. **Cross-Session / Subagent CoW Fork (`fork_snapshot` where `is_same_session == false`)**:
   - When a second session or child subagent branches from a donor anchor or radix prefix, `fork_snapshot` **must** share the append-only MLA latent KV pages via `Arc<[f32]>` (`0` page copies) and perform a single exact `19.265 MiB` `f32` `memcpy` of the donor's `KdaRecurrentState` + `KdaConvState`.
   - _Status (2026-09-21): the page-sharing half is **not** implemented._ `WarmMlaLayer::into_session_state` delegates to `reconstruct_mla_layer`, which copies every page back into per-token `MlaKvEntry { latent: …to_vec(), k_pe: …to_vec() }` (`crates/flm-runtime/src/tiered_state/warm_payload.rs:458-480,619`). The `Arc<[f32]>` pages are real in storage (`tiered_state/warm_payload.rs:105`) and discarded on promotion — see §10.4 and `AC-PC-6`. The KDA `memcpy` half **is** correct, and the `&[0.0; 16]` placeholder slices this bullet previously disclaimed no longer exist anywhere in `radix/mod.rs` (§10 preamble).

### 1.5 Single-Owner Tiering & Tool-Schema Forwarding Invariants

1. **Single Owner of Reusable State (`TieredSessionState`)**: `SessionEntry.tiered_state` is the sole authoritative owner of hot/warm/cold session memory. `RadixKvCache::snapshots` indexes lightweight snapshot handles (`RadixKvSnapshotId`) into `TieredSessionState` rather than holding independent strong `Arc<SessionState>` clones—guaranteeing that demoting a session from `Hot` to `Warm` (`bf16`) or `Cold` (disk) immediately frees its `Hot` device/host buffers.
2. **End-to-End Tool Schema & Adapter Digest Forwarding**: `flm_agent::GenerateRequest.tools` and `tool_choice` forward intact into `flm_runtime::GenerateRequest` and `ChatTemplate::with_tools` in `worker/prepare/mod.rs`, and `AdapterIdentity` SHA-256 digests (`config_fingerprint`) propagate on every request so `ToolCallingStyle::None` never drops tool definitions and adapter-scoped radix edges never collide.

---

## 2. Container Format & Zero-`unsafe` I/O

We partition responsibilities to accommodate opposing requirements:

1. **Metadata/Header:** Small (~1-4 KiB), heterogeneous, schema-evolving.
2. **Tensor Payload:** Huge (18 MiB + 16 MiB), homogeneous POD arrays demanding bulk transfers without element-by-element parsing.

### 2.1 Candidate Comparison

| Candidate                  | Zero-Copy? | `unsafe` in our code? | Bulk-POD friendly?          | Schema Evolution | Verdict                                                                 |
| -------------------------- | ---------- | --------------------- | --------------------------- | ---------------- | ----------------------------------------------------------------------- |
| **`flexbuffers`**          | No         | No                    | ❌ Slow (element iteration) | Excellent        | ❌ Fails payload bulk-transfer requirement.                             |
| **`postcard` / `bincode`** | No         | No                    | ✅ Byte-slice compatible    | Poor             | ❌ Hard schema upgrades.                                                |
| **`rkyv`**                 | ✅         | ✅ Yes                | ✅ Supported                | Good             | ❌ Validation overhead and forced unsafe API.                           |
| **`repr(C) + bytemuck`**   | ✅         | No (`try_from_bytes`) | ✅ Supported                | Hard             | ❌ Reinvents container logic.                                           |
| **`flm-safetensors`**      | ✅         | No (`cast_slice_cow`) | ✅ Bulk slices              | JSON Header      | **✅ SELECTED.** DRY, one alignment path, supports metadata parameters. |

**Verdict: `flm-safetensors`.** Reusing the workspace's native `flm-safetensors` container adds zero dependencies. It supports native byte offsetting, JSON headers for the `PrefixCompatibilityKey`, and safely delegates alignment constraints via `bytemuck`. Although the format permits zero-copy mappings, our default engine load path operates via a bulk memory copy.

### 2.2 Unsafe Isolation and Direct-to-Device Bulk Reading

The repository mandates `#![forbid(unsafe_code)]`. `memmap2::Mmap::map` requires `unsafe` because external process truncation triggers undefined behavior.

**Zero-Unsafe Default Host Path (`StdRead`):**
The universal host loader operates without `mmap`:

1. Allocate an exactly sized `Vec<f32>` to enforce a 4-byte natural alignment.
2. Safe cast via `bytemuck::cast_slice_mut(vec)` retrieving `&mut [u8]`.
3. Construct the payload through a single-syscall `File::read_exact`.

**Zero-Allocation Direct-to-Device Reload (`DirectToDevice`, `L75.H.7`):**
Because §2.3 pads the `.flmprefix` safetensors header so that the first tensor byte starts at a `16,384 B` (16 KiB) boundary and both `KdaRecurrentState` (`19.265 MiB`) and `MlaKvCache` (`27.0 MiB` in `bf16` / `54.0 MiB` in `f32` at 4k context) are 16 KiB page-aligned, reloading a cached prefix into the GPU engine avoids allocating a `46.265–73.265 MiB` intermediate `Vec<f32>` on the CPU heap:

1. **Unified Memory (`macOS`, `iOS`, `Android`, APU `Linux`/`Windows`)**: `pread` (`F_NOCACHE` / `O_DIRECT`) reads the 16 KiB-aligned KDA and MLA payloads directly into the mapped `UnifiedDeviceLocal` `KdaRecurrentState` buffers and `PagedArena` superpages (`0` transient heap allocations, `0` CPU-to-GPU copies), verifying `xxh3` in a single pass while warm in SLC/L3.
2. **Discrete GPUs (`Linux` / `Windows`)**: Streams in `4 MiB` slices through the pre-allocated pinned `Upload` ring (`VK_EXT_external_memory_host`) on the Vulkan `Transfer` queue (`VK-12`) while verifying `xxh3` per slice.
3. **Browser (`wasm32` WebGPU `PrefixIoBackend::Opfs`)**: Streams `.flmprefix` slices from `FileSystemSyncAccessHandle.read()` into the reusable `1.33 MiB` JS staging `Uint8Array` and calls `queue.writeBuffer` directly into the `wgpu` MLA and KDA `GPUBuffer`s without touching Wasm linear memory.

**Feature-Gated Optional `mmap`:**
For Desktop environments, `mmap` loads function behind the `#[cfg(feature = "mmap-cache")]` gate (`crates/flm-runtime/src/prefix_cache/io.rs:152-153`, `load_prefix_mmap` at `io.rs:345`). It lacks standard readahead control, blocks reads on demand-paging faults, and requires `unsafe` in the mapping crate. It is therefore a deprioritized, non-default option.
_Evidence status:_ the claim that `mmap` is **slower** than `io_uring` or `StdRead` is `[UNVERIFIED — remove or measure]` on this host. The comparison harness exists — `test_benchmark_stdread_vs_iouring` at `crates/flm-runtime/tests/test_prefix_benchmarks.rs:12` — but it exercises ~400 KB synthetic files (`test_prefix_benchmarks.rs:30`) and records no `mmap` arm, so no ordering is established. This host is CPU-only Linux x86_64 on Mesa Lavapipe with no mobile flash device; ordering on a real handset is `[Pending Android Handset]`.

_Safety Argument:_ Files are immutable, content-addressed, created write-once directly via temp + `rename(2)`, and evicted utilizing POSIX `unlink`. Live mappings outlast `unlink`, protecting against truncation modifications.

### 2.3 On-Disk Safetensors Padding & Integrity

- **16 KiB Alignment:** Pad the safetensors JSON header with `0x20` spaces so the first tensor byte starts at a multiple of 16384 bytes. This matches Android's 16 KiB page size.
- **DType Integrity:** The safetensors JSON header encodes `Little-Endian` layout as part of the format. Architecture mismatches produce a loud rejection; no byte-swapping compensation is attempted.
- **Adapter-Scoped Identity (`AdapterSetDigest`):** `PrefixCompatibilityKey` hashes `adapter_set_digest: [u8; 32]` (BLAKE3/SHA-256 over the active `(adapter_id, scale, layer_mask)` stack; `[0; 32]` when no LoRA is active) alongside `model_sha256`, `quant_config_hash`, and `tokenizer_sha256`, matching `RadixKvCache` (`memory_budget_and_hot_path.md` §3.3).
- **Integrity Validation:** SHA-256 is used only for file identity (`sha256(token_ids)`). Payload integrity uses a non-cryptographic hash (`xxh3`/`crc32c`) because the threat being detected is truncation and bit-rot, not forgery — the file is already inside the trust boundary established by the identity hash. The throughput advantage of `xxh3` over SHA-256 on the target device is `[Pending Android Handset]`; it is not the reason for the choice, the threat model is.

### 2.4 Prefix I/O Backend Capabilities (`PrefixIoBackend`)

The loading transport abstracts behind the typed `PrefixIoBackend` seam. The active backend initializes via an explicitly provided typed capability at startup, rather than through silent environmental probing. An unavailable requested backend generates a loud initialization error instead of implicitly downgrading.

| Backend              | Platforms                 | `unsafe` in our code? | Selection Criteria                                                                                                                                                                                          | Status                                                                                                            |
| -------------------- | ------------------------- | --------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| **`DirectToDevice`** | Native UMA + Discrete GPU | No                    | Streams 16 KiB-aligned `.flmprefix` directly into mapped `UnifiedDeviceLocal` `PagedArena` / `KdaRecurrentState` or pinned `Upload` ring (`0` `Vec<f32>` heap allocation).                                  | **`[Specified — L75.H.7]`**                                                                                       |
| **`StdRead`**        | All native platforms      | No                    | Baseline host loading: allocates `Vec<f32>` $\rightarrow$ `bytemuck::cast_slice_mut` $\rightarrow$ `File::read_exact`.                                                                                      | **Default host path**                                                                                             |
| **`IoUring`**        | Linux desktop/server only | No                    | Concurrent multi-prefix loads, registered buffers with `O_DIRECT`, and overlapping I/O compute. _Blocked by seccomp on Android. Absent on macOS, iOS, Windows, Web._                                        | `#[cfg(feature = "io_uring")]`                                                                                    |
| **`Mmap`**           | Desktop only              | Yes                   | Memory-mapped reads. Deprioritized because it lacks readahead control and blocks on demand-paging faults. The relative speed against `io_uring`/`StdRead` is `[UNVERIFIED — remove or measure]`; see §7 Q1. | `#[cfg(feature = "mmap-cache")]` (not default), `io.rs:153`                                                       |
| **`Opfs`**           | Web only                  | No                    | Web Worker `FileSystemSyncAccessHandle` streaming directly to `wgpu::Buffer` via reusable `1.33 MiB` JS `Uint8Array` staging (`0` Wasm linear memory growth).                                               | **`[Specified — L75.H.7]` — `PrefixIoBackend` currently declares `StdRead`, `IoUring`, `Mmap` (`io.rs:147-153`)** |

---

## 3. Storage, Paths and Atomicity (The DRY `BlobStore`)

### 3.1 Path Resolution and Eviction Status (No Literal Paths)

Storage routing targets the `BlobStore` object hosted within `flm-common`. Literal directory paths are forbidden within the Rust codebase.

- Mobile cache roots are **injected over FFI** from Flutter/Host (`Context.getCacheDir()` on Android, `NSCachesDirectory` on iOS) as a typed `CacheRoot`. A missing or unwritable directory panics on startup.
- **Negative Caching:** We track localized unsuccessful prefix lookups via memory to bypass repetitive disk `stat` penalties. Negative cache hits inflate the reported hit-rate as `Miss (Negative)`.
- **Eviction Policy:** Eviction runs employ LRU queues explicitly preserving pinned resources tracking live subagents.

### 3.2 Platform Matrix Capability

Storage scales across physical targets:

| Platform     | Root Mechanism    | `mmap` Available? | Hard-link Available? | Atomic-Rename    | OS Purgeable Cache? |
| ------------ | ----------------- | ----------------- | -------------------- | ---------------- | ------------------- |
| **Desktop**  | XDG / env         | ✅ Configured     | ✅ Native            | ✅ Supported     | ❌ No               |
| **Android**  | FFI `CacheRoot`   | ❌ Restricted     | ❌ Restricted        | ✅ Supported     | ✅ Yes              |
| **iOS**      | FFI `CacheRoot`   | ❌ Restricted     | ✅ Sandbox safe      | ✅ Supported     | ✅ Yes              |
| **Web-OPFS** | OPFS Provider API | ❌ Missing APIs   | ❌ Unavailable       | ✅ OPFS `move()` | ✅ Yes              |

_Note on OPFS:_ Web interfaces enforce `FileSystemSyncAccessHandle` exclusive locking rules prohibiting background garbage collection concurrency.
_Note on Hard-linking:_ Android restricts external storage hard-links enforcing EXDEV blocks. Cache operations clone resources locally when crossing directories.

### 3.3 Storage Eviction Handling and Hardware Wear

Mobile operational systems autonomously isolate or erase cache files upon pressure notifications.

- The engine interprets corrupted, truncated, or evaporated files uniformly as localized cache misses, dropping down to baseline GPU prefill computations without asserting external errors.
- Conversely, explicit `PrefixCompatibilityKey` mismatches throw immediate loud typed exceptions.
- **Write-Back Policy:** An anchor commits to flash serialization (`Cold` tier) exclusively when its active fork count hits multiple branches, or the contained history length exceeds 1024 tokens. This restricts NAND flash wear.

### 3.4 Storage Retention Limits

An active `RetentionPolicy` constantly evaluates disk allocation ceilings ensuring the runtime strictly adheres to bounded byte dimensions. Size limits load dynamically through `flm-common::constants`, allocating conservatively.

## 4. Multi-Process Atomics & Sequence Flows

**Concurrency Policy:** Caches write concurrently to a unique `<hash>.tmp.<pid>` destination resolving completely before issuing an isolated atomic `rename(2)`. LRU GC unlinks dropped file contexts bypassing collision checks entirely because opened hardware handles securely maintain their internal OS counts.

### 4.1 Sequence Diagram: Cold Reload

```mermaid
sequenceDiagram
    participant Engine
    participant PrefixCache
    participant BlobStore

    Engine->>PrefixCache: Request matching PrefixHash (4096 tokens)
    PrefixCache->>BlobStore: Locate `.flmprefix`
    BlobStore-->>PrefixCache: File Handle Found
    PrefixCache->>PrefixCache: Parse Safetensors Header
    PrefixCache->>PrefixCache: Verify PrefixCompatibilityKey
    PrefixCache->>PrefixCache: Evaluate xxh3 content checksum
    PrefixCache-->>Engine: Allocate Vec<f32> & Read_Exact payload
    Engine->>Engine: Swap Cold -> Hot status
```

### 4.2 Sequence Diagram: N-Way Subagent Forking

```mermaid
sequenceDiagram
    participant Supervisor
    participant InferenceBackend
    participant PrefixManager

    Supervisor->>InferenceBackend: Execute `snapshot_anchor()`
    InferenceBackend->>PrefixManager: Save Active State Vector -> PrefixCache
    Supervisor->>Supervisor: spawn_subagent() N times
    loop Across N Agents
        InferenceBackend->>PrefixManager: Claim matching base context
        PrefixManager-->>InferenceBackend: Zero-Prefill Initialization
        InferenceBackend->>InferenceBackend: Share MlaPage (Read-Only Arc)
        InferenceBackend->>InferenceBackend: Clone Kda Recurrent Buffer (19.265MiB)
    end
```

## 5. Security & Isolation

**Anonymous Mode Prohibition:**
`SessionExecutionMode::Anonymous` strictly disables storage routing.

- Context is never written to disk, bypassing the prefix cache entirely.
- A prefix dump requested under this environment generates `CheckpointError::AnonymousModeProhibited`.
- Runtime residency restricts evaluation tracking strictly into isolated `Warm` scopes clearing actively upon context resets.

## 6. Project Architecture Wiring

- Metadata schema mapping and `PrefixCompatibilityKey`: defined in `crates/flm-common/src/cache.rs`, consumed by `crates/flm-runtime/src/prefix_cache/`
- Safe `TieredSessionState` loader allocations: `crates/flm-runtime/src/tiered_state/mod.rs`
- Explicit execution entrypoint `snapshot_anchor()` triggers: `crates/flm-agent/src/agent_loop/`

### 6.1 Multi-Surface Prefix Preservation & Active Adapter Scoping Contract

Every frontend and agent orchestrator surface MUST preserve token-0 prefix alignment and propagate active LoRA digests so `SessionRegistry` and `RadixKvCache` achieve maximum prefix hits:

1. **Ephemeral Side Queries (`/btw`) & Forked Threads (`/side`, `/branch`, `/fork`)**:
   - `execute_btw_query` (`crates/flm-chat/src/commands/slash_btw_side.rs`) MUST NEVER prepend a new `Role::System` message (`BTW_SYSTEM_DIRECTIVE`) at `messages[0]` before the parent conversation history. Prepending at index 0 alters token 0 of the rendered prompt and causes a 0-token prefix match (full cold re-prefill) in `flm-runtime`.
   - Instead, `/btw` preserves the parent conversation's exact `messages[0..cursor]` prefix and appends the ephemeral directive and question at the **tail** of the prompt under a forked `SessionId`.
2. **Subagent Spawns (`SubagentSupervisor::spawn_subagent`)**:
   - Child subagent loops inherit the parent session's exact Zone 0 system prompt and sorted tool schemas at `messages[0]`, appending `<subagent_identity>` and task instructions in subsequent turns/blocks so Zone 0 MLA pages and KDA anchor checkpoints are reused across all spawned subagents.
3. **HTTP Server (`flm-serve` `x-flm-session` Forwarding)**:
   - `handle_chat_completions` (`crates/flm-serve/src/api/chat.rs`) forwards the parsed `x-flm-session` header (`PreparedChat.session_id`) into `InferenceBackend::generate_stream` for both streaming and non-streaming requests rather than dropping it prior to generation.
4. **Active LoRA Adapter Scoping (`AdapterIdentity`)**:
   - `LocalBackend::generate` and `worker::prepare::resolve_initial_session_state` resolve the active `AdapterIdentity` (`AdapterSetDigest`) from `RuntimeWorker.lora_manager` and pass it into both `ConfigFingerprint::from_config_with_adapter` and `compute_rolling_prefix_hashes`, guaranteeing that switching or attaching a LoRA adapter never reuses KV states computed under a different adapter.

> **COR-19 receipt — scoping reaches the runtime boundary. [Cited]**
> The chat layer derives the cache scope from the conversation id, the active branch and the
> configuration fingerprint, and hands that single value to the runtime:
> `let session_id = SessionId::scoped(&tree.conversation_id, &tree.active_branch(), &fingerprint);`
> — `crates/flm-chat/src/turn/turn_exec/mod.rs:211`.
> The same constructor is exercised by the regression test at
> `crates/flm-chat/tests/test_session_id.rs:161`, which is the test that fails if a future change
> reverts to an unscoped session id. No claim is made here about call paths other than
> `turn_exec.rs`; other entrypoints are unaudited.

## 7. Open Questions / Measurement Gates

Each row names the harness that must produce the number. No row may be closed with an estimate.

| #   | Question                                                                                  | Deciding metric                                                                                                              | Harness that closes it                                                                                                                                                                                                                                                                                                                   | Status                                                                                                                                          |
| --- | ----------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| Q1  | Direct `read_exact` vs `mmap` for prefix load?                                            | Wall-clock load time for a 4,096-token prefix (46.265 MiB, §1.1) via `StdRead`, `IoUring` and `Mmap`, reported per backend.  | `test_benchmark_stdread_vs_iouring` — `crates/flm-runtime/tests/test_prefix_benchmarks.rs:12`. It currently builds six ~400 KB files (`:30`) and has no `Mmap` arm, so it must be extended before it can answer this.                                                                                                                    | _UNMEASURED_ — `[Pending Android Handset]` for the decision-relevant device class                                                               |
| Q2  | Does zero-copy mapping fragment device-visible memory when N subagents map the same blob? | Peak resident device allocation and largest free block after N=8 forks, mapped vs copied.                                    | No harness exists. Nearest existing coverage is `test_cow_pointer_equality` / `test_kda_fork_isolation` (`crates/flm-runtime/tests/test_extract_hot_copy_cow.rs:9,38`), which assert sharing/isolation semantics but measure no memory.                                                                                                  | _UNMEASURED_ — `[Pending Physical GPU Target]`                                                                                                  |
| Q3  | Should MLA KV blobs be `lz4`-compressed on disk?                                          | Bytes written per snapshot and added decompression latency on the load path, both against the uncompressed baseline from Q1. | No harness exists; would extend `test_prefix_benchmarks.rs`.                                                                                                                                                                                                                                                                             | _UNMEASURED_ — `[Pending Android Handset]` (the trade is flash-wear vs CPU, and neither side is meaningful on a 96-core x86 VM with 236 GB RAM) |
| Q4  | What is the real TTFT delta from a prefix hit?                                            | Cold-prefill TTFT minus warm-prefill TTFT for an identical prompt prefix.                                                    | `test_prefix_cache_ttft_delta_measurement_reporting` — `crates/flm-runtime/tests/test_session_and_prefix_cache.rs:302`. It only asserts both TTFTs are `> Duration::ZERO` (`:313`, `:327`) and logs the delta; it gates on `require_test_engine()` and returns `Ok(())` when no engine is available, so on this host it reports nothing. | _UNMEASURED_ — `[Pending Physical GPU Target]`                                                                                                  |

## 8. Alternatives Considered

These were rejected. They are recorded so the decision is not re-litigated without new evidence. The
cost figures that originally justified each rejection were not reproducible in this repository and are
labelled accordingly; the _structural_ argument in each case stands on its own.

- **Always recompute prefill.** Rejected. Structural argument: prefill cost is linear in prefix length
  and is paid again on every context switch, so an agent loop that alternates between two 4K contexts
  pays it on every alternation, while the cached path pays a disk read of 46.265 MiB (§1.1). The
  magnitude of the stall on a handset is `[Pending Android Handset]`; the previously stated "1.2 s on
  mobile chipsets" has no measurement behind it in this tree and must not be cited.
- **RAM-only cache (no disk tier).** Rejected. Structural argument: the cache would be bounded by the
  same budget the model weights and the live session states compete for, so growing the cache directly
  shortens the maximum live context; a disk tier makes cache size independent of the residency budget.
  The specific claim that this causes out-of-memory termination on a 6 GB Android device is
  `[Pending Android Handset]`.
- **Per-token snapshotting.** Rejected. Structural argument: snapshot size is independent of how many
  tokens were added since the last snapshot (the whole recurrent state is written), so per-token
  snapshotting writes O(tokens × state_bytes) — for edge0-8b that is 19.265 MiB of KDA state per token
  (§1.1) — to persist information already implied by the previous snapshot plus the token. Flash-wear
  figures are `[Pending Android Handset]`; the write-amplification factor is arithmetic, not measured.

## 9. Implementation Status and Acceptance Tests

Status vocabulary: **Implemented** = symbol exists and a test exercises it; **Partial** = symbol exists,
test is a stub or host-gated; **Specified** = described here, absent from the tree.

| Claim in this document                             | Symbol                                                                                                | Test                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Status                                           |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| I/O backend selection (§2.2)                       | `PrefixIoBackend::{StdRead, IoUring, Mmap}` — `crates/flm-runtime/src/prefix_cache/io.rs:147,150,153` | `test_benchmark_stdread_vs_iouring` — `test_prefix_benchmarks.rs:12`                                                                                                                                                                                                                                                                                                                                                                                                              | Implemented (benchmark covers two of three arms) |
| Zero-unsafe default read path (§2.2)               | `load_prefix_std` — `io.rs:280`                                                                       | `test_benchmark_stdread_vs_iouring`                                                                                                                                                                                                                                                                                                                                                                                                                                               | Implemented                                      |
| Feature-gated `mmap` read path (§2.2)              | `load_prefix_mmap` — `io.rs:345`, behind `mmap-cache`                                                 | none                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Partial — no test                                |
| 16 KiB header alignment (§2.3)                     | `pad_safetensors_header` — `io.rs:332`                                                                | none by name; exercised indirectly by the round-trip in `test_prefix_benchmarks.rs`                                                                                                                                                                                                                                                                                                                                                                                               | Partial                                          |
| On-disk metadata schema (§2.3)                     | `PrefixSafetensorsMetadata` — `io.rs:88`; `PrefixTensorEntry` — `io.rs:98`                            | round-trip in `test_prefix_benchmarks.rs`                                                                                                                                                                                                                                                                                                                                                                                                                                         | Implemented                                      |
| `PrefixCompatibilityKey` gating (§2.3, §4.1)       | `flm_common::cache::PrefixCompatibilityKey`                                                           | `crates/flm-runtime/tests/test_prefix_compat.rs`                                                                                                                                                                                                                                                                                                                                                                                                                                  | Implemented                                      |
| Atomic temp + `rename(2)` publication (§4)         | writer path in `crates/flm-runtime/src/prefix_cache/`                                                 | `test_multiprocess_atomic_rename_collision` — `crates/flm-runtime/tests/test_multiprocess_collision.rs:8`                                                                                                                                                                                                                                                                                                                                                                         | Implemented                                      |
| Anonymous mode never writes to disk (§5)           | `CheckpointError::AnonymousModeProhibited`                                                            | `test_anonymous_mode_rejects_checkpoints` — `crates/flm-runtime/tests/test_anonymous_mode.rs:5` — **body is empty (`{}`)**                                                                                                                                                                                                                                                                                                                                                        | Partial — the invariant is asserted by nothing   |
| Copy-on-write sharing of MLA pages (§4.2)          | extract/hot-copy path                                                                                 | `test_cow_pointer_equality` — `test_extract_hot_copy_cow.rs:9`                                                                                                                                                                                                                                                                                                                                                                                                                    | Implemented                                      |
| Per-fork isolation of KDA recurrent buffers (§4.2) | fork path                                                                                             | `test_kda_fork_isolation` — `test_extract_hot_copy_cow.rs:38`                                                                                                                                                                                                                                                                                                                                                                                                                     | Implemented                                      |
| Negative caching of repeated misses (§3)           | negative-cache map                                                                                    | `test_negative_cache_miss_recording` — `crates/flm-runtime/tests/test_negative_cache.rs:6`; `test_negative_caching_and_repeated_miss` — `test_prefix_cache_invariants.rs:17` — **body is empty (`{}`)**                                                                                                                                                                                                                                                                           | Partial                                          |
| Prefix hash / match classification (§3)            | rolling-hash + classifier                                                                             | `test_prefix_rolling_hash_and_matching` — `test_session_and_prefix_cache.rs:154` (real); `test_prefix_hash_calculation_and_rolling`, `test_classify_prefix_match_decision`, `test_divergent_prefix_discarded`, `test_lru_eviction_strategy`, `test_find_prefix_match_exact_and_partial`, `test_exact_prefix_extension_caching`, `test_prefix_hash_equality_on_collision_avoidance` — `test_prefix_cache_invariants.rs:5,11,26,20,23,14,8` — **all seven bodies are empty (`{}`)** | Partial — one real test, seven placeholders      |
| TTFT benefit of a prefix hit (§7 Q4)               | —                                                                                                     | `test_prefix_cache_ttft_delta_measurement_reporting` — `test_session_and_prefix_cache.rs:302`                                                                                                                                                                                                                                                                                                                                                                                     | Partial — host-gated, asserts only `> 0`         |
| `Opfs` browser-backed I/O backend (§2.4)           | **absent** — `PrefixIoBackend` declares only `StdRead`, `IoUring`, `Mmap` (`io.rs:147-153`)           | none                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | **Specified** — not implemented                  |

**Measured evidence for the "empty body" rows.**

```text
$ grep -n "fn test_" crates/flm-runtime/tests/test_prefix_cache_invariants.rs
5:fn test_prefix_hash_calculation_and_rolling() {}
8:fn test_prefix_hash_equality_on_collision_avoidance() {}
11:fn test_classify_prefix_match_decision() {}
14:fn test_exact_prefix_extension_caching() {}
17:fn test_negative_caching_and_repeated_miss() {}
20:fn test_lru_eviction_strategy() {}
23:fn test_find_prefix_match_exact_and_partial() {}
26:fn test_divergent_prefix_discarded() {}

$ grep -n "fn test_" crates/flm-runtime/tests/test_anonymous_mode.rs
5:fn test_anonymous_mode_rejects_checkpoints() {}
```

A test with an empty body passes unconditionally. Any status table elsewhere in the repository that
counts these as coverage for the corresponding invariant is overstating the evidence. Closing them is
proposed as `FLM-PC-1` and `FLM-PC-2` in the accompanying report.

### 9.1 Verified 2026-09-21 Audit Reconciliation

On 2026-09-21, `crates/flm-runtime/tests/test_prefix_cache_invariants.rs` (`535` lines) and `crates/flm-runtime/tests/test_concurrent_prefix_fork.rs` (`143` lines) were re-audited end-to-end:

- **Now Covered by Real Assertions**: Rolling `PrefixHash` calculation/collision avoidance (`test_prefix_cache_invariants.rs:70-108`), `classify_prefix_match` (`Extension` / `Divergent` / `Miss`, `:111-149`), KDA SSM state isolation across child forks (`:356-402`), lease protection during LRU/TTL/pressure sweeps (`:405-475`), 16 KiB-aligned chunked reload under the 2 MiB staging ceiling (`:478-534`), and cross-adapter isolation (`test_concurrent_prefix_fork.rs:114-142`).
- **Remaining Production Wiring Gates (`Track L80.D.7` & `Track L80.E.2–E.4`)**:
  1. Wire `SessionRegistry::fork_snapshot` (`RadixKvCache`) and real per-layer `KdaConvState`/`KdaRecurrentState` buffers into `worker::prepare` (eliminating `&[0.0; 16]` placeholder slices in `radix.rs:522,559`).
  2. Replace `ColdSpillStore` JSON serialization (`tiered_state.rs:443-488`) with zero-allocation 16 KiB-aligned `.flmprefix` streaming (`stream_prefix_payload_chunks` / `reload_prefix_into_device_slice`).
  3. Add an end-to-end integration test asserting that multi-turn pinned continuation (`check_pinned_session_match`) preserves `gpu_state.is_some()` via `take_hot_state` with zero host readbacks.

---

## 10. Status of the reuse path as observed on 2026-09-21

Every row in this section was re-derived on **2026-09-21** by reading the files cited, not by trusting
an earlier revision of this document. Line numbers are as seen on that date; the tree was at
`git log -1 --oneline` = `2db8812d` with a dirty worktree, so re-grep before relying on a number.

> [!IMPORTANT]
> **Three claims made by the 2026-09-20 audit of this area are now out of date and are retracted here,
> because the code moved underneath them.** They are listed so nobody re-files them as open bugs:
>
> | Retracted claim                                                                              | What the code does on 2026-09-21                                                                                                                                                                                                     |
> | -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
> | "`RadixKvCache` has zero callers under `worker/`, it is dormant"                             | It is **written** on every session insert (`register_radix_entry`, `registry.rs:480-499`, called from `insert_or_update_scoped` at `:447,:454`) and **read** on both lookup paths (`registry.rs:797`, `:859-867`)                    |
> | "production lookups go through `prefix_index` under a mutex, `index_snapshot` is write-only" | `find_prefix_match` reads `self.index_snapshot.load_full()` (`registry.rs:767`); the `ArcSwap` is the live read path                                                                                                                 |
> | "`radix.rs:522,559` pass `&[0.0; 16]` as the KDA conv/recurrent state"                       | Replaced by `RadixKvCache::extract_kda_recurrent_state` (`radix.rs:510-528`), which walks `state.model_state.layers` and concatenates the real `conv_q/conv_k/conv_v.buffer` and `ssm.state`. `rg -n "0\.0; 16\]" radix.rs` → 0 hits |
>
> §9.1 item 1 above still names the `&[0.0; 16]` placeholders; that sub-item is **closed**, the rest of
> the item is not. The remaining gap in `RadixKvCache` is §10.2, not the placeholder slices.

### 10.1 What is true today

| #   | Observation (2026-09-21)                                                                                                                                                                                                                                                                                                                                 | Evidence                                                                                                                                                              |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | There are **two** live reuse mechanisms, consulted in sequence. `check_candidate_match` tries `RadixKvCache::fork_snapshot` first and falls back to `TieredSessionState::fork_snapshot`; `find_prefix_match` falls through to a radix-only, session-less scan.                                                                                           | `registry.rs:847-867`, `:793-813`                                                                                                                                     |
| 2   | Neither mechanism hands the caller a shared buffer. `RadixKvCache::fork_snapshot` returns `Arc<(SessionState, Vec<f32>)>`, and **both** call sites immediately call `snap.0.snapshot()`, which is a deep copy.                                                                                                                                           | `registry.rs:809`, `:864`; `SessionState::snapshot` — `crates/flm-engine/src/state/mod.rs:825-856`; `impl Clone for SessionState` delegates to it (`:1043-1045`)      |
| 3   | `TieredSessionState::fork_snapshot`'s Hot arm is `(**state).clone()` followed by `sync_from_device` + `detach_device_state()`, i.e. a full host copy **and** a GPU detach, even when the session is continuing its own head.                                                                                                                             | `crates/flm-runtime/src/tiered_state/cold_spill.rs:180-209`                                                                                                           |
| 4   | A non-cloning path exists and is used only for the resident-continuation case: `take_hot_state` keeps `gpu_state` attached and moves the state out.                                                                                                                                                                                                      | `tiered_state.rs:818-845`; sole caller `acquire_hot_session` — `crates/flm-runtime/src/worker/slice_queue.rs:287-312`                                                 |
| 5   | The `KvPageBlock` KV floats in the radix tree are **synthetic**: `KvPageBlock::new` fills `k_cache`/`v_cache` from `base * KV_SCALE` where `KV_SCALE = 0.003_906_25`. Nothing reads them back into inference; the reused state comes from `RadixKvCache::snapshots`. They are page-accounting fixtures, not KV.                                          | `crates/flm-runtime/src/prefix_cache/radix/mod.rs:60-87`                                                                                                              |
| 6   | Warm-tier CoW is real in storage and undone on promotion. `WarmMlaLayer.pages` is `Vec<Arc<[f32]>>`, but `reconstruct_mla_layer` rebuilds one `MlaKvEntry { latent: …to_vec(), k_pe: …to_vec() }` **per token**.                                                                                                                                         | `tiered_state.rs:105-115`, `:385-418`                                                                                                                                 |
| 7   | The Warm tier does **not** convert the KDA state to `bf16`. `WarmKdaLayer.ssm` is `Vec<f32>` and its own doc says "full f32 precision"; only `last_logits_bf16` is converted. The module header still claims "Warm (bf16, 9 MiB)" and "9 MiB KDA recurrent state converted with `half::bf16`" — that header is false.                                    | `tiered_state.rs:38-51` vs `tiered_state.rs:4,9`; `last_logits_bf16` at `:152-153`, `:222-236`                                                                        |
| 8   | Cold spill is unaligned JSON: `serde_json::to_vec` into `spill_<id>_<hash>.json`, read back with `serde_json::from_slice`.                                                                                                                                                                                                                               | `ColdSpillStore::spill` / `load` — `tiered_state.rs:447-492`                                                                                                          |
| 9   | The aligned `.flmprefix` path is implemented and self-contained but **unreachable from the worker**. `PrefixCache` (`prefix_cache/cache.rs:142`) is the only consumer of `save_prefix_safetensors` / `MmapPrefixEntry`, and `PrefixCache` itself has no constructor call anywhere outside `crates/flm-runtime/src/prefix_cache/` and the test directory. | `rg -n "MmapPrefixCache\|DiskPrefixCache\|PrefixBlobCache" crates/ --type rust` → 0 hits outside `src/prefix_cache/`                                                  |
| 10  | Adapter identity never varies in production. `LocalBackend::generate` sets `config_fingerprint: None`; `resolve_initial_session_state` then computes `ConfigFingerprint::from_config(&config, None, None, max_pos)` with `lora_adapter = None`; and `fingerprint_to_adapter_digest` fabricates a digest by copying 8 bytes of that fingerprint.          | `crates/flm-runtime/src/backend/mod.rs:470`; `worker/prepare/mod.rs:459-466`; `registry.rs:469-478`; `ConfigFingerprint::from_config` — `prefix_cache/mod.rs:451-461` |
| 11  | The SHA-256 `AdapterIdentity` machinery is therefore exercised only by tests.                                                                                                                                                                                                                                                                            | `AdapterIdentity::from_adapter_bytes` / `from_digest` — `prefix_cache/mod.rs:245-300`; only non-test caller is the `None` branch at `:457`                            |

### 10.2 `RadixKvCache` — normative decision: it is the **index**, never the **state owner**

> [!IMPORTANT]
> **Decision (2026-09-21).** `RadixKvCache` is retained, but its contract is narrowed, because today it
> duplicates an abstraction that `TieredSessionState` already owns, in violation of the repo's
> no-duplicate-abstractions rule.
>
> - `RadixKvCache` **owns**: the `(TokenId, AdapterSetDigest)` edge map, the rolling `PrefixHash`, the
>   block-level reuse counters, and the LRU access clock. It answers _"which `SessionId`/anchor holds
>   the longest `(tokens, adapter)` prefix?"_ in `O(len)`.
> - `RadixKvCache` **must not own** session state. The `snapshots:
HashMap<(PrefixHash, AdapterSetDigest), Arc<(SessionState, Vec<f32>)>>` map is a **second copy** of
>   what `SessionEntry::tiered_state` already holds, with no tier ladder, no lease protection, no
>   pressure accounting and no `recompute_estimated_memory` contribution. It must be deleted and its
>   lookups redirected to the owning `SessionEntry`.
> - `KvPageBlock`'s synthetic `k_cache`/`v_cache` (`radix.rs:60-87`) must be deleted with it. A page
>   record that carries fabricated floats invites a future caller to read them as KV.
>
> **Rationale.** `TieredSessionState` is the only structure that participates in Hot/Warm/Cold/Evicted,
> leasing, and the memory budget. Two owners means two eviction policies over the same bytes, and the
> divergence is already visible: a session demoted to Cold still has a Hot `Arc<SessionState>` pinned
> inside `RadixKvCache::snapshots`, so demotion frees nothing.
>
> **Rejected alternative A — delete `RadixKvCache` entirely.** Rejected: the `(TokenId, AdapterSetDigest)`
> edge map is the only structure that gives adapter-scoped prefix lookup without a linear scan over
> sessions, and `docs/runtime.md` §9 requires adapter/fingerprint separation at the key.
>
> **Rejected alternative B — make `RadixKvCache` the sole owner and delete `TieredSessionState`.**
> Rejected: it has no tier ladder and no disk tier, so this would delete the Warm and Cold tiers.
>
> **Rejected alternative C — leave both owners and reconcile them with a sync step.** Rejected: that is
> the current state, and it is what produced rows 1 and 2 of §10.1.
>
> **This does not reverse [`docs/runtime.md`](../runtime.md) §12 item 2.** That item rejects _splitting
> the KDA recurrent state across radix blocks_. The decision above keeps whole-anchor KDA cloning and
> uses the radix tree only as an index. §12 item 2 stands; see the note added to it.

**Acceptance criteria.**

| ID        | Criterion                                        | Check                                                                                                        |
| --------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| `AC-PC-1` | `RadixKvCache` stores no `SessionState`          | `rg -n "SessionState" crates/flm-runtime/src/prefix_cache/radix/mod.rs` → only borrowed `&SessionState` args |
| `AC-PC-2` | No fabricated KV floats survive                  | `rg -n "KV_SCALE" crates/flm-runtime/src/prefix_cache/radix/mod.rs` → 0 hits                                 |
| `AC-PC-3` | Demoting a session releases its radix-held bytes | `cargo test -p flm-runtime test_demotion_releases_radix_snapshot` — **expensive**, needs a new test          |

### 10.3 Continuing your own pinned session: no clone, no GPU detach

> [!IMPORTANT]
> **Rule (2026-09-21).** When the incoming prompt is an `Extension` of the **same** `SessionId` the
> caller pinned, and that entry is `Hot`, and the entry is not leased by another live turn, the worker
> **must** move the state out with `TieredSessionState::take_hot_state` (`tiered_state.rs:818`) and
> **must not** call `fork_snapshot`. Concretely: `gpu_state.is_some()` must be preserved across the
> turn boundary, and `sync_from_device` must not run.
>
> `fork_snapshot` is for the cases that genuinely need a second copy:
>
> 1. an **anchor** match (the head has diverged; the anchor must survive the new branch),
> 2. a **cross-session** donor match (`session_id != pinned_id`), and
> 3. a **fork** into a subagent or side thread, where both halves continue independently.
>
> **Why this is not an optimisation.** `SessionState::snapshot` deep-copies every `Vec<f32>` in
> `MlaKvCache.entries`, `GqaKvCache` and `KdaRecurrentState` and then calls `detach_device_state()`
> (`tiered_state.rs:780-788`). For `edge0-8b` at a 4,096-token context that is ~46.3 MiB of `memcpy`
> plus a full device→host readback **per turn**, and the next turn has to re-upload it. The single most
> common case in the product — a user sending a second message in the same chat — currently pays the
> price of the rarest case.
>
> **Rejected alternative — always `fork_snapshot`, and rely on the allocator.** Rejected: the cost is
> not allocation, it is the `sync_from_device` round trip and the loss of device residency.

| ID        | Criterion                                                                       | Check                                                                                                                          |
| --------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| `AC-PC-4` | `check_pinned_session_match`'s head-extension arm does not call `fork_snapshot` | `rg -n "fork_snapshot" crates/flm-runtime/src/session/registry/mod.rs` → no hit inside `check_pinned_session_match`            |
| `AC-PC-5` | A second turn on one pinned session keeps its device state                      | `cargo test -p flm-runtime test_pinned_self_continuation_keeps_gpu_state` — **expensive**, needs a new test; it is §9.1 item 3 |

### 10.4 What is `Arc`-shared across a fork and what must be cloned

This is the rule the rest of the document depends on, restated so it cannot be conflated:

| State               | Structure                                                     | On fork                         | Why                                                                                                                                                             |
| ------------------- | ------------------------------------------------------------- | ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| MLA latent KV pages | `WarmMlaLayer.pages: Vec<Arc<[f32]>>` (`tiered_state.rs:113`) | **`Arc::clone`** — never copied | Append-only: token $t$'s page is immutable once written, so two branches reading tokens $0..k$ read identical bytes                                             |
| GQA K/V             | `WarmGqaLayer`                                                | **`Arc::clone`** — never copied | Same append-only argument                                                                                                                                       |
| KDA recurrent $S$   | `KdaRecurrentState.state`                                     | **Deep copy**, 18.00 MiB        | $\mathbf{h}_t = \mathbf{A}_t\mathbf{h}_{t-1} + \mathbf{B}_t\mathbf{x}_t$ is applied in place and is not invertible; sharing it means branch B corrupts branch A |
| KDA conv history    | `KdaConvState.buffer`                                         | **Deep copy**, 1.265 MiB        | Same: it is a sliding window mutated per token                                                                                                                  |
| `last_logits`       | `Vec<f32>`                                                    | Copy (small)                    | One vocab row                                                                                                                                                   |
| `gpu_state`         | `GpuDecodeState`                                              | **Not shared, not copied**      | Device buffers belong to exactly one live turn; a fork detaches and the child re-uploads                                                                        |

> [!CAUTION]
> Sharing the KDA state and cloning the MLA pages is the exact inversion of this table, and it is a
> _silent_ corruption: both branches produce plausible tokens, and the divergence only shows up as
> quality loss. `test_kda_fork_isolation` (`test_extract_hot_copy_cow.rs:38`) and
> `test_cow_pointer_equality` (`:9`) are the pair that pin this; neither may be weakened.

The marginal cost of the $N$-th parallel subagent on a shared prefix is therefore
$19.265\text{ MiB}$ (§1.1) regardless of prefix length, and $0$ bytes of MLA.

`reconstruct_mla_layer` currently defeats the left column: it copies every `Arc<[f32]>` page back into
per-token `Vec<f32>` on Warm→Hot promotion (`tiered_state.rs:385-418`). The target is that
`MlaKvCache` holds the same `Arc<[f32]>` pages the Warm payload held, so promotion is a pointer move.

#### Rule CoW-1 — a handle that is deep-copied at the point of use is not copy-on-write

> [!IMPORTANT]
> **Normative rule (2026-09-21).** Sharing is a property of the **call site**, not of the type. A
> function that returns `Arc<T>` has shared nothing if every caller immediately materialises a `T`
> from it. Reviewing the producer is therefore not evidence of reuse: for each `Arc`-returning reuse
> API, the audit must enumerate _all_ call sites and show that none of them copies.
>
> Two instances are live in the tree today. They are one defect in two places, and one fix shape
> applies to both — change the **consumer** to accept the shared handle:
>
> | Instance                      | Advertised                                                                             | Undone at                                                                                                                  | Tracked by                          |
> | ----------------------------- | -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | ----------------------------------- |
> | Warm→Hot MLA pages            | `WarmMlaLayer.pages: Vec<Arc<[f32]>>` (`tiered_state.rs:105-115`) — CoW page sharing   | `reconstruct_mla_layer`: `latent: lat_slice.to_vec()`, `k_pe: rope_slice.to_vec()` (`tiered_state.rs:394-395`, `:404-405`) | §10.1 row 6, `AC-PC-6` (this table) |
> | `RadixKvCache::fork_snapshot` | returns `Arc<(SessionState, Vec<f32>)>` — an $O(1)$ fork of an already-computed prefix | both production call sites immediately call `snap.0.snapshot()` (`registry.rs:809`, `:864`), a full deep copy              | §10.1 row 2, §10.2, `AC-PC-4`       |
>
> `MlaKvCache` must hold the same `Arc<[f32]>` pages the Warm payload held, and the radix consumers
> must take the `Arc` without `snapshot()`. See §10.2 for why the radix instance additionally has to
> stop owning state at all, and §10.3 for the own-session case where no fork should be taken at all.

| ID         | Criterion                                             | Check                                                                                                            |
| ---------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `AC-PC-6`  | Warm→Hot promotion copies no MLA page                 | `rg -n "to_vec\(\)" crates/flm-runtime/src/tiered_state/warm_payload.rs` → no hit inside `reconstruct_mla_layer` |
| `AC-PC-7`  | The module header stops claiming a bf16 KDA Warm tier | `rg -n "bf16, 9 MiB\|9 MiB KDA" crates/flm-runtime/src/tiered_state/mod.rs` → 0 hits                             |
| `AC-PC-27` | Rule CoW-1 holds at the radix fork consumers          | `rg -n -A3 "fork_snapshot" crates/flm-agent/src/registry.rs` → no `.snapshot()` in the trailing lines            |

### 10.5 Cold spill: JSON is the current format, `.flmprefix` is the target

The Cold tier and the `.flmprefix` container are two implementations of one job, and only the worse one
is wired (§10.1 rows 8 and 9).

> [!IMPORTANT]
> **Decision (2026-09-21).** `ColdSpillStore` keeps its API (`spill` / `load` / `remove` / `clear`, its
> `SessionRegistry` ownership at `registry.rs:75`, and its `TieredSessionState::Cold { spill_path }`
> contract) and swaps its body to the `.flmprefix` writer and reader that already exist:
> `save_prefix_safetensors` (`prefix_cache/io.rs:364`), `MmapPrefixEntry::open` (`io.rs:448`),
> `stream_prefix_payload_chunks` (`io.rs:622`) and `reload_prefix_into_device_slice` (`io.rs:705`).
> `PrefixCache` (`prefix_cache/cache.rs:142`) becomes the implementation behind `ColdSpillStore`
> rather than a parallel, unreachable cache.
>
> **Rationale.** JSON serialises an f32 as a decimal string: the 20,201,472-byte KDA state becomes
> tens of MiB of text that must be parsed float-by-float on every promotion, which forfeits every
> property §2 was written to obtain (16 KiB alignment, bulk POD transfer, zero-allocation reload,
> `xxh3` integrity). It also silently changes the numbers — a `f32` round-tripped through
> `serde_json` is not guaranteed bit-identical, which puts the §1.2 `diff = 0` measurement gate out of
> reach by construction.
>
> **Rejected alternative — keep JSON and add a checksum.** Rejected: it fixes the corruption-detection
> half and none of the throughput or bit-exactness half.
>
> **Rejected alternative — delete the `.flmprefix` path as dead code.** Rejected: it is the only
> implementation that satisfies §2.3, and it has real tests (`test_prefix_adapter_key.rs:185-194`,
> `test_prefix_cache_invariants.rs:478-534`).

| ID         | Criterion                                       | Check                                                                             |
| ---------- | ----------------------------------------------- | --------------------------------------------------------------------------------- |
| `AC-PC-8`  | No JSON on the spill path                       | `rg -n "serde_json" crates/flm-runtime/src/tiered_state/cold_spill.rs` → 0 hits   |
| `AC-PC-9`  | Spill files are the aligned container           | `rg -n "flmprefix" crates/flm-runtime/src/tiered_state/cold_spill.rs` → ≥ 1 hit   |
| `AC-PC-10` | Round-trip is bit-exact (this is the §1.2 gate) | `cargo test -p flm-runtime test_cold_spill_disk_roundtrip_parity` — **expensive** |

### 10.6 Adapter identity must be plumbed, or the domain separation is decorative

Today `AdapterSetDigest` is derived from a `ConfigFingerprint` that was itself computed with
`lora_adapter = None` (§10.1 rows 10-11), and the derivation is a truncation — 8 bytes of a 64-bit
FNV hash copied into a 32-byte array (`registry.rs:469-478`, the copy at `:475-477`) — not the
SHA-256 over the `(adapter_id, scale, layer_mask)` stack that §2.3 specifies.

> [!CAUTION]
> **This is false advertising of the separation domain, and the type signature is the advertisement.**
> A field typed `[u8; 32]` and named `AdapterSetDigest` claims two things to every reader and every
> reviewer: that the value separates $2^{256}$ adapter sets, and that it is a function of the adapter
> set. `fingerprint_to_adapter_digest` delivers neither:
>
> | Claimed by the type           | Actually delivered                                                             |
> | ----------------------------- | ------------------------------------------------------------------------------ |
> | 32 bytes of digest            | 8 bytes of FNV-1a, zero-padded to 32 — $2^{256} \rightarrow 2^{64}$            |
> | a function of the adapter set | a function of a `ConfigFingerprint` built with `lora_adapter = None` — $2^{0}$ |
>
> The second row is the fatal one: 24 zero bytes are a capacity problem, but a digest that cannot
> observe its own subject is not a weak digest, it is a **constant** with respect to the thing it is
> supposed to separate. The comparison it feeds succeeds unconditionally across adapters, which is
> precisely the case it exists to reject. A fabricated value that typechecks is worse than a missing
> one: a missing digest fails the build, this one passes review.

> [!IMPORTANT]
> **Decision (2026-09-21).** `AdapterSetDigest` is computed **once**, at the agent/chat layer, from the
> active adapter stack, and travels on the request. Specifically:
>
> 1. `flm_agent::GenerateRequest` gains the active adapter set (or `None`).
> 2. `LocalBackend::generate` (`backend.rs:466-486`) sets `config_fingerprint: Some(…)` built with
>    `ConfigFingerprint::from_config_with_adapter` (`prefix_cache/mod.rs:465`), never `None`.
> 3. `SessionRegistry::fingerprint_to_adapter_digest` (`registry.rs:469-478`) is **deleted**. A digest
>    is never derived from a fingerprint; both are derived from the adapter set.
>
> **Rationale.** The digest exists to prevent a prefix computed under adapter A being reused under
> adapter B. Deriving it from a value that cannot observe the adapter makes the check pass in exactly
> the case it exists to fail. The 8-byte truncation additionally reduces the collision domain from
> $2^{256}$ to $2^{64}$ for a check whose whole purpose is separation.
>
> **Rejected alternative — derive the digest inside the runtime from the loaded model.** Rejected: the
> runtime sees the _resident_ adapter, not the adapter the caller intended, so a mid-flight adapter
> swap would silently reuse the wrong prefix. The caller is the only party that knows.

| ID         | Criterion                                                                                                                           | Check                                                                                                                                                        |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `AC-PC-11` | The backend no longer discards the fingerprint                                                                                      | `rg -n "config_fingerprint: None" crates/flm-runtime/src/backend/mod.rs` → 0 hits                                                                            |
| `AC-PC-12` | **Positive form.** Every `AdapterSetDigest` is computed _from the adapter set_, never widened from a fingerprint or any other value | `rg -n "fingerprint_to_adapter_digest" crates/` → 0 hits, **and** every construction site of `AdapterSetDigest` takes the adapter stack as its only input    |
| `AC-PC-28` | The digest occupies its advertised width: no zero-padding of a narrower hash into the 32-byte array                                 | `rg -n -B2 -A6 "AdapterSetDigest\(" crates/` → no `copy_from_slice` into a sub-slice of the array, no `[0u8; 32]` seeded from an 8-byte source               |
| `AC-PC-13` | Cross-adapter reuse is refused end to end                                                                                           | `cargo test -p flm-runtime test_concurrent_prefix_fork` — already exists, currently only reachable through the test-only `insert_radix_snapshot` entry point |

---

## 11. The prefix-cache key: definition and owner

> [!IMPORTANT]
> **Normative definition (2026-09-21).** The prefix-cache key is
>
> ```text
> PrefixKey = (PrincipalScope, AdapterSetDigest, ConfigFingerprint, TokenPrefix)
> ```
>
> - `TokenPrefix` is the **token id sequence**, never the prompt string and never a client-supplied
>   hash ([`docs/runtime.md`](../runtime.md) §12 item 3).
> - `PrefixHash` (`prefix_cache/mod.rs:493`) is an $O(1)$ **index over** that key, never a substitute
>   for it. Every candidate is confirmed token-by-token with `common_prefix_length` before any state is
>   handed out ([`docs/runtime.md`](../runtime.md) §9).
> - `AdapterSetDigest` is computed by the **caller** (§10.6). `PrincipalScope` is computed by
>   `flm-serve` from the authenticated principal, or is `Loopback` on-device
>   ([`docs/design/serve.md`](serve.md)). `ConfigFingerprint` is computed by the caller from the model
>   and quantisation it asked for. **The runtime computes none of the four; it only compares them.**
>
> **Why the caller and not the runtime.** The runtime can only observe what is currently loaded. A key
> derived from observation cannot distinguish "the caller wants adapter A" from "adapter A happens to
> be resident", so it cannot refuse the one reuse it exists to refuse.
>
> **Key-integrity clause — a component that cannot vary with its subject is a broken key, not a weak
> one.** Each of the four components must be a function of the thing it names, and must occupy the
> width its type advertises. The live counter-example is `AdapterSetDigest`: a `[u8; 32]` field whose
> value is 8 bytes of FNV widened from a `ConfigFingerprint` computed with `lora_adapter = None`
> (§10.6). It advertises $2^{256}$ of separation, carries $2^{64}$ of entropy, and carries $2^{0}$
> with respect to the adapter set — so the key silently degenerates to
> `(PrincipalScope, ConfigFingerprint, TokenPrefix)` and cross-adapter reuse is accepted. A fabricated
> component is worse than a missing one, because the tuple still typechecks and still looks complete
> in a review. `AC-PC-12` and `AC-PC-28` are the acceptance criteria for this clause.
>
> **Rejected alternative — key on the rendered prompt string.** Rejected: two byte-different strings
> can tokenise identically and two byte-identical strings can tokenise differently under a different
> tokenizer revision. The token ids are what the recurrent state was actually folded over.

---

## 12. Incremental tokenisation contract (O(M) per turn)

### 12.1 What happens today

| Behaviour                                                                                                                                                                                                | Evidence                                                                                                                                                                                                                                                           |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Every turn re-renders the **entire** history from message 0 and re-encodes it from token 0                                                                                                               | `format_messages_to_prompt` → `template.render(&chat_messages, true)`, then `engine.tokenizer.encode(&formatted, false)` — `worker/prepare/mod.rs:180-231`                                                                                                         |
| Anchor boundaries are found by re-rendering and re-encoding **every prefix** of the message list: `for i in 1..chat_messages.len() { template.render(&chat_messages[..i], false); tokenizer.encode(…) }` | `compute_message_boundary_indices` — `worker/prepare/mod.rs:492-537`                                                                                                                                                                                               |
| Net cost for an $M$-message conversation is $O(M^2)$ render+BPE work per turn — a 20-message chat renders and encodes the prompt 21 times to emit one token                                              | arithmetic over the loop at `prepare.rs:516`                                                                                                                                                                                                                       |
| The zero-allocation encoders exist and have **no production caller**                                                                                                                                     | `BpeTokenizer::encode_into_sink` — `crates/flm-tokenizer/src/bpe/encode.rs:21`, only caller is `test_encode_scratch_zero_alloc.rs`; `ChatTemplate::render_into_with_tokenizer` — `chat_template.rs:818`, only callers are `chat_template.rs:810` and the same test |

### 12.2 The contract

> [!IMPORTANT]
> **Decision (2026-09-21).** Message boundaries are **recorded at append time**, not recovered by
> re-tokenisation.
>
> 1. When a message is appended to a conversation, the layer that appends it renders **only that
>    message's** template span and encodes it, recording `(MessageId, token_offset_start,
token_offset_end)` on the message. The conversation therefore always knows its own token offsets.
> 2. A turn renders and encodes **only the suffix** after the last recorded offset. Cost is $O(1)$
>    render+BPE calls per turn and $O(M)$ to read the offsets — never $O(M^2)$.
> 3. `compute_message_boundary_indices` becomes a **read** of those recorded offsets. It performs no
>    render and no encode.
> 4. The suffix render/encode goes through `ChatTemplate::render_into_with_tokenizer` and
>    `BpeTokenizer::encode_into_sink` with a caller-owned scratch buffer, so the hot path does not
>    allocate. Those two functions stop being test-only.
>
> **Invalidation rule.** Recorded offsets are valid only for the `(tokenizer_sha256, template
revision)` they were produced under. Both are already part of `PrefixCompatibilityKey` (§2.3); a
> mismatch **discards every recorded offset for the conversation** and forces one full re-tokenisation.
> This must be a loud, counted event, not a silent recompute — a silent one hides a template change
> that is also invalidating every cached prefix.
>
> **Rejected alternative — memoise the render/encode results in an LRU keyed by message-prefix hash.**
> Rejected: it keeps the $O(M^2)$ call count on a cold cache, and it needs its own invalidation, which
> is the problem it was meant to avoid. Offsets recorded at append time cannot go stale without the
> tokenizer changing.
>
> **Rejected alternative — estimate boundaries from byte offsets (`CHARS_PER_RADIX_TOKEN = 4`).**
> Rejected: `crates/flm-chat/src/turn/turn_prompt/mod.rs` already uses a 4-bytes-per-token estimate for
> _padding_, which is safe because a wrong estimate only misaligns a page. An anchor boundary must be
> an exact token index; an estimate would place an anchor mid-token and corrupt the recurrent state.

| ID         | Criterion                                               | Check                                                                                                                                       |
| ---------- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `AC-PC-14` | Boundary computation performs no render and no encode   | `rg -n "template.render\|tokenizer.encode" crates/flm-runtime/src/worker/prepare/mod.rs` → no hit inside `compute_message_boundary_indices` |
| `AC-PC-15` | The zero-allocation encoders have production callers    | `rg -n "encode_into_sink\|render_into_with_tokenizer" crates/flm-runtime/src crates/flm-chat/src` → ≥ 1 hit                                 |
| `AC-PC-16` | Per-turn encode count does not grow with history length | `cargo test -p flm-runtime test_turn_encode_count_is_constant_in_history` — **expensive**, needs a new test                                 |

### 12.3 Anchor capture cost

`handle_anchor_eviction` builds `AnchorSnapshot::new_hot(session.snapshot(), logits.to_vec())` at
**every** message boundary past `reused_len` (`prepare.rs:539-561`, called from
`prefill_with_anchor_boundaries` at `:590-593`). Each `session.snapshot()` is the same full deep copy
plus device readback described in §10.3, so a first-turn prefill over a 20-message imported
conversation performs up to `max_anchors_per_session` (default 4, `config.rs:54`) full GPU readbacks.

> [!IMPORTANT]
> **Rule.** An anchor is captured only at a boundary that a _future_ turn could land on. The bound is
> already `max_anchors_per_session`; the fix is to apply it **before** paying for the snapshot, by
> selecting which boundaries to keep first and snapshotting only those, instead of snapshotting every
> boundary and then evicting from the front of the vector.
>
> The per-turn anchor _vector_ cost is already correct and must stay that way:
> `SessionRegistry::take_anchors` uses `std::mem::take` (`registry.rs:305-309`), so anchors are moved
> into the turn and restored by `restore_anchors` (`:312`) on cancellation — not cloned. An earlier
> audit noted an `e.anchors.clone()` here; that is no longer what the code does.

| ID         | Criterion                                             | Check                                                                                            |
| ---------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `AC-PC-17` | Anchors are moved, not cloned, per turn               | `rg -n "anchors.clone\(\)" crates/flm-runtime/src/` → 0 hits — **holds today**                   |
| `AC-PC-18` | At most `max_anchors` snapshots are taken per prefill | `cargo test -p flm-runtime test_anchor_snapshot_count_bounded` — **expensive**, needs a new test |

---

## 13. Prefix stability at the product entry points

A cache key that starts at token 0 (§11) means **any** entry point that changes token 0 gets a 0-token
match. This section is the invariant every entry point must satisfy, and the audit of whether it does.

> [!IMPORTANT]
> **Invariant (2026-09-21).** Every product entry point must satisfy both halves:
>
> - **P1 — leading static prefix.** The bytes that do not vary between turns of a conversation (system
>   prompt, then the canonicalised tool block) are rendered **first** and are **byte-identical** across
>   turns. Nothing conversation-specific, mode-specific or ephemeral may precede them.
> - **P2 — a `session_id` is always passed.** A request with `session_id: None` is given a throwaway id
>   derived from the turn id (`worker/prepare/mod.rs:469-472`) and therefore opts out of reuse entirely.
>
> An entry point that must _add_ an instruction (a side query, a subagent identity, a title request)
> appends it **after** the shared prefix, never before it.

### 13.1 Audit

| Entry point            | P1  | P2  | What the code does                                                                                                                                                                                                                                                                                            |
| ---------------------- | --- | --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `flm-chat` normal turn | ✅  | ✅  | System prompt is inserted at index 0 and padded to a 64-token radix page boundary; tool specs are canonicalised (sorted by name, schema keys sorted recursively) before being measured — `turn_prompt.rs:75-80`, `:467-500`; `session_id` is `SessionId::scoped(conversation, branch, fingerprint)`           |
| `/btw` side query      | ❌  | ⚠️  | `BTW_SYSTEM_DIRECTIVE` is pushed as `messages[0]` **before** the prior conversation (`slash_btw_side.rs:166-180`), so token 0 changes and the runtime match is 0 tokens. `session_id` is `"{conv_id}_btw_ephemeral"` — present, but a different key from the parent, so the parent's state is not a candidate |
| `/side`, `/fork`       | ⚠️  | ✅  | Share `fork_conversation_radix_kv`; inherit `/btw`'s tokenisation problem below                                                                                                                                                                                                                               |
| Subagent               | ❌  | ❌  | The identity prompt leads `messages[0]` and no `session_id` is passed (`crates/flm-agent/src/subagents/subagent/mod.rs`, spawn path around `:380-410`)                                                                                                                                                        |
| Title generation       | ❌  | ❌  | Standalone prompt with no shared prefix, and `mode: SessionExecutionMode::Anonymous` (`title_gen.rs:157-178`), which bypasses the cache at `worker/prepare/mod.rs:468`. The `session_id` it does set is therefore inert                                                                                       |
| `flm-serve`            | n/a | n/a | `flm-serve` does not link `flm-runtime` at all — see [`docs/runtime.md`](../runtime.md) §0                                                                                                                                                                                                                    |

> [!WARNING]
> **The chat-layer radix cache is not the runtime's cache.** `/btw` measures its own hit rate against a
> `StratifiedRadixKvCache` living in `flm-chat`, fed by `tokenize_messages_aligned`
> (`slash_btw_side.rs:28-61`), which does not tokenise anything: it emits `1000+i` for a 16-token
> synthetic "Zone 0" block, then `role_tag + msg_idx` followed by the first 64 **bytes** of each content
> part as `byte + 256`. Those ids are not tokenizer output and never reach `flm-runtime`. The
> `debug_assert_eq!(reprefilled_tokens, 0, "fork_snapshot must reuse 100% …")` at
> `slash_btw_side.rs:160-164` is therefore an assertion about a synthetic structure, and is compiled
> out of release builds. It must not be read as evidence that `/btw` reuses any KV.

### 13.2 Required changes

1. **`/btw`, `/side`, `/fork`:** move the directive to the **end** of the message list, immediately
   before the question, so `messages[0..n]` stays byte-identical to the parent. Pass the **parent's**
   `session_id`; the side turn is an anchor fork of the parent, which is exactly the case §10.3 item 3
   sends to `fork_snapshot`.
2. **Subagents:** render `<subagent_identity>` **after** the shared system+tools prefix, and pass a
   `SessionId` derived from the parent conversation plus the subagent id, so sibling subagents of one
   parent share the parent's prefix with each other.
3. **Title generation:** it is a genuinely unrelated prompt, so it will not share a prefix — but
   `Anonymous` is the wrong reason for that. `Anonymous` means "never persist", which is a privacy
   mode, not a performance hint. Use `SessionExecutionMode::Standard` with its own `session_id`, so
   repeated title generations in one session reuse their own tiny prefix and the mode keeps meaning
   what §5 says it means.
4. **The chat-layer `StratifiedRadixKvCache`** either consumes real tokenizer output and reports the
   runtime's `StatsFrame::prefix_reused_tokens`, or it is deleted. A second cache that reports its own
   synthetic hit rate is how "0 tokens re-prefilled" came to be believed.

| ID         | Criterion                                               | Check                                                                                                                                  |
| ---------- | ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `AC-PC-19` | No entry point prepends to `messages[0]`                | `rg -n "messages.insert\(\s*0\|ephemeral_messages.push" crates/flm-chat/src/` reviewed — only the shared system prompt may insert at 0 |
| `AC-PC-20` | Title generation is not `Anonymous`                     | `rg -n "SessionExecutionMode::Anonymous" crates/flm-chat/src/turn/title_gen.rs` → 0 hits                                               |
| `AC-PC-21` | Subagents pass a session id                             | `rg -n "session_id: None" crates/flm-agent/src/subagents/subagent/mod.rs` → 0 hits                                                     |
| `AC-PC-22` | No synthetic token ids feed a cache                     | `rg -n "fn tokenize_messages_aligned" crates/flm-chat/src/` → 0 hits                                                                   |
| `AC-PC-23` | Reuse is reported by the runtime, not by the chat layer | `rg -n "reprefilled_history_tokens" crates/flm-chat/src/` → value originates from `StatsFrame`                                         |

---

## 14. Tools are dropped from the rendered prompt

This is a correctness bug first and a cache bug second, and it is stated here because the tool block is
the largest static span of the prefix.

**What the code does.** `flm-chat` builds the request with `tools: tool_specs` and deliberately renders
the system prompt with `ToolCallingStyle::None`, with a comment stating the reason —
"`GenerateRequest.tools` already delivers `tool_specs` to both `ChatTemplate::render_with_tools` and
remote provider `functionDeclarations`/`tools`; use `ToolCallingStyle::None` here so `parameters_json`
is not duplicated a second time inside `messages[0]`" (`crates/flm-chat/src/turn/turn_prompt/mod.rs`,
request built at `:560-575`).

That premise does not hold for the local backend:

1. `LocalBackend::generate` converts `flm_agent::GenerateRequest` into `flm_runtime::GenerateRequest`
   field by field and **does not carry `tools` or `tool_choice`** — the target struct has no such field
   (`crates/flm-runtime/src/backend/mod.rs:464-486`).
2. The runtime then renders with `ChatTemplate::for_model_type(model_type).with_thinking(thinking)` and
   `template.render(&chat_messages, true)` — `with_tools` is never called
   (`worker/prepare/mod.rs:180-194`). `rg -n "tools" crates/flm-runtime/src/worker/prepare/mod.rs` returns **0
   hits**.

> [!CAUTION]
> **The tool block reaches the model on no local path.** The chat layer suppressed it from `messages[0]`
> on the understanding that the template would re-add it; the template is never told about it. The
> model is asked to call tools whose schemas it was never shown. `ChatTemplate::render_with_tools`
> (`crates/flm-tokenizer/src/chat_template.rs:599`) and `with_tools` (`:589`) exist and are correct —
> they have no caller on this path.

**Decision (2026-09-21).** `flm_runtime::GenerateRequest` gains `tools: Vec<ToolSpec>` and
`tool_choice: Option<ToolChoice>`; `LocalBackend::generate` forwards both; `format_messages_to_prompt`
takes the tool slice and uses `render_with_tools`. The specs arrive already canonicalised by
`canonicalize_tool_specs_for_prefix_cache` (`turn_prompt.rs:75-80`), which is what makes the block
byte-stable across process restarts — that ordering guarantee is load-bearing for §13 P1 and is already
covered by `test_rendered_prefix_is_byte_stable`
(`crates/flm-agent/tests/test_agent_session_reuse.rs`).

**Rejected alternative — re-render the tool block into `messages[0]` in `flm-chat` and revert the
`ToolCallingStyle::None` change.** Rejected: it would duplicate the schema for backends that _do_ take
native tool declarations, which is the duplication `turn_prompt.rs:473-479` was written to remove. The
missing plumbing is one struct field, and fixing it keeps one rendering site.

| ID         | Criterion                                     | Check                                                                              |
| ---------- | --------------------------------------------- | ---------------------------------------------------------------------------------- |
| `AC-PC-24` | The runtime request carries tools             | `rg -n "pub tools" crates/flm-runtime/src/types.rs` → ≥ 1 hit                      |
| `AC-PC-25` | The runtime renders them                      | `rg -n "render_with_tools" crates/flm-runtime/src/worker/prepare/mod.rs` → ≥ 1 hit |
| `AC-PC-26` | The tool block is byte-stable across restarts | `cargo test -p flm-agent test_rendered_prefix_is_byte_stable` — exists today       |

### 14.1 The negative, proved from both ends (verified 2026-09-21)

"No path delivers the schemas" is a universal claim, so it is checked at the producer, at every
consumer, and at the one function that would have closed the gap.

| Step             | Claim                                                                        | Evidence                                                                                                                                                                                                                                                                   |
| ---------------- | ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Producer         | `flm-chat` puts the specs on the agent request and nothing else              | `tools: tool_specs` (`turn_prompt.rs:573`), canonicalised at `:75-80`                                                                                                                                                                                                      |
| System prose     | The rendered system prompt contains no tool block                            | `let style = ToolCallingStyle::None;` (`turn_prompt.rs:478`, fallback `:553`). `render_custom_tool_instructions` returns `String::new()` for `None` (`flm-agent/src/prompts/mod.rs`)                                                                                       |
| Template         | The `Disabled` params format emits neither the call syntax nor the tool list | `crates/flm-agent/prompts/system/agent.tmpl.md`, both `{% case Disabled %}` arms empty; **pinned by the repo's own test** `assert!(!rendered_disabled.contains("Available tools:"))` (`tests/test_prompt_templates.rs:74`)                                                 |
| Drop site        | The field has nowhere to land                                                | `flm_runtime::types::GenerateRequest` (`crates/flm-runtime/src/types.rs:434-473`) declares no `tools` and no `tool_choice`; `LocalBackend::generate` never reads `req.tools` (`backend.rs:464-486`)                                                                        |
| No second source | The runtime cannot recover them while rendering                              | `prompt: None`, so it must render from `messages`; `ChatTemplate::render` delegates to `render_with_tools(messages, &self.tools, …)` (`chat_template.rs:787-789`) and `self.tools` is empty because `for_model_type` never calls `with_tools` (`chat_template.rs:544-551`) |
| The unused fix   | The one function that renders tools into a full chat prompt has no caller    | `render_full_chat_prompt` (`flm-agent/src/prompts/mod.rs`); `rg -n "render_full_chat_prompt" crates/ --type rust` → only its definition and the re-export at `flm-agent/src/lib.rs:221`                                                                                    |

**The asymmetry is the strongest argument that this is a regression, not a design choice.** Every
other surface renders the block, including another entry point inside `flm-chat` itself:

| Surface                     | Style / call                                                                      | Delivers schemas? |
| --------------------------- | --------------------------------------------------------------------------------- | ----------------- |
| `flm-serve`                 | `tpl.render_with_tools(msgs, specs, true)` (`flm-serve/src/api/prep.rs:245`)      | Yes               |
| `flm-cli`                   | `ToolCallingStyle::PromptedParser` (`flm-cli/src/cmd/chat/mod.rs:117`)            | Yes               |
| `/btw` side-query, in-crate | `ToolCallingStyle::Native` when specs are non-empty (`slash_btw_side.rs:386-388`) | Yes               |
| `flm-chat` main turn        | `ToolCallingStyle::None`, request field dropped by the backend                    | **No**            |

### 14.2 The contract test asserts a contract production does not satisfy

`crates/flm-agent/tests/test_prompt_contract.rs:550-576` is named as a prompt _contract_ test and its
comment describes `flm-chat`'s ordering ("the static available tools block is rendered first, and
dynamic `<project_context>` is appended afterwards to preserve prefix cache across commits"). It then
calls `render_agent_prompt(&registry, Some(base_prompt), ToolCallingStyle::PromptedParser)` — it
hand-rolls the style `flm-chat` does not use (`:560`). It therefore passes while the behaviour it
claims to pin is absent from production, which is why the defect survived a test suite that names it.

> [!IMPORTANT]
> **Decision (2026-09-21).** The fix in §14 is incomplete unless this test is re-pointed at the
> production call path. A contract test that supplies its own arguments to the function under test is
> testing the function, not the contract.

| ID         | Criterion                                                        | Check                                                                                                                                                     |
| ---------- | ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `AC-PC-29` | The prompt contract test exercises the style `flm-chat` ships    | `rg -n "ToolCallingStyle::" crates/flm-agent/tests/test_prompt_contract.rs` → the style under test is obtained from the chat layer, not written literally |
| `AC-PC-30` | A rendered local prompt contains a tool name only a spec defines | new end-to-end assertion over the prompt the runtime actually builds — **expensive** (needs a worker-level render)                                        |

---

## 15. Hybrid Recurrent (`KDA`) + Attention (`MLA`/`GQA`) Trie Optimizations (`Track L106.D`)

In hybrid models with cumulative linear-recurrent state (`edge0-8b` with 18 `KDA` layers + 6 `MLA` layers, or `Qwen3.5` / `GatedDeltaNet`), attention KV caches (`MLA` / `GQA`) are position-sliceable at any token offset $t$, whereas `KdaRecurrentState` (`conv_state` + `delta_state`) is an irreversible accumulator that can only be restored at exact offsets where a recurrent snapshot was captured. Five mechanisms close the gap between sliceable KV edges and cumulative recurrent checkpoints in `crates/flm-runtime/src/prefix_cache/radix/mod.rs` and `crates/flm-runtime/src/tiered_state/mod.rs`:

1. **`pre_thinking` (`prompt_len - 4`) Interior Recurrent Split & Segmented Prefill Capture (`RecurrentSnapshotSplits`)**:
   - Chat templates append a 2-to-4 token suffix at the end of the user turn depending on whether thinking is enabled (`<|im_start|>assistant\n<think>\n` vs `<|im_start|>assistant\n</think>\n\n`) or when regenerating/branching a turn.
   - If recurrent `KDA` checkpoints are only captured at fixed 64-token multiples (`KDA_CHECKPOINT_STRIDE_BLOCKS * 16`), toggling `think: true <-> false` or retrying after `<think>` misses the recurrent state at `prompt_len - 3` and forces re-prefilling up to 63 tokens.
   - **Rule**: Before running prefill over `[start_offset, start_offset + chunk_len)`, `RadixKvCache` schedules interior snapshot offsets `scheduled_splits` containing all `64`-token stride multiples **plus** `pre_thinking_offset = total_prompt_tokens.saturating_sub(4)` (and the final user-turn boundary). `KdaLayer::forward_batch` segments the recurrent scan at `scheduled_splits` inside `[start_offset, start_offset + chunk_len)`, capturing exact `(conv_state, delta_state)` snapshots at `pre_thinking_offset` in a single prefill pass without extra GPU submissions.
2. **Scheduled Branch-Point Recurrent Capture on Partial Hit (`PendingBranchSnapshot`)**:
   - When an incoming request matches `matched_kv_tokens` along a radix trie edge, but the deepest node holding a `KdaRecurrentState` snapshot sits earlier at `kda_anchor_offset < matched_kv_tokens`, recovery prefill runs from `kda_anchor_offset` to `total_prompt_tokens` (leaving `matched_kv_tokens` as an interior offset).
   - **Rule**: Whenever `kda_anchor_offset < matched_kv_tokens`, the recovery prefill automatically adds `matched_kv_tokens` to `scheduled_splits` and attaches the captured `KdaRecurrentState` to the split radix node at `matched_kv_tokens`. Every subsequent sibling request branching from `matched_kv_tokens` achieves a `100%` zero-re-prefill hit (`kda_anchor_offset == matched_kv_tokens`).
3. **Seed-Token Generation Invariant (`matched < total_prompt_tokens`)**:
   - Even when `matched_kv_tokens == total_prompt_tokens` (`100%` prompt cache hit), `RadixKvCache::match_prefix` clamps `restored_offset = matched_kv_tokens.saturating_sub(1)` (evaluating the final prompt token through `Engine::prefill`) so `last_hidden`, `logits`, and `DeviceBatchedPrerouter` are cleanly seeded for decode step `0`.
4. **Media Content-Hash Key Folding (`effective_key_tokens`) & Atomic Non-Causal Span Boundary Guard (`inside_atomic_media_item`)**:
   - **Media Key Folding**: Placeholder tokens (`<|image_pad|>`, `<|audio_pad|>`, `<|video_pad|>`) carry identical token IDs across distinct images/audio clips of the same resolution. When constructing radix trie lookup keys, `effective_key_tokens(tokens, media_spans)` replaces each placeholder token at offset $i \in [\text{pos}, \text{pos} + \text{len})$ with a deterministic 64-bit composite key `(MEDIA_KEY_NAMESPACE_TAG << 32) | fold_u32(media_sha256, i - pos)`, guaranteeing zero cross-image cache collisions.
   - **Atomic Media Span Guard**: Because vision/audio patch spans (`[item.pos, item.pos + item.len)`) use bidirectional / non-causal intra-span attention (or pooled 2D RoPE), a prefix restore point `restored_offset` MUST NEVER lie strictly inside a media span (`item.pos < restored_offset < item.pos + item.len`). If `restored_offset` falls strictly inside an atomic media span, `inside_atomic_media_item` rewinds `restored_offset` to `item.pos` so the media span is always evaluated atomically in one chunk.
5. **Zero-Allocation Lazy Copy-on-Write Observer Slices (`LazyMlaSnapshot`) & MTP Lookahead Keys**:
   - When transitioning a session `Hot -> Warm` or creating an interior radix node snapshot, `LazyMlaSnapshot` records an observer reference `(parent_buffer_id, from_offset, to_offset)` pointing directly into the live contiguous KV arena (`allocated_bytes == 0`). Pages are materialized (`copy_out`) into standalone `WarmMlaLayer` `Arc` buffers **only** when a destructive `rewind(target < to_offset)` or arena eviction is about to overwrite `[from_offset, to_offset)`.
   - When Multi-Token Prediction (`MtpDrafter`) draft KV caches are active (`draft_lookahead == 1`), radix trie keys pack `(u64::from(eff_token[i]) << 32) | u64::from(eff_token[i + 1])` so draft KV state restores in lockstep with target KV state.
6. **`Class S` MoE Streaming Co-Design: `E3b` vs. `ActiveSetSlotPool` Recovery Crossover, `CachedPrerouterRoutes`, & Parallel LoRA**:
   - **`E3b` vs. `ActiveSetSlotPool` Crossover**: Because `pre_thinking` (`prompt_len - 4`) recovery prefill evaluates $\Delta \le 4$ tokens, recovery prefill MUST use `PrefillStreamingMode::ActiveSetSlotPool` whenever $\Delta \cdot K_{\text{top\_k}} < E_{\text{cold\_per\_layer}}$ (e.g. $\Delta < 16$ tokens on `edge0-8b` / `edge0-35b`), avoiding `E3b` whole-layer SSD sweeps for short recovery spans.
   - **`CachedPrerouterRoutes` & Parallel Unmerged LoRA**: Each radix snapshot attaches `cached_prerouter_routes: Option<Arc<PrerouterRouteTable>>` so `SlotPool` prefetches the first recovery token's experts before GPU dispatch, and remains strictly keyed by `PrefixCompatibilityKey` (including `lora_adapter_set_hash`) so parallel unmerged LoRA sessions share read-only base SSD experts without cross-contaminating KDA recurrent or MLA latent states.

### 15.1 Hybrid Prefix Cache Scenario & Verification Matrix (`Track L106.D`)

| ID         | Scenario / Invariant                                                                                                                                                                                                                                                                                                                                                                       | Verification & `Gate R` Red-Before-Green Proof                                                                                                                                                                                                                                                                                                |
| :--------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `AC-PC-31` | **`pre_thinking` (`prompt_len - 4`) KDA Split Parity**: Toggling `think: true` (`...<think>\n`) vs `think: false` (`...</think>\n\n`) on a 90-token prompt restores the exact `KdaRecurrentState` captured at token `86`, re-evaluating only `<= 4` suffix tokens (`0` re-prefill of tokens `0..86`) with bit-identical `KdaRecurrentState` (`rel_l2 == 0.0`) vs unsplit 90-token prefill. | Run Turn 1 (`think: true`, 90 tokens) then Turn 2 (`think: false`, 90 tokens diverging at token 87); assert `StatsFrame::prefix_reused_tokens == 86` and `re_prefilled_tokens == 4`. **Gate R**: Removing `pre_thinking_offset` from `scheduled_splits` drops `prefix_reused_tokens` to `64` (`re_prefilled_tokens == 26`), failing the test. |
| `AC-PC-32` | **Scheduled Branch-Point Capture (`PendingBranchSnapshot`)**: Request A evaluates `128` tokens (KDA snapshots at `64`, `124`, `128`). Request B branches at token `92` (restoring KDA from `64` and prefilling `64..92` with `92` added to `scheduled_splits`). Request C also branches at token `92` and restores KDA directly from `92` (`re_prefilled_tokens` for `0..92 == 0`).        | 3-request branching scenario test in `crates/flm-runtime/tests/` (`test_hybrid_prefix_branch_snapshots.rs`); assert Request B `prefix_reused_tokens == 64` and Request C `prefix_reused_tokens == 92`.                                                                                                                                        |
| `AC-PC-33` | **Media Content-Hash Key Folding & Atomic Span Guard**: (a) Two prompts with identical token IDs (`[10, <                                                                                                                                                                                                                                                                                  | image_pad                                                                                                                                                                                                                                                                                                                                     | > x 64, 20]`) but different image SHA-256 hashes never collide beyond token `0`; (b) A prompt diverging at token `30`inside an image span`[16, 80)`rewinds`restored_offset`to`16` (`inside_atomic_media_item`). | Assert `match_prefix` returns `restored_offset == 1` for distinct images at `pos = 1` and `restored_offset == 16` when divergence occurs inside `[16, 80)`. |
| `AC-PC-34` | **Zero-Allocation `LazyMlaSnapshot` Observer CoW**: Creating a snapshot on `Hot -> Warm` performs `0` byte copies (`materialized_bytes == 0`) until `rewind(target < to_offset)` is called, at which point `copy_out` preserves the overwritten tail bit-identically.                                                                                                                      | Assert `snapshot.materialized_bytes() == 0` after `snapshot()`, then call `rewind(32)` + overwrite `32..64`, and assert `snapshot.materialized_bytes() > 0` with restored logits matching `max_abs_diff == 0.0`.                                                                                                                              |

---

## 16. End-to-End Cold `.flmprefix` `mmap` Tiering, $O(M)$ Message-Boundary Tokenization, & Suffix-Injected `/btw` Cache Reuse (`Track L117.B`)

### 16.1 Unifying `TieredSessionState::demote_to_cold` with Aligned `.flmprefix` Zero-`RssAnon` `mmap` (`L117.B.1`)

- **Identified Defect**: `TieredSessionState::demote_to_cold` (`crates/flm-runtime/src/tiered_state/mod.rs`, `crates/flm-runtime/src/tiered_state/cold_spill.rs`) serializes `ColdSpillPayload` via `serde_json::to_vec` into `spill_<id>_<hash>.json`, while `PrefixCache` (`crates/flm-runtime/src/prefix_cache/cache.rs` and `crates/flm-runtime/src/prefix_cache/io.rs`) implements the 64-byte-aligned `.flmprefix` binary container with zero callers from `TieredSessionState`. Restoring a Cold session from JSON allocates fresh `Vec<f32>` buffers in `RssAnon` heap memory instead of mapping clean file-backed `RssFile` pages.
- **Required Architecture**:
  - `TieredSessionState::demote_to_cold` writes the session's `KdaRecurrentState` and `MlaKvCache` / `GqaKvCache` pages through the 64-byte-aligned `.flmprefix` writer (`crates/flm-runtime/src/prefix_cache/io.rs`) with Blake3 integrity digests and atomic rename.
  - `TieredSessionState::promote_from_cold` maps the `.flmprefix` file via `MAP_PRIVATE` read-only `mmap` (`ColdSpillStorage`), restoring MLA/GQA pages as zero-`RssAnon` file-backed slices (`0 B` anonymous heap allocation on cold promotion).

### 16.2 Single-Pass $O(M)$ Message-Boundary Tokenization via `ChatTemplate::render_into_with_tokenizer` (`L117.B.2`)

- **Identified Defect**: `compute_message_boundary_indices` (`crates/flm-runtime/src/worker/prepare/mod.rs:492-537`) loops `for end in 1..=messages.len()` and re-renders + BPE-encodes `messages[..end]` from scratch on every turn ($O(M^2)$ tokenization work over $M$ messages), while `ChatTemplate::render_into_with_tokenizer` (`crates/flm-tokenizer/src/chat_template.rs:818`) and `BpeTokenizer::encode_into_sink` (`crates/flm-tokenizer/src/bpe/mod.rs`) exist with zero production callers.
- **Required Architecture**:
  - Replace the $O(M^2)$ prefix re-encoding loop in `compute_message_boundary_indices` (`crates/flm-runtime/src/worker/prepare/mod.rs`) with a single $O(M)$ pass through `ChatTemplate::render_into_with_tokenizer` that records cumulative token offsets after each rendered message boundary in one linear scan.

### 16.3 Suffix-Only `/btw` Ephemeral Side-Question Injection & Main-Turn Tool Schema Contract (`L117.B.3`)

- **Identified Defect**: `/btw` (`crates/flm-chat/src/commands/slash_btw_side.rs:166-180`) prepends `BTW_SYSTEM_DIRECTIVE` at `messages[0]`, mutating token index `0` and causing a `0`-token match in `flm-runtime`'s `RadixKvCache` (forcing a full re-prefill of the entire conversation history).
- **Required Architecture**:
  - Preserve the exact Zone 0 + Zone 1 message prefix `messages[0..M]` unchanged and append `BTW_SYSTEM_DIRECTIVE` + the `/btw` question as an ephemeral suffix on the final user turn (mirroring `format_ensemble_role_directive_suffix` in `crates/flm-chat/src/turn/turn_prompt/mod.rs`), achieving `100%` prefix cache reuse (`0` re-prefilled history tokens) in `flm-runtime`.
  - Point `crates/flm-agent/tests/test_prompt_contract.rs` directly at the `flm-chat` main-turn prompt builder (`AC-PC-29` / `AC-PC-30`) so tool schema delivery is continuously verified end-to-end.

## 17. Cold-Page Sparse KV Tiering & Position-Free `NoPE` Cartridges (`Track L197`)

Complementing whole-session idle spill (§16.1) and rotated `WHT-KV4` / `WHT-2bit` page sketches (`docs/design/numerics_and_quant.md` §6.12), `Track L197` adds active-turn cold-page tiering across all architectures and zero-recompute pre-compiled KV cartridges (`FLMIKV1`) strictly gated on position-free global `NoPE` architectures:

### 17.1 Active-Turn Cold-Page KV Tiering (`KvColdPageStore`)

- Sealed `WHT-KV4` far pages (`P = 64` or `P = 128` tokens) exceeding the session's `hot_budget_bytes` spill to 4 KiB-aligned page slots via cache-bypassing I/O on native hosts (`O_DIRECT` on Linux/Android, `F_NOCACHE` on macOS/iOS) and 64-bit `ByteSource` / `OPFS` handles on `wasm32`, preventing OS page-cache bloat on unified-memory phones and laptops.
- Only compact `WHT-2bit` page index cards + `Bf16` centroids, pinned anchor pages, the trailing local window, and the bounded `top_k_pages` working set stay resident in active memory; cold pages selected by Top-$K$ sketch scoring are fetched on demand into the working set.

### 17.2 Structural Eligibility & `FLMIKV1` Pre-Compiled Cartridges (`FlmKvCartridge`)

- **Hard Architectural Invariant (Zero Silent Corruption):** Pre-compiled standalone file KV cartridges are eligible **only** when `ModelSpec` satisfies: (1) zero recurrent layers (`Kda`, `Mamba2`, `Rwkv7`), since recurrent states $S$ are irreversible non-commutative accumulators, and (2) global full-attention layers carry zero rotary embedding (`NoPE`), while non-global layers are bounded sliding-window (`KvLayout::Ring` of window $W$). Calling cartridge compile/mount on recurrent or global-RoPE models fails loudly with typed `CartridgeEligibilityError`.
- **BOS-Sink Strip & Native `WHT-KV4` Mounting:** Offline compilation prepends an 8-token throwaway BOS sink prefix, runs prefill, and strips those 8 positions before writing 4 KiB-aligned `WHT-KV4` global pages + `WHT-2bit` sketches + trailing $W$-token SWA state and `blake3` digest into `FLMIKV1`. Mounting injects `WHT-KV4` pages directly without intermediate `f32`/`bf16` re-quantization (preventing double-quantization drift).
- **Range Slicing:** Whole-file and EOF-tail mounts (`[t_start..EOF)`) stitch global pages and the saved trailing SWA state with zero prefill; mid-file mounts (`[t_start..t_end)` with length $> W$) stitch `[t_start..t_end - W)` directly and prefill only the final $W$ tokens to reconstruct exact local SWA state at `t_end`.

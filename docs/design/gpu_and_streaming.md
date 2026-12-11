# GPU and Streaming

> [!IMPORTANT]
> **How to read this document.** §4 specifies `gpu-compute`; §7 specifies the streaming subsystem; §21
> specifies the browser backend. Section numbers mirror [DESIGN.md](../../DESIGN.md).
>
> This document is subordinate to **DESIGN §1.6 (execution classes and host tiers)**. Where §7 talks
> about slot pools and §21 about browsers, the governing vocabulary is §1.6's: class **S** (streamed
> MoE), class **R** (resident MoE), class **D** (dense), and tiers **T0–T3** derived from _measured_
> device memory. §7.0 carries the equation that decides which class a host can serve; §21.10 maps the
> browser onto it.
>
> Anything marked **[Specified]** is a design intention. Anything marked **[UNVERIFIED]** is a number
> this repository cannot currently substantiate. Anything marked **[Pending …]** requires hardware that
> is not available on the machine this document was last edited on (a CPU-only Linux x86_64 VM running
> Mesa Lavapipe).

## 4. Layer 0 — `gpu-compute` extensions

### 4.1 The baseline this section was written against

> [!IMPORTANT]
> **Historical baseline (closed in M0 / L1.G).** Prior to M0, `gpu-compute` (~3,510 LoC) allocated one `vkAllocateMemory` per `Buffer<T>` with no suballocation or `TRANSFER_SRC|DST` flags, submitted and waited on a fence after every individual dispatch under a global mutex, and restricted `naga` to SPIR-V 1.0 (`Capabilities::IMMEDIATES` only). All M0/L1.G architecture upgrades (`CommandList` batching, `DescriptorCache`, `Heap` suballocation with `MemoryPolicy::UnifiedDeviceLocal`, `VkPipelineCache`, timeline semaphores, `Error::DeviceLost`, and Lavapipe CI) are now implemented in `crates/gpu-compute` — see **§4.6** for current architecture and measured overhead.

### 4.2 Why that is not enough

Three showstoppers:

1. **Submit-per-dispatch.** One decode token issues on the order of 500–1500 dispatches. At ~50–200 µs of
   submit+fence latency each, that is 25–300 ms of pure overhead per token. **Everything else is a rounding
   error next to this.** Worse, the mutex is held across the fence wait, so multithreaded dispatch serialises
   including GPU idle time.
2. **One allocation per buffer, always host-visible, no transfer usage.** We need thousands of tensors,
   sub-allocated from a few large arenas, with device-local placement on discrete GPUs and a mapped staging
   ring for uploads. MoltenVK also caps `maxMemoryAllocationCount`. And since descriptors are always
   `offset 0 / WHOLE_SIZE`, suballocation is _structurally_ impossible without changing the `Binding` trait
   (which is currently sealed, so downstream crates cannot even work around it).
3. **The shader capability set is closed.** f16, subgroups, atomics and bindless are gated behind one line in
   `reflect.rs` (`Capabilities::IMMEDIATES`) plus the SPIR-V 1.0 target version plus the empty device feature
   chain. Subgroup ops need SPIR-V ≥ 1.3; atomics are rejected outright by reflection, which blocks
   atomic scatter-add in MoE combine.

### 4.3 Required features

Ordered by necessity. **P0 = v1 cannot work without it.** The "MVK" column records whether MoltenVK 1.4.2
(verified by dumping the extension strings from the installed `libMoltenVK.dylib`) can support it on the
primary development target.

| ID        | Feature                                                                                                                                                                                                                                                                 | Pri    | MVK | Notes                                                                                                                                                                                                                                                                                                                                                                              |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ | --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **VK-0**  | **Fix the remaining defects** — fix the timeout use-after-submit soundness bug, add a `DeviceLost` error, add Rust CI (`build`/`test`/`clippy`/`fmt`/`doc`), close the dispatch-test gaps listed in §4.5. _(The build break and the missing README are already fixed.)_ | **P0** | —   | Do this first. Building on a crate whose execution path still has soundness holes is how you spend a week debugging the wrong layer.                                                                                                                                                                                                                                               |
| **VK-1**  | **Command lists**: record N dispatches + barriers into one `CommandList`, submit once, wait once. Reusable/re-recordable.                                                                                                                                               | P0     | ✅  | The single highest-impact change.                                                                                                                                                                                                                                                                                                                                                  |
| **VK-2**  | **Explicit barriers**: `cmd.barrier()` (shader-write → shader-read) between dependent dispatches inside a list.                                                                                                                                                         | P0     | ✅  | Pairs with VK-1.                                                                                                                                                                                                                                                                                                                                                                   |
| **VK-3**  | **Suballocation**: `Arena`/`Heap` API; `Buffer` becomes `(handle, offset, len)` into a large `VkDeviceMemory`. Respect `minStorageBufferOffsetAlignment`.                                                                                                               | P0     | ✅  |                                                                                                                                                                                                                                                                                                                                                                                    |
| **VK-4**  | **Buffer slices as bindings**: bind `buffer.slice(off..len)` — descriptor `range`/`offset`. Requires unsealing/extending `Binding`.                                                                                                                                     | P0     | ✅  | Needed for slot pools and for viewing one expert inside an arena.                                                                                                                                                                                                                                                                                                                  |
| **VK-5**  | **Memory policy**: `Device`, `Upload`, `Readback`, `UnifiedDeviceLocal` (host-visible **and** device-local — the Apple/Android fast path). Add `TRANSFER_SRC\|DST` usage to every buffer.                                                                               | P0     | ✅  | On UMA this removes the staging copy entirely: `mmap` → `memcpy` → done. **Mobile detail:** `Readback` MUST request `VK_MEMORY_PROPERTY_HOST_CACHED_BIT`, otherwise CPU reads over UMA (e.g. for router indices) will stall at ~10 MB/s on Snapdragon/Mali GPUs.                                                                                                                   |
| **VK-6**  | **Persistent mapping**: `map()` once, keep the pointer; `flush_range` for non-coherent memory.                                                                                                                                                                          | P0     | ✅  | Also drop the host-side memset of every zero-initialised allocation.                                                                                                                                                                                                                                                                                                               |
| **VK-7**  | **`cmd.copy_buffer(src, dst, regions)`**                                                                                                                                                                                                                                | P0     | ✅  | Staging → device on discrete GPUs. Impossible today (no transfer usage flags).                                                                                                                                                                                                                                                                                                     |
| **VK-8**  | **Descriptor set caching / `VK_KHR_push_descriptor`**                                                                                                                                                                                                                   | P0     | ✅  | Per-dispatch descriptor allocation is a per-token cost multiplied by ~1000.                                                                                                                                                                                                                                                                                                        |
| **VK-9**  | **Pipeline cache** (`VkPipelineCache`) persisted to disk                                                                                                                                                                                                                | **P0** | ✅  | Upgraded from P1: on MoltenVK, SPIR-V → MSL → Metal pipeline compilation costs **100 ms+ per kernel**. With ~30 templated kernels that is a multi-second cold start on _every_ run. Highest-ROI easy fix in the whole list.                                                                                                                                                        |
| **VK-10** | **Specialization constants**                                                                                                                                                                                                                                            | P1     | ✅  | Bake tile sizes / `head_dim` / `group_size` per variant. `Template` already approximates this, but each variant is a full recompile — pairs with VK-9.                                                                                                                                                                                                                             |
| **VK-11** | **Timeline semaphores**                                                                                                                                                                                                                                                 | P0     | ✅  | Critical for CPU↔GPU pipelining and IO overlap. **Mobile detail:** This makes Vulkan 1.2 a hard minimum requirement. Older phones that only support Vulkan 1.0/1.1 cannot wait on host IO without stalling the entire queue.                                                                                                                                                      |
| **VK-12** | **Multi-queue / async transfer**                                                                                                                                                                                                                                        | P2     | ⚠️  | On macOS, MoltenVK exposes a single queue family, so overlap comes from _batching_ (VK-1). However, **Android GPUs (Adreno/Mali) often expose independent compute and transfer queues**. We must query queue families and use a dedicated transfer queue for the IO staging uploads if available.                                                                                  |
| **VK-13** | **Subgroup ops + `VK_EXT_subgroup_size_control`**: naga `Capabilities::SUBGROUP`, SPIR-V `lang_version ≥ (1,3)`, expose `subgroupSize`.                                                                                                                                 | P1     | ✅  | Apple SIMD width is 32, Adreno is often 64/128, Mali can be 16. We must query it and fall back to `workgroup` shared-memory reductions if `subgroupSize` < 32 (our MoE routing bucket size).                                                                                                                                                                                       |
| **VK-14** | **Device limits introspection**: `maxStorageBufferRange`, `maxPerStageDescriptorStorageBuffers`, `minStorageBufferOffsetAlignment`, `nonCoherentAtomSize`, `maxMemoryAllocationCount`, `timestampPeriod`, subgroup properties, heap sizes.                              | P1     | ✅  | Today `DeviceInfo` exposes 7 limits and **no memory information at all**.                                                                                                                                                                                                                                                                                                          |
| **VK-15** | **`VK_EXT_memory_budget`** queries                                                                                                                                                                                                                                      | P1     | ✅  | Drives LRU capacity at runtime instead of a hardcoded 64.                                                                                                                                                                                                                                                                                                                          |
| **VK-16** | **Timestamp queries** → per-kernel profiling                                                                                                                                                                                                                            | P1     | ✅  | Also `VK_EXT_host_query_reset`, `VK_EXT_calibrated_timestamps`. Accuracy caveats on Apple GPUs.                                                                                                                                                                                                                                                                                    |
| **VK-17** | **f16**: `VK_KHR_shader_float16_int8` + `VK_KHR_16bit_storage`, naga `SHADER_FLOAT16`, `Scalar::F16`, `ShaderType for half::f16`.                                                                                                                                       | P2     | ✅  | v1 uses f32 activations, so this is an _optimisation_, not a blocker.                                                                                                                                                                                                                                                                                                              |
| **VK-18** | **8-bit storage** (`VK_KHR_8bit_storage`)                                                                                                                                                                                                                               | P3     | ✅  | Only if we move away from u32-packed 4-bit. WGSL has no `u8`, so probably never.                                                                                                                                                                                                                                                                                                   |
| **VK-19** | **Indirect dispatch** (`vkCmdDispatchIndirect`) + `INDIRECT_BUFFER` usage                                                                                                                                                                                               | P2     | ✅  | Data-dependent expert token counts without a host readback.                                                                                                                                                                                                                                                                                                                        |
| **VK-20** | **Validation layers + `VK_EXT_debug_utils`** toggle, object naming                                                                                                                                                                                                      | **P0** | ✅  | Upgraded from P1: VK-1/VK-2 introduce manual synchronisation, and without validation those bugs are invisible and non-deterministic.                                                                                                                                                                                                                                               |
| **VK-21** | **Multithreaded recording**: per-thread command pools, secondary command buffers; stop holding the mutex across the fence wait.                                                                                                                                         | P2     | ✅  |                                                                                                                                                                                                                                                                                                                                                                                    |
| **VK-22** | **Cooperative matrix** (`VK_KHR_cooperative_matrix`)                                                                                                                                                                                                                    | P3     | ❌  | **Verified absent from MoltenVK 1.4.2** (nor `VK_NV_cooperative_matrix`). Metal's `simdgroup_matrix` is not exposed. Hand-tiled FMA + threadgroup memory only. The design must never depend on it.                                                                                                                                                                                 |
| **VK-23** | **Buffer device address**                                                                                                                                                                                                                                               | P3     | ✅  | Bindless-style expert addressing.                                                                                                                                                                                                                                                                                                                                                  |
| **VK-24** | **Software-rasteriser test path** (lavapipe / SwiftShader) + graceful skip when no GPU                                                                                                                                                                                  | P1     | —   | Makes kernel tests runnable in CI. `DeviceKind::Cpu` already exists and ranks last; nothing installs or selects one.                                                                                                                                                                                                                                                               |
| **VK-25** | **Atomics in shaders** — currently _rejected_ by reflection (`TypeInner::Atomic` → `UnsupportedResource`).                                                                                                                                                              | P2     | ✅  | Blocks atomic scatter-add for MoE combine and any dynamic work queue.                                                                                                                                                                                                                                                                                                              |
| **VK-26** | **`VK_EXT_external_memory_host`** — import host pointer as `VkDeviceMemory`.                                                                                                                                                                                            | P2     | ❌  | **Spike complete**: Absent on MoltenVK 1.4.2. Moreover, GPU MMUs cannot service page faults on file-backed `mmap` regions without driver panics/crashes. **Superseded by `UnifiedDeviceLocal` + Direct I/O**: NVMe controller DMAs directly into persistently mapped GPU buffers (`F_NOCACHE` / `O_DIRECT`), providing true hardware zero-copy streaming without page cache bloat. |
| **VK-27** | **Bump instance API to 1.2/1.3 + a feature-negotiation layer** (`.require_f16()`, `.require_subgroups()`, …) reporting what was actually granted.                                                                                                                       | P1     | ✅  | Prerequisite for VK-11/13/17/23. Everything is an extension at API 1.1.                                                                                                                                                                                                                                                                                                            |
| **VK-28** | **Descriptor indexing / bindless** (`VK_EXT_descriptor_indexing`, naga `*_BINDING_ARRAY`)                                                                                                                                                                               | P3     | ✅  | Also unlocks Metal argument buffers, which would relieve the 31-slot limit.                                                                                                                                                                                                                                                                                                        |

> [!WARNING]
> **Hard limits to design around, not features to add.** `maxStorageBufferRange` is a `uint32_t` ⇒ **no single
> bound storage buffer may exceed 4 GiB − 1**, on any platform. The 3.9 GB expert region is right at that
> line and must be sharded across arenas regardless. On Apple Silicon a single `MTLBuffer` is additionally
> capped at roughly half of unified memory. And without argument buffers, Metal offers ~31 buffer slots per
> stage — minus what MoltenVK reserves for push constants and buffer-size buffers — so **keep bindings per
> kernel to ≤ 8** and pass offsets through push constants instead.

### 4.4 Proposed API sketch

```rust
// --- allocation -------------------------------------------------------------
let heap = ctx.heap(MemoryPolicy::Device,  512 << 20)?;   // device-local arena
let ring = ctx.heap(MemoryPolicy::Upload,   64 << 20)?;   // persistently mapped
let a: Buffer<f32> = heap.alloc(4096)?;                   // suballocated
let view = a.slice(1024..2048);                           // zero-cost binding view
ring.mapped_mut()[..n].copy_from_slice(bytes);            // no map/unmap churn

// --- batched execution ------------------------------------------------------
let mut cmd = ctx.command_list()?;
cmd.copy_buffer(&ring.slice(0..n), &expert_slot)?;        // VK-7
cmd.barrier(Stage::Transfer, Stage::Compute)?;            // VK-2
cmd.dispatch(&rmsnorm, rmsnorm.linear(1536), &[&x, &w, &y])?;
cmd.barrier_compute()?;
cmd.dispatch_with(&qmm, qmm.grid(512, 1), &[&y, &wq, &sc, &bi, &out], &QmmParams { .. })?;
let fence = cmd.submit()?;                                // ONE submit
fence.wait()?;                                            // or: timeline value (VK-11)
```

### 4.5 Testing `gpu-compute` itself

- Keep the existing GPU tests; add `#[ignore]`-gated GPU tests plus a lavapipe path (**VK-24**) so CI runs them.
- New tests per feature: arena alignment/exhaustion/fragmentation, slice bounds validation, command-list
  ordering (dispatch B observes dispatch A's writes **only** with a barrier — and a deliberate
  _negative_ test that validation layers flag the missing barrier), persistent-map coherency,
  copy_buffer correctness, descriptor-cache reuse, timeline ordering.
- A `bench/` harness measuring: submits/sec, dispatches/sec inside one list, host→device GB/s per memory
  policy. These numbers set the engine's design constants.

### 4.6 Execution-Model Blockers & Benchmarks (L1.G)

Decode token generation requires executing 500–1500 dispatches per token across 24 layers.
In milestone L1.G, four foundational architecture changes were implemented to sustain this throughput:

1. **Descriptor Set Caching (`CommandList::dispatch_with`)**:
   Eliminated per-dispatch descriptor set allocations from the descriptor pool. The `DescriptorCache` maintains
   an internal mapping keyed by `(vk::PipelineLayout, Vec<(vk::Buffer, vk::DeviceSize, vk::DeviceSize)>)`. When the
   same buffer bindings and layout are reused across dispatches (such as repeated matrix-vector and elementwise operations),
   cached `vk::DescriptorSet` handles are rebound without driver allocation churn. The descriptor pool was expanded
   to 4,096 max sets and 16,384 storage/uniform buffers to accommodate complex multi-layer sequences.

2. **Record-Once / Replay-Many (`CommandList`)**:
   `CommandList::begin` operates without `VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT`. Upon completion of initial recording,
   `CommandList::submit()` transitions the command buffer to executable state and records the submission fence. Subsequent
   invocations of `submit()` wait on and reset the fence, resubmitting the existing recorded command buffer directly to
   the queue without re-recording host commands. Dynamic values (token indices, sequence positions) are passed via push constants.

3. **Multi-Queue / Async Transfer (`Context`)**:
   Device creation queries all available physical device queue families. If a dedicated transfer queue family exists,
   distinct compute and transfer queues are created with priority `[1.0]` across separate queue create infos.
   If only a single unified compute/transfer family is exposed (as on MoltenVK / Apple Silicon), `Context::create_device`
   requests `queue_count = 2` from that family if available, establishing concurrent execution queues that map to
   independent `MTLCommandQueue` instances. This enables background NVMe/staging uploads to proceed concurrently with compute.

4. **Secondary Command Buffers (`SecondaryCommandList` / `vkCmdExecuteCommands`)**:
   `SecondaryCommandList` enables pre-recording reusable layer-level dispatch graphs. A primary `CommandList` executes
   these via `execute_commands(&[&secondary])`.

#### Empirical Benchmark Results (Apple M1 Pro, 1500 Dispatches)

Measured in `crates/gpu-compute/tests/dispatch_overhead.rs` (L1.40 & L1.41):

- **1,500 Dispatches**:
  - Host recording time: **1.89 ms** (**1.26 µs / dispatch**)
  - Submit + wait wall-clock time: **6.94 ms**
  - GPU execution time (timestamp query): **4.86 ms** (**3.24 µs / dispatch**)
  - Peak RSS: **82.89 MB** (strictly satisfying the `< 100 MB` budget)
- **Submit Round-Trip Cost (240 dispatches, 20 iterations)**:
  - 1 monolithic submit (1 sync): **1.21 ms**
  - 24 submits (1 per layer, 24 syncs): **3.05 ms**
  - Marginal submit+fence cost: **~79.8 µs / sync**
  - Total per-layer-sync overhead per token: **1.84 ms** (comfortably within the 50 ms / 20 tok/s decode budget)

> [!NOTE]
> **Provenance.** These figures are attributed to `crates/gpu-compute/tests/dispatch_overhead.rs`, which
> exists in the tree, run on an Apple M1 Pro. They cannot be reproduced on the current CPU-only Linux
> host, where the only Vulkan ICD is Mesa Lavapipe, so they are **[Pending Apple Silicon]**
> re-verification. Re-run the test and re-record the machine before quoting them in a report; a submit
> cost of ~79.8 µs on MoltenVK says nothing about the same cost on lavapipe, on Adreno, or on WebGPU.

---

## 7. Layer 3 — `flm-stream`: the streaming subsystem

This is the heart of ferrisLM and the part that most deserves a clean-sheet Rust design. The Python
`StreamingSwitchGLU` is a 1400-line class with four interleaved execution paths and ~20 boolean knobs. We
replace it with three orthogonal components.

### 7.0 The equation that sizes this subsystem

Everything in §7 — slot count, prefetch depth, IO thread count, whether a host can run class **S** at
all — is downstream of one expression, which is DESIGN §1.6.2:

$$\text{bytes/token} = (1 - h)\times k \times B \times L_{\text{moe}}$$

- $h$ — expert-cache hit rate, measured by `StreamingMetrics::hit_rate`
  (`crates/flm-stream/src/residency_tickets.rs:85`; the struct is at `:52`) [citation corrected
  2026-09-21 — `residency.rs:99` was stale]
- $k$ — top-k (`num_experts_per_tok`)
- $B$ — expert bundle size in bytes (`BUNDLE_BYTES`, `crates/flm-stream/src/store.rs:17`) — the **8B**
  geometry only; see [`docs/moe.md`](../moe.md) §9.2 for why it must not be used as a slot size
- $L_{\text{moe}}$ — number of MoE layers

Both models, derived from the authoritative configs — `models/edge0-8b/config.json` and
`models/edge0-35b/config.json`. `B` is `3 × (weight + scales + biases)` for the gate/up/down
projections at 4-bit with group size 64:

| Quantity                    | `flm-8b`                                | `flm-35b`                                                                 |
| --------------------------- | --------------------------------------- | ------------------------------------------------------------------------- |
| `hidden_size`               | 1536 (`models/edge0-8b/config.json:20`) | 2048 (`text_config.hidden_size`)                                          |
| `moe_intermediate_size`     | 512 (`models/edge0-8b/config.json:30`)  | 512 (`text_config.moe_intermediate_size`)                                 |
| `num_experts`               | 128 (`models/edge0-8b/config.json:39`)  | 256 (`text_config.num_experts`)                                           |
| `num_experts_per_tok` ($k$) | 8 (`models/edge0-8b/config.json:40`)    | 8 (`text_config.num_experts_per_tok`)                                     |
| `num_hidden_layers`         | 24 (`models/edge0-8b/config.json:41`)   | 40 (`text_config.num_hidden_layers`)                                      |
| `first_k_dense_replace`     | 1 (`models/edge0-8b/config.json:15`)    | absent — every layer is MoE                                               |
| $L_{\text{moe}}$            | **23**                                  | **40** (40 distinct `layers.N.mlp.gate` entries in `quantization_config`) |
| per-projection bytes        | 393,216 + 24,576 + 24,576 = 442,368     | 524,288 + 32,768 + 32,768 = 589,824                                       |
| Bundle $B$                  | **1,327,104 B**                         | **1,769,472 B**                                                           |
| $h=0$                       | 244,187,136 B = **232.88 MiB/token**    | 566,231,040 B = **540.00 MiB/token**                                      |
| $h=0.90$                    | 23.29 MiB/token                         | 54.00 MiB/token                                                           |
| $h=0.99$                    | **2.33 MiB/token**                      | **5.40 MiB/token**                                                        |
| One layer's experts         | 169,869,312 B = 162.0 MiB               | 452,984,832 B = 432.0 MiB                                                 |
| All routed experts resident | **3,906,994,176 B = 3.639 GiB**         | **18,119,393,280 B = 16.875 GiB**                                         |
| Expert bundles in total     | 2,944 (= 128 × 23)                      | 10,240 (= 256 × 40)                                                       |

The 8B bundle figure is pinned in-tree by `crates/flm-stream/src/store.rs:17`
(`BUNDLE_BYTES = 1_327_104`) and asserted against a real checkpoint at
`crates/flm-stream/tests/test_real_checkpoint.rs:52-53`. The nine component constants are
`crates/flm-stream/src/store.rs:20-38`. [Citations corrected 2026-09-21.]

> [!CAUTION]
> **$h$ has never been measured on this project, and it is the single most important number in it.**
> It was a hardcoded `0.9375` literal in a benchmark report, which made every derived capacity claim
> fiction. `crates/flm-stream/src/tuning.rs` sets static pool/prefetch bounds — policy inputs,
> not evidence. Consequently:
>
> - No slot-pool size in §7.2 may be presented as a recommendation.
> - No browser feasibility claim in §21 may be presented as a throughput estimate.
> - No prefetch depth may be justified by "it achieves $h$".
>
> The whole 100× spread between $h=0$ and $h=0.99$ sits inside that one unmeasured parameter
> (DESIGN §1.6.2, TODO L39.1).

### 7.1 Component 1 — `ExpertStore` (pure IO, no GPU)

Knows how to turn `(layer, expert)` into 9 byte slices or stream directly into mapped slots via Direct I/O:

```rust
pub struct ExpertBundleRef<'a> {                 // 9 zero-copy slices per expert
    pub gate_w: &'a [u8], pub gate_s: &'a [u8], pub gate_b: &'a [u8],
    pub up_w:   &'a [u8], pub up_s:   &'a [u8], pub up_b:   &'a [u8],
    pub down_w: &'a [u8], pub down_s: &'a [u8], pub down_b: &'a [u8],
}
pub struct LayerBlockRef<'a> {                   // whole-layer stacked projections
    pub gate: ProjectionBundleRef<'a>,
    pub up:   ProjectionBundleRef<'a>,
    pub down: ProjectionBundleRef<'a>,
}
impl ExpertStore {
    pub fn bundle(&self, layer: LayerIdx, expert: ExpertId) -> Result<ExpertBundleRef<'_>>;
    /// Direct I/O DMA read: transfers the expert's payload directly into destination slot memory.
    pub fn read_bundle_into(&self, layer: LayerIdx, expert: ExpertId, dst: &mut [u8]) -> Result<usize>;
    pub fn layer_block(&self, layer: LayerIdx) -> Result<LayerBlockRef<'_>>;      // whole-layer prefill
    pub fn layer_block_view(&self, layer: LayerIdx) -> Result<BundleView<'_>>;   // scheme-aware dynamic view
    pub const BUNDLE_BYTES: usize = 1_327_104;
}
```

Testable with zero GPU and zero model: build a synthetic safetensors file, assert slices.

### 7.2 Component 2 — `SlotPool` (GPU residency)

A fixed array of `N` identically-sized GPU regions, each able to hold one expert bundle, carved out of one
arena. Slot `i` lives at a known offset, so binding an expert is a **slice + push-constant offset**, never a
re-allocation.

```rust
pub struct SlotPool { arena: Heap, slots: usize, /* 1.266 MiB each */ }
pub struct SlotId(u16);
```

Capacity is auto-detected at engine startup from `VK_EXT_memory_budget` (`context.memory_budget()`)
or host physical RAM, scaling from 256 slots up to `TOTAL_EXPERTS` on hardware that can hold it.
On constrained devices (< 2 GB budget or CI test environments), it clamps to 256 or 64 slots, adhering
to the 1.1 GB hard ceiling. Explicit `--slots <N>` overrides auto-detection.

**Correction.** `TOTAL_EXPERTS` for the 8B is **2,944** bundles, and 2,944 × 1,327,104 B =
**3,906,994,176 B = 3.639 GiB (3.907 GB)**. The previously stated "~3.73 GB" was neither the GiB nor the
GB value. Full residency is therefore a ≥ 4 GiB device-memory decision, which is DESIGN §1.6.3 tier
**T2/T3**, not "Tier 1".

> [!NOTE]
> **There is no `TOTAL_EXPERTS` constant in production code** — this paragraph previously cited
> `crates/flm-stream/src/options.rs:114`, which does not define one (`rg -n TOTAL_EXPERTS crates/`
> matches only `crates/flm-engine/src/stream_init.rs`, and only inside its `#[cfg(test)]` module at
> `:855`). [Citation corrected 2026-09-21.] The number is **derived at runtime**, not stored:
> `compute_expert_counts` (`crates/flm-engine/src/stream_init.rs:94-113`) sums `moe.experts.len()` over
> every `MlpModule::Moe` layer of the loaded model. For the 8B that is `128 experts × 23 MoE layers =
2,944` and for the 35B `256 × 40 = 10,240` — the same two figures are pinned as test constants
> `TOTAL_EXPERTS_8B` (`:868`) and `TOTAL_EXPERTS_35B` (`:870`), whose own doc comments state exactly
> that derivation. Quote the derivation and its inputs (§7.0's geometry table), never a constant name.

| DESIGN §1.6.3 tier | Device memory for weights | Slot budget that fits                     | Resulting class |
| ------------------ | ------------------------- | ----------------------------------------- | --------------- |
| **T0**             | < 1.5 GiB                 | 64 – 256 slots (0.08 – 0.32 GiB of arena) | S, small pool   |
| **T1**             | 1.5 – 4 GiB               | up to ~1,100 slots (1.39 GiB at 1,100)    | S, large pool   |
| **T2**             | 4 – 8 GiB                 | approaching 2,944 slots (3.639 GiB)       | S, $h \to 1$    |
| **T3**             | > 8 GiB                   | 2,944 slots, LRU never evicts             | **R**           |

Every row except T0 is conditional on an unmeasured $h$ (§7.0) for its _usefulness_; the arena
arithmetic itself is exact.

#### 7.2.1 Class R is class S with a bigger pool — one code path

DESIGN §1.6.1 states it as policy and this is where it is implemented: **class R is not a separate
engine.** It is `SlotPool` sized so that every expert bundle has a slot, after which the LRU never
evicts and the IO path goes quiet on its own. Nothing branches on "resident mode".

Consequences that must hold in the code, each with the test that proves it:

| Rule                                                                                          | Test                                                                                      |
| --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| No `if resident_mode` anywhere in `flm-stream` or the decode loop                             | Review, plus a grep gate in `just lint` **[Specified]**                                   |
| With `slots >= TOTAL_EXPERTS`, `ResidencyManager::evict` is never called                      | Assert `StreamingMetrics` reports 0 evictions over a full decode **[Specified]**          |
| With `slots >= TOTAL_EXPERTS`, `hit_rate()` reaches 1.0 after the first pass over each expert | Direct consequence of the above; assert it rather than assume it **[Specified]**          |
| Class R and class S produce **identical** tokens for the same seed                            | This is the same assertion as §7.6's `verify` mode; extend it to cover the pool size axis |

The reason for the rule is stated in DESIGN §1.6.1 and is worth repeating: a residency bug that only
manifests in a mode exercised solely by large machines will not be found by anyone who can afford to
reproduce it.

### 7.3 Component 3 — `ResidencyManager` (the policy)

Owns the LRU, the pinning, the prefetch queue and the IO thread pool.

```rust
pub enum Residency { Resident(SlotId), Loading(TicketId), Absent }

impl ResidencyManager {
    fn lookup(&self, layer: u32, expert: u32) -> Residency;
    fn request(&mut self, keys: &[(u32, u32)], prio: Priority) -> Vec<Ticket>;
    fn pin(&mut self, keys: &[(u32, u32)]);         // hot / prerouter-predicted
    fn wait(&mut self, tickets: &[Ticket], cmd: &mut CommandList) -> Vec<SlotId>;
}
```

**Eviction:** LRU with a _pin bonus_ — experts predicted by the prerouter for the next token are pinned and
cannot be evicted this step (the Python `pin_bonus = 2.0` idea, made explicit rather than a score tweak).

#### Upload path

- **UMA (`MemoryPolicy::UnifiedDeviceLocal`)**:
  - **Direct I/O fast path (default)**: `read_bundle_into` (`pread` with `F_NOCACHE` on macOS, `O_DIRECT`/`io_uring` on Linux)
    DMAs flash blocks directly from NVMe into the persistently-mapped slot. No intermediate page-cache allocation,
    no page faults, no command buffer. The figure of **2,000–3,300 MB/s** sustained cold-read bandwidth
    (0.38–0.63 ms/expert) appears in the module docs at `crates/flm-stream/src/eval.rs:25`;
    **[UNVERIFIED]** here — no run record names the device, the filesystem, or the queue depth, and it
    cannot be reproduced on this host. Treat it as a design target until a benchmark report carries it.
  - **`mmap` fallback**: `memcpy` from mmap (retained for synthetic models, CI tests, or small checkpoints).
- **Discrete**: Direct I/O read into the mapped upload ring, then `cmd.copy_buffer` into the device-local slot on a
  transfer queue (VK-12), signalled by a timeline value (VK-11).
- **Browser (WebGPU)**: there is no Direct I/O and no persistent mapping. The path is
  OPFS `FileSystemSyncAccessHandle.read()` → JS `ArrayBuffer` → `GPUQueue.writeBuffer` → VRAM, which is
  one copy. Routing the bytes through wasm linear memory instead adds a second copy and a 32-bit
  offset-width hazard; see [`docs/design/web_engine.md`](web_engine.md) §3.4–§3.7. The residency _policy_ is unchanged —
  only the transport differs, which is the point of keeping `ExpertStore` free of GPU types (§7.1).

**IO threads:** a small pool (default 4, scalable to 8) issuing direct NVMe reads. Because Direct I/O bypasses
the OS page cache, **zero major page faults** occur on either the IO threads or the engine thread.
In the browser there is no such pool: OPFS sync reads happen on the Worker thread that owns the handle.

### 7.3.1 Who owns residency when N sessions share one pool

> [!CAUTION]
> **Verified 2026-09-21: nobody does.** `Engine` holds one physical `Arc<dyn SlotPool>`, but
> `ResidencyManager` (`crates/flm-stream/src/residency/mod.rs:45`) was previously `#[derive(Debug, Clone)]` and
> cloned **by value** per session — `crates/flm-engine/src/lib.rs:774` and
> `crates/flm-runtime/src/worker/prepare/mod.rs:246`. Each clone carries its own
> `slot_occupants` / `pinned_keys` / `free_slots` / `device_lut` describing the _same_ VRAM. Session B
> can therefore hand slot `i` to its own I/O while session A believes it has pinned `i`, and A's
> `DeviceResidencyLut` still points at it. This is silent wrong-weights corruption, not a crash.

A second, related duplication: `attach_engine_resources`
(`crates/flm-runtime/src/worker/prepare/mod.rs:235-263`) copies `slot_pool`, `residency_template` and
`oracle`, but **not** `engine.io_pool`, and leaves `coordinator = None`.
`rg -n io_pool crates/flm-runtime/src/` returns initialisers in
`crates/flm-runtime/src/tiered_state/mod.rs` and `crates/flm-runtime/src/worker/prepare/mod.rs`. So
`ensure_streaming_resources` (`crates/flm-engine/src/decode/helpers.rs:209`, a wrapper that logs and
swallows the error from `try_ensure_streaming_resources` at `:123-206`) builds a coordinator
from `state.io_pool`, which is `None`, and the streaming path spawns a **fresh 4-thread `IoPool` per
session** (and again after every `detach_device_state()`), all competing for the same storage queue
depth. `Engine::create_session` (`crates/flm-engine/src/lib.rs:776`) does it correctly —
`session.io_pool = self.io_pool.as_ref().map(Arc::clone)` — but `flm-runtime` never calls it.

**Decision: one shared, synchronised residency owner per physical pool. Not per-session pools.**

`SlotPool`, `ResidencyManager` and `IoPool` form one indivisible unit: whoever owns the VRAM owns the
occupancy map and the I/O that mutates it. Concretely:

1. `ResidencyManager` stops being `Clone`. Sessions hold `Arc<Mutex<ResidencyManager>>` (or an
   equivalent interior-locked wrapper) over the **one** manager that matches the engine's one
   `Arc<dyn SlotPool>`. `residency_template` becomes the shared instance, not a prototype to copy.
2. `attach_engine_resources` copies `engine.io_pool` alongside the pool, exactly as
   `Engine::create_session` already does. A session that reaches `ensure_streaming_resources` with
   `io_pool == None` while `engine.io_pool` is `Some` is a wiring bug and MUST be a typed error, not a
   silent second pool.
3. Pins become **session-scoped** entries in the shared manager (`(SessionId, LayerIdx, ExpertId)`), so
   "A pinned it" is a fact the manager can enforce against B rather than a belief in A's private copy.

**The VRAM arithmetic that decides it.** Per-session pools are not merely wasteful here; they do not
fit. Under the 1.1 GB harness ceiling the LRU's share is
`HARD_CEILING_BYTES − DEFAULT_NON_LRU_BUDGET_BYTES = 1_181_116_006 − 810_827_776 = 370_288_230 B`
(`crates/flm-common/src/constants.rs:12`, `crates/flm-stream/src/tuning.rs:26`), which at
`BUNDLE_BYTES = 1_327_104` is **279 slots**. One 8B token's routed working set is
`k × L_moe = 8 × 23 = 184` expert residencies (§7.0). Split that pool two ways and each session gets
**139 slots — fewer than the 184 it needs for a single token**, so both sessions thrash at $h \to 0$
and pay 232.88 MiB/token each. Shared, the same 279 slots hold one token's working set with 95 slots of
LRU headroom, _and_ the two sessions' overlapping experts are counted once — which is the entire premise
of `Scheduling::ResidencyAffinity` ([`docs/runtime.md`](../runtime.md)). The 35B is worse: `8 × 40 = 320`
residencies = 540 MiB per token, so per-session pools are not expressible at any tier below §1.6.3 T3.

_Rejected alternative — per-session pools with a global byte budget._ It preserves the lock-free
single-owner property of today's `ResidencyManager` and fails the arithmetic above at N = 2 on the
reference tier. It also makes expert sharing between sessions impossible by construction, deleting the
only mechanism that makes multi-session decode cheaper than N independent decodes.

_Rejected alternative — keep per-session clones and reconcile via `mutation_epoch`._ §7.9 invariant 4
already tracks a `mutation_epoch` for snapshot/restore, and extending it to live decode would turn
every layer into an epoch check plus a potential full LUT rebuild — a per-layer host round-trip, which
is precisely what §7.5.1 D1/D2 exist to remove. Detecting a race after it happened is also not the same
as preventing it: the wrong weights have already been gathered.

**Acceptance criteria.**

```console
# one manager, not N copies
$ rg -n 'derive\(Debug, Clone\)' -A2 crates/flm-stream/src/residency/mod.rs   # expect: not on ResidencyManager
$ rg -n 'residency.clone\(\)|residency_template.*clone' crates/flm-engine/src crates/flm-runtime/src
#   expect: Arc::clone only, never a value clone of the manager

# one IoPool, not one per session
$ rg -n 'io_pool' crates/flm-runtime/src/worker/prepare/mod.rs   # expect: >= 1 (the Arc::clone from the engine)
```

**Acceptance criterion (test, cheap, CPU-only).** A `#[test]` that builds one engine, opens two
sessions, pins expert `(L, E)` from session A, requests a different expert from session B until the LRU
is forced to evict, and asserts A's pin survived. On a host-backed `VulkanSlotPool::new_host` this needs
no GPU.

### 7.4 Execution paths — reduced from four to two

The Python engine has `exact`, `staged`, `hot`, and `full` paths. Analysis of what they actually do:

- `hot` is **LRU with pinning** — not a separate path.
- `staged` is **"the slot table is known before routing runs"** — an _ordering_ property, not a separate math path.
- `full` is **"the working set is a whole layer"** — a different _residency_ decision, not different math.

So the rewrite has exactly two **math** paths and orthogonal **residency** decisions:

|                                 | Math path                                   | Residency                            |
| ------------------------------- | ------------------------------------------- | ------------------------------------ |
| **Decode** (1 token, 8 experts) | `gather_qmv_4bit` over 8 slots              | LRU + prerouter prefetch + pin       |
| **Prefill** (T tokens)          | sort-by-expert → `gather_qmm_4bit` → unsort | whole-layer block, load → use → drop |

> [!CAUTION]
> **Prefill Chunking and Streaming Thrashing.** If the prompt exceeds chunk size (e.g. `T=4000`, chunk=2048), the naive execution order (chunks outer, layers inner) would reload a 170MB layer block from the SSD for _every chunk_, destroying the disk and collapsing throughput. The streaming engine **must invert the prefill loop** to be `layers outer, chunks inner`: load layer L once, process all chunks through layer L, then drop layer L.

`staged_replace`, `asm_cache`, `incr_stack`, `incr_writeback`, `staged_sync`, `history_prefetch` — all of
these are MLX-graph-construction workarounds with **no analogue in Vulkan**, where we already write into
fixed slots by index. They are deliberately **not** ported. `StreamOptions` defines:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoMode {
    /// Direct I/O bypassing OS page cache (F_NOCACHE on macOS, O_DIRECT on Linux).
    /// Peak bandwidth (2.0–3.3 GB/s), 0 page faults, strictly bounded RSS (< 1.1 GB). Default.
    DirectIo,
    /// Memory-mapped file access. Retained for synthetic tests, small models, or RAM disks.
    Mmap,
    /// Standard buffered POSIX pread (uses OS page cache).
    Buffered,
}

pub struct StreamOptions {
    pub slots: usize,                 // LRU capacity          (default: from memory budget, 64)
    pub io_threads: usize,            // default 4 (scales to 8 on fast NVMe)
    pub io_mode: IoMode,              // default IoMode::DirectIo
    pub prefetch_depth: usize,        // tokens of lead        (default 1, i.e. the prerouter's lead)
    pub prefill_whole_layer: bool,    // default true
    pub prefill_layers: Option<u32>,  // None = all
    pub warm_on_start: bool,          // sequential touch of the expert region
    pub pin_predicted: bool,          // default true
}
```

### 7.5 The decode pipeline (per token)

Because unpredicted layers (**1..7**) and mispredictions require on-demand SSD fetches, the pipeline CANNOT be a monolithic submit. The token decode loop is an alternating sequence of GPU compute and host syncs, ensuring the host can dynamically issue Direct I/O if the LRU misses.
For predicted layers (**8..23**), the prefetch hides the latency: the host sync verifies residency instantly and submits the next layer without stalling. The split follows directly from the prerouter's double shift (§2.5): owners **7..22** ⇒ consumers **8..23**, verified against the `owners` key in `prerouter_edge0_8b.safetensors`.

```mermaid
sequenceDiagram
    participant IO as IO threads
    participant CPU as Engine thread
    participant GPU as GPU queue

    Note over CPU: Token t starts
    loop Every Layer
        CPU->>GPU: Submit (Layer K router)
        GPU-->>CPU: Fence (Router sync)
        CPU->>CPU: Read router indices, check SlotPool
        opt If Expert Missing (Unpredicted/Mispredict)
            CPU->>IO: request(missing experts)
            IO->>IO: Direct I/O DMA -> slot pool
            IO-->>CPU: Tickets complete
        end
        CPU->>GPU: Submit (Layer K experts)
    end

    GPU-->>CPU: Fence (End of token)
    Note over CPU: CPU reads preroutes (from layers 7..22) for t+1
    CPU->>IO: Prefetch experts for token t+1 (overlaps with t+1 compute)
```

Two invariants (refined by the Two-Tier `DeviceResidencyLut` + `ReadbackRing<N>` architecture in [`docs/design/memory_budget_and_hot_path.md`](memory_budget_and_hot_path.md) §2.1). **Invariant 1 is a normative target, not a description of today's code — see §7.5.1, verified 2026-09-21:**

1. **[TARGET]** **On-device `DeviceResidencyLut` fast path (`0` per-layer waits when `miss_mask == 0`) + `ReadbackRing<N>` miss repair (`miss_mask != 0`)**: `gpu.residency_lut: [u32; NUM_LAYERS * NUM_EXPERTS]` (`slot_id | MISS_BIT`) translates `router.indices[0..top_k]` $\to$ `router.slots[0..top_k]` on-GPU (`router_resolve_slots.tmpl.wgsl`) and emits a 4-byte `miss_mask`. In **Class R** (`100 %` resident) and `StreamMode::Replace`, all 24 layers execute in **1 monolithic submission per token** (`0` per-layer host syncs on Vulkan, `1` `mapAsync`/token on WebGPU). In **Class S (`StreamMode::Verify`)**, `ReadbackRing<N>` copies the 36-byte `{ miss_mask, indices[0..8] }` packet into `HOST_CACHED` mapped memory: when `miss_mask == 0` (prerouter/LRU hit), the pre-recorded `gather_qmv` over `router.slots` runs without re-recording or I/O wait; only when `miss_mask != 0` does the host issue synchronous `Priority::High` Direct I/O repair.
2. **Disk reads for token _t_ (predicted layers) are issued during token _t−1_.** If a prediction misses or
   the layer is **unpredicted (1..7)**, the miss is repaired synchronously and counted — the miss rate is a
   first-class metric in `flm bench`.

> [!NOTE]
> **Why `DeviceResidencyLut` + `ReadbackRing<N>` instead of naive per-layer `cmd.wait()`?** In `Class S`, the
> prerouter covers 16 of the 23 MoE layers (consumers 8..23) while layers **1..7** can miss in the LRU, and a
> compute shader cannot issue an NVMe read. However, waiting unconditionally on the CPU at every layer wastes
> **1.84 ms/token** on native Vulkan (`24 × 79.8 µs`) and **20–35 ms/token** on `wasm32` WebGPU (`24` JS event-loop
> `mapAsync` round-trips) even when every selected expert is already in `SlotPool`. Maintaining `DeviceResidencyLut`
> on the GPU eliminates all per-layer host waits in `Class R` (`1` submission/token) and turns every `Class S`
> cache hit (`miss_mask == 0`) into a zero-allocation, zero-I/O-stall fast path.

> [!IMPORTANT]
> **Single Submission & Inline Sampling (Eliminating Double-Fence Sampling)**: As detailed in [`docs/design/memory_budget_and_hot_path.md`](memory_budget_and_hot_path.md) §2.7 and §0.4.2 (tracked in [`TODO.md`](../../TODO.md) Track L85.A.5), stochastic decode previously issued a second `cmd.submit_async()` + `cmd.wait()` inside `finalize.rs:dispatch_gpu_sampling`. Fusing repetition penalty, stochastic sampling, and argmax inline within the primary compute stream before submission preserves the strict **1 submission and 1 fence per token** invariant across all greedy and stochastic decode passes.

### 7.5.1 The zero-wait condition — verified status and the decision

> [!CAUTION]
> **Verified 2026-09-21: the slot-resolution kernel runs on every MoE layer and its output is thrown
> away.** `gpu.router_masks_buf` has exactly four references in the workspace — declaration
> (`crates/flm-engine/src/state/mod.rs:154`), allocation and zero-init (`:294-295`), struct construction
> (`:334`), and the binding passed to the dispatch (`crates/flm-engine/src/state_machine/record/mod.rs:133`).
> **There is no reader.** `rg -n router_masks_buf crates/` returns those four lines and nothing else.

**What the code does today.**

- `router_resolve_slots` is dispatched for every layer that has residency, at
  `crates/flm-engine/src/state_machine/record/mod.rs:126-139`, followed by `cmd.barrier_compute()` (`:138`).
  The shader (`crates/flm-ops/shaders/router_resolve_slots.tmpl.wgsl`) writes `router_slots[tid]`,
  `out_masks[0] = miss_mask`, and `out_masks[1..2] = chunk_mask`.
- The fast/slow decision is nonetheless made on the **host**, from a residency guess, at
  `crates/flm-engine/src/state_machine/record/mod.rs:90-94`:
  `layer_hit_guaranteed = (!force_residency_verify && expert_store.is_none()) || residency.is_layer_fully_resident(layer_idx)`.
- `is_layer_fully_resident` (`crates/flm-stream/src/residency/mod.rs:340`) is true only when
  `layer_resident_counts[l] >= layer_expert_counts[l]` — **all 128 experts of the layer**, not the
  8 selected ones.
- Therefore in the ordinary streaming regime (`ExecutionClass::S`, pool smaller than the model) the
  predicate is false for **every** MoE layer, and every layer takes the slow path:
  `cmd.submit_async()` (`record.rs:141-144`) → `DecodeStep::AwaitRouting` → `wait_routing_sync`
  (`crates/flm-engine/src/state_machine/sync.rs:20`), which performs a blocking `cmd.wait()` (`:35-36`),
  reads `gpu.router.indices` back to the host (`:49-52`), remaps on the CPU (`record.rs:241` onward),
  and writes the mapped slot ids back with `gpu.router.indices.write(mapped_slice)` (`record.rs:424-427`).
  That is **23 extra submissions and 23 fence stalls per token** on the 8B (23 MoE layers) and **40** on
  the 35B — paid even when `miss_mask == 0` and the selected experts are all resident.
- Telemetry lies about it: `wait_routing_sync` sets `self.layer_miss_mask |= 1 << (layer & 31)`
  unconditionally at `crates/flm-engine/src/state_machine/sync.rs:25` (async twin at `:85`), so every
  slow-path layer is reported as a miss whether or not one occurred. Any "miss rate" read off this
  counter today is the _slow-path rate_, which is currently 100 %.
- A latent hazard: on a miss the shader writes `router_slots[tid] = 0u`, i.e. **slot 0's weights**, and
  `record_moe_finish_step` already binds `gpu.router_slots_buf` as the index source when a slot pool is
  present (`record.rs:637`). That is safe today only because `layer_hit_guaranteed` never lets a
  miss reach it. It stops being safe the moment the fast path is enabled.

**Decision D1 — the zero-wait condition is `miss_mask == 0`, evaluated on device.**
`is_layer_fully_resident` is removed from the decode decision. `layer_hit_guaranteed` keeps only its
non-streaming arm (`expert_store.is_none()`); the streaming arm becomes a read of the device-resolved
`miss_mask` word through `ReadbackRing<N>`. The named type to wire is the existing
`DeviceResidencyLut` + `gpu.router_masks_buf` pair; nothing new is introduced.

_Rejected alternative — keep `is_layer_fully_resident` and grow the pool until layers are whole._ The
arithmetic forbids it. One whole 8B layer is `128 × 1,327,104 B = 169,869,312 B = 162.0 MiB` (§7.0), and
all 23 layers are 3.639 GiB — the entire full-residency budget. Under the 1.1 GB test ceiling
(`HARD_CEILING_BYTES = 1_181_116_006`, `crates/flm-common/src/constants.rs:12`) the LRU's share is
`1_181_116_006 − 810_827_776 = 370_288_230 B`
(`DEFAULT_NON_LRU_BUDGET_BYTES`, `crates/flm-stream/src/tuning.rs:26`), i.e. **279 slots — 2.18 layers'
worth**. Requiring whole layers turns a 279-slot pool into a 2-layer pool. More fundamentally it is the
wrong predicate: the kernel needs the **top-8 selected** experts resident, not all 128, and `8 ≪ 128`
is the entire premise of this subsystem.

**Decision D2 — Target-Specific Zero-Wait Continuation (Vulkan `HOST_CACHED` Mailbox + Two-Stage `UploadTimelineGate` vs WebGPU Single-Submission `SoftMiss` / Windowed `Verify`, `Track L103.B` & `L103.F`):**

1. **Native Vulkan (`L100.C.3` & `L100.C.4` + Two-Stage Sub-Bundle Gate `L103.F`)**:
   - Each layer's resolve kernel writes `miss_mask` to a persistently mapped `HOST_CACHED` `ReadbackRing<N>` mailbox. When `miss_mask == 0`, the host never calls `vkWaitForFences`.
   - When `miss_mask != 0`, `record_shared_expert` and resident routed experts execute immediately (`L100.C.1`), while `IoPool` streams the missing `EXPERT_BUNDLE_PACKED` slots and signals `UploadTimelineGate` **once per repair batch**: the batch target `T` (allocated by `next_target_value`, waited on by the gated MoE dispatch) is signalled only after every ticket of the batch, and of every earlier batch, has landed (`TimelineBatchTracker`, `crates/flm-stream/src/io/mod.rs`). The two sub-bundle milestones (`2 * ticket - 1` after `up + gate`, `2 * ticket` after `down_proj`, `L103.F`) are host-side bookkeeping only. They share the timeline's numbering space with batch targets, so feeding them into the tracker released GPU dispatches before their slot bytes landed (`crates/flm-stream/src/io/timeline_tests.rs`). No GPU dispatch waits on a sub-bundle stage today.
   - **Status (2026-11-04): the gate is not attached in production** (`stream_init.rs`, lazy pool in `decode/helpers.rs`). Even with the tracker fixed, gated decode diverged from resident greedy output on Vulkan, non-deterministically and run to run. Three gated-only behaviours each corrupted output: the miss branch read `router.indices` from the mapped mailbox before the routing submission's fence; the resident/missing split (`record_overlapped_resident_and_shared`) disagreed with the fused MoE finish; and per-layer prefetch completion was skipped. Ungated Vulkan streaming is bit-exact against resident output (edge0-8b, `--temp 0`, 96 tokens, `--slots 200/300/544`, 9/9 runs), as is wgpu.
2. **Browser WebGPU (`wasm32`, [`docs/design/web_engine.md`](web_engine.md) §5.3)**:
   - Because WebGPU lacks coherent mapped buffers without `mapAsync` (which costs `1–1.5 ms` per event-loop turn), per-layer submission is **forbidden** on `wasm32`.
   - **Default (`StreamMode::SoftMiss`)**: All 24 layers execute in **1 submission and 1 `mapAsync` per token**; `router_resolve_slots.tmpl.wgsl` maps missing slots to the Trap T8 zero overflow slot, rescales surviving resident weights on-GPU, and logs `{ miss_mask, indices[0..8] }` into an `832 B` end-of-token summary packet so the Worker streams missed bundles from OPFS before token $t+1$.
   - **Bit-Exact (`StreamMode::Verify`)**: Batches MoE layers into **3 speculative multi-layer windows (`1..7`, `8..15`, `16..23`)** (`3` `mapAsync` calls/token on hit instead of `23`), replaying from the window's `6 KiB` `h_a` checkpoint only when `window_miss_mask != 0`.

_Rejected — indirect dispatch (`vkCmdDispatchIndirect`) driven by `miss_mask`._ It can make the
**expert** dispatch conditional but not the **I/O**: the missing bytes are not on the device. An
indirect dispatch that skips a missing expert silently drops that expert's contribution, which is the
upstream Python overflow-row-plus-correction semantics this port deliberately does not implement
(§7.4). It converts a stall into a wrong answer, which §7.8 ranks as the worse failure.

_Rejected — unconditional per-layer split submission (today's behaviour)._ It pays the fence on every
layer regardless of the mask: 1.84 ms/token native and 20–35 ms/token on wasm32 WebGPU by the note
above.

_Deferred, not rejected — one monolithic submission per token in class S._ Nothing on a hit path
requires host knowledge, so a full-hit token could be a single submission; a miss would then have to be
handled by abort-and-replay of the token. Whether that is a win depends entirely on the per-token
full-hit rate, which is $h^{k \cdot L_{\text{moe}}}$-shaped and **has never been measured** (§7.0). It
MUST NOT be enabled on an assumed $h$.

**Decision D3 — a miss must never resolve to slot 0.** `router_resolve_slots.tmpl.wgsl` MUST write the
write-protected zeroed overflow row (the "Trap T8" row that `SlotPool` already allocates as
`num_slots + 1`, §7.2) on the miss branch, not `0u`. A wrong-but-zero contribution is detectable; slot
0's weights are fluent garbage.

**Acceptance criteria.**

```console
# D1 — the device mask is read, and the whole-layer predicate is gone from the decode path
$ rg -n 'router_masks_buf' crates/            # expect: >= 1 reader outside state.rs/record.rs binding
$ rg -n 'is_layer_fully_resident' crates/flm-engine/src/state_machine/record/   # expect: 0 matches

# D2 — no unconditional per-layer blocking wait in the streaming path
$ rg -n 'cmd.wait\(\)' crates/flm-engine/src/state_machine/sync.rs   # expect: reachable only when miss_mask != 0

# telemetry — the miss counter must not be set unconditionally
$ rg -n 'layer_miss_mask \|=' crates/flm-engine/src/state_machine/sync.rs   # expect: guarded by the device mask

# D3 — no bare zero on the miss branch
$ rg -n 'router_slots\[tid\] = 0u' crates/flm-ops/shaders/router_resolve_slots.tmpl.wgsl   # expect: 0 matches
```

> [!NOTE]
> **Environment, not a pass.** The submission-count and fence-count assertions that would prove D1/D2
> end-to-end are GPU-only. On a Mesa Lavapipe host they cannot run, and a skip MUST be reported as
> _environment_, never as a pass.

### 7.5.2 Native `wgpu` Verify on Apple (iOS, macOS) — per-layer cost, measured 2026-11-03

On `wgpu` (`MailboxSupport::FenceFallback`) the host cannot read `miss_mask` without a device round
trip, so a streamed (Class S) Verify token synchronises with the host once per MoE layer. Four exact
changes keep that synchronisation and the miss repair it gates as cheap as the structure allows:

1. **One device round trip per routed layer**
   (`crates/flm-engine/src/state_machine/sync.rs`, `await_routing_readback_inner`). `read_into` on a
   `FenceFallback` buffer submits its own staging copy on the same queue, ordered behind the layer's
   submission, so reading the router indices _before_ the stream wait retires both with one
   `poll(Wait)`. Persistently mapped backends read host memory directly and keep wait-then-read.
2. **One submission per routed layer**
   (`crates/flm-engine/src/state_machine/finalize.rs`, `submit_or_rotate_moe_finish_step`). A non-last
   layer's MoE finish is no longer submitted and waited on by itself: the next layer's attention and
   router append to the same stream, and that layer's routing wait retires both. Routed slots stay
   pinned until after that wait, and every host write to the routing buffers precedes it.
3. **Parallel bundle reads on `pread` sources** (`crates/flm-stream/src/io/parts.rs`). A `pread`
   bundle is up to nine dependent reads (`weight`, `scales`, `biases` per projection). A worker that
   pops such a ticket splits it into its `up`/`gate`/`down` spans
   (`ExpertStore::bundle_part_spans`), queues two for idle workers, and reads the first; the worker
   that lands the last span completes the ticket (`PartCounters`). Spans fill disjoint slot ranges
   (`SlotPool::write_slot_range`), so the slot bytes equal an unsplit read; mapped sources, Direct I/O,
   timeline-gated tickets, and single-worker pools keep the whole-bundle path.
4. **Platform-aware `pread` worker sizing and exact-count wakeups** (`flm_stream::io::io_worker_count`,
   used by `stream_init.rs` and the lazy pool in `decode/helpers.rs`, plus `IoPool::notify_workers`).
   Desktop `pread` stores get twice the planned workers (`4 → 8` on M1 Pro): reads block in the kernel
   rather than copy on the CPU, and each worker stages at most one span (a third of a bundle), staying
   within the memory plan's whole-bundle staging reservation. Passive-cooled mobile devices (`ios`,
   `android`) keep `planned` (`cores / 2`, i.e. `3` on the 6-core iPhone 16 Pro) and wake only as many
   idle workers as queued tickets/spans (`notify_one` instead of `notify_all`): on iPhone 16 Pro, `6`
   workers with broadcast wakeups added `+40%` prefill CPU thread time (`10.4 s` vs `7.5 s` for 60
   tokens, `299` vs `416 MiB/s` per thread), whereas `3` workers maps 1-to-1 onto the three projection
   spans without oversubscribing efficiency cores.

`StreamMode::SoftMiss` is not a substitute on this path: on edge0-8b it diverged from the resident
greedy output at token 2 and produced incoherent text, while Verify matched all 96 tokens, so
auto-sized pools stay on Verify (`stream_init.rs`).

| edge0-8b, M1 Pro, `wgpu`, `--slots 825`, `FLM_FORCE_PREAD=1`, 96 greedy tokens | Engine stages (ms/token)            | p50 token (ms) | Greedy parity vs resident |
| ------------------------------------------------------------------------------ | ----------------------------------- | -------------- | ------------------------- |
| Readback reorder only (load 9–15)                                              | 153–157 (`record_moe_finish` 24–25) | 178–188        | 96/96                     |
| + MoE finish rides the next submission (load 9–15)                             | 138–146 (`record_moe_finish` 0)     | 134–140        | 96/96                     |
| Same build, interleaved with the next row (load 630–710)                       | 154–159                             | 143–146        | 96/96                     |
| + split `pread` bundle reads (load 610–670)                                    | 139–154                             | 119–128        | 96/96                     |

The last two rows ran interleaved on a host saturated by unrelated simulator processes, so only their
medians are comparable. Re-run interleaved at load ~12, the split moved engine stages from 148–149 to
113–126 ms/token and p50 from 138–142 to 108–117 ms (`resolve_residency` 46–48 → 31–36 ms/token).
After a ~2.5k-token prompt, engine stages went from 251–253 ms/token (readback reorder only) to
234–236 ms/token with identical 64-token greedy output (p50 295–296 → 221–222 ms, which also includes
the bench fix below). Doubling the `pread` workers (4 → 8 on the M1 Pro) then cut `resolve_residency`
from 27–30 to 22 ms/token in both interleaved rounds. "Engine stages" is the sum of
`decode_insights.per_stage_ms_per_token`. On a cold iPhone 16 Pro (`A18 Pro`, `wgpu`/Metal, `FilePreadSource`),
the first three changes lifted `edge0-8b` `b2` `long_decode` from `3.01` to `3.81 tok/s` (`4.0–4.3 tok/s`
across the first 176 tokens before passive-chassis thermal stepdown after ~50–100 s of continuous USB-tethered
streaming), `follow_up` decode from `4.11` to `4.99 tok/s`, and 1,078-token `long_prompt` prefill from
`37.7` to `41.9 tok/s` (`retrieval_ok=true`).

`flm bench` used to replay every routed layer into an unpartitioned fallback `ResidencyManager` inside
the timed decode step even when the session tracks residency itself; that eviction scan was ~26 % of
streamed decode wall time. It now runs only for sessions without their own residency, so `tok/s` from
before and after that fix is not comparable — compare engine stages instead.

What remains per layer: with ~1.7 misses per layer at an 80 % hit rate, the host waits on the GPU
(about half the time is GPU-idle in a Metal system trace) and on the miss reads, and the GPU spends
much of a token in its minimum or medium performance state because the work arrives in short bursts.

### 7.6 Correctness under misprediction

The prerouter is a _predictor_: it can be wrong. Two modes:

- **`replace`** — the predicted set _is_ the routed set. Zero stalls, but changes model output. Only valid
  because the head was trained for this. Matches the Python `staged_replace` semantics.
- **`verify`** (default) — the real router runs; predicted-but-unused experts are wasted prefetch, and
  used-but-unpredicted experts trigger a synchronous load. **Output is exactly the non-streaming output.**

v1 ships `verify` as the default so that streaming is provably output-identical to the resident path (§9.5).
`replace` is a measured, opt-in speed mode.

### 7.7 One paged allocator for experts and KV

> [!IMPORTANT]
> `SlotPool` (§7.2) already _is_ a paged allocator: a fixed arena of identically-sized regions addressed by
> index. The KV cache is not — it is a flat contiguous buffer per layer, sized to `max_seq_len` at session
> start. That asymmetry is the source of three separate problems, and one generalisation removes all three.

#### 7.7.1 What the flat cache costs

| Problem                      | Where it bites                                                                                                                                                                            |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Internal fragmentation**   | A 50-token chat allocates the full 4k cache: 57 MB reserved to use 0.7 MB. On a 1.1 GB budget that is 5% of the entire device budget wasted on emptiness, and it is charged _per session_ |
| **Branching is a full copy** | §18.2's conversation tree, regenerate, and edit-a-message all fork a session. With a flat buffer, forking means copying the whole cache                                                   |
| **No prefix sharing**        | Two sessions with the same 2k system prompt hold two identical copies                                                                                                                     |

#### 7.7.2 The generalisation

```rust
/// A page is the unit of residency for *both* pools. One arena, one free list, one owner.
pub struct PagedArena { heap: Heap, page_bytes: NonZeroU32, free: FreeList }
pub struct PageId(u32);

/// Per-session indirection. The GPU reads this to find page `i` of the logical cache.
pub struct BlockTable { pages: Vec<PageId>, tokens_per_page: NonZeroU32 }
```

- **Expert slots** are a `PagedArena` whose page size is `BUNDLE_BYTES` — i.e. exactly today's `SlotPool`,
  renamed and sharing the allocator. The `expert_to_slot` indirection table already in the decode state
  (L13.46) is a `BlockTable` with one token per page.
- **The MLA latent cache** is a `PagedArena` whose page size is `tokens_per_page × 576 × sizeof(KvPrecision)`.
  The attention kernel gains one indirection — the same indirection `gather_qmv` already needs for slots.
- **Copy-on-write** makes forking `O(pages)` pointer work plus a refcount, not a memcpy. Shared prefixes are
  shared pages.

> [!CAUTION]
> **The KDA recurrent state is not pageable, and pretending otherwise would be the §16.4.7 error again.**
> `S` is `[16, 128, 128]` f32 per layer — an accumulator with no per-token addressability. It is a single
> fixed 19 MB + 1.3 MB allocation per session, it **cannot** be shared copy-on-write, and forking a
> conversation **must** copy it. That is the honest cost of branching on this architecture: ~20 MB per fork,
> paid once, and it is why §7.7 lowers the _MLA_ floor but not the per-session floor.

#### 7.7.3 Why this is a phone feature first

Paging is usually sold as a throughput feature for multi-tenant servers. Here the first beneficiary is the
1.1 GB device: the KV term in §2.11.3's feasibility law changes from `max_context` to `actual_context`, so a
short chat reclaims tens of megabytes that can instead be spent on **expert slots** — which is the term that
actually buys hit rate. The large-machine benefits (prefix sharing, cheap branching, many sessions) then come
free from the same mechanism, which is precisely the §2.11.4 admission rule.

### 7.8 Memory pressure, thermal and fault response

> [!WARNING]
> **A phone will revoke memory, throttle the GPU, and background the process — and none of that is currently
> specified.** An engine that only behaves correctly when resources are stable is not an on-device engine. The
> behaviours below are requirements, each with a fault-injection test (L24.11); none may be implemented as a
> panic, an `unwrap`, or a silent degradation.

| Event                       | Source                                                           | Required response                                                                                                                                                                                                                                           |
| --------------------------- | ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Memory-pressure warning** | iOS `didReceiveMemoryWarning`, Android `onTrimMemory`, Linux PSI | `ResidencyManager::shrink_to(budget)` evicts unpinned slots **live**, between tokens. Never fails, never drops below `MIN_SLOTS`, never touches pinned or in-flight slots. Generation continues, slower                                                     |
| **Allocation failure**      | `VK_ERROR_OUT_OF_DEVICE_MEMORY`                                  | Shrink and retry once at the reduced budget; only then surface a typed error. Allocation failure during a decode step must not lose the session                                                                                                             |
| **Thermal throttle**        | sustained-load signal, or observed step-time regression          | `ThermalPolicy` caps the IO duty cycle and the prefetch depth. Sustained 3 GB/s NVMe reads are a real power draw on a phone, and the prerouter's prefetch is the first thing to dial back because it is speculative by construction                         |
| **Backgrounding**           | iOS `didEnterBackground`                                         | Finish the in-flight token, checkpoint, stop cleanly (§17.5 already states this; §7.8 is where the engine-side obligation lives)                                                                                                                            |
| **Corrupt or short read**   | truncated file, bad block, model swapped under us                | An expert bundle read that returns the wrong length, or fails its content hash, is a **typed error naming the `(layer, expert)`** — never a partially-filled slot. A corrupt slot produces fluent garbage, which is the worst failure mode in this document |
| **Device loss**             | `VK_ERROR_DEVICE_LOST`                                           | §8.3's existing rule: abort the generation, surface the error, do not panic                                                                                                                                                                                 |

Two design consequences worth stating explicitly:

1. **`slots` must be mutable at runtime.** §2.11.2's `plan` produces the _initial_ policy; pressure response
   changes it afterwards. A `SlotPool` whose capacity is fixed at construction cannot satisfy this row of the
   table, so the arena is allocated at the _maximum_ budget and the LRU's admitted capacity is what moves.
2. **Integrity checking is cheap enough to be unconditional on the streaming path.** One hash per
   `BUNDLE_BYTES` region, verified on the IO thread where there is slack, catches the class of bug that
   otherwise presents as "the model got stupid after an hour".

### 7.9 Multi-chunk slot arenas, windowed layer partitioning, and active-chunk bitmask dispatch

On WebGPU (`maxStorageBufferBindingSize = 128 MiB` default) and mobile Vulkan drivers with tight per-descriptor range limits (such as Android's PowerVR `vulkan.powervr.so`, which enforces `maxStorageBufferRange = 134,217,728 B` = `100` `edge0-8b` expert bundles per binding even on a 16 GB unified-memory SoC), a single `VkBuffer` binding cannot address the full Tier-1 expert residency budget (`2,300–2,944` slots = `3.0–3.9 GiB`).

`MultiChunkSlotPool` (`crates/flm-stream/src/multi_chunk_slots.rs`) shards the logical `0..num_slots` arena across $C = \lceil \text{num\_slots} / \text{slots\_per\_chunk} \rceil$ `DeviceBuffer` chunks (plus a 1-slot zeroed Trap T8 overflow buffer). To prevent multi-chunk pools from multiplying GPU command-buffer dispatches or allocating on the decode hot path, `ResidencyManager`, `resolve_slot_binding` (`crates/flm-engine/src/state_machine/record/mod.rs`), and `GraphRecorder::record_routed_experts` (`crates/flm-model/src/model/record/moe/mod.rs`) enforce four invariants:

1. **Mode 1 — Single-Chunk Layer Window Fast Path (`1` binding, `3` dispatches, `0` heap allocations):**
   When `ResidencyManager::set_layer_partitions` assigns `layer_idx` a contiguous `LayerSlotPartition { base, len }` that lies entirely within a single chunk ($\lfloor \text{base} / S_c \rfloor = \lfloor (\text{base} + \text{len} - 1) / S_c \rfloor$), `resolve_slot_binding` **must** call `pool.window_slice(window.base, window.count)` first—even when `pool.num_chunks() > 1`—and bind that single slice as `arena` (`window_base_slot = window.base`, `window_slot_count = window.count`, `chunks = &[]`). This executes `1` `gather_qmv_4bit` (`gate`), `1` `gather_qmv_4bit` (`up`), and `1` `swiglu_down_proj` (`down`) dispatch (`3` dispatches and `2` barriers total per layer) with **0 heap allocations**.
2. **Mode 2 — Multi-Window Layer Partitioning (`len > max_window_slots`) & Stack-Allocated Active-Chunk Bitmask Dispatch:**
   When `num_slots > moe_layers * max_window_slots` (for example, `Class R` full residency of `2,944` experts on a device where `expert_count = 128 > max_window_slots = 100`), capping each layer to `1` window would leave slots `2,300..2,944` (`644` slots = `853 MiB`) permanently unassignable and prevent `Class R` (`is_fully_resident = true`) from ever being reached. `plan_layer_partitions` therefore permits a layer partition to span up to $\lceil \text{expert\_count} / S_c \rceil$ (`2`) adjacent chunks when budget allows. Whenever a layer's resident slots span multiple chunks (or the pool is unpartitioned), `record_moe_finish_step` computes a `u64` active-chunk bitmask from the current token's `mapped_slots[..top_k]` (`chunk_idx = slot_id / slots_per_chunk`) into a stack-allocated `[SlotChunkBinding; MAX_STACK_ROUTER_READBACK]` buffer:
   - **Never bind or dispatch empty chunks:** Only chunks containing at least one of the current token's `top_k` routed slots (`1..=min(top_k, num_chunks)` chunks, and at most `2` chunks for a `128`-expert partitioned layer) are bound and dispatched. Binding all `0..num_chunks` (`23..30` chunks $\rightarrow$ `69..90` dispatches/layer) is strictly forbidden.
   - **Zero inter-chunk pipeline barriers:** Because each chunk writes to disjoint `k_idx` rows of `scratch.gate`, `scratch.up`, and `scratch.expert_out` (guarded by `moe_window_guard.tmpl.wgsl`), chunk dispatches within the same projection have zero data dependencies. `record_routed_experts` emits **0** barriers between chunk `c` and chunk `c + 1`, issuing only a single barrier after all active `gate`/`up` chunks finish and a single barrier after all active `down_proj` chunks finish.
3. **Mobile Tile-Based / USSE Subgroup & Cache Invariants:**
   - **Execution Cluster Subgroup Clamping (`MAX_QMV_WORKGROUP_SIZE = 32`):** When a mobile GPU reports a logical `subgroupSize` wider than its hardware execution cluster width (e.g., PowerVR C-Series `subgroupSize = 128` across four 32-lane USSE clusters), 1-row-per-workgroup QMV kernels (`qmv`, `gather_qmv`, `swiglu_down_proj`) clamp `WORKGROUP_SIZE` to `32` with `let stride = min(sg_size, WORKGROUP_SIZE);` and `if (lid.x >= sg_size) { return; }`, avoiding 4× redundant row evaluation and shared-memory barrier stalls.
   - **Unified-Memory `HOST_CACHED` Preference:** `MemoryPolicy::Device` and `UnifiedDeviceLocal` select `VK_MEMORY_PROPERTY_HOST_CACHED_BIT` whenever offered alongside `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` so `IoPool` `memcpy` uploads and CPU readbacks hit ARM L3 and SoC System Level Cache (SLC) rather than uncached write-combining memory.
   - **Non-coherent `HOST_CACHED` mappings must be flushed (`L172.A.5`):** standalone storage buffers (`find_memory_type`) rank `HOST_CACHED` above `HOST_COHERENT`. The Mali-G715 (Pixel 9 Pro) offers `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` and `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED`, but no type that is both cached and coherent, so slot arenas land in cached **non-coherent** memory there (MoltenVK's single host-visible type on Apple Silicon is cached and coherent, which hid this on macOS and iOS). Every CPU store through `host_ptr` must therefore be followed by `DeviceBuffer::flush_mapped_range`, and every CPU load through it preceded by `invalidate_mapped_range`. `VulkanSlotPool` does both (`flush_host_stores`, `invalidate_for_host_loads`) and `MultiChunkSlotPool` flushes its zeroed chunks; the `gpu-compute` write/read helpers already did. Before this, freshly streamed experts were read stale: greedy edge0-8b output on the Pixel differed on every run and in-app turns were garbage. Afterwards, `--slots 300/544/1000` and auto-sized (`1617`) runs produce md5-identical greedy output, and three repeated `--slots 544` runs match (`crates/flm-stream/tests/test_slot_pool_noncoherent_mapping.rs` models the mapping).
4. **Session Snapshot / Restore Epoch Consistency (`SessionState::snapshot` / `restore`):**
   `SlotPool` maintains a monotonic `mutation_epoch: AtomicU64` incremented on every `write_slot`, `write_slot_bundle`, and `zero_slot`. When `SessionState::restore(&snapshot)` is called on a session sharing `Arc<dyn SlotPool>`, it synchronizes host `model_state` back to GPU buffers (`model_state.sync_to_device()`) and invalidates/reconciles non-pinned `ResidencyManager` mappings whenever `slot_pool.mutation_epoch() != snapshot_epoch`.

---

## 21. The in-browser backend — `gpu_compute::wgpu` + OPFS

> [!IMPORTANT]
> **Verdict: this can be built, and it is now a bounded piece of work rather than a research project.** It
> is scheduled as **L21** behind two gates: the §3.4 device seam, and one throughput measurement. Until a
> token is actually decoded in a browser, nothing here may be described as working (§0 rule 14) and §15.5's
> thin-client statement stands as the current truth.

### 21.1 The claim, stated precisely

**In scope:** the 4-bit `edge0-8b` checkpoint downloaded once into **OPFS**, experts streamed from OPFS
into WebGPU buffers, prefill and decode executing on the GPU in a dedicated Web Worker, on **desktop
Chromium-class browsers**. The Flutter web build selects it when the capability probe passes and falls
back to `RemoteBackend`, with the reason displayed, when it does not.

> [!NOTE]
> **Size, measured.** `ls -l models/edge0-8b/` on 2026-09-17 gives `model.safetensors` =
> **4,508,697,328 B (4.51 GB)**, with the tokenizer, LoRA and prerouter adapters bringing the download
> to **4,576,122,089 B (4.58 GB)**. Of that, the routed experts are **3,906,994,176 B (3.639 GiB /
> 3.91 GB)** — see §7.0. The "4.63 GB / 3.9 GB" figures used in the rest of this section predate the
> measurement and should be read as approximate until every occurrence is reconciled.
>
> The fallback is **announced, not silent** (DESIGN §1.6.4): switching to `RemoteBackend` is a different
> product and is displayed. What is forbidden is shrinking context, pool or precision to force Mode B.

**Not in scope, and not to be implied anywhere:** iOS/iPadOS Safari (per-origin storage limits make a
4.5 GB resident checkpoint unviable), phones, the 35B model, and any throughput figure before §21.9's
gate.

### 21.2 Why this is bounded — the limits already line up

Three assets exist before any work starts: every kernel is already a templated WGSL file (§0 rule 9), the
§3.4 seam already hides the device, and the constraints this engine was built under for MoltenVK happen to
be WebGPU's defaults.

| WebGPU default limit                                               | ferrisLM today                                                                                                                           | Head-room                                                   |
| ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| `maxStorageBuffersPerShaderStage` = 8                              | ≤ 8 bindings, enforced by [`python3 scripts/check_descriptor_count.py`](../../scripts/check_descriptor_count.py); `kda` is tightest at 7 | **At the limit, already guarded**                           |
| `maxComputeInvocationsPerWorkgroup` = 256                          | Largest workgroup in the registry is 256                                                                                                 | **At the limit, currently unguarded**                       |
| `maxComputeWorkgroupStorageSize` = 16 KiB                          | 256 × f32 reduction scratch ≈ 1 KiB                                                                                                      | Comfortable                                                 |
| `maxBufferSize` = 256 MiB, `maxStorageBufferBindingSize` = 128 MiB | Expert slot is 1.266 MiB; arenas are already chunked for `maxStorageBufferRange` (§6.5)                                                  | Request adapter limits at init; the chunking already exists |
| **No push constants**                                              | `params: &[u8]` (§3.4.3)                                                                                                                 | Absorbed by the seam                                        |

> [!CAUTION]
> **This alignment is inherited conservatism, not planning, and it is one commit from being lost.** A ninth
> binding or a 512-thread workgroup forecloses the web target silently — the native build would not even
> warn. `python3 scripts/check_descriptor_count.py` guards the first; **L21 adds the workgroup-ceiling guard to `just lint`
> so the second cannot regress either.** These two checks are the cheapest part of this entire section and
> they are worth keeping even if L21 is never started.

### 21.3 Blocker A — a browser cannot block on GPU readback

WebGPU buffer readback (`mapAsync`) requires the JavaScript event loop to turn and cannot block synchronously on `wasm32`. The engine solves this with a single `DecodeStateMachine` (`enum DecodeStep { Record(LayerIdx), AwaitRouting(LayerIdx), AwaitToken, Done(TokenId) }`) driven synchronously on native and via `.await` suspension points on the Dedicated Web Worker, paired with **`StreamMode::SoftMiss`** (`1` `mapAsync`/token + `832 B` Routing Summary and variance-preserving shared-expert residual compensation) and **3-window `Verify`** (`Track L103.B.1`, [`docs/design/web_engine.md`](web_engine.md) §5.3) to eliminate 23 per-layer event-loop stalls.

#### 21.3.1 What exists today instead — two wasm32 stubs that report success

`WgpuSubmission::wait` and `read_bytes` on `wasm32` must never return silent `Ok(())` without waiting; readback uses the two-phase `enqueue_read` / `poll_read` contract (`ComputeDevice::wait_read`) specified in [`docs/design/web_engine.md`](web_engine.md) §5.3.

#### 21.3.2 The layering consequence (resolved)

`flm-ops`, `flm-stream`, `flm-model`, and `flm-engine` depend on `gpu-compute` with `default-features = false` and expose `vulkan` and `wgpu` as separate features (`crates/flm-web/Cargo.toml` enables `features = ["wgpu"]`). `WebLocalBackend` loads checkpoints from OPFS via `load_engine_from_opfs` (`crates/flm-web/src/backend/mod.rs`).

### 21.4 Blocker B — storage, quota and eviction

Inside a Dedicated Worker, `FileSystemSyncAccessHandle.read()` is synchronous, mediated by the single-worker exclusive `OpfsHandleMultiplexer` (`P0` decode repairs preempting `P1` downloads within `<= 250 us`, `Track L103.H.4`, [`docs/design/web_engine.md`](web_engine.md) §8.2). `navigator.storage.persist()` and `navigator.storage.estimate()` are checked before download; if refused, the capability probe fails loudly and selects `RemoteBackend`.

#### 21.4.1 The 4 GiB question, answered precisely

`wasm32`'s 4 GiB cap applies only to Wasm linear memory, not to `GPUBuffer` VRAM, OPFS files, or JS `ArrayBuffer`s. `flm_safetensors::ByteSource` (`crates/flm-safetensors/src/source.rs`) uses `u64` offsets (`len_u64`, `read_exact_at_u64`), and bulk expert transfers flow OPFS → JS `ArrayBuffer` → `GPUQueue.writeBuffer` (`ExternalMemoryStreamer`) without entering Wasm linear memory ([`docs/design/web_engine.md`](web_engine.md) §3.4–§3.5).

### 21.5 Crate structure

`gpu_compute::wgpu` implements `ComputeDevice` on both native and `wasm32` (enabling headless desktop WebGPU conformance testing), while `flm-web` (`wasm32` + host unit test target) provides `OpfsSource`, `OpfsHandleMultiplexer`, `BrowserWorkerRuntime` (`WorkerHost`, paired with Web Locks + `BroadcastChannel` leader-follower coordination in `app/web/flm_worker.ts`), and `WebLocalBackend`.

### 21.6 What is reused, and what is genuinely new

| Reused **unchanged** (`default-features = false, features = ["wgpu"]`)                         | Browser-specific (`gpu_compute::wgpu` + `flm-web`)                        |
| ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| All WGSL shaders (`crates/flm-ops/shaders/`) and `wgsl-tmpl`                                   | `gpu_compute::wgpu` (`ComputeDevice` + `ExternalMemoryStreamer`)          |
| `flm-ops`, `flm-model`, `flm-quant`, `flm-common`, `flm-tokenizer`, `flm-stream`, `flm-engine` | `OpfsSource` + `OpfsHandleMultiplexer` + quota/persistence manager        |
| `flm-chat`, `flm-agent`, `flm-serve` (client), `flm-ffi`, and `app/`                           | Async `DecodeStep` driver + `StreamMode::SoftMiss` (`1` `mapAsync`/token) |

### 21.7 Testing — a browser is the last resort, not the first

| Level                    | What runs                                                                                                                                                                         | Where                        |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| **Device conformance**   | `run_conformance(&dyn ComputeDevice)` (§3.4.5) against `gpu_compute::wgpu` **natively**                                                                                           | Desktop CI, no browser       |
| **Kernel parity, 4-way** | `cpu_reference` ↔ `CpuDevice` ↔ `gpu-compute` ↔ `gpu_compute::wgpu`, one suite via `devices_under_test()`                                                                      | Desktop CI                   |
| **Limit conformance**    | `wgpu` native with **WebGPU downlevel defaults forced** — 8 storage buffers, 256 invocations, 16 KiB workgroup storage. Catches a web-breaking kernel change on the native runner | Every PR                     |
| **wasm build**           | `cargo check --target wasm32-unknown-unknown -p flm-web -p gpu-compute`                                                                                                           | Every PR                     |
| **OPFS unit**            | `wasm-bindgen-test` in headless Chrome: write/read/range/quota/persistence-refused                                                                                                | The `web-e2e` job            |
| **End-to-end**           | `WebLocalBackend` + the **tiny synthetic model** (L9.2) in headless Chrome: greedy tokens identical to the native path                                                            | The `web-e2e` job            |
| **Real checkpoint**      | Manual, opt-in, never in CI                                                                                                                                                       | A documented local procedure |

> [!CAUTION]
> **§0 rule 4 applies without exception.** CI never downloads the 4.63 GB checkpoint, never fills a runner's
> OPFS, and runs one browser instance for the whole matrix. The end-to-end web test uses the tiny model.

### 21.8 Honesty rules specific to this section

1. **"ferrisLM runs in the browser" stays false** in the README, the app and every commit message until §21.9's
   exit gate passes — and then it is qualified with the browser, the machine and the measured rate.
2. **No projected throughput.** Not from the native `wgpu` path, not from a kernel microbenchmark, not from
   §2.8's arithmetic. The only publishable number comes from an end-to-end browser run.
3. **The fallback is a feature, not a failure.** If the probe fails the app uses `RemoteBackend` and says so
   plainly in the dev banner (§20.4), exactly as it does for the CPU-reference path.
4. **If the gate fails, this section is deleted**, not weakened. A slow in-browser engine that ships is worse
   than none: it becomes the number everyone quotes.

### 21.9 The gate, and M21

**Entry gate (before any of L21.2 onward is written):** a throwaway spike measuring OPFS read → GPU upload →
`qmv` dispatch on the real 1.266 MiB expert-bundle size in Chromium, reported as effective GB/s end to end.
§2.8 says a cold token needs 233 MiB of expert reads; that figure plus the measured bandwidth gives an
honest upper bound on tok/s **before** the work is committed to. If the bound is not materially better than
`RemoteBackend` over a typical connection, the answer is no and L21 closes.

#### Exit gate (M21)

1. `WebLocalBackend` decodes the **tiny model** in headless Chrome with tokens identical to the native path.
2. The real checkpoint downloads to OPFS, survives a browser restart with `persist()` granted, and decodes.
3. Peak wasm linear memory and peak GPU allocation are both **measured** and recorded.
4. Decode throughput is **measured in a browser** and published with the browser and machine named.
5. The limit-conformance and workgroup-ceiling checks are in `just lint`, so the native build cannot silently
   break the web target.

| #       | Milestone                                                                                                      | Proves                                                        |
| ------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| **M21** | `gpu_compute::wgpu` + `flm-web`: the 8B checkpoint in OPFS, streamed experts, GPU decode in a Worker, measured | ferrisLM runs in a browser — or, honestly, that it should not |

Two additions to the exit gate, imposed by DESIGN §1.6.4:

<!-- markdownlint-disable MD029 -->

6. **The `ExecutionPlan` is reported.** Any browser throughput number is published together with the
   execution class, the tier, the slot-pool size and the granted adapter limits, so a measurement taken
   at one operating point cannot be quoted as another.
7. **The measured $h$ accompanies the throughput.** A tok/s figure without its hit rate is
   uninterpretable, because §7.0's equation spans two orders of magnitude across $h$.

<!-- markdownlint-enable MD029 -->

### 21.10 Mapping the browser onto DESIGN §1.6

The browser is a **host tier**, not a new execution class. The same `ExecutionPlan` derivation applies;
only the capability source differs (a WebGPU adapter instead of `VK_EXT_memory_budget`).

| DESIGN §1.6 element    | Native source                         | Browser source                                                                                                                                                                    |
| ---------------------- | ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Device memory budget   | `VK_EXT_memory_budget` (VK-15)        | No equivalent. Derived from `maxBufferSize` × the number of arena chunks the adapter grants, which is a _permission_, not a measurement of free VRAM                              |
| Slot-pool size         | `StreamOptions::slots`                | Same field. Bounded additionally by `maxStorageBufferBindingSize` per chunk — 101 slots per 128 MiB chunk at the spec default ([`docs/design/web_engine.md`](web_engine.md) §3.6) |
| Class **S**            | Direct I/O from NVMe                  | OPFS sync reads → `writeBuffer`. Default and only realistic class for `flm-8b`                                                                                                    |
| Class **R**            | 2,944 slots, 3.639 GiB arena          | Requires ~30 arena chunks at the default binding size; reachable on desktop adapters that grant it, **[Pending Physical GPU Target]**                                             |
| Class **D**            | Same kernels, routing disabled        | Identical; nothing in the browser path is MoE-specific except the slot pool and the router readback                                                                               |
| Tier **T0**            | Phones                                | Explicitly named in `DESIGN.md:116` as including `maxStorageBufferBindingSize`-constrained browsers                                                                               |
| "Fail loudly" (§1.6.4) | Typed load error naming the shortfall | `WebGpuCapabilityStatus::{InsufficientLimits, QuotaRefused, PersistenceRefused, ModelMissing}` (`crates/flm-web/src/probe.rs:12-36`) — already typed, already names the shortfall |

> [!IMPORTANT]
> Switching from Mode B (in-browser engine) to Mode A (thin client against a remote host) is **not** the
> silent degradation that §1.6.4 forbids: it is a different product, and it is announced in the dev
> banner. Shrinking the context, the pool or the precision to make Mode B fit **is** forbidden.

The I/O-bound ceiling for the browser, stated as a formula rather than a number, because neither input
exists yet:

$$\text{tok/s}_{\max} = \frac{R}{(1 - h)\,k\,B\,L_{\text{moe}}}$$

with $R$ the measured effective OPFS→VRAM bandwidth. For `flm-8b` the denominator is 244,187,136 bytes
at $h=0$ and 2,441,871 bytes at $h=0.99$ (§7.0). $R$ is **[Pending Physical GPU Target]** — the entry
gate above exists to obtain it — and $h$ is unmeasured (TODO L39.1). Until both exist, §21 publishes
the formula and no evaluation of it.

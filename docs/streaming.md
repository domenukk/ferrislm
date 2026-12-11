# SSD Streaming Expert Layers (streaming)

> [!IMPORTANT]
> **Everything from "The Problem" down to "Why Whole-Layer Loading Is Also Fast" describes the
> _upstream Python/MLX reference_, not this tree.** `flm/streaming/` (`mmap.py`, `cache.py`,
> `layer.py`, `options.py`), `StreamingSwitchGLU`, `LayerOptions`, `mx.compile`, `gather_qmm` and the
> `staged_*` knobs do not exist in the Rust workspace and are deliberately not ported
> ([`docs/design/gpu_and_streaming.md`](design/gpu_and_streaming.md) §7.4). They are preserved here as
> the **behavioural contract** the Rust port was measured against.
>
> The Rust authorities are:
> [`docs/design/gpu_and_streaming.md`](design/gpu_and_streaming.md) §7 (residency, slot pool, decode
> pipeline), [`docs/moe.md`](moe.md) §9 (ticket identity, slot sizing, residency signature), and
> §"Rust port status" at the end of this file (prefetch strategy and depth).
>
> [Verified 2026-09-21] `rg -n 'StreamingSwitchGLU|LayerOptions|staged_replace|asm_cache' crates/`
> returns no Rust source matches.

## The Problem

Qwen3.6-35B-A3B has 40 layers × 256 experts, with each layer's MoE weights around 310MB after 4-bit quantization — keeping them all resident far exceeds the Apple Silicon unified-memory budget. flm's approach: **keep the weights on SSD, mmap them into the GPU on demand, and use LRU + prefetch + fixed slots to turn "tens of MB moved per step" into "almost nothing moved per step"**.

Core components (`flm/streaming/`):

| Module       | Responsibility                                                                        |
| ------------ | ------------------------------------------------------------------------------------- |
| `mmap.py`    | `SafetensorsMmap`: single-file byte-range mmap, lazily reads raw bytes by tensor name |
| `cache.py`   | `SharedExpertCache`: cross-layer shared LRU with capacity `cache_slots`               |
| `layer.py`   | `StreamingSwitchGLU`: one instance per layer, holding all execution paths and state   |
| `options.py` | `LayerOptions`: typed configuration (a replacement for deployment-time env knobs)     |

## Math Contract (must be bit-identical to the vendored model)

The MoE block math is `down(silu(gate(x)) * up(x))`, i.e. `_swiglu(up, gate) = nn.silu(gate) * up`. **The bundle order maps directly onto the order of the math parameters**, so the weight stack needs no reordering:

- **separate (unfused)**: the bundle order is `("up_proj", "gate_proj", "down_proj")` — up first! After stacking, the wargs order matches the `_swiglu(up, gate)` signature position by position: `(w_u, s_u, b_u, w_g, s_g, b_g, w_d, s_d, b_d)`.
- **fused gate+up**: the bundle order is `("gate_up_proj", "down_proj")`; the row layout of gate_up is **gate rows on top, up rows below** (concatenated along the output feature axis), and `mx.split(x_gu, 2, -1)` yields `(gate, up)`.

Any reordering (e.g. the historical gate-first bundle order) is exposed by the reference comparison in `crates/flm-model/src/modules/moe/mod.rs` (relative L2 jumps from ≈0.2% to ≈100%).

### Quantized Layout

- `switch_mlp.<proj>.weight`: packed u32 `[E, out, in/8]` (4-bit affine, group size 64);
- `scales` / `biases`: bf16 dtype, per group `[E, out, in/64]`;
- Kernel: `backends.quant.gather_qmm` (MLX quantized gather matmul), with bf16 internal precision after dequantization (relative L2 ≈0.24%; the test tolerance is calibrated against this).

## Execution Paths (from fast to full)

### 1. exact (on-demand bundle)

Deduplicate the routing indices → `_get_bundles(unique)` builds per expert (read from the LRU or mmap) → stack → `gather_qmm`. The slowest but most general path; it is the correctness baseline for the other paths.

### 2. staged (fixed-slot double buffering, the decode workhorse)

- `staged_n` fixed slots plus an overflow zero slot;
- Routing indices → `mx.take` on the slot table, **indices never leave the GPU** (zero host synchronization per layer per step);
- `staged_sync`: fill synchronized at step boundaries; `asm_cache`: caches the slot table and the stacked graph nodes per expert set, so repeated sets are not rebuilt; `incr_stack`: replaces the 9 `mx.stack` nodes with incremental-stack `put_along_axis` row writes (deduplicated against the LRU while staged is active, and returned by `incr_writeback`);
- Missing experts map to the overflow zero slot and their contribution is dropped; if a slot is not ready, the path falls back to exact.

### 3. hot (LRU-resident top-N)

- Each layer picks its top-N (`hot_per_layer`) from the decayed counts `_hot_counts`; experts that hit in the LRU live as a resident stack (`load_hot_layer` / `materialize_hot`, with the sliding window `hot_window` controlling how many layers stay resident at once);
- Hits take the stacked gather; misses take exact with a scatter-add.

### 4. full-layer (whole-layer loading for E3b, the prefill workhorse)

- `load_full_layer()`: loads the layer's 9 tensors directly (the checkpoint already stores each layer as a single stacked tensor; the mmap dtype conversion costs ≈9ms per layer, and the CPU load is hidden under the previous layer's GPU execution);
- `_gather_sort` folds the batch into the token dimension → sorted gather → `_scatter_unsort` un-sorts and restores the batch dimension;
- `full_layer_prefill` turns whole-layer prefill on per tier, and `prefill_full_layers` limits it to the leading N layers (0 = every layer, the edge0-8b setting); layers outside that range go through hot/exact;
- After use, `clear_full_layer()` frees the GPU copy, and the page cache carries the hot data.

## Sorting and Compilation

With `use_compile`, the staged/exact paths are wrapped in `mx.compile`:

- set sizes ≥64 use the sorted variant `_moe_math_sorted` (`_gather_sort` preprocessing + sorted gather + `_scatter_unsort` restore);
- otherwise the direct gather variant `_moe_math` is used;
- the two are mathematically equivalent, and the tests compare every path against exact.

## Key Options (`LayerOptions`)

| Field                                                               | Meaning                                                                            | Default                     |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | --------------------------- |
| `staged` / `staged_n` / `staged_trigger`                            | Fixed-slot decode toggle / slot count / trigger top-k                              | False / 8 / 8               |
| `staged_replace`                                                    | The staged set **replaces** routing (paired with the prerouter; zero drops)        | False                       |
| `staged_sync` / `asm_cache` / `incr_stack` / `incr_writeback`       | Fill synchronization / graph-node cache / incremental stack / writeback to the LRU | True / True / False / False |
| `hot_per_layer` / `hot_update_interval` / `hot_decay` / `pin_bonus` | Hot-expert residency count and refresh                                             | 0 / 4 / 0.75 / 2.0          |
| `cache_slots` / `prefetch_cap`                                      | LRU capacity / prefetch buffer                                                     | 64 / 48                     |
| `load_threads` / `prefetch_threads`                                 | Build / prefetch thread counts                                                     | 8 / 4                       |
| `full_layer_prefill` / `prefill_full_layers`                        | Whole-layer prefill loading / number of leading layers                             | False / 0                   |
| `prefill_hot`                                                       | hot stack size during prefill                                                      | 0                           |
| `use_compile` / `top_k`                                             | compile wrapping / routing top-k override                                          | True / None                 |

Presets: `staged_k4()` (edge0-35b: staged decode with 4 slots, prefill hot stack 32, on-demand prefill), `prod_k8()` (edge0-8b: the reference deployment profile — staged decode off, E3b whole-layer prefill), and `staged_k8()` (the plain K=8 staged variant). Both tiers share `cache_slots=64`.

## Why Whole-Layer Loading Is Also Fast

The MoE weights in the checkpoint are already single per-layer stacked tensors (such as `[256, 512, 256]`), so a whole-layer load is 9 direct reads + a dtype view, not 256×9 per-expert builds. CPU loading and GPU execution are overlapped through the `before_layer_cb` + `async_eval_per_layer` pipeline.

> Note that a fused gate_up whole-layer load must **interleave the gate/up rows per expert** (consistent with the per-expert concatenation in `_build`); concatenating the two `[E, ...]` tensors wholesale and then reshaping produces misaligned rows (a real bug in an early version, now pinned down by `test_full_layer_prefill_matches_exact[fused]`).

---

## Rust port status: Direct I/O, two-tier residency, `StreamMode`, synchronization, prefetch strategy, and depth (normative)

Everything above this line is the historical Python/MLX reference contract. This section documents the shipped Rust
streaming subsystem across [`flm-stream`](../crates/flm-stream), [`flm-safetensors`](../crates/flm-safetensors),
[`flm-engine`](../crates/flm-engine), and [`gpu-compute`](../crates/gpu-compute).

### Shipped Rust streaming components (`v0.2.0`)

| Component                                 | Location                                                                           | Role                                                                                                                                                                                                                                         |
| ----------------------------------------- | ---------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ExpertStore`                             | `crates/flm-stream/src/store.rs`                                                   | Pre-indexed $O(1)$ 64-bit byte-range lookup across single-file, sharded `.safetensors`, and 16 KiB-aligned `EXPERT_BUNDLE_PACKED` checkpoints                                                                                                |
| `VulkanSlotPool` & `MultiChunkSlotPool`   | `crates/flm-stream/src/slots.rs`, `crates/flm-stream/src/multi_chunk_slots.rs`     | Fixed-capacity GPU slot rings (`Arc<dyn SlotPool>`) with Trap T8 zeroed overflow slot, explicit `vkFlushMappedMemoryRanges` flushes on non-coherent UMA heaps (`L172.A.5`), and multi-chunk binding windows (`WebGpuSlotPool`)               |
| `ResidencyManager` & `DeviceResidencyLut` | `crates/flm-stream/src/residency/mod.rs`, `crates/flm-stream/src/residency_lut.rs` | $O(1)$ direct-indexed LFU-LRU slot retention (`FREQUENCY_TICK_BONUS = 16`), per-session pin scopes, and on-GPU slot resolution                                                                                                               |
| `DirectIoReader` & `BouncePagePool`       | `crates/flm-stream/src/direct_io/mod.rs`                                           | Coalesced 4096-byte `O_DIRECT` (Linux/Android), `fcntl(F_NOCACHE)` (macOS/iOS), and `FILE_FLAG_NO_BUFFERING` (Windows) reads backed by a lock-free `ArrayQueue<AlignedPageBuffer>` bounce pool (`L176.B.1`)                                  |
| `PreadBundleCache`                        | `crates/flm-stream/src/io/bundle_cache.rs`                                         | Bounded Tier-2 Wasm/host RAM LRU cache (`min(avail / 3, 1.5 GiB)` on `wasm32`) recycling evicted expert bundle buffers in place when no OS `mmap` page cache exists (`L185.C`)                                                               |
| `IoPool` & `UploadTimelineGate`           | `crates/flm-stream/src/io/mod.rs`, `crates/flm-stream/src/timeline_gate.rs`        | Lock-free priority `Injector` + worker queues (`Priority::High` demand repairs ahead of `Priority::Normal` lookahead prefetches), 3-way parallel split `pread`, and `VK_KHR_timeline_semaphore`-gated GPU execution (`L172.A.3`, `L174.C.1`) |
| `StreamMode`                              | `crates/flm-stream/src/prefetch.rs`                                                | Four operating modes: `Verify` (lossless exact routing + repair, default), `SoftMiss` (single-submit overflow routing + background `TokenRoutingSummary` promotion), `Replace`, and `Resident`                                               |

### Implemented Rust streaming components (`L179`–`L185`)

- **Single- and multi-shard Direct I/O (`DirectIoReader`)**: `crates/flm-stream/src/direct_io/mod.rs:205`
  (`open`, `open_sharded`, `open_dir_with_quant`, `read_shard_exact_at`) and
  `crates/flm-stream/src/direct_io/shards.rs` (`coalesce_contiguous_shard_ranges`,
  `resolve_checkpoint_shard_paths`, wired into `crates/flm-engine/src/stream_init.rs:774`) stream
  sector-aligned expert bundles over Linux/Android `O_DIRECT`, Apple `fcntl(F_NOCACHE)`, and Windows
  `FILE_FLAG_NO_BUFFERING` across both single-file (`edge0-8b`) and multi-shard (`edge0-35b`) checkpoints,
  plus on-the-fly `16 KiB`-aligned `EXPERT_BUNDLE_PACKED` transpose during download via
  `StreamingBundleIngestor` (`crates/flm-cli/src/cmd/download/mod.rs`, `L180.F`).
- **Page-safe `madvise` locality control**: `crates/flm-safetensors/src/advise.rs:81` and
  `crates/flm-stream/src/store/locality.rs` apply inner-rounded page-safe `DontNeed` eviction and coalesced
  per-expert range advice (including packed bundle suffixes) so releasing cold experts never drops adjacent
  hot pages.
- **Discrete timeline sync, `VK_EXT_memory_priority`, & `packed_sb` (`L180.A`, `L180.D`)**: Unmapped
  discrete `SlotPool` and `MultiChunkSlotPool` uploads chain double-buffered `StagingPool` DMA through
  `UploadTimelineGate` (`crates/flm-stream/src/timeline_gate.rs`, `crates/flm-stream/src/slots.rs:210`,
  `crates/flm-stream/src/slots_policy.rs:140`), tag ephemeral slot buffers `MemoryPriority::Low` while
  keeping spine/KV buffers `MemoryPriority::High` (`crates/gpu-compute/src/device/mod.rs:205`,
  `crates/gpu-compute/src/vulkan/heap/mod.rs`), and dispatch `Affine4` bundles with single-source packed
  `bf16x2` `packed_sb` (`crates/flm-model/src/modules/bindings/mod.rs`).
- **Browser WebGPU `Class S` batching & Tier-2 `PreadBundleCache` (`L180.D`, `L181.C`, `L185.C`)**: Over
  `OpfsHandleMultiplexer`-backed 64-bit `OpfsSource` (`crates/flm-web/src/storage/mod.rs`),
  `BrowserClassSDispatchPlan` (`crates/flm-engine/src/stream_init/post_preload.rs:30-40`) runs single-submit
  `StreamMode::SoftMiss` (`1` submit + `1` end-of-token summary `mapAsync`) or 3-window `StreamMode::Verify`
  (`crates/flm-engine/src/state_machine/record/verify_window.rs`, `<= 3` warm router `mapAsync`s per token).
  Because OPFS handles lack an OS `mmap` page cache, `PreadBundleCache`
  (`crates/flm-stream/src/io/bundle_cache.rs:21,28,71`) provides a lazily populated `min(avail / 3, 1.5 GiB)`
  (`WASM32_MAX_BUNDLE_CACHE_BYTES`) Tier-2 Wasm RAM LRU cache of packed expert bundles with in-place slot
  reuse, exposing `PreadBundleCacheStats` via `Engine::pread_cache_stats`
  (`crates/flm-engine/src/lib.rs:403`) and `WebEngineDiagnostics::pread_bundle_cache`
  (`crates/flm-web/src/chat_store/types.rs:456,472`; verified in
  `crates/flm-web/tests/test_l185c_pread_bundle_cache_wasm.rs`).

### `MoePrefetchStrategy` is authoritative — wired across coordinator, engine, and runtime

`MoePrefetchStrategy` (`crates/flm-stream/src/prefetch.rs:64`, variants `Disabled`, `LookaheadGate`, and
`AsyncEarlyGate`, with `Display`/`FromStr` aliases `none`, `depth-1`, `adaptive`, `early-async`) is the
single control gate over speculative expert prefetch:

1. **Coordinator guards**: `PrefetchCoordinator` (`crates/flm-stream/src/prefetch.rs:158`, default
   `LookaheadGate` at `:210`, `set_strategy` at `:410`, `strategy` at `:416`) short-circuits immediately
   when `self.strategy == MoePrefetchStrategy::Disabled` in both lookahead paths
   (`crates/flm-stream/src/prefetch.rs:739` and `crates/flm-stream/src/prefetch/boundary.rs:107`) as well as
   `crates/flm-stream/src/prefetch/gate.rs:10`.
2. **Engine and runtime configuration**: `StreamOptions::strategy`
   (`crates/flm-stream/src/options.rs:59`), `Engine::set_moe_prefetch_strategy`
   (`crates/flm-engine/src/lib.rs:397`), and the runtime worker (`crates/flm-runtime/src/worker/slice/prefill_exec.rs:957`)
   propagate the configured strategy consistently across direct engine sessions, multi-session runtime
   turns, and real-checkpoint A/B sweeps (`flm bench moe-prefetch`,
   `crates/flm-cli/src/cmd/bench/moe_prefetch.rs`, `L179.E`).

### Prefetch depth and adaptive controller

`PrefetchCoordinator` accepts `prefetch_depth` verbatim from `StreamOptions` (`0` disables lookahead as a
true no-op), bounds in-flight speculative reads to `min(prefetch_depth * routing_top_k, pool / 2)`, and
pairs static tuning bounds (`MIN_PREFETCH_DEPTH = 1`, `MAX_PREFETCH_DEPTH = 2`,
`DEFAULT_PREFETCH_DEPTH = 1` in `crates/flm-stream/src/tuning.rs:17-23`, matching the single-token
prerouter lead in [`docs/prerouter.md`](prerouter.md) §2) with the runtime feedback controller in
`crates/flm-stream/src/prefetch_depth.rs` (stepping depth up on demand misses and down on unused
evictions within `[MIN_ACTIVE_PREFETCH_DEPTH, MAX_ACTIVE_PREFETCH_DEPTH]`).

**Verification commands:**

```bash
rg -n 'self\.strategy == MoePrefetchStrategy::Disabled' crates/flm-stream/src/
rg -n 'set_strategy|set_moe_prefetch_strategy' crates/flm-runtime/src crates/flm-engine/src
CARGO_BUILD_JOBS=4 FLM_REQUIRE_GPU=1 cargo test -p flm-stream --test test_prefetch --test test_l180d_multishard_advise_and_timeline -- --test-threads=2
```

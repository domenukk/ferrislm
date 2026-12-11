# Memory Budget and the Decode Hot Path

> **Scope:** how much of each device's RAM and GPU memory the engine is allowed to use for MoE expert
> residency, KV pages and IO staging (configurable, never hardcoded); how that budget follows OS pressure at
> runtime; and the remaining allocations, locks and stalls on the per-token path (router readback, prefill,
> tokenizer, prefix reuse under concurrent agents). §0–§0.3 are a **historical baseline**, verified against the
> working tree on 2026-09-20 and retained for provenance; **read [§0.4](#04-supersession--provenance-anchors)
> first** — it re-executes every `file:line` in §0–§0.3 at HEAD on 2026-09-21 and marks each one STILL TRUE or
> FALSE NOW. Nothing anywhere in §0 is inferred from `TODO.md` checkboxes.
>
> **Companion documents:** [`gpu_and_streaming.md`](./gpu_and_streaming.md) §7 owns `ExpertStore` / `SlotPool` /
> `ResidencyManager` and §7.8 the pressure table; [`model_architecture.md`](./model_architecture.md) §2.11 owns
> `DeviceProfile → ExecutionPolicy` (`plan` is a pure function in `flm-common`); [`prefix_cache.md`](./prefix_cache.md)
> owns CoW forking and the on-disk prefix container. This document adds no second planner, allocator or pool.
>
> **Work queue:** Implemented & verified 2026-09-20 in **Track L75 (G–I)** and **Track L76** (archived in [`docs/roadmap/TODO_archive_l69_l77.md`](../roadmap/TODO_archive_l69_l77.md)); `RadixKvCache::fork_snapshot` wiring into `/btw`, `/side`, and `/simplify` is tracked in **Track L78.A.2–A.3** and **Track L78.E.2** ([`TODO.md`](../../TODO.md)).

---

## 0. Current State at HEAD (verified 2026-09-21; Tracks L75/L80 closed, Track L83.A–B active)

| Subsystem                                              | Verified Production State (`HEAD`)                                                                                                                                                                                                            | Remaining Work (`TODO.md` Track L83)                                                                                                                                                                                                        |
| :----------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **`[memory]` Config & `plan_with_config` (§1.1–§1.2)** | **Live (`L80.C.1` / `L80.C.4`):** `MemoryConfig` and `plan_with_config` drive `RuntimeOptions::from_plan` across CLI and FFI (`0` `RuntimeOptions::default()` outside tests; `store::BUNDLE_BYTES` replaced by `spec.expert_bundle_bytes()`). | **`L83.A.1`**: Wire `MemoryBudget.prefill_chunk` (`PrefillChunkSize::from_budget`) into `Engine` (`lib.rs:314`).                                                                                                                            |
| **Pressure Loop (`step_residency`, §1.5)**             | **Live (`L80.C.2`):** `WorkerCommand::MemoryPressure` routes through `LocalBackend` to `Engine::apply_memory_pressure` and `step_memory_pressure` (`SLOT_POOL_TRIM_SHIFT` deleted).                                                           | —                                                                                                                                                                                                                                           |
| **Router LUT & `ReadbackRing<8>` (§2.1)**              | **Live (`L80.D.1`):** `router_resolve_slots` updates `DeviceResidencyLut` (`[23, 128]`), and `ReadbackRing::acquire_slot` tracks `Unallocated \| Idle \| InFlight` occupancy without overwriting unpolled slots.                              | **`L83.A.4`**: Gate `record_moe_router` (`record.rs:90-94`) strictly on `miss_mask != 0` rather than `is_layer_fully_resident`.                                                                                                             |
| **Decode Hot-Path Locks & Kernels (§2.2–§2.5)**        | **Partial (`L80.D.4`–`D.5`):** `ID_MLA_DECODE_SPLITK`, `ID_LORA_DOWN_BATCH`, and `ID_SAMPLE_REDUCE` compile and pass parity; `DecodeStageProfile` tracks fences/readbacks per token (`L80.D.10`).                                             | **`L83.A.3` & `L83.A.4`**: Wire `record_fused_lora_proj_group` + `record_sample_reduce`, compile split-$K$ once at `KernelRegistry::new`, and replace `CommandStreamSlot = Mutex<CommandStream>` + dead `cmd_finish` with `&mut` ownership. |
| **Multi-Token Prefill & CPU Threading (§3.1)**         | **CPU-bound (`ChunkedPrefill::run`):** `PrefillRegime` branches `SingleToken` vs `SmallBatch \| LargeChunk` (`chunked.rs:258`), with SIMD `group_dot_u4` and intermediate `lm_head` elision.                                                  | **`L83.A.1` & `L83.A.2`**: Wire GPU batched prefill (`ID_QMM_SMALL_M` / `ID_GATHER_QMM_SMALL_M` / `CsrExpertBuckets`) and flatten nested $16 \times 16 = 256$ `std::thread::scope` CPU workers.                                             |
| **Prefix Reuse & Tokenization (§3.2–§3.3)**            | **Live (`L80.E.2`–`E.3`):** `encode_into_sink` is zero-alloc; `AdapterSetDigest` scopes radix edges.                                                                                                                                          | **`L83.B.1`–`L83.B.3`**: Unify single-owner `TieredSessionState`, eliminate `snap.0.snapshot()` deep copies, and replace $O(M^2)$ boundary tokenization in `prepare.rs` with single-pass `encode_into_sink`.                                |

### 0.1 Policy-derived parameters (`flm_common::policy::plan_with_config`)

All slot counts (`expert_cache`), `prefetch_depth`, `io_threads`, `SessionShape`, and `head_dim` limits derive from `plan_with_config(&profile, &spec, &memory_config)` (`L80.C.1`–`L80.C.5`); hardcoded `EXPERTS_PER_LAYER_PREFETCH`, `POST_LOAD_SLOT_BUDGET`, and `SLOT_POOL_TRIM_SHIFT` constants have been retired.

### 0.2 Track L80.C / L80.D / L80.E verification summary

Archived in [`docs/roadmap/TODO_archive_l78_l81.md`](../roadmap/TODO_archive_l78_l81.md) (`L80.C.1`–`L80.E.4`).

### 0.3 Five-pillar optimality summary

The five execution pillars—(1) GPU batched prefill (`§3.1`), (2) single-pass $O(M)$ boundary tokenization & CoW prefix reuse (`§3.2–§3.3`), (3) engine-wide `ResidencyManager` + `miss_mask == 0` slot resolution (`§1.7.3, §2.1`), (4) load-time split-$K$ MLA, fused LoRA epilogue, and single-submission `sample_reduce` (`§2.2–§2.5`), and (5) anti-tautology GPU test rigor (`§4.1`)—govern all hot-path work in `Track L83.A–B`.

### 0.4 Supersession & provenance anchors

#### 0.4.1 Provenance of every number this document quotes

Read from the checkpoint and the constants file, not assumed. `models/edge0-8b/config.json` is the authority;
`crates/flm-model/src/constants.rs` mirrors it and is asserted against it by the architecture conformance tests.

| Quantity                              | Value                                                             | Source                                                                                        |
| ------------------------------------- | ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `hidden_size`                         | `1536`                                                            | `models/edge0-8b/config.json` · `crates/flm-model/src/constants.rs:7`                         |
| `num_hidden_layers`                   | `24`                                                              | config.json · `constants.rs:13`                                                               |
| `first_k_dense_replace`               | `1` ⇒ **23 MoE layers** (grounds §2.1's "23 readbacks/token")     | config.json · `constants.rs:19`                                                               |
| `layer_group_size`                    | `4` ⇒ **6 MLA + 18 KDA** (layers 3,7,11,15,19,23)                 | config.json · `constants.rs:16` · predicate `crates/flm-model/src/arch/bailing/config/mod.rs` |
| `num_experts` / `num_experts_per_tok` | `128` / `8`                                                       | config.json · `constants.rs:31,34`                                                            |
| `moe_intermediate_size`               | `512`                                                             | config.json · `constants.rs:37`                                                               |
| `vocab_size`                          | `157,184` ⇒ f32 logits = `628,736 B` = **614 KiB** (grounds §2.5) | config.json · `constants.rs:10`                                                               |
| MLA latent dim                        | `kv_lora_rank 512 + qk_rope_head_dim 64` = **576** (grounds §2.4) | `constants.rs:97,91,101`                                                                      |
| `MLA_ROPE_THETA`                      | `6_000_000.0`                                                     | config.json `rope_theta` · `constants.rs:104`                                                 |
| LoRA                                  | `r = 16`, `α = 32` ⇒ `scale = 2.0` (grounds §2.5)                 | `constants.rs:122,125,133`                                                                    |
| `BUNDLE_BYTES`                        | `1,327,104 B`                                                     | `crates/flm-stream/src/store.rs:17`                                                           |
| Full routed-expert table              | `23 × 128 × 1,327,104 B` = `3,906,994,176 B` = **3.64 GiB**       | derived from the two rows above                                                               |
| `cpu_matmul_threads()`                | `Parallelism::current().worker_count()` (no literal cap)          | `crates/flm-quant/src/matmul/mod.rs:718-719`                                                  |
| `DEFAULT_PREFILL_CHUNK`               | `2048` tokens                                                     | `crates/flm-common/src/memory_budget/mod.rs:157`                                              |

#### 0.4.2 Stalled trajectory hot-path defects & salvageable algorithms (verified 2026-09-21)

An exhaustive audit of recent stalled agent trajectories (including wave `0b6be89f` and multi-token prefill investigation) identified three high-severity hot-path defects, unmasking why production models were unexpectedly falling back to CPU or issuing redundant GPU fences and lock operations:

1. **Multi-token prefill host-side diversion gate defect ([`prefill.rs:161-166`](../../crates/flm-engine/src/prefill/mod.rs#L161-L166))**:
   - In `crates/flm-engine/src/prefill/mod.rs`, `use_single_token_gpu_steps` was gated with:
     ```rust
     let use_single_token_gpu_steps = is_gpu_device
         && (tokens.len() == 1 || effective_chunk_size.get() == 1 || state.oracle.is_some()
             || state.is_fully_resident || model.expert_store.is_some());
     ```
   - Because `state.is_fully_resident` is `true` for all `Class R` resident models, and `model.expert_store.is_some()` is `true` for all `Class H` and `Class S` streaming models, this condition evaluated to `true` for **every real GPU model execution**!
   - Consequently, any multi-token prompt ($M > 1$) bypassed the single-token GPU step branch and fell into `prefill.rs:196-214`: executing `state.model_state.sync_from_device()`, invoking CPU `ChunkedPrefill::run`, and executing `state.model_state.sync_to_device()`. The heaviest prompt workloads paid full host-GPU memory round-trips to run un-accelerated on CPU!
   - _Resolution ([`TODO.md`](../../TODO.md) Track L85.A.2)_: Remove `|| state.is_fully_resident || model.expert_store.is_some()`, restricting single-token stepping strictly to `tokens.len() <= 1 || effective_chunk_size.get() <= 1 || state.oracle.is_some()`, and routing $M \ge 2$ into batched GPU prefill (`PrefillRegime::SmallBatch` / `LargeChunk`). **Done 2026-09-22 (`L85.A.2`, `L83.A.1`)**: `use_single_token_gpu_steps` has 0 hits repo-wide; the predicate is now `is_gpu_device && state.ensure_gpu_capacity(model, tokens.len()).is_ok()` (`crates/flm-engine/src/prefill/mod.rs:425-429`) dispatching `run_gpu_batched` for every $M$. See §3.4.

2. **Double-fence sampling and command buffer reset ([`finalize.rs:176-206,498,748`](../../crates/flm-engine/src/state_machine/finalize.rs#L176-L206))**:
   - `DecodeStateMachine::dispatch_gpu_sampling` acquired `cmd_primary`, called `cmd.reset()` (discarding prior recordings), and re-recorded repetition penalty, stochastic sampling, and `argmax` onto a separate command buffer pass before issuing `cmd.submit_async()` and blocking on `cmd.wait()`.
   - The forward pass in `GraphRecorder::record_head` (`crates/flm-model/src/model/record/recorder/mod.rs`) had already recorded an initial `argmax`.
   - As a result, every stochastic decode step (`temperature > 0` or active repetition penalty) incurred **two command submissions, two host-visible GPU fences, and a wasted 614 KiB readback per token**.
   - _Resolution ([`TODO.md`](../../TODO.md) Track L85.A.5)_: Eliminate `dispatch_gpu_sampling`. Record repetition penalty, stochastic sampling, and `argmax` inline within the primary compute command stream prior to the single submission, preserving 1 submission and 1 fence per token across greedy and stochastic modes.

3. **21-site per-token `std::sync::Mutex<CommandStream>` locks & dead `cmd_finish` ([`state/mod.rs:73-100`](../../crates/flm-engine/src/state/mod.rs#L73-L100))**:
   - `CommandStreamSlot` wrapped `std::sync::Mutex<CommandStream>`, and `GpuDecodeState` placed `cmd_primary`, `cmd_finish`, `sampling_workspace`, `pending_unpin_stack`, and `sampling_options` behind `std::sync::Mutex`.
   - Hot decode paths called `acquire_mut()` across 21 call sites in 7 files (`state_machine/record/mod.rs`, `finalize.rs`, `sync.rs`, `state/mod.rs`, `machine.rs`, `helpers.rs`, `prefill/chunked/mod.rs`), returning fallible `Result`s solely due to mutex poisoning risks.
   - Concurrently, `cmd_finish` was maintained, allocated, and reset across 4 sites (`state.rs:122,261,316,798-806`), yet never recorded any GPU dispatches.
   - _Resolution ([`TODO.md`](../../TODO.md) Track L85.A.5)_: Split `GpuDecodeState` by mutability: retain immutable device buffers/weights in `Arc<GpuDecodeState>`, transfer `cmd_primary`, `sampling_workspace`, and `pending_unpin_stack` by exclusive `&mut` ownership to the single decode worker thread, eliminate `cmd_finish`, and move `sampling_options` to `arc_swap::ArcSwapOption`.

## 1. One budget, one planner, one config section

### 1.1 `[memory]` in `flm.toml`

```toml
[memory]
# Coexistence policy: "max_performance" (default on Android/iOS: claims reclaimable bg-app ceiling),
# "balanced" (default on Desktop/macOS: leaves 85% of active Chrome/IDE anonymous RAM untouched),
# or "coexist" (strictly bounds to instantaneous free/cache RAM + 50% SlotPool yield on window unfocus).
mode = "balanced"
# Optional hard cap on total RAM (trunk + SlotPool + Tier-2 RssFile + KV + staging) used by ferrisLM.
max_total_bytes = "12 GiB"
# Host RAM kept free for the OS and peer apps (subtracted from ReclaimableCeiling, never double-subtracted from MemAvailable).
host_reserve_bytes = "3 GiB"
# Hard cap for GPU-resident expert bundles. Absent = derived from EffectiveUsablePool(mode).
expert_cache_max_bytes = "6 GiB"
# Fraction of the *measured* usable pool to give experts when no absolute cap is set. Default 0.75.
expert_cache_fraction = 0.75
# Cap for paged KV + recurrent state across all sessions. Absent = derived.
kv_cache_max_bytes = "2 GiB"
# IO staging ring for expert uploads. Default: derived from measured storage bandwidth x prefetch depth.
io_staging_bytes = "256 MiB"
# Automatically shrink SlotPool by 50% within 2s when the desktop window loses focus in "coexist" mode.
yield_on_unfocus = true
```

Typed as `MemoryConfig` in `flm-config` (byte fields are `ByteSize`, fraction is a `UnitFraction` newtype that
rejects values outside `(0, 1]`). Absent fields mean _derive_; a present field that exceeds the measured device
capacity is a `ConfigError::MemoryBudgetExceedsDevice { field, requested, available }` — never a silent clamp
(AGENTS.md rule 8). Env overrides are removed once the config field exists (no second source of truth).

### 1.2 `MemoryBudget` is produced by `plan()` and nothing else

```rust
/// Bytes the engine may hold, by purpose. Produced once by `flm_common::policy::plan`, re-derived on pressure.
pub struct MemoryBudget {
    pub expert_cache: ByteBudget,   // slots x BUNDLE_BYTES <= this
    pub kv_cache:     ByteBudget,   // pages x PAGE_BYTES + recurrent_state <= this
    pub io_staging:   ByteBudget,
    pub source:       BudgetSource, // Derived { profile_hash } | Configured { field } | PressureShrunk { from, level }
}
```

- `MemoryProfile` gains `device_local_budget_bytes` (from `VK_EXT_memory_budget`, or the WebGPU arena
  permission per `gpu_and_streaming.md` §21) next to the host-side `available_budget_bytes`, plus
  `architecture` already present.
- **Unified Piecewise Regime Selection & Architecture-Aware Auto-Sizing Law (Zero Manual Slots Tuning)**:
  Let $\text{EffectivePool}(\text{mode})$ be derived from `ReclaimableMemoryBreakdown` (§1.7.5: $\text{ReclaimableCeiling} - \text{HostReserve}$ in `MaxPerformance` on Android/iOS so dormant cached apps are reclaimed on demand without double-subtracting `HostReserve` from `MemAvailable`; $\max(\text{InstantAvailable},\; \text{MemTotal} - \text{WiredKernel} - 0.85 \cdot \text{ActivePeerAnon} - \text{HostReserve})$ in `BalancedAuto` on Desktop/macOS so active Chrome/IDE sessions never swap-thrash; or $\text{InstantAvailable}$ in `CoexistFriendly`, all clamped by `max_total_bytes`), and let $\text{Headroom} = \text{EffectivePool}(\text{mode}) - \text{NonExpertResident} - \text{IoStaging}$.
  - **Regime R (`Class R`: $\text{TotalRoutedExpertBytes} + \text{KvFloor} \le \text{Headroom}$)**: All routed experts are pinned in device memory (`slots = total_experts`, `2,944` on `edge0-8b` = `3.64 GiB`); `miss_mask` is invariant `0`, residency resolve overhead collapses to `0.00 ms` (`100 %` cache hit rate), and speculative prerouting is bypassed. Every layer binds its own per-layer GPU storage buffer (`ExpertResidency::Static`) so multi-gigabyte models are never artificially clamped to `StreamedMoe` by a single-buffer `max_storage_buffer_range` (`2 GiB`) limit.
  - **Regime S on Unified Memory (`MemoryArchitecture::Unified` — Reconciled `UmaAllocationAccounting` Law, [`docs/android.md`](../android.md) §1.3.5 & `Track L103.C`)**:
    Because CPU `RssFile` (`mmap`) and GPU `SlotPool` share the same physical DRAM, `policy::plan` branches on `UmaAllocationAccounting` (probed once at init via `probe_vulkan_anon_billing`):
    1. **`GraphicsOrDmaBuf` (`0%` `AnonSwap`: Apple Silicon UMA, Android Mali `/dev/dma_heap/system`, Adreno `kgsl`, Linux APU)**:
       $$\text{SlotPoolBudget}_{\text{Unified}} = (\text{HostAvailable} - \text{HostReserve} - \text{NonExpertResident}) \times \frac{4}{5} \quad (80\%\text{ of headroom, } 0\%\text{ Tier-2 } \text{RssFile})$$
       100% of the expert cache budget goes directly into **Tier-1 zero-copy GPU `SlotPool`** (`warm_on_start = false`, `O_DIRECT`/`F_NOCACHE` or immediate `madvise(DontNeed)` after upload), with **entropy-weighted layer partitions** (`1.35×` slots for unpredicted layers `1..7`, `0.85×` for `8..23`, [`docs/prerouter.md`](../prerouter.md) §3.2).
    2. **`BilledToRssAnon` (Android 17 ICDs like Tensor G5 PowerVR `vulkan.powervr.so` where `SlotPool` counts toward `MemoryLimiter:AnonSwap`)**:
       - Tier-1 `SlotPool` (non-disk-backed `AnonSwap`) is strictly bounded by $\min(\frac{3}{4} \text{Headroom},\; 0.80 \times (\text{memNotVisible} - \text{BaseAnon}))$ so backgrounding (`TRIM_MEMORY_UI_HIDDEN`) never triggers an OS kill.
       - Remaining physical DRAM (`Headroom - SlotPoolBudget`) is assigned to an **inclusive-disjoint Tier-2 Disk-Backed `RssFile` Bundle Cache** (`0%` `AnonSwap`) over the 16 KiB-aligned `EXPERT_BUNDLE_PACKED` checkpoint (`madvise(MADV_DONTNEED)` on Tier-1 promotion; `madvise(MADV_WILLNEED)` on Tier-1 eviction).
    3. **`XnuPhysFootprint` (iOS / iPadOS / macOS Metal where XNU Jetsam enforces `task_vm_info_data_t::phys_footprint`)**:
       - XNU bills both shared-memory mode buffers (non-volatile purgeable state) and dirty/wired VM pages to `phys_footprint`, while clean `mmap(..., MAP_PRIVATE)` file pages (`RssFile`) bill `0 B` to `phys_footprint`.
       - `policy::plan` queries `task_info(TASK_VM_INFO)` (`phys_footprint` + `os_proc_available_memory()`), caps active Tier-1 `SlotPool` sub-heaps to `0.78 × os_proc_available_memory()`, marks evicted/shrunk `SlotPool` sub-heaps `MTLPurgeableStateVolatile` (so XNU reclaims them before Jetsam kills the process), and backs the disjoint Tier-2 cache with clean `MAP_PRIVATE` file pages.
  - **Regime S on Discrete Memory (`MemoryArchitecture::Discrete`: PCIe GPUs where VRAM and Host DDR5 are physically disjoint)**:
    $$\text{SlotPoolBudget}_{\text{Discrete}} = \min\left(\text{DeviceLocalVRAM} - \text{NonExpertResident},\ (\text{HostAvailable} - \text{HostReserve} - \text{NonExpertResident}) \times \frac{2}{5}\right)$$
    Tier-1 `SlotPool` fills device-local VRAM while `warm_disjoint_page_cache` (`warm_on_start = true`) populates Tier-2 Host `RssFile` with disjoint experts within `HostAvailable - HostReserve - NonExpertResident`. In all Regime S sub-modes, slot capacity is bounded below by the model-wide topology floor $S_{\text{floor}} = \text{active\_experts\_per\_token}() \times 2$ (`368` slots on `edge0-8b`, `640` slots on `edge0-35b`).
  - On macOS / Darwin UMA, `HostAvailable` is defined as `(free_count + speculative_count + inactive_count + purgeable_count + external_page_count) * page_size`, ensuring clean file-backed `mmap` pages are recognized as reclaimable rather than starving the pool budget.
  - **Cross-Token Batched Prerouter Invariant (`BatchedPrerouter`)**: When `is_streaming_active() && model.has_prerouter()`, token finalization reads the 8 KiB post-norm hidden state (`gpu.h_buf`) into `model_state.last_hidden`, `remap_routing_slice` rolls `(prev_topk, prev_prev_topk)` without allocation so each layer preserves distinct step-$t$ (`cur_topk`) and step-$(t-1)$ (`prev_topk`) one-hot vectors, and `stage_all_prerouter` evaluates all owner heads in a single stacked pass without single-head `PrerouterWeights` graph overrides.
- `ExecutionPlan::derive` is the single authoritative planner: it derives `slots` and `SlotSizingDecision::HonourRequested` dynamically; the engine init path honours this decision without destructive local down-scaling.

### 1.3 The pressure loop

```mermaid
flowchart LR
  OS["OS signal (onTrimMemory · memorystatus · cgroup PSI · meminfo poll)"] --> MP["MemoryPressureMonitor (existing)"]
  MP -->|"MemoryPressure::{Moderate,Critical}"| RP["plan(profile_with_pressure) -> ExecutionPolicy'"]
  RP -->|"slots' < slots"| RM["ResidencyManager::shrink_to(slots')"]
  RP -->|"pages' < pages"| KV["PagedKv::evict_cold_sessions(pages')"]
  MP -->|"Normal for >= PRESSURE_RECOVERY_MS"| RP2["plan(profile) -> restore"]
```

`shrink_to` is the _only_ mutation; the counter halving in `memory_pressure.rs` is deleted. Shrinking never
changes logits (§2.11.1 rule 2) — it changes how many experts stay resident, so the next token is slower, not
different. Acceptance: `cargo test -p flm-engine --test test_pressure_shrinks_residency` injects `Critical`,
asserts `SlotPool::admitted()` drops to the planned value within one decode step and the greedy token sequence
is unchanged versus the unpressured run.

### 1.4 Per-device outcome (worked examples, all derived — no per-device branch)

| Device (measured)                       | usable pool | experts (0.75) | KV       | staging | Notes                                     |
| --------------------------------------- | ----------- | -------------- | -------- | ------- | ----------------------------------------- |
| 8 GiB phone, unified, reserve 1.5 GiB   | ~5.2 GiB    | ~3.9 GiB       | ~1 GiB   | 128 MiB | small models only; larger → typed refusal |
| 12 GiB phone, unified, reserve 2.25 GiB | ~8.4 GiB    | ~6.3 GiB       | ~1.6 GiB | 256 MiB | 8B-class MoE streams                      |
| 16 GiB phone, unified, reserve 3 GiB    | ~11.6 GiB   | ~8.7 GiB       | ~2.2 GiB | 256 MiB | most experts resident                     |
| 64 GiB Mac, unified                     | ~48 GiB     | all experts    | 8 GiB    | 512 MiB | `Resident` residency, same code path      |
| Discrete 24 GiB GPU + 64 GiB host       | 24 GiB dev  | 18 GiB         | 4.5 GiB  | 1 GiB   | staging in host RAM                       |

The numbers are illustrations of the formula, not constants; the table-driven test in `flm-common` asserts the
formula on synthetic profiles.

### 1.5 Multi-platform hardware & OS execution matrix

Every target platform runs the same Rust crate graph (`gpu-compute`, `flm-ops`, `flm-stream`, `flm-engine`, `flm-runtime`, `flm-agent`, `flm-chat`), selecting its optimal data-plane and compute-plane primitives at startup via `DeviceProfile` and `HostCapabilities`:

| Platform / Target                                               | Memory & Storage Data Plane (`flm-stream`)                                                                                                                                                                                                                                                                     | Compute & Coprocessor Plane (`gpu-compute` + `flm-ops` + `graph-device`)                                                                                                                                                                                                                                            | OS Lifecycle, Pressure & Sandbox (`flm-common` + `flm-agent`)                                                                                                                                                                    |
| --------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **macOS (`aarch64` Apple Silicon UMA)**                         | `MemoryPolicy::UnifiedDeviceLocal` (`HOST_VISIBLE \| HOST_CACHED \| DEVICE_LOCAL`); `fcntl(fd, F_NOCACHE, 1)` Direct I/O directly into persistently mapped UMA `SlotPool` pages (`0` staging copy, `0` page-cache eviction)                                                                                    | MoltenVK + Seam B `VK_EXT_metal_objects` native Metal `simdgroup_matrix` (`simdgroup_multiply_accumulate`) for `qmm` prefill (`M > 1`); Seam C `graph-device` (`AsyncQueueGraph` / `InlineGraph` active; Core ML ANE provider planned); descriptor bindings capped at $\le 8$ per pipeline                          | `sysctl hw.memsize` + `os_proc_available_memory()`; `VkPipelineCache` persisted on disk (`< 50 ms` warm start); Seatbelt / `FsSandbox` capability enforcement                                                                    |
| **iOS / iPadOS (`aarch64` A16–A18 Pro / M-series)**             | `UnifiedDeviceLocal` (`HOST_VISIBLE \| HOST_CACHED \| DEVICE_LOCAL` zero-copy UMA) + `F_NOCACHE` Direct I/O; `host_reserve_bytes` enforces the iOS `jetsam` per-process footprint ceiling (`3.0–5.5 GiB`)                                                                                                      | `WgpuDevice` (Metal primary, `L111.A.2`; MoltenVK fallback); `wgpu::Buffer::as_hal::<wgpu::hal::api::Metal>` purge hinting (`MTLPurgeableStateVolatile`) is **not wired** yet — tracked by `L103.C.1`; `L103.F.1a` timeline sub-bundles & `L110.G.1` push descriptors are Vulkan-only (Linux/Android/Windows/macOS) | `UIApplication.didReceiveMemoryWarningNotification` wired directly to `ResidencyManager::shrink_to()` (§1.3); `BGTaskScheduler` runs in `RamBudgetClass::BackgroundService` (`\le 64\text{ MiB}` RSS, zero model weights mapped) |
| **Android (`aarch64` Adreno / Mali / Immortalis / Xclipse)**    | 16 KiB ELF page alignment (`-z max-page-size=16384`); `O_DIRECT` into `UnifiedDeviceLocal` (`HOST_VISIBLE \| HOST_CACHED \| DEVICE_LOCAL`); `ReadbackRing<N>` strictly requires `HOST_CACHED` (`VK-5`) to avoid uncached write-combining stalls                                                                | Dynamic `subgroupSize` (`16`/`32`/`64`/`128` via `VK_EXT_subgroup_size_control`) with shared-memory reduction when `subgroupSize < 32`; dual-queue (`Compute` + `Transfer`) overlap (`VK-12`); Seam C `graph-device` (`AsyncQueueGraph` active; LiteRT Hexagon / Tensor TPU / NeuroPilot provider planned)          | `ComponentCallbacks2.onTrimMemory` wired to `ResidencyManager::shrink_to()`; `WorkManager` / `AlarmManager` headless jobs run in `RamBudgetClass::BackgroundService` (`0` weights mapped)                                        |
| **Linux (`x86_64` / `aarch64` Discrete & APU UMA)**             | `O_DIRECT` + `io_uring` into page-aligned pinned `Upload` ring (`VK_EXT_external_memory_host`) $\to$ dedicated Vulkan `Transfer` queue (`VK-12`) DMA into `DEVICE_LOCAL` `SlotPool` (or zero-copy `UnifiedDeviceLocal` on AMD Strix Halo / ARM UMA); `VK_EXT_memory_budget` tracks `device_local_budget_bytes` | `VK_KHR_cooperative_matrix` (`f16`/`int8` tensor cores) for `qmm` prefill + subgroup size `32`/`64` shuffle reductions; `AVX-512` / `AVX2` / `NEON` in `flm-simd`                                                                                                                                                   | `/proc/meminfo` `MemAvailable` + cgroup v2 `memory.max`/`memory.current` polling; kernel `landlock` (`SYS_landlock_restrict_self`) + `PR_SET_NO_NEW_PRIVS` in `Command::pre_exec`                                                |
| **Windows (`x86_64` / `aarch64` Discrete & Copilot+ UMA)**      | `FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED` IOCP reads into pinned `Upload` ring + dedicated Vulkan `Transfer` queue DMA; DXGI-backed `VK_EXT_memory_budget` prevents WDDM silent paging of `SlotPool` to system RAM                                                                                      | `VK_KHR_cooperative_matrix` on RTX / RDNA / Arc + `AVX-512` / `AVX2` / `NEON` in `flm-simd`; Tier-2 `AsyncQueueGraph` prerouter overlap on second Vulkan queue                                                                                                                                                      | `HostCapabilities` + DXGI local budget notifications wired to `ResidencyManager::shrink_to()`; JobObject process-group lifecycle teardown                                                                                        |
| **Web (`wasm32-unknown-unknown` Browser WebGPU + OPFS Worker)** | Zero-Wasm-Heap Direct-to-VRAM Data Plane (`web_engine.md` §3.4, §8): `OPFS FileSystemSyncAccessHandle.read()` (`u64` offsets) $\to$ reusable JS `Uint8Array` $\to$ `queue.writeBuffer` into `MultiChunkSlotPool` (`\le 128\text{ MiB}` per `GPUBuffer` chunk), keeping Wasm linear memory `< 128 MiB`          | `DeviceResidencyLut` (§2.1) resolves MoE slots on-GPU (`0` per-layer `mapAsync` round-trips when `miss_mask == 0`, collapsing `24` `mapAsync`/token to `1` `mapAsync`/token); active-chunk bitmask filtering (`u64` `chunk_mask`) on `MultiChunkSlotPool`                                                           | `BroadcastChannel` + `Web Locks API` (`LeaderHub`) shares one WebGPU Worker across tabs; `navigator.storage.persist()` + `HostCallbackConversationStore` (`OPFS`/`IndexedDB`)                                                    |

**Host-side parity status (verified 2026-09-23).** The compute-plane column is live on every row: WGSL templates lower through naga to SPIR-V on `ash`, and through `wgpu` to Metal or Vulkan (Windows forces `Backends::VULKAN` in `crates/gpu-compute/src/wgpu/device/mod.rs`). The data-plane and lifecycle columns are not uniformly implemented. The **Windows** row is design-only: `crates/flm-stream/src/direct_io/mod.rs` has `O_DIRECT` (Linux/Android) and `F_NOCACHE` (Apple) branches and no `FILE_FLAG_NO_BUFFERING` branch, `crates/flm-safetensors/src/advise.rs` returns `Ok(())` without advising on non-unix targets, and no Windows pressure source feeds `ResidencyManager::shrink_to()`; this is tracked as `L111.A.3`, and until it lands the Windows plan keeps `tier2_rss_file_budget = 0` because no advice call exists to keep the two tiers disjoint. The **iOS** compute-plane cell is reconciled under `L111.A.2` (`NATIVE_BACKEND_ORDER_TABLE` in `crates/flm-ffi/src/mount/mod.rs` orders iOS as `[Wgpu, Vulkan]` — `WgpuDevice` Metal primary, MoltenVK fallback, while all other native targets use `[Vulkan, Wgpu]`; `L103.F.1a` timeline-gated sub-bundles and `L110.G.1` push descriptors are Vulkan-only on Linux / Android / Windows / macOS).

### 1.6 Elastic `2 MiB` Superpage `PagedArena` (`SlotPool` + `PagedKvCache` Unification)

Static byte splits (`75 %` `expert_cache` / `20 %` `kv_cache`) under-utilize memory in both directions: during short-context turns ($L \le 1,024$), up to `2.2 GiB` of the `kv_cache` reservation sits idle instead of holding expert slots; during 32k–64k long-context or multi-subagent turns, `kv_cache` runs out of pages while `SlotPool` holds hundreds of unpinned LRU slots.

Both pools are unified over a single pre-allocated `PagedArena` of **`2 MiB` (`2,097,152 B`) Superpages** (`64` exact superpages per `128 MiB` WebGPU / mobile Vulkan `maxStorageBufferRange` chunk, and `512` exact `4,096 B` `O_DIRECT` sectors per superpage):

1. **Co-Resident Dual Packing (`98.44 %` sector efficiency)**:
   - One `edge0-8b` expert bundle is `BUNDLE_BYTES = 1,327,104 B` (`324` × `4,096 B` sectors = `81` × `16 KiB` pages).
   - One 64-token `bf16` MLA latent KV page (`64 × 576 × 2 B`) is `73,728 B` (`18` × `4,096 B` sectors).
   - Every `2 MiB` superpage natively packs **1 Physically Contiguous Expert Bundle (`1,327,104 B`) at offset `0`** + **10 MLA 64-token `bf16` KV pages (`737,280 B`) at offset `1,327,104 B`** + a `32,768 B` (`8`-sector) metadata/guard trailer (`1,327,104 + 737,280 + 32,768 = 2,097,152 B`).
   - Consequence: even when `100 %` of superpages are assigned to `SlotPool`, the co-resident KV sub-slabs provide **`10 × N_slots` MLA KV pages (`106.6` tokens of 6-layer `bf16` MLA context per expert slot)**—`27,306` tokens at `256` slots (`T0/T1`) and `314,026` tokens at `2,944` slots (`Class R`)—with **zero separate KV buffer allocation**.
2. **Physically Contiguous Expert Slab Invariant (No 81-Way Scatter-Gather DMA)**:
   - UFS 3.1 / UFS 4.0 flash controllers reach peak sequential bandwidth only for transfers $\ge 64\text{ KiB}$, and both Linux/Android `pread` (`O_DIRECT`) and WebGPU `queue.writeBuffer` / `copyBufferToBuffer` incur severe command-submission overhead if an expert bundle is fragmented across 81 non-contiguous `16 KiB` pages (`iovec[81]` or 81 GPU copy commands).
   - Therefore, **every `SlotPool` expert slot MUST remain physically contiguous** in device memory at its full `BUNDLE_BYTES` (`81 × 16 KiB = 1,327,104 B` at `[superpage_base + 0 .. superpage_base + 1,327,104)`) or `LSB_DELTA_BYTES` (`36 × 16 KiB = 589,824 B`) stride. Only the KV sub-pages (`73,728 B` / `16 KiB` blocks) use non-contiguous `BlockTable` indexing; expert slot uploads always execute as **1 contiguous `pread` + 1 contiguous GPU copy** (or 2 sub-bundle slices `884 KiB` + `442 KiB` when two-stage `UploadTimelineGate` `L103.F.1` is active).
3. **Elastic Zero-Allocation Superpage Donation (`donate_superpage` / `reclaim_superpage`)**:
   - When active sessions or subagent forks exceed the co-resident KV sub-slabs, `PagedKvCache` requests whole `2 MiB` superpages from the tail of `ResidencyManager`'s unpinned expert LRU (`ResidencyManager::shrink_by_superpages(k)`).
   - Each donated `1,327,104 B` contiguous expert region is formatted in-place into **18 additional 64-token `bf16` MLA KV pages** (yielding **28 MLA KV pages = `1,792` layer-tokens per `2 MiB` superpage**) or **1 KDA recurrent layer slab (`1.09 MiB`) + 3 MLA KV pages**, executing **zero `vkAllocateMemory` or `wgpu::Device::create_buffer` calls** at runtime.
   - When conversations compact or subagents terminate, `PagedKvCache` returns the complete `2 MiB` superpage to `ResidencyManager::reclaim_superpage()`, immediately restoring a physically contiguous `1,327,104 B` expert slot.
4. **Single-Pool Non-Duplication Rule (`L80.C.3`)**:
   - There is strictly **one** production `SlotPool` implementation per backend (`VulkanSlotPool` / `MultiChunkSlotPool`). Standalone parallel pool types (`ElasticSlotPool`, `SuperpageArena`, `ElasticEngineKvCache`) are forbidden (`L80.C.3`); elastic contraction and expansion execute directly through `ResidencyManager::shrink_to(slots')` (§1.3, §1.7.4) on the single canonical pool.

### 1.7 Concurrent Multi-Session & Agentic MoE Dynamics

Running autonomous multi-turn agents and multiple concurrent chat sessions on resource-constrained edge devices requires strict coordination across three shared subsystems: the GPU `SlotPool`, the `PagedKv` cache, and the execution scheduler.

#### 1.7.1 The Agentic Tool-Gap Lifecycle (`ToolGapTracker`)

In agentic workflows, inference alternates between autoregressive reasoning and external tool execution (e.g., shell commands, file I/O, MCP server RPCs, web browsing). A tool execution often takes 500 ms to several seconds:

1. **Zero-Waste Compute Yield:** When an agent emits a tool call, `flm-runtime` enters a tool gap via `ToolGapTracker::record_yield(session_id, expected_idle)`. The session releases its GPU execution lease and unpins all resident MoE slots.
2. **Bandwidth Reallocation:** Concurrent user chats and background subagents immediately utilize 100 % of GPU compute and streaming bandwidth while the tool executes off-engine.
3. **Prefix & Anchor Preservation:** When tool execution completes, the agent resumes without re-evaluating historical context. `RadixPrefixCache` and `AnchorSnapshot` match the immutable system prompt, tool definitions, and prior turns; the engine prefills _only_ the new tool output delta.

#### 1.7.2 Chunked Prefill Interleaving (Decode Latency Protection)

A monolithic prefill of a multi-kilobyte agent prompt (e.g., 2,048 tokens of retrieved context or file diffs) can block the GPU for 1.5–3.0 seconds on mobile/UMA silicon, stalling interactive decode streams:

1. **Bounded Slices ($M = 128..256$ tokens):** Large prompts are broken into bounded chunks evaluated via `CsrExpertBuckets`.
2. **Scheduler Yielding:** Between successive prefill chunks, the runtime worker thread yields to the round-robin decode queue (`process_round_robin_queue`), emitting tokens for all active decoding streams before resuming the next prefill chunk.
3. **MoE Working Set Separation:** In Regime R, prefill and decode share all resident experts with zero eviction. In Regime S, CSR-bucketed prefill avoids evicting the active decode working set by prioritizing cold slots and preserving decode hit frequencies.

#### 1.7.3 Cross-Session Slot Pool Coherence & Swarm Hit Sharing

When multiple subagents or chats execute on the same engine:

1. **Engine-Wide Singleton Residency & I/O Plane (`Arc<dyn SlotPool>` + `Arc<RwLock<ResidencyManager>>` + `Arc<IoPool>`):**
   - The physical GPU buffer (`SlotPool`), the slot table/pin state machine (`ResidencyManager`), and the background DMA worker pool (`IoPool`) are all **engine-wide singletons** owned by `Engine` and shared by reference across every `SessionState` (`L80.D.9`).
   - Cloning `ResidencyManager` by value per session or spawning a secondary lazy `IoPool::new` inside `ensure_streaming_resources` is strictly forbidden: independent per-session `ResidencyManager` copies cannot see another session's `pinned_keys` or `slot_occupants` and will allocate and DMA-overwrite slots currently pinned by a concurrent session.
   - Each session records active layer pins in a session-scoped pin set (`pin_for_session(session_id, layer_idx, expert_id)`) inside the shared `ResidencyManager`; slot eviction only evicts slots whose aggregate session pin count is `0`.
   - `TicketSlab` ticket IDs draw from a single engine-global monotonic `AtomicU64` counter (`next_ticket_id`), and `IoPool::wait_tickets` treats a slot tag mismatch as `Error::TicketEvicted` rather than a silent completion.
2. **Swarm Hit Sharing:** Subagents operating in similar domains (e.g., code editing, analysis) naturally activate overlapping expert sets. A globally coherent slot pool allows Subagent B to achieve instant GPU cache hits on experts loaded by Subagent A, eliminating redundant flash reads.
3. **Residency Affinity Scheduling (`Scheduling::ResidencyAffinity`):** `ResidencyGate` computes the Jaccard similarity of expert signatures across candidate sessions. Sessions with high expert overlap ($\ge \text{min\_jaccard}$) are scheduled concurrently; disjoint sessions are interleaved in time-sliced quanta ($Q = 8..16$ tokens) to prevent expert thrashing.

#### 1.7.4 Dynamic KV Cache vs Slot Pool Memory Elasticity

As $N$ concurrent sessions scale and context lengths grow beyond the $10 \times N_{\text{slots}}$ co-resident MLA KV sub-slabs packed inside the `2 MiB` superpage arena (§1.6):
$$\text{DonatedSuperpages} = \left\lceil \frac{\max\left(0,\; \sum_{i=1}^N \text{PagedKv}(\text{Session}_i) - 10 \times N_{\text{slots}} \times 73{,}728\text{ B}\right)}{2{,}097{,}152\text{ B}} \right\rceil$$

- As excess `PagedKv` demand grows, `SlotPool` dynamically donates unpinned tail LRU superpages (`ResidencyManager::shrink_to(N_slots - DonatedSuperpages)`) down to $S_{\text{floor}} = \text{active\_experts\_per\_token}() \times 2$ (`368` slots on `edge0-8b`).
- Under `Critical` memory pressure, `PagedKv::evict_cold_sessions()` spills inactive session KV pages and KDA states to disk before slot capacity is ever compromised below $S_{\text{floor}}$.

#### 1.7.5 Reclaimable-Ceiling RAM Budgeting & Coexistence Modes (`L115.E.1`, `L115.E.2`)

Relying solely on instantaneous `/proc/meminfo` `MemAvailable` (`available_budget_bytes`) and subtracting `host_reserve_bytes` (`3/16 * MemTotal`) from `MemAvailable` in `crates/flm-common/src/memory_budget/mod.rs` fails in both directions:

1. **Android / Mobile Under-Utilization (`Double-Reserve + Dormant App Caching`)**: Android keeps `6–8 GiB` of `oom_score_adj >= 700` background apps cached in RAM until a foreground app (`oom_score_adj = 0`) faults pages, and `MemAvailable` already subtracts kernel `watermark_low`. Subtracting `host_reserve_bytes` (`3.0 GiB` on `16 GiB`) from `MemAvailable` (`4.5 GiB`) leaves only `1.5 GiB` (`~9%` of RAM) instead of the `~11.5 GiB` that `lmkd` will yield by evicting cached background apps on demand.
2. **macOS / Desktop Over-Allocation Against Active Peer Apps (`Chrome` / `IDE`)**: `MTLDevice.recommendedMaxWorkingSetSize` (`75% * MemTotal`) is a static hardware constant that ignores whether a `14 GiB` Chrome session (`Active(anon) + Compressor`) is running concurrently.

`SysMemInfo` (`crates/flm-common/src/sys_mem.rs`) therefore decomposes physical memory into `ReclaimableMemoryBreakdown` (`total_bytes`, `instant_available_bytes`, `wired_kernel_bytes`, `active_peer_anon_bytes`, and `reclaimable_ceiling_bytes = total_bytes - wired_kernel_bytes - min_os_floor_bytes`), and `MemoryConfig` (`crates/flm-config/src/memory.rs`) exposes `MemoryCoexistenceMode`:

- **`MaxPerformance` (Default on Android/iOS foreground & CLI `--memory-mode max`)**: $\text{UsablePool} = \min(\text{MaxTotalCap},\; \text{ReclaimableCeiling} - \text{host\_reserve\_bytes})$, claiming all reclaimable background-app and page-cache RAM while governed by the sub-`15 µs` `LinuxPsi` `/proc/pressure/memory` fast-path (`L110.H.1`).
- **`BalancedAuto` (Default on macOS / Linux / Windows Desktop)**: $\text{UsablePool} = \min\big(\text{MaxTotalCap},\; \max(\text{InstantAvailable},\; \text{MemTotal} - \text{WiredKernel} - 0.85 \times \text{ActivePeerAnon} - \text{host\_reserve\_bytes})\big)$, reclaiming `100%` of inactive/purgeable file cache while leaving active Chrome/IDE anonymous working sets in RAM.
- **`CoexistFriendly` (`--memory-mode coexist`)**: $\text{UsablePool} = \min(\text{MaxTotalCap},\; \text{InstantAvailable})$, plus automatic `50%` `SlotPool` focus-yield within `2 s` when `ferrisLM` is unfocused on Desktop.

### 1.8 Sizing bypasses that survive, and the one rule that closes them

> **Rule (normative).** Exactly one value of each sizing quantity may exist at runtime, and it must be a field of
> the `MemoryBudget` produced by `flm_common::policy::plan` (§1.2). A `*::default()` reached at a production mount
> is a second source of truth, not a fallback, and is therefore a defect.

Four bypasses are live at 2026-09-21. Each has a decision, not an open question.

1. **`prefill_chunk` is derived and then ignored.** `MemoryBudget.prefill_chunk` exists
   (`crates/flm-common/src/memory_budget/mod.rs:173`, default `DEFAULT_PREFILL_CHUNK = 2048` at `memory_budget.rs:157`)
   and `PrefillChunkSize::from_budget` exists (`crates/flm-engine/src/prefill/mod.rs:34-36`), but `from_budget` has
   **zero callers**: `Engine` initialises `prefill_chunk_size: PrefillChunkSize::DEFAULT`
   (`crates/flm-engine/src/lib.rs:314`) and every production prefill entry point passes that field through
   (`lib.rs:819,874,983,1119`; `crates/flm-runtime/src/worker/decode/mod.rs:79`).
   **Decision:** `Engine` constructs the field with `PrefillChunkSize::from_budget(&plan.budget)`;
   `PrefillChunkSize::DEFAULT` survives only as the fixture default for tests and benches.
   **Rationale from the tree, not from a guess.** `Model::forward_layers_only` allocates five
   `[M, hidden_size]` f32 scratch bands per chunk (`h`, `h_norm`, `h_attn`, `m_in`, `h_mlp`;
   `crates/flm-model/src/model/forward.rs`) and `MoeBlock::forward_batch` allocates a
   `[M, top_k, hidden_size]` f32 slot-output band (`crates/flm-model/src/modules/moe/mod.rs:869`). At
   `hidden_size = 1536` and `top_k = 8` (`crates/flm-model/src/constants.rs:7,34`) a `2048`-token chunk is
   `5 × 2048 × 1536 × 4 B = 60.0 MiB` plus `2048 × 8 × 1536 × 4 B = 96.0 MiB` — **156 MiB of host scratch**,
   before any KV. On the 8 GiB row of §1.4 (reserve 1.5 GiB) that is a real, unbudgeted allocation, and it is
   exactly the quantity §1.2 exists to own.
2. **`SlotPool` constructors hardcode the edge0-8b bundle size.** `crates/flm-stream/src/slots.rs:167,179,345`
   each pass `store::BUNDLE_BYTES` (`crates/flm-stream/src/store.rs:17`, `1_327_104`) into
   `new_with_slot_size*`. **Decision:** production mounts call the `*_with_slot_size` forms with the value from
   `ModelSpec`; `BUNDLE_BYTES` stays in `store.rs` as the edge0-8b **layout conformance constant** its own tests
   assert, and stops being reachable from `slots.rs`. Rejected: adding a `bundle_bytes` field to
   `StreamOptions` — that is a fifth place a byte count can disagree, and §1.2 already owns byte counts.
3. **`ChunkedPrefillPolicy` is written but never read.** `crates/flm-runtime/src/scheduler.rs:189-240`
   (`prefill_chunk_tokens`, default `512` at `scheduler.rs:199`), re-exported at
   `crates/flm-runtime/src/lib.rs:88`, read only by `crates/flm-runtime/tests/test_multi_tenancy.rs:75,99-100`.
   **Decision: delete the type.** §1.7.2's interleaving contract is about _where the worker yields between
   chunks_, which `worker/` already implements; the chunk _size_ is a memory-budget quantity (item 1).
   **Rejected:** wiring `worker/decode/mod.rs:79` to read `ChunkedPrefillPolicy.prefill_chunk_tokens`. That
   re-creates the two-planner defect §0 row 3 already records, with `512` (`scheduler.rs:199`) and `2048`
   (`memory_budget.rs:157`) as two live, disagreeing defaults.
4. **`Runtime::from_engine` degrades silently.** `crates/flm-runtime/src/runtime.rs:144-153` matches
   `engine.derive_execution_plan(&shape)` and, on `Err`, emits `tracing::warn!` and continues with
   `RuntimeOptions::default()`. A `warn!` is not a failure: the runtime then runs with slot and queue sizes no
   planner produced. **Decision:** propagate the error (`RuntimeError`), matching
   `ConfigError::MemoryBudgetExceedsDevice` (§1.1) — a device the planner cannot describe is a device the engine
   must refuse, loudly, at construction.

**Acceptance (all cheap — one `rg` each):**

| Clause                                                                 | Must be                                                      |
| ---------------------------------------------------------------------- | ------------------------------------------------------------ |
| `rg -n 'PrefillChunkSize::DEFAULT' crates/*/src -g '*.rs'`             | only `crates/flm-engine/src/prefill/mod.rs` (the definition) |
| `rg -n 'from_budget' crates/flm-engine/src/lib.rs`                     | non-empty                                                    |
| `rg -n 'BUNDLE_BYTES' crates/flm-stream/src/slots.rs`                  | empty                                                        |
| `rg -n 'ChunkedPrefillPolicy' crates/ -g '*.rs'`                       | empty                                                        |
| `rg -n 'RuntimeOptions::default\(\)' crates/flm-runtime/src -g '*.rs'` | empty                                                        |

---

## 2. Decode hot path

### 2.1 Two-tier MoE routing: `DeviceResidencyLut` + `ReadbackRing<N>`

Today every MoE layer ends with `cmd.wait()` → allocate staging → copy → `Vec<u8>`. The GPU idles for the
whole round trip (`23` times per token on `flm-8b`, `40` times per token on `flm-35b`), and on `wasm32` WebGPU each
per-layer readback requires an asynchronous `GPUBuffer.mapAsync` round-trip through the browser JS event loop even
when 100 % of the selected experts are already resident in `SlotPool`.

The optimal design separates **on-device slot translation** (`DeviceResidencyLut`) from **cold-miss host repair** (`ReadbackRing<N>`):

```rust
/// GPU-resident [NUM_LAYERS * NUM_EXPERTS] u32 page table: (slot_id & 0x7FFF_FFFF) | (is_miss << 31).
/// Updated via 4-byte vkCmdUpdateBuffer / queue.writeBuffer whenever ResidencyManager admits or evicts a slot.
pub struct DeviceResidencyLut {
    pub buffer: Buffer,          // DEVICE_LOCAL (UnifiedDeviceLocal on UMA), 23 * 128 * 4 B = 11.5 KiB
    pub host_shadow: Box<[u32]>,
}

/// N pre-allocated host-visible (HOST_CACHED) staging slices + timeline semaphore values, reused forever.
pub struct ReadbackRing<const N: usize> { slices: [MappedSlice; N], fence_values: [u64; N], head: usize }
impl<const N: usize> ReadbackRing<N> {
    /// Enqueue a copy into slot `head`; returns a ticket. Never allocates.
    pub fn enqueue(&mut self, cmd: &mut CommandRecorder, src: BufferRange) -> ReadbackTicket;
    /// Block only on that ticket's timeline value; returns a borrowed slice into the mapped memory.
    pub fn wait(&self, ticket: ReadbackTicket) -> &[u8];
}
```

1. **On-GPU Slot Resolution (`router_resolve_slots.tmpl.wgsl`)**: Immediately after `moe_router_topk` writes `router.indices[0..top_k]`, a 1-workgroup kernel looks up `entry = residency_lut[layer * num_experts + expert_id]`, writes `router.slots[i] = entry & 0x7FFF_FFFF` (clamping any missing entry to the write-protected zero overflow slot `pool.overflow_slot_id()`, Trap T8), accumulates `router.chunk_mask |= (1u64 << (slot_id / slots_per_chunk))`, and sets bit `i` of a 4-byte `router.miss_mask` (`u32`) if `(entry >> 31) != 0`.
2. **Fast Path (`Class R`, `StreamMode::Replace`, and `Class S` Cache-Hit Steps Where `miss_mask == 0`)**:
   - In **Class R** (`100 %` resident on Desktop, Mac, 16 GiB UMA, or 30-chunk WebGPU), `miss_mask` is invariant `0`: all 24 layers record and execute in **1 command submission per token** with **zero per-layer CPU waits** (`1` final `ReadbackRing` ticket for the sampled token ID on Vulkan, and **1 single `mapAsync` per token** on `wasm32` WebGPU instead of 24).
   - In **Class S (`StreamMode::Verify`)**, `ReadbackRing<N>` copies the 48-byte `{ miss_mask: u32, chunk_mask_lo: u32, chunk_mask_hi: u32, indices: [u32; 8], slots: [u32; 8] }` packet into `HOST_CACHED` mapped memory. When `miss_mask == 0` (the common case when prerouter + LRU hit rate $h \ge 0.94$), the pre-recorded `gather_qmv` over `router.slots` proceeds without re-recording or I/O stalls.
3. **Cold-Miss Repair Path (`miss_mask != 0` in `Class S`)**:
   - Only when `miss_mask != 0` does the CPU iterate the set bits of `miss_mask`, issue `Priority::High` Direct I/O repair into `SlotPool`, patch `DeviceResidencyLut`, and dispatch the repair gather.
4. `sync.rs` `wait()`-per-layer and the `Box`/`Vec` readback are deleted; `is_fast_path` is deleted rather than
   left permanently false.
5. **Prohibition of `is_layer_fully_resident` Host Gating & Direct `router_slots_buf` Consumption**:
   - The decode recorder MUST NEVER gate the fast path on `residency.is_layer_fully_resident(layer_idx)` (`record.rs:236-240`). In `Class S` (where `SlotPool` holds fewer slots than total model experts), no layer has all 128/256 experts simultaneously resident, yet when prerouter + LRU hit rate $h \ge 0.94$, all top-$k$ routed experts for the current token are already resident (`miss_mask == 0`) on the vast majority of layer steps.
   - When `miss_mask == 0`, `gather_qmv` reads slot indices directly from `gpu.router_slots_buf` (already populated on-GPU by `router_resolve_slots.tmpl.wgsl`) with **zero host overwrite of `gpu.router.indices` and zero `IoPool` submissions**. Only when `miss_mask != 0` does the host repair set bits via `Priority::High` DMA overlapped with `record_layer_shared_expert`.
6. Acceptance: `cargo test -p flm-engine --test test_decode_zero_alloc` (same counting-allocator harness as the
   three existing ones) asserts **0 heap allocations** across 32 consecutive `decode_step` calls after warm-up and
   **0 per-layer host waits** when `miss_mask == 0`, and `cargo bench -p flm-engine --bench decode_step` shows GPU
   idle < 5 % per token on the CI GPU.

### 2.2 Locks and maps

- `cmd_primary: Mutex<_>` becomes owned by the single decode task (`&mut`), no lock; the shared readers use
  `ArcSwap<DecodeTelemetry>` like the activity snapshot.
- Residency / prefetch bookkeeping: `HashSet<ExpertId>` → fixed `BitSet<MAX_EXPERTS_PER_LAYER>` per layer,
  `HashMap` → dense `[SlotIndex; N]` indexed by expert id. Sizes come from `ModelSpec`, allocated once at load.
- `moe/mod.rs` stack arrays: `SmallVec<[ExpertId; MAX_ACTIVE_EXPERTS]>` with `MAX_ACTIVE_EXPERTS` validated
  against `ModelSpec.top_k` at load; the silent `vec!` path is removed.

### 2.3 Keeping the GPU busy while disk is slow

Already wired: two-phase repair overlap, lookahead prefetch. Missing:

- `ExecutionPolicy.residency.prefetch_depth` replaces the `8` literal and scales with measured storage
  bandwidth × token latency (§7.0 equation).
- ~~`RuntimeOptions.moe_prefetch_strategy` is either read by `plan()` or deleted~~ — **done 2026-09-22**:
  the field was deleted (`rg -n 'moe_prefetch_strategy' crates/` → 0 hits), so it can no longer be a field
  that changes nothing.
- IO threads: `io_threads = clamp(storage.parallelism, 1, cores/2)` in `plan()`; the `worker_threads(2)`
  literal in `flm-ffi` becomes that value.

### 2.4 Head-Cooperative Split-$K$ Absorbed MLA Decode (`mla_decode_splitk.tmpl.wgsl`)

In `numerics_and_quant.md` §6.9, `mla_decode_absorbed` lifts the 16 query heads into the 576-dim compressed latent space (`q_absorbed[16, 576]`), avoiding the `768 MiB/token` KV expansion. However, dispatching 1 workgroup per query head at $M = 1$ launches only **16 workgroups total**, leaving **80 %–95 % of GPU compute units idle** on desktop/Apple/flagship GPUs AND causing all 16 workgroups to read the shared MQA latent cache `c_t[0..L, 576]` independently (`16×` L2 read amplification when $L$ exceeds cache).

Because all `16` query heads attend to the **exact same single MQA compressed latent `c_t[576]`** (`512` latent + `64` RoPE), `mla_decode_splitk.tmpl.wgsl` transposes the parallelization axis:

1. **All 16 Heads per Workgroup, Partitioned Across Sequence Splits $S$ (`SPLIT_TOKENS = 256` = `4` `BlockTable` pages)**:
   - Dispatch grid: `(S, 1, M)`, where $S = \text{clamp}(\lceil L / 256 \rceil, 1, 64)$.
   - Each workgroup loads `q_absorbed[0..16, 576]` into shared memory once (`36 KiB` in `f32` or `18 KiB` in `bf16`/`f16`), then streams its assigned `256` cached latent vectors `c_t[576]` through `BlockTable`.
   - Every `c_t[576]` vector is read from global VRAM **strictly once** and dotted against all `16` query heads in registers (`16×` arithmetic intensity per byte read, **0× cross-head L2 re-reads**, locking bandwidth to the `1×` `L × 576 × sizeof(KvPrecision)` floor = `27 MiB/token` across 6 layers at `L = 4096` in `bf16`).
2. **Exact Online Log-Sum-Exp Split Reduction (`mla_decode_reduce.tmpl.wgsl`)**:
   - Each split $s \in [0, S)$ writes partial `(m_{s,h}, l_{s,h}, O_{s,h}[512])` into the pre-allocated scratch arena (`64 × 16 × 514 × 4 B = 2.01 MiB` fixed scratch).
   - When $S > 1$, a 16-workgroup reduction kernel combines all $S$ splits using exact online softmax rescaling and immediately fuses the `W_UV[h]` (`[128, 512]`) lowering projection and `g_proj` head-wise sigmoid gate.

### 2.5 Fused Two-Stage LoRA Epilogue & GPU-Autonomous Token-Ring Pipelining

Two remaining decode hot-path overheads—`~600` per-token LoRA sidecar dispatches (`model_architecture.md` §2.6) and the end-of-token `614 KiB` `lm_head` readback + inter-token CPU-to-GPU submission bubble—are eliminated as follows:

1. **Zero-Extra-Barrier Fused LoRA (`lora_down_batch.tmpl.wgsl` + `qmv` Epilogue)**:
   - `edge0-8b` attaches `r = 16, scale = 2.0` LoRA adapters to ~300 attention and layer-0 projections. Executing `lora_A`, `lora_B`, and `add_scaled` separately adds `~600` dispatches and `~600` barriers per token.
   - At load time, all `lora_A` matrices sharing the same layer input `x` (e.g., `q/k/v/f/b/g_proj` in KDA: `6 × [16, 1536]`) are packed into one `[K_proj * 16, in_features]` tensor (`184 KiB` in `f16`). One micro-dispatch (`lora_down_batch.tmpl.wgsl`) computes all `K_proj × 16` low-rank intermediates `z[K_proj, 16]` (`384 B`) in parallel with `rmsnorm`.
   - Inside `qmv.tmpl.wgsl` and `rmsnorm_qmv.tmpl.wgsl` (`//!if ENABLE_LORA_EPILOGUE`), after computing `let base_dot = subgroupAdd(acc);`, lanes `0..15` compute `let lora_dot = subgroupAdd(z[lane_id] * lora_B[row, lane_id]);` and lane 0 writes `out_y[row] = base_dot + params.lora_scale * lora_dot;`. This removes **100 % of `lora_B` and `add_scaled` dispatches and barriers**.
2. **On-GPU `lm_head` Top-$K$ / Gumbel-Max Sampling & 2-Token In-Flight Pipelining (`device_token_state`)**:
   - `lm_head` (`157,184` rows) fuses a per-workgroup local top-4 reduction into a compact scratch buffer (`153 KiB`), followed by a single-workgroup `sample_reduce.tmpl.wgsl` that applies on-GPU repetition penalties, `top_k`/`top_p` filtering, and deterministic Philox/Gumbel-Max sampling (`argmax` when greedy or `step == 0` per Trap T2).
   - `sample_reduce` writes the 4-byte `sampled_token_id: u32` both to `ReadbackRing<N>` (reducing device-to-host readback traffic by **`157,184×`: `614 KiB` $\to$ `4 B`**) AND to a GPU-resident `device_token_state { token_id: u32, pos: u32 }` buffer read directly by `embed_lookup_4bit` and `rope_interleaved`.
   - In **Class R** and **Class S (`miss_mask == 0`)**, the driver pipelines up to `MAX_IN_FLIGHT_TOKENS = 2` token command buffers on the GPU queue without waiting for the CPU to round-trip `token_id`, completely hiding the `1.5–3.0 ms` WebGPU `mapAsync` / OS thread wake-up latency between consecutive tokens.

### 2.6 Who owns `CommandStream`: the decode task, by value

`GpuDecodeState` splits immutable device resources (`Arc<GpuDecodeState>`: `kernels`, `weights`, `TypedBuffer`s, `expert_bundle`, `scratch_regions`) from mutable per-token decode state (`DecodeRecordState` owned by value on the decode task: `cmd_primary`, `sampling_workspace`, `pending_unpin_stack`), while `sampling_options` uses `ArcSwap<SamplingOptions>` and unused `cmd_finish` / `last_sampling_options` are removed.

| Clause                                                                                            | Must be | Cost                       |
| ------------------------------------------------------------------------------------------------- | ------- | -------------------------- |
| `rg -n 'cmd_finish\|acquire_mut\|last_sampling_options' crates/ -g '*.rs'`                        | empty   | cheap                      |
| `rg -n 'std::sync::Mutex' crates/flm-engine/src/state/mod.rs`                                     | empty   | cheap                      |
| `cargo test -p flm-engine --test test_decode_zero_alloc` (§4.1 invariant 1: `force_cpu == false`) | green   | expensive, needs a GPU ICD |

### 2.7 One submission and one fence per token

Rather than recording a redundant `argmax` in `GraphRecorder::record_head` and then resetting `cmd_primary` in `dispatch_gpu_sampling` for a second submission (`repetition_penalty` → `stochastic_sample` → `argmax`), `record_head` receives `SamplingOptions` via `ForwardParams`, uploads `history_tokens_buf` before `advance_record`, and records the exact sampling tail (`record_argmax` for greedy, or `repetition_penalty` → `stochastic_sample` → `argmax` / `ID_SAMPLE_REDUCE` for stochastic) inside the single forward-pass command stream (`1` submission and `1` fence per token in Class R).

| Clause                                                                                                                                                 | Must be | Cost                       |
| ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------- | -------------------------- |
| `rg -n 'fn dispatch_gpu_sampling' crates/ -g '*.rs'` and `rg -n 'submit_async' crates/flm-engine/src/state_machine/finalize.rs`                        | empty   | cheap                      |
| `cargo test -p flm-engine --test test_decode_submission_count`: `DecodeStateMachine::submissions == 1` per token for seeded stochastic & greedy decode | green   | expensive, needs a GPU ICD |

### 2.8 Kernel handles are compiled once, at registry build — never on the record path

Every kernel dispatched in production (`mla_absorb_q`, `mla_decode_splitk`, `mla_decode_reduce`, `lora_down_batch`, `qmv_lora_epilogue`, `sample_reduce`, `qmm_small_m`, `gather_qmm_small_m`) is a field on `KernelRegistry` (`crates/flm-ops/src/registry.rs`) compiled once at registry initialization. Per-layer shader compilation on the record path (`compile_mla_decode_splitk_kernels`) or silent `Err(_compile_err) => None` downgrades are forbidden; selecting between kernels uses static `DeviceCaps` at build time and shape predicates (`MlaAttention::uses_splitk_decode(seq_len)`) at dispatch time.

**Acceptance.**

| Clause                                                                        | Must be                                    | Cost  |
| ----------------------------------------------------------------------------- | ------------------------------------------ | ----- |
| `rg -n 'compile_.*kernel' crates/flm-model/src -g '*.rs'`                     | empty (all compilation lives in `flm-ops`) | cheap |
| `rg -n 'Err\(_compile_err\)' crates/ -g '*.rs'`                               | empty                                      | cheap |
| `rg -n 'record_proj_group\|fn record_lora' crates/ -g '*.rs'`                 | empty                                      | cheap |
| `rg -n 'record_fused_lora_proj_group' crates/flm-model/src/modules -g '*.rs'` | ≥ 4 call sites                             | cheap |
| `rg -n 'record_sample_reduce' crates/flm-engine -g '*.rs'`                    | non-empty                                  | cheap |

---

## 3. Prefill, speculative verification, tokenizer and prefix reuse

### 3.1 Dual-regime multi-token execution (`Regime A`: Small-$M$ Verify vs `Regime B`: CSR Bucketed Prefill)

`prefill/mod.rs` previously ran the single-token decode graph once per prompt token. Because MoE routing behavior changes fundamentally with batch size $M$ (by Coupon Collector $128 \times (1 - (1 - 8/128)^M)$, $M \le 8$ activates $15\text{–}52$ distinct experts whereas $M \ge 64$ activates $126\text{–}128$ of $128$ experts), multi-token execution is split into two specialized regimes sharing `crates/flm-ops/shaders/include/quant4.tmpl.wgsl`:

1. **Regime A — Small-$M$ Register-Tiled Multi-Token Verification (`M in 2..=8`, `qmm_small_m.tmpl.wgsl` & `gather_qmm_small_m.tmpl.wgsl`)**:
   - Used for speculative decoding (`numerics_and_quant.md` §6.10), Multi-Token Prediction (MTP) verification, and short prompt tails.
   - Retains the one-subgroup-per-output-row, lane-contiguous nibble sweep of `qmv_4bit` (avoiding the `50 %–87.5 %` zero-padding waste of `16×16`/`32×32` GEMM tiles at $M \le 8$). Each lane unpacks 8 weight nibbles once into registers and accumulates against `x[0..M, col]` in register arrays (`var acc: array<f32, M>`), reducing all `296.1 MiB` of non-expert weights **once across all $M$ tokens**.
   - For MoE layers, `router_resolve_slots` constructs the deduplicated active expert union $U = \bigcup_{m=0}^{M-1} \text{topk}(m)$ ($|U| \le \min(128, 8M)$) with an 8-bit token participation mask `active_m_mask[u]: u8`. Each unique expert in $U$ is fetched/read from `SlotPool` **once** and applied to all participating tokens in registers, cutting bytes per accepted token by **`2.0–2.4×`**.
2. **Regime B — Large-Chunk Expert-Bucketed CSR Prefill (`M >= 64`, `PREFILL_CHUNK_TOKENS = 512..2048`)**:
   - Iterates **layers outer, chunks inner** (`numerics_and_quant.md` §6.7.8) so streamed expert layers are never re-read across chunks.
   - Within each MoE layer, `moe_router_topk` runs across all $M$ tokens, followed by `sort_by_expert.tmpl.wgsl` (128-bin radix histogram + prefix scan) producing CSR `expert_offsets[129]` and `sorted_token_ids[M * 8]`.
   - In **Class R**, hardware matrix cores (`VK_KHR_cooperative_matrix` / `simdgroup_matrix` / tiled `gather_qmm_4bit`) execute over each expert's contiguous token bucket. In **Class S**, `IoPool` streams the layer's active experts in **1–2 sequential vectorized `O_DIRECT` / OPFS sweeps** into `SlotPool` double-buffers, eliminating random-read seeks during prompt ingestion.
   - Acceptance: `cargo bench -p flm-engine --bench prefill` reports $\ge 6\times$ tokens/s over per-token prefill on a 512-token prompt with logits matching within `numerics_and_quant.md` tolerances.
3. **True Device Execution Path for $M > 1$ (`L80.E.1`)**:
   - `prefill.rs` dispatches `PrefillRegime::{SingleToken, SmallBatch, LargeChunk}` directly on the GPU (`Model::forward_batch` / `record_prefill_chunk`) without syncing KV/recurrent state back to host RAM (`sync_from_device`) or re-uploading (`sync_to_device`).
4. **Batched Attention Projections Across GQA, MLA, and KDA**:
   - During multi-token prefill ($M > 1$), attention projections across all three attention families—GQA (`q/k/v/o_proj`), MLA (`q_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`), and KDA (`q/k/v/f/b/g_proj` and short convolutions)—execute as batched $[M, \text{hidden\_size}]$ matrix multiplications (`qmm` / `qmm_small_m`), never in an unbatched `for tok in 0..M` loop. Only the irreducible sequential state recurrence (`kda_recurrent_step`) steps across $t \in [0, M)$ after the batched projections complete.
5. **Single Flat Persistent CPU Worker Pool (Zero Nested `std::thread::scope`)**:
   - All host CPU matmul and layer execution (`flm-quant::matmul::{qmv, qmm}`, `parallel_linear_batch`, `forward_mlp_batch_parallel`) dispatches work to a single persistent, bounded worker pool sized to `DeviceProfile.compute.cores` with **strictly flat (non-nested) parallelism** and zero per-projection `std::thread::scope` (`pthread_create`) syscalls.
6. **Residency-Partitioned CSR Execution (Hit-Before-Miss Compute-I/O Overlap, `L83.A.7`)**:
   - When `CsrExpertBuckets` finishes sorting tokens into 128 buckets at Layer $L$ in `Class S`, the active expert set $U = \{ e \mid \text{count}(e) > 0 \}$ is partitioned via `DeviceResidencyLut[layer, 0..128]` into **Set $\mathcal{H}$ (Resident Cache Hits)** and **Set $\mathcal{M}$ (Non-Resident Cache Misses)**:
     - **Pass 1 (Compute Immediate)**: `gather_qmm_4bit` / `gather_qmm_small_m` dispatches immediately on the GPU compute queue over all buckets in $\mathcal{H}$.
     - **Concurrent Monotonic I/O Sweep**: While Pass 1 executes on the GPU SMs, $\mathcal{M}$ is sorted monotonically by physical file offset (`expert_id` ascending) and streamed via `IoPool` (`preadv` / `O_DIRECT` / OPFS sequential sweeps) into staging/evicted `SlotPool` slots with zero backward storage seeks.
     - **Pass 2 (Streamed Miss Completion)**: As `IoPool` tickets for $\mathcal{M}$ resolve, Pass 2 dispatches over $\mathcal{M}$ and scatter-adds into the layer output buffer, hiding storage latency behind resident expert compute within the same layer.
7. **Windowed Layer-Outer, Chunk-Inner MoE Execution for Long-Context `Class S` Prefill (`L83.A.7`)**:
   - When prompt length $T > \text{prefill\_chunk}$ (e.g. $T = 4096$, `prefill_chunk = 512` $\implies 8$ chunks) in `Class S`, each $512$-token chunk activates $\approx 128$ of $128$ experts per layer ($128 \times (1 - (1 - 8/128)^{512}) \approx 128$). Standard chunk-outer, layer-inner order re-streams the $3.64\text{ GiB}$ routed expert table once per chunk ($\text{num\_chunks} \times 3.64\text{ GiB} = 29.1\text{ GiB}$ of disk reads).
   - By retaining the compact layer-boundary hidden state tensor $H \in \mathbb{R}^{T \times \text{hidden\_size}}$ ($4096 \times 1536 \times 2\text{ B} = 12.5\text{ MiB}$ in `bf16`):
     - Attention projections and KV/KDA recurrences still sub-chunk by `prefill_chunk` to bound transient attention scratch memory.
     - At each MoE layer $L$, `moe_router_topk` and `CsrExpertBuckets` aggregate across **all $T$ tokens across all chunks**, so Layer $L$'s active experts are streamed from `ExpertStore` **strictly once per prompt** ($1 \times 3.64\text{ GiB}$ upper bound regardless of $T$, reducing `Class S` long-prompt storage I/O by $\lceil T / \text{prefill\_chunk} \rceil\times$).
8. **Capacity-Aware Cumulative-Probability (`Top-p` / Tail-Bucket) Routing Exploration for `Class S` Prefill (`L83.A.9`)**:
   - For medium prefill batches ($M \in 8..=64$) in `Class S`, Coupon Collector dispersion causes 30%–45% of touched experts to be singleton/doubleton buckets holding only 7th- or 8th-rank routing slots with small gating weight ($g_{t, j} < 0.015$). Fetching a `1.327 MiB` expert bundle from flash storage to process 1 token with weight $< 0.015$ suffers severe I/O amplification.
   - Under an opt-in `PrefillTailPruningPolicy` (`Disabled` by default for bit-exact `Class R` and `flm verify` parity; configurable `ResidencyAwareTopP { cumulative_p: 0.96, min_miss_weight: 0.015 }` in `Class S`), non-resident tail slots whose gating weight falls below `min_miss_weight` after cumulative probability $\sum_{j=1}^{k'} g_{t,j} \ge \text{cumulative\_p}$ is already covered by resident or higher-ranked experts are pruned and the retained $k'$ weights are renormalized ($\sum_{j=1}^{k'} \tilde{g}_{t,j} = 1.0$), cutting cold expert fetches by 35%–50% on medium prompts.

### 3.2 Tokenizer & Single-Pass $O(M)$ Boundary Encoding

1. `encode_into_sink` must honour its contract: reuse the caller's `EncodeScratch`, no `String`/`Vec` per call.
2. **Single-Pass $O(M)$ Message Boundary Tokenization (`L80.E.4`)**:
   - `compute_message_boundary_indices` in `crates/flm-runtime/src/worker/prepare/mod.rs` MUST NEVER loop `for i in 1..chat_messages.len()` re-rendering and re-encoding `chat_messages[..i]` ($O(M^2)$ BPE passes per turn).
   - Instead, `ChatTemplate::render_into_with_tokenizer` + `BpeTokenizer::encode_into_sink` tokenizes the conversation in **one single linear pass**, recording cumulative token offsets `message_boundaries: Vec<usize>` as each message role delimiter closes while caching per-message token spans on immutable `MessageNode`s.
3. The existing `test_encode_scratch_zero_alloc` is extended to cover `encode_into_sink` and the chat-template
   path used by `prepare_turn_request`.

### 3.3 Adapter-aware prefix reuse under concurrent agents

Two prior decisions bound this section and are **both kept**: `docs/runtime.md` §12 item 2 rejects
cross-session _block-level_ KV sharing because the KDA recurrent state cannot be split; `prefix_cache.md` §1 and
Track L72.F.4 / L72.F.6 specify `RadixKvCache` for _within-run_ prefix stability and parent → subagent CoW
forking (append-only MLA pages shared, KDA anchors copied once). Those are compatible: the radix tree indexes
whole-anchor forks, never splits an SSM state. What this document adds is the production wiring and LoRA soundness contract:

1. **Adapter-Scoped Radix Edges (`(TokenId, AdapterSetDigest)`)**: Because `LoRA` adapters (`model_architecture.md` §2.6) modify attention `Q/K/V/O` projections in both MLA and KDA layers, every `RadixKvCache` edge and `PrefixCompatibilityKey` is keyed by `(TokenId, AdapterSetDigest)` (`[u8; 32]` BLAKE3/SHA-256 digest of active `(adapter_id, scale, layer_mask)`). Base-model turns (`AdapterSetDigest == [0; 32]`) and subagents sharing the same adapter stack share `MlaKvPage`s globally; subagents attaching specialized per-role LoRA adapters branch cleanly at the exact token where the adapter set changes, preventing cross-adapter KV contamination.
2. **Whole-state fork, no KDA split (`runtime.md` §12 item 2)**: `fork_snapshot` returns an `Arc` to the
   shared MLA `KvPageBlock`s (`6,912 B/tok`) and clones the `KdaRecurrentState` + 3-frame `KdaConvState` (`19.265 MiB` = `20,201,472 B`), so forking _N_ branches
   costs _N_ × recurrent state (`19.265 MiB`), not _N_ × KV.
3. `Mutex<SessionRegistry>` on the worker thread is replaced by one `ArcSwap` index for lookups plus a
   single-writer mutation queue on the engine thread; lookups on the FFI thread never block a running decode.
4. `ContinuousBatchScheduler` was **deleted repo-wide** on 2026-09-22 under `L83.D.6`
   (`rg -n 'ContinuousBatchScheduler|BatchCoalescingWindow' crates/` → 0 hits); it never acquired a product
   caller. Decode is scheduled by the round-robin loop in `crates/flm-runtime/src/worker/slice_queue.rs`. Continuous
   micro-batching survives only as a browser-runtime design target ([`web_engine.md`](web_engine.md) §10.2),
   and either way it is not on the phone decode path, so this document does not change it.
5. Acceptance: `cargo test -p flm-runtime --test test_concurrent_prefix_fork` forks 8 sessions from one
   4k-token prefix (both with identical and divergent `AdapterSetDigest`s), asserts resident KV bytes grow by ≤ 8 × recurrent-state bytes + one page per session, and
   that all 8 produce the same first token as the un-forked session; `grep -rn extract_hot_copy crates/
--include=*.rs` is empty outside tests.

### 3.4 Which prefill path runs, and at what $M$ — the selection predicate

§3.1.3 says "`prefill.rs` dispatches `PrefillRegime::{SingleToken, SmallBatch, LargeChunk}` directly on the
GPU" but does not say what the predicate is, and the predicate is the whole of the current defect.

**Current behaviour (`crates/flm-engine/src/prefill/mod.rs:420-480`, re-verified 2026-09-22 — the host-diversion
defect this section was written against is fixed).**

```rust
// crates/flm-engine/src/prefill/mod.rs
let is_gpu_device = !state.force_cpu
    && /* context is not CpuDevice */;                                        // prefill.rs:880-886
if is_gpu_device {                                                            // prefill.rs:887
    let _gpu = state.ensure_gpu_capacity(model, tokens.len())?;               // prefill.rs:894
    ChunkedPrefill::new(effective_chunk_size)
        .run_gpu_batched(model, tokens, state, out_logits)?;                  // prefill.rs:895-896
}
```

- **Resolved under `L85.A.2` / `L83.A.1` / `L118.A.1`.** `use_single_token_gpu_steps` no longer exists
  (`rg -n 'use_single_token_gpu_steps' crates/ -g '*.rs'` → 0 hits), and neither does the $M > 1$ host
  diversion: every GPU device runs `run_gpu_batched` (including `model.gemma4_ext` PLE / `kv_shared_from`),
  and `state.ensure_gpu_capacity(model, tokens.len())?` fails loudly with `Err` rather than silently
  falling back to CPU.
- `state.oracle` is no longer part of the dispatch predicate at all. Its surviving uses in `prefill.rs`
  (`:925,984,1116`) are `PrerouterOracle::is_fault_injected` checks, not a single-token gate.
- The remaining host round trips are two deliberate paths, not a per-chunk cost: `prefill.rs:898` copies the
  GPU-resident KV/KDA state back **once** after prefill so the prefix cache can index it (a failure is a
  `tracing::warn!`, never a silent fallback), and `prefill.rs:938,963` is the host path, reached only when
  `is_gpu_device == false` (`CpuDevice` or `state.force_cpu`).

**`ChunkedPrefill::run_gpu_batched` (`L83.A.1` closed).** `ChunkedPrefill::run_gpu_batched` (`crates/flm-engine/src/prefill/chunked/mod.rs`) delegates to `run_gpu_batched_impl` (`crates/flm-engine/src/prefill/gpu_batched/mod.rs`), which executes a full `for layer_idx in 0..model.layers.len()` GPU dispatch loop, is called in production from `crates/flm-engine/src/prefill/mod.rs`, and is pinned by `crates/flm-engine/tests/test_simd_qmm_and_gpu_prefill_gate.rs`.

**Decision — the predicate, normative.**

```rust
// crates/flm-engine/src/prefill/mod.rs
let regime = ChunkedPrefill::classify_regime(tokens.len().min(effective_chunk_size.get()));
match (is_gpu_device, state.oracle.is_some(), regime) {
    (false, _,    _)                        => Host,            // CpuDevice or force_cpu
    (true,  true, _)                        => GpuSingleToken,  // oracle must observe per-token `h`
    (true,  false, PrefillRegime::SingleToken)                => GpuSingleToken,
    (true,  false, PrefillRegime::SmallBatch { .. })           => GpuBatched(Regime A, §3.1.1),
    (true,  false, PrefillRegime::LargeChunk { .. })           => GpuBatched(Regime B, §3.1.2),
}
```

**The $M$ threshold is 2 — i.e. there is no host/device threshold above `SingleToken`.**

- `PrefillRegime` (`crates/flm-engine/src/prefill/chunked/mod.rs:122`) already draws the only two lines that matter:
  `SmallBatch` up to `SMALL_M_MAX_BATCH` and `LargeChunk` above it, and §3.1 gives each its own kernel
  (`qmm_small_m` / `gather_qmm_small_m`; CSR `sort_by_expert`). A _third_ line, below which the host wins, would
  need a measurement this tree does not contain — and §4.1 invariant 3 forbids inventing one from a formula.
- The host path is not free at $M = 2$ either: `sync_from_device` / `sync_to_device` (`prefill.rs:898,963`) copy
  the whole KV and recurrent state regardless of $M$, so the fixed cost dominates exactly where a low threshold
  would send work.

**Rejected alternatives.**

- **$M \ge 64$ to the GPU, $2..=63$ on the host.** Keeps the sync round trip alive for precisely the speculative
  verification and MTP sizes §3.1 Regime A exists to accelerate, and keeps two complete implementations of every
  layer permanently in the tree.
- **Extend `Model::record_forward` with an `M` parameter instead of a separate entry point.** `record_forward` is
  the single-token decode graph and is the most defect-prone function in this repo's history (T1/T8). A distinct
  `record_prefill_chunk` keeps the decode graph's dispatch shape fixed and lets §2.x and §3.x land independently.
- **Keep the host path as a "fallback" when a prefill kernel is missing.** That is the silent-downgrade shape
  §2.8 rejects; a missing kernel is a registry-build error.

**Acceptance.**

| Clause                                                                                                                                                                                                                                                                                                     | Must be   | Cost                       |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | -------------------------- |
| `rg -n 'run_gpu_batched' crates/ -g '*.rs'` resolves to the layered `gpu_batched.rs` impl with a production caller at `prefill.rs:896` (met 2026-09-22)                                                                                                                                                    | non-empty | cheap                      |
| `rg -n 'use_single_token_gpu_steps' crates/ -g '*.rs'` (met 2026-09-22)                                                                                                                                                                                                                                    | empty     | cheap                      |
| `rg -n 'sync_to_device' crates/flm-engine/src/prefill/mod.rs` — the GPU path must never re-upload; the hits at `:789,:963` are inside the host fallback (`sync_from_device` at `:898` is the post-prefill prefix-cache copy)                                                                               | 2 hits    | cheap                      |
| `rg -n 'ID_QMM_SMALL_M\|ID_GATHER_QMM_SMALL_M' crates/flm-engine crates/flm-model -g '*.rs'`                                                                                                                                                                                                               | non-empty | cheap                      |
| `cargo test -p flm-engine --test test_batched_prefill`: a 512-token prompt on a real device (§4.1 invariant 1, `force_cpu == false`, seeded non-zero weights per invariant 2) matches the `chunk_size = 1` GPU run within `numerics_and_quant.md` tolerance **and** performs zero `sync_from_device` calls | green     | expensive, needs a GPU ICD |

### 3.5 Host CPU parallelism: one flat pool (`flm_common::Parallelism`)

`flm_common::parallelism` (`crates/flm-common/src/parallelism/mod.rs`) is the single concurrency seam across `flm-quant`, `flm-model`, and `flm-engine`:

1. **Structural Non-Nesting (`L97.B.2` closed)**: `ACTIVE_PARALLEL_SCOPES` / `ParallelScopeGuard` (`try_enter_parallel_scope`) causes `Parallelism::host()` to return `Parallelism::Sequential` whenever `active_parallel_scopes() > 0`, eliminating nested `std::thread::scope` fan-out (`test_qmm_zero_heap_alloc.rs` asserts peak live workers $\le$ `available_parallelism()`).
2. **Thread-Local `qmm` Scratch (`L97.B.2` closed)**: `with_qmm_tls_scratch` (`crates/flm-quant/src/matmul/mod.rs`) pre-warms and reuses `all_sums` and `staged` across calls with `0` heap allocations, paired with 4-row SIMD register blocking (`quant_row_dot_x4`, `group_dot_u4_x4`, `L110.A.0`).

| Clause                                                                                                        | Must be                                         | Cost            |
| ------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- | --------------- |
| `rg -n 'MAX_CPU_MATMUL_THREADS' crates/ -g '*.rs'` and `rg -n 'available_parallelism' crates/*/src -g '*.rs'` | only `crates/flm-common/src/parallelism/mod.rs` | cheap           |
| `cargo test -p flm-quant --test test_qmm_zero_alloc`: 0 heap allocations across 32 `qmm` calls at $M = 8$     | green                                           | cheap, CPU-only |

### 3.6 Batched MLA and KDA projections

All three attention families (`GQA`, `MLA`, `KDA`) batch linear projections (`Q, K, V, O`, gates, ShortConv) over $[M, \text{hidden\_size}]$:

- **MLA Batched & Absorbed Prefill (`L110.B.0` closed, `L110.B.1` GPU)**: `MlaAttention::forward_batch` (`crates/flm-model/src/modules/mla/mod.rs`) bypasses `kv_b_proj` expansion whenever `num_tokens < MLA_CROSSOVER_QUERY_COUNT` (`170`), scoring directly in compressed 512-dim latent space via `attend_absorbed_into` (`flm_simd::dot_f32`).
- **KDA Chunkwise Parallel WY/UT Prefill (`L110.C.1`)**: Linear projections (`q, k, v, g, beta`) and ShortConv execute in batch over $[M, d]$, while the $O(T)$ recurrent state update upgrades to chunkwise parallel WY/UT triangular solves (`chunk_size = 64`).

**Acceptance.**

| Clause                                                                                                                                                                                                                                                                                                                              | Must be                                      | Cost            |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- | --------------- |
| `rg -n 'chunks_exact\(hidden_dim\)' crates/flm-model/src/model/forward.rs crates/flm-engine/src/prefill/chunked/mod.rs`                                                                                                                                                                                                             | empty                                        | cheap           |
| `rg -n 'has_gqa' crates/ -g '*.rs'`                                                                                                                                                                                                                                                                                                 | empty (one batched path, not one per family) | cheap           |
| `rg -n 'fn forward_batch' crates/flm-model/src/modules/mla crates/flm-model/src/modules/kda -g '*.rs'`                                                                                                                                                                                                                              | non-empty for both                           | cheap           |
| `cargo test -p flm-model --test test_attention_batch_parity`: seeded non-zero MLA and KDA layers (§4.1 invariant 2), $M \in \{2, 8, 64\}$, batched output equals the $M$-fold single-token output within `numerics_and_quant.md` tolerance, and the KDA recurrent state after the batch equals the state after $M$ sequential steps | green                                        | cheap, CPU-only |

### 3.7 Residency-Aware Cold-Tail Bucket Pruning, Chunk-Union Prerouter Lookahead, & Pareto Super-Expert Retention (`Class S` Prefill)

Even with §3.1's `CsrExpertBuckets` sorting tokens into contiguous per-expert batches, streaming prefill in **Class S** (`StreamedMoe`) faces three structural MoE bottlenecks across medium and long prompts ($M \in [64, 2048]$):

1. **The Long-Tail Expert Activation Problem (`PrefillTailPolicy` — Dynamic Top-$p$ Cold-Bucket Pruning)**:
   - By Coupon Collector $E \times \left(1 - (1 - k/E)^M\right)$, a chunk of $M \ge 64$ tokens on `edge0-8b` ($E = 128, k = 8$) activates $126\text{--}128$ of $128$ experts per layer (`167--170 MiB/layer` = `3.64 GiB` across 23 MoE layers).
   - However, token-to-expert routing follows a steep power law: the top $32\text{--}40$ hot experts process $> 85\%$ of `(token, rank)` assignments (buckets of $30\text{--}150$ tokens), whereas the bottom $40\text{--}60$ **cold-tail experts** are requested by only $1\text{ or }2$ tokens in the chunk, predominantly at tail ranks $r \in \{6, 7\}$ with small softmax weights ($g_{t, e} \in [0.015, 0.04]$).
   - Fetching a `1,327,104 B` (`edge0-8b`) or `1,769,472 B` (`edge0-35b`) expert bundle from flash/OPFS to execute a 1-token GEMV with a $2\%$ gate weight wastes $40\%\text{--}60\%$ of prefill I/O bandwidth.
   - **Decision (`PrefillTailPolicy`)**:
     - Every expert $e$ **already resident** in `SlotPool` (`DeviceResidencyLut` `is_miss == 0`) executes unconditionally for all $|S_e| \ge 1$ assigned tokens (`0` I/O cost).
     - For a **non-resident (`is_miss == 1`)** expert $e$ during `Class S` CSR prefill ($M \ge 16$), evaluate its bucket cardinality $|S_e|$ and per-token retained mass. If $|S_e| \le M_{\text{cold\_drop}}$ (default `2`) **and** every token $t \in S_e$ retains at least `min_kept_k >= 4` active experts whose cumulative routing probability satisfies $\sum_{j \in \text{Kept}(t)} g_{t, j} \ge p_{\text{floor}}$ (default `0.90`), skip the cold DMA repair for expert $e$ and renormalize token $t$'s kept routing weights in-place:
       $$\tilde{g}_{t, i} = \frac{g_{t, i}}{\sum_{j \in \text{Kept}(t)} g_{t, j}}$$
     - Primary ranks $r \in \{0, 1, 2, 3\}$ (`min_kept_k = 4`) are unconditionally protected, guaranteeing zero token dropping and bounding perplexity drift ($\Delta\text{PPL} \le 0.01$) while cutting `Class S` prefill flash/OPFS repair traffic by **$40\%\text{--}60\%$**.
2. **Intra-Chunk Batched Prerouter Union Lookahead (`PrefillPrerouterOverlap`)**:
   - Currently `OraclePhase::PrefillPaused` (`crates/flm-engine/src/oracle.rs:108`) suspends `PrerouterHead` during multi-token prefill ($M > 1$), leaving `IoPool` idle while Layer $L$'s batched MLA/KDA attention executes and forcing Layer $L$'s MoE pass to block on synchronous `Priority::High` repair I/O.
   - **Decision**: During `Class S` batched prefill ($M \ge 16$) on checkpoints with `layer.prerouter.is_some()`, evaluate Layer $L+1$'s `PrerouterHead` as a single batched $[M, \text{hidden\_size}] \times [\text{hidden\_size}, E]$ projection at the end of Layer $L$, construct the predicted chunk expert union $\hat{U}_{L+1}$ filtered by `PrefillTailPolicy` ($|S_e| > M_{\text{cold\_drop}}$), and enqueue `Priority::Normal` vectorized `IoPool` lookahead reads **concurrently with Layer $L+1$'s batched MLA/KDA attention and ShortConv projections**.
3. **Segmented-LRU (`2Q`) Pareto Super-Expert Shield (`ResidencyManager` Prefill-to-Decode Protection)**:
   - Pure recency-based LRU eviction in `ResidencyManager` allows a single CSR prefill sweep ($126$ active experts) to flush the layer's cross-domain Pareto "super-experts" (the $12\text{--}16$ experts per layer that service $> 55\%$ of autoregressive decode tokens), causing a burst of cold misses on the first decoded tokens after prefill.
   - **Decision**: Partition each layer's unpinned `ResidencyManager` slots into a **Protected Segment** (retaining experts whose cumulative hit counter exceeds the layer's 80th percentile, capped at $50\%$ of the layer's slot quota) and a **Probationary Segment** used as the streaming ring buffer for one-off `Class S` CSR prefill buckets. Single-hit prefill buckets cycle through the probationary segment without evicting protected super-experts.

---

### 3.8 MoE Prefill & Streaming Frontier Optimizations (Track L83 & L86)

Complementing §3.4–§3.7, the MoE prefill and streaming execution path is governed by four concrete system and algorithmic optimizations (normative specification in [`docs/moe.md`](../moe.md) §9.4, tracked under **Track L83 & L86** in [`TODO.md`](../../TODO.md)):

1. **Layer-Outer CSR-Bucketed GPU Prefill (`L83.A.7`, formerly `L86.A.1`)**: Replace the token-by-token loop inside `ChunkedPrefill::run_gpu_batched` (`crates/flm-engine/src/prefill/chunked/mod.rs:476-487`) with a layer-outer GPU execution pass that evaluates batched attention projections, computes $[M, E]$ router logits once per layer, sorts the $M \times k$ selections into 128/256-bin CSR buckets (`expert_offsets[E + 1]`), resolves each unique active expert into `SlotPool` once per chunk, and executes `crates/flm-ops/shaders/gather_qmm_small_m.tmpl.wgsl`.
2. **Pre-Allocated `MoeBatchScratch` in `MoeBlock::forward_batch` (closed as `L83.A.10`, formerly `L86.A.2`)**: Eliminate the per-layer `slot_outputs` (`crates/flm-model/src/modules/moe/mod.rs:877`), `s_gate`/`s_up`/`s_inter` (`:918-920`), and per-expert `Vec<f32>` allocations in `MoeBlock::forward_batch` by binding all intermediate buffers to `MoeBatchScratch` (`crates/flm-model/src/modules/moe/scratch.rs`).
3. **Direct `router_masks_buf` (`miss_mask == 0`) Fast Path & Per-Token `h_buf` Lookahead (`L97.B.1`, formerly `L86.A.3`; `L86.A.4` closed with `L83.F.1`–`L83.F.3`)**: Remove the full-layer residency requirement (`!lut.has_any_miss_in_layer(layer_idx, num_experts)`) in `DecodeStateMachine::record_moe_router` (`crates/flm-engine/src/state_machine/record/mod.rs:97-103`) in favor of `router_masks_buf` (`miss_mask == 0`) and feed live decode-step `gpu.h_buf` into `SessionState::stage_prerouter` (`crates/flm-engine/src/prerouter_step.rs:213`).
4. **Locality-Aware Routing, Nucleus Top-$p$ Sparsity, Multi-Layer Lookahead, & Mixed-Precision Bundles (`L83.A.9`, `L97.C.1`, `L97.C.2` — formerly `L86.B.1`–`L86.B.4`)**: Explore opt-in cache-residency logit bias (`[routing].residency_logit_bias`) and low-weight tail-miss skipping (`[routing].tail_miss_skip_mass`), dynamic top-$p$ expert selection width $k_{\text{eff}}(t) \in [k_{\min}, k]$, 2-layer prerouter lookahead ($h_{L-2} \to \text{TopK}_L$), and frequency-stratified `4-bit` hot / `2-bit`–`3-bit` cold expert quantization.

### 3.9 Zero-Allocation CSR Workspace & Fused Scatter-Scale-Add in `MoeBlock::forward_batch`

While §3.5 eliminates per-call heap allocations inside `flm_quant::matmul::qmm`, `MoeBlock::forward_batch` (`crates/flm-model/src/modules/moe/mod.rs:800-915`) and `eval_expert_batch_chunk` (`moe/mod.rs:772-793`) previously performed $>260$ dynamic heap allocations and three full-batch memory copies on **every MoE layer** (`23` layers per prefill chunk):

1. **Per-layer dynamic `Vec` churn**:
   - `all_weights = vec![0.0f32; num_tokens * self.top_k]` (`moe/mod.rs:811`).
   - `expert_tasks: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.num_experts]` (`moe/mod.rs:812`, allocating `128` inner heap vectors as tokens push `(tok_idx, slot_idx)`).
   - Inside `eval_expert_batch_chunk` (`moe/mod.rs:779,788`), every active expert $e \in \mathcal{U}_l$ allocates a fresh `gathered_x = vec![0.0f32; m * self.hidden_size]` and `exp_out = vec![0.0f32; m * self.hidden_size]` ($\le 256$ heap allocations per layer), returning `Vec<(usize, Vec<f32>)>`.
2. **Redundant `[M, top_k, hidden_size]` intermediate materialization (`slot_outputs`)**:
   - Line `877` allocated `slot_outputs = vec![0.0f32; num_tokens * self.top_k * self.hidden_size]` (`24.0 MiB` at $M = 2048, k = 8, d = 1536$), copied every `exp_out` slice into `slot_outputs` (`moe/mod.rs:883-891`), and then looped over `0..num_tokens` a second time to scale by `all_weights` and accumulate into `out_batch` (`moe/mod.rs:896-912`).

**Decision — flat CSR scratch & direct scatter-scale-add.**

1. **Pre-allocated CSR routing workspace in `MoeScratch`**:
   - Extend `MoeScratch` with fixed-capacity CSR buffers sized to `max_prefill_chunk_tokens`:
     `expert_counts: [u32; MAX_EXPERTS]`, `expert_offsets: [u32; MAX_EXPERTS + 1]`, `flat_token_slots: Vec<TokenSlotAssignment>` (length `M * top_k`, packing `(tok_idx: u32, weight: f32)`), and contiguous `gathered_x_arena: Vec<f32>` + `exp_out_arena: Vec<f32>` (each length `M * top_k * hidden_size`), indexed by `expert_offsets[e]..expert_offsets[e + 1]`.
   - Two linear passes over the router output populate `expert_counts` $\to$ prefix-sum `expert_offsets` $\to$ scatter `TokenSlotAssignment`s into `flat_token_slots` with **zero heap allocations**.
2. **Eliminate `slot_outputs` via direct weighted accumulation**:
   - Delete `slot_outputs` (`moe/mod.rs:877`). After computing `exp_out_arena[expert_offsets[e]..expert_offsets[e + 1]]`, scale each row $r$ directly by `assignment.weight` ($g_{t, s}$) and accumulate into `out_batch[tok_idx * hidden_size .. (tok_idx + 1) * hidden_size]` (and on the GPU path, fuse the `gate_weight` multiply-add into the epilogue of `gather_qmm_small_m` / `swiglu_down_proj.tmpl.wgsl`).

**Acceptance.**

| Clause                                                                                                                                                           | Must be | Cost            |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | --------------- |
| `rg -n "slot_outputs\|expert_tasks" crates/flm-model/src/modules/moe/ -g "*.rs"`                                                                                 | empty   | cheap           |
| `cargo test -p flm-model --test test_moe_batch_zero_alloc` (counting allocator): `0` heap allocations across `MoeBlock::forward_batch` at $M \in \{8, 64, 256\}$ | green   | cheap, CPU-only |

### 3.10 Windowed LBA-Ordered CSR Expert Streaming, Intra-Prefill Cross-Layer Lookahead, & Nucleus Routing (`L83.A.7`, `L100.D.1`, `L100.D.2`)

#### 3.10.1 Windowed LBA-Ordered CSR Expert Streaming Under Bounded `SlotPool`s (`Class S`)

`plan_windowed_csr_expert_loads` (`crates/flm-stream/src/prefetch.rs`) partitions $\mathcal{U}_l$ into **Window 0 (`ResidentHits`)** (dispatched immediately with zero I/O wait) and **Windows $1 \dots W$ (`LbaSortedMisses`)** sorted monotonically by file byte offset (`bundle_offset_bytes(layer, e)`) into double-buffered windows $W_{\text{cap}} \le \lfloor S / 2 \rfloor$ (`begin_window_repairs` / `clear_transient_pins`), reading each active expert from disk/OPFS at most once per layer (§3.11.4).

#### 3.10.2 Intra-Prefill Cross-Layer Lookahead Prefetching (`Layer l -> Layer l + 1`)

`record_chunk_layer_lookahead` and `finalize_prefill_decode_step0_predictions` (`L100.D.2`) evaluate Layer $l$'s `PrerouterHead` after self-attention + residual add ($X_{\text{mid}}^{(l)}$) and enqueue `Priority::Normal` `IoPool` prefetch tickets for Layer $l + 1$ concurrently with Layer $l$'s MoE pass (§3.7 item 2, §3.11.5).

#### 3.10.3 Exploration — Confidence-Thresholded Top-$p$ ("Nucleus") Routing & Cache-Aware Singleton Tail Elision

`MoeRoutingPolicy::NucleusTopP` retains the minimal prefix $k_{\text{eff}} \in [k_{\min}, k]$ (`k_min >= 2`) satisfying $\sum_{s=1}^{k_{\text{eff}}} g_{t,s} \ge p_{\text{route}}$ and elides singleton non-resident misses ($|B_e| == 1, g_{t,e} < \tau_{\text{miss}}$) per §3.7 item 1 and §3.11.3 (`ExactTopK` remains default unless `flm bench moe-routing-pareto` verifies $\Delta\text{PPL} \le 0.02$ and $\ge 99.5\%$ top-1 agreement).

**Acceptance.**

| Clause                                                                                                                                                                                              | Must be | Cost            |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | --------------- |
| `cargo test -p flm-stream -p flm-engine --test test_windowed_csr_prefill_no_reread`: at $M = 128, S = 32$ slots, each active expert $e \in \mathcal{U}_l$ is loaded from `ExpertStore` $\le 1$ time | green   | cheap, CPU-only |
| `cargo test -p flm-engine --test test_prefill_cross_layer_lookahead`: Layer $l + 1$ prefetch tickets are submitted before Layer $l$ MoE execution completes                                         | green   | cheap, CPU-only |
| `cargo test -p flm-model --test test_nucleus_routing_pareto`: `MoeRoutingPolicy::ExactTopK` is bit-identical to baseline and `NucleusTopP { p: 0.95, k_min: 2 }` preserves weight normalization     | green   | cheap, CPU-only |

### 3.11 Next-Gen MoE Prefill, Zero-Copy Indirect Gather, Soft-Miss Routing, & Wave-Scheduled Streaming

Beyond the baseline CSR bucketed prefill (§3.1) and on-device slot lookup (§2.1), six structural MoE mechanisms address activation duplication, router/DMA overlap with shared-expert compute, tail-expert I/O amplification, and `SlotPool` thrashing when $|U_l| > W_{\text{free}}$:

#### 3.11.1 Zero-Copy Indirect Gather & Direct Weighted Scatter-Add (`gather_qmm_indirect`) — _Exploratory, not scheduled (`L97.C.3`)_

> **Status: _Exploratory, not scheduled (`L97.C.3`)._** The host `MoeBlock::forward_batch` path (`crates/flm-model/src/modules/moe/batch.rs`) already eliminated the `[M, top_k, hidden_size]` `slot_outputs` buffer via pre-allocated `MoeBatchScratch` and direct weighted scatter-scale-add (`L83.A.10` / §3.9). Extending indirect gather (`gather_qmm_indirect`) to the GPU recorder path (`crates/flm-model/src/modules/moe/record.rs` & `crates/flm-ops/shaders/moe.tmpl.wgsl`) so `sort_by_expert` emits only compact `u32` CSR index tables (`expert_offsets[num_experts + 1]` and packed `sorted_token_slot_pairs[M * top_k]`) and workgroups load `x[token_idx, :]` indirectly into workgroup shared tiles before accumulating weighted outputs directly into `h_mlp[token_idx, :]` (`crates/flm-ops/shaders/moe_combine.tmpl.wgsl`) remains an unscheduled GPU-recorder exploration.

#### 3.11.2 Shared-Expert + Router Overlap with Routed-Expert Slot DMA — _Exploratory, not scheduled (`L97.C.3`)_

> **Status: _Exploratory, not scheduled (`L97.C.3`)._** In `edge0-8b` and `edge0-35b`, every MoE layer includes a permanently resident shared expert (`MoeBlock::forward_shared` in `crates/flm-model/src/modules/moe/mod.rs:729`, GPU recorder `record_shared_expert` in `crates/flm-model/src/modules/moe/record.rs:288`) alongside the $E \in \{128, 256\}$ routed experts:
> $$y_t = E_{\text{shared}}(x_t) + \sum_{i \in \text{TopK}(x_t)} g_{t, i} \cdot E_i(x_t)$$
> Because $E_{\text{shared}}(x_t)$ and the router projection $x_t W_{\text{gate}}$ have zero data dependency on `TopK` indices or `SlotPool` residency, dispatching `moe_router_topk` + `router_resolve_slots` and `record_shared_expert` back-to-back onto the compute stream before waiting on `ReadbackRing<N>` or `IoPool` repair tickets so asynchronous Direct I/O overlaps `record_shared_expert` when `miss_mask != 0` in `Class S` is retained as an unscheduled exploration.

#### 3.11.3 Weight-Thresholded Soft-Miss Tail Dropping & Dynamic Top-$p$ / $\epsilon$-Cutoff Routing ([`docs/moe.md`](../moe.md) §8.4)

Fixed `top_k = 8` routing forces low-entropy tokens (whitespace, punctuation, common function words) to activate 8 experts even when the top 1–2 experts hold $> 90\%$ of the routing weight and slots $5..8$ carry tail weights $g_{t, i} < 0.015$. In `StreamMode::Verify`, a cache miss on a single $0.01$-weight tail expert triggers a synchronous `Priority::High` I/O stall for `1.327 MiB` (`8B`) or `1.769 MiB` (`35B`).

**Two-tier thresholded routing (`RoutingCutoffPolicy` in `crates/flm-common/src/policy/mod.rs` & `crates/flm-model/src/modules/moe/mod.rs`):**

1. **On-Device Decode Soft-Miss (`epsilon_miss_mass`, default `0.03`, `min_resident_k = 2`)**:
   - In `router_resolve_slots.tmpl.wgsl` (`crates/flm-ops/src/`), when `miss_mask != 0`, the kernel sums the normalized routing weights of the missing slots: $m_{\text{miss}} = \sum_{i \in \text{miss\_mask}} g_{t, i}$.
   - If $m_{\text{miss}} \le \epsilon_{\text{miss\_mass}}$ and the number of resident hit slots $k_{\text{hit}} \ge \text{min\_resident\_k}$, the kernel zeroes the missing slots, rescales the resident weights by $\frac{1}{1 - m_{\text{miss}}}$, and clears `router.miss_mask = 0` on-device (recording a `soft_miss_drops` counter in `StreamingMetrics`, `crates/flm-stream/src/residency_tickets.rs:52`).
   - Output perturbation is strictly bounded by $\|\Delta y_t\|_2 \le \epsilon_{\text{miss\_mass}} \max_e \|E_e(x_t)\|_2$, avoiding cold flash stalls on negligible tail weights while issuing exact `Priority::High` repair whenever a high-weight expert ($m_{\text{miss}} > \epsilon_{\text{miss\_mass}}$) misses.
2. **Prefill Tail Pruning (`epsilon_prefill_weight` & Cumulative `top_p_routing`)**:
   - During `Regime B` CSR bucket construction (`crates/flm-engine/src/prefill/chunked/mod.rs`), pruning tail `(token, expert)` assignments with normalized weight $g_{t, i} < \epsilon_{\text{prefill\_weight}}$ (after retaining at least `min_resident_k` experts and cumulative probability mass $\ge p_{\text{route}}$) shrinks the total `(token, expert)` work items by $30\%\text{–}45\%$ and prevents single-token tail outliers from pulling cold expert bundles off storage.

#### 3.11.4 Wave-Scheduled CSR Prefill for Bounded `SlotPool` (`Class S` Double-Buffered Waves)

When a `Regime B` prefill chunk ($M \in [256, 2048]$) activates $|U_l| \approx 128$ experts in layer $l$, but the device is in `Class S` with only $W_{\text{free}} < |U_l|$ unpinned staging slots available in `SlotPool` (because active decode working-set slots remain pinned per §1.7.2):

1. **Wave Partitioning**: `ChunkedPrefill` partitions the layer's active expert set $U_l$ into waves of size $W_{\text{wave}} = \max(1, \lfloor W_{\text{free}} / 2 \rfloor)$, ordered by ascending file byte offset in the `.safetensors` shard (maximizing sequential `O_DIRECT` / OPFS read throughput) with ties broken by descending token bucket count $|S_e|$.
2. **Double-Buffered Wave Execution Across All Prompt Chunks**:
   - `Wave 0` loads experts $U_{l, 0}$ into staging buffer half $A$.
   - While the GPU executes `gather_qmm_small_m` / `eval_expert_batch_chunk` for `Wave 0` across **all prompt chunks $c \in [0, C)$** of layer $l$, `IoPool` asynchronously streams `Wave 1` ($U_{l, 1}$) into staging buffer half $B$.
   - **Invariant**: Every active expert bundle in layer $l$ is read from storage **at most once per prompt** regardless of prompt length $T$ or `SlotPool` capacity $W_{\text{free}}$, and **zero** pinned decode working-set slots are evicted during prefill.

#### 3.11.5 Chunk-Boundary Prerouter Lookahead & Cross-Layer Prefill Readahead

In `crates/flm-engine/src/oracle.rs`, `OraclePhase::PrefillPaused` previously left the prerouter completely dormant during prefill, causing decode step 0 to begin with a cold or prefill-skewed `SlotPool`.

1. **Last-Token Decode Warmup (`h[T - 1]`)**: On the final chunk of prefill, `stage_all_prerouter` evaluates the prerouter on the final prompt token's hidden state `h[T - 1]` at each owner layer $L$ and submits `Advice::WillNeed` prefetch tickets for layer $L + 1$, warming the exact expert slots needed by the first generated token (`step == 0`) before `decode_step` starts.
2. **Layer-Outer Prefill Readahead**: During `Class S` prefill at layer $L$, the top-$K_{\text{prefetch}}$ experts predicted by evaluating `PrerouterHead` on the chunk's boundary hidden vectors are queued to `IoPool` at `Priority::Normal` while layer $L$'s attention and shared expert execute.

#### 3.11.6 Frequency-Aware Hot-Expert Pinning & Mixed-Precision Expert Tiers

Empirical routing traces on `edge0-8b` and `edge0-35b` follow a power-law distribution in which the top $15\%\text{–}25\%$ of routed experts per layer account for $60\%\text{–}75\%$ of token routing volume:

1. **Frequency-Weighted LRFU Pinning (`HotExpertWorkingSet`)**: `ResidencyManager` (`crates/flm-stream/src/residency/mod.rs`) combines recency (LRU) with an exponentially decayed per-layer routing frequency counter (`freq_ema[layer][expert]`) so one-off cold experts streamed during a prefill wave are evicted ahead of high-frequency core experts.
2. **Per-Expert Bit-Width Tiering & Bit-Plane Split (`Affine4BitPlaneSplit`, [`docs/moe.md`](../moe.md) §8.4, `Track L103.F`)**:
   - **Static Mixed Tiering**: `4-bit` for top-$K_{\text{hot}}$ (`24..32`) experts and `2–3-bit` for cold experts shrinks the 8B table from `3.639 GiB` to `~2.15 GiB`.
   - **Bit-Plane Split (`737,280 B` 2-Bit Disk-Backed MSB Base + `589,824 B` Scale-Free 2-Bit LSB Delta)**: Splitting 4-bit nibbles into a `2.02 GiB` 2-bit MSB base (held disk-backed in `RssFile` / resident chunks) and a scale-free `576 KiB` 2-bit LSB refinement delta allows tail ranks ($g_{t,i} < 0.06$) to execute on the 2-bit MSB base with **0 I/O bytes**, while top-rank misses stream only `576 KiB` (`2.25×` less flash/OPFS traffic) overlapped via two-stage `UploadTimelineGate` (`up+gate` at `884 KiB` before `down` at `442 KiB`).
3. **Compressed Hybrid State (`KdaStatePrecision::Bf16WithF32Accum` + `KvPrecision::MlaLatentFp8RopeBf16`, `Track L103.G`)**:
   - Storing active GPU `KdaRecurrentState` in `bf16` (`9.00 MiB`/session vs `18.00 MiB` `f32`) with `f32` register accumulation cuts per-session non-disk-backed `AnonSwap` by `9.0 MiB` and removes `18.0 MiB/token` of global VRAM traffic, while Warm/Radix anchors use `Fp8E4m3Anchor` (`4.50 MiB`, `4×` smaller forks).
   - Splitting MLA latent KV pages into `fp8_e4m3` (`c_kv[512]` + `f16` scale) + `bf16` (`k_rope[64]`) reduces 6-layer KV footprint from `6,912 B/tok` to `3,864 B/tok` (`120.7 MiB` at 32k context).

### 3.12 Online Expected-Value (`EV(N)`) Speculative Depth Controller, Native MTP/DFlash Drafters, & Overlapped Grammar Compilation (`Track L106.E`)

Static speculative decoding (`max_k = 4` in `crates/flm-common/src/policy/mod.rs:74`) degrades throughput in `Class S` streamed MoE whenever draft acceptance $A(k)$ drops below the MoE expert-union bandwidth inflation $r(k)$ (`SpeculativeMetrics::mib_per_accepted_token = (296.1 + 258.8 * r) / A`, `crates/flm-engine/src/speculative/mod.rs:94-145`). To make speculative decoding strictly non-degrading across both `Class R` and `Class S`, `crates/flm-engine/src/speculative/mod.rs` implements an online Expected-Value controller (`SpeculativeDepthController`):

1. **Online `CostModel` & `AcceptanceModel` maximizing $\text{EV}(N) = \frac{\mathbb{E}[\text{committed}(N)]}{\text{cost}(N)}$ (`N \in 0..=K_{\max}`)**:
   - **`AcceptanceModel`**: Tracks the per-position conditional acceptance EWMA $p_i = P(\text{accept}_i \mid \text{accept}_{<i})$ (`alpha = 0.10`, `min_samples = 10` frontier gate), yielding expected committed tokens for draft depth $N$:
     $$\mathbb{E}[\text{committed}(N)] = 1 + \sum_{k=1}^N \prod_{i=1}^k p_i$$
   - **`CostModel`**: Tracks the piecewise-linear interpolated EWMA wall-time `cost_ms(N)` (incorporating both GPU verification compute and `Class S` cold expert DMA repair latency for the $1 + N$ token verification batch) with two stability guards:
     - **Same-Depth Gate**: A round's wall time is only folded into `ewma[N]` when `round_drafts == prev_drafts`, discarding batch-shape transition jitter.
     - **Innovation Clamp (`cost_clamp_fraction = 0.25`)**: Any single round's update is clamped to $\pm 25\%$ of `ewma[N]` (`v + 0.30 * clamp(ms - v, -0.25 * v, +0.25 * v)`) so a single OS/flash stall never permanently flips the `EV` curve against depth `0` or depth `N`.
   - **Exponential-Backoff Frontier Probing & `N = 0` Auto-Parking**:
     - `select_depth()` picks $\arg\max_{N \in \{0..\min(\text{frontier} + 1, K_{\max})\}} \frac{\mathbb{E}[\text{committed}(N)]}{\text{cost}(N)}$. When high-entropy generation or `Class S` cold expert fan-out makes $\text{EV}(N) < \text{EV}(0) = \frac{1}{\text{cost}(0)}$, `select_depth()` returns **`N = 0`** (plain 1-token decode with zero draft overhead).
     - Every `probe_interval` rounds (`base = 4`, doubling on unchanged selection up to `max_interval = 512` and resetting to `4` on any selection change), the controller probes `min(selected + 1, limit)` to discover when deeper drafting becomes profitable again.
2. **Checkpoint-Native Multi-Token Prediction (`MtpDrafter`) & Block-Diffusion (`DFlashDrafter`) Heads**:
   - When a checkpoint includes native MTP weights (`mtp.*` / DeepSeek-V3 / Qwen3.5 / Bailing MTP head), `MtpDrafter` pairs `token[S + 1]` with target `hidden[S]`, buffers committed `(token, hidden)` lookahead writes up to `MTP_PENDING_FLUSH_CAP = 256` tokens during prefill so draft KV extends in a single batched head forward, and reuses the frontier `held_hidden` on the first proposal step without an extra head call.
   - When a checkpoint includes a block-diffusion drafter (`DFlashDrafter`, `block_size`, `mask_token`), `propose` runs one batched forward over `[current_token, mask, ..., mask]` (`1 + N` tokens) to sample all $N$ draft candidates simultaneously, rewinding the draft KV cache back to `ctx_offset` (`commit_block`) before committing verified context rows.
3. **Asynchronous Grammar Bitmask Compilation Overlapped with Tokenization & Prefill**:
   - Compiling JSON Schema / GBNF constraints into vocabulary bitmasks over a 150k+ token vocabulary takes `10–150 ms` on CPU. `Engine::prepare_request` launches grammar FSM compilation on a background worker **before** BPE tokenization, multimodal media decoding (`decode_image_rgb8` / log-Mel), and GPU chunked prefill, awaiting the compiled `GrammarConstraint` handle only after `Engine::prefill` finishes immediately before decode step `0`.
4. **`Class S` SSD MoE Streaming & `Prerouter` Speculative Co-Design (`SlotPinClass::SpeculativeTransient`)**:
   - **Transient `SlotPool` Cap on $N\_{\max}$**: Under `Class S` (`ExecutionClass::StreamedMoE`), $N_{\max}$ is bounded by `min(K_max, slot_pool.free_transient_slots() / top_k_per_token - 1)` so the worst-case verification expert union $U_\ell(N) \le K(1 + N)$ never evicts pinned Hot-expert LRU entries.
   - **Speculative Transient Quarantine**: Cold experts streamed from SSD for draft positions $j \in \{1..N\}$ are tagged `SlotPinClass::SpeculativeTransient` and only promoted into the Hot-expert LRU if draft position $j \le \text{accepted\_len}$ (`a`); experts routed solely by rejected draft positions $j > a$ are reclaimed immediately (`lru_generation = 0`).
   - **`Prerouter` Lookahead Rewind**: When verification accepts $a < N$ draft tokens and samples bonus/corrected token $\tilde{y}_a$, the staged `Prerouter` route predictions for the next step are restored from position $a$ (or recomputed for $\tilde{y}_a$), discarding rejected tail predictions $\hat{R}_{a+1..N}$.

#### 3.12.1 Verification & Adversarial Controller Testing Matrix (`Track L106.E`)

| ID           | Verification Invariant                                                                                                                                                                                                                                                                                                                                        | Test Method & `Gate R` Red-Before-Green Proof                                                                                                                                                                                                                                                                                       |
| :----------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `AC-SPEC-01` | **Outlier Stall Clamping (`cost_clamp_fraction = 0.25`) & Same-Depth Gate**: A single `10x` OS stall sample at depth `N = 4` changes `cost_model.cost(4)` by at most `+7.5%` (`0.30 * 0.25`), and transition rounds where `round_drafts != prev_drafts` record `0` samples into `CostModel`.                                                                  | Inject `cost_ms = 500.0` into a `50.0 ms` baseline at `N = 4`; assert `cost(4) <= 53.75 ms` and `selected_depth()` stays `4`. **Gate R**: Setting `cost_clamp_fraction = 10.0` flips `selected_depth()` to `0`.                                                                                                                     |
| `AC-SPEC-02` | **Auto-Parking to `N = 0` Under Low Acceptance or High `Class S` MoE Fan-Out**: When conditional acceptance $p_1$ drops below `0.15` or `Class S` cold expert repair cost inflates `cost(N) / cost(0) > E[committed(N)]`, `select_depth()` drops to `N = 0` within `<= 10` rounds and probes `N = 1` with exponential backoff (`4 -> 8 -> 16 -> ... -> 512`). | Feed synthetic `Class S` verification rounds where `cost(0) = 12 ms` and `cost(k) = 12 + 18*k ms` with `p_i = 0.20`; assert `select_depth() == 0` (`EV(0) = 0.0833 > EV(1) = 1.20 / 30 = 0.040`) and verify probe backoff intervals double up to `512` and recover to `N = 3` when `p_i` rises to `0.92` (`cost(k) = 12 + 2*k ms`). |
| `AC-SPEC-03` | **`MtpDrafter` & `DFlashDrafter` Exact Verification Parity**: Speculative decoding with `MtpDrafter` (`mtpPendingFlushTokens = 256` coalesced draft KV writes) and `DFlashDrafter` (`commit_block` draft KV rewind) produces 100% bit-identical greedy token sequences to `N = 0` plain decode.                                                               | Run 32-step decode on seeded non-zero model with `MtpDrafter` and `DFlashDrafter` across draft depths `N in {1, 3, 5}`; assert generated token IDs and final KV/recurrent state match `N = 0` exactly.                                                                                                                              |
| `AC-SPEC-04` | **Async Grammar Compilation Overlap**: `GrammarCompiler::prepare_async` starts before `Tokenizer::encode` and `Engine::prefill`, and `resolve()` blocks for `0 ms` when prefill duration exceeds compilation time.                                                                                                                                            | Record monotonic timestamps `(t_grammar_start, t_tokenize_start, t_prefill_start, t_prefill_end, t_grammar_resolved)`; assert `t_grammar_start < t_tokenize_start < t_prefill_start`.                                                                                                                                               |

### 3.13 `llama.cpp` Hardware Parity & Android `lmkd` / `VmPin` / PSI Co-Design (`Track L110`)

1. **Dynamic Activation Quantization (`Q8_1` / `Q8_K`) + Hardware Integer Dot Products & 4-Row SIMD Register Blocking (`L110.A`)**:
   - **4-Row Register-Blocked `group_dot_u4_x4` & `quant_row_dot_x4` (Landed)**: `flm_simd::group_dot_u4_x4` and `flm_quant::matmul::quant_row_dot_x4` load each 8-lane `f32x8` activation chunk strictly once into a register and accumulate across 4 independent row accumulators (`acc0..acc3`) in parallel, cutting activation memory bandwidth by `4×` and breaking single-register FMA latency chains while preserving 100% bitwise-identical IEEE-754 parity (`0.0` ULP diff) with `quant_row_dot`.
   - **Dynamic `Q8_1` Activation Quantization + `dotPacked4x8EXT` / `dot4I8Packed` / `SDOT` / `I8MM` (`L110.A.1`–`L110.A.2`)**: Quantize input vector $x$ once per norm boundary into `block_q8_1` (`f16 d`, `f16 s = d * sum(qs)`, `int8[32] qs` = `36 B`) so dense `qmv_4bit` and MoE `gather_qmm_4bit` execute hardware 4×8-bit integer dot products (`VK_KHR_shader_integer_dot_product` `dotPacked4x8EXT`, WebGPU `dot4I8Packed`, ARM `vdotq_s32` / `vusmmla_s32`, x86 `vpdpbusd`) and apply floating-point scales only once per 32 elements (`8×` fewer ALU instructions per 32 weights).
2. **GPU Split-$K$ MLA Query Weight Absorption (`ID_MLA_ABSORB_Q`) & Absorbed Small-Batch Prefill (`L110.B`, Landed)**:
   - **Stage-0 GPU Query Absorption (`ID_MLA_ABSORB_Q`)**: `mla_absorb_q_kernel` (`crates/flm-ops/shaders/mla.tmpl.wgsl`) pre-projects `q_full[16, 192]` with `W_UK[h]` (`kv_b_weights`) into `sk_scratch.q_absorbed[16, 576]` (`concat(q_nope @ W_UK, q_rope)`) on the GPU immediately before `ID_MLA_DECODE_SPLITK` (`seq_len >= 256`).
   - **Zero-Expansion Compressed Latent Batch Scoring**: `MlaAttention::forward_batch` (`crates/flm-model/src/modules/mla/mod.rs`) bypasses `kv_b_proj.forward_batch` expansion (`[*, 512] -> [*, 4096]`) on both `kv_latents_batch` and `prior_latents` whenever `kv_b_lora.is_none() && num_tokens < MLA_CROSSOVER_QUERY_COUNT` (`170`), eliminating the $O(T^2/C)$ prior-history re-expansion bottleneck during chunked prefill and speculative verification.
3. **256-Element Hierarchical Super-Blocks (`Q4_K` = `4.50 bpw`) & Non-Linear `IQ4_NL` / `E8P` Lattice Codebooks (`L110.C`)**:
   - Standard `Affine4` (`group_size = 32` with `bf16` scale + `bf16` bias) carries `1.00 bpw` metadata overhead (`5.06 bpw` effective, `1,327,104 B`/expert). Adopting 256-element `Q4_K` super-blocks (`fp16 d`, `fp16 dmin`, 12-byte packed 6-bit sub-block scales/mins, 128-byte nibbles = `144 B` / 256 weights = `4.50 bpw`) shrinks each `edge0-8b` expert by `147,456 B` (`-11.1%`, saving **`413.4 MiB`** across `2,944` experts and fitting **+12.5% more hot experts** into the same `SlotPool` budget).
4. **Hybrid CPU `SDOT`/`I8MM`/`SME2` Cold MoE Execution over Unpinned `mmap` & Android `lmkd` / `VmPin` / PSI Fast-Path Guard (`L110.D` & `L110.H`)**:
   - **Bounded `VmPin` (`pin_user_pages`) Invariant**: On Android (`docs/android.md` §1.3.5), `vkImportMemoryHostPointerEXT` pins pages via `pin_user_pages()` (`VmPin`), rendering them unevictable by `kswapd`. Full `.flm` MoE shards are **never** imported via `vkImportMemoryHostPointerEXT` on Android; they remain unpinned `MAP_SHARED` + `MADV_RANDOM` mappings (`0` bytes `VmPin`, `0` bytes `AnonSwap`).
   - **Hybrid CPU Cold-Expert Offload (`op_offload_min_batch_size = 32`)**: When $M < 32$ and a routed expert misses in `Tier-1 SlotPool`, the CPU worker pool executes `mul_mat_id` (`NEON SDOT` / `I8MM` / `SME2`) directly over the unpinned `MAP_SHARED` `.flm` page cache (`6 KiB` activation/output transfer vs `1.266 MiB` weight upload = **`216×` less memory traffic** and zero `SlotPool` eviction churn) concurrently with GPU shared-expert and hot-expert execution.
   - **Native PSI (`/proc/pressure/memory`) + `VmPin` Polling**: Every `16` decode steps (`~250 ms`), the native worker samples `/proc/pressure/memory` (`some avg10`, `full avg10`) and `/proc/self/status` (`VmPin`, `RssAnon`, `VmSwap`), shedding `Tier-2` (`MADV_DONTNEED`) at `some avg10 >= 10%` and donating `Tier-1` superpages (`SlotPool::donate_superpage`) at `some avg10 >= 25%` or `full avg10 >= 5%` in `< 0.5 ms` before Android `lmkd` (`100 ms` poll loop) issues `SIGKILL`.
5. **Runtime Tile Repacking (`Q4_0_4_8` / `Q4_0_8_8`), Fused `Up+Gate+SwiGLU` (`glu_exps`), WY Chunkwise KDA Prefill (`chunk_size = 64`), `VK_KHR_push_descriptor` + `VkPipelineCache`, RoPE Context Shifting, and Top-$K$-First Lazy Grammar Sampling (`L110.E`–`L110.G`)**:
   - Interleave 4/8 weight rows at load time for `vusmmla_s32` / `SME2` / `AMX`; fuse `gate_proj + up_proj + SwiGLU` into a single `gather_swiglu_qmm_4bit` pass; replace serial $O(T)$ KDA prefill with `chunk_size = 64` WY matrix blocks; wire `vkCmdPushDescriptorSetKHR` + persistent `VkPipelineCache`; support `RoPE` delta rotation (`seq_shift`) for zero-prefill infinite context; and evaluate `Temperature -> Top-K -> Top-P -> Grammar` so grammar bitmasks only check the `<= 64` surviving top-$K$ tokens.
6. **Second-Pass `llama.cpp` + `ollama` (`HEAD` `llama_server.go` & `mlxrunner`) Full Parity Closure (`L110.I`–`L110.N`, [`docs/design/ollama_comparison.md` §9.6](ollama_comparison.md))**:
   - **True Packed `Bf16`/`Fp8E4m3`/`Q8_0`/`Q4_0` `GqaKvCache` + `gqa_ratio` Head-Group KV Sharing + Split-K GQA Decode + MMQ `dot4I8Packed` FlashAttention (`L110.I`)**: Eliminates the `Vec<f32>` expansion in `GqaKvCache::push`, wires `gqa_decode_bf16_kernel`/`gqa_decode_fp8_e4m3_kernel` + `Q8_0`/`Q4_0` block-quantized KV into `GqaAttention::record_decode` & `record_prefill`, shares each KV block across all `gqa_ratio` query heads (`8×` lower DRAM reads), and adds Split-K GQA decode.
   - **Real Neural `MtpDrafter` (`nextn.eh_proj`, `enorm`, `hnorm`, 1-Layer Decoder Block, `shared_head_norm`) (`L110.J`)**: Replaces the history/hash stub in `crates/flm-engine/src/speculative/drafters.rs:225-254` with real checkpoint execution for `blk.<N>.nextn.*` / `mtp.*`.
   - **Sampler Chain Reordering (`top_k -> temp -> top_p -> min_p -> grammar`), Speculative Grammar `Rollback(n)`, & Aho-Corasick `thinkingGrammar` (`L110.K`)**: Reorders `SamplingWorkspace::sample_token_step` (`crates/flm-engine/src/sampling/mod.rs:621-642`) so grammar masks evaluate only the $\le 40$ surviving `top_k` candidates (`~4,000×` fewer DFA evaluations), adds `ConstraintState::rollback(n)` for speculative rejection, and synthesizes Aho-Corasick `</think>` prefix DFAs (`thinkingGrammar`).
   - **Zero-Re-Prefill Context Shifting (`build_rope_shift` In-Place RoPE Delta Rotation), `SameBatch` Multimodal Guard, Two-Horizon SWA (`swaWindowSize` vs `swaMemorySize`), & Ring-Ordered Decode Mask Permutation (`gatherRingCols`) (`L110.L`)**: Rotates surviving cached keys (`64`-dim `k_pe` in `MlaKvCache`) in-place by $R(\theta, -\Delta)$ without re-prefilling, preserves atomic `SameBatch` vision spans, and permutes ring-ordered SWA masks on decode (`0` circular buffer copies).
   - **4D / Interleaved M-RoPE (`IMROPE` `sector % 3`), YaRN `mscale` + Ramp, Qwen3-VL `DeepStack` Visual Residual Injection, & 3-Phase `Fit -> Alloc -> Commit` Worst-Case Graph / `mmproj` Reservation (`L110.M`)**: Adds `IMROPE` modulo-3 interleaving + YaRN `mscale` to `rope.tmpl.wgsl`, injects `deepstack_visual_embeds[layer_idx]` into early decoder layers, and reserves worst-case vision/prefill/decode graphs + `mmproj_bytes + 1 GiB` headroom before committing GPU weights.
   - **Mobile SoC Accelerators (Adreno Vulkan `uniform_texel_buffer` L1 Texture Cache, Qualcomm Hexagon HTP `HVX`/`HMX`/VTCM Coprocessor, Arm `SMIDR_EL1` SMCU Thread Cap) & `qwen4_exp` Engram (`PLE` + `HCCount` + `QSA`) (`L110.N`)**: Routes weight reads through Adreno `TP/L1` via `texture_1d<u32>`, offloads `gather_qmv`/`flash_attn`/`kda` to Hexagon HTP over FastRPC DMA-BUF (`45–60%` lower power), caps `SME2` threads to `detect_num_smcus()`, and adds `qwen4_exp` Engram (`PLE` + `HCCount` + `QSA`).

---

### 3.14 Closing Remaining GPU Prefill & Decode Hot-Path Bypasses (`Track L117.C`)

#### 3.14.1 True GPU Multi-Token Prefill Routing (`M > 1`) Without `sync_from_device` Round-Trips (`L117.C.1`)

- **Identified Defect**: In `crates/flm-engine/src/prefill/mod.rs:161-215`, `use_single_token_gpu_steps` is only enabled when `tokens.len() == 1 || chunk == 1 || oracle.is_some()`. For standard multi-token prompts (`M > 1`), `prefill_tokens` calls `sync_from_device` (`:196`), executes `ChunkedPrefill::run` on the host CPU (`:199`), and copies state back via `sync_to_device` (`:214`). Furthermore, `ChunkedPrefill::run_gpu_batched` (`crates/flm-engine/src/prefill/chunked/mod.rs:289-425`) has zero callers.
- **Required Architecture**:
  - Route `M > 1` prefill on GPU-backed `Engine` instances directly through device-resident batched prefill (`mla_prefill_absorbed` + `kda_chunkwise_wy` + `gpu_batched_mlp`) without `sync_from_device` / `sync_to_device` host round-trips, and remove the uncalled `ChunkedPrefill::run_gpu_batched` stub.
  - Ensure all CPU prefill paths execute strictly under flat `flm_common::Parallelism` (`ACTIVE_PARALLEL_SCOPES` guard) with zero nested `std::thread::scope` ($16 \times 16 = 256$ thread) amplification.

#### 3.14.2 Single-Submission Stochastic GPU Sampling & Default `Class S` Single-Submit on WebGPU/UMA (`L117.C.2`)

- **Identified Defect**: `record_head` (`crates/flm-model/src/model/record/recorder/mod.rs`) unconditionally records greedy `argmax` into `cmd_primary`, and when sampling is stochastic (`temperature > 0` or `top_p < 1.0`), `dispatch_gpu_sampling` (`crates/flm-engine/src/state_machine/finalize.rs:47-161`) resets `cmd`, re-records penalty + Gumbel/top-$k$ sampling, and executes a second `submit_and_wait()`. Additionally, non-`Class S` streamed MoE performs 23 per-layer router `cmd.wait()` readbacks per token (`crates/flm-engine/src/state_machine/record/mod.rs:162-188`).
- **Required Architecture**:
  - Record stochastic penalty + top-$k$/top-$p$/Gumbel sampling directly into `cmd_primary` at the end of `record_head` when `!greedy_decode`, eliminating `dispatch_gpu_sampling`'s second GPU submission and second fence wait (`1` submission + `1` fence wait per token across both greedy and stochastic decode).
  - Default WebGPU (`wasm32`) and UMA streamed MoE decode to `Class S` single-submit (`StreamMode::SoftMiss` + `DeviceBatchedPrerouter`) whenever prerouter weights are present, collapsing 23 per-token router fence waits down to `1` fence wait per token.

### 3.15 Block-Diffusion (`DFlash` / `DSpark`), `MTP`, & Draftless Speculative Verification Under `Class S` MoE Streaming (`Track L120`)

See `docs/design/ollama_comparison.md §10` for the full architectural specification of the 3-tier speculative decoding hierarchy (`PromptLookupDrafter` $\to$ `MtpDrafter` $\to$ `DFlashDrafter` / `DSparkDrafter`), co-designed with `Class S` MoE `SlotPool` streaming (`crates/flm-engine/src/speculative/drafters.rs`, `crates/flm-engine/src/speculative/ev_controller.rs`, `crates/flm-model/src/modules/mtp/mod.rs`, `crates/flm-train/src/prerouter_trainer.rs`):

1. **Zero-Duplicate-Memory Target Embedding & `lm_head` Sharing (`L120.A.1`)**: `DFlash` and `DSpark` sidecars share the target model's device-resident `embed_tokens` and `lm_head` (`output.weight`) buffers directly in VRAM/UMA (`0 B` duplicated vocabulary storage; transformer block weights only: `~80–150 MiB` at `Q4_0` / `Affine4`), fusing multi-layer target hidden states (`dflash.target_layers`, typically $5$ tapped layers) via `fc` + `output_norm_enc` and predicting all $N \in [4, 16]$ draft block positions in a **single parallel non-causal forward pass** with cross-attention over `[ctx_features, block_features]` (plus `DFlash2` dynamic depthwise convolutions and `DSpark` low-rank bilinear Markov transition selector `dflash_selector_*` + `conf_min` confidence truncation, `L120.B.1`).
2. **Batched `Class S` MoE Expert-Union Verification ($M = 1 + N$) (`L120.D.1`)**: Verifying $M = 1 + N$ tokens in a single batched forward pass evaluates the union $\mathcal{U}_\ell(N) = \bigcup_{m=0}^{N} \text{TopK}(r_\ell(x_{t+m}))$ of active experts per MoE layer (`gather_qmm_small_m` for $M \le 8$ or CSR bucketed `gather_qmm` for $M = 9..17$). Because consecutive tokens in a syntactic block share $60\text{--}80\%$ of their top-$K$ experts ($|\mathcal{U}_\ell(N)| \approx 1.8 K\text{--}2.6 K \ll K(1+N)$), union verification amortizes NVMe `IoPool` reads and VRAM dequantization across all $1 + \text{accepted}$ tokens while quarantining draft-only expert loads in `SpeculativeSlotQuarantine` (`SlotPinClass::SpeculativeTransient`) so rejected tails never evict hot `WorkingSet` experts.
3. **Draft-Guided Asynchronous `IoPool` Prefetching & Confidence-Weighted `StreamMode::SoftMiss` (`L120.D.1`)**: Before launching target verification, the engine runs the lightweight `Prerouter` (`crates/flm-train/src/prerouter_trainer.rs`) on the $N$ drafted token embeddings $E(y_1), \dots, E(y_N)$ to issue `IoPool::submit_prefetch_batch` ahead of layer $0$, and scales `SoftMiss` shared-expert bypass tolerance monotonically with draft uncertainty ($1 - c_m$) so low-confidence tail positions never stall on cold NVMe reads while position $0$ (`x_t`) always executes exact routed experts.
4. **Dual-State Rollback Across Hybrid Attention (`GqaKvCache` / `MlaKvCache` + `KdaRecurrentState`) (`L120.D.1`)**: On partial acceptance $a < N$, KV caches roll back in $O(1)$ by rewinding `seq_len` to $t + 1 + a$, while linear/recurrent layers (`KdaRecurrentState` in `edge0-8b` / `edge0-35b`) restore the exact post-token-$a$ recurrent state $S_{t+a}$ from a $1 + N$ slot ring buffer captured during the parallel chunkwise WY step.
5. **Self-Hosted Throughput & Memory Kernel Suite (`L120.F.1`)**: Complements speculative decoding with `Fp8E4m3`/`Q8_0`/`Q4_0` KV cache quantization ($2\times\text{--}3.5\times$ KV memory reduction), `gqa_ratio` shared-memory KV tile broadcast in `mla_decode_splitk.tmpl.wgsl`, fused `gather_qmm_swiglu.tmpl.wgsl` (gate + up + SwiGLU in registers), `W4A8` integer dot products (`dot4I8Packed` / `SDOT`), and pre-grammar sampler ordering (`top-k` $\to$ `top-p` $\to$ `min-p` before `llguidance` mask evaluation) with $O(1)$ `ConstraintState::rollback(n)`.

---

## 4. Profiling gate & Test Verification Rigor

`just profile-decode` (added to the `justfile`) runs the decode benchmark under the counting allocator and a
Vulkan timestamp query pass, and writes `benchmarks_results.md` rows: allocations/token, GPU idle %, host wait
ms/token, prefetch hit rate. CI fails when allocations/token > 0 or GPU idle > the recorded baseline + 2 pp.
Numbers are appended, never edited (`conformance_and_benchmarks.md` honesty rules).

### 4.1 Five Anti-Tautology Test Verification Invariants

To prevent dormant or unwired optimizations from passing CI via synthetic or self-referential assertions, every performance and parity test in `crates/flm-*` MUST obey five hard invariants:

1. **No `state.force_cpu = true` in GPU Decode/Prefill Tests**: Any test asserting GPU zero-allocation decode, `per_layer_waits == 0`, or GPU batched prefill speedup MUST execute on a real device context (`state.force_cpu == false`). If no GPU ICD is present, the test returns `TestOutcome::SkippedEnvironment` rather than falling back to CPU and reporting `ok`.
2. **No `Model::zeros` in Numerical Parity or Speedup Tests**: All numerical parity and throughput benchmarks MUST use deterministic non-zero seeded weights (`Model::random(PARITY_SEED)`) and assert `assert_has_signal(&logits)` (`max_abs > 1e-4` and non-uniform distribution) so transposed, dropped, or zeroed projections cannot pass.
3. **No Closed-Form Arithmetic Formula Self-Comparisons**: Tests MUST NEVER assert dispatch reductions or memory bandwidth savings by comparing a closed-form arithmetic helper (`estimate_weight_bytes_read`, `estimate_decode_dispatches_with_lora`, `DispatchReductionReport::compute`) against itself or against a hardcoded constant. Dispatch counts and bytes read MUST be read from live `CommandStream::dispatch_count()` and `StreamingMetrics` hardware counters recorded during an actual forward pass.
4. **No Asymmetric Loop Counts or Hoisted Pre-Projections in Speedup Gates**: Comparative kernel benchmarks (such as `mla_decode_splitk` vs `mla_decode`) MUST execute both kernels for the exact same number of iterations and heads and include all required per-token query pre-projections (`preproject_mla_q_absorbed`) inside the timed region.
5. **End-to-End Entry-Point Reachability Proof**: Every optimization kernel (`ID_MLA_DECODE_SPLITK`, `ID_LORA_DOWN_BATCH`, `ID_QMV_LORA_EPILOGUE`, `ID_SAMPLE_REDUCE`, `ID_QMM_SMALL_M`, `ID_GATHER_QMM_SMALL_M`) and cache mechanism (`RadixKvCache::fork_snapshot`, `take_hot_state`, `stream_prefix_payload_chunks`) MUST have at least one integration test exercising it through a production entry point (`Engine::prefill`, `Engine::decode_step`, `Runtime::submit`, or `ChatApp::send`).

---

## 5. Sequencing

| Order | Item (TODO)                   | Why first                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ----- | ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1     | L75.G.1                       | `[memory]` config + `MemoryBudget` from `plan()`; deletes two of three slot-sizing paths                                                                                                                                                                                                                                                                                                                                                                    |
| 2     | L75.G.2                       | pressure → `shrink_to`; the only thing that keeps a 12 GiB phone from being killed under load                                                                                                                                                                                                                                                                                                                                                               |
| 3     | L75.G.3                       | Elastic `2 MiB` superpage `PagedArena` (`SlotPool` + `PagedKvCache` co-resident sub-slabs & donation)                                                                                                                                                                                                                                                                                                                                                       |
| 4     | L75.H.1                       | `DeviceResidencyLut` + `ReadbackRing<N>` + `device_token_state` 2-token pipelining; largest decode win                                                                                                                                                                                                                                                                                                                                                      |
| 5     | L75.H.2                       | hardcoded-value table (§0.1) → policy values                                                                                                                                                                                                                                                                                                                                                                                                                |
| 6     | L75.H.4                       | Head-cooperative Split-$K$ absorbed MLA decode (`mla_decode_splitk.tmpl.wgsl`) + fused LoRA epilogue                                                                                                                                                                                                                                                                                                                                                        |
| 7     | L75.I.1                       | Dual-regime multi-token execution (`qmm_small_m` for $M \in [2,8]$ + CSR expert-bucketed prefill $M\ge64$)                                                                                                                                                                                                                                                                                                                                                  |
| 8     | L75.I.2                       | Adapter-aware `(TokenId, AdapterSetDigest)` prefix CoW fork (`L72.F.6`) + `ArcSwap` registry                                                                                                                                                                                                                                                                                                                                                                |
| 9     | L75.I.3                       | tokenizer `encode_into_sink`                                                                                                                                                                                                                                                                                                                                                                                                                                |
| 10    | §2.7                          | one submission + one fence per token (delete `dispatch_gpu_sampling`); **prerequisite for row 4's 2-token pipelining** and needs no new kernel                                                                                                                                                                                                                                                                                                              |
| 11    | §2.8                          | every dispatched kernel becomes a `KernelRegistry` field; deletes the per-token `compile_mla_decode_splitk_kernels` call and its `Err(_) => None` downgrade                                                                                                                                                                                                                                                                                                 |
| 12    | §2.6 + §1.8                   | split `GpuDecodeState` by mutability (removes all 21 `acquire_mut` sites, deletes `cmd_finish`); `prefill_chunk`/`BUNDLE_BYTES`/`ChunkedPrefillPolicy` sizing bypasses                                                                                                                                                                                                                                                                                      |
| 13    | §3.4–§3.6                     | GPU prefill for $M \ge 2$ (delete `run_gpu_batched`), flat CPU parallelism (§3.5 steps 1–2 first), batched MLA/KDA projections                                                                                                                                                                                                                                                                                                                              |
| 14    | §3.7–§3.10                    | Cold-tail pruning & 2Q super-expert shield (§3.7), frontier summary (§3.8), zero-alloc CSR `MoeBatchScratch` + direct scatter-scale-add (§3.9, closed as `L83.A.10`, formerly `L86.A.2`; `crates/flm-model/src/modules/moe/batch.rs`), windowed LBA-ordered CSR streaming (§3.10.1, `L83.A.7`), intra-prefill lookahead (§3.10.2, `L83.A.8`), and Top-$p$ nucleus routing exploration (§3.10.3, `L83.A.9`)                                                  |
| 15    | §3.11.1–§3.11.6               | Zero-copy indirect gather (`gather_qmm_indirect`, §3.11.1) and shared-expert/router overlap with slot DMA (§3.11.2) — marked _exploratory, not scheduled_ (`L97.C.3`); soft-miss tail pruning (§3.11.3, `L83.A.9`), wave-scheduled double-buffered prefill (§3.11.4, `L83.A.7`), chunk-boundary lookahead (§3.11.5, `L83.A.8`), mixed-precision hot/cold expert tiers (§3.11.6, `L97.C.2`, formerly `L86.B.4`)                                              |
| 16    | §3.15 (`L120.A.1`–`L120.F.1`) | 3-tier speculative decoding (`PromptLookup` $\to$ `MTP` $\to$ `DFlash`/`DSpark` block-diffusion sidecars with zero-copy `embed_tokens`/`lm_head` sharing, `DSpark` Markov lattice selector + `conf_min` truncation), co-designed `Class S` MoE expert-union verification ($M=1+N$) + draft-guided `Prerouter` `IoPool` prefetch + dual-state `KdaRecurrentState` rollback, and self-hosted KV/kernel optimizations (`docs/design/ollama_comparison.md §10`) |

Rows 10–12 are ordered before row 13 deliberately: they are all `flm-engine`/`flm-ops`-local, each is verifiable
by a `grep` clause that holds even when the workspace does not build, and row 13 touches three crates at once.

Open questions: (1) With §1.6's co-resident KV sub-slabs inside every `2 MiB` superpage, `expert_cache_fraction` can default to `0.85` of `usable_device_bytes` because short/medium contexts ($L \le 27\text{k}$) draw zero extra superpages outside `SlotPool` — validate under `test_pressure_shrink_live`. (2) Whether `io_staging` on discrete GPUs should borrow 1–2 superpages from `PagedArena` rather than a separate `64 MiB` slab.

Previously-open questions now **closed** (do not reopen without superseding the section): who owns
`CommandStream` → §2.6; how the second submission for stochastic sampling is eliminated → §2.7; where kernels
are compiled and what happens when compilation fails → §2.8; when the GPU batched-prefill path is selected and
what the $M$ threshold is → §3.4; what replaces `std::thread::scope` → §3.5.

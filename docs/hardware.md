# Hardware: what we can test on, what we target, and the memory architecture (`flm`)

## 1. Scope

This document has two jobs, and confusing them is the failure mode it exists to prevent:

1. **§2 and §3** separate the **hardware this repository can actually measure on** from the **hardware it is
   designed for**. Everything in §2.2 is a measurement. Everything in §2.4 is a target.
2. **§4 onward** specify the memory architecture — UMA versus discrete, the staging protocol, memory
   policies and the slot pool — which is design and implementation, independent of which machine you are on.

Cross-references: DESIGN.md §1.6 for execution classes and host tiers, §6.8 and §7.3 for the memory model,
[`design/conformance_and_benchmarks.md`](design/conformance_and_benchmarks.md) §9.11 for the provenance
record any published number must carry, and TODO L11.2.

---

## 2. The hardware we can test on, and the hardware we target

### 2.1 The tier and class model (DESIGN §1.6)

Tiers describe **measured device memory available for weights**, never a marketing name. Classes describe
how experts are held.

| Class | Meaning                                                                                      | Memory bound          |
| ----- | -------------------------------------------------------------------------------------------- | --------------------- |
| **S** | Streamed MoE — routed experts on disk/OPFS, staged into a fixed `SlotPool` by LRU + prefetch | active set, not model |
| **R** | Resident MoE — every expert pinned in device memory; routing still gathers, nothing streams  | full model            |
| **D** | Dense — no routing, ordinary per-layer weights                                               | full model            |

| Tier   | Device memory for weights | Default class for `flm-8b`  | Representative hardware                                       |
| ------ | ------------------------- | --------------------------- | ------------------------------------------------------------- |
| **T0** | < 1.5 GiB                 | S, small pool               | Phones; browsers constrained by `maxStorageBufferBindingSize` |
| **T1** | 1.5 – 4 GiB               | S, large pool               | Integrated GPUs, high-end phones                              |
| **T2** | 4 – 8 GiB                 | S with near-total residency | Most discrete GPUs; `h → 1`, I/O path idle                    |
| **T3** | > 8 GiB                   | R, or D for dense models    | Workstations                                                  |

Class R is class S with a pool sized to hold every expert, so the LRU never evicts and the I/O path goes
quiet — one code path, two operating points (DESIGN §1.6.1).

> [!IMPORTANT]
> DESIGN §1.6.4 specifies a typed `ExecutionPlan` (`crates/flm-common/src/plan/execution.rs:19`,
> `ExecutionPlan::derive` at `:113` and `ExecutionPlan::derive_for_tier_override` at `:184`) paired with
> `FitPlan::solve` (`crates/flm-common/src/memory_budget/memory_budget_fit/mod.rs:886`) and canonical CLI/config
> settings (`CanonicalFitSettings`, `crates/flm-config/src/schema/fit_settings.rs:54`). Both the CLI
> (`flm inspect --plan`, `flm run --fit-print`, `flm serve` in `crates/flm-cli/src/backend/mod.rs`,
> `crates/flm-cli/src/backend/execution_plan.rs`, `crates/flm-cli/src/cmd/inspect.rs`) and the native Flutter
> FFI mount path (`crates/flm-ffi/src/mount/mod.rs`) derive and report `ExecutionPlan` (`class`, `tier`,
> `slot_pool`, `prefetch_depth`, prefill chunk size, KV budget, and refusal reason via `Error::PlanShortfall`)
> once at load rather than silently downgrading context or inferring tiers informally.

### 2.2 The hardware we can test on — measured

Primary verification and benchmarking runs on a physical Linux x86_64 workstation with a discrete RDNA2
Vulkan GPU alongside Mesa Lavapipe as a secondary software conformance ICD:

| Fact                | Value                                                                                                           | Command                                                          |
| ------------------- | --------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| System              | Linux x86_64 workstation (AMD Ryzen Threadripper PRO 7985WX 64C/128T, 8 CCDs, AVX-512)                          | `lscpu`                                                          |
| Logical cores       | `128` (`64` physical cores, `compute_workers = 32`, `gemv_workers = 16` default topology)                       | `nproc`                                                          |
| Host RAM            | `262987804 kB` (`250 GiB` DDR5)                                                                                 | `grep MemTotal /proc/meminfo`                                    |
| Toolchain           | `rustc 1.95.0 (59807616e 2026-04-14)`                                                                           | `rustc --version`                                                |
| **Primary GPU**     | `AMD Radeon Pro W6400 (RADV NAVI24)` (`0x1002:0x7422`), kind **`Discrete`**                                     | `cargo run --release --example devices -p gpu-compute`           |
| Vulkan driver / API | Mesa `26.1.6` RADV (`DRIVER_ID_MESA_RADV`), Vulkan `1.4.354`                                                    | `vulkaninfo --summary`                                           |
| Discrete VRAM + GTT | `4,278,190,080 B` (`4 GiB` GDDR6, `256 MiB` visible BAR) + `134,649,753,600 B` (`125 GiB` GTT over PCIe 4.0 x4) | `/sys/class/drm/card*/device/mem_info_{vram,vis_vram,gtt}_total` |
| Push constants      | `256` bytes                                                                                                     | `cargo run --release --example devices -p gpu-compute`           |
| Max workgroup size  | `[1024, 1024, 1024]`, `1024` invocations                                                                        | same command                                                     |
| Max workgroup count | `[4294967295, 65535, 65535]`                                                                                    | same command                                                     |
| Descriptor bindings | `8388606` storage, `8388606` uniform                                                                            | same command                                                     |
| Secondary ICD       | `llvmpipe (LLVM 21.1.8, 256 bits)`, kind **`Cpu`** (Mesa Lavapipe software conformance)                         | same command (`[1]`)                                             |
| Headless browser    | `Google Chrome 158.0.8127.36` (Dawn/ANGLE Vulkan WebGPU on `AMD Radeon Pro W6400`)                              | `google-chrome --version`                                        |

All commands above were run in the repository root on `2026-11-23`.

**Measured 5-checkpoint summary on the Linux x86_64 workstation above (`2026-11-23`, `target/release/flm bench <dir> --backend {vulkan,wgpu,cpu} --tokens {64,32} --warmup-tokens {8,4} --profile-tokens {8,4|0} --json`, full table in [`roadmap/TODO_benchmarks.md`](roadmap/TODO_benchmarks.md) §N):**

| Checkpoint                      | Vulkan (`AMD Radeon Pro W6400`)                                                                                                                                         | WebGPU (`wgpu` over RADV)                                                                    | Host CPU (`Threadripper PRO 7985WX`)                 |
| :------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------- | :--------------------------------------------------- |
| `models/qwen3.5-0.8b`           | `134.91 tok/s` decode (`pp128: 1,171.78`, `p50: 7.44 ms`, `499.1 MB` GPU)                                                                                               | `78.12 tok/s` decode (`p50: 12.77 ms`, `499.2 MB` GPU)                                       | `79.71 tok/s` decode (`216.86` pp, `789.8 MB` RSS)   |
| `models/qwen3.5-2b`             | `50.87 tok/s` decode (`pp128: 530.81`, `p50: 19.69 ms`, `1,161.0 MB` GPU)                                                                                               | `21.07 tok/s` decode (`p50: 21.96 ms`, `1,160.9 MB` GPU)                                     | `70.54 tok/s` decode (`216.29` pp, `1,220.0 MB` RSS) |
| `models/gemma-4-e2b-it-4bit`    | `48.76 tok/s` decode (`pp128: 428.05`, `p50: 20.28 ms`, `2,658.8 MB` GPU)                                                                                               | `49.25 tok/s` decode (`p50: 20.69 ms`, `2,659.1 MB` GPU)                                     | `67.81 tok/s` decode (`227.78` pp, `1,403.0 MB` RSS) |
| `models/edge0-8b`               | `40.76 tok/s` GTT (`tg64: 42.11`, `pp512: 49.93`, `p50: 24.46 ms`, `4,538.2 MB` GPU, `1,054.7 MB` RSS); `Class S` `1024s`: `12.71 tok/s` (`h=86.49%`, `1,996.4 MB` GPU) | `32.22 tok/s` `SoftMiss` (`368s`, `p50: 29.04 ms`, `1,121.2 MB` GPU) / `8.38 tok/s` `Verify` | `22.17 tok/s` decode (`72.26` pp, `3,474.3 MB` RSS)  |
| `models/edge0-35b` (`4` shards) | `13.70 tok/s` GTT+LoRA+prerouter (`15.23` pp, `p50: 72.23 ms`, `20,084.0 MB` GPU, `2,398.8 MB` RSS); `Class S` `896s`: `2.48 tok/s` (`h=66.92%`, `3,560.2 MB` GPU)      | n/a (see `Class S` Vulkan)                                                                   | `12.09 tok/s` decode (`31.71` pp, `10,333.3 MB` RSS) |

**Discrete VRAM + GTT execution mechanics verified on `AMD Radeon Pro W6400 (RADV NAVI24)`:**

- **Two-phase spine-first upload + GTT spillover (`crates/flm-model/src/model/graph_weights/mod.rs:217-285`)**: Phase 1 uploads 100%-active spine weights (norms, attention, routers, shared experts, embeddings, `lm_head`, Gemma-4 PLE) into fast on-card GDDR6 VRAM; Phase 2 fills remaining VRAM with early MoE layers and spills trailing MoE expert tables into host-visible GTT so `edge0-8b` (`4.2 GiB`) and 4-shard `edge0-35b` (`18.17 GiB` base shards) execute end-to-end on a 4 GiB card without OOM.
- **Single-source `bf16x2` `packed_sb`, lazy coalesced MLA, & embedded `qmv_packed_lora` (`L180.A`)**: `QuantScaleBiasBuffers::PackedBf16x2` (`crates/flm-model/src/model/graph_weights/quant/mod.rs:397`, `crates/flm-model/src/model/graph_weights/quant/stacked.rs:493`) eliminates widened `f32` `scales`/`biases` buffers on GPU `Affine4`, `LazyMlaKvBDense` (`crates/flm-model/src/model/graph_weights/attention.rs:27`) defers dense `kv_b` materialization until expanded prefill (`T >= 170`) with coalesced `W_UV` loads (`crates/flm-ops/shaders/include/mla_dense_uv_core.tmpl.wgsl:44`), `qmv_packed_lora` is embedded at build time (`crates/flm-ops/build.rs:263`), and `GraphWeights::device_bytes()` (`crates/flm-model/src/model/graph_weights/mod.rs:412`) tracks exact GPU residency.
- **`VK_EXT_memory_priority`, double-buffered staging, & multi-shard `O_DIRECT` (`L180.D`)**: `MemoryPriority` / `MemoryPriorityScope` (`crates/gpu-compute/src/device/mod.rs:205`, `crates/gpu-compute/src/vulkan/heap/mod.rs`) tags spine/KV allocations `High` (`crates/flm-engine/src/stream_init/post_preload.rs:255`) and ephemeral `SlotPool` buffers `Low` (`crates/flm-stream/src/slots_policy.rs:140`); double-buffered `StagingPool` (`crates/gpu-compute/src/vulkan/buffer/staging/mod.rs:400`) and unmapped discrete `UploadTimelineGate` (`crates/flm-stream/src/slots.rs:210`) synchronize PCIe transfers; and `DirectIoReader` (`crates/flm-stream/src/direct_io/mod.rs:205`, `crates/flm-stream/src/direct_io/shards.rs:35`) performs sector-aligned single- and multi-shard `O_DIRECT` reads.
- **Expanded `DecodeReplayCache` (`L180.C`)**: `crates/flm-engine/src/decode/replay/mod.rs` and `crates/flm-engine/src/decode/replay/indirect.rs` cover `KvLayout::Ring` across `F32`/`Bf16`/`Fp8E4m3`/`Q4_0`, `Bf16`/`Fp8E4m3` MLA dynamic Split-K and DSA, stochastic `INDIRECT_SEED` sampling, `MultiChunkSlotPool`, and hybrid `KDA + MLA-Q4 + MoE` decode with adapter-switch invalidation (`invalidate_replay_for_adapter_switch`).

**Verified mobile UMA devices (when physically attached over USB):**

- **Google Pixel 9 Pro (`caiman`, Tensor G4, Arm `Mali-G715 MC7` `subgroup_size = 16`, 16 GB LPDDR5X, Android 17)**: Measured on-device MPRs committed under [`benches/mpr/gpu_mobile_uma_edge0_8b_pixel9pro_mpr.json`](../benches/mpr/gpu_mobile_uma_edge0_8b_pixel9pro_mpr.json) and [`benches/mpr/gpu_ops_roofline_pixel9pro_mali_g715.txt`](../benches/mpr/gpu_ops_roofline_pixel9pro_mali_g715.txt) (`edge0-8b` Class S `6.35 tok/s`, 82-op `CoopMat16` roofline, and `GraphicsOrDmaBuf` UMA accounting; see [`android.md`](android.md) §1.3).
- **Google Pixel Fold (Tensor G2, Arm `Mali-G710`, 12 GB UMA)**: Verified Android Mali UMA integration target alongside Pixel 9 Pro.
- **Apple iPhone 16 Pro (`A18 Pro`, 8 GB UMA, MoltenVK over Metal)**: Verified on physical hardware for 9/16-of-RAM Jetsam footprint budgeting, `F_NOCACHE` preload, and app integration; dedicated throughput MPR remains `[Pending iPhone 16 Pro MPR]`.

> [!NOTE]
> Headless GitHub Actions CI runners (`ubuntu-latest`) have no physical GPU and select Mesa
> Lavapipe via `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json` or
> `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`. On the Linux discrete-GPU workstation above, the
> default loader selects `[0] AMD Radeon Pro W6400 (RADV NAVI24)` (`Discrete`); pass `VK_DRIVER_FILES` only
> when intentionally cross-checking against Lavapipe.

### 2.3 The Lavapipe caveat

> [!CAUTION]
> **Mesa Lavapipe (`llvmpipe`) is a software rasteriser. A Lavapipe number is a CPU number wearing a
> Vulkan API.** On headless CI runners (and when pinned via `VK_DRIVER_FILES`), it executes
> compute shaders with LLVM-generated host code. It is the correct tool for one job and the wrong tool for
> another:
>
> | Use Lavapipe for                                                                   | Never use Lavapipe for                                          |
> | ---------------------------------------------------------------------------------- | --------------------------------------------------------------- |
> | Correctness: a second independent Vulkan implementation cross-checking our kernels | Throughput, latency, tok/s, bandwidth, or any timing comparison |
> | Shader compilation and validation-layer coverage                                   | Occupancy, subgroup-width, or memory-coalescing conclusions     |
> | Catching descriptor and binding logic errors                                       | Descriptor _limit_ pressure — it advertises 1,000,000 bindings  |
> | Proving a streaming path is wired end to end                                       | Proving the streaming path is fast enough                       |
> | Exercising the class-S / class-R equivalence test                                  | Deciding a slot-pool size or a prefetch depth                   |
>
> Two specific traps to verify in every provenance record:
>
> 1. **`ExecutionPath::Gpu` alone does not distinguish hardware Vulkan from Lavapipe.** Runtime execution
>    distinguishes `GpuVulkan`, `WebGpu`, and `CpuReference` (`crates/flm-runtime/src/backend/mod.rs`), while
>    the benchmark provenance enum has `Gpu` and `CpuReference` (`crates/flm-cli/src/cmd/bench/types.rs`) and
>    maps `BackendKind::Vulkan` to `ExecutionPath::Gpu` (`crates/flm-cli/src/cmd/bench/provenance.rs`). Always
>    inspect `vulkan_driver_name` (e.g. `AMD Radeon Pro W6400 (RADV NAVI24)` or `Mali-G715 MC7` vs `llvmpipe`)
>    and `DeviceInfo::kind` (`Cpu`) in the same record, and note that `flm bench {tiers, stream-moe, scheduler, moe-prefetch, browser}`
>    reject software Vulkan unless explicit synthetic opt-in is passed (`L179.E`).
> 2. **`FLM_REQUIRE_GPU=1` is set on both physical GPU runs and the Lavapipe CI job** (`.github/workflows/ci.yml`).
>    That flag prevents vacuous skipping when no Vulkan ICD is installed; Lavapipe satisfies it for correctness CI.
>
> Every published tok/s, ms, GB/s or watt figure must come from an executed run on the named physical device
> with command and date recorded (LOOP.md §5.5). Unmeasured hardware cells remain `[Pending Apple Silicon]`,
> `[Pending High-VRAM Discrete GPU]`, `[Pending Qualcomm Adreno Handset]`, or `[Pending iPhone 16 Pro MPR]`.

### 2.4 The hardware we target — measured and pending matrix

| Target                                     | Tier  | Class                        | Backend                         | Status                                                                                                                                                                                                                  |
| ------------------------------------------ | ----- | ---------------------------- | ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Discrete AMD RDNA2 (`Radeon PRO W6400`)    | T1–T2 | D, S, and R (+ GTT spill)    | Vulkan 1.4, Mesa 26.1.6 RADV    | **Measured** on Linux x86_64 workstation across all 5 local checkpoints (`qwen3.5-0.8b`, `qwen3.5-2b`, `gemma-4-e2b-it-4bit`, `edge0-8b`, `edge0-35b`) — see [`roadmap/TODO_benchmarks.md`](roadmap/TODO_benchmarks.md) |
| Discrete NVIDIA RTX / AMD RDNA3–4 (16–32G) | T3    | S, then full-VRAM R          | Vulkan, native driver           | **[Pending High-VRAM Discrete GPU]**                                                                                                                                                                                    |
| Apple Silicon M-series (UMA)               | T2–T3 | S, then R when it fits       | MoltenVK over Metal             | **[Pending Apple Silicon]**                                                                                                                                                                                             |
| Apple iPhone 16 Pro (`A18 Pro` UMA)        | T0–T1 | D and S (`F_NOCACHE`)        | MoltenVK over Metal             | Functionally verified on physical device; throughput MPR **[Pending iPhone 16 Pro MPR]**                                                                                                                                |
| Android Arm Mali (`Pixel 9 Pro` / `Fold`)  | T0–T2 | D and S (`GraphicsOrDmaBuf`) | Vulkan via `cargo-ndk`          | **Measured** on Pixel 9 Pro (`Mali-G715 MC7`, `benches/mpr/*pixel9pro*`) and verified on Pixel Fold (`Mali-G710`)                                                                                                       |
| Android Qualcomm Adreno / Hexagon          | T0–T2 | S, small/medium pool         | Vulkan + optional HTP           | **[Pending Qualcomm Adreno Handset]**                                                                                                                                                                                   |
| Browser / WebGPU                           | T0–T1 | D and S (`OpfsSource`)       | `gpu_compute::wgpu` over WebGPU | **Verified & measured** in headless Chrome `158` on `AMD Radeon Pro W6400` (`just test-web`, Playwright, `flm bench browser`)                                                                                           |
| Host CPU SIMD (`Threadripper PRO 7985WX`)  | n/a   | D, S, or R                   | `flm-cpu-kernels` + `flm-simd`  | **Measured** across AVX2/AVX-512 VNNI & all 5 local checkpoints (plus Arm Tensor G4 CPU on Pixel 9 Pro)                                                                                                                 |
| Lavapipe software Vulkan                   | n/a   | S or D                       | Vulkan, `lvp_icd.json`          | **Measured** — correctness/conformance only in CI and cross-checks, per §2.3                                                                                                                                            |

The `build-android-app` CI job compiles `aarch64-linux-android` and packages the 16 KiB page-aligned APK on
every push; on-device Android Mali, iOS A18 Pro, and discrete RADV Vulkan suites run directly against
attached physical hardware.

---

## 3. What transfers from software Vulkan (Lavapipe), and what does not

When validating under Mesa Lavapipe in headless CI (as opposed to the physical `AMD Radeon Pro W6400` or
`Mali-G715` targets in §2.2), apply the following transferability rules:

| Finding on this host                         | Transfers to real hardware?                                                                                                                                                                                |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A kernel produces the wrong numbers          | **Yes.** Arithmetic is arithmetic; a parity failure here is a parity failure everywhere                                                                                                                    |
| A kernel produces the right numbers          | **Mostly.** Reassociation and subgroup width differ, which is what the §9.3 tolerances cover                                                                                                               |
| A missing barrier / race                     | **Partly.** Lavapipe's scheduling hides races that real hardware exposes; it never invents one. A pass here is weak evidence, a failure is strong                                                          |
| A descriptor-count or binding-layout error   | **Yes** for logic errors, **no** for limits — Lavapipe reports 1,000,000 bindings and will not enforce the MoltenVK 8-slot limit. `scripts/check_descriptor_count.py` exists for exactly this reason       |
| A workgroup size above a real device's limit | **No.** Lavapipe allows 1024 invocations; WebGPU allows 256. `scripts/check_workgroup_size.py` is the gate                                                                                                 |
| Peak host RSS                                | **Yes**, modulo allocator differences. It is a host-side property                                                                                                                                          |
| Peak device bytes                            | **Partly.** The allocation _sizes_ transfer; the heap behaviour does not, because Lavapipe has no separate device heap                                                                                     |
| Any latency, throughput or bandwidth figure  | **No.** Not as an absolute, and not as a ratio between two kernels — the relative cost of a memory-bound and a compute-bound kernel is completely different on a software rasteriser                       |
| `h`, the expert-cache hit rate               | **Partly.** `h` is a function of the routing pattern and the pool size, both of which are device-independent; the _latency consequence_ of a miss is not. See `design/conformance_and_benchmarks.md` §9.13 |
| Whether `UnifiedDeviceLocal` is selected     | **No.** Every memory type is host-visible on Lavapipe, so the fallback logic in §7.1 is never exercised here                                                                                               |

---

## 4. Architectural overview (docs/design/numerics_and_quant.md §6.8, docs/design/gpu_and_streaming.md §7.3, TODO L11.2)

ferrisLM is architected for bounded memory and high inference throughput across both Unified Memory
Architecture (UMA) systems — Apple Silicon, Android SoCs — and discrete GPU systems on Linux and Windows
with PCIe NVIDIA, AMD or Intel devices.

```text
+---------------------------------------------------------------------------------------------------+
|                                  Hardware Memory Architectures                                    |
+---------------------------------------------------------------------------------------------------+
|                                                                                                   |
|  [UMA Fastpath (Apple / Android / ReBAR)]        [Discrete PCIe GPU Path (NVIDIA / AMD / Intel)]  |
|                                                                                                   |
|  +-------------------------------------+         +---------------------+   +-------------------+  |
|  |     Shared Physical System DRAM     |         |  Host System RAM    |   |  Discrete VRAM    |  |
|  |   (`UnifiedDeviceLocal` Memory)     |         |  (`Upload` Memory)  |   | (`Device` Memory) |  |
|  +-------------------------------------+         +---------------------+   +-------------------+  |
|                     ▲                                       ▲                        ▲            |
|                     │ Direct I/O (O_DIRECT)                 │ Direct I/O             │ vkCmdCopy- |
|                     │ pread (F_NOCACHE)                     │ pread                  │ Buffer     |
|                     ▼                                       ▼                        ▼            |
|  +-------------------------------------+         +---------------------+             │            |
|  |             NVMe Flash              |         |     NVMe Flash      |             │            |
|  +-------------------------------------+         +---------------------+             │            |
|                     │                                       │                        │            |
|                     │ Zero-Copy GPU Compute                 │                        │            |
|                     ▼                                       └────────────────────────┘            |
|  +-------------------------------------+                                                          |
|  |          GPU Compute Shaders        |                                                          |
|  |    (Direct read from unified slot)  |                                                          |
|  +-------------------------------------+                                                          |
+---------------------------------------------------------------------------------------------------+
```

> [!NOTE]
> Direct I/O (`O_DIRECT` + lock-free `BouncePagePool` on Linux/Android, `fcntl(F_NOCACHE)` and load-time
> `BulkLoadPageCacheBypass` in [`crates/flm-safetensors/src/page_cache_bypass.rs`](../crates/flm-safetensors/src/page_cache_bypass.rs)
> on macOS/iOS, and `FILE_FLAG_NO_BUFFERING` + `seek_read` on Windows) is implemented in `DirectIoReader`
> ([`crates/flm-stream/src/direct_io/mod.rs`](../crates/flm-stream/src/direct_io/mod.rs)), covering both
> single-file (`DirectIoReader::open`) and multi-shard `(ShardIdx, offset)` checkpoints
> (`DirectIoReader::open_sharded`, `open_dir_with_quant`, `coalesce_contiguous_shard_ranges` in
> `crates/flm-stream/src/direct_io/shards.rs`, wired into engine streaming at `crates/flm-engine/src/stream_init.rs`)
> alongside page-safe inner-rounded `MADV_DONTNEED` eviction (`crates/flm-safetensors/src/advise.rs`) and
> `SlotPool::write_slot_with` with explicit `vkFlushMappedMemoryRanges` cache flushes on non-coherent UMA heaps
> (`VulkanSlotPool` in `crates/flm-stream/src/slots.rs`, `L172.A.5`). Run `flm bench --direct-io` to measure live
> Direct I/O versus `mmap` throughput and `rss_file_delta_bytes` on the current storage device (DESIGN §1.5).

---

## 5. UMA versus discrete memory matrix

| Architectural trait         | Unified Memory Architecture (UMA)                                                                                                      | Discrete GPU Architecture (PCIe VRAM)                                                            |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| **Representative hardware** | Apple Silicon (M1–M4, A18 Pro), Google Tensor (Mali), Qualcomm Snapdragon (Adreno), AMD APUs                                           | AMD Radeon PRO / RX (RADV), NVIDIA GeForce RTX 30/40/50, Intel Arc                               |
| **Physical memory**         | Single shared DRAM pool for CPU and GPU                                                                                                | Separate host RAM (DDR4/DDR5 + GTT) and on-card VRAM (GDDR6/GDDR6X/HBM)                          |
| **Vulkan memory flags**     | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT`                                                                                        | `DEVICE_LOCAL` (VRAM) vs `HOST_VISIBLE \| HOST_COHERENT` (host RAM / GTT)                        |
| **ferrisLM memory policy**  | `MemoryPolicy::UnifiedDeviceLocal`                                                                                                     | `MemoryPolicy::Upload` (staging) + `MemoryPolicy::Device` (compute VRAM, `MemoryPriority` hints) |
| **Upload strategy**         | `UploadStrategy::DirectUnified`                                                                                                        | `UploadStrategy::StagingBufferCopy`                                                              |
| **Transfer mechanism**      | Direct I/O (`pread` with `F_NOCACHE` / `O_DIRECT`) directly into a persistently mapped [`SlotPool`](../crates/flm-stream/src/slots.rs) | Direct I/O into double-buffered `StagingPool`, then `vkCmdCopyBuffer` across PCIe                |
| **Command buffer overhead** | Zero-copy command recording; memory immediately visible to the GPU                                                                     | Recorded transfer copy synchronized via `UploadTimelineGate` timeline semaphores                 |
| **Queue concurrency**       | Single compute queue (Apple MoltenVK) or a shared family                                                                               | Asynchronous transfer queue (`has_async_transfer`) overlapping compute                           |
| **Peak bandwidth (vendor)** | 100–800 GB/s (unified memory bus, vendor specification range)                                                                          | Host→GPU PCIe: 8–64 GB/s; VRAM→compute: 128–2,000+ GB/s (vendor spec range)                      |

> [!WARNING]
> **The "peak bandwidth (vendor)" row states vendor-published bus specification ranges, not measured kernel
> throughput.** For measured kernel and end-to-end throughput on physical hardware (`AMD Radeon Pro W6400`
> RADV Vulkan and `Google Pixel 9 Pro` `Mali-G715 MC7`), see
> [`roadmap/TODO_benchmarks.md`](roadmap/TODO_benchmarks.md); unattached families remain
> `[Pending High-VRAM Discrete GPU]`, `[Pending Apple Silicon]`, and `[Pending Qualcomm Adreno Handset]`.
> The `~10 MB/s` uncached CPU read figure quoted in §7.1 for Android remains **[Unverified]** as an
> architectural rule of thumb rather than a repository measurement.

---

## 6. Discrete GPU staging buffer protocol

On discrete GPUs without full Resizable BAR (or when unmapped `DEVICE_LOCAL` slots are used), GPU compute
shaders reading `DEVICE_LOCAL` memory run at on-card VRAM bandwidth, whereas reading across PCIe from host
GTT memory runs at PCIe link bandwidth. To sustain high throughput and bounded memory, ferrisLM uses a
two-stage asynchronous upload pipeline backed by a double-buffered `StagingPool`
(`crates/gpu-compute/src/vulkan/buffer/staging/mod.rs:400`).

```mermaid
sequenceDiagram
    autonumber
    participant NVMe as NVMe Storage
    participant Staging as Host Staging Arena (MemoryPolicy::Upload)
    participant Transfer as Transfer Queue (vkCmdCopyBuffer)
    participant VRAM as Device VRAM Slots (MemoryPolicy::Device)
    participant Compute as Compute Queue (vkCmdDispatch)

    NVMe->>Staging: 1. Direct I/O Read (pread O_DIRECT)
    Note over Staging: Persistently-mapped buffer; automatic cache flush if non-coherent
    Staging->>Transfer: 2. Record cmd.copy_buffer(src_staging, dst_vram, size)
    Transfer->>VRAM: 3. Hardware DMA Transfer across PCIe Bus
    Transfer-->>Compute: 4. Signal Timeline Semaphore (VK_KHR_timeline_semaphore)
    Compute->>VRAM: 5. Execute Compute Shaders (QMV / MLA / SwiGLU) at Peak VRAM Bandwidth
```

### 6.1 Protocol steps

1. **Host read into the staging ring (`MemoryPolicy::Upload`).**
   - The I/O worker thread reads the 4-bit quantized expert bundle (`ExpertBundleRef`) from single- or
     multi-shard storage via `DirectIoReader` (`crates/flm-stream/src/direct_io/mod.rs:205`) or `ExpertStore`
     into the persistently mapped double-buffered `StagingPool`.
   - When the host-visible memory type is non-coherent, `HeapInner::flush_range`
     ([`crates/gpu-compute/src/vulkan/heap/inner.rs:286`](../crates/gpu-compute/src/vulkan/heap/inner.rs)) invokes
     `vkFlushMappedMemoryRanges` across the combined write span so writes are visible to GPU DMA engines.

2. **PCIe DMA transfer (`vkCmdCopyBuffer`).**
   - The transfer command list records `cmd.copy_buffer(&src_staging, &dst_vram, bytes)` or
     `cmd.copy_buffer_offsets(...)`, which lowers to `vkCmdCopyBuffer` against the suballocated slot offsets.

3. **Asynchronous queue synchronisation.**
   - When an independent transfer queue family is available (`DeviceInfo::has_async_transfer`,
     [`crates/gpu-compute/src/vulkan/context/info.rs:191`](../crates/gpu-compute/src/vulkan/context/info.rs)), transfer
     commands submit to that queue (`crates/gpu-compute/src/vulkan/buffer/staging/independent.rs:23`,
     `crates/gpu-compute/src/vulkan/command/sync.rs:457`) with a `VK_KHR_timeline_semaphore` signal value _V_
     tracked through `UploadTimelineGate` (`crates/flm-stream/src/slots.rs:210`).
   - The compute queue waits on _V_ before executing layer _l_, overlapping PCIe staging of upcoming layers
     with active shader execution.
   - Without timeline semaphores, `vkCmdPipelineBarrier` synchronises `VK_PIPELINE_STAGE_TRANSFER_BIT`
     writes against `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT` reads.

4. **Compute kernel execution.**
   - Kernels in [`flm-ops`](../crates/flm-ops) execute against device-local VRAM bindings (with
     single-source `bf16x2` `packed_sb` on `Affine4` weights and `MemoryPriority::High` on permanent spine
     and KV allocations, `MemoryPriority::Low` on ephemeral `SlotPool` pages).

> [!NOTE]
> The discrete staging, timeline-semaphore chaining, `VK_EXT_memory_priority`, and multi-shard `O_DIRECT`
> paths are verified directly on physical `AMD Radeon Pro W6400 (RADV NAVI24)` (`FLM_REQUIRE_GPU=1` across
> `gpu-compute`, `flm-stream`, and `flm-engine`). Under Mesa Lavapipe in headless CI, steps 2 and 3 still
> degenerate to host memory because Lavapipe exposes no separate device-local heap or transfer queue.

---

## 7. Vulkan memory policy and abstraction layers

### 7.1 Memory policy configuration

[`MemoryPolicy`](../crates/gpu-compute/src/vulkan/heap/mod.rs) (`crates/gpu-compute/src/vulkan/heap/mod.rs:37`) has four variants:

- **`MemoryPolicy::Device`** — selects `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` (chained with
  `VkMemoryPriorityAllocateInfoEXT` from `MemoryPriorityScope`, `crates/gpu-compute/src/vulkan/heap/mod.rs`,
  when `VK_EXT_memory_priority` is advertised). Unmapped outside the BAR aperture on discrete GPUs; spills
  to GTT when on-card VRAM is full during Phase 2 weight upload (§2.2).
- **`MemoryPolicy::Upload`** — selects `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT`, preferring `HOST_COHERENT_BIT`
  and `DEVICE_LOCAL_BIT` where Resizable BAR exposes it. Persistently mapped for zero-copy suballocated host
  slices (`with_slice` / `with_mut_slice`, `crates/gpu-compute/src/vulkan/buffer/mod.rs`).
- **`MemoryPolicy::Readback`** — selects `HOST_VISIBLE_BIT` with `HOST_CACHED_BIT` priority. Avoids
  write-combined/uncached CPU stalls when reading routing indices or sampler logits (commonly quoted around
  `~10 MB/s` on mobile SoCs; **[Unverified]** per §5).
- **`MemoryPolicy::UnifiedDeviceLocal`** — prefers `DEVICE_LOCAL_BIT | HOST_VISIBLE_BIT`. The fast path on
  Apple Silicon, Android UMA (`Mali-G715` / `Mali-G710`), and discrete GPUs with full ReBAR/SAM; falls back
  to `MemoryPolicy::Upload` when only a small `256 MiB` BAR aperture is available.

### 7.2 Resizable BAR (ReBAR) / Smart Access Memory (SAM)

On PCIe Gen4+ systems with AMD SAM or NVIDIA ReBAR enabled in firmware:

- When the full VRAM pool is exposed with both `DEVICE_LOCAL_BIT` and `HOST_VISIBLE_BIT`,
  `MemoryPolicy::UnifiedDeviceLocal` acquires VRAM-backed host-visible memory and uses the direct mapped
  write path without an intermediate staging copy.
- When only a `256 MiB` visible BAR window is exposed (as on the `AMD Radeon Pro W6400` configuration in
  §2.2, `mem_info_vis_vram_total = 268,435,456 B`), large `Device` heaps take the asynchronous staging
  protocol in §6 while preserving `256 MiB` BAR space for small host-visible rings. Full-pool 16–32 GB
  ReBAR throughput comparison remains **[Pending High-VRAM Discrete GPU]**.

---

## 8. Stream slot pool integration

[`SlotPool`](../crates/flm-stream/src/slots.rs) (and [`MultiChunkSlotPool`](../crates/flm-stream/src/multi_chunk_slots.rs)
when per-binding limits require splitting) manages resident GPU expert memory.

```rust
// crates/flm-stream/src/slots.rs:373
pub fn from_options(device: &dyn ComputeDevice, options: &StreamOptions) -> Result<Self> {
    Self::from_options_with_slot_size(device, options, BUNDLE_BYTES)
}
```

- **Upload strategy selection** — `UploadStrategy::DirectUnified` selects
  `MemoryPolicy::UnifiedDeviceLocal`; `UploadStrategy::StagingBufferCopy` pairs unmapped discrete `Device`
  slots (tagged `MemoryPriority::Low` in `crates/flm-stream/src/slots_policy.rs:140`) with staged DMA and
  `UploadTimelineGate`. `UploadStrategy` is defined at `crates/gpu-compute/src/caps.rs:28`.
- **Trap T8 overflow allocation** — `SlotPool` reserves an additional zeroed slot at index `num_slots`,
  returned by `overflow_slot()` (`crates/flm-stream/src/slots.rs:454`). Missing or evicted experts map to it,
  so speculative lookahead and `StreamMode::SoftMiss` never corrupt compute state or fault out of bounds.
- **Persistent mapping guard** — `SlotPool::is_mapped()` (`crates/flm-stream/src/slots.rs:935`) reports
  whether the backing buffer is host-accessible. Direct host access against an unmapped `Device` slot returns
  the typed error `StreamError::MemoryNotMapped(slot)` (`crates/flm-stream/src/error.rs:74`).

> [!WARNING]
> **The overflow slot reads zeros by design, and zeros are a plausible-looking answer.** A graph recorded
> before its experts are resident executes every MoE layer against zero weights and completes without
> error. That is docs/design/gpu_and_streaming.md §7.2 Trap T8, and the test that distinguishes it from a correct run is the
> class-S/class-R equivalence test in
> [`design/conformance_and_benchmarks.md`](design/conformance_and_benchmarks.md) §9.6. Residency state must
> be **asserted**, never inferred from the existence of a pool object.

### 8.1 Slot-pool size: explicit defaults vs `ExecutionPlan` sizing

| Value       | Where                                                                                                                            |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------- |
| Derived     | `ExecutionPlan::derive` (`crates/flm-common/src/plan/execution.rs:113`), sizing continuously from measured device memory         |
| 64          | `DEFAULT_SLOTS` (`crates/flm-stream/src/tuning.rs:14`) and `DEFAULT_BENCH_SLOTS` (`crates/flm-cli/src/cmd/bench/protocol.rs:59`) |
| `--slots N` | Explicit CLI override for fixed-pool `Class S` benchmarks and budget sweeps (e.g. `64`, `128`, `256`, `512`)                     |

Because `h` is a strong function of pool size, a hit rate measured at one of these says nothing about the
others. Any benchmark citing `h` must state the pool size it ran at, per
[`design/conformance_and_benchmarks.md`](design/conformance_and_benchmarks.md) §9.12.

---

## 9. Device inspection and testing runbook

### 9.1 Inspecting available Vulkan devices

```bash
cargo run --release --example devices -p gpu-compute
```

**Actual output on the Linux x86_64 discrete-GPU workstation (§2.2), `2026-11-23`:**

```text
[0] AMD Radeon Pro W6400 (RADV NAVI24) (Discrete)
      push constants  256 bytes
      workgroup size  [1024, 1024, 1024]
      workgroup count [4294967295, 65535, 65535]
      invocations     1024
      bindings        8388606 storage, 8388606 uniform
[1] llvmpipe (LLVM 21.1.8, 256 bits) (Cpu)
      push constants  256 bytes
      workgroup size  [1024, 1024, 1024]
      workgroup count [65535, 65535, 65535]
      invocations     1024
      bindings        1000000 storage, 1000000 uniform

selected: AMD Radeon Pro W6400 (RADV NAVI24)
```

To force the secondary Mesa Lavapipe software ICD for cross-checking or headless CI reproduction:

```bash
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo run --release --example devices -p gpu-compute
```

The `(Discrete)` vs `(Cpu)` suffix is `DeviceInfo::kind` and is the first field to check before quoting any
timing number from a run.

> [!CAUTION]
> Always paste literal output from [`crates/gpu-compute/examples/devices.rs`](../crates/gpu-compute/examples/devices.rs)
> executed on the attached machine — never invent template snippets for unattached GPUs (see detection D5 in
> [`design/conformance_and_benchmarks.md`](design/conformance_and_benchmarks.md) §9.16.3).

### 9.2 Transfer and staging test suites

```bash
# Vulkan compute command, staging, and transfer queue tests
CARGO_BUILD_JOBS=4 FLM_REQUIRE_GPU=1 cargo test -p gpu-compute --test command -- --test-threads=2

# Heap suballocation and VK_EXT_memory_priority policy tests
CARGO_BUILD_JOBS=4 FLM_REQUIRE_GPU=1 cargo test -p gpu-compute --test heap --test test_memory_priority_allocation_hints -- --test-threads=2

# Stream slot pool, multi-shard O_DIRECT, and upload timeline gate tests
CARGO_BUILD_JOBS=4 FLM_REQUIRE_GPU=1 cargo test -p flm-stream --test test_slots --test test_direct_io_reader --test test_l180d_multishard_advise_and_timeline -- --test-threads=2
```

Use bounded multi-core concurrency (`-- --test-threads=2`, never unbounded core count) so tests verify
thread-safety without exhausting VRAM or the 1 GB per-binary RSS budget; reserve isolated single-process
serial execution exclusively for multi-gigabyte real-checkpoint benchmark runs. See [`ci.md`](ci.md) §2.5
for the full budget rule.

On the Linux workstation in §2.2 these suites execute directly on `AMD Radeon Pro W6400 (RADV NAVI24)`,
exercising discrete VRAM allocation, `VK_EXT_memory_priority`, staged DMA, timeline semaphores, and
`O_DIRECT`. In GitHub Actions CI (`VK_DRIVER_FILES=.../lvp_icd.json`) the same commands exercise Lavapipe as
an independent software conformance check.

---

## 10. Related documentation

- [`android.md`](android.md) — Android cross-compilation and 16 KiB ELF alignment requirements.
- [`architecture.md`](architecture.md) — tensor schemas, quantisation formats and storage contracts.
- [`streaming.md`](streaming.md) — streaming expert layers and LRU residency mechanics.
- [`cpu_profiling.md`](cpu_profiling.md) — the CPU-path profiling workflow and its hot-spot ranking.
- [`ci.md`](ci.md) — the gate set, the test budgets and the CI job matrix.
- [`design/conformance_and_benchmarks.md`](design/conformance_and_benchmarks.md) — the Measurement
  Provenance Record, operating-point attribution, `h` methodology and the anti-fabrication gate.

---

## 11. In-Process OS/GPU Memory Discovery, Wired Residency Cap, `cgroup v2`, AMD APU `GTT`, & VRAM Recovery Polling (`Track L106.F`–`L106.G`)

To eliminate subprocess overhead during telemetry polling and prevent OOMs under containerized, unified-memory (Apple Silicon / AMD Strix Halo), and multi-model swap workloads, hardware discovery (`crates/flm-common/src/sys_mem.rs`, `crates/flm-common/src/telemetry.rs`, `crates/gpu-compute/src/metal/mod.rs`, `crates/gpu-compute/src/vulkan/limits.rs`, `crates/flm-runtime/src/session/parking.rs`) enforces five rules:

1. **Zero-Subprocess In-Process Host & Metal Memory Probing (`sys_mem.rs`, `telemetry.rs`, `metal.rs`)**:
   - **Banned**: Spawning `std::process::Command` for `/usr/sbin/sysctl`, `/usr/bin/vm_stat` on macOS/iOS (`telemetry.rs:625, 651`) or `wmic` / `systeminfo` on Windows (`telemetry.rs:551, 582`).
   - **Darwin (`macOS` / `iOS`)**: Query total physical RAM via `libc::sysctlbyname(c"hw.memsize")` and free/reclaimable pages via `mach_host_self()` + `host_statistics64(HOST_VM_INFO64)` (`used = (active_count + inactive_count + speculative_count + wire_count + compressor_page_count - purgeable_count - external_page_count) * page_size`). On `iOS` / `visionOS`, also query `os_proc_available_memory()` (`<os/proc.h>`) to enforce the per-process Jetsam hard ceiling (`1.0–2.5 GB` for `edge0-8b` and `edge0-35b` on iPhone). Query the Metal device residency cap via `MTLDevice.recommendedMaxWorkingSetSize` (`crates/gpu-compute/src/metal/mod.rs`) and clamp `MemoryProfile::device_local_budget_bytes` to `min(recommendedMaxWorkingSetSize, host_available_bytes)`.
   - **Apple Silicon Wired Residency Limit**: After loading permanent trunk weights and allocating `SlotPool`, set the Metal residency/wired budget to `min(active_trunk_weights_bytes + slot_pool_bytes, recommendedMaxWorkingSetSize)` so growing KV caches and OS page-cache buffers allocate from unwired unified memory without hitting `iogpu.wired_limit_mb` kernel terminations.
   - **Windows**: Query `GlobalMemoryStatusEx` (`MEMORYSTATUSEX.ullTotalPhys`, `ullAvailPhys`) directly via Win32 FFI.
2. **Linux `cgroup v2` Container Ceiling Clamping (`crates/flm-common/src/sys_mem.rs`)**:
   - After parsing `/proc/meminfo` on Linux, read `/sys/fs/cgroup/memory.max` and `/sys/fs/cgroup/memory.current` (and v1 fallback `/sys/fs/cgroup/memory/memory.limit_in_bytes`). When `cgroup_max < u64::MAX` and `cgroup_max < mem_total`, override `total_bytes = cgroup_max` and clamp `available_bytes = min(available_bytes, cgroup_max.saturating_sub(cgroup_current))` so Docker/Kubernetes containers never size `SlotPool` against the bare-metal host's RAM.
3. **AMD Unified APU & Discrete PCIe `VRAM` + `GTT` Two-Tier Spillover (`crates/gpu-compute/src/vulkan/limits.rs`, `crates/flm-model/src/model/graph_weights/mod.rs`)**:
   - On Linux/Windows AMD APUs where the BIOS-reserved `DEVICE_LOCAL` carveout heap is small (`vram_total <= 4 GiB`), inspect the `HOST_VISIBLE | DEVICE_LOCAL` / `GTT` heap (`VK_EXT_memory_budget` and `/sys/class/drm/renderD*/device/mem_info_gtt_{total,used}`). When `gtt_total >= 8 GiB && gtt_total >= 4 * vram_total`, promote the device to `MemoryArchitecture::Unified` with `device_local_budget_bytes = gtt_total - gtt_used`.
   - On discrete GPUs with limited `DEVICE_LOCAL` VRAM (e.g. 4 GiB GDDR6 + 256 MiB PCIe BAR + large host-coherent `GTT`), `ComputeDevice::gtt_available_bytes()` and `set_pure_vram_reserve_bytes` reserve `128 MiB` of pure `DEVICE_LOCAL` VRAM for runtime KV/KDA/scratch buffers during two-phase `GraphWeights::upload_with_residency` (uploading always-active spine weights first and spilling trailing MoE layers directly to `GTT` without exhausting PCIe BAR).
4. **Post-Unload GPU Heap Recovery Barrier (`ParkedModelSessions` in `crates/flm-runtime/src/session/parking.rs`)**:
   - Discrete GPU drivers (Vulkan / NVIDIA / AMD) release freed `VkDeviceMemory` pages asynchronously over `50–1,500 ms` after `Engine::park()` drops device buffers. Before allocating the incoming model's `SlotPool` during a model swap, `ModelAffinityScheduler` records `free_vram_before` and polls `device.query_memory_budget()` every `50 ms` (up to `2,500 ms` timeout) until `free_vram_now.saturating_sub(free_vram_before) >= (released_vram_bytes * 3) / 4`.
5. **Dynamic `prefill_chunk` Scaling, `ParkedModel` Idle `keep_alive` TTL (`+ HotExpertLruManifest`), & 3-Stage OOM Step-Down (`memory_budget.rs`, `model_affinity.rs`)**:
   - Scale `MemoryBudget::prefill_chunk` dynamically from remaining VRAM headroom (`2048` when predicted usage `<= 60%` of budget with `+512 MiB` scratch reserve; `1024` when `<= 75%`; `512` when `> 75%`, or `16..64` in `Class S` bounded streaming).
   - Attach an idle `keep_alive_ttl` (default `300 s`, `0 s` for immediate unload) to `ParkedModel` entries in `ModelAffinityScheduler` (retaining a `< 4 KiB` `HotExpertLruManifest` of top `(layer, expert_id)` pairs so `Class S` re-warming prefetches hot experts sequentially), automatically demoting `Warm` (`~27 MiB` RAM) snapshots to `Cold` disk (and freeing the parked slot) upon expiration.
   - If model load or `SlotPool` allocation returns `Error::OutOfMemory`, execute a 3-stage recovery loop: (Stage 1) step down `max_context_tokens` (`262144 -> 32768 -> 8192 -> 4096`), `prefill_chunk`, and in `Class S` (`StreamedMoE`) shrink `SlotPool` ring capacity toward `2 * top_k_per_token`; (Stage 2) evict all `ParkedModel` slots and run `wait_for_vram_recovery`; (Stage 3) retry allocation before surfacing `BudgetRefused`.

### 11.1 Hardware Discovery & Scheduler Verification Matrix (`Track L106.F`–`L106.G`)

| ID         | Verification Invariant                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Test Method & `Gate R` Red-Before-Green Proof                                                                                                                                                                                                                           |
| :--------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `AC-HW-01` | **Zero Subprocess Forks in Memory Probing**: `rg -n 'Command::new\(".*(sysctl\|vm_stat\|wmic\|systeminfo)"\)' crates/` returns `0` matches, and `probe_host_memory()` executes in `< 200 us` with `0` child processes.                                                                                                                                                                                                                                                                                   | Unit + static grep test asserting `0` subprocess spawns across 1,000 `probe_host_memory()` calls and non-zero `total_bytes >= available_bytes > 0`.                                                                                                                     |
| `AC-HW-02` | **Linux `cgroup v2` Ceiling & AMD APU `GTT` Promotion**: (a) A simulated `cgroup v2` directory (`memory.max = "4294967296"`, `memory.current = "1073741824"`) on a 64 GiB host clamps `total_bytes == 4 GiB` and `available_bytes == 3 GiB`; (b) An AMD APU profile (`vram = 2 GiB`, `gtt = 64 GiB`) promotes to `MemoryArchitecture::Unified` (`budget == 64 GiB - used`).                                                                                                                              | Parameterized parser tests in `crates/flm-common/tests/` (`test_in_process_mem_and_cgroup_discovery.rs`); **Gate R**: ignoring `cgroup_max` yields `64 GiB` and fails the `<= 4 GiB` assertion.                                                                         |
| `AC-HW-03` | **Post-Unload VRAM Recovery Barrier (`wait_for_vram_recovery`) & 3-Stage OOM Step-Down**: When a mock discrete GPU driver delays VRAM reclamation across `3` poll intervals (`150 ms`) after `park()`, `wait_for_vram_recovery` waits until `>= 75%` of freed VRAM appears before allocating the next `SlotPool`; when initial `32768`-token context allocation fails with `OutOfMemory`, the 3-stage loop steps down to `8192 -> 4096`, evicts parked models, and succeeds without manual intervention. | Deterministic mock-allocator test in `crates/flm-runtime/tests/` (`test_vram_recovery_and_oom_stepdown.rs`) verifying `poll_count == 3`, zero `OutOfMemory` failure after step-down, and automatic `ParkedModel` `Warm -> Cold` demotion when `keep_alive_ttl` expires. |

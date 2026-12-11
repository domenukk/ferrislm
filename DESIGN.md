<!-- markdownlint-disable MD060 MD040 MD036 -->

# ferrisLM-rs — Design

**A from-scratch rewrite of ferrisLM in Rust on top of `gpu-compute` (Vulkan & WebGPU compute).**

> [!IMPORTANT]
> **How to read this document.** It is a _specification_: most of it describes the engine as intended, not
> as built. Implementation status lives in [TODO.md](./TODO.md), which turns every section below into
> ordered, checkable work items — that is the only place a status claim is authoritative.
>
> Where a section's status matters enough to state inline, it is marked and **dated**, and anything dated is
> suspect until re-verified against the tree. All application layers (`flm-serve`, `flm-runtime`, `flm-agent`,
> `flm-chat`, `flm-ffi`, `flm-cli`, `flm-web`, `flm-box`, `flm-vcs`, `flm-get`) exist in the workspace.
> Configuration files, not prose, are authoritative for engineering standards (§13).

---

## 1. Goal, scope, non-goals

### 1.1 Goal

Re-implement the **concepts** of ferrisLM — not the Python code — as a portable, self-contained Rust
inference engine:

| Concept (from Python ferrisLM)              | What it means                                                                                                                                                                                                                                  | Kept?                                        |
| ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| **SSD expert offload**                      | MoE expert weights live on disk, streamed on demand via Direct I/O (`F_NOCACHE` on macOS, `O_DIRECT`/`io_uring` on Linux, with `mmap` fallback); peak memory is strictly bounded by the _active set_ in GPU memory without OS page-cache bloat | ✅ core                                      |
| **Prerouter routing prediction**            | A small trained head predicts token _t+1_'s expert routes at token _t_, so disk reads overlap the forward pass                                                                                                                                 | ✅ core                                      |
| **Parallel (unmerged) LoRA**                | LoRA deltas applied at runtime; one read-only base serves many adapter sets                                                                                                                                                                    | ✅ core                                      |
| **Hot-expert LRU + prefetch**               | Cross-layer LRU keeps hot experts resident; long-tail experts prefetched layer by layer                                                                                                                                                        | ✅ core                                      |
| **Whole-layer prefill (E3b)**               | During prefill, load a whole layer's expert block once, use it, drop it                                                                                                                                                                        | ✅ core                                      |
| **Backend isolation**                       | Core logic never touches the compute backend directly                                                                                                                                                                                          | ✅ unified `gpu-compute` (`vulkan` + `wgpu`) |
| MLX backend                                 | Apple-only array framework                                                                                                                                                                                                                     | ❌ replaced by `gpu-compute`                 |
| Python `transformers`-style Auto\* registry | Convenience layer                                                                                                                                                                                                                              | ➖ replaced by a plain Rust model registry   |
| OpenAI-compatible HTTP server               | Plus Ollama and `llama.cpp`-server compatibility, in its own crate                                                                                                                                                                             | ✅ **§16** (`flm-serve`)                     |
| Agentic tool use                            | Tool registry, approval model, constrained decoding, durable background tasks                                                                                                                                                                  | ✅ **§17** (`flm-agent`)                     |
| Chat application core                       | Conversation tree, persistence, `ChatEvent` protocol — shared by the server and the app                                                                                                                                                        | ✅ **§18** (`flm-chat`)                      |
| Mobile / desktop / web app                  | Flutter UI over `flutter_rust_bridge`. Web ships **two** modes: a thin client against a remote host, and an in-browser engine (§21). The mode is chosen by capability probe, never assumed                                                     | ✅ **§19** (`flm-ffi` + `app/`)              |

### 1.2 Why Rust + Unified GPU Compute (`Vulkan` + `WebGPU` / `Metal` / `DX12`)

- **One codebase, every major platform: Android, iOS, Linux, macOS, Windows, and the Web.** Native GPU compute across **Android** (Vulkan + LiteRT NPU), **iOS** (Metal via `wgpu` / MoltenVK + Core ML ANE), **Linux** (Vulkan on NVIDIA/AMD/Intel), **macOS** (MoltenVK / Metal + Core ML ANE), **Windows** (Vulkan / DirectX 12), and **the Web** (`wasm32` + `WebGPU` + `OPFS`) from a single Rust workspace. MLX is Apple-only.
- **Explicit memory.** Streaming from disk is an _I/O and memory scheduling_ problem. Vulkan gives us direct control
  over heaps, mapping, staging and queue overlap. On modern NVMe SSDs, streaming weights via standard `mmap` causes
  catastrophic page-fault overhead and page-cache bloat. Direct I/O (`F_NOCACHE` / `O_DIRECT`) DMAs flash blocks
  directly into persistently-mapped GPU memory (`UnifiedDeviceLocal` on Apple Silicon UMA), bypassing host page cache
  entirely and preserving the strict ~1.1 GB memory budget.
- **No GC, no interpreter, deterministic latency.** The decode loop must issue hundreds of dispatches and one
  or more disk reads per token within a few milliseconds of jitter.
- **`gpu-compute` exists in-tree** (`crates/gpu-compute`) and provides RAII-safe context/buffer/kernel
  plumbing with WGSL→SPIR-V via `naga`. It needs substantial extension (§4) but the foundation is right.

### 1.3 Non-goals (v1)

- ~~Training, fine-tuning, LoRA merging.~~ **Narrowed 2026-09-20 and extended 2026-11-22** by
  [`docs/design/training_and_quant.md`](docs/design/training_and_quant.md) (Track L74, L144 & L179.D): in-tree
  quantisation (`QuantMixPreset`), GGUF v3 import and export (`flm export --format gguf`,
  `crates/flm-safetensors/src/writer/gguf.rs`), GPU-backed QLoRA / Recover-LoRA adapter training (`GpuLoraTrainer`
  wiring all 13 GPU backward kernels against a frozen 4-bit base), sparse active-expert MoE LoRA, layer-streamed
  fused-optimizer (`LOMO` / `GaLore`) fine-tuning, post-training on curated conversation trajectories (`SFT` /
  `DPO`), two-phase teacher-to-student distillation, and causal pre-training of compact dense and micro-MoE models
  are in scope **only** behind the closed-form pre-flight `ResourcePlan` that admits or refuses a job before it
  allocates. What stays out is unconstrained all-layer resident full-parameter AdamW on streamed MoE tiers,
  multi-node distributed training, and any shipped training or quantisation step that depends on a Python
  interpreter.
- Multi-node distributed execution or unconstrained cross-tenant continuous decode batching. Bounded multi-device placement (`DevicePlacementPlan` `--split-mode`, `Track L140.A.2`) and three targeted batching mechanisms **are** first-class in the architecture:
  1. **Shared-prefix ensemble decode (`MultiBranchDecodeGroup`, `M = K`)** with dynamic split-and-rejoin across tool calls ([`docs/design/ensemble_parallel_turns.md`](docs/design/ensemble_parallel_turns.md) §2, `Track L112`) and expert-union coalescing ([`docs/agent_core.md`](docs/agent_core.md) §7.5).
  2. **Quantum-level multi-session decode batching (`try_execute_coalesced_decode_batch_quantum`, `M in 2..=8`)** capped by parallel slots and aggregate KV budget (`Track L140.B.2`, `Track L172.C.2`).
  3. **Multi-request LCP prefill deduplication & `PackedPrefillSuperChunk` (`M <= 2048`)** via `SmartTierScheduler::plan_optimal_multi_request_prefill` and remote `plan_server_batch_coalescing` ([`docs/design/multi_model_orchestration.md`](docs/design/multi_model_orchestration.md) §12.4, `Track L116`).
- ~~Vision / multimodal.~~ **Superseded 2026-09-18** by
  [`docs/design/multimodal_tokenizer.md`](docs/design/multimodal_tokenizer.md) (Track L68): media
  inputs are a typed `PromptPlan`, encoded on the GPU, and never a v1 text-path regression.
- Beating MLX on throughput in v1. **Correctness first, then memory, then speed.**

> [!NOTE]
> Multi-checkpoint support is **no longer a non-goal.** It was one while only `flm-8b` existed. The
> current policy is §1.6: streamed MoE is the optimised primary path, and other model classes are
> supported wherever the host has the capacity to run them. What remains gated is not _which model_
> but _which execution class_ a given host can honestly serve.

### 1.4 The definition of done

> [!IMPORTANT]
> **The definition of record is `AGENTS.md`, not this section (reconciled 2026-09-21).** `AGENTS.md`
> ("Reachability", line 283) states it: _"A subsystem is not done until it is reachable from a product.
> 'Built and unit-tested' is not the definition of done; 'built, unit-tested, **and exercised through a
> product entry point**' is. The entry points are `ChatApp`, the CLI, the FFI surface and the server. A test
> that constructs the type directly proves the type compiles, not that anything calls it."_ That rule is
> mechanically enforced by [`scripts/check_entrypoint_wiring.py`](scripts/check_entrypoint_wiring.py).
>
> What follows is **one instance** of that bar — an end-to-end smoke check that happens to exercise the CLI
> entry point — and not a competing definition. Two definitions of done in one repository means each reader
> adopts whichever they reach first; this section is the weaker one, and reading it as sufficient is how the
> M29 type index below came to advertise types with no product caller.

```
flm run models/edge0-8b --prompt "Write a haiku about SSDs" --max-tokens 128
```

produces coherent, on-distribution text, and

```
flm verify models/edge0-8b --against .venv
```

reports per-layer hidden-state agreement and greedy-token agreement with the existing MLX pipeline.

### 1.5 Intended improvements over the Python/MLX reference

> [!IMPORTANT]
> **Status re-verified 2026-09-20 against the working tree.** Rows 1–4 are now implemented (`L71.A.1`–`L71.A.3` closed). The previous blanket claim — _"none of the following is implemented ... the Rust engine runs
> entirely on a scalar CPU path"_ — was written on 2026-09-13 and went stale when `TODO.md` §L13
> closed. `TODO.md` remains the only authoritative status. Each row below cites the symbol that makes
> it checkable, so the next reader re-verifies with one `grep` instead of trusting this date.

| #   | Intended improvement                                                                                                                                                                                                                                                                                                                                                                                                 | Status                                                                                                                                                                                                                                                                                                                     | Check it yourself                                                                                                                                                                                                                                                           |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **Compressed latent KV cache (MLA)** — cache the 576-float compressed latent rather than the expanded per-head K/V (5,120 floats), ~8.9x smaller                                                                                                                                                                                                                                                                     | **Implemented, device-resident.** L13.4 closed                                                                                                                                                                                                                                                                             | `ScratchRegion::MlaKvLatent` (`crates/flm-model/src/model/record/types.rs:105`), allocated by the GPU recorder at `crates/flm-model/src/model/record/mla.rs:102`                                                                                                            |
| 2   | **Two-tier `DeviceResidencyLut` + `ReadbackRing<N>` routing** — on-GPU `gpu.residency_lut` (`router_resolve_slots.tmpl.wgsl`) resolves `router.indices` → `router.slots` with `0` per-layer CPU waits when `miss_mask == 0` (`1` submit/token in Class R, `1` `mapAsync`/token on WebGPU), while `ReadbackRing<N>` handles Class S cold misses (`miss_mask != 0`) (`docs/design/memory_budget_and_hot_path.md` §2.1) | **Implemented (`L75.H.1`, `L83.A.3`–`L83.A.4` closed); partial-layer `miss_mask == 0` fast path & multi-step GPU ring tracked in `TODO.md` `L97.B.1`, `L89.A.1`, `L89.B.2` & `L89.C.1`.**                                                                                                                                  | `GraphNode::HostSync { layer }` emitted per MoE layer at `crates/flm-model/src/graph.rs:549`; counted by `prerouter_host_sync_count` (`crates/flm-engine/src/state/mod.rs:745,805`)                                                                                         |
| 3   | **Pre-allocated fixed slot pool** — a fixed `SlotPool` ring in a Vulkan heap, no per-token allocation                                                                                                                                                                                                                                                                                                                | **Implemented and reachable from inference.** L13.6 closed                                                                                                                                                                                                                                                                 | Constructed at `crates/flm-engine/src/lib.rs:237`, held at `crates/flm-engine/src/state/mod.rs:224`, bound into the graph as `SlotPoolBinding` at `crates/flm-engine/src/state_machine/record/mod.rs:285-308`                                                               |
| 4   | **Direct I/O for expert streaming** — `F_NOCACHE`/`O_DIRECT`/`FILE_FLAG_NO_BUFFERING` DMA into `UnifiedDeviceLocal` slots                                                                                                                                                                                                                                                                                            | **Implemented and measured (`L71.A.1`–`L71.A.3` closed).** `flm bench --direct-io` measures `direct_io_bandwidth_mbs = 247.3 MB/s` (`5.12 ms`/expert, `direct_io_mode = "Direct"`) vs `9,716.2 MB/s` warm `mmap`, with `rss_file_delta_bytes = 32768` (`32 KiB` $\le 64\text{ KiB}$) and `0` steady-state heap allocations | `DirectIoReader` (`crates/flm-stream/src/direct_io/mod.rs`), `SlotPool::write_slot_with` (`crates/flm-stream/src/slots.rs`), `run_direct_io_vs_mmap_benchmark` (`crates/flm-stream/src/eval.rs`), and `flm bench --direct-io` (`crates/flm-cli/src/cmd/bench/direct_io.rs`) |

> [!NOTE]
> **Direct I/O Benchmark Provenance (`L71.A` & `L80.D`).** Earlier iterations of `crates/flm-stream/src/eval.rs` carried static placeholder constants (`DIRECT_IO_COLD_BANDWIDTH_*`). Those were replaced in `L71.A.1–L71.A.3` by `DirectIoReader` (`crates/flm-stream/src/direct_io/mod.rs`, using `fcntl(F_NOCACHE)` on macOS/iOS, 4096-byte page-aligned `O_DIRECT` on Linux/Android, and 4096-byte page-aligned `FILE_FLAG_NO_BUFFERING` + `seek_read` on Windows) and `run_direct_io_vs_mmap_benchmark` (`flm bench --direct-io`). Every throughput or bandwidth claim in benchmark reports must come from a live `run_direct_io_vs_mmap_benchmark` or `StreamingMetrics` hardware-counter execution, never from static constants (`docs/design/memory_budget_and_hot_path.md` §4.1 invariant 3).

> [!NOTE]
> **On the peak-RSS diagnosis (dated, kept for its reasoning).** It was once proposed that the 4.1 GiB
> peak RSS came from `mmap` page-cache bloat. That was **measured false**: `flm inspect` maps the same
> 4.63 GB checkpoint and parses its header at 4.75 MB peak RSS, so the zero-copy mapping works. The real
> cause was that `QuantLinear` **owned** `w_q: Vec<u32>`, `scales`/`biases: Vec<bf16>` _and_ duplicate
> `scales_f32`/`biases_f32`, copying the checkpoint out of the mapping into anonymous memory and storing
> the affine metadata twice (L13.1, since closed). The lasting lesson is the ordering: fix the copy
> before optimising the read path. **The 4.1 GiB figure itself is stale and re-measured under `L76.E.5` / `L83.F.4`.**

### 1.6 Execution classes and host tiers

The engine is built for **streamed MoE** and optimises for it. It nonetheless runs other model classes,
because a host with enough memory should not be denied a model it can trivially hold. The rule is that
the execution class is **derived** from model geometry and measured host capacity — never assumed,
never silently downgraded.

#### 1.6.1 Execution classes

| Class                | What it is                                                                       | Memory bound            | Priority                                                                        |
| -------------------- | -------------------------------------------------------------------------------- | ----------------------- | ------------------------------------------------------------------------------- |
| **S — Streamed MoE** | Routed experts live on disk/OPFS, staged into a fixed `SlotPool` by LRU+prefetch | _active set_, not model | **Primary.** All perf work targets this                                         |
| **R — Resident MoE** | Every expert pinned in device memory; routing still gathers, nothing streams     | full model              | Supported; strictly faster than S when it fits                                  |
| **D — Dense**        | No routing; ordinary per-layer weights                                           | full model              | Supported; reuses the same kernels with `top_k = 1` degenerate routing disabled |

Class R is not a separate engine: it is class S with the slot pool sized to hold every expert, so the
LRU never evicts, `DeviceResidencyLut` (`docs/design/memory_budget_and_hot_path.md` §2.1) resolves all
expert slots on-GPU with `miss_mask == 0` (`1` submission per token, `0` per-layer host waits), and the
I/O path goes quiet. This is deliberate — **one code path, two operating points** across all six target
platforms (`docs/design/memory_budget_and_hot_path.md` §1.5) — so that a bug in residency cannot hide in
a mode that only big machines exercise.

#### 1.6.2 The equation that decides everything

For a streamed MoE model, per-token expert traffic is:

$$\text{bytes/token} = (1 - h)\times k \times B \times L_{\text{moe}}$$

where $h$ is the expert-cache hit rate, $k$ the top-k, $B$ the expert bundle size, and $L_{\text{moe}}$
the number of MoE layers. For `flm-8b` ($k=8$, $B = 1{,}327{,}104$ B, $L_{\text{moe}} = 23$) this is
**233 MiB/token at $h=0$** and **2.3 MiB/token at $h=0.99$** — a hundredfold swing that decides whether
a target is usable at all.

> [!IMPORTANT]
> $h$ is therefore the **single most important number in this project**, and it must always be a
> measurement. It was previously a hardcoded `0.9375` literal in the benchmark report, which made every
> derived capacity claim fiction (`L83.F.4` closed). No design decision that depends on $h$ — re-packing, slot-pool sizing,
> the browser target, prefetch depth — may be taken on an unmeasured $h$ (`L76.E.5`, `L85.D.2`).

#### 1.6.3 Host tiers

Tiers describe _measured_ capacity relative to the workload, not device marketing names or artificial step-function caps. `ExecutionPlan::derive` allocates `SlotPool` continuously from measured available memory via `UmaAllocationAccounting` (`100 %` of headroom on discrete VRAM; `80 %` zero-copy `SlotPool` / `0 %` `RssFile` on `GraphicsOrDmaBuf` UMA such as Apple Silicon, Mali, and Adreno; and `<= 0.80 * (memNotVisible - BaseAnon)` `SlotPool` + inclusive-disjoint disk-backed `RssFile` bundle cache on `BilledToRssAnon` Android ICDs per `docs/android.md` §1.3.5) without artificial step-function throttling (`tier_cap`).

| Tier   | MoE Routed Expert Span Residency  | Representative Hardware Weight Budget | Operating Regime & Notes                                                                          |
| ------ | --------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------------------- |
| **T0** | `< 33 %` of routed expert span    | `≤ 4 GiB` (`2 GiB` rep.)              | Entry/constrained phones, browser targets (`Class S` streaming with high flash/page-cache demand) |
| **T1** | `33 – 66 %` of routed expert span | `4 – 8 GiB` (`6 GiB` rep.)            | Mainstream 8–12 GB phones, integrated GPUs (`Class S` streaming with moderate working set)        |
| **T2** | `> 66 %` of routed expert span    | `8 – 16 GiB` (`12 GiB` rep.)          | Flagship 16 GB phones (e.g. Pixel 9 Pro), 16–24 GB laptops (`Class S` near-total residency)       |
| **T3** | `100 %` Resident (`Class R`)      | `> 16 GiB` (`32 GiB` rep.)            | Workstations & high-VRAM desktops holding full resident MoE/Dense models (`0` streaming I/O)      |

#### 1.6.4 `ExecutionPlan` — fail loudly, never silently degrade

A single typed `ExecutionPlan` is derived once, at load, from `(ModelSpec, HostCapabilities)`. It fixes
the class, the slot-pool size, the prefetch depth and the KV budget. Two invariants:

1. **No silent fallback.** If no plan satisfies the model on this host, loading fails with a typed error
   naming the shortfall. It must never quietly pick a smaller context, a lower tier, or a CPU path —
   that class of silent degradation is the single most common defect in this repository's history.
2. **The plan is reported, not inferred.** The chosen class, tier and pool size appear in the startup
   banner and in every benchmark report, so no measurement can be misattributed to the wrong operating
   point.

---

## 2. The target model

Moved to [Target Model](docs/design/target_model.md).

## 3. Layered architecture

```mermaid
graph TD
    APP["app/ (Flutter)<br/>chat UI · tool cards · nerd stats — §19"] --> FFI
    FFI["flm-ffi<br/>flutter_rust_bridge — §19"] --> CHAT
    CLI["flm-cli<br/>run / bench / verify / serve / agent"] --> SRV
    SRV["flm-serve<br/>OpenAI · Ollama · llama.cpp · WS — §16"] --> CHAT
    CHAT["flm-chat<br/>conversations · store · ChatEvent — §18"] --> AGENT
    AGENT["flm-agent<br/>tools · loop · InferenceBackend — §17"] -.implemented by.-> RT
    FFI --> RT
    CLI --> RT
    RT["flm-runtime<br/>queue · sessions · cancellation — §16.4"] --> ENG
    ENG["flm-engine<br/>prefill/decode loop, sampling, state"] --> MODEL
    ENG --> STREAM
    ENG --> TOK
    MODEL["flm-model<br/>MLA · KDA · MoE · LoRA · prerouter"] --> OPS
    STREAM["flm-stream<br/>LRU · slot pool · prefetch · IO threads"] --> OPS
    STREAM --> ST
    MODEL --> ST
    OPS["flm-ops<br/>tensors, kernel registry, WGSL, CPU reference"] --> VK
    ST["flm-safetensors<br/>mmap, header, byte ranges"] --> CORE
    OPS --> QUANT
    QUANT["flm-quant<br/>4-bit affine format + CPU dequant"] --> CORE
    TOK["flm-tokenizer<br/>BPE + chat template"] --> CORE
    VK["gpu-compute<br/>context · allocator · command lists · kernels"] --> ASH["ash / Vulkan / MoltenVK / wgpu"]
    CORE["flm-common<br/>dtype, shape, config, error"]
```

### 3.1 Crate map

| Crate                | Responsibility                                                                                                                                                                                                                                                                        | Depends on GPU?              |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
| `gpu-compute`        | Unified GPU compute seam (`ComputeDevice`/`DeviceBuffer`/`ComputeKernel`/`CommandRecorder`/`TypedBuffer`/`CommandStream`) + feature-gated `vulkan` (`gpu_compute::vulkan`) and `wgpu` (`gpu_compute::wgpu`) backends                                                                  | optional (`vulkan` / `wgpu`) |
| `gpu-compute-derive` | `#[derive(ShaderType)]`                                                                                                                                                                                                                                                               | **no**                       |
| `wgsl-tmpl`          | Strongly-typed WGSL v2 template engine (`TypedBuilder` `Params`, `#[derive(ShaderType)]` reflection, `//!if`/`//!match` condition evaluator, `build_support` compile-time validation); grammar in [`crates/wgsl-tmpl/SPEC.md`](crates/wgsl-tmpl/SPEC.md)                              | **no**                       |
| `flm-common`         | `DType`, `Shape`, `TensorDesc`, config structs, `Clock`, `Parallelism`, `Error`                                                                                                                                                                                                       | **no**                       |
| `flm-safetensors`    | SafeTensors & native GGUF v2/v3 header parsing, zero-copy `mmap`/`GgufMappedStore`, page-safe `madvise`; the 64-bit `ByteSource` seam (§21.5)                                                                                                                                         | **no**                       |
| `flm-simd`           | Architecture-tuned CPU SIMD vector primitives (NEON, AVX2, AVX-512, `wasm32` `simd128`) for quantized dot products and byte scanning                                                                                                                                                  | **no**                       |
| `flm-cpu-kernels`    | Runtime CPU feature detection, topology-aware SIMD/integer-dot kernel tiers (AVX2, AVX-512 VNNI, NEON `SDOT`/`I8MM`), and tiled GGUF K-quant/block kernels                                                                                                                            | **no**                       |
| `flm-quant`          | 4-bit/8-bit affine, FP8/MXFP4/NVFP4, Strata (`Q3_K`/`IQ4_NL`/`F8_E4M3`), and GGUF K-quant/I-quant layouts, tiled repackers, zero-heap CPU dequant/matmul, bf16/f16 conversion                                                                                                         | **no**                       |
| `flm-ops`            | `GpuTensor`, allocator, kernel registry, all WGSL (incl. native K-quant, `strata_{bf16,nvfp4}_gemv`, & `qmv_packed_lora`), **plus a CPU reference for every kernel** and `CpuDevice`                                                                                                  | via seam †                   |
| `flm-model`          | weight map, SafeTensors/GGUF/Strata (`qwen4exp`) loaders, module graph (MLA/KDA/GQA/recurrent/MoE/ViT/Audio/Strata), `packed_sb`, hot-swap `upload_lora_overlay`, prerouter                                                                                                           | via seam †                   |
| `flm-train`          | autograd `Tape`, closed `Op` enum, `SavedTensors`, 13-kernel GPU backward `GpuLoraTrainer`, causal `pretrain`, `distil`, & streamed LOMO trainer ([`docs/design/training_and_quant.md`](docs/design/training_and_quant.md) §4.2)                                                      | via seam †                   |
| `flm-stream`         | expert streaming, single-/multi-shard `O_DIRECT` `DirectIoReader`, Tier-2 Wasm `PreadBundleCache`/`PreadBundleCacheStats`, LRU, `SlotPool`, `MultiChunkSlotPool`, `UploadTimelineGate`, prefetch threads                                                                              | via seam †                   |
| `flm-tokenizer`      | `tokenizer.json` BPE, `ChatTemplate`                                                                                                                                                                                                                                                  | **no**                       |
| `flm-audio`          | Pure-Rust cross-platform PocketTTS neural speech synthesis, RVQ audio vocoder (`GpuSeanetDecoder` / `GpuRvqVocoder`), and polyphase sinc resampler                                                                                                                                    | optional (`vulkan` / `wgpu`) |
| `flm-engine`         | orchestration, KV/recurrent state, sampling (`SamplingWorkspace`), sync & async decode drivers                                                                                                                                                                                        | via seam †                   |
| `flm-runtime`        | multi-session worker: time-sliced round-robin (`QuantumPolicy`, `round_robin_queue`, `worker/slice/mod.rs`), `ContinuousBatchScheduler` / `BatchCoalescingWindow` (`worker/coalesced_batch/mod.rs`), `RadixKvCache` (§16.4)                                                           | yes                          |
| `flm-config`         | `agent.toml` schema, precedence chain and value provenance; consumed by `flm-agent`, `flm-chat`, `flm-runtime`, `flm-serve` and `flm-cli`. Contains no behaviour ([`docs/agent_core.md`](docs/agent_core.md) §3)                                                                      | **no**                       |
| `flm-box`            | Pure-Rust POSIX sandbox shell (`BoxVfs`: `OsBoxVfs`, `BrowserLocalDirVfs`, `IosSecurityScopedVfs`), 22 built-in POSIX applets, pipeline evaluation, and `CommandSafetyPolicy`                                                                                                         | **no**                       |
| `agent-vcs-core`     | Shared cross-platform agentic VCS primitives (`BloatGuard`, `IgnoreMatcher`, $O(N \log N)$ Histogram diff, 3-way algebraic merge, content-addressed `BlobRef`/`TreeManifest`, deleted-path DAG recovery, and `VcsAttribution`)                                                        | **no**                       |
| `jj-tree-sync`       | Pure-Rust colocated `.jj`+`.git` loose object/tree/commit/reflog writer, atomic `fdatasync` persistence, crash-truncation self-healing (`heal_corrupt_vcs_state`), and two-tier re-entrant advisory `flock`                                                                           | **no**                       |
| `flm-vcs`            | In-process `jj-lib` workspace version control (`TurnVcsGuard` 4-phase snapshot sandwich, Merkle tree diffing, turn rollback/time-travel over colocated `.jj`+`.git` or `BoxVfs`)                                                                                                      | **no**                       |
| `flm-agent`          | agent loop, tools, constrained decoding, `DurableOrchestrator`, subagents; defines `InferenceBackend` (§17)                                                                                                                                                                           | **no**                       |
| `flm-agy-bridge`     | `agy-bridge` `Runtime` backend (`FlmRuntime`) powered by the standalone `flm-agent` execution loop                                                                                                                                                                                    | **no**                       |
| `flm-chat`           | conversation tree, persistence (`RedbTrajectoryStore`), `ChatEvent` protocol, presets (§18)                                                                                                                                                                                           | **no**                       |
| `flm-markdown`       | Shared Rust Markdown AST parser (`pulldown-cmark`) & syntax highlighting (`syntect`) SSOT across CLI, TUI, and FFI                                                                                                                                                                    | **no**                       |
| `flm-get`            | Hugging Face & compatible model acquisition client: repo/URL parsing, resumable HTTP Range transfers, streaming LFS SHA-256 verification, catalogue marker integration                                                                                                                | **no**                       |
| `flm-serve`          | OpenAI / Ollama / `llama.cpp` HTTP + WebSocket APIs, and `RemoteBackend` (§16)                                                                                                                                                                                                        | **no**                       |
| `flm-ffi`            | Thin native `flutter_rust_bridge` boundary for desktop & mobile (`Android`, `iOS`, `Linux`, `macOS`, `Windows`); links `flm-runtime` (`LocalBackend`) and `flm-serve` client (`RemoteBackend`), never linked on Flutter Web                                                           | native: yes ‡                |
| `flm-web`            | Browser `wasm32` Dedicated Web Worker crate: `OpfsHandleMultiplexer`, `OpfsSource`, `OpfsChatStore`, `OpfsConfigStore`, single-pass `WorkerRpcRequest` JSON RPC, downloader/quota manager, `WebLocalBackend`, and `WebEngineDiagnostics::pread_bundle_cache` over `gpu_compute::wgpu` | yes (WebGPU `wgpu`)          |
| `flm-fuzz`           | Coverage-guided `LibAFL` (`StdMapObserver`/`MaxMapFeedback`), `Autarkie` (plus nested `autarkie-derive` proc-macro at `crates/flm-fuzz/autarkie-derive`), and `Nautilus` grammar fuzzing harnesses                                                                                    | **no**                       |
| `graph-device`       | The **coprocessor seam**: `GraphDevice`/`PreparedGraph`/`Ticket`/`Deadline`, `GraphCaps`, `BackendId`. Executes a prepared fixed graph off the main timeline (`AsyncQueueGraph`, `InlineGraph`, `CpuGraph`, and planned Tier-1 vendor NPU providers; §22)                             | **no**                       |
| `flm-cli`            | binary; **selects the backend** and drives `ChatApp` identically to `flm-ffi`                                                                                                                                                                                                         | yes                          |
| `flm-testkit`        | golden-vector loading, tolerance assertions, fixtures, `MockBackend`, `devices_under_test()`                                                                                                                                                                                          | **no**                       |

† **"via seam" is the post-[L20.A](TODO.md) state.** These five crates depend on
`gpu-compute` (`ComputeDevice`, `TypedBuffer`, `CommandStream`, `MemoryPriority`, with `gpu_compute::vulkan` on native targets and `gpu_compute::wgpu` on native and `wasm32`),
and run their `CpuDevice`, `vulkan`, and `wgpu` tests through the unified `ComputeDevice` abstraction.

‡ **Native FFI vs. Web Worker boundary:** On all native targets (macOS, Linux, Windows, Android, iOS), a
Vulkan 1.2+ device is always available — either a physical hardware GPU (e.g. RADV, NVIDIA, Arm Mali,
Adreno, or MoltenVK over Metal) or Mesa **Lavapipe** (`llvmpipe` software Vulkan ICD) on headless CI
runners — alongside the topology-aware host SIMD backend (`flm-cpu-kernels`). Native builds of both
`flm-cli` and `flm-ffi` therefore link `flm-runtime` (`LocalBackend`) directly. `flm-ffi` does **not**
link `flm-web` and is not loaded in the browser: on Flutter Web, `app/` talks directly to `flm-web`
running inside a Dedicated Web Worker (`app/web/flm_worker*.ts`, initialized from a single-fetch
`WebAssembly.Module` shared via `MessageChannel` in `app/web/index.html`) over single-pass typed JSON RPC
(`WorkerRpcRequest`), persisting conversations in `OpfsChatStore` and full settings in `OpfsConfigStore`
([`docs/web.md`](docs/web.md) §1, §4).

`app/` is the Flutter (Dart) application and is not a Cargo crate; native desktop/mobile builds bind to
`flm-ffi` via `flutter_rust_bridge`, while Flutter Web binds to the `flm-web` Dedicated Web Worker over
typed JSON RPC (`app/lib/src/core/services/webgpu_worker_backend_service.dart`,
`app/lib/src/core/services/webgpu_worker_conversation_store.dart`, and
`app/lib/src/features/settings/data/browser_settings_config_gateway.dart`; §19.8).

**Rule:** the `no` crates (`flm-common`, `flm-safetensors`, `flm-simd`, `flm-cpu-kernels`, `flm-quant`, `flm-tokenizer`, `flm-agent`, `flm-agy-bridge`,
`flm-chat`, `flm-markdown`, `flm-config`, `flm-box`, `agent-vcs-core`, `jj-tree-sync`, `flm-vcs`, `flm-get`, `flm-serve`, `flm-testkit`, `flm-fuzz`,
`autarkie-derive`, `wgsl-tmpl`, `gpu-compute-derive`, `graph-device`) — plus `flm-web` (which enables only `gpu-compute/wgpu`) — must build and test
**completely independent of the `vulkan` backend feature (`gpu-compute/vulkan`) on all targets**. That is what makes `flm-chat`, `flm-agent`, and `flm-web`
portable across native, server, and `wasm32` targets.

### 3.2 The dual-implementation rule

> [!IMPORTANT]
> **Every GPU kernel ships with a scalar CPU reference implementation in the same module**, and a test that
> asserts they agree on random inputs. This is not optional overhead — it is the only tractable way to debug
> a 24-layer network on a GPU with no debugger, and it is what makes the layer-by-layer parity harness (§9.4)
> possible.

### 3.3 Module layout

Concrete file-level structure. Modules are private by default with a curated `pub use` surface in each
`lib.rs` — no `pub mod` chains, so the public API is one reviewable list per crate.

```
crates/
├── gpu-compute/src/               lib.rs, {buffer,cache_fs,caps,dispatch,error,kernel,layout,per_device,provider,readback,recorder,reflect}.rs,
│                                  device/, stream/, typed/, metal/, reflect/, conformance/,
│                                  vulkan/ (feature = "vulkan", non-wasm32: mod.rs, {device,dispatch,error,image,kernel,layout,limits,pipeline_cache,
│                                           readback,reflect,spirv_cache,texel_buffer,trace}.rs, buffer/, command/, context/, external_host_mem/, heap/, kernel/),
│                                  wgpu/   (feature = "wgpu", native & wasm32: mod.rs, {bind_group,buffer,error,kernel,limits,recorder,submission,uniform_ring}.rs,
│                                           buffer/, device/)
├── gpu-compute-derive/src/        lib.rs (`#[derive(ShaderType)]`)
├── wgsl-tmpl/src/                 lib.rs, {template,directive,placeholder,condition,param,scope,walk,synth,reflect,include_binding,comment,dialect,key,
│                                  names,validate}.rs, codegen/, condition/, header/, reflect/, build_support/, error/; `SPEC.md` is the grammar reference
├── graph-device/src/              lib.rs, {device,caps,deadline,ticket,tier,manifest,source,conformance,error}.rs ([§22](docs/coprocessor.md))
│
├── flm-common/src/                  lib.rs, {dtype,shape,tensor,constants,cache,blob_store,hf_manifest,clock,event_loop,telemetry,sampling,sampling_policy,
│                                  context_ledger,resource_plan,sys_mem,storage_probe,process_probe,psi_monitor,parallel_scoped,bench_stats,host_os,
│                                  model_card,deeplink,terminal,types,error}.rs, config/{mod,generation,quant,vcs}.rs, spec/{mod,raw,bundle,expert_bundle,
│                                  quirks,rope,sizing}.rs, plan/{mod,execution,caps,metrics}.rs, policy/{mod,policy_tail}.rs, memory_budget/ (incl. strata_fit.rs),
│                                  model_fitness/, parallelism/, sampling/
├── flm-safetensors/src/           lib.rs, {header,file,source,writer,advise,rss,page_cache_bypass,pread_stats,delta_overlay,imatrix,repack_readers}.rs,
│                                  gguf/, repack_in_place/, writer/
├── flm-simd/src/                  lib.rs, {scalar,vector,int8_dot,smcu,bytes}.rs, bytes/{class,set,nibble_lut,scalar,vector}.rs
├── flm-cpu-kernels/src/           lib.rs, {features,tier,table,blocks}.rs, kernels/ ({mod,scalar,simd,quant_dot,quant_q8_1,tile_q4_0,tile_qmv,avx2,
│                                  avx2_math,avx2_attention,avx512,vnni,x86_float,x86_int_dot,arm_dotprod,arm_int_dot}.rs, neon/, tile_gguf/)
├── flm-quant/src/                 lib.rs, {format,layout,shape,affine8,mxfp4_fp8,gguf_blocks,gguf_q4_0,gguf_tables,iq4_nl,q8_act,repack,repack_rows,
│                                  policy,presets,convert,error}.rs, dequant/, matmul/, quantize/, k_quants/, repack_gguf/, calibration/, pipeline/,
│                                  plane_split/, q8_act/, strata/{mod,fp8_nvfp4,kernels,tiled_experts,tiled_q8_q4}.rs
│
├── flm-ops/                       (`shaders/*.tmpl.wgsl` incl. `strata_{bf16,nvfp4}_gemv.tmpl.wgsl` + `shaders/include/*.tmpl.wgsl`, §6.4)
│   └── src/                       lib.rs, {tensor,upload,registry,embedded_spirv,op_matrix}.rs, registry/{helpers,lazy,plan_table,trace}.rs,
│                                  coop_matrix_qmm/, metal_simdgroup/, device/{mod.rs,cpu/}, graph/{mod,cpu,gpu,inline,async_queue,weights}.rs,
│                                  image/{mod,decode}.rs, kernels/ ({mod,elementwise,norm,gemm,gemm_f32,gemv_lora,mlp,rope,rope_scaling,mrope_positions,
│                                  attention_gqa,attention_gqa_batched,attention_gqa_decode,attention_gqa_workspace,mla_prefill_absorbed,kda,kda_fused,
│                                  conv,moe,router,prerouter,prerouter_features,kv_precision,embed_gather,scatter_rows,affine8,mxfp4_fp8,q8_1,qmv_kquant,
│                                  kquant_blocks,quantize,image_patchify,pixel_unshuffle,multimodal_fit,stft_mel,self_hosted_suite}.rs,
│                                  backward/, mla/, op_matrix_eval/, qgemm/, rope/, sampling/, strata/) — each owning `gpu(..)`, `cpu_reference(..)` (§3.2),
│                                  and `pub const <FAMILY>_WORKGROUP_SIZE`
│
├── flm-model/src/                 lib.rs, {weights,weights_kda,arena,graph,execution,constants,error}.rs,
│                                  modules/ (mod.rs, bindings.rs [`QuantScaleBiasBindings` `packed_sb`, `QuantProjBindings`, `MoeOperandBindings`,
│                                  `LoraBindings`, `ProjBindings`], {norm,dense_mlp,dense_down_fused,prerouter,qmv_fast,argmax_fast,device_kernel_cache,
│                                  gpu_weight_cache,dflash,dflash_depthwise,dspark_selector,audio_mel,audio_resampler,audio_resampler_containers}.rs,
│                                  linear/, lora/, moe/, gqa/, mla/, kda/, recurrent/, mtp/, prerouter/, qmv_fast_sg16/, encoder/, vision/,
│                                  vision_transformer/, audio/, pocket_tts/),
│                                  model/ ({mod,layers,forward,state,state_ops,profile,tap,tree_masked}.rs, graph_weights/, multimodal/, record/),
│                                  arch/ ({mod,registry,namer,helpers,families,families_catalog,bitnet,encoder}.rs, bailing/, qwen/, llama/, mixtral/,
│                                  deepseek/, gemma/), loader/ ({mod,tensors,sources,mmap,host_resident,layer_mask,gqa,lora,qwen_linear,dummy,constants}.rs,
│                                  layers/, gguf/, multimodal_loader/), vision/ ({mod,config,tower,generic_tower,block,cache,mmproj,projector_registry,audio}.rs),
│                                  strata/ ({mod,config,fixture,gguf_header,gpu_accel,layout,num,ops_gdn,ops_hc_ple,ops_moe,ops_qsa,ple,sampling,session,tokenizer}.rs,
│                                  forward/, ops_batch/, storage/)
│
├── flm-stream/src/                lib.rs, {store,store_naming,slots,slots_policy,multi_chunk_slots,timeline_gate,streamer,prefetch,prefetch_depth,
│                                  prefetch_plan,adaptive,chunk_layout,hybrid_moe,residency_lut,residency_tickets,residency_capacity,residency_partition,
│                                  residency_window,options,tuning,meminfo,eval,types,error}.rs, residency/{mod,shared_sync}.rs, store/{locality,parts}.rs,
│                                  io/{mod,bundle_cache,worker,slab,parts}.rs, direct_io/{mod,aligned_buf,ranges,shards}.rs,
│                                  prefetch/{boundary,csr,gate,grace_pin,repairs}.rs
├── flm-tokenizer/src/             lib.rs, {bpe_constants,byte_table,merge_table,trie,rwkv_trie,arena,unigram,unigram_encode,wordpiece,normalizer,
│                                  pre_tokenizer,added_tokens,special_tokens,config,schema,json_io,flmtok,chat_template,chat_template_jinja,
│                                  chat_template_markers,chat_template_md_tmpl,chat_template_ollama,chat_template_source,stream,workspace,audio,vad,video}.rs,
│                                  bpe/{mod,encode,decode,fast_ascii,loader}.rs, chat_template_dialects/, plan/{mod,segment,media,hash}.rs,
│                                  processor/{mod,parse,grid,layout,types,video}.rs ([multimodal tokenizer](docs/design/multimodal_tokenizer.md))
├── flm-engine/src/                lib.rs, {engine_init,engine_generate,gpu_decode_state,state_machine,stream_init,warmup,oracle,prerouter_step,
│                                  prerouter_cascade,context_shift,control_vector,device,device_anchor_ring,memory_pressure,pressure,park_resume,verify}.rs,
│                                  state/{mod,gpu_capacity,matmul_plans,fork}.rs, prefill/ ({mod,multimodal,chunk_planner,adaptive_chunk,batched_gemm,
│                                  budget_prefill,counters,guards,gpu_batched_gqa,gpu_batched_kda,gpu_batched_mlp,gpu_batched_tail}.rs, chunked/,
│                                  gpu_batched/, gpu_batched_mla/, gpu_batched_mlp/, gpu_batched_gemma4/), decode/ ({mod,cpu,helpers,stage_profile,
│                                  context_limit,lockstep_wave,lockstep_metrics}.rs, lockstep_gpu/, replay/), state_machine/ ({machine,step,finalize,
│                                  generator,drivers,adapter,slots,sync,routing_history}.rs, record/), constrained/, grammar/, sampling/, speculative/,
│                                  prerouter_device/, stream_init/, device/, eval/, strata_exec/
├── flm-runtime/src/               lib.rs, {runtime,handle,config,types,scheduler,checkpoint_restore,context_compaction,layer_range_placement,
│                                  remote_layer_range,tenant,tenant_registry,pressure,memory_pressure,recovery,stats,telemetry,ttft_by_session,
│                                  benchmark,benchmark_engine,error}.rs, backend/{mod,agent_bridge}.rs, worker/ ({mod,decode_batch,branch_group,
│                                  slice_queue,staged_tools,overlap,policy,breakdown,chat_conv,types}.rs, slice/, coalesced_batch/, decode/, prepare/,
│                                  logits_guard/, reasoning_governor/), session/ ({mod,entry,anchor,parking}.rs, registry/, matching/),
│                                  prefix_cache/ ({mod,cache,io,persistent_anchor,radix_splits,rolling,sharded}.rs, radix/, io/),
│                                  tiered_state/{mod,cold_spill,cold_spill_codec,warm_payload}.rs, checkpoint/, lora/, tier_scheduler/
│                                                                                              ([§16.4](docs/design/prefix_cache.md))
├── flm-config/src/                lib.rs, {defaults,precedence,store,provenance,hot_reload,secrets,security,ssrf,policy_config,execution,sampling,
│                                  memory,loader_memory,session,server_config,hub,hooks,ext,ext_registry,workspace,voice,adapters,placement,notifications,
│                                  os_models,ollama_env,recovery,key_value,error}.rs, schema/, patch/, loader/, precedence/, mcp/, keybindings/,
│                                  agent_profiles/, model_tiers/, tiers/ ([§3](docs/agent_core.md))
├── flm-box/src/                   lib.rs, vfs/{mod,vfs_overlay}.rs (`BoxVfs`), {vfs_backends,vfs_ignore,vfs_snapshot,applets,applets_fs,applets_rg,
│                                  applets_text,applets_unix,applets_unix_util,multicall,shell_eval,shell_expand,shell_arith,jobs,session,policy,
│                                  policy_helpers,policy_subst,policy_tokens,host_probes,man_pages,ssh_cli}.rs, applets_agent/, bin/flm-box.rs ([§4](docs/agent_core.md))
├── agent-vcs-core/src/            lib.rs, {bloat_guard,blob_store,diff_and_merge,history,ignore,provenance,transport}.rs
├── jj-tree-sync/src/              lib.rs, {atomic_io,git_objects,heal,lock}.rs
├── flm-vcs/src/                   lib.rs, {engine,engine_ops,store,checkpoint,merge,sandbox,working_copy,provenance,git_compat,git_clone,
│                                  git_remote_sync,git_smart_http,ssh,ssh_key_io,ssh_rpc_types,ssh_transport_pack,ssh_url,ssh_wire_keys}.rs, ssh_transport/
│                                                                                              ([jj_workspace_vcs](docs/agent/jj_workspace_vcs.md))
├── flm-agent/src/                 lib.rs, {backend,message,types,names,registry,hooks,task,capabilities,catalog,config,post_edit_hook,rust_diagnostics,
│                                  ios_appstore_policy}.rs, registry/, registry_builtins/, tool/, tool_outcome/, tools/ (mod.rs, fs/, http/, shell/,
│                                  shell_sandbox/, python/, python_bridge/, python_stdlib/, python_vfs/, device/, device_intents/, schedule/, search/,
│                                  webview/, webview_backend/, webview_server/, {apply_patch,memory,spawn_subagent,advisor,ask_question,plan_mode,
│                                  terminal_tools,vcs_tools,wikipedia}.rs), agent_loop/, context/, prompts/, parsing/, mcp/, observation/, inbox/,
│                                  subagents/, security/, storage/, terminal/, task/, transcript/, sdk/ ([§17](docs/design/application_surface.md))
├── flm-agy-bridge/src/            lib.rs, {runtime,convert,middleware,stream,constants}.rs (`FlmRuntime`)
├── flm-chat/src/                  lib.rs, {catalogue,composer,artifact,domain_rpc,db_recovery,maintenance,os_system_backend,hex,names,error}.rs,
│                                  app/ (mod.rs, chat_app/, models/, studio_features/, terminal/, workspace/, background_service_budget/),
│                                  turn/ (mod.rs, events/, run/, tier_router/, tree/, turn_exec/, turn_finish/, turn_prompt/, turn_tool_dispatch/,
│                                  {turn_control,nerd_stats,stats,title_gen,goal_loop,resume,crash_resume,durable_control}.rs), commands/ (mod.rs,
│                                  slash_commands/, review/, {plan_mode,rewind_modes,simplify,verify_cmd,batch_cmd,advisor_cmd,slash_btw_side}.rs),
│                                  storage/ (mod.rs, store/, redb_store/, state_bundle/, attachments/, storage_analyzer/, {checkpoint,ledger_store,
│                                  store_actor}.rs), interaction/, scripts/{mod.rs,runner/,scheduler/}, remote_providers/, remote_transport/,
│                                  universal_mesh/, backend/, catalogue/, types/, sdk/ ([§18](docs/design/application_surface.md))
├── flm-markdown/src/              lib.rs, {ast,parse,stream,reader,html,ascii_art,linkify,ffi,error}.rs, highlight/{mod,scopes,cache}.rs,
│                                  ansi/{mod,inline,style,table}.rs, linkify/, math/
├── flm-get/src/                   lib.rs, {transport,bundle_ingest,companion_sidecars,hub,ollama,ollama_pull_io,search,search_catalog,sparse,uri,
│                                  model_card,model_meta,modality,progress_types,types,cancel,config,constants,verify,alias,error}.rs,
│                                  client/{mod,repo_download,file_download,progress}.rs, bridge/, search_wire/, strata_pack/{mod,gguf_header,local_inspect}.rs, types/
├── flm-serve/src/                 lib.rs, {config,state,error,sse,endpoint,server,router,auth,auth_keys,quota,backend,strata_backend,detokenize,
│                                  cluster_pool,cluster_tls}.rs, config/{defaults,validate}.rs, names/, routes/, embedded/, inference/, client/, channels/,
│                                  middleware/{mod,auth,ratelimit,limits,cors,tls,logging,request_id}.rs, api/ ({mod,chat,chat_non_stream,completions,
│                                  embeddings,models,lora,flm,flm_slash,flm_workspace,status,health,metrics,telemetry,trajectory,mcp,mesh_tunnel,
│                                  audio,rerank,prep,dto}.rs, anthropic/, chat_stream/, llamacpp/, ollama/, responses/, replay_hub/, layer_range/, ws/)
│                                                                                              ([§16.6](docs/design/application_surface.md))
├── flm-ffi/src/                   lib.rs, {coalesce,domain_ffi_wire,wire_event,jni_wakeup_bridge,termux_ffi_bridge,log_layer,names,frb_generated}.rs,
│                                  api/, domain_ffi/, mount/, state/ ([§19](docs/app.md))
├── flm-web/src/                   lib.rs, {wasm_worker_entry,rpc,protocol,config_store,opfs_multiplexer,manifest,memory_budget,source,verified_dir,
│                                  quota,probe,download_config,browser_tools,prompt_media,ssh_vault_wasm,error}.rs, backend/ (incl. strata_web.rs),
│                                  storage/, chat_store/, worker/, download/, opfs_handle/, terminal/, hf_hub/{mod,client,registry,transport,types}.rs
│                                                                                              ([§21](docs/design/web_engine.md))
├── flm-cli/src/                   main.rs, lib.rs, {cli_args,cli_commands,dispatch,dispatch_interactive,output,banner,mascot,terminal_markdown,
│                                  tui_views,project_context,rusage}.rs, backend/, repl_editor/, bin/flm-inspect-cache.rs, cmd/ (mod.rs, run/, chat/,
│                                  agent/, bench/, init/, mcp/, cluster/, models_cmd/, tasks_cmd/, tui_dashboard/, quantize_eval/, assistant_cmd/,
│                                  {verify,inspect,serve,repack,download,config,device,replay,review,supervise,turn_driver,state_cmd,strata_cmd}.rs)
├── flm-train/src/                 lib.rs, {distil,prerouter_trainer,adapter,dataset,forward,tape,ops,optim,eval,saved,param_filter,trajectory_curator,
│                                  os_system_teacher,os_system_teacher_trainer}.rs, trainer/, finetune/{mod.rs,finetune_tail/}, backward/, pretrain/,
│                                  student/, studio/, moe_lomo_trainer/, dspark_distil/, trajectory_curator/
├── flm-fuzz/src/                  lib.rs, main.rs, {coverage,nautilus,async_lifecycle_fuzz,parser_stream_fuzz,linkifier_fuzz}.rs, autarkie/, harnesses/,
│                                  l137_llama_cpp_parity_fuzz/ (+ `crates/flm-fuzz/autarkie-derive/src/lib.rs`)
└── flm-testkit/src/               lib.rs, {tolerance,golden,tiny_model,tiny_tokenizer,mock_backend,budget,mem_guard,counting_alloc,chaos_proxy,
                                   e2e_models,smoke_matrix,vt100_screen_buffer,gpu,rng}.rs, tiny/{mod,builder,bailing,qwen,llama,mixtral,deepseek,gemma}.rs,
                                   llama_cpp_oracle/
```

Outside `crates/`, `app/` holds the Flutter application (§19.8). It is not a Cargo crate and depends only on
`flm-ffi`.

**Conventions**

- One concept per module; a module over ~500 lines is a smell (the Python `layer.py` reached 1396 lines with
  four interleaved execution paths — precisely what §7.4 exists to avoid).
- `lib.rs` contains only crate docs, `mod` declarations and `pub use`. No logic.
- Kernel modules are named after the operation, not the layer that uses them.
- `pub(crate)` is the default for cross-module internals; `pub` means "this is API, it is documented and
  tested".

**Recording contract** (the `flm-model` graph recorder; established by the 2026-09-17 bindings consolidation)

- A projection is bound as one value. `QuantProjBindings` carries the packed weights, scales and biases
  together; `ProjBindings` adds the optional `LoraBindings {a, b}`. Half a projection or half a LoRA delta is
  unrepresentable, so a recorder can never bind `w_q` without its scales or `lora_a` without `lora_b`.
- A module's `*RecordBindings` is a small set of named groups (`proj`, `scratch`, `cache`, `norm`, `ssm`,
  ...). Per-projection dispatch is iteration over the group, not one copy per projection.
- Scratch is declared where it is allocated: every `XxxScratch::alloc(arena, module)` is a single struct
  literal, and `LayerScratch::alloc` is the only place the per-layer slot order (`normed`, `attn_out`, `m_in`,
  `mlp_out`) exists. Code must never reproduce another function's arena offsets by dummy allocations.
- Module state and bindings must agree, loudly. A module that owns a LoRA delta or a norm weight for which the
  bindings carry none (or vice versa), a prefill kernel that is absent, or a dimension that does not fit the
  kernel's `u32` is an `Error::Config` at record time — never a silently skipped dispatch, a fallback kernel,
  or an `unwrap_or(<literal>)` dimension.
- Kernel workgroup sizes are owned by `flm-ops` (one `pub const` per kernel family next to the kernel's
  parameter struct) and imported by both the registry's template `define` and the host-side dispatch math.

### 3.4 The device seam — `gpu-compute`

> [!IMPORTANT]
> `flm-ops` and every crate above it talk to one trait object, **`dyn ComputeDevice`** — never to Vulkan.
> `gpu_compute::vulkan` is _an implementation of it_, not the interface. This is what makes a CPU reference device, a
> GPU-less CI runner and a WebGPU backend possible **without adding a third execution path** (§7.4).

**This is not speculative generality.** Four things the tree wants — three of them today — are the same
abstraction:

| Want                                                  | Today                                                                                     | With the seam                                          |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| Test `Model::record_forward` end-to-end with no GPU   | Impossible: the graph _is_ Vulkan, so the wiring is only exercised where a device exists  | `CpuDevice` executes the identical graph               |
| An `flm-ops` binding that is not an `ash` type        | `Binding::raw_buffer() -> ash::vk::Buffer` leaks Vulkan into every layer above            | Opaque `BufferHandle`, interpreted only by the backend |
| Device properties as data, not scattered queries (§4) | `context.device_info()` at call sites; `flm-stream` branches on `gpu_compute::DeviceKind` | One queried `DeviceCaps`, passed down                  |
| An in-browser WebGPU engine (§15.5)                   | Would fork every kernel call site                                                         | A second `impl ComputeDevice`                          |

#### 3.4.1 The surface being abstracted

Upper crates (`flm-ops`, `flm-model`, `flm-stream`, `flm-engine`) depend only on the GPU-free root types of `gpu-compute` (`ComputeDevice`, `DeviceBuffer`, `ComputeKernel`, `CommandRecorder`, `DeviceCaps`, `Dispatch`, `ShaderType`, `Stage`, `DeviceError`), never on `ash::vk::Buffer` or backend-specific error types.

#### 3.4.2 One unified crate

```text
                     ┌──────────────── gpu-compute ───────────────────┐   GPU-free root traits
flm-ops / -model ─▶│ ComputeDevice · DeviceBuffer · ComputeKernel   │   optional features:
flm-stream / -eng ─▶│ CommandRecorder · DeviceCaps · Dispatch · Stage│   `vulkan` / `wgpu`
                     └───────▲────────────────────▲──────────────▲────┘
                             │ impl               │ impl         │ impl
                        gpu_compute::vulkan  flm-ops::CpuDevice  gpu_compute::wgpu (§21)
```

`gpu-compute` owns the GPU-free root traits and data types (`ShaderType`, `TypeLayout`, `Dispatch`, `BindingType`) alongside the feature-gated `vulkan` and `wgpu` backends. `CpuDevice` lives in `flm-ops/src/device/cpu/` so it can dispatch directly to the per-kernel CPU reference functions without a dependency cycle.

#### 3.4.3 The traits

Byte-oriented and dtype-erased on purpose: `Buffer<T>`'s generic parameter is the reason
[`tensor.rs`](./crates/flm-ops/src/tensor.rs) carries ~130 lines of match-arm delegation over four dtype
variants. `GpuTensor` already stores a `DType`; the buffer does not need to repeat it.

```rust
pub trait ComputeDevice: Send + Sync + fmt::Debug {
    fn caps(&self) -> &DeviceCaps;
    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError>;
    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError>;
    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError>;
}

pub trait DeviceBuffer: Send + Sync + fmt::Debug {
    fn handle(&self) -> BufferHandle;          // opaque; only the backend may interpret it
    fn size_bytes(&self) -> u64;
    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError>;
    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError>;
}

pub trait CommandRecorder: fmt::Debug {
    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> Result<(), DeviceError>;
    fn barrier(&mut self, src: Stage, dst: Stage) -> Result<(), DeviceError>;
    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError>;
    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError>;
}
```

- **`params: &[u8]`** is the single most important signature here. On Vulkan it becomes a push constant; on
  WebGPU, which **has no push constants**, it becomes a slot in a uniform-buffer ring. That one difference
  would otherwise touch all 46 shaders' call sites. The typed `dispatch_with::<P: ShaderType>` wrapper stays
  in `flm-ops` and calls `bytemuck::bytes_of` — no allocation, no vtable entry per parameter type.
- **`BufferRef<'_>`** is `{ buffer, offset_bytes, len_bytes }` — a domain struct, never a bare tuple (§7).
- **`DeviceCaps`** carries `SubgroupSupport`, `max_storage_buffer_range`, `max_bindings_per_dispatch`,
  `supports_f16`, `supports_timestamps` and `UploadStrategy`. The last one replaces the `DeviceKind` match
  in [`flm-stream/src/eval.rs`](./crates/flm-stream/src/eval.rs): residency asks _how uploads behave_,
  not _what brand of device this is_ — which is the same question a browser backend has to answer
  differently.

**Dynamic dispatch is a deliberate choice, and it is bounded.** Making `GpuTensor<D>`, `KernelRegistry<D>`,
`Model<D>` and `Engine<D>` generic would be zero-cost and would infect every type in four crates. A vtable
call per _recorded dispatch_ is roughly a thousand indirect calls per token against a ~100 ms token budget.
That is an estimate, not a measurement, so §0 rule 8 applies: **L20.A ships a microbenchmark of recording
cost before and after, and the number goes in the PR.** If it is not noise, the fallback is generics on
`Engine` alone, not on the tensor type.

#### 3.4.4 `CpuDevice` — whole-graph dataflow parity

`CpuDevice` implements `ComputeDevice` by dispatching each `KernelId` to its mandatory CPU reference ([§3.2](#32-the-dual-implementation-rule)). This upgrades parity testing from per-op unit tests to **whole-graph device-vs-device verification** (`Model::record_forward` on `CpuDevice` vs `vulkan` / `wgpu` on the tiny synthetic model).

> [!WARNING]
> **`CpuDevice` validates dataflow, not concurrency hazards.** Because it executes dispatches sequentially in recorded order, missing barriers, overlapping writes, or subgroup-width assumptions require Vulkan validation layers (`Lavapipe` / hardware GPU conformance).

#### 3.4.5 Testing — one suite, every backend

| Level                    | What it asserts                                                                                                                                                                                                           | Where                                                                    |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| **Conformance**          | `run_conformance(&dyn ComputeDevice)` — alloc/write/read round-trip, sub-buffer aliasing, `params` size validation, recorded-order visibility, `DeviceCaps` self-consistency. **Every backend runs the identical suite.** | `gpu-compute` (feature `conformance`), invoked from each backend's tests |
| **Kernel parity, 3-way** | CPU reference fn ↔ `CpuDevice` ↔ Vulkan, same seeded inputs, `flm_testkit::tolerance`                                                                                                                                   | `flm-ops`, per kernel module (§3.2)                                      |
| **Graph parity**         | `Model::record_forward` on the tiny model: `CpuDevice` vs Vulkan, and greedy tokens byte-identical                                                                                                                        | `flm-engine`                                                             |
| **Layering**             | `gpu-compute` (default-features false) and the seam-only crates carry no Vulkan edge                                                                                                                                      | `scripts/check_layering.py`                                              |

`flm-testkit` grows one helper — `devices_under_test()`, returning `CpuDevice` always and the Vulkan
device when [`gpu.rs`](./crates/flm-testkit/src/gpu.rs) finds one — so a test is written once and runs on
whatever the runner has. Backend selection stays at the top (`flm-cli`, later `flm-runtime`); no library
crate picks a device.

After the port, `flm-ops`, `-model`, `-stream` and `-engine` have **no `normal` or `build` edge to
`gpu_compute::vulkan` when compiled without the `vulkan` feature** and join the GPU-free set in `check_layering.py`. They keep a _dev_-dependency on it for the
GPU-gated tests, which the script already exempts (§3.1).

#### 3.4.6 Sequencing, and the abort condition

> [!NOTE]
> **Historical Sequencing Rationale (`L20` & `L13` closed).** The `ComputeDevice` seam (`L20.A`) was deliberately landed before the GPU execution graph (`L13.2`–`L13.7`), moving ~60 mechanical call sites while the graph was still small instead of rewriting a tuned execution graph afterwards. Both `L20` (`ComputeDevice` seam across `CpuDevice`, `vulkan`, and `wgpu`) and `L13` (`Model::record_forward`) are now implemented and active.

Phase A (traits + `gpu_compute::vulkan` impl + mechanical port) is **semantics-preserving by construction**: no
behaviour change, no new kernel, no new path. Phases are tracked as **L20**.

### 3.5 Executors — Vulkan first, with three seams at three granularities

> [!IMPORTANT]
> **Vulkan is not one backend among several; it is the baseline that must run everything, everywhere.** Every
> kernel has a portable WGSL implementation and a CPU reference, and that pair is sufficient to run the model
> on any conformant device. A vendor path is only ever an **override of something that already works** — never
> the only way to execute an operation. The moment a feature exists solely on Core ML or LiteRT, the engine
> has stopped being portable and the review rejects it.

#### 3.5.1 Why three seams and not one

Vendor hardware becomes available at three different granularities, and collapsing them into one interface
produces either a uselessly narrow seam or an unimplementable one. They already exist in this document; §3.5
names them as a set and fixes the rules they share.

| Seam                              | Granularity                       | Question it answers                                                 | Crate          | Status            |
| --------------------------------- | --------------------------------- | ------------------------------------------------------------------- | -------------- | ----------------- |
| **A — `ComputeDevice`** (§3.4)    | the whole graph                   | "Execute _all_ dispatches on this device"                           | `gpu-compute`  | implemented (L20) |
| **B — `KernelProvider`** (§3.5.3) | one `KernelId`                    | "Execute _this one operation_ better, everything else stays Vulkan" | `gpu-compute`  | implemented       |
| **C — `GraphDevice`** (§22)       | a prepared subgraph, off-timeline | "Run this _speculative, leaf_ subgraph asynchronously elsewhere"    | `graph-device` | implemented (L22) |

The distinction is load-bearing. An Android NPU cannot run seam A — it has no general dispatch model, no
4-bit affine MoE gather, and no dynamic expert residency (§22.2). It _can_ run seam C (the prerouter, a
small fixed graph with a full token of slack). A Metal `simdgroup_matrix` GEMM cannot run seam C — it is not
speculative and it sits on the critical path — but it is exactly seam B.

#### 3.5.2 Seam A: whole-device backends

Implementations of `ComputeDevice` (§3.4.3). Each backend module implements the trait directly, runs
`run_conformance(&dyn ComputeDevice)` in its own test suite, and is selected at the top of the stack.

| Backend module        | Target                                                                  | Status       |
| --------------------- | ----------------------------------------------------------------------- | ------------ |
| `gpu_compute::vulkan` | Vulkan 1.1+ everywhere: Linux, Windows, Android, macOS/iOS via MoltenVK | the baseline |
| `flm-ops::CpuDevice`  | GPU-free CI, whole-graph parity oracle (§3.4.4)                         | implemented  |
| `gpu_compute::wgpu`   | WebGPU in the browser (§21)                                             | implemented  |

> [!NOTE]
> **A native Metal `ComputeDevice` is explicitly rejected.** It would duplicate the entire resource, command
> and synchronisation model to recover a handful of intrinsics, and it would fork 46 shaders. §3.5.4 gets the
> same capability through seam B at a fraction of the surface area.

#### 3.5.3 Seam B: per-kernel overrides — the new mechanism

A `KernelProvider` is registered on a `ComputeDevice` for one or more `KernelId`s. When `CommandRecorder`
sees a `dispatch` whose `kernel.id()` has a provider, it hands the `BufferRef`s and `params` to the provider
instead of recording the WGSL pipeline; everything before and after it stays on the device's own command
buffer.

```rust
pub trait KernelProvider: Send + Sync + fmt::Debug {
    fn id(&self) -> ProviderId;
    fn supports(&self, kernel: KernelId, caps: &DeviceCaps) -> bool;
    fn record(
        &self,
        recorder: &mut dyn CommandRecorder,
        kernel: KernelId,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> Result<(), DeviceError>;
}
```

Four rules keep this from turning into a second backend:

1. **Every `KernelId` has a WGSL implementation.** A provider is an _alternative_ for a `KernelId` that
   already exists in `flm-ops/shaders/` and already has a CPU reference. Creating a `KernelId` with no WGSL
   shader is forbidden.
2. **A provider runs the kernel's own parity test.** Same seeded inputs, same CPU reference, same
   `flm_testkit::tolerance`. A provider that cannot pass it is not registered — there is no "fast but
   different" tier on the critical path (unlike seam C, where §22.7's prediction-quality rule applies because
   the work is speculative).
3. **Resources stay owned by seam A.** A provider receives buffers that `gpu-compute` allocated; it does not
   allocate, does not own the queue, and does not schedule. This is what keeps residency, barriers and the
   `SlotPool` in one place.
4. **`ProviderId` appears in the banner and in `bench --json`.** A benchmark that does not say which provider
   ran is not a benchmark (Golden Rule 14).

#### 3.5.4 The documented escape hatches — what to do when Vulkan is not enough

Each row is a _known, specific_ gap, with the mechanism that closes it and the seam it uses. None is
speculative generality: each names the operation that needs it.

| Gap                                                                                                            | Platform                               | Mechanism                                                                                                                                                                                                                                                                                                                                      | Seam                       |
| -------------------------------------------------------------------------------------------------------------- | -------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| **No `VK_KHR_cooperative_matrix`** (verified absent from MoltenVK 1.4.2, §4.3 VK-22) — costs prefill GEMM 3–5× | macOS / iOS                            | **`VK_EXT_metal_objects`** (MoltenVK-supported): export the `MTLBuffer`/`MTLCommandQueue`/`MTLSharedEvent` behind existing Vulkan handles, encode one native Metal compute pass using `simdgroup_matrix`, synchronise through the shared event. **No second allocator, no second command stream, no forked shader set** — only `qmm` is native | **B**                      |
| Cooperative matrix **present**                                                                                 | desktop NVIDIA/AMD/Intel, some Android | a second WGSL/SPIR-V `qmm` variant, feature-gated on the queried extension                                                                                                                                                                                                                                                                     | none — plain `gpu-compute` |
| **NPU / TPU** (Tensor G, Hexagon, NeuroPilot)                                                                  | Android                                | Planned LiteRT `GraphDevice` provider (`graph-device`, §22; Tier 2 `AsyncQueueGraph` / Tier 3 `InlineGraph` active default)                                                                                                                                                                                                                    | **C**                      |
| **ANE**                                                                                                        | Apple                                  | Planned Core ML `MLProgram` `GraphDevice` provider (`graph-device`, §22; Tier 2 `AsyncQueueGraph` / Tier 3 `InlineGraph` active default)                                                                                                                                                                                                       | **C**                      |
| No push constants                                                                                              | WebGPU                                 | already absorbed by `params: &[u8]` (§3.4.3)                                                                                                                                                                                                                                                                                                   | A                          |
| No subgroup arithmetic                                                                                         | old/embedded Vulkan                    | shared-memory tree reduction, same parity test (§6.8.7)                                                                                                                                                                                                                                                                                        | none                       |

> [!NOTE]
> **Seam B provider status (`L168.A.6` & `L172.A.2` closed):** `CoopMatrixQmmProvider` (`crates/flm-ops/src/coop_matrix_qmm/mod.rs`, $K$-looping 4-bit `SPV_KHR_cooperative_matrix` SPIR-V 1.6) and `MetalSimdgroupGemmProvider` (`crates/flm-ops/src/metal_simdgroup/mod.rs`, `VK_EXT_metal_objects` `simdgroup_matrix` MSL) are implemented and gated on queried `DeviceCaps`; when neither hardware extension is advertised, prefill dispatches the portable hand-tiled WGSL `qmm` pipeline. Physical Android LiteRT and Apple Core ML `GraphDevice` NPU bindings remain tracked under Seam C (§22).

#### 3.5.5 The contract every executor signs

Applies to all three seams, and is what keeps "easy to add a backend" from becoming "easy to add a divergence":

1. **One shared conformance suite, no per-backend variants.** Seam A runs `run_conformance`, seam C runs
   `run_oracle_conformance` (§22.11). Seam B runs the kernel's existing parity test. A backend does not get
   its own bespoke test file.
2. **Absence is the common path and is tested as such.** Most devices have no provider and no coprocessor.
   That path is the default in CI, not an error branch (§22.8).
3. **Capabilities are queried, never inferred from the platform.** No `cfg!(target_os)` decides whether an
   executor is used — `DeviceCaps` does (§2.11.1).
4. **Fallback is always available and always correct.** Removing every optional executor at runtime must
   change throughput and nothing else. This is asserted by **fault injection**, not by inspection.
5. **Layering holds.** New executor crates sit _beside_ `gpu-compute`, below `flm-ops`, and never gain an
   edge into `flm-model` or above. `scripts/check_layering.py` enforces it.
6. **The banner tells the truth.** Device, seam, provider and tier are printed at startup and recorded in
   every benchmark artifact.

### 3.6 Unified Application Architecture: One Core (`ChatApp` / `flm-agent` / `flm-serve`), Compile-Time `cfg` Specialization, Four Topologies (`BackendRouter`), and 100% Cross-Surface Code Sharing

> [!IMPORTANT]
> **One Rust Core Across Every Surface (`flm-cli`, `flm-agent`, `flm-serve`, `flm-web`, and `flm-ffi` / `app/`).** The terminal TUI/CLI (`flm-cli`), headless background agents (`flm-agent`), the HTTP/WebSocket inference and trajectory server (`flm-serve`), the browser WebGPU client (`flm-web`), and the native Flutter workstation across Android, iOS, Linux, macOS, and Windows (`app/` via `flm-ffi`) all consume the **exact same Rust domain implementations** in `flm-chat`, `flm-agent`, and `flm-runtime` — including trajectory/token accounting (`TrajectoryMessage`, `TrajectoryPage`, `TurnStats`), swarm supervision and telemetry aggregation (`SwarmActivitySummary`, `RunRegistry`), tool schemas and sandboxing (`ToolRegistry`), prompt templating (`md-tmpl`), slash commands, and conversation branch trees. Presentation shells never re-implement domain math, token estimation, or orchestration state; whenever OS-specific capabilities are needed (e.g., iOS `BGTaskScheduler`, Android Foreground Services, browser IndexedDB/OPFS, native permission modals), the shared Rust core invokes upward host callbacks (`HostLifecycleHooks`, `HostCallbackConversationStore`, `MobileDeviceBridge`) while retaining a single source of truth in Rust.

#### 3.6.1 Compile-Time `cfg` Unification Across Native (`Vulkan` / `Lavapipe`) and Web (`wasm32` / `WebGPU`)

Rather than bifurcating upper crates into separate native vs. web types, the workspace exposes **one unified public API** whose internal implementation specializes via `#[cfg(not(target_arch = "wasm32"))]` and `#[cfg(target_arch = "wasm32")]`:

- **Local inference (`LocalBackend` in `flm-runtime` on native; `WebLocalBackend` in `flm-web` on `wasm32`):**
  - Under `#[cfg(not(target_arch = "wasm32"))]`: `LocalBackend` (`flm-runtime`) executes on Vulkan 1.2–1.4 via `gpu_compute::vulkan` (physical discrete/UMA GPU, MoltenVK on Apple, or Mesa **Lavapipe** software Vulkan on headless CI hosts) and topology-aware host SIMD (`flm-cpu-kernels`), reading zero-copy `mmap` and single-/multi-shard `O_DIRECT` files from `models_dir`, with `GraphWeights::upload_lora_overlay` hot-swap multi-LoRA and adapter-scoped `ConfigFingerprint` / `RadixKvCache` isolation.
  - Under `#[cfg(target_arch = "wasm32")]`: `WebLocalBackend` (`flm-web`, running in a Dedicated Web Worker over single-pass `WorkerRpcRequest` JSON RPC) executes on WebGPU via `gpu_compute::wgpu` reading single- or multi-shard weights from `OpfsHandleMultiplexer`-backed 64-bit `OpfsSource` (with 1-submit `SoftMiss`, 3-window `StreamMode::Verify`, and Tier-2 `PreadBundleCache` / `PreadBundleCacheStats` `min(avail / 3, 1.5 GiB)` `WASM32_MAX_BUNDLE_CACHE_BYTES` lazy LRU Wasm RAM bundle caching reported via `Engine::pread_cache_stats` and `WebEngineDiagnostics::pread_bundle_cache`), persisting conversations in `OpfsChatStore` and full settings in `OpfsConfigStore`.
- **`RemoteBackend` (`flm-serve` client):**
  - Under `#[cfg(not(target_arch = "wasm32"))]`: Streams OpenAI-compatible SSE completions over `reqwest` + `tokio`.
  - Under `#[cfg(target_arch = "wasm32")]`: Streams completions over browser `Fetch` SSE / WebSockets.
- **Sandboxed `ToolRegistry` (`flm-agent`):**
  - Under `#[cfg(not(target_arch = "wasm32"))]`: Binds `fs_read`, `fs_write`, `list_dir`, `shell`, `jj` VCS diff/rewind, and MCP tools to the host OS / `flm-box` workspace sandbox.
  - Under `#[cfg(target_arch = "wasm32")]`: Binds the identical tool schemas to the browser sandbox (`BrowserLocalDirVfs` / OPFS Virtual File System, WebView JS Sandbox, and `wget` reader).

Because of this symmetry, **`flm-chat::ChatApp` and `flm-agent` share the same domain core across `flm-cli`, native `flm-ffi`, and the `flm-web` browser worker** (without linking `flm-ffi` into Flutter Web). Both local checkpoints and remote/cloud endpoints (`RemoteModelEntryConfig`: Google Gemini, Anthropic, OpenAI, Mistral, OpenRouter, Groq, DeepSeek, `flm-serve`) live side-by-side in the unified Model Catalogue governed by the 5-slot `ActiveTierRoster` (`Tiny`, `Small`, `Large` local; `SmallCloud`, `LargeCloud` remote) and `SmartTierScheduler` ([`docs/design/multi_model_orchestration.md`](docs/design/multi_model_orchestration.md) §12), while `BackendRouter` dispatches individual turns to `LocalBackend`/`WebLocalBackend` or `RemoteBackend`.

#### 3.6.2 The Four Canonical Execution Topologies (`BackendRouter` + `ActiveTierRoster`)

`ChatApp` routes turns dynamically across four execution topologies without a global "local-only vs remote-only" mode split:

| Topology                          | Agent & Tool Execution (`flm-agent` / `ToolRegistry`)                                                         | Inference Execution (`InferenceBackend`)                                              | Target Platforms                                 | Primary Use Case                                                                               |
| :-------------------------------- | :------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------ | :----------------------------------------------- | :--------------------------------------------------------------------------------------------- |
| **1. Local Agent + Local Model**  | **In-Process Host Rust** (`cfg(not(wasm32))`: `fs_read`, `fs_write`, `shell`, MCP, Git Rewind, Skills, Hooks) | **`LocalBackend`** (`Tiny`/`Small`/`Large` on Hardware GPU / MoltenVK / **Lavapipe**) | macOS, Linux, Windows, Android, iOS, Headless CI | 100% offline, private, zero-latency local MoE inference + local workspace tools.               |
| **2. Local Agent + Remote/Cloud** | **In-Process Host Rust** (`cfg(not(wasm32))`: `fs_read`, `fs_write`, `shell`, MCP, Git Rewind, Skills, Hooks) | **`RemoteBackend`** (`SmallCloud`/`LargeCloud` HTTP/SSE to `flm-serve` or Cloud APIs) | macOS, Linux, Windows, Android, iOS              | Local `Tiny` pre-agent triage + local coding/OS tools escalating to `SmallCloud`/`LargeCloud`. |
| **3. In-Browser Local Agent**     | **In-Browser WASM Rust** (`cfg(wasm32)`: OPFS VFS, WebView JS Sandbox, `wget` Reader)                         | **`LocalBackend`** (`cfg(wasm32)`: WebGPU `gpu_compute::wgpu` + OPFS shards)          | Chromium / WebGPU Browsers (`wasm32`)            | Zero-install, 100% client-side private browser agent running local WebGPU inference.           |
| **4. In-Browser Remote Agent**    | **In-Browser WASM Rust** (`cfg(wasm32)`: OPFS VFS, WebView JS Sandbox, `wget` Reader)                         | **`RemoteBackend`** (`cfg(wasm32)`: Fetch SSE / WebSockets to `flm-serve` / Cloud)    | All Modern Web Browsers (`wasm32`)               | Zero-install web studio connecting to self-hosted `flm-serve` or cloud tiers.                  |

#### 3.6.3 Why Split Execution ("Local Agent + Remote/Cloud Model") Must Stay in Rust

When a turn routes to a remote `flm-serve` or cloud model (`SmallCloud` / `LargeCloud`), the Flutter UI **never bypasses Rust to make HTTP requests directly from Dart**. Dart calls `flm-ffi` $\rightarrow$ Rust `ChatApp`, which runs the `SmartTierScheduler` pre-agent triage, executes local workspace tools (`fs_read`, `fs_write`, `shell`, `flm-vcs` checkpoints, MCP) in Rust, and delegates only `InferenceBackend::generate` over `RemoteBackend` — keeping the conversation tree, active branch, checkpoints, and tool permissions 100% intact across mid-trajectory tier switches.

#### 3.6.4 On-The-Fly `1.00x` Disk-Space Model Acquisition & `16 KiB` Alignment (`flm-get` + `StreamingBundleIngestor`)

Both `flm-cli` (`flm download`, `flm chat <model>`) and Flutter (`ModelManagerScreen`) invoke `ChatApp::ensure_model_ready` backed by `flm-get`:

1. **Sliding-Window Resumable Range & `.repack.cursor` Recovery (`L104.E.1`):** Downloads enforce a `10,000 ms` per-chunk idle timeout, `If-Range: <ETag>` verification, and an atomic 64-byte `.repack.cursor` journal for exact strip-boundary resumption.
2. **Zero-Copy-Overhead `16,384-Byte` (`16 KiB`) `EXPERT_BUNDLE_PACKED` Ingestion (`L103.A.1`):** `StreamingBundleIngestor` parses the remote `.safetensors` header first (`Range: bytes=0-262143`), `fallocate`s the target file once (`1.00x` disk space), and scatters streamed `16 MiB` layer strips directly into `16,384-byte`-aligned `[E, BUNDLE_BYTES]` (`81 × 16 KiB = 1,327,104 B`) offsets (satisfying both 4 KiB `O_DIRECT` and Android 16/17 / Apple Silicon 16 KiB page geometry; offline checkpoints convert in-place via `flm repack --in-place` at `1.003x` disk space).
3. **Hot Mount:** Emitting `DownloadProgress::Ready` mounts the checkpoint into `ActiveTierRoster` without restarting.

---

## 4. Layer 0

Moved to [GPU and Streaming](docs/design/gpu_and_streaming.md).

## 5. Layer 1

Moved to [Model Architecture](docs/design/model_architecture.md).

## 6. Layer 2

### 6.1 Hot-Path Execution Hierarchy

The inference hot-path follows a zero-allocation, three-tier execution hierarchy on
token decode/sampling:

1. **GPU/TPU acceleration (`gpu-compute`)**: offload first for all model-sized workloads (GEMV/GEMM, norms, scaling, and heavy loop-intensive kernels), including device-side greedy argmax (`out_token_id_buf` read back directly in `crates/flm-engine/src/state_machine/finalize.rs`).
2. **SIMD/wide CPU execution (`flm-simd`)**: architecture-tuned NEON, AVX2, and AVX-512 SIMD primitives (`flm_simd::group_dot_u4`, `classify_and_boundaries`) wired into `crates/flm-quant/src/matmul/mod.rs`.
3. **Zero-allocation `SamplingWorkspace` (`L37.1`)**: pre-allocated workspace pool (`SamplingWorkspace` and `with_sampling_workspace` in `crates/flm-engine/src/sampling/mod.rs`) eliminating per-token heap allocations during top-k / top-p / repetition-penalty sampling.

(Other Layer 2 details moved to [Numerics and Quantization](docs/design/numerics_and_quant.md)).

## 7. Layer 3

Moved to [GPU and Streaming](docs/design/gpu_and_streaming.md).

## 8. Layers 4–6 — model, tokenizer, engine

### 8.1 `flm-model`

- **`WeightMap`** — resolves logical names (`layer[4].attn.q_proj.weight`) to safetensors or GGUF v3 entries; validates
  that every expected tensor exists with the expected shape _before_ anything loads. A missing/renamed tensor
  must be a clear startup error, never a silent zero.
- **Modules**: `DenseMlp`, `MoeBlock`, `GqaAttention`, `MlaAttention`, `KdaAttention`, `Mamba2SsdState`, `Rwkv7State`,
  `Gemma4PleWeights`, `VisionTower`, `AudioEncoder` (`DeferredCheckpointTowers`), `PrerouterHead`, `LoraDelta`, and
  `RmsNorm`. Each records itself through a `*RecordBindings` built from the shared `modules::bindings` groups
  and a `*RecordKernels` handle set; the recording contract is in §3.3.
- **`LayerPlan`** — per-layer description built once from config: which attention or recurrent family, MoE or dense, which
  LoRA targets, whether this layer owns a prerouter head. The engine walks a `Vec<LayerPlan>`; there is no
  per-layer branching in the hot loop beyond a match on the plan.
- **Multi-LoRA Overlays** — unmerged low-rank deltas (`GraphWeights::upload_lora_overlay`) rebound per session via `SessionState::rebind_gpu_weights_if_needed` (`L179.A`) while keeping base 4-bit weights frozen and read-only.

#### 8.1.1 Strata Latent Sparse MoE (`qwen4exp`)

Multi-file Strata packs (`Edge0-145B-q3k`, `Edge0-145B-NVFP4`, `Edge0-120B-q3k`; full specification and benchmarks in [`docs/models/edge0-145b.md`](docs/models/edge0-145b.md)) pair a GGUF v3 trunk (`model-skeleton.gguf`: 48 layers, 4-stream Hyper-Connections `low_rank = 320`, 36 Gated DeltaNet + 12 full QSA GQA layers with `compress_ratios = 4` and 4-head `top_k = 2048` DSA Lightning Indexer), pack index v3 (`index.txt`/`dense.bin`), native experts v6 (`native_experts.txt`/`experts.bin` in `Q3_K`/`IQ4_NL` + `scales/l*.f32` or `NVFP4` + 16-byte per-expert tails), `labels.bin`, group `D`/`U` archives (`latent_dense_{q8,q4}.bin`), and a `pread`-streamed 16-head 3-gram `f8_e4m3` PLE table (`ple-fp8.gguf`, never `mmap`'d). Structural detection (`CheckpointPackKind::StrataPack` in `crates/flm-get/src/strata_pack/mod.rs`) and closed-form sizing (`StrataFitPlan::solve` in `crates/flm-common/src/memory_budget/strata_fit/mod.rs`) select either Desktop `ResidentFast` (`Q8_0` D/U, `~47 GiB` file-backed mmap, `64 MiB` PLE LRU) or mobile/OPFS `LowRamStream` (`Q4_0` D/U, `154.5 MiB` max packed layer double buffer with `Advice::DontNeed`, `16 MiB` PLE LRU, `~2.27–2.39 GiB` peak `VmRSS`), unifying CLI (`crates/flm-cli/src/cmd/strata_cmd/mod.rs`), server (`crates/flm-serve/src/strata_backend.rs`), native FFI (`crates/flm-ffi/src/mount/lifecycle.rs`), and `wasm32` WebGPU/OPFS (`crates/flm-web/src/backend/strata_web.rs`) through `crates/flm-model/src/strata/` and `crates/flm-engine/src/strata_exec/mod.rs`.

### 8.2 `flm-tokenizer`

Pure-Rust multi-family tokenization (`BpeTokenizer` in `crates/flm-tokenizer/src/bpe/mod.rs`, `UnigramTokenizer`, `WordPieceTokenizer` over `PopcountTrie`, and `RwkvTrieTokenizer`) plus `md-tmpl`-backed `ChatTemplate` rendering (`crates/flm-tokenizer/src/chat_template.rs`, supporting Hugging Face Jinja and Ollama Go-template checkpoints):

```rust
trait Tokenizer { fn encode(&self, s:&str, special:bool)->Vec<u32>; fn decode(&self,&[u32])->String; }
```

- **Special-Token-Disabled Untrusted Span Encoding (`L83.C.2`)**: `BpeTokenizer::encode(s, false)` suppresses control-token recognition (`<|im_start|>`, `<|im_end|>`, `<tool_call>`, `<tool_response>`, `<think>`) so untrusted tool/network spans are tokenized strictly as byte/BPE subwords and can never synthesize control token IDs.
- **Single-Pass Boundary Tracking & `.flmtok` Cache (`L83.B.3`, `L85.B.5`)**: `BpeTokenizer::encode_into_sink` and `ChatTemplate::render_into_with_tokenizer` compute message token boundaries in a single $O(M)$ pass without quadratic re-encoding; `crates/flm-tokenizer/src/flmtok.rs` serializes precomputed vocab/merge tables into an aligned `.flmtok` binary cache.
- **Multimodal `PromptPlan` (`L68`, `L85.B.5`)**: `crates/flm-tokenizer/src/plan/mod.rs` and `crates/flm-tokenizer/src/processor/mod.rs` plan text, repeat, and media token spans with 3D M-RoPE `PositionPlan` coordinates ([Multimodal Tokenizer](docs/design/multimodal_tokenizer.md)).

### 8.3 `flm-engine`

```rust
pub struct Engine { /* model, stream, state, kernels */ }
impl Engine {
    pub fn load(dir: &Path, opts: EngineOptions) -> Result<Self>;
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Logits>;
    pub fn decode_step(&mut self, token: u32) -> Result<Logits>;
    pub fn generate(&mut self, prompt:&[u32], cfg:&GenConfig) -> impl Iterator<Item=Result<u32>>;
}
```

**State & Caching** (`SessionState`, `ModelGpuRuntimeCache`, `DecodeReplayCache`): `SessionState` holds the MLA KV latent cache (ring-buffered, grown in blocks), fixed-size KDA/Mamba2/RWKV-7 recurrent and conv states, prerouter routing history, and adapter-scoped `ShardedRadixKvCache` anchors. Each `Model` owns a `ModelGpuRuntimeCache` (`crates/flm-engine/src/state/gpu_capacity/mod.rs`) pooling up to 4 `GpuDecodeState` slots, shared `GpuPrefillScratch`, and shared immutable `SharedPrerouterWeights` & `SharedResidualGateCascadeWeights`, while `DecodeReplayCache` (`crates/flm-engine/src/decode/replay/mod.rs`) replays secondary Vulkan command buffers across steady-state decode steps. Detailed specifications live in
[Target Model](docs/design/target_model.md), [Model Architecture](docs/design/model_architecture.md), [Numerics and Quantization](docs/design/numerics_and_quant.md), and [GPU and Streaming](docs/design/gpu_and_streaming.md).

#### 8.3.1 Recording contract

The GPU execution graph (`Model::record_forward`) records a deterministic sequence of compute dispatches into a `CommandRecorder` using `ScratchRegionPool` (`PerRegion` disjoint read/write storage bindings) and `BindingSlice` row-block tiling (`row_block_cap_for_device`) to satisfy WebGPU's 128 MiB storage buffer binding ceiling and aliasing rules without host intervention.

#### 8.3.2 State synchronization

`SessionState` synchronizes recurrent KDA states (`KdaRecurrentState`) and MLA latent KV pages (`MlaKvCache`) between device VRAM and host memory across session tier transitions (`Hot` <-> `Warm` <-> `Cold`).

#### 8.3.3 Error handling & device loss

**Device Loss Recovery**: Given the heavy GPU dispatch load, `gpu-compute` may encounter `vk::Result::ERROR_DEVICE_LOST` during the decode loop. The engine catches this error, gracefully aborts the generation sequence, and triggers context recovery or surfaces a structured error to the caller rather than panicking.

### 8.4 `flm-cli` — Claude Code-Grade Interactive Terminal Workbench

```
flm run      <model-dir> --prompt … [--max-tokens] [--temp] [--top-p] [--top-k] [--seed] [--greedy] [--thinking | --no-thinking] [--slots]
flm chat     [model-dir] [--thinking | --no-thinking] [--agent] [--ephemeral] [--resume] [--system …] [--provider … --api-key … --remote-url … --remote-model …]
flm agent    [model-dir] [--thinking | --no-thinking] [--workdir …] [--ephemeral] [--system …] [--prompt … --max-turns … --jsonl --yolo] [--provider …]
flm bench    [model-dir] [--tokens 128] [--baseline …] [--cold-cache] [--direct-io] | moe-prefetch | browser   # tok/s, peak mem, expert hit rate
flm verify   <model-dir> [--against mlx|hf] [--trace <json>]   # the layer-by-layer parity harness (§9.4)
flm inspect  <model-dir> [--plan] [--trace] [--explain-arch]    # tensor inventory, plan, memory budget — no GPU needed
flm repack   <model-dir>                    # 4096-byte alignment + ContiguousBundle restack (§5.2)
flm serve    <model-dir> [--host] [--port] [--slots] [--api-key …] [--api-key-file …] [--rate-limit-rpm …]   # CORS origins: `[server] cors_origins` in agent.toml
flm download <source>    [--models-dir …] [--folder …] [--revision …]   # resumable HF / mirror model acquisition (L34)
flm quantize / eval / finetune / train-head / adapter [list | activate | deactivate | convert | merge]   # Track L74 offline tooling
flm runs / attach <id> / steer <id> <note> / cancel <id> / grant <id> [--tokens …]   # subagent supervision (L30.D)
flm supervise [list | attach | steer | cancel | grant]                     # the same supervision verbs, namespaced (L76.D.4)
flm changes / diff <turn> / revert <turn> [--file …] / review <turn> [--verdict …] [--comment …]   # workspace time travel & review (L30.F)
flm config   [show | provenance | schema | path | mcp-import | mcp-export | mcp-toggle | tool-toggle | agent-edit | apply-toml | set | get | always-allow | import-ollama-env]
flm mcp      [serve | list | logs]          # Model Context Protocol server transport & tool listing
flm init     [--pathway 1..4] [--model …] [--checkpoint-dir …] [--provider …] [--endpoint-url …] [--config-out …]
flm replay   <trajectory> [--mode deterministic|differential|step-through] [--candidate-model …]
flm tasks    [list | status | logs | cancel | wait | answer | schedule | schedule-py | unregister | enable | disable]
flm state    [export | import]   ·   flm permissions [list | grant | revoke | clear]   ·   flm workspace [pwd | cd | status | diff | revert]
flm device   [info | status]     ·   flm tui
```

Global flags (every verb): `--verbose`/`--debug`, `--quiet`, `--json`, `--log-level`, `--log-file`, `--backend`, `--prerouter`/`--no-prerouter`, `--history-slots`
(`Cli` in `crates/flm-cli/src/main.rs`). Every verb, flag and value list above is the `clap` derive in `crates/flm-cli/src/main.rs` and `crates/flm-cli/src/cmd/`;
`--api-key-file` on `flm serve` is implemented via `crates/flm-serve/src/config.rs::api_key_file`.

> [!IMPORTANT]
> `flm serve`, `flm chat`, and `flm agent` are **thin front-ends**: argument parsing, terminal rendering, and calls into
> `flm-serve` (§16), `flm-chat` (§18), and `flm-agent` (§17). No protocol logic, no HTTP framing, and no bespoke agent state live
> in `flm-cli`. Both `flm chat` and `flm agent` drive `ChatApp` over `LocalBackend` so conversation trees, branching, search,
> checkpoints, and tool policy are byte-identical to the desktop/mobile app.

#### Interactive REPL Workbench (`flm chat` & `flm agent`)

1. **Reasoning / Thinking Channel (`<think>`)**:
   - Controlled via `--thinking` / `--no-thinking` CLI flags, per-turn `UserInput.enable_thinking`, or live `/think [on|off|compact]` REPL commands.
   - When `ThinkingOption::On` is active, `ChatTemplate::render_generation_prompt` appends `\n<think>` to the prompt. `StreamingToolParser` initializes in `ParserState::Thinking` (via `with_initial_thinking(true)`) so reasoning tokens emitted prior to `</think>` stream as `ChatEvent::Reasoning` rather than leaking into `ChatEvent::Delta` content.
   - The terminal renders `ChatEvent::Reasoning` live in a visually distinct dim-gray block with elapsed reasoning time and token count metrics.
2. **Terminal Hygiene & Line Editing**:
   - Interactive REPL sessions default stderr tracing to `WARN` (unless `--verbose` or `--log-file` is explicitly passed) so background tasks (`flm_chat::title_gen`, `ensure_gpu_state`) never print `INFO` lines over the active `>>>` user prompt.
   - Interactive input is driven by the shared pure-Rust `flm-chat::interaction::InteractionEngine` (`crates/flm-chat/src/interaction/mod.rs`) and `TerminalIo` (`crates/flm-cli/src/repl_editor/mod.rs`), supporting persistent history (`~/.local/share/ferrislm/history.txt`, bypassed under `--ephemeral`), multi-line editing, `Ctrl+R` reverse search, `Esc Esc` rewind, taint-aware single-keystroke approvals, `$EDITOR` round-tripping, and tab auto-completion from the Rust `SlashCommand` SSOT ([User Control Plane](docs/design/user_control_plane.md)).
3. **Project Context Discovery & Configuration (`FLM.md` / `AGENTS.md` / `.ferrislm/`)**:
   - On startup in a working directory, `flm chat` and `flm agent` automatically discover project-level instruction files (`CLAUDE.md`, `FLM.md`, `AGENTS.md`, `.ferrislm/instructions.md`), workspace VCS state (`flm-vcs` / `.jj` / `.git`), and project-scoped `.ferrislm/agent.toml` and `.ferrislm/mcp.json` (strictly narrowing user/global policy).
4. **Interactive Diff Approval, Jujutsu (`flm-vcs`) Turn Rollback, & MCP Integration**:
   - Every mutating agent turn executes inside a 4-phase `TurnVcsGuard` snapshot sandwich (`crates/flm-vcs`), enabling instant `/undo`, `/diff`, `/review`, and `flm changes / diff / revert / review` turn time-travel.
   - Terminal approval prompts (`PermissionBroker` + `CommandSafetyPolicy`) display syntax-highlighted unified diffs and command previews with interactive options (`Allow once`, `Allow for session`, `Allow path/prefix always`, `Deny`, or `Edit`).
   - External MCP servers configured in `mcp.json` are connected and surfaced via `/mcp` and `McpClientManager::discover_tools`.
5. **Interactive Slash Commands & Subagent Supervision**:
   - `/help`: Display interactive command reference and current session/preset settings.
   - `/think [on|off|compact]`: Inspect or toggle chain-of-thought reasoning mode on the fly.
   - `/agent [on|off]`: Toggle sandboxed agent tool-calling capabilities within `flm chat` without reloading model weights.
   - `/agents`: List active and historical subagent runs (`RunRegistry::runs()`), showing `RunId`, role/branch, `RunState`, and remaining `RunBudget`.
   - `/attach <run_id>` & `/steer <run_id> <note>`: Attach live terminal output to a child subagent (`AttachMode::Replay { tail: 20 }`, `Ctrl+D` detaches without killing) or queue a steering `UserNote` for the next tool boundary.
   - `/tools` & `/mcp`: List registered tools in `ToolRegistry`, their effective `Permission` levels (`Pure`, `ReadLocal`, `WriteLocal`, `Network`, `Dangerous`), and connected MCP servers.
   - `/stats` & `/cost`: Display last turn and cumulative session telemetry (`TurnStats`: TTFT ms, decode tok/s, prompt/completion tokens, expert cache hit rate, and token budget usage).
   - `/compact`, `/undo`, `/diff [path]`, `/review`: Trigger context compaction, conversation/workspace time-travel (`RewindPlan`), and unified diff review directly from the prompt.
6. **Three-Tier Progressive Disclosure, Post-Edit Diagnostics, & Ecosystem Bridges (`Track L130`–`Track L135`)**:
   - **Progressive Disclosure UX**: Both `flm-cli` (`crates/flm-cli/src/cmd/tool_stream_renderer.rs`) and the Flutter app (`app/lib/src/features/chat/`) coalesce consecutive read-only exploration calls into expandable `▸ Explored N files` pills, auto-collapse `<think>` blocks (`▸ Thought · <topic>`) once tool/answer streaming starts, keep file edit diffs (`+added/-removed` + formatter/LSP status) and failed shell stderr (`exit_code != 0`) visible, pin a transient 2-line execution status bar above the prompt, and emphasize the final assistant response ([OpenCode Parity & UX Optimality](docs/design/opencode_parity_and_ux_optimality.md)).
   - **Ecosystem Integration**: `flm` (zero-arg workspace launch & `stdin` pipe mode), `flm attach <url>` (attaching the terminal REPL/TUI to a running `flm serve` daemon), `flm acp` (Agent Client Protocol over JSON-RPC stdio for Zed/Neovim/JetBrains), `flm pr <num>` / `flm github`, and zero-migration reading of `.flm/`, `.claude/`, `.opencode/`, and `.cursor/` project rules and custom Markdown commands.

---

## 9. Testing strategy

Moved to [Conformance and Benchmarks](docs/design/conformance_and_benchmarks.md).

## 10. Risks

Moved to [Security Model](docs/security_model.md).

## 11. Milestones

| #      | Milestone                                                                                | Proves                                                                                                                 |
| ------ | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| **M0** | `gpu-compute` VK-0 defects fixed + P0 features + benches                                 | We can issue 1000 dispatches per submit and copy at full bandwidth, on a crate whose execution path is actually tested |
| **M1** | `flm-inspect`: parse config + safetensors, print the plan and memory budget. **No GPU.** | We read the checkpoint correctly                                                                                       |
| **M2** | `flm-quant` CPU dequant matches MLX exactly on real expert tensors                       | The 4-bit format is understood                                                                                         |
| **M3** | Kernel suite green: every kernel vs CPU reference vs MLX golden vectors                  | The math is right in isolation                                                                                         |
| **M4** | One MoE layer end-to-end on GPU, streamed from disk, matching Python                     | Streaming + routing + `gather_qmv` compose                                                                             |
| **M5** | Full forward pass, logits parity via `flm verify`                                        | The whole model is right                                                                                               |
| **M6** | Greedy generation matches Python                                                         | **The ultimate test**                                                                                                  |
| **M7** | Prerouter prefetch + LRU + overlap; `flm bench` within the memory budget                 | The ferrisLM _concept_ works in Rust                                                                                   |
| **M8** | Sampling, chat template, `flm chat`, `flm serve`                                         | Usable                                                                                                                 |
| **M9** | f16 (VK-17), subgroups (VK-13), tuned GEMV                                               | Fast                                                                                                                   |

**M10–M14 are the multi-architecture track and live in §14.14.** They are gated on M6 and cover the
`ModelSpec` abstraction (M10), Qwen3-MoE / `edge0-35b` (M11), dense GQA baselines (M12), Mixtral and
DeepSeek-V2-Lite (M13), and GPTQ/AWQ (M14).

**M15–M20 are the application track and live in §20.3.** They cover `flm-serve` (M15), `flm-runtime`
(M16), `flm-agent` (M17), `flm-chat` + `flm-ffi` + the Flutter app on desktop and web (M18), the
nerd-stats panel (M19) and Android (M20). M15–M18 are deliberately **not** gated on the engine track — they
are built against `MockBackend` (§15.2) — while M19 is partially and M20 is fully gated on L13.

**M23–M25 are the scaling, reuse and hardening track** (TODO L24–L25), opened 2026-09-14 after a
state-of-the-art gap review:

| #       | Milestone                                                                                                                                                                                                   | Proves                                                                                                                                                                |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **M23** | `plan()` as the single policy decision (§2.11), absorbed MLA (§6.9), paged expert+KV arena (§7.7), pressure/thermal response (§7.8), speculation measured and either enabled or explicitly declined (§6.10) | One engine spans a 1.5 GB phone and a 64 GB workstation with **byte-identical output**, and long-context decode is no longer dominated by avoidable attention traffic |
| **M24** | Shared WGSL fragment library (§6.4), `KernelProvider` per-kernel seam and the Metal interop answer (§3.5)                                                                                                   | One implementation per idea, and a vendor path can be added without forking the engine                                                                                |
| **M25** | Multi-tenant scoping, chunked prefill, expert-byte metering (§16.9) and the security suite incl. fuzzing (§23)                                                                                              | A second user cannot corrupt, starve or observe the first                                                                                                             |

**M26–M28 are the product track** (TODO L27–L29), opened 2026-09-15:

| #       | Milestone                                                                                                                                                                                                                                   | Proves                                                                                                                                |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| **M26** | ferrisLM everyday-assistant studio: adaptive mobile-first layout, dual-mode queueing, general-purpose artifacts, WebView sandbox, sandboxed file browser, reader mode ([`docs/app_studio.md`](docs/app_studio.md))                          | The app is a general assistant with code as one capability, and it is usable one-handed on a phone                                    |
| **M27** | Shared agent core: one `AgentProfile::assemble`, one config tree **with a caller**, `SessionId` per branch, `ChatApp` as run supervisor, CLI on the shared stack, heterogeneous model backends ([`docs/agent_core.md`](docs/agent_core.md)) | The same agent, policy and history drive the app, the CLI and the server — and several agents run at once                             |
| **M28** | Rebrand: `flm-*` crates, ferrisLM identifiers, `scripts/check_naming.py` green (TODO L29)                                                                                                                                                   | The codebase and the product share one name; the model keeps `edge0-8b` / `edge0-35b`                                                 |
| **M29** | Agentic depth: `llm-tool` tool layer, prompts as `prompts/**/*.tmpl.md`, sub-agent supervision and attach, conversation time travel, change review with comments, orchestrator commands and skills, OS integration (TODO L30)               | A user can watch a swarm work, rewind a wrong turn, review and comment on the edits, and reach all of it from the phone's share sheet |

**M30–M35 are the unification, durability, and deep-dive optimality tracks** (TODO L31–L90), opened 2026-09-16 to 2026-09-21:

| #       | Milestone                                                                                                                                                                                                                                   | Proves                                                                                                                                    |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| **M30** | Model Hub (`flm-get`), unified `ChatApp`, zero-allocation decode hot path, `flm-box` POSIX VFS shell, `flm-vcs` Jujutsu time-travel, and `LeaderTabGpuHost` browser failover (TODO L34–L68)                                                 | Every surface shares one `ChatApp` core, acquires checkpoints with `O_DIRECT` alignment, and snapshots every mutating turn                |
| **M31** | Durable persistence (`redb` / IndexedDB), interactive `TurnControl` user control plane, reactive `AgentInbox`, `wgsl-tmpl` compile-time reflection, and `ResourcePlan` QLoRA/quantisation admission (TODO L69–L77, L82)                     | Turns park without blocking threads, resume across restarts, and verify shader and training memory budgets before allocation              |
| **M32** | Next-gen slash commands (`/btw`, `/advisor`, 4-way `/rewind`, `/goal`, `/plan`, `/simplify`, `/verify`, `/batch`), `McpClientManager` consent, `SkillLoader` Zone 0c, and `todo_verifier` 10-gate discipline (TODO L78–L81)                 | Multi-agent workflows, skills, and MCP servers operate under cryptographic consent and bounded context budgets                            |
| **M33** | Layer-looped GPU chunked prefill, single-owner `TieredSessionState` + `.flmprefix` Cold spill, $O(1)$ CoW `fork_snapshot_cow`, special-token-disabled BPE untrusted span encoding, and `ObservationStore` provenance recall (TODO L83, L86) | Prefill, prefix caching, and tool-output recall preserve zero-copy sharing and token-channel prompt-injection isolation                   |
| **M34** | Exhaustive `FlmConfig` layer merge, live stdio/HTTP MCP transport, Rust-owned `flm-markdown` AST/highlighting SSOT, and unified 7-context `InteractionEngine` keybindings across CLI, TUI, Desktop & Web (TODO L84)                         | Configuration, Markdown rendering, and keyboard chord dispatch are 100% single-sourced in Rust with zero Dart/CLI policy drift            |
| **M35** | Full-codebase deep-dive audit closure, `ComputeDevice::wait_read` host-idle waits, `MAX_IN_FLIGHT_TOKENS = 2` GPU-autonomous token ring, non-degenerate provenance goldens, and mandatory subagent artifact handshake (TODO L85, L87–L90)   | Zero silent fallbacks, zero host spin-waits during decode, 100% hygienic gate compliance, and verified artifact handoff on every subagent |

---

### Core types introduced by M29

The application and agent documents specify these; DESIGN names them so the type vocabulary has one index.

> [!IMPORTANT]
> **Vocabulary index vs. delivery status (`AGENTS.md` §Reachability).** A subsystem is delivered only when built, unit-tested, and exercised through a product entry point (`ChatApp`, CLI, FFI, or server). Key reachability facts verified at HEAD:
>
> - **`ContinuousBatchScheduler` / `BatchCoalescingWindow`**: Active in `crates/flm-runtime/src/worker/coalesced_batch/mod.rs` and wired into `crates/flm-runtime/src/worker/decode_batch.rs` (`try_execute_coalesced_decode_batch_quantum`, `step_multi_session_decode_batch_in_place`, and `execute_coalesced_subagent_decode_wave`) alongside `crates/flm-engine/src/decode/lockstep_wave.rs` (`gather_qmm_small_m.tmpl.wgsl` MoE expert-union waves for `M in 2..=8`), `crates/flm-runtime/src/worker/slice/mod.rs` (`QuantumPolicy` round-robin), lockstep `MultiBranchDecodeGroup` (`Track L112`), and `SmartTierScheduler::plan_optimal_multi_request_prefill` (`Track L116`).
> - **`MoePrefetchStrategy` / `LookaheadGate`**: `PrefetchCoordinator` defaults to `LookaheadGate` (`crates/flm-stream/src/prefetch.rs`); benchmarked via `flm bench moe-prefetch` ([web engine](docs/design/web_engine.md) §9.1).
> - **`RadixKvCache` / `HybridPrefixNode`**: Active in `SessionRegistry::find_prefix_match` (`crates/flm-runtime/src/session/registry/mod.rs`) and `crates/flm-runtime/src/worker/prepare/mod.rs`; CoW sharing invariants are tracked in [prefix cache](docs/design/prefix_cache.md) §10.4.

| Type                                                                                                   | Crate                                                               | Purpose                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SubagentSpec`, `RunBudget`, `RunState`                                                                | `flm-agent`                                                         | what a child run is, what it may spend, where it is ([supervision](docs/agent/supervision.md))                                                                                                                                                                                                                                                                                                                                                  |
| `RunView`, `RunHandle`, `AttachMode`                                                                   | `flm-agent`                                                         | observing and steering a live run from the app or the CLI                                                                                                                                                                                                                                                                                                                                                                                       |
| `HookEvent`, `HookOutcome`, `GoalSpec`                                                                 | `flm-agent`                                                         | orchestrator decision points, and `/goal` ([hooks](docs/agent/hooks.md))                                                                                                                                                                                                                                                                                                                                                                        |
| `Command`, `SkillId`, `CommandId`                                                                      | `flm-agent`                                                         | commands and skills as capabilities ([commands and skills](docs/agent/skills_and_commands.md))                                                                                                                                                                                                                                                                                                                                                  |
| `WorkspaceCheckpoint`, `RewindPlan`, `RewindMode`                                                      | `flm-chat`                                                          | conversation time travel with file restoration                                                                                                                                                                                                                                                                                                                                                                                                  |
| `FileChange`, `FileChangeSet`, `ReviewComment`                                                         | `flm-chat`                                                          | change review with anchors that survive a re-edit                                                                                                                                                                                                                                                                                                                                                                                               |
| `ToolRegistry` (from `llm-tool`)                                                                       | `flm-agent`                                                         | the single tool seam — every tool, no exceptions ([§4.4.1](docs/agent_core.md))                                                                                                                                                                                                                                                                                                                                                                 |
| `PythonTool` (`monty`), `ExecutionControlHandle`                                                       | `flm-agent`                                                         | embedded sandboxed Python `#[llm_tool]` with live `tools.<name>(**kwargs)` bridge, intra-script taint tracking, `AbortScript` popup termination, hard RAM caps & pause/stop                                                                                                                                                                                                                                                                     |
| `PolicySettingsConfig`, `PolicySettingsScreen`                                                         | `flm-config` / `app`                                                | dedicated Policy Decisions & Resource Limits settings page + `flm config {show, get, set, tool-toggle, always-allow}` & `flm permissions` CLI ([agent core](docs/agent_core.md))                                                                                                                                                                                                                                                                |
| `HotReloadConfigEngine`, `McpConfig`, `ToolsConfig`                                                    | `flm-config` / `flm-agent`                                          | single-source-of-truth config (`agent.toml` + `mcp.json`), paste-in MCP JSON, per-tool/server toggles, and transactional agent self-edit hot-reload with rollback ([agent](docs/agent.md))                                                                                                                                                                                                                                                      |
| `BookmarkStore`, `BookmarkEntry`, `BookmarkKind`                                                       | `flm-agent`                                                         | agent & user bookmarks surviving compaction ([usability](docs/agent/usability_and_compaction.md))                                                                                                                                                                                                                                                                                                                                               |
| `PromptHistoryState`                                                                                   | `flm-chat`                                                          | draft-preserving arrow-up/down history navigator ([usability](docs/agent/usability_and_compaction.md))                                                                                                                                                                                                                                                                                                                                          |
| `HumanPromptAnchor`, `TrajectoryDigest`                                                                | `flm-chat`                                                          | human prompt quick-jump & long trajectory step grouping ([usability](docs/agent/usability_and_compaction.md))                                                                                                                                                                                                                                                                                                                                   |
| `ExternalMemoryStreamer`, `BlobSliceSource`, `PreadBundleCache`, `PreadBundleCacheStats`               | `gpu-compute` / `flm-stream` / `flm-web`                            | OPFS/Blob-to-VRAM streaming and `min(avail / 3, 1.5 GiB)` `WASM32_MAX_BUNDLE_CACHE_BYTES` lazy LRU Wasm Tier-2 expert bundle caching (`Engine::pread_cache_stats`, `WebEngineDiagnostics::pread_bundle_cache`, `test_l185c_pread_bundle_cache_wasm`; [web engine](docs/design/web_engine.md))                                                                                                                                                   |
| `TrajectoryRepository`, `HostTrajectoryBridge`                                                         | `flm-chat`                                                          | cross-platform SQLite WAL & browser IndexedDB trajectory persistence ([application surface](docs/design/application_surface.md))                                                                                                                                                                                                                                                                                                                |
| `SubagentSupervisor`, `report_to_parent`                                                               | `flm-agent`                                                         | subagent identity prompting, structured completion handoff & granular `stop_run` ([agent core](docs/agent_core.md))                                                                                                                                                                                                                                                                                                                             |
| `UserQuestionBroker`, `ask_question`                                                                   | `flm-agent` / `flm-chat`                                            | interactive human-in-the-loop question modal & suspension broker ([agent core](docs/agent_core.md))                                                                                                                                                                                                                                                                                                                                             |
| `ToolVisualizationPayload`, `DiffViewerCard`                                                           | `flm-chat` / `app`                                                  | rich structured UI cards for file views, unified diffs, shell & subagents ([application surface](docs/design/application_surface.md))                                                                                                                                                                                                                                                                                                           |
| `InferenceTelemetryEvent`, `OnboardingWizardModal`                                                     | `flm-chat` / `app`                                                  | 4-pathway onboarding wizard & live 10Hz tok/s / TTFT / cache hit rate HUD ([application surface](docs/design/application_surface.md))                                                                                                                                                                                                                                                                                                           |
| `MoePrefetchStrategy`, `LookaheadGate`                                                                 | `flm-stream` / `flm-cli`                                            | cross-layer speculative router gate lookahead & zero-stall MoE prefetching (`PrefetchCoordinator` default `LookaheadGate`; `flm bench moe-prefetch`; `FlmConfig` exposure in `L83.A.9`; [web engine](docs/design/web_engine.md))                                                                                                                                                                                                                |
| `RadixKvCache`, `HybridPrefixNode`                                                                     | `flm-runtime`                                                       | unified CoW GQA KV pages + KDA recurrent checkpoints & OPFS/disk snapshotting ([web engine](docs/design/web_engine.md))                                                                                                                                                                                                                                                                                                                         |
| `ContinuousBatchScheduler`, `BatchCoalescingWindow`                                                    | `flm-runtime` / `flm-engine`                                        | multi-session `M in 2..=8` decode batching (`KvViewTable`, `step_decode_batch_in_place`) and MoE expert-union subagent wave coalescing (`execute_coalesced_subagent_wave`, `gather_qmm_small_m.tmpl.wgsl`) wired into `worker/decode_batch.rs` (`L137.C.2`, `L140.B.2`, `L172.C.2`, `L173.D.2`; [web engine](docs/design/web_engine.md) §10.2)                                                                                                  |
| `HAS_SUBGROUPS`, `HAS_F16` (`wgsl-tmpl`)                                                               | `flm-ops` / `wgsl-tmpl`                                             | hardware-specialized warp subgroup reductions & half-precision shader fast-paths ([web engine](docs/design/web_engine.md))                                                                                                                                                                                                                                                                                                                      |
| `LeaderTabGpuHost`, `MultiFrontendSessionHub`                                                          | `flm-web` / `flm-chat`                                              | multi-tab `navigator.locks` GPU leader failover & multi-frontend live attachment ([web engine](docs/design/web_engine.md))                                                                                                                                                                                                                                                                                                                      |
| `flm-box` (`BoxVfs`, `BoxEnv`)                                                                         | `flm-box` / `flm-agent`                                             | pure-Rust cross-platform POSIX shell & applets (`grep`,`sed`,`awk`,`patch`) over VFS across Desktop, Android, iOS, & Web ([agent core](docs/agent_core.md))                                                                                                                                                                                                                                                                                     |
| `CommandSafetyPolicy`, `CommandApprovalCard`                                                           | `flm-agent` / `app`                                                 | path sandbox, allow/denylists, and interactive user approval modal cards ([agent core](docs/agent_core.md))                                                                                                                                                                                                                                                                                                                                     |
| `switch_conversation_model`, `SubagentModelTier`                                                       | `flm-agent` / `flm-chat`                                            | mid-trajectory model switching & heterogeneous 8B/35B subagent cost/speed routing ([agent core](docs/agent_core.md))                                                                                                                                                                                                                                                                                                                            |
| `flm replay`                                                                                           | `flm-cli` / `flm-agent`                                             | deterministic trajectory replay & differential A/B regression testing gate ([agent core](docs/agent_core.md))                                                                                                                                                                                                                                                                                                                                   |
| `WebviewAutomationBridge`, `MobileDeviceBridge`                                                        | `flm-chat` / `app`                                                  | interactive HTML+JS+CSS micro-app WebView, semantic DOM/layout inspector, & mobile sensors ([application surface](docs/design/application_surface.md))                                                                                                                                                                                                                                                                                          |
| `HostDeviceBridge`                                                                                     | `flm-agent` / `app`                                                 | native mobile & host OS tools (`calendar_query`/`create`, `contacts_search`, `device_location` + auto-TTS, `<50ms` NPU OCR, battery/thermal routing) ([mobile](docs/agent/mobile_and_system_tools.md))                                                                                                                                                                                                                                          |
| `StalledRunRecoveryCoordinator`, `RunLifecycleState`                                                   | `flm-chat` / `app`                                                  | mobile background GPU/RAM safety gates & cold-start 'Resume All Stalled Chats' engine ([application surface](docs/design/application_surface.md))                                                                                                                                                                                                                                                                                               |
| `WorkspaceExplorerPane`, `BoxArchiveEngine`                                                            | `flm-box` / `app`                                                   | integrated project file tree explorer & gitignore-aware `.zip` export/import for iOS AirDrop/Share Sheet ([application surface](docs/design/application_surface.md))                                                                                                                                                                                                                                                                            |
| `BrowserWorkbenchController`, `BrowserAccessPolicy`                                                    | `flm-agent` / `app`                                                 | `#[llm_tool]` web/local browser (`browser_open`/`get_dom`/`eval_js`), compact DOM distiller, & Show/Hide WebView dock ([application surface](docs/design/application_surface.md))                                                                                                                                                                                                                                                               |
| `#[llm_tool] wikipedia`, `http_request`                                                                | `flm-agent` / `flm-box`                                             | MediaWiki Action API (`origin=*` CORS), RESTful `http_request` tool, CLI `wget`/`curl`, & `./prompts/` ([agent core](docs/agent_core.md))                                                                                                                                                                                                                                                                                                       |
| `AsyncToolRuntime`, `AgentInbox`, `RunInboxSlot`, `AtomicParkState`                                    | `flm-agent` / `flm-runtime`                                         | Park-don't-block turn scheduler (`StepControl::Park`), lock-free `ArrayQueue` + `#[repr(u8)] RunParkState` CAS wakeup, 15-minute `MAX_UNSUPERVISED_PARK_MS` check-in, & `InboxPriorityTier` coalescing ([async task lifecycle](docs/design/async_task_lifecycle.md))                                                                                                                                                                            |
| `CompactId`, `AsyncHandle`, `AsyncTaskKind::Subagent`, `TerminalDeliveryGuard`                         | `flm-agent`                                                         | 16-byte stack-allocated `Copy` handle IDs (`task_`/`sub_`/`tmr_`/`qst_`/`int_`/`evt_`), subagents as first-class tasks in `manage_tasks`, consuming RAII terminal delivery guard (`0` silent cancels), & `384 B`/`1 KiB`/`8 KiB` context-budget envelopes ([async task lifecycle](docs/design/async_task_lifecycle.md))                                                                                                                         |
| `LogRingBuffer`, `ArcSwap<AgentActivitySnapshot>`, `ContextForkMode`                                   | `flm-agent` / `flm-runtime`                                         | Single-owner `64 KiB` atomic log ring buffer, wait-free RCU activity snapshot for 60 Hz UI/TUI/CLI (`flm tasks`), `OnceLock<ToolSpec>` zero-copy prompts, 3-zone `StratifiedRadixKvCache` (`flm-agent`; a different type from `flm-runtime`'s `RadixKvCache`) prompt-zone stratification, & CoW subagent KV prefix forking ([async task lifecycle](docs/design/async_task_lifecycle.md))                                                        |
| `WorkspaceContext`, `HostCapabilities`, `ScheduledPayload`, `FlmStateExportBundle`                     | `flm-agent` / `flm-chat`                                            | Per-session sandboxed `cwd`, 6-target capability gating, headless background `monty` Python cron/timer jobs under `RamBudgetClass::BackgroundService`, & `n`-day `.flmstate` cross-device state export/resume ([async task lifecycle](docs/design/async_task_lifecycle.md))                                                                                                                                                                     |
| `ResourcePlan` / `Admission`, `JobResourceLimits`, `quantize_affine4`, `flm-train` `Tape`              | `flm-common` / `flm-quant` / `flm-safetensors`                      | closed-form pre-flight byte plan that admits or refuses every quantisation / training job before allocation, streaming 4096-aligned safetensors writer, in-tree quantizer + eval gate, QLoRA tape and backward kernels ([training and quant](docs/design/training_and_quant.md))                                                                                                                                                                |
| `flm-vcs` (`TurnVcsGuard`, `WorkspaceVcs`)                                                             | `flm-vcs` / `flm-agent`                                             | in-process Jujutsu workspace VCS, TurnVcsGuard snapshot sandwich, sandbox, & algebraic N-way tree merging ([jj_workspace_vcs](docs/agent/jj_workspace_vcs.md))                                                                                                                                                                                                                                                                                  |
| `LayerDecodeScratch`, `auto_detect_slots_with_bundle_bytes`                                            | `flm-engine` / `flm-stream`                                         | zero-allocation per-token decode scratch buffers, dynamic 92% VRAM / 88% RAM expert slot saturation, multi-threaded warm preloader, and frequency-boosted LRU pinning                                                                                                                                                                                                                                                                           |
| `TurnControl`, `ToolOutcome::CancelledByUser`, `TaskOwnershipTree` / `OwnedTask`, `ToolStreamEvent`    | `flm-chat` / `flm-agent`                                            | one `select!`-able control channel per turn (Cancel · Steer · Approval · Answer · SendInput), user Stop delivered to the model as a typed observation with partial output, abort-on-drop ownership tree replacing every bare `tokio::spawn`, live collapsed-by-default tool output and a lossless FFI event stream ([user control plane](docs/design/user_control_plane.md), Track L75.B–D)                                                     |
| `UserTerminalSession`, `ContextAttachment`, `TABLE_PENDING_APPROVALS` / `TABLE_TURN_QUEUE`             | `flm-chat` / `flm-ffi` / `app`                                      | user bash / Python terminals sharing the agent's `WorkspaceContext.cwd`, typed attach-to-context (file range, directory listing, terminal range, tool output, artifact) resolved once in Rust, durable approvals and turn queue drained by Rust ([user control plane](docs/design/user_control_plane.md) §7–§8, Track L75.B.3 / L75.E)                                                                                                          |
| `MemoryConfig` (`[memory]`), `MemoryBudget`, `ReadbackRing`, `PRODUCTION_CAPABILITIES` / `TEST_MATRIX` | `flm-config` / `flm-common` / `flm-engine` / `wgsl-tmpl`            | configurable per-device expert / KV / staging byte budgets produced only by `plan()` and shrunk by `ResidencyManager::shrink_to` under pressure, pipelined zero-allocation router readback, and typed per-kernel shader test matrices validated on the host with the production `naga` capability set ([memory budget](docs/design/memory_budget_and_hot_path.md), [shader safety](docs/design/shader_template_safety.md), Track L75.A / G / H) |
| `TrajectoryQuoteLink`, `TrajectorySelectionToolbar`                                                    | `app` (`composer` / `chat`)                                         | text marking overview toolbar (`Copy`, `Search Web`, `Select All`, `Quote Trajectory`) and round-trip `[“...”](trajectory://...)` Markdown link chips (`TrajectoryLinkChip`)                                                                                                                                                                                                                                                                    |
| `ModelResidencyPool`, `ChatStreamCoalescer`, `SpeculativeDepthController`, `LazyBackgroundBackend`     | `flm-serve` / `flm-runtime` / `flm-chat` / `flm-ffi`                | multi-protocol API parity (`OpenAI`, `Anthropic`, `Ollama`), `keep_alive` model parking (`HotExpertLruManifest`), `pre_thinking` KDA/MLA prefix splits, `Class S` speculative depth & slot quarantine, opt-in Android/mobile cross-app/LAN serving, and `monty` `llm.*` script bindings ([ollama comparison](docs/design/ollama_comparison.md), [serve](docs/design/serve.md), Track L106)                                                      |
| `StrataFitPlan`, `StrataModel`, `StrataEngine`, `StrataBackend`, `CheckpointPackKind`                  | `flm-common` / `flm-model` / `flm-engine` / `flm-serve` / `flm-get` | `qwen4exp` Strata Latent Sparse MoE pack loader, two-mode Desktop `ResidentFast` vs Mobile/OPFS `LowRamStream` solver, `pread`-streamed `ple-fp8.gguf`, structural Hub/local pack classification, and unified CLI/server/FFI/Web mounting ([`edge0-145b`](docs/models/edge0-145b.md), Track L189/L191)                                                                                                                                          |

---

## 12. Open questions

Single source of truth: [Conformance and Benchmarks](docs/design/conformance_and_benchmarks.md) §12, which
states a decision for every question together with the measurement allowed to overturn it (TODO Track L32).
This file deliberately holds no second copy — two decision tables drift, and the one a reader happens to open
first wins.

## 13. Engineering standards

Moved to [Engineering Standards](docs/design/engineering_standards.md), split out of
[Conformance and Benchmarks](docs/design/conformance_and_benchmarks.md) on 2026-09-21 to keep that file
under the 1200-line limit. The `13.1`–`13.9` numbering is preserved, so an existing citation only needs the
new filename.

## 14. Multi-architecture

Moved to [Multi-Architecture Support](docs/design/multi_arch.md).

## 15-20. Application Surface

Moved to [Application Surface](docs/design/application_surface.md) and [Ensemble & Parallel Split Turns](docs/design/ensemble_parallel_turns.md) (`Track L112`).

§25 — the Rust-owned context ledger, sampling-policy precedence and fallible chat-template resolution, i.e.
the rule that every number a surface displays was produced by a counter the measured run incremented — is
split out into [Context Ledger, Sampling Policy & Chat-Template Resolution](docs/design/context_and_sampling.md)
(`Track L114`).

## 21. The in-browser backend

Moved to [GPU and Streaming](docs/design/gpu_and_streaming.md).

## 22. The coprocessor seam

Single source of truth: [Coprocessor](docs/coprocessor.md), which specifies the GPU-free `graph-device`
speculative coprocessor seam (`GraphDevice`, `PreparedGraph`, `ExecutionTicket`, `Deadline`), the three
execution tiers (Tier 0 `CpuGraph`, Tier 1 vendor NPU delegates, and Tier 2 `AsyncQueueGraph` secondary
compute-queue timeline-semaphore overlap), and the `PrerouterOracle` fallback contracts.

## 23. Security model

Moved to [Security Model](docs/security_model.md).

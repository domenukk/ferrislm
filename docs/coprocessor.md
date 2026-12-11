# Coprocessor Seam & Multi-Tier Graph Acceleration

This document specifies ferrisLM's coprocessor acceleration architecture, execution tiers, placement rules, artifact resolution, and platform compliance contracts per [DESIGN.md](../DESIGN.md#22-the-coprocessor-seam--running-speculative-work-off-the-main-timeline).

---

## 1. Core Architectural Insight

The coprocessor seam (`graph-device`) enables executing fixed, speculative subgraphs off the main GPU timeline without ever making inference correctness or forward progress dependent on coprocessor responses.

The speculative **prerouter** (predicting token $t+1$'s expert routes during token $t$) satisfies three essential conditions:

1. **Allowed to be wrong**: Mispredictions trigger synchronous on-demand repairs through the LRU slot pool cache without breaking greedy token generation parity.
2. **One token of slack**: Predictions are consumed during token $t+1$'s prefetch phase, completely off the critical arithmetic path of token $t$.
3. **Leaf node**: Nothing in the current token's forward arithmetic pass depends on or blocks for prerouter output.

> [!IMPORTANT]
> **Tier 3 (Inline Vulkan) is the default runtime behaviour.** The core routed-expert decode loop (88% of checkpoint parameters) is **always executed on the primary Vulkan device**. Coprocessor acceleration is an optional speculative overlap optimization, not a prerequisite.

---

## 2. Four Execution Tiers

The coprocessor abstraction defines four execution tiers under a unified `GraphDevice` / `PreparedGraph` interface:

| Tier       | Backend                          | Target Platforms                                              | Off-Timeline?     | Bit-Exact Parity vs Reference?                            | Status                        |
| ---------- | -------------------------------- | ------------------------------------------------------------- | ----------------- | --------------------------------------------------------- | :---------------------------- |
| **Tier 1** | Vendor NPU (`CoreML` / `LiteRT`) | Android (Tensor TPU, Qualcomm Hexagon) / Apple ANE            | Yes               | No (Requantised, verified via Top-8 agreement $\ge 0.95$) | **Planned** (L71.B / L75.H.6) |
| **Tier 2** | `AsyncQueueGraph` (`flm-ops`)    | Any Vulkan device with an independent secondary compute queue | Yes               | **Yes** (Bit-exact)                                       | **Active**                    |
| **Tier 3** | `InlineGraph` (`flm-ops`)        | Universal Vulkan compute (**honest default**)                 | No                | **Yes** (Bit-exact)                                       | **Active**                    |
| **Tier 4** | `CpuGraph` (`flm-ops`)           | CPU reference implementation and GPU-free fallback            | Yes (Thread pool) | **Yes** (Bit-exact)                                       | **Active**                    |

---

## 3. Placement Rules and Excluded Components

Eligibility for coprocessor execution is governed by graph position and memory hierarchy constraints (docs/coprocessor.md §3, §4):

```text
+-------------------------------------------------------------------------------+
| INFERENCE ENGINE (flm-engine)                                               |
|                                                                               |
|  +-------------------------------------+   +-------------------------------+  |
|  | Main GPU Timeline (Vulkan)          |   | Off-Timeline Coprocessor Seam |  |
|  |  - Embeddings (4-bit)               |   | (graph-device)                |  |
|  |  - Attention (MLA / KDA)            |   |                               |  |
|  |  - Routed MoE Experts (3.9 GB LRU)  |   |  - Speculative Prerouter      |  |
|  |  - LM Head Logits                   |   |    [1792 -> 512 -> 128]       |  |
|  +-------------------------------------+   +-------------------------------+  |
+-------------------------------------------------------------------------------+
```

### Permanently Excluded Candidates

1. **Routed MoE Experts (3.9 GB, 88% of checkpoint)**:
   - **Residency mismatch**: Static AOT graphs require all 3.9 GB resident in memory, exceeding the strict 1.1 GB mobile memory budget.
   - **Late indices**: Expert selections are computed dynamically mid-forward pass and indexed into dynamic LRU cache offsets via push constants.
2. **KDA Recurrent States (18 of 24 layers)**:
   - **Expressiveness mismatch**: Persistent $[1, 16, 128, 128]$ stateful recurrent updates and convolution frames require custom ops not supported natively on fixed NPU graph compilers.
3. **LM Head (`lm_head`)**:
   - **Not speculative**: Generates final token selection logits. Requantization noise risks altering greedy token stream identity, and synchronization creates a mandatory blocking stall on the critical path.
4. **Interleaved MLA / Gate / Shared Expert**:
   - **Round-trip overhead**: Interleaving 24 layers across device boundaries incurs up to 48 device transfers per token (~50 ms), exceeding available frame time.

---

## 4. The Non-Blocking Type Contract

All coprocessor implementations strictly satisfy the `#![forbid(unsafe_code)]` contract and non-blocking polling model:

```rust
/// A pre-compiled, ready-to-execute small dense graph (e.g., the Prerouter MLP).
/// Implementations: CoreMlGraph (macOS/iOS), LiteRtGraph (Android), AsyncQueueGraph (Desktop), CpuGraph.
pub trait PreparedGraph: Send + Sync + Debug {
    /// Submit an input tensor asynchronously. Returns a lightweight ticket immediately.
    /// Never blocks, never allocates on hot path.
    fn submit(&self, inputs: &[f32], deadline: Option<Deadline>) -> Result<Ticket, GraphError>;

    /// Zero-allocation hot-path poll: if the ticket has completed, copies the `[16, 128]`
    /// prerouter logits directly into the caller's pre-allocated `ScratchState::prerouter_logits`
    /// slice and returns `Ok(true)`. If still in flight, returns `Ok(false)` immediately.
    fn try_take_into(&self, ticket: Ticket, out: &mut [f32]) -> Result<bool, GraphError>;

    /// Legacy convenience wrapper around `try_take_into` for cold tests and tools only.
    fn try_take(&self, ticket: Ticket) -> Result<Option<Vec<f32>>, GraphError>;

    /// Aborts or releases pending tickets when deadlines expire.
    fn abort(&self, ticket: Ticket) -> Result<(), GraphError>;
}
```

### Zero-Copy UMA Shared Buffer Bridge (`IOSurface` & `AHardwareBuffer`)

On Unified Memory Architecture (UMA) mobile/desktop SoCs, even copying the `[1792]` input feature vector (`layer 0 h_post_mlp || layer 7 h_post_attn`) and `[16, 128]` output logits (`8 KiB`) through CPU heap memory is unnecessary:

- **macOS / iOS (`CoreMlGraph` provider behind `graph-device`, Planned)**: Both the `[1792]` input staging slice and `[16, 128]` output ring slot are backed by an `IOSurfaceRef` imported simultaneously into MoltenVK (`VK_EXT_metal_objects` `MTLBuffer`) and Core ML (`MLMultiArray(dataPointer:shape:dataType:strides:deallocator:)`). Layer 7's `mla` epilogue writes the second half of the `[1792]` vector directly into the `IOSurface`; `CoreMlGraph::submit` dispatches `MLModel.prediction` on the Apple Neural Engine with zero CPU `memcpy`, and `try_take_into` reads directly from the persistent `IOSurface` output view.
- **Android (`LiteRtGraph` provider behind `graph-device`, Planned)**: Input and output slots are backed by `AHardwareBuffer` (`AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN`) imported into Vulkan (`VK_ANDROID_external_memory_android_hardware_buffer`) and LiteRT (`LiteRtCreateTensorBufferFromAhwb`), enabling zero-copy GPU $\to$ NPU (`Hexagon` / `Tensor TPU` / `NeuroPilot`) $\to$ host ring handoff.

---

## 5. Artifact Manifest Resolution & Fault Degradation

Tier-1 AOT compiled sidecars (`.tflite` or `.mlpackage`) are optional and resolved dynamically via `prerouter_manifest.json`:

```json
{
  "version": 1,
  "arch": "bailing",
  "dimensions": {
    "feat_dim": 1792,
    "hidden_dim": 512,
    "num_experts": 128,
    "layers": [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
  },
  "artifacts": [
    {
      "backend": "tensor-npu",
      "arch": "bailing",
      "path": "prerouter_bailing_litert.tflite",
      "sha256": "<sha256sum prerouter_bailing_litert.tflite>",
      "requantization": {
        "scheme": "int8_symmetric",
        "bits": 8,
        "symmetric": true,
        "scale_dtype": "f32"
      },
      "tolerance": {
        "top_k_agreement_min": 0.95,
        "max_l2_divergence": 0.05
      }
    }
  ]
}
```

### Fault Injection Resilience

Under any runtime discrepancy:

- Missing artifact file on disk
- Unsupported NPU runtime or delegate
- SHA-256 content hash mismatch
- Blown execution deadline
- Hardware device loss

The engine logs an honest `tracing::warn!` and seamlessly falls back to **Tier 2/3 (or on-demand demand paging)**, guaranteeing **100% token stream identity**.

---

## 6. Android 16 KiB Page Size Compliance

Android 15+ mandates 16 KiB ELF alignment for shared libraries and binaries. ferrisLM enforces this across `.cargo/config.toml`:

```toml
[target.aarch64-linux-android]
rustflags = ["-Clink-arg=-z", "-Clink-arg=max-page-size=16384"]

[target.x86_64-linux-android]
rustflags = ["-Clink-arg=-z", "-Clink-arg=max-page-size=16384"]
```

### Emulator vs Physical Hardware

- **Android Virtual Devices (AVDs / Emulators)** validate 16 KiB page size compliance, host GPU pass-through, and Tiers 2–4. Emulators contain no virtual NPU.
- **Physical Devices** (Google Pixel with Tensor NPU, Snapdragon with Hexagon NPU) validate Tier-1 hardware offload.

# ferrisLM Architecture Specification

This document details the architectural contracts, data formats, tensor schemas, quantization mechanics, adapter specifications, and execution policies of **ferrisLM**, the high-performance Rust + Vulkan inference engine with SSD expert offloading for Mixture-of-Experts (MoE) and dense baseline language models.

---

## 1. Safetensors Schema & Storage Contract

ferrisLM ingests Hugging Face `.safetensors` archives (single-file and multi-shard), native GGUF v2/v3 containers (§8.2), multi-file Strata Latent Sparse MoE packs (§2.4, [`docs/models/edge0-145b.md`](models/edge0-145b.md)), and adapter overlays. The parser in [`flm-safetensors`](../crates/flm-safetensors) implements a zero-copy, hardened 64-bit `ByteSource` reader designed for untrusted checkpoint ingestion across native `mmap`, Direct I/O (`O_DIRECT` / `F_NOCACHE`), and browser OPFS.

### 1.1 Binary File Layout

A safetensors archive consists of three contiguous byte sections:

```text
+------------------------+------------------------------------+----------------------------------------+
| 8 bytes (LE u64)       | N bytes (UTF-8 JSON)               | M bytes (Raw Tensor Byte Payload)      |
| Header Length (N)      | Metadata & Tensor Index JSON       | Dense binary payload at payload_base   |
+------------------------+------------------------------------+----------------------------------------+
0                        8                                    8 + N = payload_base                    EOF
```

1. **Header Length Prefix** (Offset `0..8`):
   - An 8-byte little-endian unsigned 64-bit integer (`u64`) specifying the byte length $N$ of the JSON header.
2. **JSON Header** (Offset `8..8 + N`):
   - A UTF-8 encoded JSON string containing arbitrary string metadata (`__metadata__`) and a dictionary of tensor entries keyed by tensor name.
3. **Payload Base** (Offset `payload_base = 8 + N`):
   - The start of the raw binary tensor data. Every tensor's `data_offsets: [begin, end]` is relative to `payload_base`.

### 1.2 JSON Header Schema

```json
{
  "__metadata__": {
    "format": "pt",
    "quantization": "4bit-affine",
    "group_size": "64"
  },
  "model.layers.1.mlp.experts.gate_proj.weight": {
    "dtype": "U32",
    "shape": [128, 512, 192],
    "data_offsets": [0, 50331648]
  },
  "model.layers.1.mlp.experts.gate_proj.scales": {
    "dtype": "BF16",
    "shape": [128, 512, 24],
    "data_offsets": [50331648, 53477376]
  }
}
```

### 1.3 Hardened Security & Validation Guarantees

In [`flm-safetensors::header::Header::parse`](../crates/flm-safetensors/src/header.rs), untrusted files are subjected to strict validation:

- **Maximum Header Size**: $N \le 100\text{ MiB}$ (`MAX_HEADER_BYTES`). Prevents memory exhaustion attacks from malicious length prefixes.
- **File Length Invariants**:
  - `payload_base <= total_file_len`
  - For each tensor entry: `begin <= end` and `payload_base + end <= total_file_len`.
- **Exact Byte Size Invariant**:
  $$(end - begin) = \text{shape.numel}() \times \text{dtype.size\_bytes}()$$
  Any mismatch between offset span and tensor dimension arithmetic triggers an immediate `Error::Header`.
- **Non-Overlapping Intervals**:
  All non-empty tensor ranges $[begin, end)$ are sorted and verified to be strictly disjoint ($end_i \le begin_{i+1}$). This guarantees that no two tensors alias or corrupt each other's memory.

### 1.4 Supported Data Types

Defined in [`flm-common::DType`](../crates/flm-common/src/dtype.rs):

- `U32`: 4 bytes per element. Used for 4-bit packed weights (8 nibbles per word).
- `BF16`: 2 bytes per element. Used for affine quantization scales, biases, norms, and router gating matrices.
- `F16`: 2 bytes per element. Used for adapter weights (LoRA and Prerouter).
- `F32`: 4 bytes per element. Used for internal compute activations, normalization buffers, and recurrent states.
- `I32` / `U8`: 4 bytes / 1 byte per element. Used for indices, token IDs, and auxiliary tables.

### 1.5 Zero-Copy Streaming & Expert Slicing

[`SafeTensors::open`](../crates/flm-safetensors/src/file.rs) memory-maps the checkpoint via `memmap2::Mmap` (or reads over any 64-bit `ByteSource` in `crates/flm-safetensors/src/source.rs`), paired with single- and multi-shard sector-aligned `DirectIoReader` (`crates/flm-stream/src/direct_io/mod.rs`, `crates/flm-stream/src/direct_io/shards.rs`) and page-safe inner-rounded `DontNeed` / coalesced expert page-cache advice (`crates/flm-safetensors/src/advise.rs`, `crates/flm-stream/src/store/locality.rs`).

- `bytes(name)` returns a zero-copy slice `&[u8]` spanning the entire tensor.
- `row_bytes(name, expert_idx)` computes the precise offset for expert $i$ in a stacked tensor of shape `[num_experts, ...]`:
  $$\text{offset} = i \times \left( \frac{\text{numel}}{\text{num\_experts}} \times \text{size\_bytes} \right)$$
  This provides the atomic streaming primitive for reading individual routed expert bundles (`1,327,104 B` / `1.266 MiB` on `edge0-8b`; `1,769,472 B` / `1.688 MiB` on `edge0-35b`) from NVMe or OPFS storage on demand.

---

## 2. Model Topology & Execution Plans

ferrisLM models decouple static architecture declarations (`config.json` or GGUF metadata) from execution schedules through [`LayerPlan`](../crates/flm-common/src/plan/mod.rs) and load-time [`ExecutionPlan`](../crates/flm-common/src/plan/execution.rs) + `FitPlan` (`crates/flm-common/src/memory_budget/memory_budget_fit/mod.rs`).

### 2.1 Layer Execution Plan Abstraction

Every layer is classified into a typed execution tuple:
$$\text{LayerPlan} = \text{LayerIdx} \times \text{AttentionKind}(\text{Gqa} \mid \text{Mla} \mid \text{Kda} \mid \text{Mamba2} \mid \text{Rwkv7}) \times \text{MlpKind}(\text{Dense} \mid \text{Moe})$$

This covers `Mla`, `Kda` (Gated DeltaNet linear attention), `Gqa` (full or sliding-window attention), and pure recurrent states (`Mamba2SsdState` and `Rwkv7State` in `crates/flm-model/src/modules/recurrent/`). For `edge0-8b` (`BailingMoeV3ForCausalLM`), the plan derives deterministically from `layer_group_size` and `first_k_dense_replace`:

```rust
let attention = if (layer_idx + 1) % config.layer_group_size == 0 {
    AttentionKind::Mla
} else {
    AttentionKind::Kda
};
let mlp = if layer_idx < config.first_k_dense_replace {
    MlpKind::Dense
} else {
    MlpKind::Moe
};
```

---

### 2.2 Edge0-8B Topology (Ling 3.0 Bailing Hybrid)

- **Architecture**: `BailingMoeV3ForCausalLM`
- **Layers**: 24 decoder layers
- **Hidden Dimension**: $D = 1536$
- **Vocabulary Size**: 157,184 (untied `lm_head`)
- **RMSNorm $\epsilon$**: $1 \times 10^{-6}$
- **Layer 0**: Dense MLP (`first_k_dense_replace = 1`), intermediate dimension $d_{mlp} = 4608$.
- **Layers 1–23**: Sparse MoE with 128 routed experts, top-8 selection, intermediate dimension $d_{moe} = 512$, plus 1 ungated shared expert ($d_{shared} = 512$).
- **Attention Distribution** (`layer_group_size = 4`):
  - **MLA (6 layers)**: Layers `3, 7, 11, 15, 19, 23`
  - **KDA (18 layers)**: Layers `0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22`

#### Attention Architecture Details

1. **MLA (Multi-Head Latent Attention)**:
   - Compresses keys and values into a shared latent vector $c_{kv} \in \mathbb{R}^{512}$ plus decoupled rotary key $k_{pe} \in \mathbb{R}^{64}$, totalling 576 floats per token per layer.
   - **8.9× smaller memory footprint** than storing uncompressed keys and values ($16 \text{ heads} \times 192 + 16 \text{ heads} \times 128 = 5120 \text{ floats}$).
   - Interleaved RoPE: $\theta = 6 \times 10^6$, $\text{rotary\_dim} = 64$.
   - Head-wise output gate before final projection: $\text{out} = \text{out} \odot \text{sigmoid}(g\_proj(x))$.

2. **KDA (Kimi Delta Attention)**:
   - Gated-delta linear attention with fixed-size recurrent state $S \in \mathbb{R}^{16 \times 128 \times 128}$ in FP32.
   - Zero KV cache growth: memory usage is strictly $O(1)$ regardless of sequence length.
   - Short causal depthwise conv1d ($k=4$, SiLU activation) on Q, K, V.
   - Safe-gate decay formulation:
     $$g_{log} = -5.0 \cdot \text{sigmoid}(\exp(A_{log}) \cdot (f + dt\_bias))$$
   - Write strength: $\beta = \text{sigmoid}(b\_proj(x))$.

---

### 2.3 Edge0-35B Topology (`Qwen3.5-MoE` / `Qwen3.6-35B-A3B`)

Verified directly against `models/edge0-35b/config.json`, `lora_edge0_35b.safetensors`, and `prerouter_edge0_35b.safetensors`:

- **Architecture**: `Qwen3_5MoeForConditionalGeneration` / `Qwen3_6_35B` (`model_type = "qwen3_5_moe"`, `text_config.model_type = "qwen3_5_moe_text"`, adapter in `crates/flm-model/src/arch/qwen/adapter.rs`)
- **Layers**: 40 decoder layers (`num_hidden_layers = 40`), all sparse MoE, plus 1 Multi-Token Prediction layer (`mtp_num_hidden_layers = 1`, extracted strictly from checkpoint tensors without synthetic fallback) and an optional 27-layer `VisionTower` (`DeferredCheckpointTowers`, `hidden_size = 1152`, `intermediate_size = 4304`, `num_heads = 16`, `out_hidden_size = 2048`, `patch_size = 16`, `spatial_merge_size = 2`, `temporal_patch_size = 2`)
- **Hidden Dimension & Context**: $D = 2048$, vocabulary size `248,320` (untied `lm_head`), RMSNorm $\epsilon = 1 \times 10^{-6}$, `max_position_embeddings = 262,144`
- **Hybrid 3:1 Attention Distribution** (`full_attention_interval = 4`; uniform `Gqa` when `layer_types` is omitted):
  - **Gated DeltaNet Linear Attention (30 layers)**: Repeating 3-layer blocks (`0..=2`, `4..=6`, ..., `36..=38`) with `16` key heads ($d_k = 128$), `32` value heads ($d_v = 128$), causal short conv1d ($k = 4$), and fixed-size `FP32` recurrent state ($O(1)$ memory per layer).
  - **Full Gated GQA Attention (10 layers)**: Layers `3, 7, 11, 15, 19, 23, 27, 31, 35, 39` with `16` query heads, `2` KV heads (`8:1` GQA), `head_dim = 256`, output gate (`attn_output_gate = true`), and interleaved 3D M-RoPE (`mrope_section = [11, 11, 10]`, `partial_rotary_factor = 0.25`, `rope_theta = 10,000,000`).
- **Routed & Shared Experts**: `256` routed experts per layer $\times$ `40` layers = **`10,240` routed experts total** (`moe_intermediate_size = 512`, `1,769,472 B` / `1.6875 MiB` per expert bundle, `16.875 GiB` routed weights across 4 `.safetensors` shards totaling `19.51 GB` / `18.17 GiB` on disk), softmax top-8 routing (`num_experts_per_tok = 8` in `config.json`; `K = 4` staged adapter profile), plus `1` gated shared expert per layer (`shared_expert_intermediate_size = 512`). Base and expert projections use 4-bit affine (`group_size = 64`); per-layer `mlp.gate` and `mlp.shared_expert_gate` use 8-bit affine (`group_size = 64`).
- **Co-located Adapters**:
  - `prerouter_edge0_35b.safetensors` (`138.4 MB` / `132.0 MiB`, `F16`): `33` trained lookahead heads (`owners = 6..=38`, predicting layers `7..=39`, `D_feat = 2048 + 256 + 256 = 2560`, hidden `512`, output `256`).
  - `lora_edge0_35b.safetensors` (`42.4 MB` / `40.4 MiB`, `620` `F16` tensors): unmerged Recover-LoRA (`r = 16`, `alpha = 32.0`, scale `2.0`) on `linear_attn`, `self_attn`, and always-resident `mlp.shared_expert` projections (never on streamed routed experts).

---

### 2.4 Edge0-145B / Edge0-120B Topology (`qwen4exp` / Strata Latent Sparse MoE)

Full specification, residency math, CLI/server/FFI usage, and measured Desktop + Android benchmarks live in [`docs/models/edge0-145b.md`](models/edge0-145b.md):

- **Architecture & Pack Format**: `qwen4exp` (`Qwen3.8-Flash-Next`) distributed as multi-file Strata packs (`strata pack index v3` `index.txt`/`dense.bin`, `strata native experts v6` `native_experts.txt`/`experts.bin`, `model-skeleton.gguf`, `latent_dense_{q8,q4}.bin`, `labels.bin`, `scales/l*.f32` for `Q3_K` or 16-byte per-expert tails for `NVFP4`, and `ple-fp8.gguf`), classified structurally by [`CheckpointPackKind::StrataPack`](../crates/flm-get/src/strata_pack/mod.rs) and executed by [`crates/flm-model/src/strata/mod.rs`](../crates/flm-model/src/strata/mod.rs), [`crates/flm-quant/src/strata/mod.rs`](../crates/flm-quant/src/strata/mod.rs), [`crates/flm-ops/src/kernels/strata/mod.rs`](../crates/flm-ops/src/kernels/strata/mod.rs), and [`crates/flm-engine/src/strata_exec/mod.rs`](../crates/flm-engine/src/strata_exec/mod.rs).
- **Layers & Hyper-Connections**: `48` decoder layers ($H = 2560$, vocabulary `248,320`, `trained_context_len = 262,144`) over `4`-stream Hyper-Connections (`hc = 4`, flattened width `10,240`, bottleneck `low_rank = 320`), plus a `blk.1` 16-head 3-gram `f8_e4m3` Per-Layer Embedding (`ple-fp8.gguf`, `47.68 GiB`, streamed strictly via `pread` / 64-bit `ByteSource` at `2,560 B/tok` — never `mmap`'d).
- **Hybrid `3:1` Sequence Mixers**: `36` Gated DeltaNet recurrent layers (`16` key heads $\times$ `128`, `48` value heads $\times$ `128`, `d_conv = 4`, `FP32` state) + `12` full QSA GQA layers (`l % 4 == 3`: `24` Q / `2` KV heads, `head_dim = 256`, sigmoid query gating, partial `NeoX` M-RoPE `[11, 11, 10, 0]`, `compress_ratios = 4` block-mean key pooling, and a 4-head DSA Lightning Indexer with `idx_key_dim = 128`, `top_k = 2048`).
- **Latent Sparse MoE & Two-Mode Residency (`StrataFitPlan`)**: `512` routed experts/layer (`top_k = 10`, `G = 8` routing groups, latent width `ELL = 1792` on 145B / `1280` on 120B, SwiGLU `FF = 640`) plus `1` sigmoid-gated shared expert. [`StrataFitPlan::solve`](../crates/flm-common/src/memory_budget/strata_fit/mod.rs) selects `ResidentFast` (`Q8_0` D/U, `~47 GiB` clean file-backed mmap, `64 MiB` PLE LRU) on workstations or `LowRamStream` (`Q4_0` D/U, `max_packed_layer_bytes = 154.5 MiB` double-buffered layer streaming with `Advice::DontNeed`, `16 MiB` PLE LRU, `~2.27–2.39 GiB` peak `VmRSS`, `0` swap) on mobile/constrained hosts and browser OPFS ([`crates/flm-web/src/backend/strata_web.rs`](../crates/flm-web/src/backend/strata_web.rs)).

---

## 3. Quantization Affine Format

ferrisLM stores linear projection weights in a 4-bit affine packed representation with group scaling and shifting.

### 3.1 Format Parameters

Defined in [`flm-quant::format`](../crates/flm-quant/src/format.rs):

- **Bit Width**: 4 bits per weight element ($2^4 = 16$ quantization buckets, values $0..15$).
- **Group Size**: $G = 64$ consecutive input elements share one scale and one bias.
- **Packing Factor**: 8 nibbles packed per 32-bit unsigned integer word (`u32`).
- **Words per Group**: $G / 8 = 8$ words per quantization group.
- **Row Dimension Calculations**:
  $$\text{packed\_row\_words} = \left\lceil \frac{\text{in\_features}}{8} \right\rceil$$
  $$\text{num\_groups} = \left\lceil \frac{\text{in\_features}}{64} \right\rceil$$

### 3.2 Word-Level Packing Order (LSB-First)

Within a 32-bit word, nibbles are packed least-significant-bit first:

```text
Bit:    31..28   27..24   23..20   19..16   15..12   11..8    7..4     3..0
Nibble:   q7       q6       q5       q4       q3       q2       q1       q0
```

- Nibble extraction:
  $$q_k = \left( \text{word} \gg (4 \times k) \right) \& 0\text{x}0\text{F}$$
- Packed word assembly:
  $$\text{word} = \sum_{k=0}^{7} (q_k \& 0\text{x}0\text{F}) \ll (4 \times k)$$

### 3.3 Dequantization Arithmetic

For weight element $x_{i,j}$ belonging to row $i$ and group $g = \lfloor j / 64 \rfloor$:
$$w_{i,j} = \text{scale}_{i,g} \cdot q_{i,j} + \text{bias}_{i,g}$$
where:

- $q_{i,j} \in \{0, \dots, 15\}$ is the unpacked unsigned 4-bit integer.
- $\text{scale}_{i,g}$ and $\text{bias}_{i,g}$ are stored on disk as `BF16` and uploaded to GPU once as single-source packed `bf16x2` words (`QuantScaleBiasBuffers::PackedBf16x2` in `crates/flm-model/src/model/graph_weights/quant/mod.rs` and `crates/flm-model/src/model/graph_weights/quant/stacked.rs`, unpacked to `F32` inside WGSL via `unpack_bf16x2_f32` in `crates/flm-ops/shaders/include/quant4.tmpl.wgsl` without redundant widened `f32` scale/bias buffers; `GraphWeights::device_bytes()` tracks exact resident bytes, and `LazyMlaKvBDense` in `crates/flm-model/src/model/graph_weights/attention.rs` defers dense MLA `kv_b` materialization until `T >= 170` expanded prefill, `L180.A`).

### 3.4 Expert Bundle Anatomy

Each routed expert in an MoE layer comprises 9 distinct byte ranges across gate, up, and down projections:

| Projection       | Weight Shape (`U32`) | Weight Bytes    | Scales Shape (`BF16`) | Biases Shape (`BF16`) | Scale/Bias Bytes | Total Projection Bytes       |
| ---------------- | -------------------- | --------------- | --------------------- | --------------------- | ---------------- | ---------------------------- |
| `gate_proj`      | `[512, 192]`         | 393,216 B       | `[512, 24]`           | `[512, 24]`           | 24,576 B each    | 442,368 B                    |
| `up_proj`        | `[512, 192]`         | 393,216 B       | `[512, 24]`           | `[512, 24]`           | 24,576 B each    | 442,368 B                    |
| `down_proj`      | `[1536, 64]`         | 393,216 B       | `[1536, 8]`           | `[1536, 8]`           | 24,576 B each    | 442,368 B                    |
| **Total Bundle** | —                    | **1,179,648 B** | —                     | —                     | **147,456 B**    | **1,327,104 B (≈1.266 MiB)** |

This 1,327,104-byte bundle is the atomic unit of streaming managed by [`flm-stream`](../crates/flm-stream).

---

## 4. Adapter Contract (LoRA & Prerouter)

Adapters are stored as standalone `.safetensors` files co-located with base weights. They remain strictly **unmerged** at runtime to keep base weights read-only and shareable across sessions.

### 4.1 Unmerged Recover-LoRA (`lora_{tier}.safetensors`)

Recover-LoRA compensates for 4-bit quantization loss on attention projections and dense MLPs:

- **Rank**: $r = 16$
- **Alpha**: $\alpha = 32.0$
- **Scaling Factor**: $\text{scale} = \alpha / r = 32.0 / 16.0 = 2.0$
- **Data Type**: `F16` (converted to `F32` on host/device)

#### Mathematical Formulation

For a linear layer computing $y = W x$:
$$\Delta y = 2.0 \cdot \left( B \cdot (A \cdot x) \right)$$
$$y_{\text{final}} = W x + \Delta y$$
where $A \in \mathbb{R}^{16 \times D_{in}}$ and $B \in \mathbb{R}^{D_{out} \times 16}$.

#### Strict Targeting & Hot-Swap Multi-LoRA Execution

LoRA adapts resident spine projections only:

- **KDA / Gated DeltaNet Linear Attention**: `q_proj`, `k_proj`, `v_proj`, `f_proj`, `b_proj`, `g_proj`, `o_proj` (and Qwen3.5 `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`).
- **MLA / GQA Attention**: `q_b_proj`, `kv_b_proj`, `g_proj`, `dense` (or `q_proj`, `k_proj`, `v_proj`, `o_proj`), plus optional `lm_head` LoRA.
- **Resident Dense / Shared MLP**: Layer 0 dense MLP (`gate_proj`, `up_proj`, `down_proj` on `edge0-8b`) and always-resident `mlp.shared_expert` projections (on `edge0-35b`).
- **GPU Overlay, Prefix Isolation & On-Device Training (`L179.A`, `L179.D`, `L180.A`, `L180.F`)**: Per-request and stacked multi-LoRA / aLoRA adapters upload through `GraphWeights::upload_lora_overlay` (`crates/flm-model/src/model/graph_weights/lora_overlay.rs`) with embedded `qmv_packed_lora` SPIR-V (`crates/flm-ops/build.rs`), rebind live sessions via `SessionState::rebind_gpu_weights_if_needed` (`crates/flm-engine/src/state/gpu_capacity/mod.rs`) and `invalidate_replay_for_adapter_switch` (`crates/flm-engine/src/decode/replay/mod.rs`), cache bound views in `ModelLoraCache` (`crates/flm-runtime/src/lora/model_bind.rs`), and isolate prefix/KV caches across adapter subsets via `ConfigFingerprint::from_config_with_adapter` (`crates/flm-runtime/src/prefix_cache/mod.rs`), `RadixEdgeKey` `(PrefixHash, TokenId, AdapterSetDigest)`, and `AdapterCacheKey` (`crates/flm-serve/src/inference/lora_cache.rs`). On-device QLoRA fine-tuning executes all 13 GPU backward kernels inside `GpuLoraTrainer` (`crates/flm-train/src/trainer/gpu_lora.rs`), alongside causal pretraining (`crates/flm-train/src/pretrain/mod.rs`), distillation (`crates/flm-train/src/student/playground/distil/mod.rs`), and disk-streamed LOMO training (`crates/flm-train/src/moe_lomo_trainer/mod.rs`).

> [!CAUTION]
> **Base Recover-LoRA Streaming Invariant vs. Multi-LoRA Overlays (`L172.B.2`, `L173.D.1`, `L179.A`)**:
> Base `Recover-LoRA` (`LoraDelta::validate_target` in [`crates/flm-model/src/modules/lora/mod.rs`](../crates/flm-model/src/modules/lora/mod.rs)) must **NEVER** target streamed routed expert projections (`mlp.experts.*` / `mlp.switch_mlp.*`) so SSD/OPFS-streamed base expert bundles stay zero-copy within bounded `SlotPool` memory. Fine-tuning and runtime multi-LoRA overlays additionally classify `LoraTargetKind::{AttentionOrDense, SharedExpert, RouterGate, RoutedExpert}`, rebinding GPU adapter overlays per session via `GraphWeights::upload_lora_overlay` and `SessionState::rebind_gpu_weights_if_needed` with adapter-scoped KV/prefix cache isolation (`ShardedRadixKvCache`).

---

### 4.2 Trained Prerouter Heads (`prerouter_{tier}.safetensors`)

The Prerouter predicts routing activations for layer $L+1$ at token $t+1$ during the forward pass of layer $L$ at token $t$.

#### Head Distribution & Ownership

- 16 prediction heads owned by layers `7..=22`.
- Head owned by layer $L$ predicts routing for layer $L+1$ (consumers are layers `8..=23`).
- Data type: `F16`. Total file size: 38.8 MB for Edge0-8B.

#### Input Feature Vector ($D_{feat} = 1792$)

Constructed by concatenating the hidden state with one-hot vectors of current and previous top-K expert selections:
$$\text{feats} = \left[ h \parallel \text{one\_hot}(\text{topk}_{t}) \parallel \text{one\_hot}(\text{topk}_{t-1}) \right]$$

- $h \in \mathbb{R}^{1536}$: Hidden state entering layer $L$'s MoE block.
- $\text{one\_hot}(\text{topk}_{t}) \in \mathbb{R}^{128}$: Binary indicator of experts executed at token $t$.
- $\text{one\_hot}(\text{topk}_{t-1}) \in \mathbb{R}^{128}$: Binary indicator of experts executed at token $t-1$.

#### Network Architecture

$$\text{logits} = \text{linear\_init}(\text{feats}) + \text{fc2}\left( \text{gelu\_erf}(\text{fc1}(\text{feats})) \right)$$
where:

- $\text{linear\_init}: \mathbb{R}^{1792} \to \mathbb{R}^{128}$ (residual skip connection)
- $\text{fc1}: \mathbb{R}^{1792} \to \mathbb{R}^{512}$
- $\text{gelu\_erf}(x) = 0.5 \cdot x \cdot \left( 1 + \text{erf}(x / \sqrt{2}) \right)$ (exact error function GELU)
- $\text{fc2}: \mathbb{R}^{512} \to \mathbb{R}^{128}$

#### Handover Contract

1. The Prerouter outputs unnormalized logits on the host/device.
2. The prefetch coordinator extracts speculative top-K indices and enqueues asynchronous NVMe reads.
3. When token $t+1$ executes layer $L+1$, the true router evaluates exact routing:
   - If speculative predictions hit, expert weights are already resident in the GPU `SlotPool` (hit latency $\approx 0\text{ ms}$).
   - If a miss occurs, the streaming subsystem executes an on-demand fallback load.

---

## 5. Behavioral Invariants & Trap Protections (T1–T12)

The engine enforces explicit protections against 12 subtle failure modes documented in docs/design/target_model.md §2.9:

| Trap ID | Description                       | Specification & Mitigation                                                                                                                                                    |
| ------- | --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **T1**  | **Hidden-State NaN Clipping**     | Post-layer guard: $h = \text{clamp}(h, -1000.0, 1000.0)$. Any NaN is replaced with $0.0$. Prevents catastrophic generation collapse into token `!` (0).                       |
| **T2**  | **Greedy First Token**            | First generated token after prompt prefill must use greedy argmax sampling ($T=0.0$), ensuring stable initiation of reasoning blocks.                                         |
| **T3**  | **Ungated Shared Expert**         | Ling 3.0 uses an ungated shared expert residual: $y = \sum w_i E_i(x) + E_{shared}(x)$. Gating must NOT be applied.                                                           |
| **T4**  | **SwiGLU Bundle Order**           | Weights are packed in `(up_proj, gate_proj, down_proj)` order to match $\text{swiglu}(up, gate) = \text{silu}(gate) \odot up$. A swap degrades relative L2 from 0.2% to 100%. |
| **T5**  | **Group Masking Broadcast**       | MoE routing group masking must broadcast across the group. If `topk_group == n_group`, masking is skipped to avoid partitioning faults.                                       |
| **T6**  | **Dual Routing Math**             | Expert _selection_ uses $\text{sigmoid}(\text{logits}) + \text{bias}$; expert _weights_ use raw $\text{sigmoid}(\text{logits})$ without bias.                                 |
| **T7**  | **Weight Normalization Epsilon**  | The $\epsilon = 1 \times 10^{-20}$ must be placed in the denominator: $w_i = w_i / (\sum w + 10^{-20})$.                                                                      |
| **T8**  | **Physical Overflow Zero Slot**   | Unmapped or dropped experts write to a dedicated, physically allocated zero-slot in GPU memory.                                                                               |
| **T9**  | **Prefill Prerouter Priming**     | Prerouter state must be primed at the final token of the prefill stage, preserving prediction continuity into decode step 0.                                                  |
| **T10** | **Unquantized Router Gate**       | Router gating matrix `mlp.gate.weight` is preserved in full BF16, even though all neighboring projection weights are 4-bit.                                                   |
| **T11** | **LM Head Last-Token Projection** | LM head projection is applied only to the final position $h[0, -1]$, avoiding redundant projection over prefill tokens.                                                       |
| **T12** | **Ignore `use_cache: false`**     | The `use_cache: false` flag in `config.json` is a training artifact and is disregarded by the inference engine.                                                               |

---

## 6. The Device Seam (`gpu-compute`) & Architectural Limits

ferrisLM decouples the tensor model graph from physical GPU loaders via the [`gpu-compute`](../crates/gpu-compute) seam crate (DESIGN §3.4).

### 6.1 Seam Architecture

The seam defines five primary abstractions:

1. `ComputeDevice`: Device-level memory allocation, pipeline compilation, capability query, and command recorder creation.
2. `DeviceBuffer`: Contiguous buffer allocation supporting sub-slicing (`BufferSlice`), host read/write round-trips, and persistent mapping.
3. `ComputeKernel`: Compiled pipeline handle encapsulating a stable `KernelId` and reflected workgroup dimensions.
4. `CommandRecorder`: Stateless command stream recording for compute dispatches, execution/memory barriers, and buffer-to-buffer copies.
5. `DeviceCaps`: Queryable hardware constraints (subgroup size, max buffer sizes, push constant limits, and unified memory upload strategy).

### 6.2 Backends: Hardware vs. Reference Oracle

The repository maintains three `ComputeDevice` implementations plus a dedicated multi-threaded host CPU kernel crate:

| Backend                   | Location                                                            | Role & Purpose                                                                                                                                                                                             | Validation Scope                                                                     |
| ------------------------- | ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| **`gpu_compute::vulkan`** | [`crates/gpu-compute/src/vulkan`](../crates/gpu-compute/src/vulkan) | **Native Hardware Engine**: Native desktop, server, and mobile execution on Vulkan 1.2–1.4 and MoltenVK (`VK_EXT_memory_priority`, double-buffered `StagingPool`, timeline semaphores, `VkPipelineCache`). | Full hardware concurrency, hazard-tracked barriers, and driver validation layers.    |
| **`gpu_compute::wgpu`**   | [`crates/gpu-compute/src/wgpu`](../crates/gpu-compute/src/wgpu)     | **Portable & Browser WebGPU Engine**: Executes on browser `WebGPU` (`wasm32`) and native `wgpu` (`Metal`, `DX12`, `Vulkan`) with `UniformBufferRing`, `SubmissionWaitFuture`, and async readback.          | WebGPU binding/workgroup limits, shadow staging, and `wasm32` async execution.       |
| **`CpuDevice`**           | [`crates/flm-ops`](../crates/flm-ops/src/device/cpu)                | **Host Oracle & Debug Reference**: Executes pure scalar Rust reference functions in recorded dispatch order. Facilitates GPU-free testing and whole-graph parity validation.                               | **Dataflow only**. Does not validate concurrency, race hazards, or missing barriers. |

Production `--backend cpu` execution uses topology-aware parallel SIMD and integer-dot tiled kernels in [`flm-cpu-kernels`](../crates/flm-cpu-kernels), [`flm-simd`](../crates/flm-simd), and [`flm-quant`](../crates/flm-quant) (AVX2, AVX-512 VNNI, NEON `SDOT`/`I8MM`, `wasm32` `simd128`) rather than the scalar `CpuDevice` oracle.

> [!IMPORTANT]
> **`CpuDevice` is an oracle and debug reference, NOT a product or production execution path.**
> It must **never** be benchmarked or cited in performance metrics. Its sole purpose is proving dataflow correctness, tensor shapes, and buffer binding wiring in GPU-free environments.
>
> Every canonical compute kernel registered in `registry.rs` or used in the graph MUST have an exhaustive `CpuDevice` dispatch arm with **zero wildcard arms** (`_ =>`). Any missing kernel entry immediately fails compilation (L20.18).

### 6.3 Hard WebGPU Architectural Limits

All compute kernels in ferrisLM adhere strictly to two global resource limits:

1. **$\le 8$ Storage Buffer Bindings per Kernel**:
   Enforced mechanically across all shaders in `crates/flm-ops/shaders/*.tmpl.wgsl` by `python3 scripts/check_descriptor_count.py`.
2. **$\le 256$ Invocations per Workgroup ($x \times y \times z \le 256$)**:
   Enforced mechanically across all shaders and template definitions by `python3 scripts/check_workgroup_size.py`.

#### Why These Limits Matter: Browser Portability & Driver Robustness

These constraints are **WebGPU-relevant hard architectural limits**, not merely MoltenVK folklore:

- The W3C WebGPU specification sets default adapter limits of `maxStorageBuffersPerShaderStage = 8` and `maxComputeInvocationsPerWorkgroup = 256`.
- Relying on values above these limits would immediately break browser execution (L21) on standard WebGPU devices without custom extension negotiation.
- On native Apple Silicon via MoltenVK, adhering to $\le 8$ storage buffers avoids spilling descriptor sets across multiple Metal argument buffers, preserving low kernel dispatch latency.
- Enforcing these limits at build time through `just lint` ensures that the native Vulkan engine and the future in-browser WebGPU backend share an identical shader codebase without forks or dialect rewrites.

---

## 7. Architecture Admission Policy & Target Matrix

ferrisLM's core value proposition is **sparsity exploitation via streaming MoE**: only active expert parameters are streamed from NVMe storage on demand, allowing models with massive parameter counts to run on consumer memory footprints.

### 7.1 Admission Criteria (docs/design/multi_arch.md §14.2)

An architecture registered in [`ArchRegistry::builtin()`](../crates/flm-model/src/arch/registry/mod.rs) (verified by the 9-family smoke and parity matrix in `crates/flm-testkit/src/smoke_matrix.rs`) executes under one of two explicit residency regimes:

1. **Sparse Routed-MoE (`ExecutionClass::StreamedMoe` / `ResidentMoe`)**:
   - Uses routed Mixture-of-Experts layers (`BailingMoeV3`, `Qwen3` / `Qwen3.5` / `Qwen3.6` MoE, `Mixtral`, `DeepSeek-V2`/`V3`/`V4`, `GLM` MoE, `Llama-4`, `MiMo`).
   - Streams routed experts via `SlotPool` / `MultiChunkSlotPool` + `PrefetchCoordinator` when model bytes exceed device memory, or holds them resident (including two-phase spine-first VRAM + GTT spillover on discrete GPUs).
2. **Resident Dense, Hybrid, Recurrent, Encoder & Multimodal Models (`ExecutionClass::Dense`)**:
   - Operates strictly under `ResidencyPolicy::Resident` (all weights loaded at init).
   - Covers dense/hybrid transformer and recurrent families (`Llama`, `Qwen2`/`2.5`/`3`/`3.5`, `Mistral`, `Gemma`/`Gemma-2`/`Gemma-3`/`Gemma-4` PLE, `Phi`, `Cohere-2`, `Granite`, `MiniCPM` SALA, `SmolLM3` NoPE, `BitNet`, plus pure recurrent `Mamba2SsdState` and `Rwkv7State` in `crates/flm-model/src/modules/recurrent/`), bidirectional encoders (`bert` for `/v1/embeddings` and `/v1/rerank`), persistent single-submit GPU `VisionTower` (`ViT` / `DeepStack` / 3D M-RoPE) and `AudioEncoder` towers (`DeferredCheckpointTowers`, `crates/flm-engine/src/prefill/multimodal/mod.rs`, `L180.E`), and on-device training (`crates/flm-train/`, `L179.D`).
   - Unsupported or incomplete checkpoint fields always fail loudly with typed `ArchError` (zero silent PRNG or hardcoded fallbacks, `L179.C`).

> [!CAUTION]
> **Dense Streaming Prohibition (docs/design/multi_arch.md §14.2)**:
> 100% of a dense model's parameters are active on every token. Streaming a dense model from NVMe storage forces complete parameter reload per token (~4.5 GB/token for 8B at 4-bit, yielding ~0.44 tok/s at 2 GB/s NVMe throughput — ~50× slower than holding it resident).
> Passing `--stream` to a dense checkpoint is a **hard error** returning typed `Error::Config`, never a silent performance regression.

### 7.2 Target Architecture Matrix (docs/design/multi_arch.md §14.13)

| Family / Model                                             | Regime     | Default Residency                                 | Routing Law                     | Attention / Sequence Spec                           | Special Mechanisms                                                                                                                                   |
| ---------------------------------------------------------- | ---------- | ------------------------------------------------- | ------------------------------- | --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Bailing / Ling 3.0** (`edge0-8b`)                        | Sparse MoE | `StreamedExperts`                                 | Sigmoid-Group Top-8             | Hybrid (`18` KDA + `6` MLA)                         | 24 layers (1 dense + 23 × 128 experts), ungated shared expert, T1–T12                                                                                |
| **Qwen3.5 / Qwen3.6 MoE** (`edge0-35b`)                    | Sparse MoE | `StreamedExperts`                                 | Softmax Top-8 (`K=4` adapter)   | Hybrid (`30` DeltaNet + `10` GQA)                   | 40 × 256 = 10,240 experts, gated shared expert, 3D M-RoPE, 33 prerouters, 27L ViT, 1L MTP                                                            |
| **Qwen4Exp / Strata** (`edge0-145b` / `edge0-120b`)        | Latent MoE | `StrataFitPlan` (`ResidentFast` / `LowRamStream`) | Softmax Top-10 (`G = 8` groups) | Hybrid (`36` DeltaNet + `12` QSA GQA + DSA Indexer) | 48 × 512 latent experts (`Q3_K`/`IQ4_NL` or `NVFP4`), 4-stream HC (`low_rank=320`), `pread` `ple-fp8.gguf` ([`edge0-145b.md`](models/edge0-145b.md)) |
| **Qwen3.5 Dense Hybrid** (`qwen3.5-0.8b`/`2b`/`4b`)        | Dense      | `Resident`                                        | N/A                             | Hybrid (`3:1` DeltaNet + GQA)                       | Gated GQA, interleaved M-RoPE, native ViT projector                                                                                                  |
| **Gemma-4 Edge Multimodal** (`gemma-4-e2b`/`e4b`)          | Dense      | `Resident`                                        | N/A                             | Interleaved SWA + Global GQA                        | $(1+w)$ Gemma RMSNorm, `PLE`, shared-KV GQA, `final_logit_softcap`, Vision + Audio                                                                   |
| **Llama-3.x / Llama-4 / Mistral / Qwen2–3 / Gemma-2–3**    | Dense      | `Resident`                                        | N/A                             | GQA (+ Ring SWA / QK-norm)                          | RoPE scaling, `KvLayout::Ring` SWA, QK-norm, softcapping                                                                                             |
| **Mixtral 8x7B**                                           | Sparse MoE | `StreamedExperts`                                 | Softmax Top-2                   | GQA                                                 | `PerExpert` layout (`w1`, `w3`, `w2`), large bundles                                                                                                 |
| **DeepSeek-V2 / V3 / V4**                                  | Sparse MoE | `StreamedExperts`                                 | Sigmoid-Group Top-K             | MLA (+ optional DSA indexer)                        | Gated shared expert, multi-latent KV compression, DSA sparse decode                                                                                  |
| **Mamba-2 / RWKV-7 / BERT / Granite / Cohere-2 / SmolLM3** | Dense/SSM  | `Resident`                                        | N/A                             | Recurrent SSD / WKV7 / BiDir / NoPE GQA             | `Mamba2SsdState`, `Rwkv7State`, WordPiece embeddings, scaling multipliers, `NoPE` flags                                                              |

---

## 8. Quantization Plurality & Native GGUF v3 Support

### 8.1 Quantization Formats (`QuantScheme` & `WeightScheme`, docs/design/multi_arch.md §14.9)

Quantization behavior in ferrisLM is governed by [`QuantScheme`](../crates/flm-common/src/spec/mod.rs) and the canonical [`WeightScheme`](../crates/flm-common/src/policy/mod.rs) enum (`Track L144.A.3`):

- `QuantScheme::Affine4Bit { group_size }`: 4-bit packed integer weights (8 nibbles/`u32`) with single-source packed `bf16x2` scale/bias buffers on GPU (`QuantScaleBiasBuffers::PackedBf16x2`, `L180.A`, plus `PlaneSplitScheme` bitplane layout).
- `QuantScheme::Affine8Bit { group_size }`, `QuantScheme::Mxfp4`, `QuantScheme::Fp8E4m3 { block_size }`: 8-bit affine, microscaling `E2M1`/`E8M0` FP4, and block `E4M3` FP8.
- `QuantScheme::Plain { dtype }`: Unquantized floating-point passthrough (`BF16`, `F16`, `F32`).
- `QuantScheme::Gptq4 { group_size, act_order }` & `QuantScheme::Awq4 { group_size }`: GPTQ (with optional `g_idx` permutation) and AWQ 4-bit formats.
- `QuantScheme::{Q4K, Q5K, Q6K, Q3K, Q2K, Iq4Nl, Iq4Xs}` & GGUF block quantization (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`–`Q6_K`, `IQ1_S`–`IQ4_XS`): Native 256-weight super-block `K`-quants and non-linear codebook `I`-quants in `crates/flm-quant/src/gguf_blocks/mod.rs` and `QuantMixPreset` (`crates/flm-quant/src/presets.rs`) (`L144.A`, `L148.A`, `L180.B`).

### 8.2 Native GGUF v3 Container, Zero-Bloat GPU Weights & Tiled SIMD Kernels (`L144`, `L148.A`, `L172.C.1`, `L180.B`)

> [!IMPORTANT]
> **Architecture Status (Superseding Earlier No-GGUF Isolation Note):**
>
> 1. **GPU-Free In-Tree GGUF Parser & Exporter**: Binary GGUF v2/v3 parsing (`GgufFile`, zero-copy `GgufMappedStore`, 32-byte alignment, bounds-checked metadata/tensor tables) and GGUF export (`flm export --format gguf` in [`crates/flm-safetensors/src/writer/gguf.rs`](../crates/flm-safetensors/src/writer/gguf.rs)) live in GPU-free [`crates/flm-safetensors/src/gguf/mod.rs`](../crates/flm-safetensors/src/gguf/mod.rs) (enforced by `scripts/check_gguf_type_coverage.py`), bridged to `Model` loading (`ArchRegistry`, `TensorNamer`, sibling `mmproj` projectors, `FitPlan`) in [`crates/flm-model/src/loader/gguf/mod.rs`](../crates/flm-model/src/loader/gguf/mod.rs) and `ollama://` / `hf://` pulls in [`flm-get`](../crates/flm-get).
> 2. **Native GPU Block Upload & MMV/MMQ Shaders**: Raw GGUF block formats (`Q4_0`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `Q2_K`–`Q6_K`) upload to GPU in native block bytes (`GgufGpuUploadMode`) without `Affine8` expansion (`crates/flm-ops/src/kernels/qmv_kquant.rs`), with full WGSL/SPIR-V MMV/MMQ and scalar `CpuDevice` parity.
> 3. **Zero-Heap Streaming & Tiled Host SIMD Execution**: Host CPU execution pairs zero-copy mapped K-quant buffers (`crates/flm-model/src/modules/linear/`) with zero-heap stack-superblock parallel `Q8_1`/`Q8_K` SIMD integer dot kernels and `4x8` repacked tile matrices (`Q5KTile4x8Matrix`, `Q3KTile4x8Matrix`, `Q2KTile4x8Matrix`, `Iq4XsTile4x8Matrix`, `Q4_K`, `Q4_0`, `IQ4_NL`, `Q8_0`) in [`crates/flm-quant/src/repack_gguf/mod.rs`](../crates/flm-quant/src/repack_gguf/mod.rs) and [`crates/flm-cpu-kernels/src/kernels/tile_gguf/mod.rs`](../crates/flm-cpu-kernels/src/kernels/tile_gguf/mod.rs) across AVX2, AVX-512 VNNI, ARM NEON `SDOT`/`I8MM`, and topology-aware worker scaling (`CpuTopology` in `crates/flm-common/src/parallelism/`).

---

## 9. Architecture Adapter Integration Guide

To add a new architecture adapter to ferrisLM, follow this six-step protocol:

```mermaid
flowchart LR
    ADAPT["1. Adapter<br/>crates/flm-model/src/arch/&lt;family&gt;/"] --> NAMER["2. Tensor Namer<br/>namer.rs (TensorRole)"]
    NAMER --> REG["3. Register<br/>ArchRegistry::builtin()"]
    REG --> GEN["4. Tiny Generator<br/>crates/flm-testkit/src/tiny/"]
    GEN --> CONF["5. Conformance<br/>Gates C1–C7 Suite"]
    CONF --> VERIFY["6. Verification<br/>flm verify --against &lt;mlx|hf&gt;"]
```

### Step 1: Create Adapter Module

In `crates/flm-model/src/arch/<family>/adapter.rs`, implement the [`Architecture`](../crates/flm-model/src/arch/registry/mod.rs) trait:

- `id(&self) -> ArchId`: Return the unique static `ArchId`.
- `detect(&self, config_json: &Value) -> Detection`: Return `Detection::Claim(Confidence::Exact)` when `architectures[0]` matches, `Confidence::Heuristic` on structural match, or `Detection::Reject(RejectReason)`.
- `spec(&self, config_json: &Value) -> Result<ModelSpec, ArchError>`: Parse into canonical `ModelSpec`. Reject unknown fields with `ArchError::UnsupportedFeature` (never silently default).
- `namer(&self) -> &dyn TensorNamer`: Return reference to the family's `TensorNamer`.

### Step 2: Implement Tensor Namer

In `crates/flm-model/src/arch/<family>/namer.rs`, implement [`TensorNamer`](../crates/flm-model/src/arch/namer.rs) mapping canonical [`TensorRole`](../crates/flm-model/src/arch/namer.rs) and `WeightPart` to exact safetensors keys using `const &'static str` patterns.

### Step 3: Register in Builtin Registry

Add the new adapter struct to [`ArchRegistry::builtin()`](../crates/flm-model/src/arch/registry/mod.rs).

### Step 4: Create Modular Synthetic Generator

In `crates/flm-testkit/src/tiny/<family>.rs`, create a `Tiny<Family>Spec` generator producing lightweight (< a few MB) valid checkpoints with `config.json` and `model.safetensors`. Ensure default test suites maintain peak RSS $< 1\text{ GB}$.

### Step 5: Add Conformance Target Entry

In `crates/flm-model/tests/test_architecture_conformance.rs`, add a `ConformanceTarget` entry to `CONFORMANCE_TARGETS`. The CI build assertion automatically verifies that every adapter in `ArchRegistry::builtin()` has a conformance entry and satisfies gates C1–C7:

- **C1**: Detection exclusivity.
- **C2**: Spec round-trip and unsupported field rejection.
- **C3**: Weight map completeness and tensor validation.
- **C4**: Kernel primitive parameter matching.
- **C5**: Layer execution plan structure.
- **C6**: Dimension dataflow integrity.
- **C7**: Residency policy and streaming validity.

### Step 6: Verify Parity

Run layer-by-layer parity verification:

```bash
flm verify models/<family-dir> --against hf
```

---

## 10. Supported Model Tiers & System Dataflow

| Model Tier                        | Base Architecture                 | Total Params                   | Active Params / Token | Layer Topology & Attention                                                                                                                                      | Active Memory Footprint                                                     | Checkpoint / Status                                                                             |
| :-------------------------------- | :-------------------------------- | :----------------------------- | :-------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------- |
| **`edge0-8b`**                    | Ling 3.0 Bailing Hybrid (`MoE`)   | 8.2B (4-bit affine)            | ~1.4B                 | 24 layers: 1 dense + 23 `MoE` (128 experts, top-8 routed + 1 shared), 18 KDA + 6 MLA                                                                            | **~0.5–1.0 GB** (streaming)<br/>**~4.3 GB** (static `packed_sb`)            | [`Edge0/Edge0-8B-A1B-preview`](https://huggingface.co/Edge0/Edge0-8B-A1B-preview)               |
| **`edge0-35b`**                   | Qwen3.5 / Qwen3.6 35B-A3B (`MoE`) | 35B (4-bit affine)             | ~3.0B                 | 40 layers: 256 experts/layer (`10,240` total, top-8 routed + 1 gated shared), 30 Gated DeltaNet + 10 GQA + 27L ViT + 1L MTP                                     | **~2.9 GB** (streaming)<br/>**~19.5 GB** (4 shards on disk)                 | Supported (`Qwen3_5MoeForConditionalGeneration`, `crates/flm-model/src/arch/qwen/`)             |
| **`edge0-145b` / `edge0-120b`**   | `qwen4exp` Strata Latent MoE      | 145B / 120B (`Q3_K` / `NVFP4`) | ~6.6B / ~6.1B         | 48 layers: 4-stream HC, 512 latent experts/layer (top-10 routed + 1 gated shared), 36 Gated DeltaNet + 12 QSA GQA (`r=4` + DSA `top_k=2048`), `pread` `ple-fp8` | **~2.27–2.39 GiB** (`LowRamStream`)<br/>**~47.8 GiB** (`ResidentFast` mmap) | Supported ([`docs/models/edge0-145b.md`](models/edge0-145b.md), `crates/flm-model/src/strata/`) |
| **`qwen3.5-0.8b`/`2b`/`4b`/`9b`** | Qwen3.5 Dense Hybrid              | 0.8B–9B (4-bit)                | 0.8B–9.0B             | Dense SwiGLU MLP + hybrid Gated DeltaNet (`3:1`) + gated GQA + native ViT                                                                                       | **~0.48–5.2 GB** (resident)                                                 | Supported (`Qwen3_5ForConditionalGeneration`)                                                   |
| **`qwen3.8-27b`**                 | Qwen3.8 Dense Hybrid              | 27B (4-bit affine)             | 27.0B                 | 64 layers: dense SwiGLU MLP + hybrid Gated DeltaNet (`3:1`) + GQA                                                                                               | **~14.5 GB** (resident)                                                     | Supported (`crates/flm-model/src/arch/qwen/`)                                                   |
| **`gemma-4-e2b`/`e4b`**           | Gemma 4 Edge Multimodal           | 2B–4.5B (4-bit)                | 2B–4.5B               | Per-Layer Embeddings (`PLE`), interleaved sliding/global GQA, shared KV, Vision + Audio encoders                                                                | **~2.6–3.5 GB** (resident)                                                  | Supported (`Gemma4ForConditionalGeneration`)                                                    |
| **`minicpm5-2b`**                 | MiniCPM-SALA Hybrid               | 2.4B (4-bit affine)            | 2.4B                  | 28 layers: 75% Lightning linear attention + 25% sparse sliding-window GQA                                                                                       | **~1.4 GB** (resident)                                                      | Supported (`crates/flm-model/src/arch/`)                                                        |

```mermaid
flowchart TD
    subgraph CLI ["Application & Entry Points"]
        BIN["flm CLI (run · chat · tui · serve · agent · bench · verify)"]
        APP["ferrisLM App (Flutter + flm-ffi + Embedded Server)"]
        WEB["Browser Web Worker (flm-web + WebGPU + OPFS)"]
    end

    subgraph RUNTIME ["Multi-Session Scheduler & Agent Core"]
        SCHED["flm-runtime<br/>Session Queue · Prefix Cache · GPU Worker Thread"]
        AGENT["flm-agent & flm-chat<br/>Tool Sandbox · Constrained Decoding · Remote Providers"]
        SERVE["flm-serve<br/>OpenAI · Gemini v1beta · Ollama · MCP · Per-Token Quotas"]
    end

    subgraph ENGINE ["Inference Engine (flm-engine)"]
        LOOP["Synchronous & Async Prefill / Decode Loop"]
        STATE["SessionState<br/>KDA Recurrent State + MLA Latent KV Cache"]
        SAMP["Sampler<br/>Greedy · Top-K · Top-P · Penalties"]
    end

    subgraph MODEL ["Model Execution Graph (flm-model)"]
        LAYERS["Layer Pipeline (Vec&lt;LayerPlan&gt;)"]
        ATTN["Hybrid Attention (KDA + MLA / GQA) + Unmerged LoRA"]
        MOE["Sparse MoE Block"]
        PREROUTE["Prerouter Lookahead Head"]
    end

    subgraph STREAM ["SSD & OPFS Streaming Subsystem (flm-stream)"]
        LRU["ResidencyManager<br/>Cross-Layer LRU Cache & Pinning"]
        POOL["SlotPool (Vulkan / WebGPU Buffer)"]
        IOWORK["IoPool<br/>Async NVMe / OPFS Prefetch Workers"]
        STORE["ExpertStore (flm-safetensors)<br/>Zero-Copy Page-Aligned mmap / OpfsSource"]
    end

    subgraph COMPUTE ["GPU Compute Backends (flm-ops & gpu-compute)"]
        KERN["Templated WGSL Compute Kernels"]
        VK["gpu_compute::vulkan (Vulkan 1.2+ / MoltenVK) & gpu_compute::wgpu (WebGPU)"]
        COPROC["Coprocessor Seam (graph-device)"]
    end

    BIN --> SCHED
    APP --> SCHED
    SERVE --> SCHED
    SCHED --> AGENT
    SCHED --> LOOP
    WEB --> LOOP
    LOOP --> STATE
    LOOP --> LAYERS
    LAYERS --> ATTN
    ATTN --> MOE
    MOE --> PREROUTE
    PREROUTE -. Speculative Lookahead .-> COPROC
    COPROC -. Predicted Expert IDs .-> IOWORK
    IOWORK --> STORE
    STORE --> POOL
    POOL --> LRU
    LRU --> MOE
    MOE --> KERN
    KERN --> VK
    LAYERS --> SAMP
```

---

## License

Dual-licensed under the [Apache License, Version 2.0](../LICENSE-APACHE) or the
[MIT License](../LICENSE-MIT) at your option; see [NOTICE](../NOTICE) for
third-party model and reference attributions.

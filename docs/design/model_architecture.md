# Model Architecture & `flm-model` Graph Lowering (`crates/flm-model`)

## 2. The target model

> **Scope & Single Source of Truth:** Canonical checkpoint tensor shapes, mathematical recurrences, and weight byte tables for the reference `models/edge0-8b` (`bailing_moe_v3_5` / Ling-8B) checkpoint live in [`target_model.md`](./target_model.md) (§2.1–§2.11). This document specifies how `crates/flm-model` lowers any `flm_common::spec::ModelSpec` (`Bailing`, `Qwen35Moe`, `Llama`, `Gemma`, `DeepSeekV3`) into a zero-allocation `ComputeDevice` execution graph while preserving identical section numbering (§2.1–§2.12) for cross-reference parity.

---

### 2.1 Provenance

`crates/flm-model/src/arch/registry/mod.rs` maps `config.json`'s `model_type` (`"bailing_moe"`, `"bailing_moe_v3_5"`, `"qwen3_5_moe"`, `"llama"`, `"gemma3"`, `"deepseek_v3"`) to a strongly-typed `ModelSpec` via `ArchAdapter::to_spec`. Unknown `model_type` strings fail loudly with `Error::UnsupportedArchitecture` (`WeightMap::resolve_namer` never falls back to `BAILING_NAMER`). See [`target_model.md` §2.1](./target_model.md) for `models/edge0-8b` lineage.

---

### 2.2 Top-level numbers

`Model` (`crates/flm-model/src/model/mod.rs`) is parameterized purely by `ModelSpec` dimensions (`hidden_size`, `num_hidden_layers`, `vocab_size`, `head_dim`, `moe.num_experts`, `moe.num_experts_per_tok`, `moe.first_k_dense_replace`). No layer or kernel may hardcode `edge0-8b`'s `2048` hidden dimension or `128` expert count (`target_model.md` §2.2); buffer sizes derive from `ModelSpec::scratch_layout()` and `ModelSpec::session_state_bytes(context_tokens)`.

---

### 2.3 The hybrid layer schedule

`Model::layers` is a heterogeneous `Vec<DecoderLayer>` dispatched by `LayerSchedule` (`target_model.md` §2.3):

- **Layer 0 (`DenseMlp` + `KdaAttention` or `GqaAttention`)**: Always resident (`DeviceWeights::dense_mlp`).
- **Layers 1..N (`MoeBlock` + `KdaAttention` or `MlaAttention`)**: Every `full_attention_interval`-th layer (`layer_idx % 4 == 3` in `edge0-8b`: layers `3, 7, 11, 15, 19, 23`) instantiates `MlaAttention` (`[B, H, T, 576]` latent KV cache); the remaining 18 layers instantiate `KdaAttention` (`[H, 128, 128]` `f32` recurrent state $S$ + 3-frame `KdaConvState`).

---

### 2.4 Attention type A — MLA (Multi-head Latent Attention)

`crates/flm-model/src/modules/mla/` lowers the latent-compressed attention equations (`target_model.md` §2.4) onto `ComputeDevice`:

1. **Down-Projection & RoPE Split**: `q_a_proj`, `kv_a_proj_with_mqa`, and `g_proj` share the post-norm activation `x_norm` and execute as a single `record_fused_lora_proj_group` batch. `q_a_layernorm` and `kv_a_layernorm` normalize the latent bottlenecks in-place before `q_b_proj` (`[3072, 512]`) and `kv_b_proj` (`[4096, 512]`).
2. **Latent KV Page Append (`MlaKvCache`)**: Only the compressed latent vector $c_t^{KV} \in \mathbb{R}^{512}$ and decoupled rotary key $k_t^R \in \mathbb{R}^{64}$ (`576 × 2 B = 1,152 B/layer/tok`, `6,912 B/tok` across 6 MLA layers) are written to `PagedKv` (`64`-token `bf16` pages = `73,728 B`).
3. **Flash-Decoding Split-K (`ID_MLA_DECODE_SPLITK` + `ID_MLA_DECODE_REDUCE`)**: When `seq_len >= MLA_SPLITK_TOKENS_PER_SPLIT` (`256`), `record_mla` partitions the sequence dimension across `(seq_len / 128) × 16` workgroups using pipelines compiled once at `KernelRegistry::new` initialization.

---

### 2.5 Attention type B — KDA (Key-Driven Linear Attention)

`crates/flm-model/src/modules/kda/` lowers the gated delta-rule recurrence (`target_model.md` §2.5):

1. **3-Frame Causal Depthwise `conv1d` (`KdaConvState`)**: Stores strictly the last `KDA_CONV_STATE_FRAMES = KDA_CONV_KERNEL_SIZE - 1 = 3` input frames (`18 × 3 × 2048 × 3 × 4 B = 1,327,104 B = 1.265 MiB`). On each decode step, `kda_conv1d.tmpl.wgsl` computes the 4-tap causal dot product over the 3 stored history frames plus the current step $t$ and rotates the 3-frame ring in-place.
2. **Workgroup-Cached Recurrent State Update (`kda.tmpl.wgsl`)**: `KdaRecurrentState` (`18 × 16 × 128 × 128 × 4 B = 18,874,368 B = 18.00 MiB`) is updated in `f32` with `decay`, `in_k`, and `in_q` cached cooperatively in `var<workgroup>` shared memory (`sh_decay`, `sh_k`, `sh_q`), eliminating $128\times$ redundant global VRAM loads per head.

---

### 2.6 The MoE block (layers 1..23) & LoRA adapters

`crates/flm-model/src/modules/moe/` lowers the sigmoid-routed SwiGLU MoE block and rank-16 LoRA adapters (`target_model.md` §2.6):

1. **Group-Limited Sigmoid Routing (`moe_router.tmpl.wgsl`)**: Evaluates `f32` router gate logits, adds `e_score_correction_bias`, selects top-4 of 8 expert groups (`ROUTING_TOPK_GROUPS = 4`), picks `top_k = 8` experts, normalizes weights, and multiplies by `routed_scaling_factor = 2.5`.
2. **Two-Tier Device Slot Resolution (`router_resolve_slots.tmpl.wgsl`)**: Translates routed `expert_ids[0..8]` through the `[23, 128]` `DeviceResidencyLut` into physical `SlotPool` indices `slot_ids[0..8]` and atomically accumulates `miss_mask`. When `miss_mask == 0`, `gather_qmv` + `swiglu_down_proj` execute on the GPU without a host fence wait.
3. **Always-Resident Shared Expert Overlap**: `shared_experts` (`gate_proj`, `up_proj`, `down_proj` + rank-16 LoRA) are permanently GPU-resident and overlap any `Class S` slot-repair I/O.

---

### 2.7 Weight inventory and byte budget

See [`target_model.md` §2.7](./target_model.md) for the complete tensor-by-tensor byte inventory (`4,311.3 MB` disk checkpoint; `518.1 MB` permanently resident non-expert + LoRA weights; `3,793.2 MB` across `23 × 128 = 2,944` streamed expert bundles of `1,327,104 B` each).

`crates/flm-model/src/loader/` maps the checkpoint via zero-copy `ByteSource` (`MmapSource` on native, `OpfsSource` on `wasm32`) and binds routed expert weights exclusively through `Arc<dyn SlotPool>` (`VulkanSlotPool` or `MultiChunkSlotPool`), never copying expert weights into host `Vec`s (`L13.1` & `L71.A`).

---

### 2.8 Why the streamed-expert design works

See [`target_model.md` §2.8](./target_model.md) for the locality and prerouter (`prerouter.7..22.weight`, `12.6 MB` total) formulation, and [`memory_budget_and_hot_path.md`](./memory_budget_and_hot_path.md) §1.2 for the unified `(ExecutionClass, DirectIoMode)` memory-budget law:

| Device class           | Available |     `slots` | Peak (8B, 4k ctx) | Verdict                                         |
| ---------------------- | --------: | ----------: | ----------------: | ----------------------------------------------- |
| **Phone, constrained** |    1.5 GB | 368 (floor) |          ~0.95 GB | Runs; IO-bound, prerouter streaming active      |
| **Phone, typical**     |      3 GB |   512–1,024 |        1.3–1.9 GB | Runs comfortably; high cache hit rate           |
| **Tablet / laptop**    |      8 GB | 1,024–2,048 |        2.1–3.4 GB | >98% hit rate, streaming mostly disappears      |
| **Workstation**        |    16 GB+ | 2,944 (all) |           ~4.5 GB | Zero SSD IO, pure memory-bound decode (Class R) |

---

### 2.9 Single-token decode FLOPs & memory movement

See [`target_model.md` §2.9](./target_model.md): single-token decode is strictly memory-bandwidth bound (`~535 MB` of device-buffer reads per token at `~1.05 GFLOPs` arithmetic intensity), which is why `flm-model` fuses norm+projection, batches LoRA down-projections, and eliminates per-layer CPU-GPU sync barriers.

---

### 2.10 Complete tensor naming map

`crates/flm-model/src/weights.rs` (`TensorNamer`) translates canonical architecture-neutral tensor roles into checkpoint-specific SafeTensors keys (`model.layers.{i}.*` for Bailing/Qwen/Llama; `prerouter.{7..22}.weight` for lookahead routing). Full regex catalog in [`target_model.md` §2.10](./target_model.md).

---

### 2.11 Known quirks of this checkpoint (must be handled, not papered over)

`crates/flm-model` enforces all six checkpoint invariants from [`target_model.md` §2.11](./target_model.md) in the type system:

1. **`tie_word_embeddings: false`** (`lm_head` bound separately from `embed_tokens`).
2. **Untransposed `[out, in]` LoRA `lora_A` / `lora_B` shapes** (`lora_down_batch` & `qmv` epilogue).
3. **`f32` `e_score_correction_bias` & `a_log` alongside `bf16` norms**.
4. **Mixed quantization (`lm_head` 6-bit vs body 4-bit, `group_size = 64`)** dispatched via `QuantBits::{Four, Six}` template specialization.
5. **Dual EOS token IDs (`156892` `<|endoftext|>`, `156895` `<|im_end|>`)** populated from `ModelSpec::eos_token_ids`.
6. **Post-layer hidden-state clamp (`ArchQuirks.hidden_clip = Some(1000.0)`)** executed via `record_clip_guard` (`clip_nan_guard_kernel`) after every decoder layer.

---

### 2.12 Normative `flm-model` Graph Recorder & Binding Invariants

1. **Algebraic Projection Completeness (`QuantProjBindings` & `ProjBindings`)**: Packed `u32` weights (`w_q`), `bf16` `scales`, and `bf16` `biases` are bound as a single indivisible value (`QuantProjBindings`), composed with optional `LoraBindings { a, b }` into `ProjBindings`. Binding `w_q` without its affine metadata or half a LoRA adapter is unrepresentable in the type system.
2. **Load-Time Pipeline Compilation (`No Per-Token Compile or Silent Fallback`)**: Every specialized kernel pipeline—including `ID_MLA_DECODE_SPLITK`, `ID_MLA_DECODE_REDUCE`, `ID_LORA_DOWN_BATCH`, and `ID_SAMPLE_REDUCE`—is compiled once at `Model` / `KernelRegistry` initialization. `record_mla` and `record_forward` never invoke `device.compile()` inside the per-token recording loop or swallow compilation errors via `Err(_) => None` (`TODO.md` `L83.A.3`).
3. **Disjoint Storage Aliasing (`ScratchRegionPool` & `BindingSlice`)**: Every `CommandRecorder::dispatch` binds distinct `ScratchRegion` views (`PerRegion`) and tiles row blocks via `row_block_cap_for_device` so no binding exceeds WebGPU's `128 MiB` `maxStorageBufferBindingSize` or violates read/write aliasing rules.
4. **Fused LoRA Epilogue Dispatch (`record_fused_lora_proj_group`)**: Projections sharing an input activation (`q/k/v/f/b/g_proj` in KDA; `q_a/kv_a/g_proj` in MLA; `gate/up_proj` in DenseMlp) batch their rank-16 `lora_A` down-projections into one `lora_down_batch` dispatch and fuse `lora_B` accumulation into the `qmv` subgroup reduction epilogue (`ENABLE_LORA_EPILOGUE`), eliminating ~600 separate LoRA dispatches and barriers per token (`TODO.md` `L83.A.3`).
5. **Two-Tier Router Slot Resolution (`DeviceResidencyLut` + `ReadbackRing<N>`)**: `record_moe_router` dispatches `router_resolve_slots` against the device-resident `[23, 128]` `DeviceResidencyLut` in both `Class R` and `Class S`, gating host repair strictly on `miss_mask != 0` rather than a static `is_layer_fully_resident` check (`TODO.md` `L83.A.4`).

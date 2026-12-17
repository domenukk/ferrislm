# `flm-model`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Model architectures, weight loaders (`SafeTensors` and `GGUF` v2/v3), neural network modules, and GPU forward graph lowering for `ferrisLM`.

## Overview

- **Multi-Architecture Registry (`arch`)**: Resolves `config.json` and GGUF metadata via `ArchRegistry` to typed `ModelSpec` and `TensorNamer` implementations across sparse `MoE` (`BailingMoeV3` / `edge0-8b`, `Qwen3`/`3.5`/`3.6` `MoE` / `edge0-35b`, `Mixtral`, `DeepSeek`, `GLM`, `Llama-4`, `MiMo`), resident dense/hybrid/recurrent models (`Llama`, `Qwen2`/`2.5`/`3`/`3.5`, `Mistral`, `Gemma`/`Gemma-4` PLE, `Phi`, `Granite`, `Cohere-2`, `MiniCPM`, `SmolLM3`, `BitNet`, `Mamba-2`, `RWKV-7`), and encoder families (`BERT` / `RoBERTa` / `ModernBERT`), failing loudly on unsupported or missing tensors.
- **`SafeTensors` & `GGUF` Loaders (`loader`)**: Validates tensor presence, shapes, and dtypes upfront via `WeightMap` across single-file and sharded `.safetensors` as well as GGUF v2/v3 checkpoints with GPU block weights and zero-copy mapped host K-quant tiles (`4x8` `Q2_K`–`Q6_K`, `IQ4_XS`, `Q4_0`, `IQ4_NL`, `Q8_0`).
- **Two-Phase GPU Weights & `packed_sb` (`model::graph_weights`)**: Uploads 100%-active spine weights into on-card VRAM first before spilling trailing `MoE` tables into GTT on small-VRAM discrete GPUs; stores `Affine4` scales/biases as single-source `bf16x2` (`QuantScaleBiasBuffers::PackedBf16x2`), defers dense MLA `kv_b` via `LazyMlaKvBDense`, and reports residency via `GraphWeights::device_bytes()`.
- **Attention, Recurrent, `MoE` & Multimodal Modules (`modules`)**: Implements `MlaAttention` (compressed latent KV cache and optional `DSA` sparse indexer), `KdaAttention` (batched WY prefill and recurrent decode), `GqaAttention` (paged `CoW` `fork_cow`, shared-KV GQA, and `KvLayout::Ring` SWA), `Mamba2SsdState`, `Rwkv7State`, `MoeBlock` (resident and `SlotPool`-streamed), `PrerouterHead` lookahead, neural MTP extraction, and persistent single-submit GPU `VisionTower` (`DeepStack` / 3D `M-RoPE`) and `AudioEncoder` backed by `DeferredCheckpointTowers`.
- **Hot-Swap Unmerged `LoRA` (`modules::lora`, `GraphWeights::upload_lora_overlay`)**: Attaches Recover-`LoRA`, per-request `LoRA`, and `aLoRA` overlays across attention (including expanded KDA/Qwen fused projections), dense/shared MLPs, and `lm_head` without modifying frozen base or streamed expert weights.

## Feature Flags

- `vulkan` _(enabled by default)_: Native Vulkan backend forwarding (`flm-ops/vulkan`, `gpu-compute/vulkan`).
- `wgpu` _(enabled by default)_: WebGPU / `wgpu` backend forwarding (`flm-ops/wgpu`, `gpu-compute/wgpu`).
- `media` _(enabled by default)_: Enables image/video/audio container decoding (`image`, `symphonia`, `flm-ops/media`, `flm-tokenizer/media`). Disable with `default-features = false` for slim CPU/text-only builds.

## Getting Started

```rust
use flm_model::constants::{HIDDEN_SIZE, NUM_EXPERTS, NUM_HIDDEN_LAYERS, VOCAB_SIZE};

// Reference Ling 3.0 8B architectural constants
assert_eq!(HIDDEN_SIZE, 1536);
assert_eq!(NUM_EXPERTS, 128);
assert_eq!(NUM_HIDDEN_LAYERS, 24);
assert_eq!(VOCAB_SIZE, 157_184);
```

Layer 4 (Model Graph). Depends on `gpu-compute`, `flm-ops`, `flm-stream`, `flm-safetensors`, `flm-quant`, `flm-cpu-kernels`, and `flm-common`.

## Contributing

- Run `just fmt` and `just lint` before submitting changes.
- Follow the engineering standards in [`AGENTS.md`](../../AGENTS.md) and [`DESIGN.md`](../../DESIGN.md).

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.

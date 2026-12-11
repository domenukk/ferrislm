# `flm-train`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Autograd tape, GPU backward kernels, `QLoRA` fine-tuning, distillation, streamed `MoE` `LOMO` updates, and causal pre-training for `ferrisLM`.

## Overview

`flm-train` enforces pre-flight memory admission via `flm_common::ResourcePlan` before allocating training buffers and drives both GPU-accelerated (`GpuLoraTrainer`) and IEEE-754 CPU reference (`TinyCpuTrainer`) training jobs, plus shared studio device/checkpoint inspection (`src/studio/`):

- **Closed `Op` enum & segmented `Tape` (`src/ops.rs`, `src/tape.rs`, `src/saved.rs`)**: Records forward operations across layer-boundary `RecomputeSegment`s backed by `TrainingRetainedArena`, skipping backward traversal below `lowest_trainable_layer`.
- **13 GPU backward & optimizer kernels (`src/backward/`, `src/trainer/gpu_lora.rs`)**: Dispatches `qmv_transposed_4bit_gpu`, `qmm_transposed_4bit_gpu`, `lora_backward_gpu`, `chunked_cross_entropy_backward_gpu`, `attention_gqa_backward_gpu`, `attention_mla_backward_gpu`, `kda_recurrent_backward_gpu`, `router_topk_backward_gpu`, `mrope_backward_gpu`, `gelu_backward_gpu`, `silu_backward_gpu`, `rmsnorm_backward_gpu`, and `adamw_step_gpu` across multi-target `QLoRA` projections.
- **Fine-tuning & streamed `MoE` `LOMO` (`src/finetune/`, `src/moe_lomo_trainer/`)**: Supports `AttentionAndRouterLora`, `SparseActiveExpertLora`, and `LayerStreamedFullParam` updates with crash-recoverable checkpoints and SHA-256 base-model provenance (`flm finetune`).
- **Trajectory post-training, distillation & causal pre-training (`src/trajectory_curator/`, `src/distil.rs`, `src/pretrain/`)**: Extracts loss-masked `SFT` and `DPO` datasets from `trajectories.redb`, runs two-phase `TeacherTopK` sparse-KL distillation (`flm distil`), and trains causal dense or micro-MoE student models (`flm pretrain`).

## Getting Started

```sh
flm finetune models/edge0-8b --dataset train.jsonl --out adapters/custom_lora
```

```rust
use flm_train::PEFT_ADAPTER_CONFIG_FILENAME;

assert_eq!(PEFT_ADAPTER_CONFIG_FILENAME, "adapter_config.json");
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.

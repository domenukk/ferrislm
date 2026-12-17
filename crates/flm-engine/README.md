# `flm-engine`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Chunked prefill, autoregressive decode, GPU runtime caching, constrained grammars, and sampling for `ferrisLM`.

## Overview

`flm-engine` connects `flm-tokenizer`, `flm-model`, `flm-stream`, and `flm-ops` into synchronous native (Vulkan / CPU) and asynchronous `wasm32` (WebGPU) generation drivers:

- **Batched & Multimodal GPU Prefill (`prefill`)**: Chunked GPU-batched GQA, KDA chunkwise WY, and absorbed/expanded MLA (`T >= 170` crossover + batched routers/DSA) prefill via `ChunkedPrefill` (`AdaptivePrefillChunkController`), plus end-to-end GPU-resident Vision/Audio multimodal prefill with 3D `M-RoPE` (`prefill_plan_with_gpu_media`).
- **Autoregressive Decode, `ModelGpuRuntimeCache` & `DecodeReplayCache` (`decode`, `state_machine`, `state`)**: Pools up to 4 `GpuDecodeState` slots, shared `GpuPrefillScratch`, and shared immutable `SharedPrerouterWeights` and `SharedResidualGateCascadeWeights` per `Model`, while `DecodeReplayCache` replays secondary Vulkan command buffers across full and `KvLayout::Ring` SWA GQA (`F32`/`Bf16`/`Fp8E4m3`/`Q4_0`), `Bf16`/`Fp8E4m3` MLA dynamic Split-K and DSA, stochastic `INDIRECT_SEED` sampling, `MultiChunkSlotPool`, and hybrid `KDA + MLA + MoE` decode.
- **Speculative Verification (`speculative`)**: Single-submission batched `M = k + 1` GPU draft verification (`SpeculativeVerifyWorkspace::verify_draft_tokens_m_plus_1`, `SpeculativeCascadeDrafter`, `PromptLookupDrafter`, `FLMNGRM1` static n-gram caches, and neural MTP drafters), plus distributed layer-range pipeline execution (`device`).
- **Session State, Constrained Sampling & Verification (`state`, `sampling`, `grammar`, `constrained`, `verify`)**: Copy-on-write forkable `SessionState` with `DeviceAnchorRing` rollback anchors and live `LoRA` overlay rebinding (`rebind_gpu_weights_if_needed`), pre-allocated `SamplingWorkspace`, pushdown `GbnfAutomaton` and JSON Schema masks (`LazyTriggerSpec`), and layer-by-layer `LayerVerifier` parity checks.

## Feature Flags

- `vulkan` _(enabled by default)_: Native Vulkan decode/prefill and secondary command-buffer replay (`flm-model/vulkan`, `flm-ops/vulkan`, `gpu-compute/vulkan`).
- `wgpu` _(enabled by default)_: WebGPU / `wgpu` compute forwarding (`flm-model/wgpu`, `flm-ops/wgpu`, `gpu-compute/wgpu`).
- `media` _(enabled by default)_: Multimodal image/video/audio decoding (`flm-model/media`, `flm-ops/media`, `flm-tokenizer/media`).

## Getting Started

```rust
use flm_engine::{sample_greedy, sample_token, SamplingParams};

let mut logits = [1.0f32, 2.5, -0.5, 4.2, 0.1];
assert_eq!(sample_greedy(&logits)?, 3);

let params = SamplingParams {
    temperature: 0.0,
    seed: Some(42),
    ..Default::default()
};
let token = sample_token(&mut logits, &[], &params)?;
assert_eq!(token, 3);
# Ok::<(), flm_common::Error>(())
```

Layer 6 (Engine). Orchestrates `flm-model`, `flm-stream`, `flm-ops`, `flm-tokenizer`, and `flm-common`.

## Contributing

- Run `just fmt` and `just lint` before submitting changes.
- Follow the engineering standards in [`AGENTS.md`](../../AGENTS.md) and [`DESIGN.md`](../../DESIGN.md).

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.

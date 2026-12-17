# `flm-ops`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

GPU compute kernels, templated WGSL shaders, typed tensor handles (`GpuTensor`), and scalar CPU reference implementations for `ferrisLM`, built on [`gpu-compute`](../gpu-compute).

## Overview

`flm-ops` defines and compiles `.tmpl.wgsl` compute pipelines (`wgsl-tmpl`) against the backend-neutral `gpu-compute` traits (`ComputeDevice`, `TypedBuffer`, `CommandRecorder`, `CommandStream`), provides `GpuTensor`, and pairs every GPU kernel with a scalar CPU reference function in the same module.

- **Backend-neutral `gpu-compute` seam**: Records dispatches against `gpu_compute::vulkan` (Vulkan 1.2+ / MoltenVK), `gpu_compute::wgpu` (native and browser `WebGPU`), and `CpuDevice`, with non-stalling kernel caches and deferred slot retirement in `graph::gpu`.
- **Dual-implementation parity (`OpMatrix`)**: All registered kernel variants ship a scalar CPU reference and are validated across shape and dtype grids in `crates/flm-ops/src/op_matrix.rs` (`flm bench ops --mode test`).
- **`CpuDevice` host oracle**: Executes recorded `KernelId` dispatches sequentially against scalar reference functions for GPU-free graph dataflow verification (never used for throughput benchmarks).
- **Build-time SPIR-V & hardware providers**: Pre-expands and embeds exact-fingerprint SPIR-V specializations at build time (`DEFAULT_EMBEDDED_SPIRV`), and provides capability-gated `CoopMatrixQmmProvider` (`SPV_KHR_cooperative_matrix`) and `MetalSimdgroupGemmProvider` (`VK_EXT_metal_objects` `simdgroup_matrix`) overrides.
- **Portable binding & workgroup limits**: Shaders stay within `<= 8` storage buffer bindings and `<= 256` workgroup invocations (`scripts/check_descriptor_count.py`, `scripts/check_workgroup_size.py`), targeting WebGPU defaults and MoltenVK argument buffer limits.

## Kernel Families

| Module / Family                                                    | Operations                                                                                                                                                                                                                                                                                                                        |
| ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `qgemm`, `gemm`, `gemv_lora`, `affine8`, `mxfp4_fp8`, `qmv_kquant` | 4-bit/8-bit affine, MXFP4/FP8, and GGUF K-quant/I-quant GEMV & tiled GEMM (`qmv_packed_lora`, `gather_qmv`, `gather_qmm_small_m`)                                                                                                                                                                                                 |
| `norm`, `elementwise`, `rope`, `mrope_positions`                   | `RMSNorm`, gated `RMSNorm`, fused residual norms, `SwiGLU` / `GeGLU`, 1D & 3D `M-RoPE`, and logit softcapping                                                                                                                                                                                                                     |
| `attention_gqa`, `mla`, `kda`, `conv`                              | Grouped-Query Attention, absorbed `MLA` (`Q4` & `DSA` top-k), `KDA` WY prefill & subgroup-coalesced recurrence, and causal `conv1d`                                                                                                                                                                                               |
| `recurrent` (`recurrent_mamba2_kda`, `recurrent_rwkv7`)            | GPU `Mamba-2` `SSD` scan and `RWKV-7` generalized delta-rule recurrence                                                                                                                                                                                                                                                           |
| `moe`, `router`, `prerouter`                                       | Multi-workgroup MoE router GEMV + group top-k selection, `SlotPool` gather/combine, and speculative prerouter heads                                                                                                                                                                                                               |
| `image_patchify`, `pixel_unshuffle`, `stft_mel`                    | Multimodal `ViT` patchification, spatial merge, and STFT Mel-spectrogram extraction                                                                                                                                                                                                                                               |
| `backward/`                                                        | 13 GPU backward and `AdamW` kernels (`qmv_transposed_4bit`, `qmm_transposed_4bit`, `lora_backward`, `chunked_cross_entropy_backward`, `attention_gqa_backward`, `attention_mla_backward`, `kda_recurrent_backward`, `router_topk_backward`, `mrope_backward`, `gelu_backward`, `silu_backward`, `rmsnorm_backward`, `adamw_step`) |

## Feature Flags

- `vulkan` _(enabled by default)_: Enables native Vulkan compute (`gpu-compute/vulkan`), `spirv`, and build-time SPIR-V shader pre-compilation.
- `wgpu` _(enabled by default)_: Enables WebGPU / `wgpu` compute (`gpu-compute/wgpu`) without compiling embedded SPIR-V when `vulkan` is disabled.
- `media` _(enabled by default)_: Enables image and video decoders (`image`, `zune-jpeg`, `png`, `gif`, `image-webp`, `y4m`, `mp4`, `matroska-demuxer`). With `default-features = false`, decoder stubs return `Error::Config`.
- `spirv`: Enables host WGSL/SPIR-V validation helpers without Vulkan runtime bindings.

## Getting Started

```rust
use flm_ops::kernels::elementwise::{silu_cpu, swiglu_cpu};

let gate = [0.0f32, 1.0, -1.0];
let up = [2.0f32, 3.0, 4.0];
let mut out = [0.0f32; 3];

swiglu_cpu(&gate, &up, &mut out);
assert!((out[0] - 0.0).abs() < 1e-5);
assert!((out[1] - (silu_cpu(1.0) * 3.0)).abs() < 1e-5);
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.

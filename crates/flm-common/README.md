# `flm-common`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Foundational domain types, `ModelSpec`, `ExecutionPlan`, `FitPlan`, `WeightScheme`, and host memory budgets for `ferrisLM`.

## Overview

`flm-common` defines shared, GPU-free domain types and pure planning math across the workspace without pulling in `gpu-compute` or driver headers:

- **Typed identifiers & tensor metadata**: `LayerIdx`, `ExpertId`, `SlotId`, `TokenId`, `HeadIdx`, `DType`, `Shape`, and `TensorDesc`.
- **`ModelSpec`, `LayerPlan` & `WeightScheme` (`spec/`, `plan/`, `policy/mod.rs`)**: Architecture-neutral model descriptions (`AttentionKind::{Gqa, Mla, Kda, Mamba2, Rwkv7}`, `MlpKind::{Dense, Moe}`), canonical `WeightScheme` quantization policy, and `ContextLedger` token accounting.
- **Load-time admission & sizing (`ExecutionPlan`, `FitPlan`, `ResourcePlan`)**: Solves execution class (`Class S`, `Class R`, `Class D`), `SlotPool` capacity, prefill chunk length, and KV/training memory budgets from measured host and device limits (`sys_mem.rs`, `cgroup v2`), failing loudly with `Error::PlanShortfall` when budgets cannot be satisfied.
- **Host threading & sampling (`parallelism/`, `sampling/`)**: Physical-core and L3/CCD `CpuTopology` detection (`host_gemv_worker_count`), persistent `CpuThreadPool` (`StaticRowPartition`, spin-then-park barrier), and 24-bit unbiased `LogitSamplerPipeline`.

## Getting Started

```rust
use flm_common::{DType, ExpertId, LayerIdx, Shape, TensorDesc};

fn main() -> Result<(), flm_common::Error> {
    let layer = LayerIdx::new(0);
    let expert = ExpertId::new(42);
    let shape = Shape::new(&[128, 2048])?;
    let desc = TensorDesc::new("expert_weight", DType::F32, shape, (0, 128 * 2048 * 4));

    assert_eq!(layer.get(), 0);
    assert_eq!(expert.get(), 42);
    assert_eq!(desc.shape.numel()?, 128 * 2048);
    Ok(())
}
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.

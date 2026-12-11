# `flm-cpu-kernels`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Runtime CPU feature detection, kernel tier selection, and multi-threaded SIMD/integer-dot kernel table for `ferrisLM`.

Higher layers (`flm-quant`, `flm-ops`, `flm-model`, `flm-engine`) invoke host CPU kernels (`RMSNorm`, `SwiGLU`, `RoPE`, `Softmax`, flash attention, and whole-tile `IntDot::run_tile` / `dot32_rows4` quantized GEMV/GEMM across `Affine4`, `Q4_0`, `Q8_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, and `IQ4_XS`) through safe function pointers in [`CpuKernelTable`], selected once at runtime via [`CpuFeatureSet`] and [`CpuKernelTier`] (`AVX2`, `AVX-VNNI`, `AVX-512 VNNI`, ARM64 `NEON`/`SDOT`/`I8MM`, and `Scalar`).

## Example

```rust
use flm_cpu_kernels::{CpuFeatureSet, CpuKernelTable, CpuKernelTier};

let features = CpuFeatureSet::detect();
let tier = features.highest_tier();
let table = CpuKernelTable::for_tier(tier);

let a = [1.0_f32, 2.0, 3.0, 4.0];
let b = [0.5_f32, 1.0, 1.5, 2.0];
let dot = (table.vec_dot_f32)(&a, &b);
assert!((dot - 15.0).abs() < 1e-5);
assert_eq!(CpuKernelTable::for_tier(CpuKernelTier::Scalar).tier, CpuKernelTier::Scalar);
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.

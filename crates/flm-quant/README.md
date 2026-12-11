# `flm-quant`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

GPU-free group-affine and `GGUF` block/super-block quantization layouts, `4x8` SIMD tile repackers, float conversions (`f32`/`bf16`/`f16`), presets, calibration pipelines, and zero-heap CPU quantized matmul routines for `ferrisLM`.

## Supported Formats & Modules

- **4-Bit & 8-Bit Group-Affine (`format`, `affine8`, `plane_split`)**: Unsigned 4-bit nibbles (`[0..15]`, packed 8 per `u32` LSB-first, default `GROUP_SIZE = 64`, `WORDS_PER_GROUP = 8`) and 8-bit affine groups with `f16`/`bf16` scale and bias (`value = q * scale + bias`), packed `bf16x2` helpers, and `PlaneSplitScheme` bitplane splitting.
- **Microscaling & Block Float (`mxfp4_fp8`)**: `MXFP4` (`E2M1` with shared `E8M0` scale per 32 elements) and block `FP8` (`E4M3`).
- **GGUF Block, K-Quant & I-Quant (`dequant`, `gguf_blocks`, `k_quants`, `iq4_nl`, `repack_gguf`)**: Host block definitions, zero-heap stack-superblock dequantization, `Q8_1`/`Q8_K` integer dot products, and `4x8` SIMD tile repackers across `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`–`Q6_K`, and `IQ1_S`–`IQ4_XS`.
- **Quantized Matmul, Conversions, Presets & Calibration (`matmul`, `q8_act`, `convert`, `presets`, `quantize`, `calibration`, `pipeline`)**: Destination-passing `qmv`, `qmm`, `gather_qmv`, `gather_qmm`, 8-lane SIMD `bf16`/`f16` <-> `f32` conversions, mixed-precision `QuantMixPreset` plans (`Q4KM`, `Q4KS`, `Q5KM`, `Q5KS`, `Q6K`, `Q80`, `Iq4Xs`, `Iq4Nl`, `Mxfp4Moe`), and streaming checkpoint quantization (`flm quantize`).

## Example

```rust
use flm_quant::{pack_nibbles, unpack_u32_nibbles, bf16_bits_to_f32, f32_to_bf16_bits};

let nibbles = [0, 1, 2, 3, 4, 5, 6, 7];
let word = pack_nibbles(nibbles);
assert_eq!(unpack_u32_nibbles(word), nibbles);

let bits = f32_to_bf16_bits(1.0);
assert_eq!(bf16_bits_to_f32(bits), 1.0);
```

## License

Licensed under either of [Apache License, Version 2.0](./LICENSE-APACHE) or [MIT license](./LICENSE-MIT) at your option.

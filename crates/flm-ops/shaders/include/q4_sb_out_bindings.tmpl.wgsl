/*! ---
name: q4_sb_out_bindings
description: "Shared group-0 bindings 2..5 (packed `bf16x2` or separate `scales`/`biases`, `out_c`, optional `proj_bias`) and `gemm_load_sb` helper for 4-bit GEMM and integer MMQ kernels (`gemm`, `mmq`)."
types:
  - Scalar = enum(f32, f16)
params:
  - PACKED_SB = bool
  - WITH_BIAS = bool
--- */

//!if PACKED_SB
@group(0) @binding(2) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_c: array<Scalar>;
//!if WITH_BIAS
@group(0) @binding(4) var<storage, read> proj_bias: array<Scalar>;
//!endif
//!else
@group(0) @binding(2) var<storage, read> scales: array<Scalar>;
@group(0) @binding(3) var<storage, read> biases: array<Scalar>;
@group(0) @binding(4) var<storage, read_write> out_c: array<Scalar>;
//!if WITH_BIAS
@group(0) @binding(5) var<storage, read> proj_bias: array<Scalar>;
//!endif
//!endif

fn gemm_load_sb(grp: u32) -> vec2<f32> {
//!if PACKED_SB
    let sb = packed_sb[grp];
    return vec2<f32>(bitcast<f32>((sb & 0xFFFFu) << 16u), bitcast<f32>(sb & 0xFFFF0000u));
//!else
    return vec2<f32>(f32(scales[grp]), f32(biases[grp]));
//!endif
}

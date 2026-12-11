/*! ---
name: swiglu_down_proj_mr16
description: "Fused (optional clamped) SwiGLU activation + quantized 4-bit down-projection decode kernel with multi-row (2 or 4 rows) 16-lane or 32-lane row clusters across 4 clusters per workgroup (L172.D.1 / L201)."
types:
  - Scalar = enum(f32, f16)
params:
  - QUANT_GROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
  - WORDS_PER_GROUP = u32
  - ROW_LANES = u32
  - CLAMP_SWIGLU = bool := false
test-matrix:
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORDS_PER_GROUP: 8, ROW_LANES: 16 }
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORDS_PER_GROUP: 8, ROW_LANES: 32 }
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORDS_PER_GROUP: 8, ROW_LANES: 16, CLAMP_SWIGLU: true }
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORDS_PER_GROUP: 8, ROW_LANES: 32, CLAMP_SWIGLU: true }
--- */

enable subgroups;

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar
//!include "./include/moe_mr16_core.tmpl.wgsl" with Scalar = Scalar, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, NIBBLES_PER_WORD = NIBBLES_PER_WORD, WORDS_PER_GROUP = WORDS_PER_GROUP, ROW_LANES = ROW_LANES, IS_SWIGLU_DOWN = true, CLAMP_SWIGLU = CLAMP_SWIGLU

@compute @workgroup_size(ROW_LANES, 4, 1)
fn swiglu_down_proj_mr16_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_width: u32,
) {
    execute_moe_mr16(lid, wid, sg_width);
}

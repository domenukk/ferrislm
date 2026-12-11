/*! ---
name: moe_affine8
description: "Coalesced multi-row subgroup-parallel 8-bit affine MoE gather GEMV and fused (optional clamped) SwiGLU down-projection kernels (8 rows/WG)."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - QUANT_GROUP_SIZE = u32
  - WORDS_PER_GROUP = u32
  - IS_SWIGLU_DOWN = bool
  - SUBGROUP = bool := false
  - SG16 = bool := false
  - CLAMP_SWIGLU = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, IS_SWIGLU_DOWN: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, IS_SWIGLU_DOWN: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, IS_SWIGLU_DOWN: true, CLAMP_SWIGLU: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, IS_SWIGLU_DOWN: false, SUBGROUP: true, SG16: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, IS_SWIGLU_DOWN: true, SUBGROUP: true, SG16: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, IS_SWIGLU_DOWN: true, SUBGROUP: true, SG16: true, CLAMP_SWIGLU: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, IS_SWIGLU_DOWN: false, SUBGROUP: true, SG16: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, IS_SWIGLU_DOWN: true, SUBGROUP: true, SG16: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 16, IS_SWIGLU_DOWN: true, SUBGROUP: true, SG16: false, CLAMP_SWIGLU: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, QUANT_GROUP_SIZE: 32, WORDS_PER_GROUP: 8, IS_SWIGLU_DOWN: false, SUBGROUP: true, SG16: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, QUANT_GROUP_SIZE: 32, WORDS_PER_GROUP: 8, IS_SWIGLU_DOWN: true, SUBGROUP: true, SG16: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, QUANT_GROUP_SIZE: 128, WORDS_PER_GROUP: 32, IS_SWIGLU_DOWN: false, SUBGROUP: true, SG16: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, QUANT_GROUP_SIZE: 128, WORDS_PER_GROUP: 32, IS_SWIGLU_DOWN: true, SUBGROUP: true, SG16: false }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/moe_affine8_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, WORDS_PER_GROUP = WORDS_PER_GROUP, IS_SWIGLU_DOWN = IS_SWIGLU_DOWN, SUBGROUP = SUBGROUP, SG16 = SG16, CLAMP_SWIGLU = CLAMP_SWIGLU

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
//!if IS_SWIGLU_DOWN
fn swiglu_down_proj_affine8_kernel(
//!else
fn gather_qmv_affine8_kernel(
//!endif
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_size) sg_size: u32,
//!endif
) {
//!if SUBGROUP
    execute_moe_affine8_sg(tid, wid, sg_size);
//!else
    execute_moe_affine8_fb(tid, wid);
//!endif
}

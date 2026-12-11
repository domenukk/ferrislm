/*! ---
name: qmv_packed_lora
description: "Multi-row (1/2/4 rows per subgroup cluster) single-token 4-bit GEMV with bf16 packed_sb and fused LoRA epilogue for sg16 (Mali) and sg32."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SG16 = bool
  - REG_CACHE = bool
  - LORA_RANK = u32
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, SG16: true, REG_CACHE: false, LORA_RANK: 16 }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SG16: false, REG_CACHE: false, LORA_RANK: 16 }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SG16: false, REG_CACHE: true, LORA_RANK: 16 }
--- */

enable subgroups;

//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar

struct QmvPackedLoraParams {
    out_features: u32,
    in_features: u32,
    lora_scale: f32,
    lora_offset: u32,
}

var<push_constant> params: QmvPackedLoraParams;

@group(0) @binding(0) var<storage, read> in_x: array<vec4<Scalar>>;
@group(0) @binding(1) var<storage, read> w_q: array<u32>;
@group(0) @binding(2) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<Scalar>;
@group(0) @binding(4) var<storage, read> lora_z: array<f32>;
@group(0) @binding(5) var<storage, read> lora_b: array<Scalar>;

//!include "./include/lora_epilogue.tmpl.wgsl" with LORA_RANK = LORA_RANK

fn qp_load_act8(v_idx: u32) -> Act8 {
    return Act8(in_x[v_idx], in_x[v_idx + 1u]);
}

//!include "./include/qmv_packed_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SG16 = SG16, REG_CACHE = REG_CACHE, LORA = true

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn qmv_packed_lora_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    execute_qmv_packed(wid, lid);
}

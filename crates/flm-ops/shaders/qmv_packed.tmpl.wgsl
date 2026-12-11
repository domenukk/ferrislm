/*! ---
name: qmv_packed
description: "Multi-row (1/2/4 rows per subgroup cluster) single-token 4-bit GEMV with bf16 packed_sb for sg16 (Mali) and sg32."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SG16 = bool
  - REG_CACHE = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, SG16: true, REG_CACHE: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SG16: false, REG_CACHE: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SG16: false, REG_CACHE: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, SG16: false, REG_CACHE: false }
  - { Scalar: f16, WORKGROUP_SIZE: 128, SG16: false, REG_CACHE: true }
--- */

enable subgroups;

//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar

struct QmvPackedParams {
    out_features: u32,
    in_features: u32,
}

var<push_constant> params: QmvPackedParams;

@group(0) @binding(0) var<storage, read> in_x: array<vec4<Scalar>>;
@group(0) @binding(1) var<storage, read> w_q: array<u32>;
@group(0) @binding(2) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<Scalar>;

fn qp_load_act8(v_idx: u32) -> Act8 {
    return Act8(in_x[v_idx], in_x[v_idx + 1u]);
}

//!include "./include/qmv_packed_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SG16 = SG16, REG_CACHE = REG_CACHE, LORA = false

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn qmv_packed_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    execute_qmv_packed(wid, lid);
}

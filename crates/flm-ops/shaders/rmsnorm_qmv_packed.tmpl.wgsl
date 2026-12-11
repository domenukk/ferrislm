/*! ---
name: rmsnorm_qmv_packed
description: "Multi-row (1/2/4 rows per subgroup cluster) fused RMSNorm + 4-bit GEMV with bf16 packed_sb for sg16 (Mali) and sg32."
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

struct RmsnormQmvPackedParams {
    out_features: u32,
    in_features: u32,
    eps: f32,
}

var<push_constant> params: RmsnormQmvPackedParams;

@group(0) @binding(0) var<storage, read> in_x: array<vec4<Scalar>>;
@group(0) @binding(1) var<storage, read> norm_weight: array<vec4<Scalar>>;
@group(0) @binding(2) var<storage, read> w_q: array<u32>;
@group(0) @binding(3) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<Scalar>;

var<workgroup> wg_rms: array<f32, 4>;
//!if SG16
var<private> priv_inv_rms: Scalar;

fn qp_load_act8(v_idx: u32) -> Act8 {
    return Act8(
        (in_x[v_idx] * priv_inv_rms) * norm_weight[v_idx],
        (in_x[v_idx + 1u] * priv_inv_rms) * norm_weight[v_idx + 1u],
    );
}
//!else
var<private> priv_inv_rms: f32;

fn qp_load_act8(v_idx: u32) -> Act8 {
    let inv = vec4<f32>(priv_inv_rms);
    return Act8(
        vec4<Scalar>((vec4<f32>(in_x[v_idx]) * inv) * vec4<f32>(norm_weight[v_idx])),
        vec4<Scalar>((vec4<f32>(in_x[v_idx + 1u]) * inv) * vec4<f32>(norm_weight[v_idx + 1u])),
    );
}
//!endif

//!include "./include/qmv_packed_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SG16 = SG16, REG_CACHE = REG_CACHE, LORA = false

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn rmsnorm_qmv_packed_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let unit_id = tid / QP_ROW_LANES;
    let lane = tid & (QP_ROW_LANES - 1u);
    let in_feat = params.in_features;
    let in_vec4 = in_feat >> 2u;
    var local_sum_sq = 0.0f;
    for (var i = tid; i < in_vec4; i += WORKGROUP_SIZE) {
        let v = vec4<f32>(in_x[i]);
        local_sum_sq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
    let unit_sum = qp_reduce_row(local_sum_sq);
    if (lane == 0u) {
        wg_rms[unit_id] = unit_sum;
    }
    workgroupBarrier();
    let total_sq = ((wg_rms[0u] + wg_rms[1u]) + wg_rms[2u]) + wg_rms[3u];
    let inv_rms_f32 = inverseSqrt(total_sq / f32(in_feat) + params.eps);
//!if SG16
    priv_inv_rms = Scalar(inv_rms_f32);
//!else
    priv_inv_rms = inv_rms_f32;
//!endif
    execute_qmv_packed(wid, lid);
}

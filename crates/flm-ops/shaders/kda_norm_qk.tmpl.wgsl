/*! ---
name: kda_norm_qk
description: "Per-head L2 normalization on Q and K for ferrisLM KDA Normalizes each head vector in-place: q = q * scale / sqrt(sum(q^2) + eps), k = k / sqrt(sum(k^2) + eps)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, SUBGROUP: true }
--- */


//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/kda_core.tmpl.wgsl" with Scalar = Scalar
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

struct KdaNormQkParams {
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    eps: f32,
    use_rms_norm: u32,
}

var<push_constant> params: KdaNormQkParams;

@group(0) @binding(0) var<storage, read_write> q_conv: array<Scalar>;
@group(0) @binding(1) var<storage, read_write> k_conv: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn kda_norm_qk_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let head = wid.x;
    if (head >= params.num_heads) {
        return;
    }

    let tid = lid.x;
    let dim = params.head_dim;
    let base_idx = head * dim;

    var q_sum_sq = 0.0f;
    var k_sum_sq = 0.0f;

    var i = tid;
    while (i < dim) {
        let q_val = f32(q_conv[base_idx + i]);
        let k_val = f32(k_conv[base_idx + i]);
        q_sum_sq += q_val * q_val;
        k_sum_sq += k_val * k_val;
        i += WORKGROUP_SIZE;
    }

//!if SUBGROUP
    let total_q = wg_reduce_sum_f32(q_sum_sq, tid, lane_id, sg_size);
    let total_k = wg_reduce_sum_f32(k_sum_sq, tid, lane_id, sg_size);
//!else
    let total_q = wg_reduce_sum_f32(q_sum_sq, tid);
    let total_k = wg_reduce_sum_f32(k_sum_sq, tid);
//!endif

    let scales = compute_kda_qk_scales(
        total_q,
        total_k,
        dim,
        params.scale,
        params.eps,
        params.use_rms_norm,
    );

    var j = tid;
    while (j < dim) {
        let idx = base_idx + j;
        q_conv[idx] = q_conv[idx] * scales.x;
        k_conv[idx] = k_conv[idx] * scales.y;
        j += WORKGROUP_SIZE;
    }
}

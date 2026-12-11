/*! ---
name: kda_prologue_fused
description: "Fused KDA prologue kernel (short_conv1d_decode on Q/K/V + per-head kda_norm_qk on Q/K + kda_gating on F/B) for single-token decode (L115.A.3)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - KERNEL_SIZE = u32
  - STATE_LEN = u32
  - SUBGROUP = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, KERNEL_SIZE: 4, STATE_LEN: 3, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, KERNEL_SIZE: 4, STATE_LEN: 3, SUBGROUP: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, KERNEL_SIZE: 4, STATE_LEN: 3, SUBGROUP: true }
--- */


//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/kda_core.tmpl.wgsl" with Scalar = Scalar
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

struct KdaPrologueFusedParams {
    num_heads: u32,
    head_dim: u32,
    scale: f32,
    eps: f32,
    lower_bound: f32,
    use_rms_norm: u32,
    use_softplus: u32,
}

var<push_constant> params: KdaPrologueFusedParams;

@group(0) @binding(0) var<storage, read_write> q_inout: array<Scalar>;
@group(0) @binding(1) var<storage, read> q_weight: array<Scalar>;
@group(0) @binding(2) var<storage, read_write> q_state: array<Scalar>;
@group(0) @binding(3) var<storage, read_write> k_inout: array<Scalar>;
@group(0) @binding(4) var<storage, read> k_weight: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> k_state: array<Scalar>;
@group(0) @binding(6) var<storage, read_write> v_inout: array<Scalar>;
@group(0) @binding(7) var<storage, read> v_weight: array<Scalar>;
@group(0) @binding(8) var<storage, read_write> v_state: array<Scalar>;
@group(0) @binding(9) var<storage, read> f_raw: array<Scalar>;
@group(0) @binding(10) var<storage, read> b_raw: array<Scalar>;
@group(0) @binding(11) var<storage, read> a_log: array<Scalar>;
@group(0) @binding(12) var<storage, read> dt_bias: array<Scalar>;
@group(0) @binding(13) var<storage, read_write> decay: array<Scalar>;
@group(0) @binding(14) var<storage, read_write> beta: array<Scalar>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn kda_prologue_fused_kernel(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_width: u32
//!endif
) {
    let head = group_id.x;
    if (head >= params.num_heads) {
        return;
    }

    let lane = local_id.x;
    let dim = params.head_dim;
    let base_idx = head * dim;

    var q_sum_sq = 0.0f;
    var k_sum_sq = 0.0f;

    for (var col = lane; col < dim; col += WORKGROUP_SIZE) {
        let c = base_idx + col;
        let s_base = c * STATE_LEN;
        let w_base = c * KERNEL_SIZE;

        let q_step = eval_short_conv1d_step(
            q_state[s_base + 0u],
            q_state[s_base + 1u],
            q_state[s_base + 2u],
            q_inout[c],
            q_weight[w_base + 0u],
            q_weight[w_base + 1u],
            q_weight[w_base + 2u],
            q_weight[w_base + 3u],
        );
        q_state[s_base + 0u] = q_step.next_s0;
        q_state[s_base + 1u] = q_step.next_s1;
        q_state[s_base + 2u] = q_step.next_s2;
        q_inout[c] = q_step.out_val;

        let k_step = eval_short_conv1d_step(
            k_state[s_base + 0u],
            k_state[s_base + 1u],
            k_state[s_base + 2u],
            k_inout[c],
            k_weight[w_base + 0u],
            k_weight[w_base + 1u],
            k_weight[w_base + 2u],
            k_weight[w_base + 3u],
        );
        k_state[s_base + 0u] = k_step.next_s0;
        k_state[s_base + 1u] = k_step.next_s1;
        k_state[s_base + 2u] = k_step.next_s2;
        k_inout[c] = k_step.out_val;

        let v_step = eval_short_conv1d_step(
            v_state[s_base + 0u],
            v_state[s_base + 1u],
            v_state[s_base + 2u],
            v_inout[c],
            v_weight[w_base + 0u],
            v_weight[w_base + 1u],
            v_weight[w_base + 2u],
            v_weight[w_base + 3u],
        );
        v_state[s_base + 0u] = v_step.next_s0;
        v_state[s_base + 1u] = v_step.next_s1;
        v_state[s_base + 2u] = v_step.next_s2;
        v_inout[c] = v_step.out_val;

        let q_f32 = f32(q_step.out_val);
        let k_f32 = f32(k_step.out_val);
        q_sum_sq += q_f32 * q_f32;
        k_sum_sq += k_f32 * k_f32;

        let proj_elems = params.num_heads * dim;
        let compact_f = ((params.use_softplus & 2u) != 0u)
            || (dim > 1u && arrayLength(&f_raw) < proj_elems);
        decay[c] = eval_kda_gate_decay(
            a_log[head],
            f_raw[select(c, head, compact_f)],
            dt_bias[c],
            params.lower_bound,
            params.use_softplus & 1u,
        );
    }

    if (lane == 0u) {
        beta[head] = sigmoid(b_raw[head]);
    }

//!if SUBGROUP
    var total_q: f32;
    var total_k: f32;
    if (sg_width == 32u && WORKGROUP_SIZE == 128u) {
        let q_sg = subgroupAdd(q_sum_sq);
        let k_sg = subgroupAdd(k_sum_sq);
        if (sg_lane == 0u) {
            let warp = lane >> 5u;
            wg_subgroup_acc_f32[warp] = q_sg;
            wg_subgroup_acc_f32[4u + warp] = k_sg;
        }
        workgroupBarrier();
        total_q = (((wg_subgroup_acc_f32[0u] + wg_subgroup_acc_f32[1u])
            + wg_subgroup_acc_f32[2u])
            + wg_subgroup_acc_f32[3u]);
        total_k = (((wg_subgroup_acc_f32[4u] + wg_subgroup_acc_f32[5u])
            + wg_subgroup_acc_f32[6u])
            + wg_subgroup_acc_f32[7u]);
    } else {
        total_q = wg_reduce_sum_f32(q_sum_sq, lane, sg_lane, sg_width);
        workgroupBarrier();
        total_k = wg_reduce_sum_f32(k_sum_sq, lane, sg_lane, sg_width);
    }
//!else
    let total_q = wg_reduce_sum_f32(q_sum_sq, lane);
    workgroupBarrier();
    let total_k = wg_reduce_sum_f32(k_sum_sq, lane);
//!endif

    let scales = compute_kda_qk_scales(
        total_q,
        total_k,
        params.head_dim,
        params.scale,
        params.eps,
        params.use_rms_norm,
    );

    for (var col = lane; col < dim; col += WORKGROUP_SIZE) {
        let idx = base_idx + col;
        q_inout[idx] = q_inout[idx] * scales.x;
        k_inout[idx] = k_inout[idx] * scales.y;
    }
}

/*! ---
name: kda_recurrent_rmsnorm_gated
description: "Fused KDA recurrent delta rule and per-head gated RMSNorm (o_norm) for single-token decode (L115.A.3)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 128, SUBGROUP: true }
  - { Scalar: f16, WORKGROUP_SIZE: 128, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 256, SUBGROUP: true }
--- */


//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!include "./include/kda_core.tmpl.wgsl" with Scalar = Scalar
//!if !(SUBGROUP && WORKGROUP_SIZE == 256)
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP
//!else
enable subgroups;
//!endif

struct KdaRecurrentRmsnormGatedParams {
    num_heads: u32,
    head_dim: u32,
    eps: f32,
    use_silu: u32,
}

var<push_constant> params: KdaRecurrentRmsnormGatedParams;

//!include "./include/kda_recurrent_bindings.tmpl.wgsl" with Scalar = Scalar
@group(0) @binding(6) var<storage, read> norm_weight: array<Scalar>;
@group(0) @binding(7) var<storage, read> in_gate: array<Scalar>;
@group(0) @binding(8) var<storage, read_write> out_y: array<Scalar>;

//!if SUBGROUP && WORKGROUP_SIZE == 256
var<workgroup> sh_proj: array<f32, 128>;
var<workgroup> sh_q_warp: array<f32, 128>;
var<workgroup> sh_decay: array<f32, 128>;
var<workgroup> sh_k: array<f32, 128>;
var<workgroup> sh_q: array<f32, 128>;

//!include "./include/kda_recurrent_256.tmpl.wgsl" with Scalar = Scalar, FROM_SHARED = false
//!else
var<workgroup> shared_decay: array<Scalar, WORKGROUP_SIZE>;
var<workgroup> shared_k: array<Scalar, WORKGROUP_SIZE>;
var<workgroup> shared_q: array<Scalar, WORKGROUP_SIZE>;
//!if SUBGROUP && WORKGROUP_SIZE == 128
var<workgroup> sh_proj: array<Scalar, 128>;
//!endif

// Coalesced 4-element vector (vec4<f32> / vec4<f16>) loads and stores for recurrent state_s and shared_k / shared_q.
fn load_state_vec4(cell: u32) -> vec4<Scalar> {
    return vec4<Scalar>(
        state_s[cell],
        state_s[cell + 1u],
        state_s[cell + 2u],
        state_s[cell + 3u],
    );
}

fn store_state_vec4(cell: u32, val: vec4<Scalar>) {
    state_s[cell] = val.x;
    state_s[cell + 1u] = val.y;
    state_s[cell + 2u] = val.z;
    state_s[cell + 3u] = val.w;
}

fn load_shared_decay_vec4(c: u32) -> vec4<Scalar> {
    return vec4<Scalar>(
        shared_decay[c],
        shared_decay[c + 1u],
        shared_decay[c + 2u],
        shared_decay[c + 3u],
    );
}

fn load_shared_k_vec4(c: u32) -> vec4<Scalar> {
    return vec4<Scalar>(
        shared_k[c],
        shared_k[c + 1u],
        shared_k[c + 2u],
        shared_k[c + 3u],
    );
}

fn load_shared_q_vec4(c: u32) -> vec4<Scalar> {
    return vec4<Scalar>(
        shared_q[c],
        shared_q[c + 1u],
        shared_q[c + 2u],
        shared_q[c + 3u],
    );
}
//!endif

@compute @workgroup_size(WORKGROUP_SIZE)
fn kda_recurrent_rmsnorm_gated_kernel(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_width: u32
//!endif
) {
    let head_idx = group_id.x;
    let active_head = head_idx < params.num_heads;
    let row_tid = local_id.x;

//!if SUBGROUP && WORKGROUP_SIZE == 256
    execute_kda_recurrent_256(
        head_idx,
        active_head,
        row_tid,
        sg_lane,
        sg_width,
        (params.use_silu & 2u) != 0u,
        params.eps,
        (params.use_silu & 1u) != 0u,
    );
//!else
    let head_dim = min(params.head_dim, WORKGROUP_SIZE);
    let row_offset = head_idx * head_dim;
    let mat_base = (row_offset + row_tid) * head_dim;

//!if SUBGROUP && WORKGROUP_SIZE == 128
    if ((sg_width == 32u || sg_width == 16u) && params.head_dim == 128u) {
        var proj_fast = Scalar(0.0);
        if (sg_width == 32u) {
            if (active_head) {
                let warp = row_tid >> 5u;
                let col = sg_lane * 4u;
                let base_col = row_offset + col;
                let d4 = vec4<Scalar>(
                    decay[base_col],
                    decay[base_col + 1u],
                    decay[base_col + 2u],
                    decay[base_col + 3u],
                );
                let k4 = vec4<Scalar>(
                    in_k[base_col],
                    in_k[base_col + 1u],
                    in_k[base_col + 2u],
                    in_k[base_col + 3u],
                );
                let q4 = vec4<Scalar>(
                    in_q[base_col],
                    in_q[base_col + 1u],
                    in_q[base_col + 2u],
                    in_q[base_col + 3u],
                );
                var beta_raw = Scalar(0.0);
                if (sg_lane < sg_width) {
                    beta_raw = beta[head_idx];
                }
                let beta_head = subgroupBroadcastFirst(beta_raw);
                for (var iter = 0u; iter < 32u; iter += 1u) {
                    let r = warp + iter * 4u;
                    let cell = (row_offset + r) * 128u + col;
                    let s_dec4 = load_state_vec4(cell) * d4;
                    let prod_k4 = s_dec4 * k4;
                    let part_v = f32(prod_k4.x) + f32(prod_k4.y) + f32(prod_k4.z) + f32(prod_k4.w);
                    let retrieved_v = Scalar(subgroupAdd(part_v));
                    var v_r = Scalar(0.0);
                    if (sg_lane == 0u) {
                        v_r = in_v[row_offset + r];
                    }
                    let err_delta = (subgroupBroadcastFirst(v_r) - retrieved_v) * beta_head;
                    let s_new4 = s_dec4 + vec4<Scalar>(err_delta) * k4;
                    store_state_vec4(cell, s_new4);
                    let prod_q4 = s_new4 * q4;
                    let part_q = f32(prod_q4.x) + f32(prod_q4.y) + f32(prod_q4.z) + f32(prod_q4.w);
                    let row_proj = Scalar(subgroupAdd(part_q));
                    if (sg_lane == 0u) {
                        sh_proj[r] = row_proj;
                    }
                }
            }
        } else if (active_head) {
            let sg_id = row_tid >> 4u;
            let col0 = sg_lane * 4u;
            let col1 = 64u + col0;
            let base0 = row_offset + col0;
            let base1 = row_offset + col1;
            let d4_0 = vec4<Scalar>(decay[base0], decay[base0 + 1u], decay[base0 + 2u], decay[base0 + 3u]);
            let d4_1 = vec4<Scalar>(decay[base1], decay[base1 + 1u], decay[base1 + 2u], decay[base1 + 3u]);
            let k4_0 = vec4<Scalar>(in_k[base0], in_k[base0 + 1u], in_k[base0 + 2u], in_k[base0 + 3u]);
            let k4_1 = vec4<Scalar>(in_k[base1], in_k[base1 + 1u], in_k[base1 + 2u], in_k[base1 + 3u]);
            let q4_0 = vec4<Scalar>(in_q[base0], in_q[base0 + 1u], in_q[base0 + 2u], in_q[base0 + 3u]);
            let q4_1 = vec4<Scalar>(in_q[base1], in_q[base1 + 1u], in_q[base1 + 2u], in_q[base1 + 3u]);
            let beta_head = subgroupBroadcastFirst(beta[head_idx]);
            for (var iter = 0u; iter < 16u; iter += 1u) {
                let r = sg_id + iter * 8u;
                let cell0 = (head_idx * 128u + r) * 128u + col0;
                let cell1 = cell0 + 64u;
                let s0 = load_state_vec4(cell0) * d4_0;
                let s1 = load_state_vec4(cell1) * d4_1;
                let pk = s0 * k4_0 + s1 * k4_1;
                let retrieved_v = Scalar(subgroupAdd(f32(pk.x) + f32(pk.y) + f32(pk.z) + f32(pk.w)));
                var v_r = Scalar(0.0);
                if (sg_lane == 0u) {
                    v_r = in_v[row_offset + r];
                }
                let err_delta = (subgroupBroadcastFirst(v_r) - retrieved_v) * beta_head;
                let s0_new = s0 + vec4<Scalar>(err_delta) * k4_0;
                let s1_new = s1 + vec4<Scalar>(err_delta) * k4_1;
                store_state_vec4(cell0, s0_new);
                store_state_vec4(cell1, s1_new);
                let pq = s0_new * q4_0 + s1_new * q4_1;
                let row_proj = Scalar(subgroupAdd(f32(pq.x) + f32(pq.y) + f32(pq.z) + f32(pq.w)));
                if (sg_lane == 0u) {
                    sh_proj[r] = row_proj;
                }
            }
        }
        workgroupBarrier();
        if (active_head) {
            proj_fast = sh_proj[row_tid];
        }
        let val_fast = select(0.0f, f32(proj_fast), active_head);
        let sum_sq_fast = wg_reduce_sum_f32(val_fast * val_fast, row_tid, sg_lane, sg_width);
        let rsqrt_fast = Scalar(inverseSqrt(sum_sq_fast / 128.0f + params.eps));
        if (active_head) {
            let out_pos = row_offset + row_tid;
            out_y[out_pos] = eval_rmsnorm_gated_elem(
                proj_fast,
                rsqrt_fast,
                norm_weight[row_tid],
                in_gate[out_pos],
                params.use_silu,
            );
        }
        return;
    }
//!endif

    if (row_tid < head_dim) {
        if (active_head) {
            shared_decay[row_tid] = decay[row_offset + row_tid];
            shared_k[row_tid] = in_k[row_offset + row_tid];
            shared_q[row_tid] = in_q[row_offset + row_tid];
        } else {
            shared_decay[row_tid] = Scalar(0.0);
            shared_k[row_tid] = Scalar(0.0);
            shared_q[row_tid] = Scalar(0.0);
        }
    }
    workgroupBarrier();

//!if SUBGROUP
    var beta_raw = Scalar(0.0);
    if (active_head && sg_lane < sg_width) {
        beta_raw = beta[head_idx];
    }
    let beta_head = subgroupBroadcastFirst(beta_raw);
//!else
    var beta_head = Scalar(0.0);
    if (active_head) {
        beta_head = beta[head_idx];
    }
//!endif

    var proj_out = Scalar(0.0);
    if (active_head && row_tid < head_dim) {
        var retrieved_v = Scalar(0.0);
        if ((head_dim & 3u) == 0u) {
            for (var c = 0u; c < head_dim; c += 4u) {
                let cell = mat_base + c;
                let s_vec4 = load_state_vec4(cell);
                let d_vec4 = load_shared_decay_vec4(c);
                let k_vec4 = load_shared_k_vec4(c);
                let prod_k4 = (s_vec4 * d_vec4) * k_vec4;
                retrieved_v = (((retrieved_v + prod_k4.x) + prod_k4.y) + prod_k4.z) + prod_k4.w;
            }
        } else {
            for (var c = 0u; c < head_dim; c += 1u) {
                retrieved_v += (state_s[mat_base + c] * shared_decay[c]) * shared_k[c];
            }
        }

        let err_delta = (in_v[row_offset + row_tid] - retrieved_v) * beta_head;

        if ((head_dim & 3u) == 0u) {
            let delta_v4 = vec4<Scalar>(err_delta);
            for (var c = 0u; c < head_dim; c += 4u) {
                let cell = mat_base + c;
                let s_vec4 = load_state_vec4(cell);
                let d_vec4 = load_shared_decay_vec4(c);
                let k_vec4 = load_shared_k_vec4(c);
                let q_vec4 = load_shared_q_vec4(c);
                let s_new4 = s_vec4 * d_vec4 + delta_v4 * k_vec4;
                store_state_vec4(cell, s_new4);
                let prod_q4 = s_new4 * q_vec4;
                proj_out = (((proj_out + prod_q4.x) + prod_q4.y) + prod_q4.z) + prod_q4.w;
            }
        } else {
            for (var c = 0u; c < head_dim; c += 1u) {
                let cell = mat_base + c;
                let next_state = state_s[cell] * shared_decay[c] + err_delta * shared_k[c];
                state_s[cell] = next_state;
                proj_out += next_state * shared_q[c];
            }
        }
    }

    let val_f32 = select(0.0f, f32(proj_out), active_head && row_tid < head_dim);
    let sq_val = val_f32 * val_f32;
//!if SUBGROUP
    let sum_sq = wg_reduce_sum_f32(sq_val, row_tid, sg_lane, sg_width);
//!else
    let sum_sq = wg_reduce_sum_f32(sq_val, row_tid);
//!endif
    let rsqrt_val = Scalar(inverseSqrt(sum_sq / f32(head_dim) + params.eps));

    if (active_head && row_tid < head_dim) {
        let out_pos = row_offset + row_tid;
        out_y[out_pos] = eval_rmsnorm_gated_elem(
            proj_out,
            rsqrt_val,
            norm_weight[row_tid],
            in_gate[out_pos],
            params.use_silu,
        );
    }
//!endif
}

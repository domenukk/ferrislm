/*! ---
name: swiglu_down_dense_inplace
description: "Fallback single-token dense SwiGLU + 4-bit down-projection in-place residual accumulate + Trap T1 clip guard with separate f32 scales and biases."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - PACKED_SB = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 128 }
  - { Scalar: f32, WORKGROUP_SIZE: 128, PACKED_SB: true }
--- */

enable subgroups;

//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar
//!include "./include/dense_down_params.tmpl.wgsl"

@group(0) @binding(0) var<storage, read> gate: array<vec4<Scalar>>;
@group(0) @binding(1) var<storage, read> up: array<vec4<Scalar>>;
@group(0) @binding(2) var<storage, read> w_q: array<u32>;
//!if PACKED_SB
@group(0) @binding(3) var<storage, read> down_packed_sb: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> fire_counter: atomic<u32>;
//!else
@group(0) @binding(3) var<storage, read> scales: array<Scalar>;
@group(0) @binding(4) var<storage, read> biases: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> out_y: array<Scalar>;
@group(0) @binding(6) var<storage, read_write> fire_counter: atomic<u32>;
//!endif

fn dense_down_load_sb(sb_idx: u32) -> vec2<f32> {
//!if PACKED_SB
    return unpack_bf16x2_f32(down_packed_sb[sb_idx]);
//!else
    return vec2<f32>(f32(scales[sb_idx]), f32(biases[sb_idx]));
//!endif
}

var<workgroup> wg_scratch: array<f32, WORKGROUP_SIZE>;

fn silu_mul4(v_idx: u32) -> vec4<Scalar> {
    let g_val = vec4<f32>(gate[v_idx]);
    let u_val = vec4<f32>(up[v_idx]);
    let prod = (g_val * (vec4<f32>(1.0f) / (vec4<f32>(1.0f) + exp(-g_val)))) * u_val;
    return vec4<Scalar>(prod);
}

fn load_act8(w_idx: u32) -> Act8 {
    let v_idx = w_idx << 1u;
    return Act8(silu_mul4(v_idx), silu_mul4(v_idx + 1u));
}

fn reduce_warp32(val_in: f32, tid: u32, sg_size: u32) -> f32 {
    var v = val_in;
    for (var offset = 16u; offset > 0u; offset >>= 1u) {
        if (offset < sg_size) {
            v += subgroupShuffleXor(v, offset);
        } else {
            wg_scratch[tid] = v;
            workgroupBarrier();
            v += wg_scratch[tid ^ offset];
            workgroupBarrier();
        }
    }
    return v;
}

fn store_accum_and_clip(row: u32, acc: f32) {
    var v = f32(out_y[row]) + acc;
    if (params.has_clip != 0u) {
        let u = bitcast<u32>(v);
        let is_nan = ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);
        if (is_nan) {
            out_y[row] = Scalar(0.0f);
            atomicAdd(&fire_counter, 1u);
            return;
        }
        let limit = params.clip_alpha;
        if (limit > 0.0f && abs(v) > limit) {
            out_y[row] = Scalar(clamp(v, -limit, limit));
            atomicAdd(&fire_counter, 1u);
            return;
        }
    }
    out_y[row] = Scalar(v);
}

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn swiglu_down_proj_dense_inplace_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let tid = lid.x;
    let warp_id = tid >> 5u;
    let lane32 = tid & 31u;
    let out_feat = params.out_features;
    let in_feat = params.in_features;

    var rows_per_warp = 2u;
    if (out_feat <= 768u) {
        rows_per_warp = 1u;
    } else if (out_feat >= 2048u && in_feat >= 2048u) {
        rows_per_warp = 4u;
    }
    let row0 = (wid.x * 4u + warp_id) * rows_per_warp;
    let valid0 = row0 < out_feat;
    let valid1 = (rows_per_warp >= 2u) && ((row0 + 1u) < out_feat);
    let valid2 = (rows_per_warp >= 4u) && ((row0 + 2u) < out_feat);
    let valid3 = (rows_per_warp >= 4u) && ((row0 + 3u) < out_feat);

    let num_groups = in_feat >> 6u;
    let u32_per_row = in_feat >> 3u;
    let active_words = num_groups << 3u;

    var acc0 = 0.0f;
    var acc1 = 0.0f;
    var acc2 = 0.0f;
    var acc3 = 0.0f;
    if (valid0) {
        let row0_u32 = row0 * u32_per_row;
        let row0_sb = row0 * num_groups;

        for (var w_idx = lane32; w_idx < active_words; w_idx += 32u) {
            let g = w_idx >> 3u;
            let act = load_act8(w_idx);
            let x_sum = f32(q4_x_sum(act));
            let sb0 = dense_down_load_sb(row0_sb + g);
            acc0 += sb0.x * f32(q4_word_q_dot(w_q[row0_u32 + w_idx], act))
                + sb0.y * x_sum;
            if (valid1) {
                let r1_u32 = row0_u32 + u32_per_row;
                let r1_sb = row0_sb + num_groups;
                let sb1 = dense_down_load_sb(r1_sb + g);
                acc1 += sb1.x * f32(q4_word_q_dot(w_q[r1_u32 + w_idx], act))
                    + sb1.y * x_sum;
            }
            if (valid2) {
                let r2_u32 = row0_u32 + u32_per_row * 2u;
                let r2_sb = row0_sb + num_groups * 2u;
                let sb2 = dense_down_load_sb(r2_sb + g);
                acc2 += sb2.x * f32(q4_word_q_dot(w_q[r2_u32 + w_idx], act))
                    + sb2.y * x_sum;
            }
            if (valid3) {
                let r3_u32 = row0_u32 + u32_per_row * 3u;
                let r3_sb = row0_sb + num_groups * 3u;
                let sb3 = dense_down_load_sb(r3_sb + g);
                acc3 += sb3.x * f32(q4_word_q_dot(w_q[r3_u32 + w_idx], act))
                    + sb3.y * x_sum;
            }
        }
    }

    if (sg_size == 32u) {
        acc0 = subgroupAdd(acc0);
        if (rows_per_warp >= 2u) {
            acc1 = subgroupAdd(acc1);
        }
        if (rows_per_warp >= 4u) {
            acc2 = subgroupAdd(acc2);
            acc3 = subgroupAdd(acc3);
        }
    } else {
        acc0 = reduce_warp32(acc0, tid, sg_size);
        if (rows_per_warp >= 2u) {
            acc1 = reduce_warp32(acc1, tid, sg_size);
        }
        if (rows_per_warp >= 4u) {
            acc2 = reduce_warp32(acc2, tid, sg_size);
            acc3 = reduce_warp32(acc3, tid, sg_size);
        }
    }

    if (lane32 == 0u) {
        if (valid0) {
            store_accum_and_clip(row0, acc0);
        }
        if (valid1) {
            store_accum_and_clip(row0 + 1u, acc1);
        }
        if (valid2) {
            store_accum_and_clip(row0 + 2u, acc2);
        }
        if (valid3) {
            store_accum_and_clip(row0 + 3u, acc3);
        }
    }
}

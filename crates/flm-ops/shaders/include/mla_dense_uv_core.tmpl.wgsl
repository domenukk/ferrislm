/*! ---
name: mla_dense_uv_core
description: "Coalesced 16-lane cluster W_UV / kv_b_proj row-block contraction helper shared by mla, mla_decode_reduce, and mla_prefill_absorbed (L180.A / Golden Rule 19). Contract: the including module declares kv_b_proj: array<Scalar>, out_attn: array<Scalar>, and fn mla_uv_load_c(k: u32) -> f32."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - KV_LORA_RANK = u32
  - SUBGROUP = bool := false
--- */

var<workgroup> sh_mla_uv_red0: array<f32, WORKGROUP_SIZE>;
var<workgroup> sh_mla_uv_red1: array<f32, WORKGROUP_SIZE>;

//!if SUBGROUP
fn mla_uv_sum16(val: f32) -> f32 {
    var s = val;
    s += subgroupShuffleXor(s, 8u);
    s += subgroupShuffleXor(s, 4u);
    s += subgroupShuffleXor(s, 2u);
    s += subgroupShuffleXor(s, 1u);
    return s;
}
//!endif

fn mla_uv_shared_reduce16(tid: u32, lane: u32, acc0: f32, acc1: f32) -> vec2<f32> {
    sh_mla_uv_red0[tid] = acc0;
    sh_mla_uv_red1[tid] = acc1;
    workgroupBarrier();
    for (var stride = 8u; stride > 0u; stride >>= 1u) {
        if (lane < stride && (tid + stride) < WORKGROUP_SIZE) {
            sh_mla_uv_red0[tid] += sh_mla_uv_red0[tid + stride];
            sh_mla_uv_red1[tid] += sh_mla_uv_red1[tid + stride];
        }
        workgroupBarrier();
    }
    let res = vec2<f32>(sh_mla_uv_red0[tid], sh_mla_uv_red1[tid]);
    workgroupBarrier();
    return res;
}

/// Coalesced 16-lane cluster `W_UV` / `kv_b_proj` lowering over `row_count` output rows:
/// `out_attn[out_base + d] = sum_{k=0..KV_LORA_RANK} kv_b_proj[(v_proj_base + d) * KV_LORA_RANK + k] * mla_uv_load_c(k)`.
fn mla_dense_lower_uv(
    tid: u32,
    v_proj_base: u32,
    out_base: u32,
    row_count: u32,
    max_rows: u32,
    valid_wg: bool,
//!if SUBGROUP
    sg_size: u32,
//!endif
) {
    if (WORKGROUP_SIZE < 16u) {
        if (valid_wg) {
            for (var d = tid; d < row_count; d = d + WORKGROUP_SIZE) {
                let v_row = (v_proj_base + d) * KV_LORA_RANK;
                var acc = 0.0f;
                for (var k = 0u; k < KV_LORA_RANK; k = k + 1u) {
                    acc = acc + f32(kv_b_proj[v_row + k]) * mla_uv_load_c(k);
                }
                out_attn[out_base + d] = Scalar(acc);
            }
        }
        return;
    }

    let num_clusters = WORKGROUP_SIZE >> 4u;
    let cluster = tid >> 4u;
    let lane = tid & 15u;
    let in_cluster = cluster < num_clusters;
    let rows_per_step = num_clusters * 2u;
    let total_steps = (max_rows + rows_per_step - 1u) / rows_per_step;

    for (var uv_step = 0u; uv_step < total_steps; uv_step = uv_step + 1u) {
        let d0 = uv_step * rows_per_step + (cluster << 1u);
        let d1 = d0 + 1u;
        var acc0 = 0.0f;
        var acc1 = 0.0f;
        if (valid_wg && in_cluster && d0 < row_count) {
            let r0 = (v_proj_base + d0) * KV_LORA_RANK;
            let has_d1 = d1 < row_count;
            let r1 = (v_proj_base + select(d0, d1, has_d1)) * KV_LORA_RANK;
            for (var k = lane; k < KV_LORA_RANK; k = k + 16u) {
                let cw = mla_uv_load_c(k);
                acc0 = acc0 + f32(kv_b_proj[r0 + k]) * cw;
                if (has_d1) {
                    acc1 = acc1 + f32(kv_b_proj[r1 + k]) * cw;
                }
            }
        }
//!if SUBGROUP
        var sum0 = 0.0f;
        var sum1 = 0.0f;
        if (sg_size >= 16u && (sg_size & 15u) == 0u) {
            sum0 = mla_uv_sum16(acc0);
            sum1 = mla_uv_sum16(acc1);
        } else {
            let red = mla_uv_shared_reduce16(tid, lane, acc0, acc1);
            sum0 = red.x;
            sum1 = red.y;
        }
//!else
        let red = mla_uv_shared_reduce16(tid, lane, acc0, acc1);
        let sum0 = red.x;
        let sum1 = red.y;
//!endif
        if (valid_wg && in_cluster && lane == 0u && d0 < row_count) {
            out_attn[out_base + d0] = Scalar(sum0);
            if (d1 < row_count) {
                out_attn[out_base + d1] = Scalar(sum1);
            }
        }
    }
}

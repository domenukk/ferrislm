/*! ---
name: mla_q4_core
description: "Coalesced 4-bit group-64 W_UK query absorption, online softmax, LSE reduction, and 16-lane cluster W_UV lowering for MLA decode."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - KV_LORA_RANK = u32
  - QK_NOPE_DIM = u32
  - V_HEAD_DIM = u32
  - SUBGROUP = bool
--- */

const MLA_Q4_WORDS_PER_ROW: u32 = KV_LORA_RANK >> 3u;
const MLA_Q4_GROUPS_PER_ROW: u32 = (KV_LORA_RANK + 63u) >> 6u;

var<workgroup> sh_mla_q4_red0: array<f32, WORKGROUP_SIZE>;
var<workgroup> sh_mla_q4_red1: array<f32, WORKGROUP_SIZE>;

//!if SUBGROUP
fn mla_q4_sum16(val: f32) -> f32 {
    var s = val;
    s += subgroupShuffleXor(s, 8u);
    s += subgroupShuffleXor(s, 4u);
    s += subgroupShuffleXor(s, 2u);
    s += subgroupShuffleXor(s, 1u);
    return s;
}
//!endif

fn mla_q4_shared_reduce16(tid: u32, lane: u32, acc0: f32, acc1: f32) -> vec2<f32> {
    sh_mla_q4_red0[tid] = acc0;
    sh_mla_q4_red1[tid] = acc1;
    workgroupBarrier();
    for (var stride = 8u; stride > 0u; stride >>= 1u) {
        if (lane < stride && (tid + stride) < WORKGROUP_SIZE) {
            sh_mla_q4_red0[tid] += sh_mla_q4_red0[tid + stride];
            sh_mla_q4_red1[tid] += sh_mla_q4_red1[tid + stride];
        }
        workgroupBarrier();
    }
    let res = vec2<f32>(sh_mla_q4_red0[tid], sh_mla_q4_red1[tid]);
    workgroupBarrier();
    return res;
}

/// Coalesced 4-bit `W_UK` absorption: `qc[0..KV_LORA_RANK] = sh_q_nope[0..QK_NOPE_DIM] @ W_UK`.
fn mla_q4_absorb_uk(tid: u32, k_proj_base: u32) {
    if (WORKGROUP_SIZE == 128u && MLA_Q4_WORDS_PER_ROW == 64u && (QK_NOPE_DIM & 1u) == 0u) {
        let w = tid & 63u;
        let half = tid >> 6u;
        let g = w >> 3u;
        var acc_lo = vec4<Scalar>(Scalar(0.0));
        var acc_hi = vec4<Scalar>(Scalar(0.0));

        for (var pair = 0u; pair < (QK_NOPE_DIM >> 1u); pair = pair + 1u) {
            let i = (pair << 1u) + half;
            let qv = f32(sh_q_nope[i]);
            let row = k_proj_base + i;
            let packed = kv_b_wq[row * MLA_Q4_WORDS_PER_ROW + w];
            let sb = kv_b_packed_sb[row * MLA_Q4_GROUPS_PER_ROW + g];
            let s = qv * bitcast<f32>(sb << 16u);
            let b = qv * bitcast<f32>(sb & 0xFFFF0000u);
            let q_lo = vec4<Scalar>(
                Scalar(packed & 0xFu),
                Scalar((packed >> 4u) & 0xFu),
                Scalar((packed >> 8u) & 0xFu),
                Scalar((packed >> 12u) & 0xFu),
            );
            let q_hi = vec4<Scalar>(
                Scalar((packed >> 16u) & 0xFu),
                Scalar((packed >> 20u) & 0xFu),
                Scalar((packed >> 24u) & 0xFu),
                Scalar((packed >> 28u) & 0xFu),
            );
            acc_lo = acc_lo + Scalar(s) * q_lo + vec4<Scalar>(Scalar(b));
            acc_hi = acc_hi + Scalar(s) * q_hi + vec4<Scalar>(Scalar(b));
        }

        let col_base = w * 8u;
        if (half == 0u) {
            qc[col_base + 0u] = acc_lo.x;
            qc[col_base + 1u] = acc_lo.y;
            qc[col_base + 2u] = acc_lo.z;
            qc[col_base + 3u] = acc_lo.w;
            qc[col_base + 4u] = acc_hi.x;
            qc[col_base + 5u] = acc_hi.y;
            qc[col_base + 6u] = acc_hi.z;
            qc[col_base + 7u] = acc_hi.w;
        }
        workgroupBarrier();
        if (half == 1u) {
            qc[col_base + 0u] = qc[col_base + 0u] + acc_lo.x;
            qc[col_base + 1u] = qc[col_base + 1u] + acc_lo.y;
            qc[col_base + 2u] = qc[col_base + 2u] + acc_lo.z;
            qc[col_base + 3u] = qc[col_base + 3u] + acc_lo.w;
            qc[col_base + 4u] = qc[col_base + 4u] + acc_hi.x;
            qc[col_base + 5u] = qc[col_base + 5u] + acc_hi.y;
            qc[col_base + 6u] = qc[col_base + 6u] + acc_hi.z;
            qc[col_base + 7u] = qc[col_base + 7u] + acc_hi.w;
        }
        workgroupBarrier();
        return;
    }

    for (var w = tid; w < MLA_Q4_WORDS_PER_ROW; w = w + WORKGROUP_SIZE) {
        let g = w >> 3u;
        var acc_lo = vec4<Scalar>(Scalar(0.0));
        var acc_hi = vec4<Scalar>(Scalar(0.0));
        for (var i = 0u; i < QK_NOPE_DIM; i = i + 1u) {
            let qv = f32(sh_q_nope[i]);
            let row = k_proj_base + i;
            let packed = kv_b_wq[row * MLA_Q4_WORDS_PER_ROW + w];
            let sb = kv_b_packed_sb[row * MLA_Q4_GROUPS_PER_ROW + g];
            let s = qv * bitcast<f32>(sb << 16u);
            let b = qv * bitcast<f32>(sb & 0xFFFF0000u);
            let q_lo = vec4<Scalar>(
                Scalar(packed & 0xFu),
                Scalar((packed >> 4u) & 0xFu),
                Scalar((packed >> 8u) & 0xFu),
                Scalar((packed >> 12u) & 0xFu),
            );
            let q_hi = vec4<Scalar>(
                Scalar((packed >> 16u) & 0xFu),
                Scalar((packed >> 20u) & 0xFu),
                Scalar((packed >> 24u) & 0xFu),
                Scalar((packed >> 28u) & 0xFu),
            );
            acc_lo = acc_lo + Scalar(s) * q_lo + vec4<Scalar>(Scalar(b));
            acc_hi = acc_hi + Scalar(s) * q_hi + vec4<Scalar>(Scalar(b));
        }
        let col_base = w * 8u;
        qc[col_base + 0u] = acc_lo.x;
        qc[col_base + 1u] = acc_lo.y;
        qc[col_base + 2u] = acc_lo.z;
        qc[col_base + 3u] = acc_lo.w;
        qc[col_base + 4u] = acc_hi.x;
        qc[col_base + 5u] = acc_hi.y;
        qc[col_base + 6u] = acc_hi.z;
        qc[col_base + 7u] = acc_hi.w;
    }
    workgroupBarrier();
}

fn mla_load_c_act8(word_idx: u32) -> Act8 {
    let base = word_idx * 8u;
    return Act8(
        vec4<Scalar>(
            c_weighted[base + 0u],
            c_weighted[base + 1u],
            c_weighted[base + 2u],
            c_weighted[base + 3u],
        ),
        vec4<Scalar>(
            c_weighted[base + 4u],
            c_weighted[base + 5u],
            c_weighted[base + 6u],
            c_weighted[base + 7u],
        ),
    );
}

fn mla_q4_row_word(row: u32, w: u32, c_act: Act8, c_sum: Scalar) -> f32 {
    let packed = kv_b_wq[row * MLA_Q4_WORDS_PER_ROW + w];
    let sb = kv_b_packed_sb[row * MLA_Q4_GROUPS_PER_ROW + (w >> 3u)];
    let scale = bitcast<f32>(sb << 16u);
    let bias = bitcast<f32>(sb & 0xFFFF0000u);
    return scale * f32(q4_word_q_dot(packed, c_act)) + bias * f32(c_sum);
}

/// Coalesced 16-lane cluster `W_UV` lowering: `out_attn[out_base + 0..V_HEAD_DIM] = W_UV @ c_weighted`.
fn mla_q4_lower_uv(
    tid: u32,
    v_proj_base: u32,
    out_base: u32,
    valid_head: bool,
//!if SUBGROUP
    sg_size: u32,
//!endif
) {
    if (WORKGROUP_SIZE < 16u) {
        if (valid_head) {
            for (var d = tid; d < V_HEAD_DIM; d = d + WORKGROUP_SIZE) {
                var acc = 0.0f;
                let row = v_proj_base + d;
                for (var w = 0u; w < MLA_Q4_WORDS_PER_ROW; w = w + 1u) {
                    let c_act = mla_load_c_act8(w);
                    acc = acc + mla_q4_row_word(row, w, c_act, q4_x_sum(c_act));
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
    let total_steps = (V_HEAD_DIM + rows_per_step - 1u) / rows_per_step;

    for (var uv_step = 0u; uv_step < total_steps; uv_step = uv_step + 1u) {
        let d0 = uv_step * rows_per_step + (cluster << 1u);
        let d1 = d0 + 1u;
        var acc0 = 0.0f;
        var acc1 = 0.0f;
        if (valid_head && in_cluster && d0 < V_HEAD_DIM) {
            let r0 = v_proj_base + d0;
            let has_d1 = d1 < V_HEAD_DIM;
            let r1 = v_proj_base + select(d0, d1, has_d1);
            for (var w = lane; w < MLA_Q4_WORDS_PER_ROW; w = w + 16u) {
                let c_act = mla_load_c_act8(w);
                let cs = q4_x_sum(c_act);
                acc0 = acc0 + mla_q4_row_word(r0, w, c_act, cs);
                if (has_d1) {
                    acc1 = acc1 + mla_q4_row_word(r1, w, c_act, cs);
                }
            }
        }
//!if SUBGROUP
        var sum0 = 0.0f;
        var sum1 = 0.0f;
        if (sg_size >= 16u && (sg_size & 15u) == 0u) {
            sum0 = mla_q4_sum16(acc0);
            sum1 = mla_q4_sum16(acc1);
        } else {
            let red = mla_q4_shared_reduce16(tid, lane, acc0, acc1);
            sum0 = red.x;
            sum1 = red.y;
        }
//!else
        let red = mla_q4_shared_reduce16(tid, lane, acc0, acc1);
        let sum0 = red.x;
        let sum1 = red.y;
//!endif
        if (valid_head && in_cluster && lane == 0u && d0 < V_HEAD_DIM) {
            out_attn[out_base + d0] = Scalar(sum0);
            if (d1 < V_HEAD_DIM) {
                out_attn[out_base + d1] = Scalar(sum1);
            }
        }
    }
}

fn mla_store_c_weighted4(col4: u32, val: vec4<Scalar>) {
    if (col4 + 3u < KV_LORA_RANK) {
        c_weighted[col4 + 0u] = val.x;
        c_weighted[col4 + 1u] = val.y;
        c_weighted[col4 + 2u] = val.z;
        c_weighted[col4 + 3u] = val.w;
    }
}

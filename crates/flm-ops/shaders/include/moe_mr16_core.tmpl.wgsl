/*! ---
name: moe_mr16_core
description: "Shared multi-row (2 or 4 rows/cluster) contraction core for gather_qmv_mr16 and swiglu_down_proj_mr16 across 16-lane (SG16) and vectorized 32-lane (SG32) row clusters (L172.D.1 / L195.A / Golden Rule 19)."
types:
  - Scalar = enum(f32, f16)
params:
  - QUANT_GROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
  - WORDS_PER_GROUP = u32
  - ROW_LANES = u32
  - IS_SWIGLU_DOWN = bool
  - CLAMP_SWIGLU = bool := false
--- */

//!if IS_SWIGLU_DOWN && CLAMP_SWIGLU
//!include "./swiglu_clamp.tmpl.wgsl"
//!endif

struct MoeMr16Params {
    out_features: u32,
    in_features: u32,
//!if !IS_SWIGLU_DOWN
    top_k: u32,
//!endif
    num_experts: u32,
    slot_stride_words: u32,
    proj_w_offset_words: u32,
    proj_s_offset_bytes: u32,
    proj_b_offset_bytes: u32,
    window_base_slot: u32,
    window_slot_count: u32,
    overflow_slot_idx: u32,
//!if IS_SWIGLU_DOWN
    swiglu_limit: f32,
    reserved_align: u32,
//!endif
}

var<push_constant> params: MoeMr16Params;

//!if IS_SWIGLU_DOWN
@group(0) @binding(0) var<storage, read> gate: array<Scalar>;
@group(0) @binding(1) var<storage, read> up: array<Scalar>;
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> w_q: array<u32>;
@group(0) @binding(4) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_y: array<Scalar>;
//!else
@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(2) var<storage, read> w_q: array<u32>;
@group(0) @binding(3) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<Scalar>;
//!endif

//!include "./slot_addressing.tmpl.wgsl" with Scalar = Scalar
//!include "./moe_window_guard.tmpl.wgsl" with Scalar = Scalar, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, NIBBLES_PER_WORD = NIBBLES_PER_WORD

const MR_CLUSTERS_PER_WG: u32 = 4u;

//!if IS_SWIGLU_DOWN
fn mr_load_act8(in_col_offset: u32, w_idx: u32) -> Act8 {
    let base_col = in_col_offset + w_idx * NIBBLES_PER_WORD;
//!if CLAMP_SWIGLU
    let lim = params.swiglu_limit;
    return Act8(
        vec4<Scalar>(
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col]), f32(up[base_col]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 1u]), f32(up[base_col + 1u]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 2u]), f32(up[base_col + 2u]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 3u]), f32(up[base_col + 3u]), lim)),
        ),
        vec4<Scalar>(
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 4u]), f32(up[base_col + 4u]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 5u]), f32(up[base_col + 5u]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 6u]), f32(up[base_col + 6u]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 7u]), f32(up[base_col + 7u]), lim)),
        ),
    );
//!else
    return Act8(
        vec4<Scalar>(
            silu(gate[base_col]) * up[base_col],
            silu(gate[base_col + 1u]) * up[base_col + 1u],
            silu(gate[base_col + 2u]) * up[base_col + 2u],
            silu(gate[base_col + 3u]) * up[base_col + 3u],
        ),
        vec4<Scalar>(
            silu(gate[base_col + 4u]) * up[base_col + 4u],
            silu(gate[base_col + 5u]) * up[base_col + 5u],
            silu(gate[base_col + 6u]) * up[base_col + 6u],
            silu(gate[base_col + 7u]) * up[base_col + 7u],
        ),
    );
//!endif
}
//!else
fn mr_load_act8(_in_col_offset: u32, w_idx: u32) -> Act8 {
    return q4_load_x8(w_idx * NIBBLES_PER_WORD);
}
//!endif

//!if ROW_LANES == 16
fn mr_cluster_sum(v: f32, _sg_width: u32) -> f32 {
    var s = v;
    s += subgroupShuffleXor(s, 8u);
    s += subgroupShuffleXor(s, 4u);
    s += subgroupShuffleXor(s, 2u);
    s += subgroupShuffleXor(s, 1u);
    return s;
}
//!else
fn mr_cluster_sum(v: f32, _sg_width: u32) -> f32 {
    // 32-lane butterfly keeps each 32-lane row cluster isolated on both Wave32 and Wave64.
    var s = v;
    s += subgroupShuffleXor(s, 16u);
    s += subgroupShuffleXor(s, 8u);
    s += subgroupShuffleXor(s, 4u);
    s += subgroupShuffleXor(s, 2u);
    s += subgroupShuffleXor(s, 1u);
    return s;
}
//!endif

fn mr_group_sb(guard: MoeWindowGuard, row0_sb: u32, dr: u32, g: u32) -> vec2<f32> {
    let grp_idx = dr * guard.num_groups + g;
    if (guard.is_slot_pool) {
        let s = f32(slot_bf16(guard.offsets.slot_base_word, guard.offsets.local_s_byte + grp_idx * 2u));
        let b = f32(slot_bf16(guard.offsets.slot_base_word, guard.offsets.local_b_byte + grp_idx * 2u));
        return vec2<f32>(s, b);
    }
    return unpack_bf16x2_f32(packed_sb[row0_sb + grp_idx]);
}

fn mr_row_term(
    guard: MoeWindowGuard,
    row0_u32: u32,
    row0_sb: u32,
    dr: u32,
    w_idx: u32,
    g: u32,
    act: Act8,
    x_sum: Scalar,
) -> f32 {
    let packed = w_q[row0_u32 + dr * guard.u32_per_row + w_idx];
    let q = f32(q4_word_q_dot(packed, act));
    let sb = mr_group_sb(guard, row0_sb, dr, g);
    return sb.x * q + sb.y * f32(x_sum);
}

fn mr_load_w2(base: u32) -> vec2<u32> {
    return vec2<u32>(w_q[base], w_q[base + 1u]);
}

fn mr_dot_w2(w2: vec2<u32>, a0: Act8, a1: Act8) -> f32 {
    return f32(q4_word_q_dot(w2.x, a0)) + f32(q4_word_q_dot(w2.y, a1));
}

fn mr_load_w4(base: u32) -> vec4<u32> {
    return vec4<u32>(
        w_q[base],
        w_q[base + 1u],
        w_q[base + 2u],
        w_q[base + 3u],
    );
}

fn mr_dot_w4(w4: vec4<u32>, a0: Act8, a1: Act8, a2: Act8, a3: Act8) -> f32 {
    return (f32(q4_word_q_dot(w4.x, a0)) + f32(q4_word_q_dot(w4.y, a1)))
        + (f32(q4_word_q_dot(w4.z, a2)) + f32(q4_word_q_dot(w4.w, a3)));
}

fn mr_store_dr(guard0: MoeWindowGuard, k_idx: u32, out_feat: u32, row0: u32, dr: u32, valid_dr: bool, val: f32) {
    if (valid_dr) {
        var g = guard0;
        g.valid_row = true;
        store_moe_row_output(g, k_idx * out_feat + row0 + dr, Scalar(val));
    }
}

fn execute_moe_mr16(lid: vec3<u32>, wid: vec3<u32>, sg_width: u32) {
    let lane = lid.x;
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let rows_per_cluster = select(2u, 4u, out_feat >= 512u);
    let cluster_idx = wid.x * MR_CLUSTERS_PER_WG + lid.y;
    let row0 = cluster_idx * rows_per_cluster;
    let k_idx = wid.y;
//!if IS_SWIGLU_DOWN
    let valid_k = true;
//!else
    let valid_k = k_idx < (params.top_k & 0xFFu);
//!endif
    let valid0 = (row0 < out_feat) && valid_k;
    let valid1 = (row0 + 1u < out_feat) && valid_k;
    let valid2 = (rows_per_cluster == 4u) && (row0 + 2u < out_feat) && valid_k;
    let valid3 = (rows_per_cluster == 4u) && (row0 + 3u < out_feat) && valid_k;

    let guard = evaluate_moe_window(row0, k_idx, valid0);
    let in_col_offset = k_idx * guard.in_feat;
    let active_u32_per_row = guard.num_groups * WORDS_PER_GROUP;
    let row0_u32 = select(
        guard.moe_base_u32 + row0 * guard.u32_per_row,
        guard.offsets.base_u32,
        guard.is_slot_pool,
    );
    let row0_sb = guard.moe_base_sb + row0 * guard.num_groups;

    var acc0 = 0.0f;
    var acc1 = 0.0f;
    var acc2 = 0.0f;
    var acc3 = 0.0f;

//!if ROW_LANES == 16
    // ARM Mali Valhall (SG16, < 32 regs): keep strictly ONE Act8 live at a time.
    for (var w_idx = lane; w_idx < active_u32_per_row; w_idx += ROW_LANES) {
        let g = w_idx / WORDS_PER_GROUP;
        let act = mr_load_act8(in_col_offset, w_idx);
        let x_sum = q4_x_sum(act);
        acc0 += mr_row_term(guard, row0_u32, row0_sb, 0u, w_idx, g, act, x_sum);
        if (valid1) {
            acc1 += mr_row_term(guard, row0_u32, row0_sb, 1u, w_idx, g, act, x_sum);
        }
        if (valid2) {
            acc2 += mr_row_term(guard, row0_u32, row0_sb, 2u, w_idx, g, act, x_sum);
        }
        if (valid3) {
            acc3 += mr_row_term(guard, row0_u32, row0_sb, 3u, w_idx, g, act, x_sum);
        }
    }
//!else
//!if WORDS_PER_GROUP == 8
    let row_stride = guard.u32_per_row;
    let total_v4 = guard.num_groups << 1u;
    let total_v2 = guard.num_groups << 2u;
    if (guard.num_groups >= ROW_LANES && (guard.num_groups & (ROW_LANES - 1u)) == 0u) {
        // Full 8-word (gs = 64) group per lane: hoist slot_bf16 / packed_sb once across two vec4<u32> loads.
        for (var g = lane; g < guard.num_groups; g += ROW_LANES) {
            let sb0 = mr_group_sb(guard, row0_sb, 0u, g);
            var sb1 = vec2<f32>(0.0f, 0.0f);
            if (valid1) {
                sb1 = mr_group_sb(guard, row0_sb, 1u, g);
            }
            var sb2 = vec2<f32>(0.0f, 0.0f);
            if (valid2) {
                sb2 = mr_group_sb(guard, row0_sb, 2u, g);
            }
            var sb3 = vec2<f32>(0.0f, 0.0f);
            if (valid3) {
                sb3 = mr_group_sb(guard, row0_sb, 3u, g);
            }

            let w_lo = g << 3u;
            let a0 = mr_load_act8(in_col_offset, w_lo);
            let a1 = mr_load_act8(in_col_offset, w_lo + 1u);
            let a2 = mr_load_act8(in_col_offset, w_lo + 2u);
            let a3 = mr_load_act8(in_col_offset, w_lo + 3u);
            let x_lo = (f32(q4_x_sum(a0)) + f32(q4_x_sum(a1)))
                + (f32(q4_x_sum(a2)) + f32(q4_x_sum(a3)));
            var q0 = mr_dot_w4(mr_load_w4(row0_u32 + w_lo), a0, a1, a2, a3);
            var q1 = 0.0f;
            var q2 = 0.0f;
            var q3 = 0.0f;
            if (valid1) {
                q1 = mr_dot_w4(mr_load_w4(row0_u32 + row_stride + w_lo), a0, a1, a2, a3);
            }
            if (valid2) {
                q2 = mr_dot_w4(mr_load_w4(row0_u32 + 2u * row_stride + w_lo), a0, a1, a2, a3);
            }
            if (valid3) {
                q3 = mr_dot_w4(mr_load_w4(row0_u32 + 3u * row_stride + w_lo), a0, a1, a2, a3);
            }

            let w_hi = w_lo + 4u;
            let a4 = mr_load_act8(in_col_offset, w_hi);
            let a5 = mr_load_act8(in_col_offset, w_hi + 1u);
            let a6 = mr_load_act8(in_col_offset, w_hi + 2u);
            let a7 = mr_load_act8(in_col_offset, w_hi + 3u);
            let x_hi = (f32(q4_x_sum(a4)) + f32(q4_x_sum(a5)))
                + (f32(q4_x_sum(a6)) + f32(q4_x_sum(a7)));
            let x_sum8 = x_lo + x_hi;
            q0 += mr_dot_w4(mr_load_w4(row0_u32 + w_hi), a4, a5, a6, a7);
            acc0 += sb0.x * q0 + sb0.y * x_sum8;
            if (valid1) {
                q1 += mr_dot_w4(mr_load_w4(row0_u32 + row_stride + w_hi), a4, a5, a6, a7);
                acc1 += sb1.x * q1 + sb1.y * x_sum8;
            }
            if (valid2) {
                q2 += mr_dot_w4(mr_load_w4(row0_u32 + 2u * row_stride + w_hi), a4, a5, a6, a7);
                acc2 += sb2.x * q2 + sb2.y * x_sum8;
            }
            if (valid3) {
                q3 += mr_dot_w4(mr_load_w4(row0_u32 + 3u * row_stride + w_hi), a4, a5, a6, a7);
                acc3 += sb3.x * q3 + sb3.y * x_sum8;
            }
        }
    } else if (total_v4 >= ROW_LANES && (total_v4 & (ROW_LANES - 1u)) == 0u) {
        // Half-group 128-bit vec4<u32> per lane (4x hoisted scale/bias, 100% 32-lane occupancy).
        for (var v4_idx = lane; v4_idx < total_v4; v4_idx += ROW_LANES) {
            let g = v4_idx >> 1u;
            let w_base = v4_idx << 2u;
            let a0 = mr_load_act8(in_col_offset, w_base);
            let a1 = mr_load_act8(in_col_offset, w_base + 1u);
            let a2 = mr_load_act8(in_col_offset, w_base + 2u);
            let a3 = mr_load_act8(in_col_offset, w_base + 3u);
            let x_sum4 = (f32(q4_x_sum(a0)) + f32(q4_x_sum(a1)))
                + (f32(q4_x_sum(a2)) + f32(q4_x_sum(a3)));
            let sb0 = mr_group_sb(guard, row0_sb, 0u, g);
            acc0 += sb0.x * mr_dot_w4(mr_load_w4(row0_u32 + w_base), a0, a1, a2, a3) + sb0.y * x_sum4;
            if (valid1) {
                let sb1 = mr_group_sb(guard, row0_sb, 1u, g);
                acc1 += sb1.x * mr_dot_w4(mr_load_w4(row0_u32 + row_stride + w_base), a0, a1, a2, a3) + sb1.y * x_sum4;
            }
            if (valid2) {
                let sb2 = mr_group_sb(guard, row0_sb, 2u, g);
                acc2 += sb2.x * mr_dot_w4(mr_load_w4(row0_u32 + 2u * row_stride + w_base), a0, a1, a2, a3) + sb2.y * x_sum4;
            }
            if (valid3) {
                let sb3 = mr_group_sb(guard, row0_sb, 3u, g);
                acc3 += sb3.x * mr_dot_w4(mr_load_w4(row0_u32 + 3u * row_stride + w_base), a0, a1, a2, a3) + sb3.y * x_sum4;
            }
        }
    } else {
        // Quarter-group 64-bit vec2<u32> per lane (e.g. in_feat = 1536 -> 96 = 3 * 32 lanes active,
        // 2x hoisted scale/bias, only 2 Act8s live in VGPRs).
        for (var v2_idx = lane; v2_idx < total_v2; v2_idx += ROW_LANES) {
            let g = v2_idx >> 2u;
            let w_base = v2_idx << 1u;
            let a0 = mr_load_act8(in_col_offset, w_base);
            let a1 = mr_load_act8(in_col_offset, w_base + 1u);
            let x_sum2 = f32(q4_x_sum(a0)) + f32(q4_x_sum(a1));
            let sb0 = mr_group_sb(guard, row0_sb, 0u, g);
            acc0 += sb0.x * mr_dot_w2(mr_load_w2(row0_u32 + w_base), a0, a1) + sb0.y * x_sum2;
            if (valid1) {
                let sb1 = mr_group_sb(guard, row0_sb, 1u, g);
                acc1 += sb1.x * mr_dot_w2(mr_load_w2(row0_u32 + row_stride + w_base), a0, a1) + sb1.y * x_sum2;
            }
            if (valid2) {
                let sb2 = mr_group_sb(guard, row0_sb, 2u, g);
                acc2 += sb2.x * mr_dot_w2(mr_load_w2(row0_u32 + 2u * row_stride + w_base), a0, a1) + sb2.y * x_sum2;
            }
            if (valid3) {
                let sb3 = mr_group_sb(guard, row0_sb, 3u, g);
                acc3 += sb3.x * mr_dot_w2(mr_load_w2(row0_u32 + 3u * row_stride + w_base), a0, a1) + sb3.y * x_sum2;
            }
        }
    }
//!else
    for (var w_idx = lane; w_idx < active_u32_per_row; w_idx += ROW_LANES) {
        let g = w_idx / WORDS_PER_GROUP;
        let act = mr_load_act8(in_col_offset, w_idx);
        let x_sum = q4_x_sum(act);
        acc0 += mr_row_term(guard, row0_u32, row0_sb, 0u, w_idx, g, act, x_sum);
        if (valid1) {
            acc1 += mr_row_term(guard, row0_u32, row0_sb, 1u, w_idx, g, act, x_sum);
        }
        if (valid2) {
            acc2 += mr_row_term(guard, row0_u32, row0_sb, 2u, w_idx, g, act, x_sum);
        }
        if (valid3) {
            acc3 += mr_row_term(guard, row0_u32, row0_sb, 3u, w_idx, g, act, x_sum);
        }
    }
//!endif
//!endif

    let sum0 = mr_cluster_sum(acc0, sg_width);
    let sum1 = mr_cluster_sum(acc1, sg_width);
    let sum2 = mr_cluster_sum(acc2, sg_width);
    let sum3 = mr_cluster_sum(acc3, sg_width);
    if (lane == 0u) {
        mr_store_dr(guard, k_idx, out_feat, row0, 0u, valid0, sum0);
        mr_store_dr(guard, k_idx, out_feat, row0, 1u, valid1, sum1);
        mr_store_dr(guard, k_idx, out_feat, row0, 2u, valid2, sum2);
        mr_store_dr(guard, k_idx, out_feat, row0, 3u, valid3, sum3);
    }
}

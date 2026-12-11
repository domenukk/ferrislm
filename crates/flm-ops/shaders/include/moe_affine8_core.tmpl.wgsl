/*! ---
name: moe_affine8_core
description: "Coalesced multi-row subgroup-parallel 8-bit affine MoE gather GEMV and fused (optional clamped) SwiGLU down-projection (8 rows/WG across SG16, SG32/SG64, and shared-memory fallback)."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - QUANT_GROUP_SIZE = u32
  - WORDS_PER_GROUP = u32
  - IS_SWIGLU_DOWN = bool
  - SUBGROUP = bool := false
  - SG16 = bool := false
  - CLAMP_SWIGLU = bool := false
--- */

//!include "./common.tmpl.wgsl" with Scalar = Scalar
//!include "./moe_slot_resolve.tmpl.wgsl" with SUBGROUP = SUBGROUP, SG16 = SG16
//!if IS_SWIGLU_DOWN && CLAMP_SWIGLU
//!include "./swiglu_clamp.tmpl.wgsl"
//!endif

//!if IS_SWIGLU_DOWN
struct SwigluDownProjParams {
    out_features: u32,
    in_features: u32,
    num_experts: u32,
    slot_stride_words: u32,
    proj_w_offset_words: u32,
    proj_s_offset_bytes: u32,
    proj_b_offset_bytes: u32,
    window_base_slot: u32,
    window_slot_count: u32,
    overflow_slot_idx: u32,
    swiglu_limit: f32,
    reserved_align: u32,
}

var<push_constant> params: SwigluDownProjParams;

@group(0) @binding(0) var<storage, read> gate: array<Scalar>;
@group(0) @binding(1) var<storage, read> up: array<Scalar>;
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> w_q: array<u32>;
@group(0) @binding(4) var<storage, read> scales: array<Scalar>;
@group(0) @binding(5) var<storage, read> biases: array<Scalar>;
@group(0) @binding(6) var<storage, read_write> out_y: array<Scalar>;
//!else
struct GatherQmvParams {
    out_features: u32,
    in_features: u32,
    top_k: u32,
    num_experts: u32,
    slot_stride_words: u32,
    proj_w_offset_words: u32,
    proj_s_offset_bytes: u32,
    proj_b_offset_bytes: u32,
    window_base_slot: u32,
    window_slot_count: u32,
    overflow_slot_idx: u32,
}

var<push_constant> params: GatherQmvParams;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(2) var<storage, read> w_q: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<Scalar>;
@group(0) @binding(4) var<storage, read> biases: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> out_y: array<Scalar>;
//!endif

const MA8_ROWS_PER_WG: u32 = 8u;

//!if !SUBGROUP
const MA8_FB_LANES: u32 = 16u;
var<workgroup> ma8_sh_acc: array<f32, WORKGROUP_SIZE>;
//!endif

fn resolve_affine8_moe_expert(k_idx: u32) -> ResolvedMoeSlot {
    let idx_len = arrayLength(&expert_indices);
    let exp_idx = select(0u, expert_indices[k_idx], k_idx < idx_len);
    let first_exp = select(0u, expert_indices[0u], idx_len > 0u);
    return resolve_moe_slot_bounds(
        exp_idx,
        first_exp,
        k_idx,
        params.num_experts,
        params.slot_stride_words,
        params.window_base_slot,
        params.window_slot_count,
        params.overflow_slot_idx,
    );
}

fn ma8_unpack_u8x4(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 0xFFu),
        f32((packed >> 8u) & 0xFFu),
        f32((packed >> 16u) & 0xFFu),
        f32((packed >> 24u) & 0xFFu),
    );
}

fn ma8_load_act4(act_base: u32, w_idx: u32) -> vec4<f32> {
    let col0 = act_base + (w_idx << 2u);
//!if IS_SWIGLU_DOWN
//!if CLAMP_SWIGLU
    let lim = params.swiglu_limit;
    return vec4<f32>(
        clamped_swiglu_eval_f32(f32(gate[col0]), f32(up[col0]), lim),
        clamped_swiglu_eval_f32(f32(gate[col0 + 1u]), f32(up[col0 + 1u]), lim),
        clamped_swiglu_eval_f32(f32(gate[col0 + 2u]), f32(up[col0 + 2u]), lim),
        clamped_swiglu_eval_f32(f32(gate[col0 + 3u]), f32(up[col0 + 3u]), lim),
    );
//!else
    return vec4<f32>(
        f32(silu(gate[col0]) * up[col0]),
        f32(silu(gate[col0 + 1u]) * up[col0 + 1u]),
        f32(silu(gate[col0 + 2u]) * up[col0 + 2u]),
        f32(silu(gate[col0 + 3u]) * up[col0 + 3u]),
    );
//!endif
//!else
    let _unused = act_base;
    return vec4<f32>(
        f32(in_x[col0]),
        f32(in_x[col0 + 1u]),
        f32(in_x[col0 + 2u]),
        f32(in_x[col0 + 3u]),
    );
//!endif
}

fn ma8_row_word(row_u32: u32, row_sb: u32, w_idx: u32, g: u32, x4: vec4<f32>, x_sum: f32) -> f32 {
    let q_dot = dot(ma8_unpack_u8x4(w_q[row_u32 + w_idx]), x4);
    return fma(f32(scales[row_sb + g]), q_dot, f32(biases[row_sb + g]) * x_sum);
}

fn ma8_store_row(
    out_idx: u32,
    valid_row: bool,
    resolved: ResolvedMoeSlot,
    accumulate: bool,
    val: f32,
) {
    if (!valid_row || out_idx >= arrayLength(&out_y)) {
        return;
    }
    if (resolved.in_bound_range) {
        if (accumulate) {
            out_y[out_idx] = Scalar(f32(out_y[out_idx]) + val);
        } else {
            out_y[out_idx] = Scalar(val);
        }
    } else if (!accumulate && resolved.should_zero) {
        out_y[out_idx] = Scalar(0.0);
    }
}

//!if SUBGROUP
const MA8_ROW_LANES: u32 = WORKGROUP_SIZE >> 2u;

fn execute_moe_affine8_sg(tid: u32, wid: vec3<u32>, sg_size: u32) {
    let k_idx = wid.y;
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let accumulate = (params.out_features & 0x80000000u) != 0u;
//!if IS_SWIGLU_DOWN
    let slot_ok = true;
//!else
    let active_top_k = select(
        params.top_k,
        params.top_k & 0xFFu,
        ((params.top_k >> 8u) & 0xFFu) != 0u,
    );
    let slot_ok = k_idx < active_top_k;
//!endif
    let unit_id = tid / MA8_ROW_LANES;
    let lane = tid & (MA8_ROW_LANES - 1u);
    let row0 = wid.x * MA8_ROWS_PER_WG + unit_id * 2u;
    let row1 = row0 + 1u;
    let valid0 = slot_ok && (row0 < out_feat);
    let valid1 = slot_ok && (row1 < out_feat);
    let resolved = resolve_affine8_moe_expert(select(0u, k_idx, slot_ok));

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (valid0 && resolved.in_bound_range) {
        let u32_per_row = params.in_features >> 2u;
        let groups_per_row = (params.in_features + QUANT_GROUP_SIZE - 1u) / QUANT_GROUP_SIZE;
        let global_row0 = resolved.local_exp * out_feat + row0;
        let r0_u32 = global_row0 * u32_per_row;
        let r0_sb = global_row0 * groups_per_row;
//!if IS_SWIGLU_DOWN
        let act_base = k_idx * params.in_features;
//!else
        let act_base = 0u;
//!endif
//!if !SG16
        if ((WORDS_PER_GROUP >= 4u) && ((params.in_features & 15u) == 0u)) {
            let total_v4 = u32_per_row >> 2u;
            let v4_per_group = WORDS_PER_GROUP >> 2u;
            for (var v4 = lane; v4 < total_v4; v4 = v4 + MA8_ROW_LANES) {
                let g = v4 / v4_per_group;
                let w_base = v4 << 2u;
                let x0 = ma8_load_act4(act_base, w_base);
                let x1 = ma8_load_act4(act_base, w_base + 1u);
                let x2 = ma8_load_act4(act_base, w_base + 2u);
                let x3 = ma8_load_act4(act_base, w_base + 3u);
                let sum4 = (x0 + x1) + (x2 + x3);
                let x_sum16 = (sum4.x + sum4.y) + (sum4.z + sum4.w);
                let b0 = r0_u32 + w_base;
                let q0 = (dot(ma8_unpack_u8x4(w_q[b0]), x0)
                    + dot(ma8_unpack_u8x4(w_q[b0 + 1u]), x1))
                    + (dot(ma8_unpack_u8x4(w_q[b0 + 2u]), x2)
                    + dot(ma8_unpack_u8x4(w_q[b0 + 3u]), x3));
                acc0 = fma(f32(scales[r0_sb + g]), q0, fma(f32(biases[r0_sb + g]), x_sum16, acc0));
                if (valid1) {
                    let b1 = b0 + u32_per_row;
                    let q1 = (dot(ma8_unpack_u8x4(w_q[b1]), x0)
                        + dot(ma8_unpack_u8x4(w_q[b1 + 1u]), x1))
                        + (dot(ma8_unpack_u8x4(w_q[b1 + 2u]), x2)
                        + dot(ma8_unpack_u8x4(w_q[b1 + 3u]), x3));
                    let sb1 = r0_sb + groups_per_row + g;
                    acc1 = fma(f32(scales[sb1]), q1, fma(f32(biases[sb1]), x_sum16, acc1));
                }
            }
        } else {
            for (var w_idx = lane; w_idx < u32_per_row; w_idx = w_idx + MA8_ROW_LANES) {
                let g = w_idx / WORDS_PER_GROUP;
                let x4 = ma8_load_act4(act_base, w_idx);
                let x_sum = (x4.x + x4.y) + (x4.z + x4.w);
                acc0 = acc0 + ma8_row_word(r0_u32, r0_sb, w_idx, g, x4, x_sum);
                if (valid1) {
                    acc1 = acc1 + ma8_row_word(
                        r0_u32 + u32_per_row,
                        r0_sb + groups_per_row,
                        w_idx,
                        g,
                        x4,
                        x_sum,
                    );
                }
            }
        }
//!else
        for (var w_idx = lane; w_idx < u32_per_row; w_idx = w_idx + MA8_ROW_LANES) {
            let g = w_idx / WORDS_PER_GROUP;
            let x4 = ma8_load_act4(act_base, w_idx);
            let x_sum = (x4.x + x4.y) + (x4.z + x4.w);
            acc0 = acc0 + ma8_row_word(r0_u32, r0_sb, w_idx, g, x4, x_sum);
            if (valid1) {
                acc1 = acc1 + ma8_row_word(
                    r0_u32 + u32_per_row,
                    r0_sb + groups_per_row,
                    w_idx,
                    g,
                    x4,
                    x_sum,
                );
            }
        }
//!endif
    }

    acc0 = moe_sg_reduce_cluster(acc0, sg_size);
    acc1 = moe_sg_reduce_cluster(acc1, sg_size);
    if (lane == 0u) {
        let out_base = k_idx * out_feat;
        ma8_store_row(out_base + row0, valid0, resolved, accumulate, acc0);
        ma8_store_row(out_base + row1, valid1, resolved, accumulate, acc1);
    }
}
//!else
fn execute_moe_affine8_fb(tid: u32, wid: vec3<u32>) {
    let k_idx = wid.y;
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let accumulate = (params.out_features & 0x80000000u) != 0u;
//!if IS_SWIGLU_DOWN
    let slot_ok = true;
//!else
    let active_top_k = select(
        params.top_k,
        params.top_k & 0xFFu,
        ((params.top_k >> 8u) & 0xFFu) != 0u,
    );
    let slot_ok = k_idx < active_top_k;
//!endif
    let row_sub = tid / MA8_FB_LANES;
    let lane = tid & (MA8_FB_LANES - 1u);
    let out_row = wid.x * MA8_ROWS_PER_WG + row_sub;
    let valid_row = slot_ok && (out_row < out_feat);
    let resolved = resolve_affine8_moe_expert(select(0u, k_idx, slot_ok));

    var acc: f32 = 0.0;
    if (valid_row && resolved.in_bound_range) {
        let u32_per_row = params.in_features >> 2u;
        let groups_per_row = (params.in_features + QUANT_GROUP_SIZE - 1u) / QUANT_GROUP_SIZE;
        let global_row = resolved.local_exp * out_feat + out_row;
        let r_u32 = global_row * u32_per_row;
        let r_sb = global_row * groups_per_row;
//!if IS_SWIGLU_DOWN
        let act_base = k_idx * params.in_features;
//!else
        let act_base = 0u;
//!endif
        for (var w_idx = lane; w_idx < u32_per_row; w_idx = w_idx + MA8_FB_LANES) {
            let g = w_idx / WORDS_PER_GROUP;
            let x4 = ma8_load_act4(act_base, w_idx);
            let x_sum = (x4.x + x4.y) + (x4.z + x4.w);
            acc = acc + ma8_row_word(r_u32, r_sb, w_idx, g, x4, x_sum);
        }
    }

    ma8_sh_acc[tid] = acc;
    workgroupBarrier();
    for (var offset = MA8_FB_LANES >> 1u; offset > 0u; offset = offset >> 1u) {
        if (lane < offset) {
            ma8_sh_acc[tid] = ma8_sh_acc[tid] + ma8_sh_acc[tid + offset];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        ma8_store_row(k_idx * out_feat + out_row, valid_row, resolved, accumulate, ma8_sh_acc[tid]);
    }
}
//!endif

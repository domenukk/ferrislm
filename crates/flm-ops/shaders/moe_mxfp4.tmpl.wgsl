/*! ---
name: moe_mxfp4
description: "Coalesced multi-row subgroup-parallel OCP MXFP4 (E2M1 + E8M0, 4.25 bpw) MoE gather GEMV and fused SwiGLU down-projection kernels supporting static stacked banks, SlotPool streaming, optional per-expert biases, and Standard/Clamped/OAI SwiGLU."
params:
  - WORKGROUP_SIZE = u32
  - IS_SWIGLU_DOWN = bool
  - SUBGROUP = bool := false
  - SG16 = bool := false
  - HAS_BIAS = bool := false
test-matrix:
  - { WORKGROUP_SIZE: 128, IS_SWIGLU_DOWN: false }
  - { WORKGROUP_SIZE: 128, IS_SWIGLU_DOWN: false, HAS_BIAS: true }
  - { WORKGROUP_SIZE: 128, IS_SWIGLU_DOWN: true }
  - { WORKGROUP_SIZE: 128, IS_SWIGLU_DOWN: true, HAS_BIAS: true }
  - { WORKGROUP_SIZE: 64, IS_SWIGLU_DOWN: false, SUBGROUP: true, SG16: true }
  - { WORKGROUP_SIZE: 64, IS_SWIGLU_DOWN: false, SUBGROUP: true, SG16: true, HAS_BIAS: true }
  - { WORKGROUP_SIZE: 64, IS_SWIGLU_DOWN: true, SUBGROUP: true, SG16: true }
  - { WORKGROUP_SIZE: 64, IS_SWIGLU_DOWN: true, SUBGROUP: true, SG16: true, HAS_BIAS: true }
  - { WORKGROUP_SIZE: 128, IS_SWIGLU_DOWN: false, SUBGROUP: true, SG16: false }
  - { WORKGROUP_SIZE: 128, IS_SWIGLU_DOWN: false, SUBGROUP: true, SG16: false, HAS_BIAS: true }
  - { WORKGROUP_SIZE: 128, IS_SWIGLU_DOWN: true, SUBGROUP: true, SG16: false }
  - { WORKGROUP_SIZE: 128, IS_SWIGLU_DOWN: true, SUBGROUP: true, SG16: false, HAS_BIAS: true }
--- */

//!if SUBGROUP
enable subgroups;
//!endif

//!include "./include/mxfp4_core.tmpl.wgsl"
//!include "./include/moe_slot_resolve.tmpl.wgsl" with SUBGROUP = SUBGROUP, SG16 = SG16
//!if IS_SWIGLU_DOWN
//!include "./include/swiglu_clamp.tmpl.wgsl"
//!endif

/// 64-byte push constants matching `flm_ops::kernels::moe_mxfp4::MoeMxfp4Params`.
struct MoeMxfp4Params {
    out_features: u32,
    in_features: u32,
    top_k: u32,
    num_experts: u32,
    swiglu_mode: u32,
    swiglu_limit: f32,
    swiglu_alpha: f32,
    expert_s_stride_words: u32,
    slot_stride_words: u32,
    proj_w_offset_words: u32,
    proj_s_offset_bytes: u32,
    window_base_slot: u32,
    window_slot_count: u32,
    overflow_slot_idx: u32,
    _pad0: u32,
    _pad1: u32,
}

var<push_constant> params: MoeMxfp4Params;

//!if IS_SWIGLU_DOWN
@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> w_q: array<u32>;
@group(0) @binding(4) var<storage, read> scales_e8m0: array<u32>;
//!if HAS_BIAS
@group(0) @binding(5) var<storage, read> proj_bias: array<f32>;
@group(0) @binding(6) var<storage, read> canonical_expert_indices: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_y: array<f32>;
//!else
@group(0) @binding(5) var<storage, read_write> out_y: array<f32>;
//!endif
//!else
@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(2) var<storage, read> w_q: array<u32>;
@group(0) @binding(3) var<storage, read> scales_e8m0: array<u32>;
//!if HAS_BIAS
@group(0) @binding(4) var<storage, read> proj_bias: array<f32>;
@group(0) @binding(5) var<storage, read> canonical_expert_indices: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_y: array<f32>;
//!else
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;
//!endif
//!endif

const MX_ROWS_PER_WG: u32 = 8u;

//!if !SUBGROUP
const MX_FB_LANES: u32 = 16u;
var<workgroup> mx_sh_acc: array<f32, WORKGROUP_SIZE>;
//!endif

fn mx_resolve_expert(k_idx: u32) -> ResolvedMoeSlot {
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

fn mx_load_scale(expert_s_base_words: u32, flat_group: u32) -> f32 {
    let sw = scales_e8m0[expert_s_base_words + (flat_group >> 2u)];
    let e8m0 = (sw >> ((flat_group & 3u) * 8u)) & 0xFFu;
    return decode_e8m0(e8m0);
}

fn mx_load_act4(act_base: u32, q4_idx: u32) -> vec4<f32> {
    let col0 = act_base + (q4_idx << 2u);
//!if IS_SWIGLU_DOWN
    let mode = params.swiglu_mode;
    let alpha = params.swiglu_alpha;
    let lim = params.swiglu_limit;
    return vec4<f32>(
        eval_swiglu_variant_f32(gate[col0], up[col0], mode, alpha, lim),
        eval_swiglu_variant_f32(gate[col0 + 1u], up[col0 + 1u], mode, alpha, lim),
        eval_swiglu_variant_f32(gate[col0 + 2u], up[col0 + 2u], mode, alpha, lim),
        eval_swiglu_variant_f32(gate[col0 + 3u], up[col0 + 3u], mode, alpha, lim),
    );
//!else
    let _unused_base = act_base;
    return vec4<f32>(
        in_x[col0],
        in_x[col0 + 1u],
        in_x[col0 + 2u],
        in_x[col0 + 3u],
    );
//!endif
}

fn mx_bias_for_row(k_idx: u32, row: u32, out_feat: u32) -> f32 {
//!if HAS_BIAS
    let c_len = arrayLength(&canonical_expert_indices);
    if (k_idx < c_len) {
        let canon_exp = canonical_expert_indices[k_idx];
        let b_idx = canon_exp * out_feat + row;
        if (b_idx < arrayLength(&proj_bias)) {
            return proj_bias[b_idx];
        }
    }
    return 0.0;
//!else
    let _unused_k = k_idx;
    let _unused_r = row;
    let _unused_f = out_feat;
    return 0.0;
//!endif
}

fn mx_store_row(
    k_idx: u32,
    row: u32,
    out_feat: u32,
    valid_row: bool,
    resolved: ResolvedMoeSlot,
    accumulate: bool,
    val: f32,
) {
    let out_idx = k_idx * out_feat + row;
    if (!valid_row || out_idx >= arrayLength(&out_y)) {
        return;
    }
    if (resolved.in_bound_range) {
        let total = val + mx_bias_for_row(k_idx, row, out_feat);
        if (accumulate) {
            out_y[out_idx] = out_y[out_idx] + total;
        } else {
            out_y[out_idx] = total;
        }
    } else if (!accumulate && resolved.should_zero) {
        out_y[out_idx] = 0.0;
    }
}

fn mx_slot_ok(k_idx: u32) -> bool {
//!if IS_SWIGLU_DOWN
    let _unused_k = k_idx;
    return true;
//!else
    let active_top_k = select(
        params.top_k,
        params.top_k & 0xFFu,
        ((params.top_k >> 8u) & 0xFFu) != 0u,
    );
    return k_idx < active_top_k;
//!endif
}

fn mx_expert_bases(local_exp: u32, out_feat: u32, words_per_row: u32) -> vec2<u32> {
    let is_slot_pool = params.slot_stride_words > 0u;
    let w_base = select(
        local_exp * out_feat * words_per_row,
        local_exp * params.slot_stride_words + params.proj_w_offset_words,
        is_slot_pool,
    );
    let s_base_words = select(
        local_exp * params.expert_s_stride_words,
        local_exp * params.slot_stride_words + (params.proj_s_offset_bytes >> 2u),
        is_slot_pool,
    );
    return vec2<u32>(w_base, s_base_words);
}

//!if SUBGROUP
const MX_ROW_LANES: u32 = WORKGROUP_SIZE >> 2u;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
//!if IS_SWIGLU_DOWN
fn swiglu_down_proj_mxfp4_kernel(
//!else
fn gather_qmv_mxfp4_kernel(
//!endif
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let k_idx = wid.y;
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let accumulate = (params.out_features & 0x80000000u) != 0u;
    let slot_ok = mx_slot_ok(k_idx);
    let unit_id = tid / MX_ROW_LANES;
    let lane = tid & (MX_ROW_LANES - 1u);
    let row0 = wid.x * MX_ROWS_PER_WG + unit_id * 2u;
    let row1 = row0 + 1u;
    let valid0 = slot_ok && (row0 < out_feat);
    let valid1 = slot_ok && (row1 < out_feat);
    let resolved = mx_resolve_expert(select(0u, k_idx, slot_ok));

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (valid0 && resolved.in_bound_range) {
        let words_per_row = params.in_features >> 3u;
        let groups_per_row = params.in_features >> 5u;
        let bases = mx_expert_bases(resolved.local_exp, out_feat, words_per_row);
        let r0_w = bases.x + row0 * words_per_row;
        let r1_w = r0_w + words_per_row;
        let r0_g = row0 * groups_per_row;
        let r1_g = r0_g + groups_per_row;
//!if IS_SWIGLU_DOWN
        let act_base = k_idx * params.in_features;
//!else
        let act_base = 0u;
//!endif
        for (var g = lane; g < groups_per_row; g = g + MX_ROW_LANES) {
            let w_off = g << 2u;
            var d0: f32 = 0.0;
            var d1: f32 = 0.0;
            for (var sub = 0u; sub < 4u; sub = sub + 1u) {
                let w_idx = w_off + sub;
                let x_lo = mx_load_act4(act_base, w_idx << 1u);
                let x_hi = mx_load_act4(act_base, (w_idx << 1u) + 1u);
                d0 = d0 + mx_dot_word_x8(w_q[r0_w + w_idx], x_lo, x_hi);
                if (valid1) {
                    d1 = d1 + mx_dot_word_x8(w_q[r1_w + w_idx], x_lo, x_hi);
                }
            }
            acc0 = fma(mx_load_scale(bases.y, r0_g + g), d0, acc0);
            if (valid1) {
                acc1 = fma(mx_load_scale(bases.y, r1_g + g), d1, acc1);
            }
        }
    }

    acc0 = moe_sg_reduce_cluster(acc0, sg_size);
    acc1 = moe_sg_reduce_cluster(acc1, sg_size);
    if (lane == 0u) {
        mx_store_row(k_idx, row0, out_feat, valid0, resolved, accumulate, acc0);
        mx_store_row(k_idx, row1, out_feat, valid1, resolved, accumulate, acc1);
    }
}
//!else
@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
//!if IS_SWIGLU_DOWN
fn swiglu_down_proj_mxfp4_kernel(
//!else
fn gather_qmv_mxfp4_kernel(
//!endif
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let k_idx = wid.y;
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let accumulate = (params.out_features & 0x80000000u) != 0u;
    let slot_ok = mx_slot_ok(k_idx);
    let row_sub = tid / MX_FB_LANES;
    let lane = tid & (MX_FB_LANES - 1u);
    let out_row = wid.x * MX_ROWS_PER_WG + row_sub;
    let valid_row = slot_ok && (out_row < out_feat);
    let resolved = mx_resolve_expert(select(0u, k_idx, slot_ok));

    var acc: f32 = 0.0;
    if (valid_row && resolved.in_bound_range) {
        let words_per_row = params.in_features >> 3u;
        let groups_per_row = params.in_features >> 5u;
        let bases = mx_expert_bases(resolved.local_exp, out_feat, words_per_row);
        let r_w = bases.x + out_row * words_per_row;
        let r_g = out_row * groups_per_row;
//!if IS_SWIGLU_DOWN
        let act_base = k_idx * params.in_features;
//!else
        let act_base = 0u;
//!endif
        for (var g = lane; g < groups_per_row; g = g + MX_FB_LANES) {
            let w_off = g << 2u;
            var d_sum: f32 = 0.0;
            for (var sub = 0u; sub < 4u; sub = sub + 1u) {
                let w_idx = w_off + sub;
                let x_lo = mx_load_act4(act_base, w_idx << 1u);
                let x_hi = mx_load_act4(act_base, (w_idx << 1u) + 1u);
                d_sum = d_sum + mx_dot_word_x8(w_q[r_w + w_idx], x_lo, x_hi);
            }
            acc = fma(mx_load_scale(bases.y, r_g + g), d_sum, acc);
        }
    }

    mx_sh_acc[tid] = acc;
    workgroupBarrier();
    for (var offset = MX_FB_LANES >> 1u; offset > 0u; offset = offset >> 1u) {
        if (lane < offset) {
            mx_sh_acc[tid] = mx_sh_acc[tid] + mx_sh_acc[tid + offset];
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        mx_store_row(k_idx, out_row, out_feat, valid_row, resolved, accumulate, mx_sh_acc[tid]);
    }
}
//!endif

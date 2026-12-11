/*! ---
name: qmv_affine_bits
description: "Arbitrary sub-byte (2, 3, 5, 6 bit) MLX continuous LE bitstream affine QMV, MoE gather QMV, and fused clamped-SwiGLU down-projection with multi-row subgroup vectorization, MoE duplicate/overflow zeroing, and NaN-preserving clamp (Track L201)."
params:
  - BITS = u32
  - GROUP_SIZE = u32
  - SCALES_BF16 = bool
  - LAYOUT = u32
  - SUBGROUP = bool
test-matrix:
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 0, SUBGROUP: false }
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 0, SUBGROUP: true }
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 0, SUBGROUP: false }
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 0, SUBGROUP: true }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 0, SUBGROUP: false }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 0, SUBGROUP: true }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 0, SUBGROUP: false }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 0, SUBGROUP: true }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 0, SUBGROUP: false }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 0, SUBGROUP: true }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 0, SUBGROUP: false }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 0, SUBGROUP: true }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 0, SUBGROUP: false }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 0, SUBGROUP: true }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 0, SUBGROUP: false }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 0, SUBGROUP: true }
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 1, SUBGROUP: false }
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 1, SUBGROUP: true }
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 1, SUBGROUP: false }
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 1, SUBGROUP: true }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 1, SUBGROUP: false }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 1, SUBGROUP: true }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 1, SUBGROUP: false }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 1, SUBGROUP: true }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 1, SUBGROUP: false }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 1, SUBGROUP: true }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 1, SUBGROUP: false }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 1, SUBGROUP: true }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 1, SUBGROUP: false }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 1, SUBGROUP: true }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 1, SUBGROUP: false }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 1, SUBGROUP: true }
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 2, SUBGROUP: false }
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 2, SUBGROUP: true }
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 2, SUBGROUP: false }
  - { BITS: 2, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 2, SUBGROUP: true }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 2, SUBGROUP: false }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 2, SUBGROUP: true }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 2, SUBGROUP: false }
  - { BITS: 3, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 2, SUBGROUP: true }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 2, SUBGROUP: false }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 2, SUBGROUP: true }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 2, SUBGROUP: false }
  - { BITS: 5, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 2, SUBGROUP: true }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 2, SUBGROUP: false }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: false, LAYOUT: 2, SUBGROUP: true }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 2, SUBGROUP: false }
  - { BITS: 6, GROUP_SIZE: 64, SCALES_BF16: true, LAYOUT: 2, SUBGROUP: true }
--- */

//!if SUBGROUP
enable subgroups;
//!else
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = f32, WORKGROUP_SIZE = 64, SUBGROUP = false
//!endif

/// 48-byte (`3 x 16-byte` WebGPU uniform aligned) push constants matching `QmvAffineBitsParams`.
struct QmvAffineBitsParams {
    out_features: u32,
    in_features: u32,
    stride_words: u32,
    stride_groups: u32,
    swiglu_limit: f32,
    expert_offset: u32,
    grid_stride_x: u32,
    batch_or_bank_count: u32,
    overflow_slot_idx: u32,
    reserved_0: u32,
    reserved_1: u32,
    reserved_2: u32,
}

var<push_constant> params: QmvAffineBitsParams;

const ABITS_MASK: u32 = (1u << BITS) - 1u;
const ABITS_SIGMOID_CLAMP: f32 = 80.0;
const ABITS_ABS_MASK: u32 = 0x7FFFFFFFu;
const ABITS_EXP_INF_BITS: u32 = 0x7F800000u;

//!if SUBGROUP
const ABITS_SG_WG_SIZE: u32 = 128u;
const ABITS_CLUSTER_LANES: u32 = 16u;
const ABITS_ROWS_PER_CLUSTER: u32 = 2u;
const ABITS_ROWS_PER_WG: u32 = 16u;
const ABITS_CLUSTER_STEP_ELEMS: u32 = 64u;
//!else
const ABITS_SCALAR_WG_SIZE: u32 = 64u;
//!endif

//!if LAYOUT == 0
@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read> w_q: array<u32>;
@group(0) @binding(2) var<storage, read> scales_u32: array<u32>;
@group(0) @binding(3) var<storage, read> biases_u32: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;
//!elif LAYOUT == 1
@group(0) @binding(0) var<storage, read> in_x: array<f32>;
@group(0) @binding(1) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(2) var<storage, read> w_q: array<u32>;
@group(0) @binding(3) var<storage, read> scales_u32: array<u32>;
@group(0) @binding(4) var<storage, read> biases_u32: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_y: array<f32>;
//!else
@group(0) @binding(0) var<storage, read> in_gate: array<f32>;
@group(0) @binding(1) var<storage, read> in_up: array<f32>;
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> w_q: array<u32>;
@group(0) @binding(4) var<storage, read> scales_u32: array<u32>;
@group(0) @binding(5) var<storage, read> biases_u32: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_y: array<f32>;
//!endif

fn decode_packed_sb_f32(packed_word: u32, elem_idx: u32) -> f32 {
    let is_hi = (elem_idx & 1u) != 0u;
//!if SCALES_BF16
    let lo_val = bitcast<f32>((packed_word & 0xFFFFu) << 16u);
    let hi_val = bitcast<f32>(packed_word & 0xFFFF0000u);
    return select(lo_val, hi_val, is_hi);
//!else
    let pair = unpack2x16float(packed_word);
    return select(pair.x, pair.y, is_hi);
//!endif
}

fn load_group_sb_f32(sb_idx: u32) -> vec2<f32> {
    let sb_word = sb_idx >> 1u;
    let s = decode_packed_sb_f32(scales_u32[sb_word], sb_idx);
    let b = decode_packed_sb_f32(biases_u32[sb_word], sb_idx);
    return vec2<f32>(s, b);
}

//!if LAYOUT == 2
fn abits_is_nan_f32(v: f32) -> bool {
    return (bitcast<u32>(v) & ABITS_ABS_MASK) > ABITS_EXP_INF_BITS;
}

fn abits_nan_safe_min(v: f32, hi: f32) -> f32 {
    return select(min(v, hi), v, abits_is_nan_f32(v));
}

fn abits_nan_safe_clamp(v: f32, lo: f32, hi: f32) -> f32 {
    return select(clamp(v, lo, hi), v, abits_is_nan_f32(v));
}

fn eval_clamped_swiglu_f32(raw_gate: f32, raw_up: f32, lim: f32) -> f32 {
    let clamp_on = lim > 0.0;
    let safe_lim = max(lim, 0.0);
    let gv = select(raw_gate, abits_nan_safe_min(raw_gate, safe_lim), clamp_on);
    let uv = select(raw_up, abits_nan_safe_clamp(raw_up, -safe_lim, safe_lim), clamp_on);
    let sig_arg = abits_nan_safe_clamp(gv, -ABITS_SIGMOID_CLAMP, ABITS_SIGMOID_CLAMP);
    let sig = 1.0 / (1.0 + exp(-sig_arg));
    return (gv * sig) * uv;
}
//!endif

//!if LAYOUT != 0
struct ResolvedAbitsMoeSlot {
    slot_ok: bool,
    in_bank: bool,
    should_zero: bool,
    rel_exp: u32,
}

fn resolve_abits_moe_slot(slot: u32) -> ResolvedAbitsMoeSlot {
    let idx_len = arrayLength(&expert_indices);
    let slot_ok = slot < idx_len;
    let safe_slot = select(0u, slot, slot_ok);
    let exp_idx = select(0u, expert_indices[safe_slot], slot_ok);
    let first_exp = select(0u, expert_indices[0u], idx_len > 0u);
    let is_dup = slot_ok && (slot > 0u) && (exp_idx == first_exp);
    let is_oob = slot_ok && (exp_idx >= params.overflow_slot_idx);
    let ge_base = exp_idx >= params.expert_offset;
    let rel_exp = select(0u, exp_idx - params.expert_offset, ge_base);
    let within_bank = (params.batch_or_bank_count == 0u) || (rel_exp < params.batch_or_bank_count);
    let in_bank = slot_ok && (!is_dup) && (!is_oob) && ge_base && within_bank;
    return ResolvedAbitsMoeSlot(slot_ok, in_bank, is_dup || is_oob, rel_exp);
}
//!endif

//!if SUBGROUP
//!if BITS != 2
fn extract_abits_pair_code(w0: u32, w1: u32, bit_off: u32) -> u32 {
    if (bit_off >= 32u) {
        return (w1 >> (bit_off - 32u)) & ABITS_MASK;
    }
    var v = w0 >> bit_off;
    if (bit_off + BITS > 32u) {
        v = v | (w1 << (32u - bit_off));
    }
    return v & ABITS_MASK;
}
//!endif

/// Unpacks 4 consecutive sub-byte codes starting at 4-element-aligned `col0` (`col0 + 4 <= in_features`).
/// Since `(in_features * BITS) % 32 == 0` guarantees `in_features % 16 == 0` for `BITS in {2,3,5,6}`,
/// `BITS == 2` never straddles a `u32` word and `BITS in {3,5,6}` straddles at most one adjacent word.
fn unpack4_affine_bits(row_word_base: u32, col0: u32) -> vec4<f32> {
    let bit0 = col0 * BITS;
    let wi = bit0 >> 5u;
    let sh = bit0 & 31u;
    let w0 = w_q[row_word_base + wi];
//!if BITS == 2
    let chunk = w0 >> sh;
    return vec4<f32>(
        f32(chunk & ABITS_MASK),
        f32((chunk >> 2u) & ABITS_MASK),
        f32((chunk >> 4u) & ABITS_MASK),
        f32((chunk >> 6u) & ABITS_MASK),
    );
//!else
    var w1: u32 = 0u;
    if (sh + 4u * BITS > 32u) {
        w1 = w_q[row_word_base + wi + 1u];
    }
    return vec4<f32>(
        f32(extract_abits_pair_code(w0, w1, sh)),
        f32(extract_abits_pair_code(w0, w1, sh + BITS)),
        f32(extract_abits_pair_code(w0, w1, sh + 2u * BITS)),
        f32(extract_abits_pair_code(w0, w1, sh + 3u * BITS)),
    );
//!endif
}

/// Zero-barrier 16-lane intra-subgroup butterfly sum (`offset < sg_size` safe on SG16/SG32/SG64/MoltenVK).
fn abits_reduce_cluster16(val: f32, sg_size: u32) -> f32 {
    var acc = val;
    if (8u < sg_size) {
        acc = acc + subgroupShuffleXor(acc, 8u);
    }
    if (4u < sg_size) {
        acc = acc + subgroupShuffleXor(acc, 4u);
    }
    if (2u < sg_size) {
        acc = acc + subgroupShuffleXor(acc, 2u);
    }
    if (1u < sg_size) {
        acc = acc + subgroupShuffleXor(acc, 1u);
    }
    return acc;
}

fn load_act4_abits(base: u32, col0: u32) -> vec4<f32> {
    let idx = base + col0;
//!if LAYOUT == 2
    let lim = params.swiglu_limit;
    return vec4<f32>(
        eval_clamped_swiglu_f32(in_gate[idx], in_up[idx], lim),
        eval_clamped_swiglu_f32(in_gate[idx + 1u], in_up[idx + 1u], lim),
        eval_clamped_swiglu_f32(in_gate[idx + 2u], in_up[idx + 2u], lim),
        eval_clamped_swiglu_f32(in_gate[idx + 3u], in_up[idx + 3u], lim),
    );
//!else
    return vec4<f32>(in_x[idx], in_x[idx + 1u], in_x[idx + 2u], in_x[idx + 3u]);
//!endif
}

fn contract_two_rows_subgroup(
    clane: u32,
    sg_size: u32,
    in_feat: u32,
    num_groups: u32,
    act_base: u32,
    w_base0: u32,
    sb_base0: u32,
    w_base1: u32,
    sb_base1: u32,
    valid0: bool,
    valid1: bool,
) -> vec2<f32> {
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (valid0) {
        for (var g: u32 = 0u; g < num_groups; g = g + 1u) {
            let sb0 = load_group_sb_f32(sb_base0 + g);
            var sb1 = vec2<f32>(0.0, 0.0);
            if (valid1) {
                sb1 = load_group_sb_f32(sb_base1 + g);
            }
            let g_start = g * GROUP_SIZE;
            let g_end = min(g_start + GROUP_SIZE, in_feat);
            var qdot0: f32 = 0.0;
            var qdot1: f32 = 0.0;
            var xsum: f32 = 0.0;
            var sub_base = g_start;
            while (sub_base < g_end) {
                let col0 = sub_base + (clane << 2u);
                if (col0 < g_end) {
                    let x4 = load_act4_abits(act_base, col0);
                    xsum = xsum + ((x4.x + x4.y) + (x4.z + x4.w));
                    qdot0 = qdot0 + dot(unpack4_affine_bits(w_base0, col0), x4);
                    if (valid1) {
                        qdot1 = qdot1 + dot(unpack4_affine_bits(w_base1, col0), x4);
                    }
                }
                sub_base = sub_base + ABITS_CLUSTER_STEP_ELEMS;
            }
            acc0 = fma(sb0.x, qdot0, fma(sb0.y, xsum, acc0));
            if (valid1) {
                acc1 = fma(sb1.x, qdot1, fma(sb1.y, xsum, acc1));
            }
        }
    }
    return vec2<f32>(
        abits_reduce_cluster16(acc0, sg_size),
        abits_reduce_cluster16(acc1, sg_size),
    );
}

//!if LAYOUT == 0
@compute @workgroup_size(ABITS_SG_WG_SIZE, 1, 1)
fn qmv_affine_bits_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let cluster_id = tid >> 4u;
    let clane = tid & 15u;
    let tile_idx = wid.z * params.grid_stride_x + wid.x;
    let row0 = tile_idx * ABITS_ROWS_PER_WG + cluster_id * ABITS_ROWS_PER_CLUSTER;
    let row1 = row0 + 1u;
    let tok = wid.y;
    let tok_ok = (params.batch_or_bank_count == 0u) || (tok < params.batch_or_bank_count);
    let valid0 = tok_ok && (row0 < params.out_features);
    let valid1 = tok_ok && (row1 < params.out_features);
    let num_groups = (params.in_features + GROUP_SIZE - 1u) / GROUP_SIZE;
    let totals = contract_two_rows_subgroup(
        clane,
        sg_size,
        params.in_features,
        num_groups,
        select(0u, tok * params.in_features, valid0),
        select(0u, row0 * params.stride_words, valid0),
        select(0u, row0 * params.stride_groups, valid0),
        select(0u, row1 * params.stride_words, valid1),
        select(0u, row1 * params.stride_groups, valid1),
        valid0,
        valid1,
    );
    if (clane == 0u) {
        let out_base = tok * params.out_features;
        if (valid0) {
            out_y[out_base + row0] = totals.x;
        }
        if (valid1) {
            out_y[out_base + row1] = totals.y;
        }
    }
}
//!else
@compute @workgroup_size(ABITS_SG_WG_SIZE, 1, 1)
//!if LAYOUT == 1
fn gather_qmv_affine_bits_kernel(
//!else
fn swiglu_down_affine_bits_kernel(
//!endif
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
) {
    let cluster_id = tid >> 4u;
    let clane = tid & 15u;
    let tile_idx = wid.z * params.grid_stride_x + wid.x;
    let row0 = tile_idx * ABITS_ROWS_PER_WG + cluster_id * ABITS_ROWS_PER_CLUSTER;
    let row1 = row0 + 1u;
    let slot = wid.y;
    let resolved = resolve_abits_moe_slot(slot);
    let row0_in_range = resolved.slot_ok && (row0 < params.out_features);
    let row1_in_range = resolved.slot_ok && (row1 < params.out_features);
    let valid0 = row0_in_range && resolved.in_bank;
    let valid1 = row1_in_range && resolved.in_bank;

    let row_words = (params.in_features * BITS) >> 5u;
    let row_groups = (params.in_features + GROUP_SIZE - 1u) / GROUP_SIZE;
    let exp_w_base = resolved.rel_exp * params.stride_words;
    let exp_sb_base = resolved.rel_exp * params.stride_groups;
//!if LAYOUT == 2
    let act_base = select(0u, slot * params.in_features, valid0);
//!else
    let act_base = 0u;
//!endif
    let totals = contract_two_rows_subgroup(
        clane,
        sg_size,
        params.in_features,
        row_groups,
        act_base,
        select(0u, exp_w_base + row0 * row_words, valid0),
        select(0u, exp_sb_base + row0 * row_groups, valid0),
        select(0u, exp_w_base + row1 * row_words, valid1),
        select(0u, exp_sb_base + row1 * row_groups, valid1),
        valid0,
        valid1,
    );
    if (clane == 0u) {
        let out_base = slot * params.out_features;
        if (valid0) {
            out_y[out_base + row0] = totals.x;
        } else if (row0_in_range && resolved.should_zero) {
            out_y[out_base + row0] = 0.0;
        }
        if (valid1) {
            out_y[out_base + row1] = totals.y;
        } else if (row1_in_range && resolved.should_zero) {
            out_y[out_base + row1] = 0.0;
        }
    }
}
//!endif

//!else
fn dequant_affine_bits_elem(row_word_base: u32, row_sb_base: u32, col: u32) -> f32 {
    let bit_pos = col * BITS;
    let wi = bit_pos >> 5u;
    let sh = bit_pos & 31u;
    var combined = w_q[row_word_base + wi] >> sh;
//!if BITS != 2
    if (sh + BITS > 32u) {
        combined = combined | (w_q[row_word_base + wi + 1u] << (32u - sh));
    }
//!endif
    let q_f32 = f32(combined & ABITS_MASK);
    let sb = load_group_sb_f32(row_sb_base + col / GROUP_SIZE);
    return fma(q_f32, sb.x, sb.y);
}

//!if LAYOUT == 0
@compute @workgroup_size(ABITS_SCALAR_WG_SIZE, 1, 1)
fn qmv_affine_bits_kernel(
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.z * params.grid_stride_x + wid.x;
    let tok = wid.y;
    let tok_ok = (params.batch_or_bank_count == 0u) || (tok < params.batch_or_bank_count);
    let row_ok = (row < params.out_features) && tok_ok;
    let active_cols = select(0u, params.in_features, row_ok);
    let row_word_base = select(0u, row * params.stride_words, row_ok);
    let row_sb_base = select(0u, row * params.stride_groups, row_ok);
    let x_base = select(0u, tok * params.in_features, row_ok);

    var partial: f32 = 0.0;
    var col = tid;
    while (col < active_cols) {
        let w_val = dequant_affine_bits_elem(row_word_base, row_sb_base, col);
        partial = fma(w_val, in_x[x_base + col], partial);
        col = col + ABITS_SCALAR_WG_SIZE;
    }

    let total = wg_reduce_sum_f32(partial, tid);
    if (tid == 0u && row_ok) {
        out_y[tok * params.out_features + row] = total;
    }
}
//!else
@compute @workgroup_size(ABITS_SCALAR_WG_SIZE, 1, 1)
//!if LAYOUT == 1
fn gather_qmv_affine_bits_kernel(
//!else
fn swiglu_down_affine_bits_kernel(
//!endif
    @builtin(local_invocation_index) tid: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = wid.z * params.grid_stride_x + wid.x;
    let slot = wid.y;
    let resolved = resolve_abits_moe_slot(slot);
    let row_in_range = resolved.slot_ok && (row < params.out_features);
    let row_ok = row_in_range && resolved.in_bank;

    let row_words = (params.in_features * BITS) >> 5u;
    let row_groups = (params.in_features + GROUP_SIZE - 1u) / GROUP_SIZE;
    let active_cols = select(0u, params.in_features, row_ok);
    let row_word_base = select(0u, resolved.rel_exp * params.stride_words + row * row_words, row_ok);
    let row_sb_base = select(0u, resolved.rel_exp * params.stride_groups + row * row_groups, row_ok);
//!if LAYOUT == 2
    let act_base = select(0u, slot * params.in_features, row_ok);
//!endif

    var partial: f32 = 0.0;
    var col = tid;
    while (col < active_cols) {
        let w_val = dequant_affine_bits_elem(row_word_base, row_sb_base, col);
//!if LAYOUT == 2
        let act_val = eval_clamped_swiglu_f32(
            in_gate[act_base + col],
            in_up[act_base + col],
            params.swiglu_limit,
        );
//!else
        let act_val = in_x[col];
//!endif
        partial = fma(w_val, act_val, partial);
        col = col + ABITS_SCALAR_WG_SIZE;
    }

    let total = wg_reduce_sum_f32(partial, tid);
    if (tid == 0u) {
        let out_idx = slot * params.out_features + row;
        if (row_ok) {
            out_y[out_idx] = total;
        } else if (row_in_range && resolved.should_zero) {
            out_y[out_idx] = 0.0;
        }
    }
}
//!endif
//!endif

/*! ---
name: moe_kquant
description: "Expert-indexed multi-row native GGUF K-quant / block-quant MoE gather GEMV and fused SwiGLU down-projection kernels (Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, IQ4_XS, Q4_0, IQ4_NL, Q8_0). Each workgroup processes ROWS_PER_WG output rows for one routed slot wid.y, sharing each 8-element activation (or fused silu(gate)*up) load in registers across all rows (L190.C)."
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - ROWS_PER_WG = u32
  - SUBGROUP = bool
  - IS_SWIGLU_DOWN = bool
  - SUB_BITS = u32
  - HIGH_BITS = u32
  - SCALE_BITS = u32
  - HAS_MIN = bool
  - LUT = bool
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: false, IS_SWIGLU_DOWN: false, SUB_BITS: 4, HIGH_BITS: 0, SCALE_BITS: 6, HAS_MIN: true, LUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: true, IS_SWIGLU_DOWN: false, SUB_BITS: 4, HIGH_BITS: 2, SCALE_BITS: 8, HAS_MIN: false, LUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: false, IS_SWIGLU_DOWN: true, SUB_BITS: 4, HIGH_BITS: 0, SCALE_BITS: 6, HAS_MIN: true, LUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: true, IS_SWIGLU_DOWN: true, SUB_BITS: 4, HIGH_BITS: 2, SCALE_BITS: 8, HAS_MIN: false, LUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: false, IS_SWIGLU_DOWN: false, SUB_BITS: 2, HIGH_BITS: 1, SCALE_BITS: 6, HAS_MIN: false, LUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: false, IS_SWIGLU_DOWN: true, SUB_BITS: 2, HIGH_BITS: 0, SCALE_BITS: 4, HAS_MIN: true, LUT: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: false, IS_SWIGLU_DOWN: false, SUB_BITS: 4, HIGH_BITS: 0, SCALE_BITS: 6, HAS_MIN: false, LUT: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: false, IS_SWIGLU_DOWN: true, SUB_BITS: 8, HIGH_BITS: 0, SCALE_BITS: 0, HAS_MIN: false, LUT: false }
  - { Scalar: f16, WORKGROUP_SIZE: 64, ROWS_PER_WG: 4, SUBGROUP: true, IS_SWIGLU_DOWN: true, SUB_BITS: 4, HIGH_BITS: 1, SCALE_BITS: 6, HAS_MIN: true, LUT: false }
--- */

//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP
//!include "./include/kquant_common.tmpl.wgsl"
//!include "./include/kquant_block.tmpl.wgsl" with SUB_BITS = SUB_BITS, HIGH_BITS = HIGH_BITS, SCALE_BITS = SCALE_BITS, HAS_MIN = HAS_MIN, LUT = LUT
//!if IS_SWIGLU_DOWN
//!include "./include/activation.tmpl.wgsl" with Scalar = Scalar
//!endif

struct MoeKquantParams {
    out_features: u32,
    in_features: u32,
    top_k: u32,
    num_experts: u32,
    expert_stride_words: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

var<push_constant> params: MoeKquantParams;

//!if IS_SWIGLU_DOWN
@group(0) @binding(0) var<storage, read> gate: array<Scalar>;
@group(0) @binding(1) var<storage, read> up: array<Scalar>;
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> w_q: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<Scalar>;
//!else
@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(2) var<storage, read> w_q: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<Scalar>;
//!endif

/// Base word offset of the active routed expert in `w_q`.
var<private> priv_expert_word_base: u32 = 0u;
/// Base activation offset of the active routed slot in `in_x` or `(gate, up)`.
var<private> priv_act_base: u32 = 0u;

/// Raw block-byte word fetch consumed by `kquant_block` (`kq_load_u32` / `kq_load_u16` / `kq_load_u8`).
fn load_w_q_word(word_idx: u32) -> u32 {
    return w_q[priv_expert_word_base + word_idx];
}

/// Loads (or fuses SwiGLU for) the 8 activations of one chunk for the active routed slot.
fn load_act8(col: u32) -> Act8 {
//!if IS_SWIGLU_DOWN
    let c = priv_act_base + col;
    return Act8(
        vec4<Scalar>(
            Scalar(silu_f32(f32(gate[c + 0u])) * f32(up[c + 0u])),
            Scalar(silu_f32(f32(gate[c + 1u])) * f32(up[c + 1u])),
            Scalar(silu_f32(f32(gate[c + 2u])) * f32(up[c + 2u])),
            Scalar(silu_f32(f32(gate[c + 3u])) * f32(up[c + 3u])),
        ),
        vec4<Scalar>(
            Scalar(silu_f32(f32(gate[c + 4u])) * f32(up[c + 4u])),
            Scalar(silu_f32(f32(gate[c + 5u])) * f32(up[c + 5u])),
            Scalar(silu_f32(f32(gate[c + 6u])) * f32(up[c + 6u])),
            Scalar(silu_f32(f32(gate[c + 7u])) * f32(up[c + 7u])),
        ),
    );
//!else
    let c = select(col, priv_act_base + col, params.pad2 != 0u);
    return Act8(
        vec4<Scalar>(in_x[c], in_x[c + 1u], in_x[c + 2u], in_x[c + 3u]),
        vec4<Scalar>(in_x[c + 4u], in_x[c + 5u], in_x[c + 6u], in_x[c + 7u]),
    );
//!endif
}

//!include "./include/kquant_gemv_core.tmpl.wgsl" with WORKGROUP_SIZE = WORKGROUP_SIZE, ROWS_PER_WG = ROWS_PER_WG, SUBGROUP = SUBGROUP

fn execute_moe_kquant(
    lid: vec3<u32>,
    wid: vec3<u32>,
//!if SUBGROUP
    lane_id: u32,
    sg_size: u32,
//!endif
) {
    let tid = lid.x;
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let accumulate = (params.out_features & 0x80000000u) != 0u;
    let k_idx = wid.y;
    let base_row = wid.x * ROWS_PER_WG;
    let base_valid = (base_row < out_feat) && (k_idx < params.top_k);

    let idx_len = arrayLength(&expert_indices);
    var exp_idx = params.num_experts;
    var first_exp = params.num_experts;
    if (idx_len > 0u) {
        first_exp = expert_indices[0u];
        if (k_idx < idx_len) {
            exp_idx = expert_indices[k_idx];
        }
    }
    let is_duplicate_padding = (k_idx > 0u) && (exp_idx == first_exp);
    // `pad0` = bank base expert index, `pad1` = bank expert count (`0` when unbanked 1-buffer fast path).
    let is_windowed = params.pad1 > 0u;
    let window_end = params.pad0 + params.pad1;
    let within_window = (exp_idx >= params.pad0)
        && (exp_idx < window_end)
        && (exp_idx < params.num_experts);
    let within_stack = exp_idx < params.num_experts;
    let in_bound_range = base_valid
        && (!is_duplicate_padding)
        && select(within_stack, within_window, is_windowed);
    let should_zero = is_duplicate_padding || (exp_idx >= params.num_experts);
    let local_exp = select(
        exp_idx,
        select(0u, exp_idx - params.pad0, exp_idx >= params.pad0),
        is_windowed,
    );
    priv_expert_word_base = select(0u, local_exp * params.expert_stride_words, in_bound_range);
    priv_act_base = k_idx * params.in_features;

//!if SUBGROUP
    let totals = kq_gemv_reduce_rows(base_row, out_feat, params.in_features, in_bound_range, tid, lane_id, sg_size);
//!else
    let totals = kq_gemv_reduce_rows(base_row, out_feat, params.in_features, in_bound_range, tid);
//!endif

    if (tid == 0u && base_valid) {
        let out_len = arrayLength(&out_y);
        for (var r: u32 = 0u; r < ROWS_PER_WG; r = r + 1u) {
            let out_row = base_row + r;
            let out_idx = k_idx * out_feat + out_row;
            if (out_row < out_feat && out_idx < out_len) {
                if (in_bound_range) {
                    out_y[out_idx] = select(Scalar(totals[r]), Scalar(f32(out_y[out_idx]) + totals[r]), accumulate);
                } else if (!accumulate && should_zero) {
                    out_y[out_idx] = Scalar(0.0);
                }
            }
        }
    }
}

//!if IS_SWIGLU_DOWN
@compute @workgroup_size(WORKGROUP_SIZE)
fn swiglu_down_proj_kquant_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
//!if SUBGROUP
    execute_moe_kquant(lid, wid, lane_id, sg_size);
//!else
    execute_moe_kquant(lid, wid);
//!endif
}
//!else
@compute @workgroup_size(WORKGROUP_SIZE)
fn gather_qmv_kquant_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
//!if SUBGROUP
    execute_moe_kquant(lid, wid, lane_id, sg_size);
//!else
    execute_moe_kquant(lid, wid);
//!endif
}
//!endif

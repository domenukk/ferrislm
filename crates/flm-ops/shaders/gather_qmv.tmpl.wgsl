/*! ---
name: gather_qmv
description: "Expert-indexed quantized 4-bit GEMV decode workhorse for ferrisLM"
types:
  - Scalar = enum(f32, f16)
params:
  - NIBBLES_PER_WORD = u32
  - WORKGROUP_SIZE = u32
  - QUANT_GROUP_SIZE = u32
  - WORDS_PER_GROUP = u32
  - SUBGROUP = bool
  - PACKED_SB = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: false }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: false, PACKED_SB: true }
  - { Scalar: f32, WORKGROUP_SIZE: 32, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true }
  - { Scalar: f32, WORKGROUP_SIZE: 128, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true }
  - { Scalar: f16, WORKGROUP_SIZE: 64, NIBBLES_PER_WORD: 8, QUANT_GROUP_SIZE: 64, WORDS_PER_GROUP: 8, SUBGROUP: true }
--- */


//!include "./include/quant4_in_x.tmpl.wgsl" with Scalar = Scalar
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

struct GatherQmvParams {
    out_features: u32,
    in_features: u32,
    top_k: u32,
    num_experts: u32,
    slot_stride_words: u32,
    proj_w_offset_words: u32,
    proj_s_offset_bytes: u32,
    proj_b_offset_bytes: u32,
    window_base_slot: u32, window_slot_count: u32,
    overflow_slot_idx: u32,
}

var<push_constant> params: GatherQmvParams;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;
@group(0) @binding(1) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(2) var<storage, read> w_q: array<u32>;
//!if PACKED_SB
@group(0) @binding(3) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<Scalar>;
//!else
@group(0) @binding(3) var<storage, read> scales: array<Scalar>;
@group(0) @binding(4) var<storage, read> biases: array<Scalar>;
@group(0) @binding(5) var<storage, read_write> out_y: array<Scalar>;
//!endif

//!include "./include/slot_addressing.tmpl.wgsl" with Scalar = Scalar

const SOFT_MISS_LSB_MIDPOINT_OFFSET: f32 = 1.5;

fn reconstruct_plane_split_u4(
    msb_crumb: u32,
    lsb_crumb: u32,
    k_idx: u32,
    has_lsb_delta_mask: u32,
) -> f32 {
    if (((has_lsb_delta_mask >> k_idx) & 1u) != 0u) {
        return f32((msb_crumb << 2u) | (lsb_crumb & 0x03u));
    }
    return f32(msb_crumb << 2u) + SOFT_MISS_LSB_MIDPOINT_OFFSET;
}

fn load_act8(col: u32) -> Act8 {
    return q4_load_x8(col);
}

//!include "./include/moe_window_guard.tmpl.wgsl" with Scalar = Scalar, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, NIBBLES_PER_WORD = NIBBLES_PER_WORD
//!include "./include/qgemv_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, NIBBLES_PER_WORD = NIBBLES_PER_WORD, WORDS_PER_GROUP = WORDS_PER_GROUP, SUBGROUP = SUBGROUP, IS_MOE = true, USE_Q8_1_ACTIVATION = false, HAS_PACKED_DOT4 = false, USE_TEXEL_BUFFER = false, PACKED_SB = PACKED_SB

@compute @workgroup_size(WORKGROUP_SIZE)
fn gather_qmv_4bit_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32,
    @builtin(subgroup_size) sg_size: u32
//!endif
) {
    let out_row = wid.x;
    let k_idx = wid.y;
    let has_lsb_delta_mask = (params.top_k >> 8u) & 0xFFu;
    let active_top_k = select(params.top_k, params.top_k & 0xFFu, has_lsb_delta_mask != 0u);
    let valid_row = (out_row < params.out_features) && (k_idx < active_top_k);
    let tid = lid.x;

    let guard = evaluate_moe_window(out_row, k_idx, valid_row);

//!if SUBGROUP
    let total = qgemv_reduce_moe_row(guard, out_row, tid, lane_id, sg_size);
//!else
    let total = qgemv_reduce_moe_row(guard, out_row, tid);
//!endif

    if (tid == 0u) {
        let lsb_weight = select(
            Scalar(1.0),
            Scalar(reconstruct_plane_split_u4(3u, 3u, k_idx, has_lsb_delta_mask) / 15.0),
            has_lsb_delta_mask != 0u && ((has_lsb_delta_mask >> k_idx) & 1u) == 0u
        );
        store_moe_row_output(guard, k_idx * params.out_features + out_row, total * lsb_weight);
    }
}

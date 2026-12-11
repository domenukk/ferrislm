/*! ---
name: gather_qmm_swiglu
description: "MoE Batch Expert Deduplication & Fused Gate+Up+SwiGLU Kernel (L110.B.2)"
types:
  - Scalar = enum(f32, f16)
params:
  - WORKGROUP_SIZE = u32
  - QUANT_GROUP_SIZE = u32
  - MAX_M = u32
  - PACKED_SB = bool := false
test-matrix:
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, MAX_M: 8 }
  - { Scalar: f16, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, MAX_M: 8 }
  - { Scalar: f32, WORKGROUP_SIZE: 64, QUANT_GROUP_SIZE: 64, MAX_M: 8, PACKED_SB: true }
--- */

//!include "./include/common.tmpl.wgsl" with Scalar = Scalar

const NIBBLES_PER_WORD: u32 = 8u;
const NIBBLE_BITS: u32 = 4u;
const NIBBLE_MASK: u32 = 0xFu;

@group(0) @binding(0) var<storage, read> in_x: array<Scalar>;

//!include "./include/moe_gather_params.tmpl.wgsl"

@group(0) @binding(4) var<storage, read> gate_up_w_q: array<u32>;
//!if PACKED_SB
@group(0) @binding(5) var<storage, read> gate_up_packed_sb: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_inter: array<Scalar>;
//!else
@group(0) @binding(5) var<storage, read> gate_up_scales: array<Scalar>;
@group(0) @binding(6) var<storage, read> gate_up_biases: array<Scalar>;
@group(0) @binding(7) var<storage, read_write> out_inter: array<Scalar>;
//!endif

fn swiglu_load_sb(g_idx: u32) -> vec2<f32> {
//!if PACKED_SB
    let sb = gate_up_packed_sb[g_idx];
    return vec2<f32>(bitcast<f32>(sb << 16u), bitcast<f32>(sb & 0xFFFF0000u));
//!else
    return vec2<f32>(f32(gate_up_scales[g_idx]), f32(gate_up_biases[g_idx]));
//!endif
}

// Single shared reduction tile reused sequentially for gate then up (halves workgroup storage
// from 4,096 B to 2,048 B at MAX_M=8, WORKGROUP_SIZE=64; L192.A).
var<workgroup> wg_acc: array<f32, MAX_M * WORKGROUP_SIZE>;
var<workgroup> wg_b_start: u32;
var<workgroup> wg_b_end: u32;

/// Evaluates 1 workgroup per `(col_tile = wid.x, unique_expert_idx = wid.y)`, loading both `gate`
/// and `up` 4-bit weights for `unique_experts[u]` once into registers per token-bucket chunk and
/// fusing `SiLU(gate_dot) * up_dot` directly into `out_inter[token_slot, col]`.
@compute @workgroup_size(WORKGROUP_SIZE)
fn gather_qmm_swiglu_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let col = wid.x;
    let u = wid.y;
    let valid_wg = (col < params.out_features) && (u < params.num_unique_experts);
    let tid = lid.x;

    let in_feat = params.in_features;
    let words_per_row = in_feat / NIBBLES_PER_WORD;
    let groups_per_row = in_feat / QUANT_GROUP_SIZE;

    let total_rows = params.num_experts * params.out_features;
    let up_words_offset = total_rows * words_per_row;
    let up_groups_offset = total_rows * groups_per_row;

    let expert_id = select(0u, unique_experts[u], valid_wg);
    if (tid == 0u) {
        wg_b_start = select(0u, bucket_offsets[u], valid_wg);
        wg_b_end = select(0u, bucket_offsets[u + 1u], valid_wg);
    }
    let b_start = workgroupUniformLoad(&wg_b_start);
    let b_end = workgroupUniformLoad(&wg_b_end);
    let expert_row = expert_id * params.out_features + col;

    var chunk_pos = b_start;
    while (chunk_pos < b_end) {
        let m_count = min(MAX_M, b_end - chunk_pos);
        var gate_acc: array<f32, MAX_M>;
        var up_acc: array<f32, MAX_M>;
        for (var m = 0u; m < MAX_M; m = m + 1u) {
            gate_acc[m] = 0.0;
            up_acc[m] = 0.0;
        }

        if (valid_wg) {
            for (var w_idx = tid; w_idx < words_per_row; w_idx = w_idx + WORKGROUP_SIZE) {
                let col_base = w_idx * NIBBLES_PER_WORD;
                let g_idx = expert_row * groups_per_row + (col_base / QUANT_GROUP_SIZE);
                let g_sb = swiglu_load_sb(g_idx);
                let g_scale = g_sb.x;
                let g_bias = g_sb.y;
                let g_packed = gate_up_w_q[expert_row * words_per_row + w_idx];

                let u_idx = up_groups_offset + g_idx;
                let u_sb = swiglu_load_sb(u_idx);
                let u_scale = u_sb.x;
                let u_bias = u_sb.y;
                let u_packed = gate_up_w_q[up_words_offset + expert_row * words_per_row + w_idx];

                for (var nib = 0u; nib < NIBBLES_PER_WORD; nib = nib + 1u) {
                    let shift = nib * NIBBLE_BITS;
                    let g_q = f32((g_packed >> shift) & NIBBLE_MASK);
                    let g_w = g_q * g_scale + g_bias;

                    let u_q = f32((u_packed >> shift) & NIBBLE_MASK);
                    let u_w = u_q * u_scale + u_bias;

                    let in_col = col_base + nib;
                    for (var m = 0u; m < m_count; m = m + 1u) {
                        let token_slot = token_slot_indices[chunk_pos + m];
                        let token_idx = token_slot / params.top_k;
                        let x_val = f32(in_x[token_idx * in_feat + in_col]);
                        gate_acc[m] = gate_acc[m] + x_val * g_w;
                        up_acc[m] = up_acc[m] + x_val * u_w;
                    }
                }
            }
        }

        for (var m = 0u; m < m_count; m = m + 1u) {
            wg_acc[m * WORKGROUP_SIZE + tid] = gate_acc[m];
        }
        workgroupBarrier();

        var gate_sums: array<f32, MAX_M>;
        for (var m = 0u; m < MAX_M; m = m + 1u) {
            gate_sums[m] = 0.0;
        }
        if (valid_wg && tid == 0u) {
            for (var m = 0u; m < m_count; m = m + 1u) {
                var gate_sum: f32 = 0.0;
                for (var lane = 0u; lane < WORKGROUP_SIZE; lane = lane + 1u) {
                    gate_sum = gate_sum + wg_acc[m * WORKGROUP_SIZE + lane];
                }
                gate_sums[m] = gate_sum;
            }
        }
        workgroupBarrier();

        for (var m = 0u; m < m_count; m = m + 1u) {
            wg_acc[m * WORKGROUP_SIZE + tid] = up_acc[m];
        }
        workgroupBarrier();

        if (valid_wg && tid == 0u) {
            for (var m = 0u; m < m_count; m = m + 1u) {
                var up_sum: f32 = 0.0;
                for (var lane = 0u; lane < WORKGROUP_SIZE; lane = lane + 1u) {
                    up_sum = up_sum + wg_acc[m * WORKGROUP_SIZE + lane];
                }
                let swiglu = silu_f32(gate_sums[m]) * up_sum;
                let token_slot = token_slot_indices[chunk_pos + m];
                out_inter[token_slot * params.out_features + col] = Scalar(swiglu);
            }
        }
        workgroupBarrier();

        chunk_pos = chunk_pos + m_count;
    }
}

/// Fused self-hosted MoE `gather_qmm_swiglu` + `w_down` entry point (`Track L120.G.2`).
///
/// Computes `w_gate` and `w_up` dot products per routed expert in registers, applies
/// `silu(gate) * up` in registers (`0` bytes of intermediate global VRAM writes), and
/// accumulates `w_down * swiglu` directly into the output hidden activation buffer.
@compute @workgroup_size(WORKGROUP_SIZE)
fn gather_qmm_swiglu_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let token_idx = wid.y;
    let out_col = wid.x * WORKGROUP_SIZE + lid.x;
    if (token_idx >= params.num_tokens || out_col >= params.in_features) {
        return;
    }

    let in_feat = params.in_features;
    let inter_feat = params.out_features;
    let words_per_row = in_feat / NIBBLES_PER_WORD;
    let groups_per_row = in_feat / QUANT_GROUP_SIZE;
    let total_rows = params.num_experts * inter_feat;
    let up_words_offset = total_rows * words_per_row;
    let down_words_offset = 2u * total_rows * words_per_row;
    let up_groups_offset = total_rows * groups_per_row;
    let down_groups_offset = 2u * total_rows * groups_per_row;

    var w_down_total: f32 = 0.0;

    for (var slot: u32 = 0u; slot < params.top_k; slot = slot + 1u) {
        let route_idx = token_idx * params.top_k + slot;
        let expert_id = unique_experts[route_idx];
        let route_weight = bitcast<f32>(token_slot_indices[route_idx]);

        for (var j: u32 = 0u; j < inter_feat; j = j + 1u) {
            let expert_row = expert_id * inter_feat + j;
            var w_gate_dot: f32 = 0.0;
            var w_up_dot: f32 = 0.0;

            for (var w_idx: u32 = 0u; w_idx < words_per_row; w_idx = w_idx + 1u) {
                let col_base = w_idx * NIBBLES_PER_WORD;
                let g_idx = expert_row * groups_per_row + (col_base / QUANT_GROUP_SIZE);
                let g_sb = swiglu_load_sb(g_idx);
                let g_scale = g_sb.x;
                let g_bias = g_sb.y;
                let w_gate_packed = gate_up_w_q[expert_row * words_per_row + w_idx];

                let u_idx = up_groups_offset + g_idx;
                let u_sb = swiglu_load_sb(u_idx);
                let u_scale = u_sb.x;
                let u_bias = u_sb.y;
                let w_up_packed = gate_up_w_q[up_words_offset + expert_row * words_per_row + w_idx];

                for (var nib: u32 = 0u; nib < NIBBLES_PER_WORD; nib = nib + 1u) {
                    let shift = nib * NIBBLE_BITS;
                    let w_gate = f32((w_gate_packed >> shift) & NIBBLE_MASK) * g_scale + g_bias;
                    let w_up = f32((w_up_packed >> shift) & NIBBLE_MASK) * u_scale + u_bias;
                    let x_val = f32(in_x[token_idx * in_feat + col_base + nib]);
                    w_gate_dot = fma(w_gate, x_val, w_gate_dot);
                    w_up_dot = fma(w_up, x_val, w_up_dot);
                }
            }

            // Register-resident silu(gate) * up fusion before w_down accumulation.
            let gate = w_gate_dot;
            let up = w_up_dot;
            let swiglu_reg = route_weight * (silu_f32(gate) * up);

            let down_word_idx = down_words_offset + expert_row * words_per_row + (out_col / NIBBLES_PER_WORD);
            let down_group_idx = down_groups_offset + expert_row * groups_per_row + (out_col / QUANT_GROUP_SIZE);
            let down_shift = (out_col % NIBBLES_PER_WORD) * NIBBLE_BITS;
            let w_down_q = f32((gate_up_w_q[down_word_idx] >> down_shift) & NIBBLE_MASK);
            let down_sb = swiglu_load_sb(down_group_idx);
            let w_down = w_down_q * down_sb.x + down_sb.y;
            w_down_total = fma(w_down, swiglu_reg, w_down_total);
        }
    }

    out_inter[token_idx * in_feat + out_col] = Scalar(w_down_total);
}


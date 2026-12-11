/*! ---
name: metal_moe_qmv
description: "Apple Metal MSL 128B-coalesced uint 4-bit single-token MoE gather QMV and fused SwiGLU/ClampedSwiGLU down-projection supporting both flat/banked stacked packed_sb and streamed SlotPool."
params:
  - IS_SWIGLU_DOWN = bool := false
  - CLAMP_SWIGLU = bool := false
  - ROWS_PER_SG = u32 enum(4, 8) := 4
test-matrix:
  - { IS_SWIGLU_DOWN: false, CLAMP_SWIGLU: false, ROWS_PER_SG: 4 }
  - { IS_SWIGLU_DOWN: true, CLAMP_SWIGLU: false, ROWS_PER_SG: 4 }
  - { IS_SWIGLU_DOWN: true, CLAMP_SWIGLU: true, ROWS_PER_SG: 4 }
--- */
#include <metal_stdlib>
using namespace metal;

//!include "./include/metal_q4_decode_common.tmpl.metal"

constant uint MMOE_NUM_SG = 2u;

struct MetalMoeQmvParams {
    uint out_features;
    uint in_features;
//!if !IS_SWIGLU_DOWN
    uint top_k;
//!endif
    uint num_experts;
    uint slot_stride_words;
    uint proj_w_offset_words;
    uint proj_s_offset_bytes;
    uint proj_b_offset_bytes;
    uint window_base_slot;
    uint window_slot_count;
    uint overflow_slot_idx;
//!if IS_SWIGLU_DOWN
    float swiglu_limit;
    uint reserved_align;
//!endif
};

kernel void metal_moe_qmv_kernel(
//!if IS_SWIGLU_DOWN
    device const float4* gate [[buffer(0)]],
    device const float4* up [[buffer(1)]],
    device const uint* expert_indices [[buffer(2)]],
    device const uint* w_q [[buffer(3)]],
    device const uint* packed_sb [[buffer(4)]],
    device float* out_y [[buffer(5)]],
    constant MetalMoeQmvParams& params [[buffer(6)]],
//!else
    device const float4* in_x [[buffer(0)]],
    device const uint* expert_indices [[buffer(1)]],
    device const uint* w_q [[buffer(2)]],
    device const uint* packed_sb [[buffer(3)]],
    device float* out_y [[buffer(4)]],
    constant MetalMoeQmvParams& params [[buffer(5)]],
//!endif
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 wid [[threadgroup_position_in_grid]]
) {
    const uint out_feat = params.out_features & 0x7FFFFFFFu;
    const bool accumulate = (params.out_features & 0x80000000u) != 0u;
    const uint k_idx = wid.y;
    const uint row0 = (wid.x * MMOE_NUM_SG + sg_id) * ROWS_PER_SG;
    if (row0 >= out_feat) {
        return;
    }
//!if !IS_SWIGLU_DOWN
    if (k_idx >= params.top_k) {
        return;
    }
//!endif

    const uint expert_id = expert_indices[k_idx];
    const uint first_expert = expert_indices[0u];
    const bool is_slot_pool = params.slot_stride_words > 0u;
    const bool is_windowed = is_slot_pool || (params.window_slot_count > 0u);
    const uint window_end = params.window_base_slot + params.window_slot_count;
    const uint slot_idx =
        (expert_id >= params.window_base_slot) ? (expert_id - params.window_base_slot) : 0u;
    const bool is_duplicate_padding = (k_idx > 0u) && (expert_id == first_expert);
    const bool within_window =
        (expert_id >= params.window_base_slot)
        && (expert_id < window_end)
        && (expert_id < params.overflow_slot_idx);
    const bool within_stack = expert_id < params.num_experts;
    const bool in_bound_range =
        (!is_duplicate_padding) && (is_windowed ? within_window : within_stack);

    const uint valid_rows = min(ROWS_PER_SG, out_feat - row0);
    const uint out_base = k_idx * out_feat + row0;

    if (!in_bound_range) {
        if (!accumulate
            && (is_duplicate_padding || (expert_id >= params.overflow_slot_idx))
            && (lane == 0u))
        {
            for (uint r = 0u; r < valid_rows; ++r) {
                out_y[out_base + r] = 0.0f;
            }
        }
        return;
    }

    const uint in_feat = params.in_features;
    const uint num_u1 = in_feat >> 3u;
    const uint num_groups = in_feat >> 6u;
//!if IS_SWIGLU_DOWN
    const uint in_vec4_offset = (k_idx * in_feat) >> 2u;
//!endif

    float acc[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        acc[r] = 0.0f;
    }

    if (!is_slot_pool) {
        const uint flat_local_expert = (params.window_slot_count > 0u) ? slot_idx : expert_id;
        const ulong expert_row0 = ulong(flat_local_expert) * ulong(out_feat) + ulong(row0);
        device const uint* wp = w_q + expert_row0 * ulong(num_u1);
        device const uint* sp = packed_sb + expert_row0 * ulong(num_groups);

        if (valid_rows == ROWS_PER_SG) {
            for (uint u1 = lane; u1 < num_u1; u1 += 32u) {
//!if IS_SWIGLU_DOWN
                const uint v_base = in_vec4_offset + (u1 << 1u);
//!if CLAMP_SWIGLU
                const float lim = params.swiglu_limit;
                float4 a0 = q4_clamped_swiglu_f4(gate[v_base], up[v_base], lim);
                float4 a1 = q4_clamped_swiglu_f4(gate[v_base + 1u], up[v_base + 1u], lim);
//!else
                float4 a0 = q4_silu_f4(gate[v_base]) * up[v_base];
                float4 a1 = q4_silu_f4(gate[v_base + 1u]) * up[v_base + 1u];
//!endif
//!else
                const uint v_base = u1 << 1u;
                float4 a0 = in_x[v_base];
                float4 a1 = in_x[v_base + 1u];
//!endif
                const float4 s4 = a0 + a1;
                const float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
                a0 *= Q4_POW2_SCALE;
                a1 *= Q4_POW2_SCALE;
                const uint g = u1 >> 3u;
                #pragma unroll
                for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                    const uint w = wp[r * num_u1 + u1];
                    const float2 sb = q4_unpack_bf16x2(sp[r * num_groups + g]);
                    acc[r] = fma(sb.x, q4_dot_u32_prescaled(w, a0, a1), fma(sb.y, x_sum, acc[r]));
                }
            }
        } else {
            for (uint u1 = lane; u1 < num_u1; u1 += 32u) {
//!if IS_SWIGLU_DOWN
                const uint v_base = in_vec4_offset + (u1 << 1u);
//!if CLAMP_SWIGLU
                const float lim = params.swiglu_limit;
                float4 a0 = q4_clamped_swiglu_f4(gate[v_base], up[v_base], lim);
                float4 a1 = q4_clamped_swiglu_f4(gate[v_base + 1u], up[v_base + 1u], lim);
//!else
                float4 a0 = q4_silu_f4(gate[v_base]) * up[v_base];
                float4 a1 = q4_silu_f4(gate[v_base + 1u]) * up[v_base + 1u];
//!endif
//!else
                const uint v_base = u1 << 1u;
                float4 a0 = in_x[v_base];
                float4 a1 = in_x[v_base + 1u];
//!endif
                const float4 s4 = a0 + a1;
                const float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
                a0 *= Q4_POW2_SCALE;
                a1 *= Q4_POW2_SCALE;
                const uint g = u1 >> 3u;
                for (uint r = 0u; r < valid_rows; ++r) {
                    const uint w = wp[r * num_u1 + u1];
                    const float2 sb = q4_unpack_bf16x2(sp[r * num_groups + g]);
                    acc[r] = fma(sb.x, q4_dot_u32_prescaled(w, a0, a1), fma(sb.y, x_sum, acc[r]));
                }
            }
        }
    } else {
        device const uint* slot_ptr = w_q + ulong(slot_idx) * ulong(params.slot_stride_words);
        device const uint* wp = slot_ptr + params.proj_w_offset_words + row0 * num_u1;
        const uint row0_s_byte = params.proj_s_offset_bytes + row0 * num_groups * 2u;
        const uint row0_b_byte = params.proj_b_offset_bytes + row0 * num_groups * 2u;
        const uint sb_byte_stride = num_groups * 2u;

        for (uint u1 = lane; u1 < num_u1; u1 += 32u) {
//!if IS_SWIGLU_DOWN
            const uint v_base = in_vec4_offset + (u1 << 1u);
//!if CLAMP_SWIGLU
            const float lim = params.swiglu_limit;
            float4 a0 = q4_clamped_swiglu_f4(gate[v_base], up[v_base], lim);
            float4 a1 = q4_clamped_swiglu_f4(gate[v_base + 1u], up[v_base + 1u], lim);
//!else
            float4 a0 = q4_silu_f4(gate[v_base]) * up[v_base];
            float4 a1 = q4_silu_f4(gate[v_base + 1u]) * up[v_base + 1u];
//!endif
//!else
            const uint v_base = u1 << 1u;
            float4 a0 = in_x[v_base];
            float4 a1 = in_x[v_base + 1u];
//!endif
            const float4 s4 = a0 + a1;
            const float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
            a0 *= Q4_POW2_SCALE;
            a1 *= Q4_POW2_SCALE;
            const uint g_byte = (u1 >> 3u) * 2u;
            for (uint r = 0u; r < valid_rows; ++r) {
                const uint w = wp[r * num_u1 + u1];
                const uint s_byte = row0_s_byte + r * sb_byte_stride + g_byte;
                const uint b_byte = row0_b_byte + r * sb_byte_stride + g_byte;
                const float scale = q4_unpack_bf16_at_byte(slot_ptr[s_byte >> 2u], s_byte);
                const float bias = q4_unpack_bf16_at_byte(slot_ptr[b_byte >> 2u], b_byte);
                acc[r] = fma(scale, q4_dot_u32_prescaled(w, a0, a1), fma(bias, x_sum, acc[r]));
            }
        }
    }

    if (valid_rows == ROWS_PER_SG) {
        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            const float total = simd_sum(acc[r]);
            if (lane == 0u) {
                const uint out_idx = out_base + r;
                out_y[out_idx] = accumulate ? (out_y[out_idx] + total) : total;
            }
        }
    } else {
        for (uint r = 0u; r < valid_rows; ++r) {
            const float total = simd_sum(acc[r]);
            if (lane == 0u) {
                const uint out_idx = out_base + r;
                out_y[out_idx] = accumulate ? (out_y[out_idx] + total) : total;
            }
        }
    }
}

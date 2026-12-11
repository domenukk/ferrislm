/*! ---
name: metal_f32_gemv
description: "Apple Metal MSL float4-coalesced zero-barrier simd_sum FP32 GEMV for single-token MoE router logits (MODE=0) and batched LoRA down-projection (MODE=1)."
params:
  - MODE = u32 enum(0, 1) := 0
test-matrix:
  - { MODE: 0 }
  - { MODE: 1 }
--- */
#include <metal_stdlib>
using namespace metal;

constant uint MF32_NUM_SG = 4u;
constant uint MF32_ROWS_PER_SG = 2u;

//!if MODE == 0
struct MetalF32GemvParams {
    uint hidden_dim;
    float routed_scaling;
    uint topk_group;
    float router_denom_eps;
    uint slot_base;
    uint num_experts;
    uint is_softmax;
    uint top_k;
};
//!else
struct MetalF32GemvParams {
    uint in_features;
    uint total_rank_rows;
    uint out_offset;
    uint max_out_elems;
};
//!endif

kernel void metal_f32_gemv_kernel(
    device const float* in_x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out_y [[buffer(2)]],
    constant MetalF32GemvParams& params [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 wid [[threadgroup_position_in_grid]]
) {
//!if MODE == 0
    const uint in_dim = params.hidden_dim;
    const uint out_rows = params.num_experts;
    const uint out_offset = 0u;
    const uint max_out = out_rows;
//!else
    const uint in_dim = params.in_features;
    const uint out_rows = params.total_rank_rows;
    const uint out_offset = params.out_offset;
    const uint max_out = params.max_out_elems;
//!endif

    const uint row0 = (wid.x * MF32_NUM_SG + sg_id) * MF32_ROWS_PER_SG;
    if (row0 >= out_rows) {
        return;
    }
    const bool has_row1 = (row0 + 1u) < out_rows;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const uint vec4_end = in_dim >> 2u;

    if ((in_dim & 3u) == 0u) {
        device const float4* x4 = reinterpret_cast<device const float4*>(in_x);
        device const float4* w0 = reinterpret_cast<device const float4*>(weight) + ulong(row0) * ulong(vec4_end);
        device const float4* w1 = w0 + ulong(vec4_end);
        if (has_row1) {
            for (uint k4 = lane; k4 < vec4_end; k4 += 32u) {
                const float4 xv = x4[k4];
                acc0 += dot(w0[k4], xv);
                acc1 += dot(w1[k4], xv);
            }
        } else {
            for (uint k4 = lane; k4 < vec4_end; k4 += 32u) {
                acc0 += dot(w0[k4], x4[k4]);
            }
        }
    } else {
        device const float* w0 = weight + ulong(row0) * ulong(in_dim);
        device const float* w1 = w0 + ulong(in_dim);
        if (has_row1) {
            for (uint k = lane; k < in_dim; k += 32u) {
                const float xv = in_x[k];
                acc0 = fma(w0[k], xv, acc0);
                acc1 = fma(w1[k], xv, acc1);
            }
        } else {
            for (uint k = lane; k < in_dim; k += 32u) {
                acc0 = fma(w0[k], in_x[k], acc0);
            }
        }
    }

    const float sum0 = simd_sum(acc0);
    const float sum1 = simd_sum(acc1);
    if (lane == 0u) {
        const uint dst0 = out_offset + row0;
        if (dst0 < max_out) {
            out_y[dst0] = sum0;
        }
        if (has_row1) {
            const uint dst1 = dst0 + 1u;
            if (dst1 < max_out) {
                out_y[dst1] = sum1;
            }
        }
    }
}

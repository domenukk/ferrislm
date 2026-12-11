/*! ---
name: metal_mla_kv_b_lora
description: "Apple Metal MSL fused multi-head MLA kv_b LoRA delta kernels (MODE=0: AbsorbQ adds scale * (q_nope[h] @ B_K[h]) @ A to q_absorbed[h]; MODE=1: ValueOut adds scale * B_V[h] @ (A @ c_weighted[h]) to attn_out[h]), collapsing 32 serial single-head dispatches per phase into 1 multi-head dispatch with SRAM intermediate z."
params:
  - MODE = u32 enum(0, 1) := 0
test-matrix:
  - { MODE: 0 }
  - { MODE: 1 }
--- */
#include <metal_stdlib>
using namespace metal;

constant uint MLA_LORA_TG_THREADS = 128u;
constant uint MLA_LORA_NUM_SG = 4u;
constant uint MLA_LORA_MAX_RANK = 64u;

struct MetalMlaKvBLoraParams {
    uint num_heads;
    uint qk_head_dim;
    uint inner_dim;
    uint kv_lora_rank;
    uint latent_cache_dim;
    uint rank;
    uint b_stride_elems;
    float scale;
};

kernel void metal_mla_kv_b_lora_kernel(
//!if MODE == 0
    device const float4* q_full4 [[buffer(0)]],
    device const float4* b_k_t4 [[buffer(1)]],
    device const float4* a_t4 [[buffer(2)]],
    device float* q_absorbed [[buffer(3)]],
    constant MetalMlaKvBLoraParams& params [[buffer(4)]],
//!else
    device const float4* c_weighted4 [[buffer(0)]],
    device const float4* a_mat4 [[buffer(1)]],
    device const float4* b_v4 [[buffer(2)]],
    device float* attn_out [[buffer(3)]],
    constant MetalMlaKvBLoraParams& params [[buffer(4)]],
//!endif
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 wid [[threadgroup_position_in_grid]]
) {
    const uint h = wid.x;
    const uint rank = params.rank;
    if (h >= params.num_heads || rank == 0u || rank > MLA_LORA_MAX_RANK) {
        return;
    }

    threadgroup float sh_z[MLA_LORA_MAX_RANK];
    const uint rank4 = rank >> 2u;

//!if MODE == 0
    // Phase 1: z[r] = dot(q_nope[h, 0..inner_dim], b_k_t[h, r, 0..inner_dim])
    const uint nope4 = params.inner_dim >> 2u;
    const uint q_head4 = (h * params.qk_head_dim) >> 2u;
    const uint bk_head4 = (h * params.b_stride_elems) >> 2u;
    for (uint r = sg_id; r < rank; r += MLA_LORA_NUM_SG) {
        const uint bk_row4 = bk_head4 + r * nope4;
        float acc = 0.0f;
        for (uint k4 = lane; k4 < nope4; k4 += 32u) {
            acc += dot(q_full4[q_head4 + k4], b_k_t4[bk_row4 + k4]);
        }
        const float z_r = simd_sum(acc);
        if (lane == 0u) {
            sh_z[r] = z_r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: q_absorbed[h, c] += scale * dot(z[0..rank], a_t[c, 0..rank])
    const uint out_base = h * params.latent_cache_dim;
    for (uint c = tid; c < params.kv_lora_rank; c += MLA_LORA_TG_THREADS) {
        const uint at_row4 = c * rank4;
        float acc = 0.0f;
        for (uint r4 = 0u; r4 < rank4; ++r4) {
            const uint r0 = r4 << 2u;
            const float4 zv = float4(sh_z[r0], sh_z[r0 + 1u], sh_z[r0 + 2u], sh_z[r0 + 3u]);
            acc += dot(zv, a_t4[at_row4 + r4]);
        }
        q_absorbed[out_base + c] = fma(params.scale, acc, q_absorbed[out_base + c]);
    }
//!else
    // Phase 1: z[r] = dot(c_weighted[h, 0..kv_lora_rank], a_mat[r, 0..kv_lora_rank])
    const uint kv4 = params.kv_lora_rank >> 2u;
    const uint c_head4 = h * kv4;
    for (uint r = sg_id; r < rank; r += MLA_LORA_NUM_SG) {
        const uint a_row4 = r * kv4;
        float acc = 0.0f;
        for (uint k4 = lane; k4 < kv4; k4 += 32u) {
            acc += dot(c_weighted4[c_head4 + k4], a_mat4[a_row4 + k4]);
        }
        const float z_r = simd_sum(acc);
        if (lane == 0u) {
            sh_z[r] = z_r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: attn_out[h, d] += scale * dot(z[0..rank], b_v[h, d, 0..rank])
    const uint v_dim = params.inner_dim;
    const uint out_base = h * v_dim;
    const uint bv_head4 = (h * params.b_stride_elems) >> 2u;
    for (uint d = tid; d < v_dim; d += MLA_LORA_TG_THREADS) {
        const uint bv_row4 = bv_head4 + d * rank4;
        float acc = 0.0f;
        for (uint r4 = 0u; r4 < rank4; ++r4) {
            const uint r0 = r4 << 2u;
            const float4 zv = float4(sh_z[r0], sh_z[r0 + 1u], sh_z[r0 + 2u], sh_z[r0 + 3u]);
            acc += dot(zv, b_v4[bv_row4 + r4]);
        }
        attn_out[out_base + d] = fma(params.scale, acc, attn_out[out_base + d]);
    }
//!endif
}

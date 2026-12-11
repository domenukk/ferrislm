/*! ---
name: metal_qmv_packed
description: "Apple Metal MSL 128B-coalesced uint 4-bit single-token decode QMV (MODE=0), fused RMSNorm+QMV (MODE=1), fused SwiGLU/GeGLU/ClampedSwiGLU+down_proj (MODE=2), and fused rank-16 QMV+LoRA epilogue (MODE=3) with in-place power-of-2 nibble unpack and hardware simd_sum."
params:
  - MODE = u32 enum(0, 1, 2, 3) := 0
  - TG_THREADS = u32 enum(64, 128) := 64
  - ROWS_PER_SG = u32 enum(4, 8) := 4
  - USE_GEGLU = bool := false
  - CLAMP_SWIGLU = bool := false
test-matrix:
  - { MODE: 0, TG_THREADS: 64, ROWS_PER_SG: 4, USE_GEGLU: false, CLAMP_SWIGLU: false }
  - { MODE: 0, TG_THREADS: 128, ROWS_PER_SG: 4, USE_GEGLU: false, CLAMP_SWIGLU: false }
  - { MODE: 0, TG_THREADS: 64, ROWS_PER_SG: 8, USE_GEGLU: false, CLAMP_SWIGLU: false }
  - { MODE: 1, TG_THREADS: 64, ROWS_PER_SG: 4, USE_GEGLU: false, CLAMP_SWIGLU: false }
  - { MODE: 1, TG_THREADS: 128, ROWS_PER_SG: 4, USE_GEGLU: false, CLAMP_SWIGLU: false }
  - { MODE: 1, TG_THREADS: 64, ROWS_PER_SG: 8, USE_GEGLU: false, CLAMP_SWIGLU: false }
  - { MODE: 2, TG_THREADS: 64, ROWS_PER_SG: 4, USE_GEGLU: false, CLAMP_SWIGLU: false }
  - { MODE: 2, TG_THREADS: 128, ROWS_PER_SG: 4, USE_GEGLU: false, CLAMP_SWIGLU: false }
  - { MODE: 2, TG_THREADS: 64, ROWS_PER_SG: 4, USE_GEGLU: true, CLAMP_SWIGLU: false }
  - { MODE: 2, TG_THREADS: 64, ROWS_PER_SG: 4, USE_GEGLU: false, CLAMP_SWIGLU: true }
  - { MODE: 3, TG_THREADS: 64, ROWS_PER_SG: 4, USE_GEGLU: false, CLAMP_SWIGLU: false }
  - { MODE: 3, TG_THREADS: 128, ROWS_PER_SG: 4, USE_GEGLU: false, CLAMP_SWIGLU: false }
  - { MODE: 3, TG_THREADS: 64, ROWS_PER_SG: 8, USE_GEGLU: false, CLAMP_SWIGLU: false }
--- */
#include <metal_stdlib>
using namespace metal;

//!include "./include/metal_q4_decode_common.tmpl.metal"

constant uint MQMV_NUM_SG = TG_THREADS / 32u;

//!if MODE == 0
struct MetalQmvParams {
    uint out_features;
    uint in_features;
};
//!elif MODE == 1
struct MetalQmvParams {
    uint out_features;
    uint in_features;
    float eps;
};
//!elif MODE == 3
struct MetalQmvParams {
    uint out_features;
    uint in_features;
    float lora_scale;
    uint lora_offset;
};
//!else
struct MetalQmvParams {
    uint out_features;
    uint in_features;
    float clip_alpha;
    uint flags;
//!if CLAMP_SWIGLU
    float swiglu_limit;
    uint reserved_0;
    uint reserved_1;
    uint reserved_2;
//!endif
};
//!endif

//!if MODE == 2
inline void mqmv_write_row(
    device float* out_y,
    device atomic_uint* fire_counter,
    constant MetalQmvParams& params,
    uint row,
    float acc
) {
    const bool has_clip = (params.flags & 1u) != 0u;
    const bool accumulate = (params.flags & 2u) != 0u;
    float y = accumulate ? (out_y[row] + acc) : acc;
    if (has_clip) {
        const float a = params.clip_alpha;
        const bool is_bad = q4_is_non_finite_f32(y);
        if (is_bad || (fabs(y) > a)) {
            atomic_fetch_add_explicit(fire_counter, 1u, memory_order_relaxed);
        }
        y = is_bad ? 0.0f : clamp(y, -a, a);
    }
    out_y[row] = y;
}
//!else
inline void mqmv_write_row(
    device float* out_y,
    bool accumulate,
    uint row,
    float acc
) {
    out_y[row] = accumulate ? (out_y[row] + acc) : acc;
}
//!endif

kernel void metal_qmv_packed_kernel(
//!if MODE == 0
    device const float4* in_x [[buffer(0)]],
    device const uint* w_q [[buffer(1)]],
    device const uint* packed_sb [[buffer(2)]],
    device float* out_y [[buffer(3)]],
    constant MetalQmvParams& params [[buffer(4)]],
//!elif MODE == 1
    device const float4* in_x [[buffer(0)]],
    device const float4* norm_weight [[buffer(1)]],
    device const uint* w_q [[buffer(2)]],
    device const uint* packed_sb [[buffer(3)]],
    device float* out_y [[buffer(4)]],
    constant MetalQmvParams& params [[buffer(5)]],
//!elif MODE == 3
    device const float4* in_x [[buffer(0)]],
    device const uint* w_q [[buffer(1)]],
    device const uint* packed_sb [[buffer(2)]],
    device float* out_y [[buffer(3)]],
    device const float* lora_z [[buffer(4)]],
    device const float4* lora_b4 [[buffer(5)]],
    constant MetalQmvParams& params [[buffer(6)]],
//!else
    device const float4* gate [[buffer(0)]],
    device const float4* up [[buffer(1)]],
    device const uint* w_q [[buffer(2)]],
    device const uint* packed_sb [[buffer(3)]],
    device float* out_y [[buffer(4)]],
    device atomic_uint* fire_counter [[buffer(5)]],
    constant MetalQmvParams& params [[buffer(6)]],
//!endif
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 wid [[threadgroup_position_in_grid]],
    uint3 nwg [[threadgroups_per_grid]]
) {
    const uint out_feat = params.out_features & 0x7FFFFFFFu;
    const uint in_feat = params.in_features;
//!if MODE == 1
    threadgroup float tg_rms[MQMV_NUM_SG];
    const uint in_vec4 = in_feat >> 2u;
    float local_sum_sq = 0.0f;
    for (uint i = tid; i < in_vec4; i += TG_THREADS) {
        const float4 v = in_x[i];
        local_sum_sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, local_sum_sq))));
    }
    const float sg_sum = simd_sum(local_sum_sq);
    if (lane == 0u) {
        tg_rms[sg_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
//!if TG_THREADS == 128
    const float total_sq = (tg_rms[0u] + tg_rms[1u]) + (tg_rms[2u] + tg_rms[3u]);
//!else
    const float total_sq = tg_rms[0u] + tg_rms[1u];
//!endif
    const float inv_rms = rsqrt(total_sq / float(in_feat) + params.eps);
//!else
    (void)tid;
//!endif

    const uint wg_linear = wid.x + wid.y * nwg.x;
    const uint row0 = (wg_linear * MQMV_NUM_SG + sg_id) * ROWS_PER_SG;
    if (row0 >= out_feat) {
        return;
    }

    const uint num_u1 = in_feat >> 3u;
    const uint num_groups = in_feat >> 6u;
    device const uint* wp = w_q + ulong(row0) * ulong(num_u1);
    device const uint* sp = packed_sb + ulong(row0) * ulong(num_groups);

    float acc[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        acc[r] = 0.0f;
    }

    if (row0 + ROWS_PER_SG <= out_feat) {
        for (uint u1 = lane; u1 < num_u1; u1 += 32u) {
            const uint v_base = u1 << 1u;
//!if MODE == 0 || MODE == 3
            float4 a0 = in_x[v_base];
            float4 a1 = in_x[v_base + 1u];
//!elif MODE == 1
            float4 a0 = (in_x[v_base] * inv_rms) * norm_weight[v_base];
            float4 a1 = (in_x[v_base + 1u] * inv_rms) * norm_weight[v_base + 1u];
//!elif CLAMP_SWIGLU
            const float lim = params.swiglu_limit;
            float4 a0 = q4_clamped_swiglu_f4(gate[v_base], up[v_base], lim);
            float4 a1 = q4_clamped_swiglu_f4(gate[v_base + 1u], up[v_base + 1u], lim);
//!elif USE_GEGLU
            float4 a0 = q4_geglu_gate_f4(gate[v_base]) * up[v_base];
            float4 a1 = q4_geglu_gate_f4(gate[v_base + 1u]) * up[v_base + 1u];
//!else
            float4 a0 = q4_silu_f4(gate[v_base]) * up[v_base];
            float4 a1 = q4_silu_f4(gate[v_base + 1u]) * up[v_base + 1u];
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
//!if MODE != 2
        const bool accumulate = (params.out_features & 0x80000000u) != 0u;
//!endif
//!if MODE == 3
        float4 z0 = float4(0.0f);
        float4 z1 = float4(0.0f);
        float4 z2 = float4(0.0f);
        float4 z3 = float4(0.0f);
        if (lane == 0u) {
            const uint z_off = ((params.lora_offset & 0x80000000u) != 0u)
                ? ((row0 / (params.lora_offset & 0x7FFFFFFFu)) * 16u)
                : params.lora_offset;
            device const float* zp = lora_z + z_off;
            z0 = float4(zp[0u], zp[1u], zp[2u], zp[3u]);
            z1 = float4(zp[4u], zp[5u], zp[6u], zp[7u]);
            z2 = float4(zp[8u], zp[9u], zp[10u], zp[11u]);
            z3 = float4(zp[12u], zp[13u], zp[14u], zp[15u]);
        }
//!endif
        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            const float total = simd_sum(acc[r]);
            if (lane == 0u) {
//!if MODE == 2
                mqmv_write_row(out_y, fire_counter, params, row0 + r, total);
//!elif MODE == 3
                const uint b_base = (row0 + r) * 4u;
                const float lora_dot = (dot(z0, lora_b4[b_base]) + dot(z1, lora_b4[b_base + 1u]))
                    + (dot(z2, lora_b4[b_base + 2u]) + dot(z3, lora_b4[b_base + 3u]));
                mqmv_write_row(out_y, accumulate, row0 + r, fma(lora_dot, params.lora_scale, total));
//!else
                mqmv_write_row(out_y, accumulate, row0 + r, total);
//!endif
            }
        }
    } else {
        const uint valid_rows = out_feat - row0;
        for (uint u1 = lane; u1 < num_u1; u1 += 32u) {
            const uint v_base = u1 << 1u;
//!if MODE == 0 || MODE == 3
            float4 a0 = in_x[v_base];
            float4 a1 = in_x[v_base + 1u];
//!elif MODE == 1
            float4 a0 = (in_x[v_base] * inv_rms) * norm_weight[v_base];
            float4 a1 = (in_x[v_base + 1u] * inv_rms) * norm_weight[v_base + 1u];
//!elif CLAMP_SWIGLU
            const float lim = params.swiglu_limit;
            float4 a0 = q4_clamped_swiglu_f4(gate[v_base], up[v_base], lim);
            float4 a1 = q4_clamped_swiglu_f4(gate[v_base + 1u], up[v_base + 1u], lim);
//!elif USE_GEGLU
            float4 a0 = q4_geglu_gate_f4(gate[v_base]) * up[v_base];
            float4 a1 = q4_geglu_gate_f4(gate[v_base + 1u]) * up[v_base + 1u];
//!else
            float4 a0 = q4_silu_f4(gate[v_base]) * up[v_base];
            float4 a1 = q4_silu_f4(gate[v_base + 1u]) * up[v_base + 1u];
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
//!if MODE != 2
        const bool accumulate = (params.out_features & 0x80000000u) != 0u;
//!endif
//!if MODE == 3
        float4 z0 = float4(0.0f);
        float4 z1 = float4(0.0f);
        float4 z2 = float4(0.0f);
        float4 z3 = float4(0.0f);
        if (lane == 0u) {
            const uint z_off = ((params.lora_offset & 0x80000000u) != 0u)
                ? ((row0 / (params.lora_offset & 0x7FFFFFFFu)) * 16u)
                : params.lora_offset;
            device const float* zp = lora_z + z_off;
            z0 = float4(zp[0u], zp[1u], zp[2u], zp[3u]);
            z1 = float4(zp[4u], zp[5u], zp[6u], zp[7u]);
            z2 = float4(zp[8u], zp[9u], zp[10u], zp[11u]);
            z3 = float4(zp[12u], zp[13u], zp[14u], zp[15u]);
        }
//!endif
        for (uint r = 0u; r < valid_rows; ++r) {
            const float total = simd_sum(acc[r]);
            if (lane == 0u) {
//!if MODE == 2
                mqmv_write_row(out_y, fire_counter, params, row0 + r, total);
//!elif MODE == 3
                const uint b_base = (row0 + r) * 4u;
                const float lora_dot = (dot(z0, lora_b4[b_base]) + dot(z1, lora_b4[b_base + 1u]))
                    + (dot(z2, lora_b4[b_base + 2u]) + dot(z3, lora_b4[b_base + 3u]));
                mqmv_write_row(out_y, accumulate, row0 + r, fma(lora_dot, params.lora_scale, total));
//!else
                mqmv_write_row(out_y, accumulate, row0 + r, total);
//!endif
            }
        }
    }
}

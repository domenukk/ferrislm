/*! ---
name: metal_kda_decode_fused
description: "Apple Metal MSL fused single-token KDA decode step (short_conv1d + Q/K norm + decay/beta gating + 128-bit float4 recurrent delta rule + rmsnorm_gated) and standalone recurrent+rmsnorm_gated."
params:
  - TG_THREADS = u32 enum(256, 512) := 512
  - FUSED_PROLOGUE = bool := true
test-matrix:
  - { TG_THREADS: 256, FUSED_PROLOGUE: true }
  - { TG_THREADS: 512, FUSED_PROLOGUE: true }
  - { TG_THREADS: 256, FUSED_PROLOGUE: false }
  - { TG_THREADS: 512, FUSED_PROLOGUE: false }
--- */
#include <metal_stdlib>
using namespace metal;

constant uint KDA_NUM_SG = TG_THREADS / 32u;

inline float kda_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float kda_silu(float x) {
    return x * kda_sigmoid(x);
}

//!if FUSED_PROLOGUE
struct KdaDecodeFusedParams {
    uint num_heads;
    float scale;
    float qk_eps;
    float lower_bound;
    float o_norm_eps;
    uint flags;
    uint head_dim;
};

kernel void metal_kda_decode_fused_kernel(
    device const float* in_proj_out [[buffer(0)]],
    device const float4* q_weight4 [[buffer(1)]],
    device float* q_state [[buffer(2)]],
    device const float4* k_weight4 [[buffer(3)]],
    device float* k_state [[buffer(4)]],
    device const float4* v_weight4 [[buffer(5)]],
    device float* v_state [[buffer(6)]],
    device const float* a_log [[buffer(7)]],
    device const float* dt_bias [[buffer(8)]],
    device float4* state_s4 [[buffer(9)]],
    device const float* norm_weight [[buffer(10)]],
    device float* out_y [[buffer(11)]],
    constant KdaDecodeFusedParams& params [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 wid [[threadgroup_position_in_grid]]
) {
    const uint head = wid.x;
    if (head >= params.num_heads) {
        return;
    }

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float sh_v[128];
    threadgroup float sh_decay[128];
    threadgroup float sh_proj[128];
    threadgroup float sh_q_sg[4];
    threadgroup float sh_k_sg[4];
    threadgroup float sh_o_sg[4];
    threadgroup float sh_beta[1];

    const uint proj = params.num_heads * 128u;
    const uint base_idx = head * 128u;

    if (sg_id < 4u) {
        const uint c = base_idx + tid;
        const uint s_base = c * 3u;

        const float4 qw = q_weight4[c];
        const float q_s0 = q_state[s_base];
        const float q_s1 = q_state[s_base + 1u];
        const float q_s2 = q_state[s_base + 2u];
        const float q_cur = in_proj_out[c];
        const float q_conv = kda_silu(
            fma(q_s0, qw.x, fma(q_s1, qw.y, fma(q_s2, qw.z, q_cur * qw.w)))
        );
        sh_q[tid] = q_conv;
        q_state[s_base] = q_s1;
        q_state[s_base + 1u] = q_s2;
        q_state[s_base + 2u] = q_cur;

        const float4 kw = k_weight4[c];
        const float k_s0 = k_state[s_base];
        const float k_s1 = k_state[s_base + 1u];
        const float k_s2 = k_state[s_base + 2u];
        const float k_cur = in_proj_out[proj + c];
        const float k_conv = kda_silu(
            fma(k_s0, kw.x, fma(k_s1, kw.y, fma(k_s2, kw.z, k_cur * kw.w)))
        );
        sh_k[tid] = k_conv;
        k_state[s_base] = k_s1;
        k_state[s_base + 1u] = k_s2;
        k_state[s_base + 2u] = k_cur;

        const float4 vw = v_weight4[c];
        const float v_s0 = v_state[s_base];
        const float v_s1 = v_state[s_base + 1u];
        const float v_s2 = v_state[s_base + 2u];
        const float v_cur = in_proj_out[2u * proj + c];
        const float v_conv = kda_silu(
            fma(v_s0, vw.x, fma(v_s1, vw.y, fma(v_s2, vw.z, v_cur * vw.w)))
        );
        sh_v[tid] = v_conv;
        v_state[s_base] = v_s1;
        v_state[s_base + 1u] = v_s2;
        v_state[s_base + 2u] = v_cur;

        const float sg_q = simd_sum(q_conv * q_conv);
        const float sg_k = simd_sum(k_conv * k_conv);
        if (lane == 0u) {
            sh_q_sg[sg_id] = sg_q;
            sh_k_sg[sg_id] = sg_k;
        }

        const bool compact_f = (params.flags & 8u) != 0u;
        const uint f_idx = compact_f ? (4u * proj + head) : (3u * proj + c);
        const float a = exp(a_log[head]);
        const float g_pre = in_proj_out[f_idx] + dt_bias[c];
        float g_log;
        if ((params.flags & 2u) != 0u) {
            const float sp = (g_pre > 20.0f) ? g_pre : log(1.0f + exp(g_pre));
            g_log = -a * sp;
        } else {
            const float sig = 1.0f / (1.0f + exp(-a * g_pre));
            g_log = params.lower_bound * sig;
        }
        sh_decay[tid] = exp(g_log);

        if (tid == 0u) {
            const uint b_idx = compact_f
                ? (4u * proj + params.num_heads + head)
                : (5u * proj + head);
            sh_beta[0] = kda_sigmoid(in_proj_out[b_idx]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total_q = (sh_q_sg[0] + sh_q_sg[1]) + (sh_q_sg[2] + sh_q_sg[3]);
    const float total_k = (sh_k_sg[0] + sh_k_sg[1]) + (sh_k_sg[2] + sh_k_sg[3]);
    float q_scale;
    float k_scale;
    if ((params.flags & 1u) != 0u) {
        const float dim_f32 = float(params.head_dim);
        const float q_rms = sqrt(total_q / dim_f32 + params.qk_eps);
        const float k_rms = sqrt(total_k / dim_f32 + params.qk_eps);
        q_scale = (params.scale * params.scale) / q_rms;
        k_scale = params.scale / k_rms;
    } else {
        q_scale = params.scale / (sqrt(total_q) + params.qk_eps);
        k_scale = 1.0f / (sqrt(total_k) + params.qk_eps);
    }

    const uint col = lane * 4u;
    const float4 d4 = float4(
        sh_decay[col],
        sh_decay[col + 1u],
        sh_decay[col + 2u],
        sh_decay[col + 3u]
    );
    const float4 k4 = float4(
        sh_k[col],
        sh_k[col + 1u],
        sh_k[col + 2u],
        sh_k[col + 3u]
    ) * k_scale;
    const float4 q4 = float4(
        sh_q[col],
        sh_q[col + 1u],
        sh_q[col + 2u],
        sh_q[col + 3u]
    ) * q_scale;
    const float beta_head = sh_beta[0];

    for (uint r = sg_id; r < 128u; r += KDA_NUM_SG) {
        const uint idx = (base_idx + r) * 32u + lane;
        const float4 s_dec = state_s4[idx] * d4;
        const float ret_v = simd_sum(dot(s_dec, k4));
        const float err = (sh_v[r] - ret_v) * beta_head;
        const float4 s_new = fma(float4(err), k4, s_dec);
        state_s4[idx] = s_new;
        const float proj_r = simd_sum(dot(s_new, q4));
        if (lane == 0u) {
            sh_proj[r] = proj_r;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p_val = 0.0f;
    if (sg_id < 4u) {
        p_val = sh_proj[tid];
        const float p_sg = simd_sum(p_val * p_val);
        if (lane == 0u) {
            sh_o_sg[sg_id] = p_sg;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < 4u) {
        const float sum_sq = (sh_o_sg[0] + sh_o_sg[1]) + (sh_o_sg[2] + sh_o_sg[3]);
        const float rsqrt_val = rsqrt(sum_sq / 128.0f + params.o_norm_eps);
        const uint out_pos = base_idx + tid;
        const float normed = p_val * rsqrt_val * norm_weight[tid];
        const uint g_base = ((params.flags & 8u) != 0u) ? (3u * proj) : (4u * proj);
        const float gate = in_proj_out[g_base + out_pos];
        const float sig = kda_sigmoid(gate);
        const float gate_act = ((params.flags & 4u) != 0u) ? (gate * sig) : sig;
        out_y[out_pos] = normed * gate_act;
    }
}
//!else
struct KdaRecurrent8WarpParams {
    uint num_heads;
    uint head_dim;
    float eps;
    uint use_silu;
};

kernel void metal_kda_decode_fused_kernel(
    device const float4* in_q4 [[buffer(0)]],
    device const float4* in_k4 [[buffer(1)]],
    device const float* in_v [[buffer(2)]],
    device const float4* decay4 [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device float4* state_s4 [[buffer(5)]],
    device const float* norm_weight [[buffer(6)]],
    device const float* in_gate [[buffer(7)]],
    device float* out_y [[buffer(8)]],
    constant KdaRecurrent8WarpParams& params [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 wid [[threadgroup_position_in_grid]]
) {
    const uint head = wid.x;
    if (head >= params.num_heads) {
        return;
    }

    threadgroup float sh_proj[128];
    threadgroup float sh_o_sg[4];

    const uint base_idx = head * 128u;
    const uint vec_idx = head * 32u + lane;
    const float4 d4 = decay4[vec_idx];
    const float4 k4 = in_k4[vec_idx];
    const float4 q4 = in_q4[vec_idx];
    const float beta_head = beta[head];

    for (uint r = sg_id; r < 128u; r += KDA_NUM_SG) {
        const uint idx = (base_idx + r) * 32u + lane;
        const float4 s_dec = state_s4[idx] * d4;
        const float ret_v = simd_sum(dot(s_dec, k4));
        const float err = (in_v[base_idx + r] - ret_v) * beta_head;
        const float4 s_new = fma(float4(err), k4, s_dec);
        state_s4[idx] = s_new;
        const float proj_r = simd_sum(dot(s_new, q4));
        if (lane == 0u) {
            sh_proj[r] = proj_r;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float p_val = 0.0f;
    if (sg_id < 4u) {
        p_val = sh_proj[tid];
        const float p_sg = simd_sum(p_val * p_val);
        if (lane == 0u) {
            sh_o_sg[sg_id] = p_sg;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < 4u) {
        const float sum_sq = (sh_o_sg[0] + sh_o_sg[1]) + (sh_o_sg[2] + sh_o_sg[3]);
        const float rsqrt_val = rsqrt(sum_sq / 128.0f + params.eps);
        const uint out_pos = base_idx + tid;
        const float normed = p_val * rsqrt_val * norm_weight[tid];
        const float gate = in_gate[out_pos];
        const float sig = kda_sigmoid(gate);
        const float gate_act = ((params.use_silu & 1u) != 0u) ? (gate * sig) : sig;
        out_y[out_pos] = normed * gate_act;
    }
}
//!endif

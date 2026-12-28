/*! ---
name: metal_simdgroup_qmm
description: "Apple Silicon 32x32 and 64x64 tiled simdgroup_matrix<half/bfloat/float> 4-bit affine GEMM with FP32 accumulation and Apple A18 (g17) NAX overflow guard (L188.K)."
types:
  - InputScalar = enum(f32, f16, bf16) := f16
params:
  - TILE_M = u32 enum(32, 64) := 32
  - TILE_N = u32 enum(32, 64) := 32
  - TILE_K = u32 := 32
  - PACKED_SB = bool := true
  - NAX_CLAMP_GUARD = bool := true
test-matrix:
  - { InputScalar: f16, TILE_M: 32, TILE_N: 32, TILE_K: 32, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: bf16, TILE_M: 32, TILE_N: 32, TILE_K: 32, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: f32, TILE_M: 32, TILE_N: 32, TILE_K: 32, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: f16, TILE_M: 64, TILE_N: 64, TILE_K: 32, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: bf16, TILE_M: 64, TILE_N: 64, TILE_K: 32, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: f16, TILE_M: 32, TILE_N: 32, TILE_K: 32, PACKED_SB: false, NAX_CLAMP_GUARD: true }
  - { InputScalar: bf16, TILE_M: 64, TILE_N: 64, TILE_K: 32, PACKED_SB: false, NAX_CLAMP_GUARD: true }
  - { InputScalar: f32, TILE_M: 32, TILE_N: 32, TILE_K: 32, PACKED_SB: false, NAX_CLAMP_GUARD: false }
--- */
#include <metal_stdlib>
using namespace metal;

//!assert TILE_M % 8 == 0 : "TILE_M must be a multiple of 8 for simdgroup_matrix"
//!assert TILE_N % 8 == 0 : "TILE_N must be a multiple of 8 for simdgroup_matrix"
//!assert TILE_K % 8 == 0 : "TILE_K must be a multiple of 8 for simdgroup_matrix"
//!assert TILE_K == 32 : "TILE_K must equal 32 for vectorized cooperative staging"

// 4 simdgroups (128 threads) arranged as a 2x2 grid covering TILE_M x TILE_N.
// Every accumulator stays strictly in FP32 (`simdgroup_matrix<float, 8, 8>`) to
// prevent Apple A18 (g17) NAX FP16 overflow on large hidden-state magnitudes (PR #98).
// Padded +8 strides preserve 16-byte alignment while avoiding TG memory bank conflicts.
// `tile_w` is stored row-major `[TILE_N][TILE_W_K_STRIDE]` so each thread unpacks one
// `uint` word (8 contiguous nibbles) with coalesced reads and vectorized hardware
// transpose (`transpose_matrix = true`) in `simdgroup_load`.
constant uint SG_MMA_DIM = 8u;
constant uint NUM_SIMDGROUPS = 4u;
constant uint SG_M_TILES = (TILE_M / 2u) / SG_MMA_DIM;
constant uint SG_N_TILES = (TILE_N / 2u) / SG_MMA_DIM;
constant uint K_MMA_STEPS = TILE_K / SG_MMA_DIM;
constant uint TILE_A_STRIDE = TILE_K + 8u;
constant uint TILE_W_K_STRIDE = TILE_K + 8u;
constant uint NIBBLES_PER_WORD = 8u;
//!if NAX_CLAMP_GUARD
//!match InputScalar
//!case f16
constant float METAL_NAX_HALF_MAX_FINITE = 65504.0f;
//!case bf16
//!case f32
//!endmatch
//!endif

typedef simdgroup_matrix<InputScalar, 8, 8> simdgroup_in8x8;
typedef simdgroup_matrix<float, 8, 8> simdgroup_float8x8;

struct GemmParams {
    uint m;
    uint n;
    uint k;
    uint group_size;
};

struct StagedTiles {
    InputScalar tile_a[TILE_M * TILE_A_STRIDE];
    InputScalar tile_w[TILE_N * TILE_W_K_STRIDE];
};

union TileScratch {
    StagedTiles ab;
    float sg_c[NUM_SIMDGROUPS * SG_MMA_DIM * SG_MMA_DIM];
};

static inline InputScalar nax_guarded_cast(float val) {
//!if NAX_CLAMP_GUARD
    float finite_val = isnan(val) ? 0.0f : val;
//!match InputScalar
//!case f16
    float clamped = clamp(finite_val, -METAL_NAX_HALF_MAX_FINITE, METAL_NAX_HALF_MAX_FINITE);
    return InputScalar(clamped);
//!case bf16
    return InputScalar(finite_val);
//!case f32
    return InputScalar(finite_val);
//!endmatch
//!else
    return InputScalar(val);
//!endif
}

static inline float sanitize_quant_param(float val) {
//!if NAX_CLAMP_GUARD
//!match InputScalar
//!case f16
    return isnan(val) ? 0.0f : clamp(val, -METAL_NAX_HALF_MAX_FINITE, METAL_NAX_HALF_MAX_FINITE);
//!case bf16
    return isfinite(val) ? val : 0.0f;
//!case f32
    return isfinite(val) ? val : 0.0f;
//!endmatch
//!else
    return val;
//!endif
}

static inline InputScalar nax_clamp_dequant(float wv) {
//!if NAX_CLAMP_GUARD
//!match InputScalar
//!case f16
    return InputScalar(clamp(wv, -METAL_NAX_HALF_MAX_FINITE, METAL_NAX_HALF_MAX_FINITE));
//!case bf16
    return InputScalar(wv);
//!case f32
    return InputScalar(wv);
//!endmatch
//!else
    return InputScalar(wv);
//!endif
}

static inline void unpack_word_row_to_tg(
    threadgroup InputScalar* dst,
    uint word,
    float scale,
    float bias
) {
    dst[0] = nax_clamp_dequant(fma(float(word & 0xFu), scale, bias));
    dst[1] = nax_clamp_dequant(fma(float((word >> 4u) & 0xFu), scale, bias));
    dst[2] = nax_clamp_dequant(fma(float((word >> 8u) & 0xFu), scale, bias));
    dst[3] = nax_clamp_dequant(fma(float((word >> 12u) & 0xFu), scale, bias));
    dst[4] = nax_clamp_dequant(fma(float((word >> 16u) & 0xFu), scale, bias));
    dst[5] = nax_clamp_dequant(fma(float((word >> 20u) & 0xFu), scale, bias));
    dst[6] = nax_clamp_dequant(fma(float((word >> 24u) & 0xFu), scale, bias));
    dst[7] = nax_clamp_dequant(fma(float(word >> 28u), scale, bias));
}

static inline void zero_word_row_in_tg(threadgroup InputScalar* dst) {
    dst[0] = InputScalar(0.0f);
    dst[1] = InputScalar(0.0f);
    dst[2] = InputScalar(0.0f);
    dst[3] = InputScalar(0.0f);
    dst[4] = InputScalar(0.0f);
    dst[5] = InputScalar(0.0f);
    dst[6] = InputScalar(0.0f);
    dst[7] = InputScalar(0.0f);
}

kernel void gemm_4bit_simdgroup_tiled_kernel(
    device const float* in_a [[buffer(0)]],
    device const uint* w_q [[buffer(1)]],
//!if PACKED_SB
    device const uint* packed_sb [[buffer(2)]],
    device float* out_c [[buffer(3)]],
    constant GemmParams& params [[buffer(4)]],
//!else
    device const float* scales [[buffer(2)]],
    device const float* biases [[buffer(3)]],
    device float* out_c [[buffer(4)]],
    constant GemmParams& params [[buffer(5)]],
//!endif
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const bool accum = (params.n & 0x80000000u) != 0u;
    const uint n_dim = params.n & 0x7FFFFFFFu;
    const uint tile_row = tg_pos.y * TILE_M;
    const uint tile_col = tg_pos.x * TILE_N;

    if (tile_row >= params.m || tile_col >= n_dim) {
        return;
    }

    const uint sg_row = (sg_id >> 1u) * (TILE_M / 2u);
    const uint sg_col = (sg_id & 1u) * (TILE_N / 2u);
    const uint k_dim = params.k;
    const uint group_size = params.group_size;
    const uint u32_per_row = k_dim >> 3u;
    const bool pow2_group = (group_size & (group_size - 1u)) == 0u;
    const uint group_shift = ctz(group_size);
    const uint groups_per_row = pow2_group ? (k_dim >> group_shift) : (k_dim / group_size);
    const bool shared_tile_group = pow2_group && (group_size >= TILE_K);
    const bool k_aligned4 = (k_dim & 3u) == 0u;

    // 128 threads cooperatively load:
    // - A: 16 rows x 8 float4 vectors per pass (2 passes for 32x32, 4 passes for 64x64).
    // - W: 32 rows x 4 uint words (32 nibbles) per pass (1 pass for 32x32, 2 for 64x64).
    const uint a_row_base = tid >> 3u;
    const uint a_col = (tid & 7u) * 4u;
    const uint w_n_base = tid >> 2u;
    const uint w_kw = tid & 3u;
    const uint w_k_off = w_kw * NIBBLES_PER_WORD;
    const ushort lane_group_root = ushort(lane_id & ~3u);

    threadgroup TileScratch scratch;

    simdgroup_float8x8 acc[SG_M_TILES][SG_N_TILES];
    #pragma unroll
    for (uint mi = 0u; mi < SG_M_TILES; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < SG_N_TILES; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k_base = 0u; k_base < k_dim; k_base += TILE_K) {
        const bool full_k_tile = (k_base + TILE_K <= k_dim);
        const uint a_gk = k_base + a_col;

        #pragma unroll
        for (uint r_off = 0u; r_off < TILE_M; r_off += 16u) {
            const uint lr = r_off + a_row_base;
            const uint gr = tile_row + lr;
            threadgroup InputScalar* a_dst = &scratch.ab.tile_a[lr * TILE_A_STRIDE + a_col];
            if (gr < params.m && full_k_tile && k_aligned4) {
                const float4 v = *reinterpret_cast<device const float4*>(&in_a[gr * k_dim + a_gk]);
                a_dst[0] = nax_guarded_cast(v.x);
                a_dst[1] = nax_guarded_cast(v.y);
                a_dst[2] = nax_guarded_cast(v.z);
                a_dst[3] = nax_guarded_cast(v.w);
            } else if (gr < params.m) {
                const uint row_off = gr * k_dim;
                a_dst[0] = nax_guarded_cast((a_gk < k_dim) ? in_a[row_off + a_gk] : 0.0f);
                a_dst[1] = nax_guarded_cast((a_gk + 1u < k_dim) ? in_a[row_off + a_gk + 1u] : 0.0f);
                a_dst[2] = nax_guarded_cast((a_gk + 2u < k_dim) ? in_a[row_off + a_gk + 2u] : 0.0f);
                a_dst[3] = nax_guarded_cast((a_gk + 3u < k_dim) ? in_a[row_off + a_gk + 3u] : 0.0f);
            } else {
                a_dst[0] = InputScalar(0.0f);
                a_dst[1] = InputScalar(0.0f);
                a_dst[2] = InputScalar(0.0f);
                a_dst[3] = InputScalar(0.0f);
            }
        }

        const uint w_word_idx = (k_base >> 3u) + w_kw;
        const bool w_word_valid = w_word_idx < u32_per_row;
        const uint tile_g_idx = shared_tile_group
            ? (k_base >> group_shift)
            : (pow2_group ? ((k_base + w_k_off) >> group_shift) : ((k_base + w_k_off) / group_size));

        #pragma unroll
        for (uint n_off = 0u; n_off < TILE_N; n_off += 32u) {
            const uint ln = n_off + w_n_base;
            const uint gn = tile_col + ln;
            const bool n_valid = gn < n_dim;
            threadgroup InputScalar* w_dst = &scratch.ab.tile_w[ln * TILE_W_K_STRIDE + w_k_off];

            if (shared_tile_group) {
                float scale = 0.0f;
                float bias = 0.0f;
                if (w_kw == 0u && n_valid && tile_g_idx < groups_per_row) {
                    const uint sb_idx = gn * groups_per_row + tile_g_idx;
//!if PACKED_SB
                    const uint sb = packed_sb[sb_idx];
                    scale = sanitize_quant_param(as_type<float>(sb << 16u));
                    bias = sanitize_quant_param(as_type<float>(sb & 0xFFFF0000u));
//!else
                    scale = sanitize_quant_param(scales[sb_idx]);
                    bias = sanitize_quant_param(biases[sb_idx]);
//!endif
                }
                scale = simd_shuffle(scale, lane_group_root);
                bias = simd_shuffle(bias, lane_group_root);
                if (n_valid && w_word_valid) {
                    const uint word = w_q[gn * u32_per_row + w_word_idx];
                    unpack_word_row_to_tg(w_dst, word, scale, bias);
                } else {
                    zero_word_row_in_tg(w_dst);
                }
            } else if (n_valid && w_word_valid) {
                const uint word = w_q[gn * u32_per_row + w_word_idx];
                if (group_size >= NIBBLES_PER_WORD) {
                    const uint sb_idx = gn * groups_per_row + tile_g_idx;
//!if PACKED_SB
                    const uint sb = packed_sb[sb_idx];
                    const float scale = sanitize_quant_param(as_type<float>(sb << 16u));
                    const float bias = sanitize_quant_param(as_type<float>(sb & 0xFFFF0000u));
//!else
                    const float scale = sanitize_quant_param(scales[sb_idx]);
                    const float bias = sanitize_quant_param(biases[sb_idx]);
//!endif
                    unpack_word_row_to_tg(w_dst, word, scale, bias);
                } else {
                    for (uint nib = 0u; nib < NIBBLES_PER_WORD; ++nib) {
                        const uint gk = k_base + w_k_off + nib;
                        const uint g_idx = gk / group_size;
                        const uint sb_idx = gn * groups_per_row + g_idx;
//!if PACKED_SB
                        const uint sb = packed_sb[sb_idx];
                        const float scale = as_type<float>(sb << 16u);
                        const float bias = as_type<float>(sb & 0xFFFF0000u);
//!else
                        const float scale = scales[sb_idx];
                        const float bias = biases[sb_idx];
//!endif
                        const uint q = (word >> (nib * 4u)) & 0xFu;
                        w_dst[nib] = nax_guarded_cast(fma(float(q), scale, bias));
                    }
                }
            } else {
                zero_word_row_in_tg(w_dst);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < K_MMA_STEPS; ++kk) {
            const uint k_off = kk * SG_MMA_DIM;
            simdgroup_in8x8 a_frag[SG_M_TILES];
            #pragma unroll
            for (uint mi = 0u; mi < SG_M_TILES; ++mi) {
                const uint r_off = sg_row + mi * SG_MMA_DIM;
                simdgroup_load(
                    a_frag[mi],
                    &scratch.ab.tile_a[r_off * TILE_A_STRIDE + k_off],
                    TILE_A_STRIDE
                );
            }
            #pragma unroll
            for (uint ni = 0u; ni < SG_N_TILES; ++ni) {
                const uint c_off = sg_col + ni * SG_MMA_DIM;
                simdgroup_in8x8 w_frag;
                simdgroup_load(
                    w_frag,
                    &scratch.ab.tile_w[c_off * TILE_W_K_STRIDE + k_off],
                    TILE_W_K_STRIDE,
                    ulong2(0u, 0u),
                    true
                );
                #pragma unroll
                for (uint mi = 0u; mi < SG_M_TILES; ++mi) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], w_frag, acc[mi][ni]);
                }
            }
        }

        if (k_base + TILE_K < k_dim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!accum && (tile_row + TILE_M <= params.m) && (tile_col + TILE_N <= n_dim)) {
        #pragma unroll
        for (uint mi = 0u; mi < SG_M_TILES; ++mi) {
            const uint gr = tile_row + sg_row + mi * SG_MMA_DIM;
            #pragma unroll
            for (uint ni = 0u; ni < SG_N_TILES; ++ni) {
                const uint gn = tile_col + sg_col + ni * SG_MMA_DIM;
                simdgroup_store(acc[mi][ni], &out_c[gr * n_dim + gn], n_dim);
            }
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* my_c = &scratch.sg_c[sg_id * SG_MMA_DIM * SG_MMA_DIM];
    for (uint mi = 0u; mi < SG_M_TILES; ++mi) {
        const uint base_r = tile_row + sg_row + mi * SG_MMA_DIM;
        for (uint ni = 0u; ni < SG_N_TILES; ++ni) {
            const uint base_c = tile_col + sg_col + ni * SG_MMA_DIM;
            simdgroup_store(acc[mi][ni], my_c, SG_MMA_DIM);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p = 0u; p < 2u; ++p) {
                const uint e = lane_id + p * 32u;
                const uint gr = base_r + (e >> 3u);
                const uint gn = base_c + (e & 7u);
                if (gr < params.m && gn < n_dim) {
                    const uint out_idx = gr * n_dim + gn;
                    out_c[out_idx] = accum ? (out_c[out_idx] + my_c[e]) : my_c[e];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/*! ---
name: metal_simdgroup_gather_qmm
description: "Apple Silicon compacted CSR MoE 4-bit affine simdgroup_matrix<half/bfloat/float> gather GEMM and fused Gate+Up+SwiGLU with FP32 accumulation and Apple A18 (g17) NAX overflow guard (L196.B)."
types:
  - InputScalar = enum(f32, f16, bf16) := f16
params:
  - FUSED_SWIGLU = bool := true
  - QUANT_GROUP_SIZE = u32 enum(32, 64) := 64
  - WITH_SLOT_POOL = bool := false
  - PACKED_SB = bool := true
  - NAX_CLAMP_GUARD = bool := true
test-matrix:
  - { InputScalar: f16, FUSED_SWIGLU: true, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: false, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: f16, FUSED_SWIGLU: true, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: true, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: f16, FUSED_SWIGLU: false, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: false, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: f16, FUSED_SWIGLU: false, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: true, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: f16, FUSED_SWIGLU: false, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: false, PACKED_SB: false, NAX_CLAMP_GUARD: true }
  - { InputScalar: f16, FUSED_SWIGLU: true, QUANT_GROUP_SIZE: 32, WITH_SLOT_POOL: false, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: f16, FUSED_SWIGLU: false, QUANT_GROUP_SIZE: 32, WITH_SLOT_POOL: false, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: bf16, FUSED_SWIGLU: true, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: false, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: bf16, FUSED_SWIGLU: false, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: false, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: f32, FUSED_SWIGLU: true, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: false, PACKED_SB: true, NAX_CLAMP_GUARD: true }
  - { InputScalar: f32, FUSED_SWIGLU: false, QUANT_GROUP_SIZE: 64, WITH_SLOT_POOL: false, PACKED_SB: false, NAX_CLAMP_GUARD: false }
--- */
#include <metal_stdlib>
using namespace metal;

//!assert QUANT_GROUP_SIZE == 32 || QUANT_GROUP_SIZE == 64 : "QUANT_GROUP_SIZE must be 32 or 64"

// 4 simdgroups (128 threads) cooperatively cover one compacted CSR M-tile (16 rows) x 32 N cols.
// Each simdgroup owns a 16x8 output strip (2 x 1 simdgroup_float8x8 tiles), accumulating strictly
// in IEEE-754 FP32 to prevent Apple A18 (g17) NAX FP16 overflow on large hidden activations.
// Weights are staged row-major `[CSR_TILE_N][CSR_TILE_W_STRIDE]` (8 contiguous nibbles per word)
// and transposed in hardware via `simdgroup_load(..., transpose_matrix = true)`.
// Output staging tiles alias the input tiles in a `union` to minimize TG memory footprint.
constant uint CSR_TILE_M = 16u;
constant uint CSR_TILE_N = 32u;
constant uint CSR_TILE_K = 32u;
constant uint CSR_TILE_A_STRIDE = 40u;
constant uint CSR_TILE_W_STRIDE = 40u;
constant uint SG_MMA_DIM = 8u;
constant uint TG_THREADS = 128u;
constant uint K_MMA_STEPS = CSR_TILE_K / SG_MMA_DIM;
constant uint CSR_MAX_WG_DIM = 65535u;
constant uint CSR_TILE_EXPERT_MASK = 0xFFFFu;
constant uint CSR_TILE_COUNT_SHIFT = 16u;
constant uint CSR_SLOT_UNMAPPED = 0xFFFFFFFFu;
//!if WITH_SLOT_POOL
constant uint CSR_LUT_MISS_BIT = 0x80000000u;
constant uint CSR_LUT_SLOT_MASK = 0x7FFFFFFFu;
//!endif
constant uint CSR_NIBBLES_PER_WORD = 8u;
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

static inline InputScalar csr_nax_guarded_cast(float val) {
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

static inline float csr_sanitize_quant_param(float val) {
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

static inline InputScalar csr_nax_clamp_dequant(float wv) {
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

//!if (FUSED_SWIGLU && !WITH_SLOT_POOL) || (!FUSED_SWIGLU && PACKED_SB)
static inline float2 csr_unpack_bf16x2(uint sb) {
    return float2(as_type<float>(sb << 16u), as_type<float>(sb & 0xFFFF0000u));
}
//!endif

//!if WITH_SLOT_POOL
struct CsrSlotOffsets {
    uint base_u32;
    uint local_s_byte;
    uint local_b_byte;
    uint slot_base_word;
};

static inline CsrSlotOffsets csr_compute_slot_offsets(
    uint local_slot,
    uint slot_stride_words,
    uint proj_w_offset_words,
    uint proj_s_offset_bytes,
    uint proj_b_offset_bytes,
    uint out_row,
    uint u32_per_row,
    uint num_groups
) {
    CsrSlotOffsets off;
    off.slot_base_word = local_slot * slot_stride_words;
    off.base_u32 = off.slot_base_word + proj_w_offset_words + out_row * u32_per_row;
    off.local_s_byte = proj_s_offset_bytes + out_row * num_groups * 2u;
    off.local_b_byte = proj_b_offset_bytes + out_row * num_groups * 2u;
    return off;
}

static inline float csr_load_slot_bf16(
    device const uint* arena,
    uint slot_base_word,
    uint local_byte_offset
) {
    uint word = arena[slot_base_word + (local_byte_offset >> 2u)];
    uint bits = (word >> ((local_byte_offset & 2u) * 8u)) & 0xFFFFu;
    return as_type<float>(bits << 16u);
}
//!endif

static inline void csr_unpack_word_row_to_tg(
    threadgroup InputScalar* dst,
    uint packed_w,
    float sc,
    float bi
) {
    dst[0] = csr_nax_clamp_dequant(fma(float(packed_w & 0xFu), sc, bi));
    dst[1] = csr_nax_clamp_dequant(fma(float((packed_w >> 4u) & 0xFu), sc, bi));
    dst[2] = csr_nax_clamp_dequant(fma(float((packed_w >> 8u) & 0xFu), sc, bi));
    dst[3] = csr_nax_clamp_dequant(fma(float((packed_w >> 12u) & 0xFu), sc, bi));
    dst[4] = csr_nax_clamp_dequant(fma(float((packed_w >> 16u) & 0xFu), sc, bi));
    dst[5] = csr_nax_clamp_dequant(fma(float((packed_w >> 20u) & 0xFu), sc, bi));
    dst[6] = csr_nax_clamp_dequant(fma(float((packed_w >> 24u) & 0xFu), sc, bi));
    dst[7] = csr_nax_clamp_dequant(fma(float(packed_w >> 28u), sc, bi));
}

static inline void csr_zero_word_row_in_tg(threadgroup InputScalar* dst) {
    dst[0] = InputScalar(0.0f);
    dst[1] = InputScalar(0.0f);
    dst[2] = InputScalar(0.0f);
    dst[3] = InputScalar(0.0f);
    dst[4] = InputScalar(0.0f);
    dst[5] = InputScalar(0.0f);
    dst[6] = InputScalar(0.0f);
    dst[7] = InputScalar(0.0f);
}

//!if FUSED_SWIGLU

struct GatherQmmCsrSwigluParams {
    uint out_features;
    uint in_features;
    uint top_k;
    uint num_experts;
    uint overflow_slot_idx;
    uint layer_idx;
    uint lut_stride;
    uint slot_stride_words;
    uint gate_w_offset_words;
    uint gate_s_offset_bytes;
    uint gate_b_offset_bytes;
    uint up_w_offset_words;
    uint up_s_offset_bytes;
    uint up_b_offset_bytes;
    uint window_base_slot;
    uint window_slot_count;
    uint zero_unmapped;
    uint pad0;
};

struct CsrSwigluInputTiles {
    InputScalar tile_a[CSR_TILE_M * CSR_TILE_A_STRIDE];
    InputScalar tile_g[CSR_TILE_N * CSR_TILE_W_STRIDE];
    InputScalar tile_u[CSR_TILE_N * CSR_TILE_W_STRIDE];
};

struct CsrSwigluOutTiles {
    float tile_cg[CSR_TILE_M * CSR_TILE_N];
    float tile_cu[CSR_TILE_M * CSR_TILE_N];
};

union CsrSwigluScratch {
    CsrSwigluInputTiles in_tiles;
    CsrSwigluOutTiles out_tiles;
};

kernel void gather_qmm_csr_swiglu_4bit_simdgroup_kernel(
    device const float* in_x [[buffer(0)]],
    device const uint* active_tiles [[buffer(1)]],
    device const uint* token_slot_indices [[buffer(2)]],
//!if WITH_SLOT_POOL
    device const uint* w_q [[buffer(3)]],
    device float* out_act [[buffer(4)]],
    device const uint* expert_to_slot_buf [[buffer(5)]],
    constant GatherQmmCsrSwigluParams& params [[buffer(6)]],
//!else
    device const uint* gate_w_q [[buffer(3)]],
    device const uint* gate_packed_sb [[buffer(4)]],
    device const uint* up_w_q [[buffer(5)]],
    device const uint* up_packed_sb [[buffer(6)]],
    device float* out_act [[buffer(7)]],
    constant GatherQmmCsrSwigluParams& params [[buffer(8)]],
//!endif
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const uint n_base = tg_pos.x * CSR_TILE_N;
    if (n_base >= params.out_features) {
        return;
    }

    threadgroup uint4 sh_csr_meta;
    threadgroup uint sh_csr_slots[CSR_TILE_M];
    threadgroup CsrSwigluScratch scratch;

    if (tid == 0u) {
        uint4 meta = uint4(0u, 0u, CSR_SLOT_UNMAPPED, 0u);
        const uint tile_idx = tg_pos.z * CSR_MAX_WG_DIM + tg_pos.y;
        const uint pair = tile_idx * 2u;
        const uint desc0 = active_tiles[pair];
        const uint t_start = active_tiles[pair + 1u];
        const uint exp_id = desc0 & CSR_TILE_EXPERT_MASK;
        const uint raw_m = desc0 >> CSR_TILE_COUNT_SHIFT;
        if (raw_m > 0u && exp_id < params.num_experts) {
            uint slot = exp_id;
//!if WITH_SLOT_POOL
            if (params.lut_stride > 0u) {
                if (exp_id < params.lut_stride) {
                    const uint entry = expert_to_slot_buf[params.layer_idx * params.lut_stride + exp_id];
                    slot = ((entry & CSR_LUT_MISS_BIT) != 0u) ? CSR_SLOT_UNMAPPED : (entry & CSR_LUT_SLOT_MASK);
                } else {
                    slot = CSR_SLOT_UNMAPPED;
                }
            }
//!endif
            meta = uint4(t_start, min(raw_m, CSR_TILE_M), slot, 0u);
        }
        sh_csr_meta = meta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile_start = sh_csr_meta.x;
    const uint m_count = sh_csr_meta.y;
    const uint resolved_slot = sh_csr_meta.z;
    if (m_count == 0u) {
        return;
    }

    const uint in_feat = params.in_features;
    const uint out_feat = params.out_features;
//!if WITH_SLOT_POOL
    const bool in_chunk = (resolved_slot != CSR_SLOT_UNMAPPED)
        && (resolved_slot >= params.window_base_slot)
        && (resolved_slot < params.window_base_slot + params.window_slot_count)
        && (params.overflow_slot_idx == 0u || resolved_slot < params.overflow_slot_idx);
    const bool is_globally_unmapped = (resolved_slot == CSR_SLOT_UNMAPPED)
        || (params.overflow_slot_idx > 0u && resolved_slot >= params.overflow_slot_idx);
    if (!in_chunk) {
        if (is_globally_unmapped && params.zero_unmapped != 0u) {
            const uint valid_cols = min(CSR_TILE_N, out_feat - n_base);
            if (tid < valid_cols) {
                for (uint dm = 0u; dm < m_count; ++dm) {
                    const uint tok_slot = token_slot_indices[tile_start + dm];
                    out_act[tok_slot * out_feat + n_base + tid] = 0.0f;
                }
            }
        }
        return;
    }
    const uint local_slot = resolved_slot - params.window_base_slot;
//!else
    const uint local_slot = resolved_slot;
//!endif

    if (tid < CSR_TILE_M) {
        sh_csr_slots[tid] = (tid < m_count) ? token_slot_indices[tile_start + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint top_k = max(params.top_k, 1u);
    const uint words_per_row = in_feat / CSR_NIBBLES_PER_WORD;
    const uint groups_per_row = in_feat / QUANT_GROUP_SIZE;
    const bool in_aligned4 = (in_feat & 3u) == 0u;

    const uint x_row = tid >> 3u;
    const uint x_col_base = (tid & 7u) * 4u;
    const bool x_active = x_row < m_count;
    const uint x_tok = sh_csr_slots[x_row] / top_k;
    const uint x_row_off = x_active ? (x_tok * in_feat) : 0u;

    const uint n_local = tid >> 2u;
    const uint k_word = tid & 3u;
    const uint lk_base = k_word * CSR_NIBBLES_PER_WORD;
    const ushort lane_group_root = ushort(lane_id & ~3u);
    const uint gn = n_base + n_local;
    const bool n_valid = gn < out_feat;
    const uint safe_gn = n_valid ? gn : 0u;
//!if WITH_SLOT_POOL
    const CsrSlotOffsets gate_off = csr_compute_slot_offsets(
        local_slot,
        params.slot_stride_words,
        params.gate_w_offset_words,
        params.gate_s_offset_bytes,
        params.gate_b_offset_bytes,
        safe_gn,
        words_per_row,
        groups_per_row
    );
    const CsrSlotOffsets up_off = csr_compute_slot_offsets(
        local_slot,
        params.slot_stride_words,
        params.up_w_offset_words,
        params.up_s_offset_bytes,
        params.up_b_offset_bytes,
        safe_gn,
        words_per_row,
        groups_per_row
    );
//!else
    const uint flat_row = local_slot * out_feat + safe_gn;
    const uint flat_w_base = flat_row * words_per_row;
    const uint flat_g_base = flat_row * groups_per_row;
//!endif

    threadgroup InputScalar* g_dst = &scratch.in_tiles.tile_g[n_local * CSR_TILE_W_STRIDE + lk_base];
    threadgroup InputScalar* u_dst = &scratch.in_tiles.tile_u[n_local * CSR_TILE_W_STRIDE + lk_base];
    threadgroup InputScalar* a_dst = &scratch.in_tiles.tile_a[x_row * CSR_TILE_A_STRIDE + x_col_base];

    const uint sg_col = sg_id * SG_MMA_DIM;
    simdgroup_float8x8 g_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < in_feat; k_base += CSR_TILE_K) {
        const uint kc = k_base + x_col_base;
        if (x_active && (k_base + CSR_TILE_K <= in_feat) && in_aligned4) {
            const float4 xv = *reinterpret_cast<device const float4*>(&in_x[x_row_off + kc]);
            a_dst[0] = csr_nax_guarded_cast(xv.x);
            a_dst[1] = csr_nax_guarded_cast(xv.y);
            a_dst[2] = csr_nax_guarded_cast(xv.z);
            a_dst[3] = csr_nax_guarded_cast(xv.w);
        } else if (x_active) {
            a_dst[0] = csr_nax_guarded_cast((kc < in_feat) ? in_x[x_row_off + kc] : 0.0f);
            a_dst[1] = csr_nax_guarded_cast((kc + 1u < in_feat) ? in_x[x_row_off + kc + 1u] : 0.0f);
            a_dst[2] = csr_nax_guarded_cast((kc + 2u < in_feat) ? in_x[x_row_off + kc + 2u] : 0.0f);
            a_dst[3] = csr_nax_guarded_cast((kc + 3u < in_feat) ? in_x[x_row_off + kc + 3u] : 0.0f);
        } else {
            a_dst[0] = InputScalar(0.0f);
            a_dst[1] = InputScalar(0.0f);
            a_dst[2] = InputScalar(0.0f);
            a_dst[3] = InputScalar(0.0f);
        }

        const uint w_word = (k_base / CSR_NIBBLES_PER_WORD) + k_word;
        const uint g_in_row = k_base / QUANT_GROUP_SIZE;
        // QUANT_GROUP_SIZE is 32 or 64 (>= CSR_TILE_K), so all 4 k_word lanes share one group.
        float gs = 0.0f;
        float gb = 0.0f;
        float us = 0.0f;
        float ub = 0.0f;
        if (k_word == 0u && n_valid && g_in_row < groups_per_row) {
//!if WITH_SLOT_POOL
            gs = csr_sanitize_quant_param(csr_load_slot_bf16(w_q, gate_off.slot_base_word, gate_off.local_s_byte + g_in_row * 2u));
            gb = csr_sanitize_quant_param(csr_load_slot_bf16(w_q, gate_off.slot_base_word, gate_off.local_b_byte + g_in_row * 2u));
            us = csr_sanitize_quant_param(csr_load_slot_bf16(w_q, up_off.slot_base_word, up_off.local_s_byte + g_in_row * 2u));
            ub = csr_sanitize_quant_param(csr_load_slot_bf16(w_q, up_off.slot_base_word, up_off.local_b_byte + g_in_row * 2u));
//!else
            const float2 g_sb = csr_unpack_bf16x2(gate_packed_sb[flat_g_base + g_in_row]);
            gs = csr_sanitize_quant_param(g_sb.x);
            gb = csr_sanitize_quant_param(g_sb.y);
            const float2 u_sb = csr_unpack_bf16x2(up_packed_sb[flat_g_base + g_in_row]);
            us = csr_sanitize_quant_param(u_sb.x);
            ub = csr_sanitize_quant_param(u_sb.y);
//!endif
        }
        gs = simd_shuffle(gs, lane_group_root);
        gb = simd_shuffle(gb, lane_group_root);
        us = simd_shuffle(us, lane_group_root);
        ub = simd_shuffle(ub, lane_group_root);

        if (n_valid && w_word < words_per_row) {
//!if WITH_SLOT_POOL
            const uint gp = w_q[gate_off.base_u32 + w_word];
            const uint up = w_q[up_off.base_u32 + w_word];
//!else
            const uint gp = gate_w_q[flat_w_base + w_word];
            const uint up = up_w_q[flat_w_base + w_word];
//!endif
            csr_unpack_word_row_to_tg(g_dst, gp, gs, gb);
            csr_unpack_word_row_to_tg(u_dst, up, us, ub);
        } else {
            csr_zero_word_row_in_tg(g_dst);
            csr_zero_word_row_in_tg(u_dst);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < K_MMA_STEPS; ++kk) {
            const uint k_off = kk * SG_MMA_DIM;
            simdgroup_in8x8 a0;
            simdgroup_in8x8 wg;
            simdgroup_in8x8 wu;
            simdgroup_load(a0, &scratch.in_tiles.tile_a[k_off], CSR_TILE_A_STRIDE);
            simdgroup_load(
                wg,
                &scratch.in_tiles.tile_g[sg_col * CSR_TILE_W_STRIDE + k_off],
                CSR_TILE_W_STRIDE,
                ulong2(0u, 0u),
                true
            );
            simdgroup_load(
                wu,
                &scratch.in_tiles.tile_u[sg_col * CSR_TILE_W_STRIDE + k_off],
                CSR_TILE_W_STRIDE,
                ulong2(0u, 0u),
                true
            );
            simdgroup_multiply_accumulate(g_acc0, a0, wg, g_acc0);
            simdgroup_multiply_accumulate(u_acc0, a0, wu, u_acc0);
            if (m_count > SG_MMA_DIM) {
                simdgroup_in8x8 a1;
                simdgroup_load(a1, &scratch.in_tiles.tile_a[SG_MMA_DIM * CSR_TILE_A_STRIDE + k_off], CSR_TILE_A_STRIDE);
                simdgroup_multiply_accumulate(g_acc1, a1, wg, g_acc1);
                simdgroup_multiply_accumulate(u_acc1, a1, wu, u_acc1);
            }
        }

        // Also synchronizes before aliasing `scratch.out_tiles` after the final K step.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(g_acc0, &scratch.out_tiles.tile_cg[sg_col], CSR_TILE_N);
    simdgroup_store(u_acc0, &scratch.out_tiles.tile_cu[sg_col], CSR_TILE_N);
    if (m_count > SG_MMA_DIM) {
        simdgroup_store(g_acc1, &scratch.out_tiles.tile_cg[SG_MMA_DIM * CSR_TILE_N + sg_col], CSR_TILE_N);
        simdgroup_store(u_acc1, &scratch.out_tiles.tile_cu[SG_MMA_DIM * CSR_TILE_N + sg_col], CSR_TILE_N);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_c = CSR_TILE_M * CSR_TILE_N;
    for (uint idx = tid; idx < total_c; idx += TG_THREADS) {
        const uint lr = idx / CSR_TILE_N;
        const uint lc = idx % CSR_TILE_N;
        const uint out_col = n_base + lc;
        if (lr < m_count && out_col < out_feat) {
            const float g = scratch.out_tiles.tile_cg[idx];
            const float u = scratch.out_tiles.tile_cu[idx];
            const float silu_g = g / (1.0f + exp(-g));
            out_act[sh_csr_slots[lr] * out_feat + out_col] = silu_g * u;
        }
    }
}
//!else
struct GatherQmmCsrParams {
    uint out_features;
    uint in_features;
    uint top_k;
    uint num_experts;
    uint input_is_token;
    uint overflow_slot_idx;
    uint layer_idx;
    uint lut_stride;
    uint slots_per_chunk;
    uint slot_stride_words;
    uint proj_w_offset_words;
    uint proj_s_offset_bytes;
    uint proj_b_offset_bytes;
    uint window_base_slot;
    uint window_slot_count;
    uint zero_unmapped;
};

struct CsrProjInputTiles {
    InputScalar tile_a[CSR_TILE_M * CSR_TILE_A_STRIDE];
    InputScalar tile_w[CSR_TILE_N * CSR_TILE_W_STRIDE];
};

union CsrProjScratch {
    CsrProjInputTiles in_tiles;
    float tile_c[CSR_TILE_M * CSR_TILE_N];
};

kernel void gather_qmm_csr_4bit_simdgroup_kernel(
    device const float* in_x [[buffer(0)]],
    device const uint* active_tiles [[buffer(1)]],
    device const uint* token_slot_indices [[buffer(2)]],
    device const uint* w_q [[buffer(3)]],
//!if PACKED_SB
    device const uint* packed_sb [[buffer(4)]],
    device float* out_y [[buffer(5)]],
//!if WITH_SLOT_POOL
    device const uint* expert_to_slot_buf [[buffer(6)]],
    constant GatherQmmCsrParams& params [[buffer(7)]],
//!else
    constant GatherQmmCsrParams& params [[buffer(6)]],
//!endif
//!else
    device const float* scales [[buffer(4)]],
    device const float* biases [[buffer(5)]],
    device float* out_y [[buffer(6)]],
//!if WITH_SLOT_POOL
    device const uint* expert_to_slot_buf [[buffer(7)]],
    constant GatherQmmCsrParams& params [[buffer(8)]],
//!else
    constant GatherQmmCsrParams& params [[buffer(7)]],
//!endif
//!endif
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane_id [[thread_index_in_simdgroup]]
) {
    const uint n_base = tg_pos.x * CSR_TILE_N;
    if (n_base >= params.out_features) {
        return;
    }

    threadgroup uint4 sh_csr_meta;
    threadgroup uint sh_csr_slots[CSR_TILE_M];
    threadgroup CsrProjScratch scratch;

    if (tid == 0u) {
        uint4 meta = uint4(0u, 0u, CSR_SLOT_UNMAPPED, 0u);
        const uint tile_idx = tg_pos.z * CSR_MAX_WG_DIM + tg_pos.y;
        const uint pair = tile_idx * 2u;
        const uint desc0 = active_tiles[pair];
        const uint t_start = active_tiles[pair + 1u];
        const uint exp_id = desc0 & CSR_TILE_EXPERT_MASK;
        const uint raw_m = desc0 >> CSR_TILE_COUNT_SHIFT;
        if (raw_m > 0u && exp_id < params.num_experts) {
            uint slot = exp_id;
//!if WITH_SLOT_POOL
            if (params.lut_stride > 0u) {
                if (exp_id < params.lut_stride) {
                    const uint entry = expert_to_slot_buf[params.layer_idx * params.lut_stride + exp_id];
                    slot = ((entry & CSR_LUT_MISS_BIT) != 0u) ? CSR_SLOT_UNMAPPED : (entry & CSR_LUT_SLOT_MASK);
                } else {
                    slot = CSR_SLOT_UNMAPPED;
                }
            }
//!endif
            meta = uint4(t_start, min(raw_m, CSR_TILE_M), slot, 0u);
        }
        sh_csr_meta = meta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile_start = sh_csr_meta.x;
    const uint m_count = sh_csr_meta.y;
    const uint resolved_slot = sh_csr_meta.z;
    if (m_count == 0u) {
        return;
    }

    const uint in_feat = params.in_features;
    const uint out_feat = params.out_features;
    const bool is_slot_pool = params.slot_stride_words > 0u;
//!if WITH_SLOT_POOL
    const bool within_window = (resolved_slot != CSR_SLOT_UNMAPPED)
        && (resolved_slot >= params.window_base_slot)
        && (resolved_slot < params.window_base_slot + params.window_slot_count)
        && (params.overflow_slot_idx == 0u || resolved_slot < params.overflow_slot_idx);
    const bool within_flat = (resolved_slot != CSR_SLOT_UNMAPPED)
        && (params.overflow_slot_idx == 0u || resolved_slot < params.overflow_slot_idx);
    const bool is_in_chunk = is_slot_pool ? within_window : within_flat;
    const bool is_globally_unmapped = (resolved_slot == CSR_SLOT_UNMAPPED)
        || (params.overflow_slot_idx > 0u && resolved_slot >= params.overflow_slot_idx);
    if (!is_in_chunk) {
        if (is_globally_unmapped && params.zero_unmapped != 0u) {
            const uint valid_cols = min(CSR_TILE_N, out_feat - n_base);
            if (tid < valid_cols) {
                for (uint dm = 0u; dm < m_count; ++dm) {
                    const uint tok_slot = token_slot_indices[tile_start + dm];
                    out_y[tok_slot * out_feat + n_base + tid] = 0.0f;
                }
            }
        }
        return;
    }
//!endif

    if (tid < CSR_TILE_M) {
        sh_csr_slots[tid] = (tid < m_count) ? token_slot_indices[tile_start + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint local_slot = is_slot_pool ? (resolved_slot - params.window_base_slot) : resolved_slot;
    const uint top_k = max(params.top_k, 1u);
    const uint words_per_row = in_feat / CSR_NIBBLES_PER_WORD;
    const uint groups_per_row = in_feat / QUANT_GROUP_SIZE;
    const bool in_aligned4 = (in_feat & 3u) == 0u;

    const uint x_row = tid >> 3u;
    const uint x_col_base = (tid & 7u) * 4u;
    const bool x_active = x_row < m_count;
    const uint x_slot = sh_csr_slots[x_row];
    const uint x_in_row = (params.input_is_token != 0u) ? (x_slot / top_k) : x_slot;
    const uint x_row_off = x_active ? (x_in_row * in_feat) : 0u;

    const uint n_local = tid >> 2u;
    const uint k_word = tid & 3u;
    const uint lk_base = k_word * CSR_NIBBLES_PER_WORD;
    const ushort lane_group_root = ushort(lane_id & ~3u);
    const uint gn = n_base + n_local;
    const bool n_valid = gn < out_feat;
    const uint safe_gn = n_valid ? gn : 0u;
    const uint flat_row = local_slot * out_feat + safe_gn;
    const uint flat_w_base = flat_row * words_per_row;
    const uint flat_g_base = flat_row * groups_per_row;
//!if WITH_SLOT_POOL
    const CsrSlotOffsets sp_off = csr_compute_slot_offsets(
        local_slot,
        params.slot_stride_words,
        params.proj_w_offset_words,
        params.proj_s_offset_bytes,
        params.proj_b_offset_bytes,
        safe_gn,
        words_per_row,
        groups_per_row
    );
//!endif

    threadgroup InputScalar* w_dst = &scratch.in_tiles.tile_w[n_local * CSR_TILE_W_STRIDE + lk_base];
    threadgroup InputScalar* a_dst = &scratch.in_tiles.tile_a[x_row * CSR_TILE_A_STRIDE + x_col_base];

    const uint sg_col = sg_id * SG_MMA_DIM;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < in_feat; k_base += CSR_TILE_K) {
        const uint kc = k_base + x_col_base;
        if (x_active && (k_base + CSR_TILE_K <= in_feat) && in_aligned4) {
            const float4 xv = *reinterpret_cast<device const float4*>(&in_x[x_row_off + kc]);
            a_dst[0] = csr_nax_guarded_cast(xv.x);
            a_dst[1] = csr_nax_guarded_cast(xv.y);
            a_dst[2] = csr_nax_guarded_cast(xv.z);
            a_dst[3] = csr_nax_guarded_cast(xv.w);
        } else if (x_active) {
            a_dst[0] = csr_nax_guarded_cast((kc < in_feat) ? in_x[x_row_off + kc] : 0.0f);
            a_dst[1] = csr_nax_guarded_cast((kc + 1u < in_feat) ? in_x[x_row_off + kc + 1u] : 0.0f);
            a_dst[2] = csr_nax_guarded_cast((kc + 2u < in_feat) ? in_x[x_row_off + kc + 2u] : 0.0f);
            a_dst[3] = csr_nax_guarded_cast((kc + 3u < in_feat) ? in_x[x_row_off + kc + 3u] : 0.0f);
        } else {
            a_dst[0] = InputScalar(0.0f);
            a_dst[1] = InputScalar(0.0f);
            a_dst[2] = InputScalar(0.0f);
            a_dst[3] = InputScalar(0.0f);
        }

        const uint w_word = (k_base / CSR_NIBBLES_PER_WORD) + k_word;
        const uint g_in_row = k_base / QUANT_GROUP_SIZE;
        float sc = 0.0f;
        float bi = 0.0f;
        if (k_word == 0u && n_valid && g_in_row < groups_per_row) {
//!if WITH_SLOT_POOL
            if (is_slot_pool) {
                sc = csr_sanitize_quant_param(csr_load_slot_bf16(w_q, sp_off.slot_base_word, sp_off.local_s_byte + g_in_row * 2u));
                bi = csr_sanitize_quant_param(csr_load_slot_bf16(w_q, sp_off.slot_base_word, sp_off.local_b_byte + g_in_row * 2u));
            } else {
//!if PACKED_SB
                const float2 sb = csr_unpack_bf16x2(packed_sb[flat_g_base + g_in_row]);
                sc = csr_sanitize_quant_param(sb.x);
                bi = csr_sanitize_quant_param(sb.y);
//!else
                sc = csr_sanitize_quant_param(scales[flat_g_base + g_in_row]);
                bi = csr_sanitize_quant_param(biases[flat_g_base + g_in_row]);
//!endif
            }
//!else
//!if PACKED_SB
            const float2 sb = csr_unpack_bf16x2(packed_sb[flat_g_base + g_in_row]);
            sc = csr_sanitize_quant_param(sb.x);
            bi = csr_sanitize_quant_param(sb.y);
//!else
            sc = csr_sanitize_quant_param(scales[flat_g_base + g_in_row]);
            bi = csr_sanitize_quant_param(biases[flat_g_base + g_in_row]);
//!endif
//!endif
        }
        sc = simd_shuffle(sc, lane_group_root);
        bi = simd_shuffle(bi, lane_group_root);

        if (n_valid && w_word < words_per_row) {
//!if WITH_SLOT_POOL
            const uint packed_w = is_slot_pool
                ? w_q[sp_off.base_u32 + w_word]
                : w_q[flat_w_base + w_word];
//!else
            const uint packed_w = w_q[flat_w_base + w_word];
//!endif
            csr_unpack_word_row_to_tg(w_dst, packed_w, sc, bi);
        } else {
            csr_zero_word_row_in_tg(w_dst);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < K_MMA_STEPS; ++kk) {
            const uint k_off = kk * SG_MMA_DIM;
            simdgroup_in8x8 a0;
            simdgroup_in8x8 wf;
            simdgroup_load(a0, &scratch.in_tiles.tile_a[k_off], CSR_TILE_A_STRIDE);
            simdgroup_load(
                wf,
                &scratch.in_tiles.tile_w[sg_col * CSR_TILE_W_STRIDE + k_off],
                CSR_TILE_W_STRIDE,
                ulong2(0u, 0u),
                true
            );
            simdgroup_multiply_accumulate(acc0, a0, wf, acc0);
            if (m_count > SG_MMA_DIM) {
                simdgroup_in8x8 a1;
                simdgroup_load(a1, &scratch.in_tiles.tile_a[SG_MMA_DIM * CSR_TILE_A_STRIDE + k_off], CSR_TILE_A_STRIDE);
                simdgroup_multiply_accumulate(acc1, a1, wf, acc1);
            }
        }

        // Also synchronizes before aliasing `scratch.tile_c` after the final K step.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &scratch.tile_c[sg_col], CSR_TILE_N);
    if (m_count > SG_MMA_DIM) {
        simdgroup_store(acc1, &scratch.tile_c[SG_MMA_DIM * CSR_TILE_N + sg_col], CSR_TILE_N);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_c = CSR_TILE_M * CSR_TILE_N;
    for (uint idx = tid; idx < total_c; idx += TG_THREADS) {
        const uint lr = idx / CSR_TILE_N;
        const uint lc = idx % CSR_TILE_N;
        const uint out_col = n_base + lc;
        if (lr < m_count && out_col < out_feat) {
            out_y[sh_csr_slots[lr] * out_feat + out_col] = scratch.tile_c[idx];
        }
    }
}
//!endif

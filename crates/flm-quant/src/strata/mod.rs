//! Block codecs and SIMD dot/GEMV/GEMM kernels for Strata latent-MoE packs (`L189.A`).
//!
//! Covers `Q3_K`, `IQ4_NL`, `NVFP4`, `F8_E4M3`, `Q8_0`, `Q4_0`, and `BF16` layouts matching
//! upstream `edge0-strata` (`llama.cpp` `3cf03257` + Strata native experts `v6`) bit-for-bit.

mod fp8_nvfp4;
mod kernels;
#[cfg(test)]
mod tests;
mod tiled_experts;
mod tiled_q8_q4;

pub use flm_cpu_kernels::{
    CpuKernelTable, CpuKernelTier, f32_to_bf16_rne, gdn_update_head_s128_scalar, supported_tiers,
};
pub use fp8_nvfp4::{
    BLOCK_NVFP4_BYTES, BLOCK_NVFP4_ELEMS, KVALUES_NVFP4_I8, NVFP4_EXPERT_TAIL_BYTES,
    NVFP4_EXPERT_TAIL_FLOATS, NVFP4_QS_BYTES, NVFP4_SUBBLOCK_ELEMS, NVFP4_SUBBLOCKS,
    Nvfp4ExpertTail, PLE_FP8_ROW_BYTES, PLE_HEAD_DIM_DEFAULT, PLE_NVFP4X16_ROW_BYTES,
    dequant_block_nvfp4, dequant_nvfp4_row, dequant_ple_fp8_e4m3_row, dequant_ple_nvfp4x16_row,
    fp8_e4m3fn_to_f32, nvfp4_down_rows_q8_1, nvfp4_gate_up_swiglu_rows_q8_1,
    parse_nvfp4_expert_tail, quantize_block_nvfp4, quantize_nvfp4_row, ue4m3_half_to_f32,
    vec_dot_nvfp4_q8_1,
};
pub use kernels::{
    BLOCK_Q4_0_RAW_BYTES, BLOCK_Q8_0_RAW_BYTES, GDN_FAST_STATE_DIM, GdnHeadStepParams,
    MAX_BF16_STACK_COLS, MIN_BYTES_PER_GEMV_WORKER, STRATA_TYPE_BF16, STRATA_TYPE_F16,
    STRATA_TYPE_F32, STRATA_TYPE_I8, STRATA_TYPE_IQ4_NL, STRATA_TYPE_MXFP4, STRATA_TYPE_NVFP4,
    STRATA_TYPE_Q3_K, STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, dequant_bf16_row_le, dequant_f16_row_le,
    dequant_f32_row_le, dequant_iq4_nl_row_raw, dequant_q3_k_row_raw, dequant_q4_0_row_raw,
    dequant_q8_0_row_raw, dot_bf16_row_bf16, dot_bf16_row_f32, gdn_l2_norm_heads_simd,
    gdn_update_head_s128, gemm_bf16_act, gemm_bf16_f32, gemm_q4_0_f32, gemm_q4_0_q8_1,
    gemm_q8_0_f32, gemm_q8_0_q8_1, gemv_active_groups_d, gemv_active_groups_u, gemv_bf16_act,
    gemv_bf16_f32, gemv_iq4_nl_q8_1, gemv_q3_k_q8_k, gemv_q4_0_f32, gemv_q4_0_q8_1, gemv_q8_0_f32,
    gemv_q8_0_q8_1, hc_mix_streams, iq4_nl_down_rows_q8_1, q3_k_gate_up_swiglu_rows_q8_k,
    quantize_q4_0_row_raw, quantize_q8_0_row_raw, quantize_row_bf16, strata_gemm_worker_count,
    strata_type_row_bytes, strata_worker_count, strata_worker_count_for_bytes,
    vec_dot_iq4_nl_raw_q8_1, vec_dot_q3_k_raw_q8_k, vec_dot_q4_0_raw_q8_1, vec_dot_q8_0_raw_q8_1,
};
pub use tiled_experts::{
    iq4_nl_down_multi_q8_1, q3_k_gate_up_swiglu_multi_q8_k, quantize_row_q8_k_fast,
};
pub use tiled_q8_q4::{
    HcUpMixSpec, StrataMatvecJob, StrataSharedInput, SwigluPairSpec, gemv_bf16_hc_up_mix,
    gemv_swiglu_pair, matvec_multi_parallel, matvec_multi_parallel_with_epilogue,
    matvec_rows_serial,
};

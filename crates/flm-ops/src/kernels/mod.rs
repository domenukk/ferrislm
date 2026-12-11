//! Implementations of compute operations with dual GPU (WGSL) and exact CPU reference code.

pub mod affine8;
pub mod affine_bits;
pub mod attention_gqa;
pub mod attention_gqa_batched;
pub mod attention_gqa_decode;
pub mod attention_gqa_workspace;
pub mod backward;
pub mod bonsai;
pub mod conv;
pub mod elementwise;
pub mod embed_gather;
pub mod gemm;
pub mod gemm_f32;
pub mod gemv_lora;
pub mod gqa_sinks;
pub mod image_patchify;
pub mod inkling;
pub mod kda;
pub mod kda_fused;
pub mod kquant_blocks;
pub mod kv_precision;
pub mod mla;
pub mod mla_prefill_absorbed;
pub mod mlp;
pub mod moe;
pub mod moe_csr;
pub mod moe_kquant;
pub mod moe_mxfp4;
pub mod mrope_positions;
pub mod multimodal_fit;
pub mod mxfp4_fp8;
pub mod norm;
pub mod norm_lowrank_gated;
pub(crate) mod op_matrix_eval;
pub mod pixel_unshuffle;
pub mod prerouter;
pub mod prerouter_features;
pub mod q8_1;
pub mod qgemm;
pub mod qmv_kquant;
pub mod quantize;
pub mod rope;
pub mod rope_scaling;
pub mod router;
pub mod sampling;
pub mod scatter_rows;
pub mod self_hosted_suite;
pub mod stft_mel;
pub mod strata;
pub mod wht_kv;

pub use affine_bits::{
    AFFINE_BITS_MIN_SUBGROUP_SIZE, AffineBitsKernelSpec, AffineBitsLayout,
    GATHER_QMV_AFFINE_BITS_ENTRY, GatherQmvAffineBitsBindings, ID_GATHER_QMV_AFFINE_BITS,
    ID_QMV_AFFINE_BITS, ID_SWIGLU_DOWN_AFFINE_BITS, MoeAffineBitsDims, QMV_AFFINE_BITS_ENTRY,
    QMV_AFFINE_BITS_SUBGROUP_ROWS_PER_WG, QMV_AFFINE_BITS_SUBGROUP_WORKGROUP_SIZE,
    QMV_AFFINE_BITS_WORKGROUP_SIZE, QmvAffineBitsBindings, QmvAffineBitsDims, QmvAffineBitsParams,
    SWIGLU_DOWN_AFFINE_BITS_ENTRY, SwigluDownAffineBitsBindings, affine_bits_dispatch_grid,
    compile_affine_bits_kernel, compile_gather_qmv_affine_bits_kernel,
    compile_qmv_affine_bits_kernel, compile_swiglu_down_affine_bits_kernel,
    device_supports_affine_bits_subgroups, gather_qmv_affine_bits_cpu, qmv_affine_bits_batch_cpu,
    record_gather_qmv_affine_bits, record_qmv_affine_bits, record_swiglu_down_affine_bits,
    swiglu_down_affine_bits_cpu,
};
pub use affine8::{
    AFFINE8_DEQUANT_WORKGROUP_SIZE, AFFINE8_QUANTIZE_WORKGROUP_SIZE, DEQUANT_AFFINE8_ENTRY,
    DequantAffine8Params, ID_DEQUANT_AFFINE8, ID_QMV_AFFINE8, ID_QMV_AFFINE8_BIAS,
    ID_QUANTIZE_AFFINE8, QMV_AFFINE8_ENTRY, QUANTIZE_AFFINE8_ENTRY, QmvAffine8Params,
    QuantizeAffine8Params, compile_dequant_affine8_kernel, compile_qmv_affine8_kernel,
    compile_quantize_affine8_kernel, dequant_affine8_cpu, dequant_affine8_gpu, qmv_affine8_cpu,
    qmv_affine8_gpu, quantize_affine8_cpu, quantize_affine8_gpu, quantize_affine8_into_cpu,
};
pub use attention_gqa::{
    ATTENTION_GQA_COOPMAT_ENTRY, AttentionGqaParams, COOPMAT_FA_MIN_SEQ_LEN, COOPMAT_FA_TILE_BC,
    COOPMAT_FA_TILE_BR, COOPMAT_FA_WORKGROUP_SIZE, CausalTileMask, CoopMatFaTileStats,
    GQA_ATTENTION_WORKGROUP_SIZE, ID_ATTENTION_GQA_COOPMAT, ID_GQA_DECODE, ID_GQA_PREFILL,
    MASK_OPT_ALL_MASKED, MASK_OPT_PARTIAL, MASK_OPT_UNMASKED, attention_gqa_coopmat_cpu,
    attention_gqa_coopmat_gpu, attention_gqa_coopmat_stats_cpu,
    compile_attention_gqa_coopmat_kernel, flash_attn_mask_opt,
};
pub use attention_gqa_batched::{GqaCausalBatch, TransposedKeys, gqa_causal_batch_cpu};
pub use attention_gqa_decode::{KvRows, gqa_decode_rows_cpu, gqa_decode_rows_cpu_with_sinks};
pub use backward::*;
pub use bonsai::{
    BONSAI_DEQUANT_ENTRY, BONSAI_MIN_SUBGROUP_SIZE, BONSAI_QMV_ENTRY, BONSAI_WORKGROUP_SIZE,
    BonsaiKernelFormat, BonsaiQmvBindings, BonsaiQmvParams, HADAMARD_ROTATE_ENTRY,
    HadamardRotateBindings, HadamardRotateParams, HadamardRotateSpec, ID_BONSAI_DEQUANT,
    ID_BONSAI_QMV, ID_HADAMARD_ROTATE, bonsai_dequant_cpu, bonsai_dequant_gpu, bonsai_qmv_cpu,
    bonsai_qmv_gpu, compile_bonsai_dequant_kernel, compile_bonsai_qmv_kernel,
    compile_hadamard_rotate_kernel, hadamard_rotate_cpu, hadamard_rotate_gpu,
    pack_bonsai_weight_bytes_to_u32,
};
pub use conv::{CONV_WORKGROUP_SIZE, ID_SHORT_CONV1D_DECODE, ID_SHORT_CONV1D_PREFILL};
pub use elementwise::{
    ELEMENTWISE_WORKGROUP_SIZE, ID_ADD, ID_CLIP_NAN_GUARD, ID_CLIP_NAN_GUARD_INPLACE, ID_GELU_ERF,
    ID_GELU_TANH, ID_SILU, ID_SWIGLU, SWIGLU_MODE_GEGLU_MUL, SWIGLU_MODE_SIGMOID_DOT_GATE,
    SWIGLU_MODE_SILU_MUL, SWIGLU_WORKGROUP_SIZE, SwigluParams,
};
pub use embed_gather::{
    EMBED_GATHER_WORKGROUP_SIZE, EmbedGatherCpuInputs, EmbedGatherParams, ID_EMBED_GATHER_4BIT,
    embed_gather_4bit_cpu, embed_gather_4bit_gpu,
};
pub use gemm::{
    GEMM_TILE_K, GEMM_TILE_M, GEMM_TILE_N, GEMM_WORKGROUP_SIZE, GemmCpuInputs, GemmParams,
    GemmTensors, ID_GEMM, ID_GEMM_BIAS, gemm_cpu, gemm_gpu,
};
pub use gemm_f32::{
    GEMM_F32_ENTRY, GEMM_F32_TILE_K, GEMM_F32_TILE_M, GEMM_F32_TILE_N, GemmF32Params, GemmF32Spec,
    GemmLayout, ID_GEMM_F32, compile_gemm_f32_kernel, gemm_f32_cpu, gemm_f32_gpu, record_gemm_f32,
};
pub use gemv_lora::{
    DEFAULT_FUSED_LORA_RANK, GemvLoraParams, ID_GEMV_LORA_A, ID_GEMV_LORA_B_ADD,
    ID_LORA_DOWN_BATCH, ID_QMV_LORA_EPILOGUE, ID_RMSNORM_QMV_LORA_EPILOGUE, LORA_WORKGROUP_SIZE,
    LoraDownBatchParams, MAX_STACKED_LORA_PROJS, QmvLoraEpilogueParams,
    compile_fused_lora_epilogue_kernels, compile_lora_down_batch_with_rank, gemv_lora_a_cpu,
    gemv_lora_a_sync, gemv_lora_b_add_cpu, gemv_lora_b_add_sync, gemv_lora_cpu,
    lora_down_batch_cpu, qmv_4bit_lora_epilogue_cpu, rmsnorm_qmv_4bit_lora_epilogue_cpu,
};
pub use gqa_sinks::{
    GqaSinkKernelVariant, ID_GQA_DECODE_BF16_SINKS, ID_GQA_DECODE_FP8_E4M3_SINKS,
    ID_GQA_DECODE_SINKS, ID_GQA_PREFILL_CHUNK_BF16_SINKS, ID_GQA_PREFILL_CHUNK_FP8_E4M3_SINKS,
    ID_GQA_PREFILL_CHUNK_SINKS, ID_GQA_PREFILL_SINKS, compile_gqa_sink_indirect_kernel,
    get_or_compile_gqa_sink_kernel,
};
pub use image_patchify::{
    ID_IMAGE_PATCHIFY_BICUBIC, ID_IMAGE_PATCHIFY_BILINEAR, ID_IMAGE_PATCHIFY_VIDEO_BICUBIC,
    IMAGE_PATCHIFY_WORKGROUP_SIZE, ImagePatchifyCpuInputs, ImagePatchifyParams,
    ImageResampleFilter, image_patchify_cpu, image_patchify_gpu, image_patchify_gpu_slice,
};
pub use kda::{
    ID_GATE_HEAD, ID_KDA_CHUNK, ID_KDA_CHUNKWISE_WY, ID_KDA_COMPRESSED_STATE, ID_KDA_GATING,
    ID_KDA_NORM_QK, ID_KDA_PROLOGUE_FUSED, ID_KDA_RECURRENT, ID_KDA_RECURRENT_RMSNORM_GATED,
    ID_KDA_RECURRENT_STEP_KERNEL, KDA_COMPRESSED_STATE_ENTRY, KDA_PROLOGUE_FUSED_ENTRY,
    KDA_RECURRENT_RMSNORM_GATED_ENTRY, KDA_WORKGROUP_SIZE, KdaChunkwiseWyParams,
    KdaPrologueFusedCpuInputs, KdaPrologueFusedParams, KdaPrologueFusedTensors,
    KdaRecurrentRmsnormGatedCpuInputs, KdaRecurrentRmsnormGatedParams,
    KdaRecurrentRmsnormGatedTensors, compile_kda_chunkwise_wy_kernel,
    compile_kda_compressed_state_kernel, compile_kda_recurrent_step_batch_kernel,
    kda_chunkwise_wy_gpu, kda_prologue_fused_cpu, kda_prologue_fused_gpu,
    kda_recurrent_rmsnorm_gated_cpu, kda_recurrent_rmsnorm_gated_gpu, kda_recurrent_step_batch_gpu,
    record_kda_chunkwise_wy,
};
pub use kquant_blocks::{
    KquantBlocks, decode_iq4_xs_blocks, decode_q2_k_blocks, decode_q3_k_blocks, decode_q4_k_blocks,
    decode_q5_k_blocks, decode_q6_k_blocks, encode_iq4_xs_blocks, encode_q2_k_blocks,
    encode_q3_k_blocks, encode_q4_k_blocks, encode_q5_k_blocks, encode_q6_k_blocks,
};
pub use kv_precision::{
    GqaKvQuantParams, ID_GQA_DECODE_BF16, ID_GQA_DECODE_FP8_E4M3, ID_MLA_DECODE_BF16,
    ID_MLA_DECODE_FP8_E4M3, KV_PRECISION_WORKGROUP_SIZE, MlaKvGeom, MlaKvQuantParams,
    bf16_pairs_have_nan, extend_packed_bf16_words, gqa_decode_kv_cpu, gqa_decode_kv_gpu,
    mla_decode_absorbed_kv_cpu, mla_decode_absorbed_kv_gpu, pack_kv_bf16_words,
    pack_kv_fp8_e4m3_words, quantize_kv_bf16_f32, quantize_kv_fp8_e4m3_f32,
};
pub use mla::{
    ID_KV_B_PROJ, ID_MLA_DECODE, ID_MLA_DECODE_REDUCE, ID_MLA_DECODE_SPLITK,
    ID_MLA_DECODE_SPLITK_FP8_BF16, ID_MLA_PREFILL, ID_MLA_PREFILL_ABSORBED,
    ID_MLA_PREFILL_EXPANDED, MLA_DECODE_SPLITK_FP8_BF16_ENTRY,
    MLA_PREFILL_EXPANDED_CROSSOVER_TOKENS, MLA_SPLITK_MAX_SPLITS, MLA_SPLITK_TOKENS_PER_SPLIT,
    MLA_WORKGROUP_SIZE, MlaCustomKernels, MlaPrefillAbsorbedKernels, MlaPrefillAbsorbedParams,
    MlaReduceParams, MlaSplitKParams, compile_mla_decode_kernel,
    compile_mla_decode_reduce_indirect_kernel, compile_mla_decode_splitk_fp8_bf16_kernel,
    compile_mla_decode_splitk_kernels, compile_mla_kernels_for_dims,
    compile_mla_prefill_absorbed_kernels, mla_decode_cpu, mla_decode_splitk_cpu,
    mla_decode_splitk_preprojected_cpu, mla_prefill_absorbed_gpu, mla_splitk_num_splits,
    preproject_mla_q_absorbed_cpu, record_mla_prefill_absorbed,
};
pub use mlp::{
    DEFAULT_SWIGLU_OAI_ALPHA, DEFAULT_SWIGLU_OAI_LIMIT, GluKind, QUICK_GELU_ALPHA, glu_cpu,
    glu_down_proj_cpu, glu_eval_scalar, glu_gpu, glu_inplace_cpu,
};
pub use moe::{
    ID_FUSED_MOE_ROUTER, ID_MOE_COMBINE, ID_MOE_COMBINE_RESIDUAL, ID_MOE_ROUTER, ID_SORT_BY_EXPERT,
    ID_UNSORT, MOE_COMBINE_RESIDUAL_ENTRY, MOE_COMBINE_RESIDUAL_FLAG_GUARD,
    MOE_COMBINE_RESIDUAL_FLAG_SHARED, MOE_COMBINE_WORKGROUP_SIZE, MOE_ROUTER_WORKGROUP_SIZE,
    MoeCombineResidualParams, SORT_BY_EXPERT_WORKGROUP_SIZE,
};
pub use moe_csr::{
    GatherQmmCsrParams, GatherQmmCsrSwigluParams, ID_GATHER_QMM_CSR_4BIT,
    ID_GATHER_QMM_CSR_SWIGLU_4BIT, ID_MOE_CSR_BUILD_BUCKETS, ID_MOE_CSR_FILTER_CHUNK_TILES,
    MOE_CSR_ACTIVE_EXPERTS_WORD_INDEX, MOE_CSR_ACTIVE_TILES_WORD_INDEX,
    MOE_CSR_BUILD_WORKGROUP_SIZE, MOE_CSR_DOWN_INDIRECT_OFFSET_BYTES,
    MOE_CSR_FILTER_WORKGROUP_BYTES, MOE_CSR_GATE_UP_INDIRECT_OFFSET_BYTES, MOE_CSR_INDIRECT_WORDS,
    MOE_CSR_MAX_EXPERTS, MOE_CSR_MAX_WG_PER_DIM, MOE_CSR_QMM_WORKGROUP_BYTES,
    MOE_CSR_QMM_WORKGROUP_SIZE, MOE_CSR_TILE_K, MOE_CSR_TILE_M, MOE_CSR_TILE_N,
    MOE_CSR_WORDS_PER_ACTIVE_TILE, MoeCsrActiveTile, MoeCsrBuildBindings, MoeCsrBuildBucketsParams,
    MoeCsrExpertCap, MoeCsrFilterChunkParams, MoeCsrIndirectSummary, compile_gather_qmm_csr_kernel,
    compile_gather_qmm_csr_swiglu_kernel, compile_moe_csr_build_buckets_kernel,
    compile_moe_csr_filter_chunk_tiles_kernel, compute_csr_buckets_and_tiles_cpu,
    max_csr_active_tiles, record_moe_csr_build_buckets, record_moe_csr_filter_chunk_tiles,
};
pub use moe_kquant::{
    GATHER_QMV_KQUANT_ENTRY, ID_GATHER_QMV_KQUANT, ID_SWIGLU_DOWN_KQUANT, MoeKquantDispatchDims,
    MoeKquantParams, SWIGLU_DOWN_KQUANT_ENTRY, compile_gather_qmv_kquant_kernel,
    compile_swiglu_down_kquant_kernel, moe_kquant_dispatch_grid, record_gather_qmv_kquant_bindings,
    record_gather_qmv_kquant_windowed, record_swiglu_down_kquant_bindings,
};
pub use moe_mxfp4::{
    GATHER_QMV_MXFP4_ENTRY, ID_GATHER_QMV_MXFP4, ID_GATHER_QMV_MXFP4_BIAS, ID_SWIGLU_DOWN_MXFP4,
    ID_SWIGLU_DOWN_MXFP4_BIAS, MOE_MXFP4_ACCUMULATE_BIT, MOE_MXFP4_OUT_FEATURES_MASK,
    MOE_MXFP4_ROWS_PER_WG, MOE_MXFP4_SG16_WORKGROUP_SIZE, MOE_MXFP4_SWIGLU_CLAMPED,
    MOE_MXFP4_SWIGLU_OAI, MOE_MXFP4_SWIGLU_STANDARD, MOE_MXFP4_WORKGROUP_SIZE,
    MoeMxfp4DownBindings, MoeMxfp4GatherBindings, MoeMxfp4Params, SWIGLU_DOWN_MXFP4_ENTRY,
    gather_qmv_mxfp4_cpu, get_or_compile_moe_mxfp4_kernel, moe_mxfp4_dispatch_grid,
    mxfp4_expert_scale_stride_words, mxfp4_params_to_swiglu_variant, record_gather_qmv_mxfp4,
    record_swiglu_down_mxfp4, swiglu_down_proj_mxfp4_cpu, swiglu_variant_to_mxfp4_params,
};
pub use mrope_positions::{
    ID_MROPE_POSITIONS, MROPE_POSITIONS_WORKGROUP_SIZE, MropeParams, MropeSegment,
    mrope_positions_cpu, mrope_positions_flat_cpu, mrope_positions_gpu,
};
pub use multimodal_fit::{
    AllocationPhase, DEFAULT_MMPROJ_HEADROOM_BYTES, DeepStackVisualEmbeds, MmprojPlacement,
    Qwen3VlTextDecoder, VISION_2048_SYNTHETIC_TOKENS, WorstCaseGraphFitError,
    WorstCaseGraphReservation, WorstCaseGraphSpec, inject_deepstack_visual_residual,
    reserve_worst_case_graph,
};
pub use mxfp4_fp8::{
    DEFAULT_FP8_BLOCK_SIZE, FP8_E4M3_MAX_FINITE, Fp8E4m3QuantizedMat, ID_DEQUANT_FP8_E4M3,
    ID_DEQUANT_MXFP4, ID_QMV_FP8_E4M3, ID_QMV_MXFP4, MXFP4_FP8_WORKGROUP_SIZE, MXFP4_GROUP_SIZE,
    Mxfp4Fp8Params, Mxfp4QuantizedMat, dequant_fp8_e4m3, dequant_fp8_e4m3_gpu, dequant_mxfp4,
    dequant_mxfp4_gpu, qmv_fp8_e4m3, qmv_fp8_e4m3_gpu, qmv_mxfp4, qmv_mxfp4_gpu, quantize_fp8_e4m3,
    quantize_mxfp4, required_kernels_for_scheme,
};
pub use norm::{
    FUSED_ADD_RMS_NORM_ENTRY, FUSED_ADD_RMS_NORM_WORKGROUP_SIZE, FusedAddRmsNormParams,
    ID_FUSED_ADD_RMS_NORM, ID_LAYERNORM, ID_RMSNORM, ID_RMSNORM_GATED, ID_RMSNORM_GEMMA,
    ID_RMSNORM_INPLACE, NORM_WORKGROUP_SIZE, compile_fused_add_rms_norm_kernel,
    fused_add_rms_norm_cpu, fused_add_rms_norm_gpu, fused_add_rms_norm_unit_offset_cpu,
    render_fused_add_rms_norm_wgsl, rms_norm_unit_offset_cpu, rms_norm_unit_offset_gpu,
};
pub use norm_lowrank_gated::{
    ADD_ROUTED_EXPERT_BIAS_ENTRY, AddRoutedExpertBiasBindings, AddRoutedExpertBiasParams,
    CLAMP_GATE_UP_ENTRY, CLAMPED_SWIGLU_ENTRY, ClampGateUpBindings, ClampedSwigluBindings,
    ClampedSwigluParams, GIGACHAT_OPS_WORKGROUP_SIZE, ID_ADD_ROUTED_EXPERT_BIAS, ID_CLAMP_GATE_UP,
    ID_CLAMPED_SWIGLU, ID_MHC_STREAM_MIX, ID_MUL_SIGMOID, ID_NORM_LOWRANK_GATED, ID_OAI_SWIGLU,
    LOWRANK_GATED_NORM_MAX_CACHED_DIM, LOWRANK_GATED_NORM_MAX_RANK, LOWRANK_NORM_MIN_SUBGROUP_SIZE,
    LowRankGateWeightLayout, LowRankGatedNormBindings, LowRankGatedNormParams,
    MHC_DEFAULT_SINKHORN_ITERS, MHC_MAX_STREAMS, MHC_STREAM_MIX_ENTRY, MUL_SIGMOID_ENTRY,
    MhcMixMode, MhcStreamMixBindings, MhcStreamMixParams, MulSigmoidBindings, MulSigmoidParams,
    NORM_LOWRANK_GATED_ENTRY, NORM_LOWRANK_GATED_WORKGROUP_SIZE, OAI_SWIGLU_ENTRY, OaiSwigluParams,
    add_routed_expert_bias_cpu, clamp_gate_up_cpu, clamped_swiglu_cpu, clamped_swiglu_scalar,
    compile_add_routed_expert_bias_kernel, compile_clamp_gate_up_kernel,
    compile_clamped_swiglu_kernel, compile_mhc_stream_mix_kernel, compile_mul_sigmoid_kernel,
    compile_norm_lowrank_gated_kernel, compile_norm_lowrank_gated_with_layout,
    compile_oai_swiglu_kernel, device_supports_lowrank_norm_subgroups, mhc_coeff_len,
    mhc_pack_coeffs, mhc_pre_read_cpu, mhc_res_post_write_cpu, mhc_sinkhorn_project_cpu,
    mul_sigmoid_cpu, oai_swiglu_cpu, oai_swiglu_scalar, pack_lowrank_gate_bf16x2,
    record_add_routed_expert_bias, record_clamp_gate_up, record_clamped_swiglu,
    record_mhc_stream_mix, record_mul_sigmoid, record_norm_lowrank_gated,
    record_norm_lowrank_gated_with_layout, record_oai_swiglu, rmsnorm_lowrank_gated_batch_cpu,
    rmsnorm_lowrank_gated_cpu, swiglu_variant_scalar, transpose_lowrank_gate_down,
    unpack_lowrank_gate_bf16x2,
};
pub use pixel_unshuffle::{
    ID_PIXEL_UNSHUFFLE, ID_PIXEL_UNSHUFFLE_MEAN, PIXEL_UNSHUFFLE_WORKGROUP_SIZE,
    PixelUnshuffleParams, PixelUnshuffleReduce, pixel_unshuffle_cpu, pixel_unshuffle_gpu,
    pixel_unshuffle_gpu_slice,
};
pub use prerouter::{
    ID_PREROUTER, ID_PREROUTER_TOPK_PACK, ID_RESIDUAL_GATE_LOOKAHEAD, PREROUTER_TOPK_PACK_ENTRY,
    PrerouterParams, RESIDUAL_GATE_LOOKAHEAD_ENTRY, compile_prerouter_topk_pack_kernel,
    compile_residual_gate_lookahead_kernel, prerouter_cpu,
};
pub use prerouter_features::{
    EXPERT_HISTORY_EMPTY, ExpertHistorySlot, ID_PREROUTER_FEATURES,
    PREROUTER_FEATURES_WORKGROUP_SIZE, PrerouterFeaturesBindings, PrerouterFeaturesGeometry,
    PrerouterFeaturesParams, PrerouterFeaturesTensors, compile_prerouter_features_kernel,
    prerouter_features_cpu, prerouter_features_gpu, record_prerouter_features,
};
pub use q8_1::{
    DecodeScratch, GATHER_QMM_Q8_1_ENTRY, GATHER_QMM_Q8_1_MAX_M, GatherQmmGpuArgs,
    GatherQmmProjectionBuffers, GatherQmmQ8_1Params, ID_GATHER_QMM_Q8_1, ID_QGEMV_Q8_1,
    ID_QUANTIZE_Q8_1, PrefillScratch, Q8_1_BLOCK_ELEMS, Q8_1_WORDS_PER_BLOCK, QGEMV_Q8_1_ENTRY,
    QUANTIZE_Q8_1_ENTRY, QUANTIZE_Q8_1_WORKGROUP_SIZE, QgemvGpuArgs, QgemvProjectionBuffers,
    QgemvQ8_1Kernels, QgemvQ8_1Params, QuantizeQ8_1Params, compile_gather_qmm_q8_1_kernel,
    compile_qgemv_q8_1_kernel, compile_quantize_q8_1_kernel, cpu_gather_qmm_q8_1_reference,
    cpu_qgemv_q8_1_reference, record_gather_qmm_q8_1, record_qgemv_q8_1, record_quantize_q8_1,
    run_gather_qmm_q8_1_gpu, run_qgemv_q8_1_gpu, run_quantize_q8_1_gpu, unpack_gpu_q8_1_words,
};
pub use qgemm::{
    DEQUANT_WORKGROUP_SIZE, ID_DEQUANT_4BIT, ID_EMBED_LOOKUP_4BIT, ID_GATHER_QMV_4BIT,
    ID_GATHER_QMV_4BIT_MR16, ID_QMV_4BIT, ID_QMV_4BIT_BIAS, ID_RMSNORM_QMV, ID_SWIGLU_DOWN_PROJ,
    ID_SWIGLU_DOWN_PROJ_MR16, RMSNORM_QMV_WORKGROUP_SIZE, SwigluDownProjParams,
    render_qmv_wgsl_with_texel_buffer,
};
pub use qmv_kquant::{
    ID_MMQ_IQ4_XS, ID_MMQ_Q2_K, ID_MMQ_Q3_K, ID_MMQ_Q4_K, ID_MMQ_Q5_K, ID_MMQ_Q6_K, ID_QMV_IQ4_XS,
    ID_QMV_Q2_K, ID_QMV_Q3_K, ID_QMV_Q4_K, ID_QMV_Q5_K, ID_QMV_Q6_K, KQUANT_SCHEMES,
    KQUANT_SUPER_BLOCK_ELEMS, KquantLayout, KquantMatmulTensors, MMQ_KQUANT_ENTRY,
    MMQ_KQUANT_TILE_M, MMQ_KQUANT_TILE_N, MmqKquantParams, QMV_KQUANT_ENTRY,
    QMV_KQUANT_WORKGROUP_SIZE, QmvKquantParams, compile_mmq_kquant_kernel,
    compile_qmv_kquant_kernel, kquant_bytes_to_words, kquant_kernel_ids, kquant_matmul_cpu,
    kquant_row_bytes, kquant_weight_words, mmq_kquant_gpu, mmq_kquant_scratch_words,
    qmv_kquant_gpu, record_mmq_kquant, record_qmv_kquant,
};
pub use quantize::{
    ID_QUANTIZE_AFFINE4, QUANTIZE_AFFINE4_ENTRY, QUANTIZE_WORKGROUP_SIZE, QuantizeParams,
    compile_quantize_affine4_kernel, quantize_affine4_cpu, quantize_affine4_gpu,
    quantize_affine4_into_cpu,
};
pub use rope::{
    ID_MROPE_INTERLEAVED, ID_MROPE_NEOX, ID_ROPE_INTERLEAVED, ID_ROPE_NEOX, ID_ROPE_SHIFT_INPLACE,
    MROPE_DEFAULT_SECTION, ROPE_MODE_LINEAR, ROPE_MODE_MROPE, ROPE_SHIFT_INPLACE_ENTRY,
    ROPE_WORKGROUP_SIZE, RopeParams, RopeShiftInplaceParams, compile_rope_shift_inplace_kernel,
    compute_yarn_freq_and_mscale_cpu, imrope_yarn_cpu, imrope_yarn_gpu, mrope_interleaved_cpu,
    mrope_interleaved_gpu, mrope_interleaved_gpu_slice, mrope_neox_cpu, mrope_neox_gpu,
    mrope_neox_gpu_slice, rope_shift_inplace_cpu, rope_shift_inplace_gpu, rope_yarn_ramp_cpu,
    select_mrope_pos_cpu,
};
pub use router::{
    BITONIC_SELECT_MAX_EXPERTS, ID_ROUTER_GEMV_LOGITS, ID_ROUTER_TOPK_GROUP_SELECT,
    ID_SOFTMAX_TOPK, RADIX_SELECT_MIN_EXPERTS, ROUTER_FLAG_LOGIT_BIAS, ROUTER_FLAG_SOFTMAX,
    ROUTER_GEMV_LOGITS_ENTRY, ROUTER_TOPK_GROUP_SELECT_ENTRY, SPLIT_ROUTER_MIN_EXPERTS,
    float_to_sortable_u32, moe_topk_bitonic_select_cpu, moe_topk_radix_select_cpu,
    moe_topk_select_probs_cpu, router_gemv_logits_cpu, router_split_dispatch_gpu,
    sortable_u32_to_float,
};
pub use sampling::{
    DeviceTokenState, ID_ARGMAX, ID_ARGMAX_MASKED, ID_REPETITION_PENALTY, ID_SAMPLE_REDUCE,
    LM_HEAD_TOPK_PER_WG, SampleReduceParams, argmax_cpu, argmax_masked_cpu,
    compile_sample_reduce_kernel, compile_sample_reduce_with_top_k, lm_head_topk_sample_cpu,
    repetition_penalty_cpu, softmax_cpu,
};
pub use scatter_rows::{
    ID_SCATTER_ROWS, SCATTER_ROWS_WORKGROUP_SIZE, ScatterRowsParams, scatter_rows_cpu,
    scatter_rows_gpu,
};
pub use self_hosted_suite::*;
pub use stft_mel::{
    ID_STFT_MEL, MIN_MEL_ENERGY, MelScale, STFT_MEL_ENTRY, STFT_MEL_N_FFT, STFT_MEL_N_FREQS,
    STFT_MEL_WORKGROUP_SIZE, StftMelParams, create_mel_filterbank, stft_mel_cpu, stft_mel_gpu,
    stft_mel_gpu_slice,
};
pub use wht_kv::{
    GQA_DECODE_WHT_KV4_ENTRY, GQA_WHT_MAX_HEAD_DIM, GqaWhtKv4Bindings, GqaWhtKv4CpuInputs,
    GqaWhtKv4Params, GqaWhtKv4Spec, ID_GQA_DECODE_WHT_KV4, ID_MLA_DECODE_WHT_KV4, ID_WHT_KV_PACK,
    ID_WHT_PAGE_SCORE, ID_WHT_PAGE_TOPK, MLA_DECODE_WHT_KV4_ENTRY, MlaKvBBindings,
    MlaKvBWeightsRef, MlaWhtKv4Bindings, MlaWhtKv4CpuInputs, MlaWhtKv4Params, MlaWhtKv4Spec,
    WHT_ATTN_FLAG_HAS_HEAD_SINKS, WHT_ATTN_FLAG_HAS_SINK, WHT_ATTN_FLAG_USE_DC_MEAN,
    WHT_ATTN_FLAG_USE_Q4_KVB, WHT_GPU_BLOCK_64, WHT_GPU_BLOCK_128, WHT_INVALID_PAGE_INDEX,
    WHT_KV_PACK_ENTRY, WHT_PAGE_FLAG_Q_PREROTATED, WHT_PAGE_SCORE_ENTRY, WHT_PAGE_SCORE_MAX_DIM,
    WHT_PAGE_SCORE_NEG_INF, WHT_PAGE_TOPK_ENTRY, WHT_PAGE_TOPK_WORKGROUP_SIZE, WhtKvPackBindings,
    WhtKvPackParams, WhtKvPackSpec, WhtPageScoreParams, WhtPageScoreSpec, WhtPageTopkParams,
    WhtPageTopkSpec, centroid_record_words, get_or_compile_gqa_wht_kv4_kernel,
    get_or_compile_mla_wht_kv4_kernel, get_or_compile_wht_kv_pack_kernel,
    get_or_compile_wht_page_score_kernel, get_or_compile_wht_page_topk_kernel,
    gqa_decode_wht_kv4_cpu, gqa_decode_wht_kv4_gpu, mla_decode_wht_kv4_cpu, mla_decode_wht_kv4_gpu,
    mla_wht_kv4_token_words, pack_mla_wht_kv4_token_cpu, pack_page_centroid_record,
    record_gqa_decode_wht_kv4, record_mla_decode_wht_kv4, record_wht_kv_pack,
    record_wht_page_score, record_wht_page_topk, select_gpu_wht_block, wht_kv_pack_cpu,
    wht_kv_pack_gpu, wht_page_score_cpu, wht_page_score_gpu, wht_page_topk_cpu, wht_page_topk_gpu,
};

/// Translates a device error, preserving the distinction the engine acts on: a lost device is
/// unrecoverable and must not be retried, whereas any other failure is a plain compute error.
pub(crate) fn device_error(error: &gpu_compute::error::DeviceError) -> flm_common::Error {
    let reason = error.to_string();
    if matches!(*error, gpu_compute::error::DeviceError::DeviceLost { .. }) {
        flm_common::Error::DeviceLost(reason)
    } else {
        flm_common::Error::Compute(reason)
    }
}

/// Compiles a kernel from the sole `TEST_MATRIX` variant of a single-variant shader template.
///
/// The `L103` templates (`kda_compressed_state`, `mla_decode_splitk_fp8_bf16`, `moe_gemv_4bit`,
/// `prerouter_topk_pack`, `residual_gate_lookahead`) declare exactly one parameter combination, so
/// their first `TEST_MATRIX` entry *is* the production variant. Callers pass
/// `TEST_MATRIX.first().copied().map(Params::expand)`, keeping this helper template-agnostic.
///
/// # Errors
///
/// Returns [`flm_common::Error::Compute`] if the template declares no variant, template expansion
/// fails, or pipeline compilation fails; a lost device surfaces as [`flm_common::Error::DeviceLost`].
pub(crate) fn compile_single_variant_kernel(
    device: &dyn gpu_compute::ComputeDevice,
    id: gpu_compute::kernel::KernelId,
    entry_point: &str,
    expanded: Option<wgsl_tmpl::Result<String>>,
) -> flm_common::Result<std::sync::Arc<dyn gpu_compute::kernel::ComputeKernel>> {
    let wgsl = expanded
        .ok_or_else(|| flm_common::Error::Compute(format!("empty {id} TEST_MATRIX")))?
        .map_err(|e| flm_common::Error::Compute(format!("expand {id} failed: {e}")))?;
    device
        .compile(&gpu_compute::KernelSpec {
            id,
            entry_point,
            source: gpu_compute::KernelSource::Wgsl {
                source: &wgsl,
                template: None,
            },
        })
        .map_err(|e| match device_error(&e) {
            flm_common::Error::Compute(reason) => {
                flm_common::Error::Compute(format!("compile {id} failed: {reason}"))
            }
            other => other,
        })
}

/// Records a single kernel dispatch on a fresh recorder, submits it, and blocks until the device
/// reports completion.
///
/// Backend-neutral: it drives the [`gpu_compute`] traits only, so the same call runs on Vulkan
/// or WebGPU depending on which device is passed.
///
/// # Errors
///
/// Returns [`flm_common::Error::DeviceLost`] if the device is lost while recording, submitting or
/// waiting, and [`flm_common::Error::Compute`] for any other dispatch failure.
pub fn dispatch_kernel_sync<P: gpu_compute::layout::ShaderType>(
    device: &dyn gpu_compute::ComputeDevice,
    kernel: &dyn gpu_compute::kernel::ComputeKernel,
    grid: gpu_compute::dispatch::Dispatch,
    bindings: &[&dyn gpu_compute::Binding],
    params: &P,
) -> flm_common::Result<()> {
    attention_gqa::validate_qkv_prep_push_constants(kernel.id(), bytemuck::bytes_of(params))?;
    let mut recorder = device.recorder().map_err(|e| device_error(&e))?;

    let buffer_refs: Vec<_> = bindings
        .iter()
        .map(|b| gpu_compute::buffer::BufferRef {
            buffer: b.buffer(),
            offset_bytes: b.offset_bytes(),
            len_bytes: b.size_bytes(),
        })
        .collect();

    crate::registry::dispatch_with(recorder.as_mut(), kernel, grid, &buffer_refs, params)
        .map_err(|e| device_error(&e))?;

    recorder
        .submit()
        .map_err(|e| device_error(&e))?
        .wait()
        .map_err(|e| device_error(&e))
}

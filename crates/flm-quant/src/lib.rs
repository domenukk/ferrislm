#![doc = include_str!("../README.md")]
//! 4-bit and 8-bit affine quantization, CPU dequantization, and quantized matrix routines for ferrisLM.
#![forbid(unsafe_code)]

/// 8-bit affine quantization, dequantization, and qmv routines (`WeightScheme::Affine8`).
pub mod affine8;
/// Arbitrary sub-byte MLX affine quantization (`2`, `3`, `5`, and `6` bits per weight).
pub mod affine_bits;
/// PrismML `Ternary-Bonsai` block quantization codecs (`Q1_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`).
pub mod bonsai_ternary;
/// Activation `TapPoint`s and calibration-based 4-bit quantizers (`GPTQ` and `AWQ`, `L74.B.3`).
pub mod calibration;
/// Floating-point and bfloat16 format conversion helpers.
pub mod convert;
/// 4-bit affine dequantisation routines.
pub mod dequant;
/// Error types for quantization routines.
pub mod error;
/// Bit-packing, nibble layout, and quantization block formats.
pub mod format;
pub mod gguf_blocks;
/// Lossless GGUF `Q4_0` weights in interleaved 8-row tiles for CPU GEMV/GEMM.
pub mod gguf_q4_0;
pub mod gguf_tables;
pub mod gguf_transcode;
/// PrismML `prism.hadamard.*` metadata parser and normalized Sylvester Walsh-Hadamard transform.
pub mod hadamard_prism;
pub mod iq4_nl;
pub mod k_quants;
/// Layout validation and grouping calculations.
pub mod layout;
/// CPU matrix-vector and matrix-matrix multiplication over quantized tensors.
pub mod matmul;
/// Microscaling FP4 and Block FP8 quantization routines.
pub mod mxfp4_fp8;
/// NVIDIA micro-scaling 4-bit floating-point (`GGML_TYPE_NVFP4`, type `40`) codec.
pub mod nvfp4;
/// Streaming `flm quantize` pipeline, header-only planning, and verification pass (`L74.B.1`).
pub mod pipeline;
pub mod plane_split;
/// Versioned per-tensor quantization policy table (`L74.B.1`).
pub mod policy;
/// Quantization mix presets and per-tensor type resolution rules (`L144.C.1`).
pub mod presets;
/// CPU `BlockQ8_1` activation quantization and 4-row integer SIMD GEMV/GEMM (`L110.A.1`).
pub mod q8_act;
/// 4-bit affine quantization routines (`RoundToNearest` and `MseSearch`).
pub mod quantize;
/// Interleaved 4-row tile weight repacking (`Q4_Tile4x8`, `L110.A.3`, `L141.C.1`).
pub mod repack;
pub mod repack_gguf;
pub mod repack_rows;
/// Dimensions, shape calculations, and parameter traits for quantized tensors.
pub mod shape;
pub mod strata;
pub mod wht_kv;

pub use affine_bits::{
    AFFINE_BITS_PER_U32, AFFINE_BITS_SUPPORTED_GROUP_SIZES, AffineBitsQuantizedMat,
    AffineSubByteBits, affine_bits_words_per_group, dequant_affine_bits, dequant_affine_bits_row,
    dequant_affine_bits_row_bf16_or_f16, pack_affine_bits_code, pack_u16_sb_words,
    packed_affine_bits_row_words, packed_affine_bits_sb_words, qmv_affine_bits,
    qmv_affine_bits_packed_sb, quantize_affine_bits, quantize_affine_bits_element,
    quantize_affine_bits_with_scale_dtype, unpack_affine_bits_code,
};
pub use affine8::{
    Affine8QuantizedMat, INV_MAX_BYTE_F32, MAX_BYTE_F32, MAX_BYTE_U8, dequant_affine8,
    dequant_affine8_row, dequant_affine8_row_f16, estimate_group_scale_bias_affine8, qmm_affine8,
    qmv_affine8, qmv_affine8_f16, quantize_affine8, quantize_affine8_default,
    quantize_affine8_into, quantize_affine8_row, quantize_affine8_row_f16, quantize_element_byte,
};
pub use bonsai_ternary::{
    PQ2_0_BLOCK_BYTES, PQ2_0_BLOCK_ELEMS, PQ2_0_QS_BYTES, PQ2_0_TYPE_CODE, PTQ1_0_BLOCK_BYTES,
    PTQ1_0_BLOCK_ELEMS, PTQ1_0_D_OFFSET, PTQ1_0_POW3, PTQ1_0_QH_BYTES, PTQ1_0_QH_OFFSET,
    PTQ1_0_QS_BYTES, PTQ1_0_STAGES, PTQ1_0_TRIT_LUT, PTQ1_0_TYPE_CODE, Q1_0_BLOCK_BYTES,
    Q1_0_BLOCK_ELEMS, Q1_0_QS_BYTES, Q1_0_TYPE_CODE, Q2_0_BLOCK_BYTES, Q2_0_BLOCK_ELEMS,
    Q2_0_CODE_LUT, Q2_0_QS_BYTES, Q2_0_TYPE_CODE, dequant_pq2_0_block, dequant_pq2_0_row,
    dequant_ptq1_0_block, dequant_ptq1_0_row, dequant_q1_0_block, dequant_q1_0_row,
    dequant_q2_0_block, dequant_q2_0_row, dot_pq2_0_block_simd, dot_pq2_0_f32,
    dot_ptq1_0_block_simd, dot_ptq1_0_f32, dot_q1_0_block_simd, dot_q1_0_f32, dot_q2_0_block_simd,
    dot_q2_0_f32, qmv_bonsai_f32, quantize_matrix_pq2_0_ternary, quantize_matrix_ptq1_0,
    quantize_matrix_q2_0_ternary, quantize_pq2_0_block, quantize_pq2_0_ternary_block,
    quantize_ptq1_0_block, quantize_q1_0_block, quantize_q2_0_block, quantize_q2_0_ternary_block,
};
pub use calibration::{
    AWQ_ALPHA_GRID_STEPS, AWQ_CLIP_GRID_STEPS, AwqQuantized4, AwqScaleAccumulator,
    CalibrationJobReceipt, CalibrationTapTable, DEFAULT_GPTQ_DAMPING, GptqHessianAccumulator,
    GptqQuantized4, ImportanceAccumulator, ImportanceMatrix, ImportanceRow,
    META_CALIBRATION_DIGEST, META_CALIBRATION_METHOD, TapKind, TapPoint,
    calibrate_and_quantize_tiny_checkpoint, collect_imatrix_from_tiny_checkpoint,
    evaluate_checkpoint_kl_divergence, evaluate_kquant_and_iquant_imatrix_suite, quantize_awq4,
    quantize_gptq4, quantize_tiny_checkpoint_with_imatrix, weighted_reconstruction_sq_err,
};
pub use convert as fp16;
pub use convert::{
    BF16_SIGN_SHIFT, bf16_bits_to_f32, bf16_bytes_to_f32_slice, bf16_bytes_to_f32_vec,
    f16_bits_to_f32, f16_bytes_to_f32_slice, f16_bytes_to_f32_vec, f32_to_bf16_bits,
    f32_to_f16_bits,
};
pub use dequant::{
    dequant, dequant_affine_row, dequant_gguf_tensor, dequant_into, dequant_row, dequant_row_bf16,
    dequant_row_f16, dequant_row_with_scale_dtype,
};
pub use error::QuantError;
pub use flm_safetensors::GgufTensorType;
pub use format::{
    AFFINE8_WORDS_PER_GROUP, BITS, BYTE_MASK, BYTES_PER_U32, GROUP_SIZE, NIBBLE_BITS, NIBBLE_MASK,
    NIBBLES_PER_U32, WORDS_PER_GROUP, num_groups, pack_bytes_u32, pack_nibbles,
    packed_affine8_row_words, packed_row_words, unpack_nibble, unpack_u32_bytes,
    unpack_u32_bytes_f32, unpack_u32_nibbles, unpack_u32_nibbles_f32,
};
pub use gguf_blocks::BlockQ8_0;
pub use gguf_q4_0::{BLOCK_Q4_0_BYTES, Q4_0x8Matrix};
pub use gguf_transcode::{
    GgufTranscode, TQ1_0_SCALE_OFFSET, TQ2_0_SCALE_OFFSET, repack_ternary_gguf,
};
pub use hadamard_prism::{
    META_PRISM_HADAMARD_AXIS, META_PRISM_HADAMARD_BLOCK_SIZE,
    META_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES, META_PRISM_HADAMARD_PREFIX,
    META_PRISM_HADAMARD_SIGN_MODE, META_PRISM_HADAMARD_SIGN_VALUES,
    META_PRISM_HADAMARD_SIGN_WIDTHS, META_PRISM_HADAMARD_TIED_OUTPUT,
    META_PRISM_HADAMARD_TRANSFORM, META_PRISM_HADAMARD_VERSION, META_PRISM_HADAMARD_WEIGHT_NAMES,
    PRISM_AXIS_INPUT_LAST_DIM, PRISM_HADAMARD_MAX_BLOCK_SIZE, PRISM_HADAMARD_MIN_BLOCK_SIZE,
    PRISM_HADAMARD_VERSION_1, PRISM_HADAMARD_VERSION_2, PRISM_SIGN_MODE_EXPLICIT,
    PRISM_SIGN_MODE_IDENTITY, PRISM_TRANSFORM_NORMALIZED_SYLVESTER, PrismHadamardAxis,
    PrismHadamardMetadata, PrismHadamardSignMode, PrismHadamardTransform, PrismRotationDirection,
    TENSOR_PRISM_HADAMARD_SIGNS_PREFIX, prism_fwht_block_inplace, prism_inv_sqrt_block,
    prism_normalized_fwht_block_inplace, prism_rotate_input_row_inplace, prism_rotate_matrix_rows,
    prism_unrotate_inverse_row_inplace, validate_prism_block_size,
};
pub use iq4_nl::*;
pub use k_quants::*;
pub use matmul::{
    QuantizedMatrix, QuantizedRow, QuantizedShape, ScaleBiasParam, StackedQuantizedWeights,
    TileParam, compute_full_group_dot, compute_qmv_rows_with_optional_repacked_4x8,
    compute_tail_group_dot, compute_x_group_sums, dot_product_nibbles_chunk,
    dot_product_nibbles_partial, gather_qmv, qmm, qmm_invocations, qmv, qmv_4bit_cpu,
    qmv_4bit_f16_cpu, qmv_generic, qmv_invocations, qmv_scratch, quant_row_dot,
    reset_matmul_telemetry,
};
pub use mxfp4_fp8::{
    DEFAULT_FP8_BLOCK_SIZE, E2M1_MAX_MAG, E2M1_TABLE, E8M0_BIAS, E8M0_MAX, E8M0_MIN,
    FP8_E4M3_EXP_BIAS, FP8_E4M3_MAX_FINITE, FP8_E4M3_SUBNORMAL_STEP, Fp8E4m3QuantizedMat,
    GGUF_MXFP4_AFFINE8_BIAS_UNITS, GGUF_MXFP4_AFFINE8_CODES, GGUF_MXFP4_BLOCK_BYTES,
    GGUF_MXFP4_KVALUES, GGUF_MXFP4_QS_BYTES, GGUF_MXFP4_TYPE_ID, MXFP4_GROUP_SIZE,
    MXFP4_WORDS_PER_GROUP, Mxfp4QuantizedMat, dequant_fp8_e4m3, dequant_gguf_mxfp4,
    dequant_gguf_mxfp4_block, dequant_mxfp4, dequant_mxfp4_row, e2m1_to_f32, e8m0_to_f32,
    f32_to_e2m1, f32_to_e8m0_scale, f32_to_fp8_e4m3, fp8_e4m3_to_f32, ggml_e8m0_to_fp32_half,
    gguf_mxfp4_kvalue, gguf_mxfp4_nibble_to_affine8_code, gguf_mxfp4_to_quantized_mat,
    pack_e8m0_scales_zero_padded_into, pack_u8_slice_to_u32, qmm_gguf_mxfp4, qmm_mxfp4,
    qmv_fp8_e4m3, qmv_gguf_mxfp4, qmv_mxfp4, quantize_fp8_e4m3, quantize_gguf_mxfp4_block,
    quantize_mxfp4, repack_gguf_mxfp4_into_packed_u32, repack_gguf_mxfp4_into_slices,
    repack_gguf_mxfp4_into_slot_bytes,
};
pub use nvfp4::{
    BlockNvfp4, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS, NVFP4_BLOCK_SHIFT, NVFP4_E2M1_MAX_MAG,
    NVFP4_FP4_E2M1_LUT, NVFP4_GGML_TYPE_ID, NVFP4_PACKED_BYTES, NVFP4_SUBBLOCK_ELEMS,
    NVFP4_SUBBLOCK_PACKED_BYTES, NVFP4_SUBBLOCKS_PER_BLOCK, NVFP4_UE4M3_EXP_BIAS,
    NVFP4_UE4M3_MAX_CODE, NVFP4_UE4M3_MAX_FINITE, NVFP4_UE4M3_NAN_CODE, NVFP4_UE4M3_SUBNORMAL_STEP,
    dequant_nvfp4_row, dequant_nvfp4_row_scaled, dot_nvfp4_f32, f32_to_ue4m3, nvfp4_row_bytes,
    quantize_nvfp4_row, quantize_nvfp4_row_to_vec, ue4m3_to_f32, ue4m3_to_f32_strict,
};
pub use pipeline::{
    CONFIG_JSON_FILENAME, FileHeaderReader, LoadedMatrix, META_BASE_DIGEST_SHA256,
    META_PREROUTER_STALE, META_PREROUTER_STALE_REASON, META_PREROUTER_TRAINED_BASE_DIGEST,
    META_TENSOR_MSE_PREFIX, META_TENSOR_SCALE_DTYPE_PREFIX, META_TENSOR_SCHEME_PREFIX,
    PrerouterSpeculationPolicy, QuantizeJobReceipt, QuantizeJobRequest, QuantizePlanOutcome,
    SCALE_DTYPE_STR_BF16, SCALE_DTYPE_STR_F16, TinyCheckpointModel, detect_tied_word_embeddings,
    estimate_quantized_output_bytes, evaluate_prerouter_staleness, find_colocated_prerouter,
    inspect_prerouter_speculation_policy, plan_quantize_checkpoint, quantize_checkpoint,
    query_destination_free_bytes, scale_dtype_as_str, verify_quantized_checkpoint,
};
pub use plane_split::{
    Affine4BitPlaneSplitBundle, EDGE0_EXPERT_BUNDLE_BYTES, EDGE0_EXPERT_NUM_GROUPS,
    EDGE0_EXPERT_TOTAL_WEIGHTS, EXPERT_BUNDLE_UPLOAD_BYTES, PLANE_SPLIT_GROUP_SIZE,
    PLANE0_MSB_WEIGHT_BYTES, PLANE0_NORMS_BIASES_BYTES, PLANE0_SCALES_ZEROS_BYTES,
    PLANE0_TOTAL_BYTES, PLANE1_EXTRA_SCALE_BYTES, PLANE1_TOTAL_BYTES, Plane0MsbBase,
    Plane1LsbDelta, PlaneSplitScheme, STAGE1_UP_GATE_BYTES, STAGE2_DOWN_BYTES, StreamMode,
    TimelineStageEvent, TwoStageUploadReceipt, UploadTimelineGate, reconstruct_u4_exact,
    reconstruct_u4_soft_miss,
};
pub use policy::{
    POLICY_TABLE_VERSION, PolicyDecision, PolicyRule, QuantizationPolicyTable, TensorClass,
    WeightScheme, WeightScheme as PolicyWeightScheme,
};
pub use presets::*;
pub use q8_act::*;
pub use quantize::{
    BIT_WIDTH_2, BIT_WIDTH_3, BIT_WIDTH_4, DEFAULT_HOT_EXPERT_FRACTION, Estimator, ExpertBitWidth,
    F16_MIN_POSITIVE_NORMAL, FrequencyStratifiedEvalSummary, INV_MAX_NIBBLE_F32,
    LayerExpertActivationHistogram, MAX_NIBBLE_F32, MAX_NIBBLE_U8, MAX_Q2_F32, MAX_Q2_U8,
    MAX_Q3_F32, MAX_Q3_U8, MSE_SEARCH_GRID_STEPS, MSE_SEARCH_SHRINK_STEP,
    MixedPrecisionExpertBundle, QuantizedAffine4, QuantizedMixedAffine, compute_group_sq_err,
    dequant_expert_bundle_mixed, dequant_mixed_affine, estimate_group_scale_bias,
    evaluate_frequency_stratified_layer_quant, expert_bundle_bytes_for_bit_width,
    flush_f16_subnormal_to_zero, group_mse, is_f16_subnormal, is_f16_subnormal_bits,
    quantize_affine4, quantize_affine4_default, quantize_affine4_into, quantize_affine4_row,
    quantize_affine4_row_bf16, quantize_affine4_row_f16, quantize_element_nibble,
    quantize_expert_bundle_mixed, quantize_mixed_affine, requires_subnormal_escalation,
    resolve_scale_dtype,
};
pub use repack::*;
pub use repack_rows::{REPACK_ROWS_PER_BLOCK, repack_q4_tile_4x8_rows};
pub use wht_kv::{
    GAUSS_LLOYD_MAX_2BIT_CODEBOOK, GAUSS_LLOYD_MAX_2BIT_POS, GAUSS_LLOYD_MAX_2BIT_THRESH,
    GAUSS_LLOYD_MAX_4BIT_CODEBOOK, GAUSS_LLOYD_MAX_4BIT_POS, GAUSS_LLOYD_MAX_4BIT_SQ,
    GAUSS_LLOYD_MAX_4BIT_THRESH, PageCentroid, WHT_BLOCK_SIZES_DESC, WHT_KV4_BYTES_PER_SUPERBLOCK,
    WHT_KV4_SUBBLOCK_ELEMS, WHT_KV4_SUPERBLOCK_ELEMS, WHT_KV4_WORDS_PER_SUBBLOCK,
    WHT_KV4_WORDS_PER_SUPERBLOCK, WHT_MAX_BLOCK_SIZE, WHT_MIN_BLOCK_SIZE, WHT_RADEMACHER_SEED,
    WHT_RADEMACHER_SIGN_WORD_0, WHT_RADEMACHER_SIGN_WORD_1, WHT_RADEMACHER_SIGN_WORD_2,
    WHT_RADEMACHER_SIGN_WORD_3, WHT_RADEMACHER_SIGN_WORDS, WHT_SKETCH_BYTES_PER_SUPERBLOCK,
    WHT_SKETCH_CODES_PER_WORD, WHT_SKETCH_HALF_SUPERBLOCK_WORDS, WHT_SKETCH_SUBBLOCK_ELEMS,
    WHT_SKETCH_SUPERBLOCK_ELEMS, WHT_SKETCH_WORDS_PER_SUBBLOCK, WHT_SKETCH_WORDS_PER_SUPERBLOCK,
    WhtKeyDcMean, axpy_centroid_v, axpy_wht_kv4_rotated, centroid_bf16_words, centroid_logit,
    compute_key_dc_mean, decode_gauss2, decode_gauss4, dequant_wht_kv4_rotated,
    dot_wht_2bit_prerotated, dot_wht_kv4_prerotated, fold_dc_mean_into_sink_logit,
    fold_dc_mean_query_bias, pack_f32_to_bf16_words, pack_wht_2bit_sketch_from_rotated,
    pack_wht_2bit_sketch_row, pack_wht_kv4_and_sketch_into_rotated, pack_wht_kv4_from_rotated,
    pack_wht_kv4_row, pack_wht_kv4_row_rms_only, pack_wht_kv4_row_with_sketch,
    quantize_gauss2_unit, quantize_gauss4_unit, rademacher_sign, rademacher_sign_bit,
    score_far_page_max, select_topk_pages_ascending, select_wht_block_size, unpack_wht_kv4_row,
    validate_wht_block_size, wht_inv_sqrt_block, wht_kv4_bytes_for_elements,
    wht_kv4_words_for_elements, wht_rotate_block_inplace, wht_rotate_row_inplace,
    wht_sketch_2bit_bytes_for_elements, wht_sketch_2bit_words_for_elements,
    wht_unrotate_block_inplace, wht_unrotate_row_inplace,
};

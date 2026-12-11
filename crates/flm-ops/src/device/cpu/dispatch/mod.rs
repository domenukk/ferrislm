//! Canonical kernel enumeration, identification, and CPU reference dispatch.

mod affine8_ext;
mod affine_bits;
mod audio;
mod common;
mod elementwise_norm;
mod gqa_qkv_prep;
mod image;
mod moe_mxfp4;
mod moe_router;
mod qgemm;
mod sequence_attention;
mod wht_kv;

pub use affine_bits::AffineBitsCpuSpec;
use common::ERR_UNKNOWN_KERNEL;
use gpu_compute::{
    buffer::BufferRef,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::{ComputeKernel, KernelId, KernelSpec},
};

use crate::kernels::{
    affine_bits::{ID_GATHER_QMV_AFFINE_BITS, ID_QMV_AFFINE_BITS, ID_SWIGLU_DOWN_AFFINE_BITS},
    affine8::{
        ID_DEQUANT_AFFINE8, ID_QMV_AFFINE8, ID_QMV_AFFINE8_BIAS, ID_QMV_AFFINE8_FAST,
        ID_QUANTIZE_AFFINE8,
    },
    attention_gqa::{ID_GQA_DECODE, ID_GQA_PREFILL, ID_GQA_QKV_PREP_F32},
    conv::{ID_SHORT_CONV1D_DECODE, ID_SHORT_CONV1D_PREFILL},
    elementwise::{
        ID_ADD, ID_CLIP_NAN_GUARD, ID_CLIP_NAN_GUARD_INPLACE, ID_GELU_ERF, ID_GELU_TANH, ID_SILU,
        ID_SWIGLU,
    },
    embed_gather::ID_EMBED_GATHER_4BIT,
    gemm::{ID_GEMM, ID_GEMM_BIAS},
    gemm_f32::ID_GEMM_F32,
    gemv_lora::{
        ID_GEMV_LORA_A, ID_GEMV_LORA_B_ADD, ID_LORA_DOWN_BATCH, ID_QMV_LORA_EPILOGUE,
        ID_RMSNORM_QMV_LORA_EPILOGUE,
    },
    gqa_sinks::{
        ID_GQA_DECODE_BF16_SINKS, ID_GQA_DECODE_FP8_E4M3_SINKS, ID_GQA_DECODE_SINKS,
        ID_GQA_PREFILL_CHUNK_BF16_SINKS, ID_GQA_PREFILL_CHUNK_FP8_E4M3_SINKS,
        ID_GQA_PREFILL_CHUNK_SINKS, ID_GQA_PREFILL_SINKS,
    },
    image_patchify::{
        ID_IMAGE_PATCHIFY_BICUBIC, ID_IMAGE_PATCHIFY_BILINEAR, ID_IMAGE_PATCHIFY_VIDEO_BICUBIC,
        ImageResampleFilter,
    },
    kda::{ID_GATE_HEAD, ID_KDA_CHUNK, ID_KDA_GATING, ID_KDA_NORM_QK, ID_KDA_RECURRENT},
    mla::{
        ID_MLA_ABSORB_Q, ID_MLA_DECODE, ID_MLA_DECODE_DSA, ID_MLA_DECODE_REDUCE,
        ID_MLA_DECODE_SPLITK, ID_MLA_PREFILL,
    },
    moe::{
        ID_FUSED_MOE_ROUTER, ID_MOE_COMBINE, ID_MOE_ROUTER, ID_ROUTER_GEMV_LOGITS,
        ID_ROUTER_TOPK_GROUP_SELECT, ID_SORT_BY_EXPERT, ID_UNSORT,
    },
    moe_mxfp4::{
        ID_GATHER_QMV_MXFP4, ID_GATHER_QMV_MXFP4_BIAS, ID_SWIGLU_DOWN_MXFP4,
        ID_SWIGLU_DOWN_MXFP4_BIAS,
    },
    mrope_positions::ID_MROPE_POSITIONS,
    mxfp4_fp8::{ID_DEQUANT_FP8_E4M3, ID_DEQUANT_MXFP4, ID_QMV_FP8_E4M3, ID_QMV_MXFP4},
    norm::{ID_LAYERNORM, ID_RMSNORM, ID_RMSNORM_GATED, ID_RMSNORM_GEMMA, ID_RMSNORM_INPLACE},
    norm_lowrank_gated::{
        ID_ADD_ROUTED_EXPERT_BIAS, ID_CLAMP_GATE_UP, ID_CLAMPED_SWIGLU, ID_MHC_STREAM_MIX,
        ID_MUL_SIGMOID, ID_NORM_LOWRANK_GATED, ID_OAI_SWIGLU, LowRankGateWeightLayout,
    },
    pixel_unshuffle::{ID_PIXEL_UNSHUFFLE, ID_PIXEL_UNSHUFFLE_MEAN, PixelUnshuffleReduce},
    prerouter::ID_PREROUTER,
    qgemm::{
        ID_DEQUANT_4BIT, ID_EMBED_LOOKUP_4BIT, ID_GATHER_QMV_4BIT, ID_QMV_4BIT, ID_QMV_4BIT_BIAS,
        ID_RMSNORM_QMV, ID_SWIGLU_DOWN_PROJ,
    },
    quantize::ID_QUANTIZE_AFFINE4,
    rope::{
        ID_MROPE_INTERLEAVED, ID_MROPE_NEOX, ID_ROPE_INTERLEAVED, ID_ROPE_NEOX,
        ID_ROPE_SHIFT_INPLACE,
    },
    router::{ID_MOE_TOPK_RADIX_SELECT, ID_SOFTMAX_TOPK},
    sampling::{
        ID_ARGMAX, ID_ARGMAX_MASKED, ID_REPETITION_PENALTY, ID_ROUTER_RESOLVE_SLOTS,
        ID_SAMPLE_REDUCE,
    },
    scatter_rows::ID_SCATTER_ROWS,
    stft_mel::ID_STFT_MEL,
    wht_kv::{
        ID_GQA_DECODE_WHT_KV4, ID_MLA_DECODE_WHT_KV4, ID_WHT_KV_PACK, ID_WHT_PAGE_SCORE,
        ID_WHT_PAGE_TOPK,
    },
};

/// Exhaustive enumeration of all canonical compute kernels supported by Flm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CanonicalKernel {
    /// Elementwise addition `out[i] = a[i] + b[i]`, the residual add.
    Add,
    /// `SiLU` activation.
    Silu,
    /// `GELU` (erf approximation) activation.
    GeluErf,
    /// `GELU` (tanh approximation) activation.
    GeluTanh,
    /// NaN and hidden clip safety guard (Trap T1).
    ClipNanGuard,
    /// In-place NaN and hidden clip safety guard (`clip_nan_guard_inplace`).
    ClipNanGuardInplace,
    /// `SwiGLU` gated activation.
    Swiglu,
    /// Standard `RMSNorm`.
    RmsNorm,
    /// In-place `RMSNorm` (`rmsnorm_inplace`).
    RmsNormInplace,
    /// Gemma `(1 + w)` `RMSNorm`.
    RmsNormGemma,
    /// Gated `RMSNorm`.
    RmsNormGated,
    /// `LayerNorm` with mean subtraction and bias.
    LayerNorm,
    /// 4-bit affine quantized GEMV decode.
    Qmv4Bit,
    /// 4-bit affine quantized GEMV decode with projection bias.
    Qmv4BitBias,
    /// Expert-indexed gather 4-bit GEMV decode.
    GatherQmv4Bit,
    /// 4-bit tensor dequantization.
    Dequant4Bit,
    /// Single-token embedding row dequantization.
    EmbedLookup4Bit,
    /// Batched embedding gather and dequantization for prefill.
    EmbedGather4Bit,
    /// Fused `RMSNorm` + 4-bit GEMV decode.
    RmsNormQmv,
    /// Fused `SwiGLU` + 4-bit down-projection GEMV decode.
    SwigluDownProj,
    /// Low-rank adapter intermediate GEMV decode ($h = A \cdot x$).
    GemvLoraA,
    /// Low-rank adapter accumulate GEMV decode ($y \mathrel{+}= \text{scale} \cdot (B \cdot h)$).
    GemvLoraBAdd,
    /// 2D workgroup-tiled 4-bit GEMM ($C = A \cdot W^T$).
    Gemm4Bit,
    /// 2D workgroup-tiled 4-bit GEMM with projection bias.
    Gemm4BitBias,
    /// Sigmoid group `MoE` router (Traps T5, T6, T7).
    MoeRouter,
    /// On-device Two-Tier `DeviceResidencyLut` slot resolution (`L75.H.1`).
    RouterResolveSlots,
    /// Fused single-dispatch `MoE` router (projection + sigmoid group selection).
    FusedMoeRouter,
    /// Pass 1 multi-workgroup MoE router GEMV (`L169.C.1`).
    RouterGemvLogits,
    /// Pass 2 single-workgroup MoE router top-k group selection (`L169.C.1`).
    RouterTopkGroupSelect,
    /// Softmax top-k router.
    SoftmaxTopk,
    /// GPU radix-select MoE top-k router (`L148.A.2`).
    MoeTopkRadixSelect,
    /// `MoE` token gather sort by expert.
    SortByExpert,
    /// `MoE` token scatter unsort to sequence order.
    Unsort,
    /// `MoE` weighted expert output combine.
    MoeCombine,
    /// Partial interleaved rotary position embedding (`RoPE`).
    RopeInterleaved,
    /// Partial `NeoX` / half-split rotary position embedding (`RoPE`, L12.25).
    RopeNeox,
    /// Interleaved M-RoPE 3D coordinate rotation.
    MropeInterleaved,
    /// `NeoX` M-RoPE 3D coordinate rotation.
    MropeNeox,
    /// M-RoPE 3D position coordinate generation.
    MropePositions,
    /// KDA single-token gated delta recurrence.
    KdaRecurrent,
    /// KDA prefill chunked scan.
    KdaChunk,
    /// KDA per-head L2 query/key normalization.
    KdaNormQk,
    /// KDA safe decay and beta gating.
    KdaGating,
    /// Head-wise output gating.
    GateHead,
    /// Fused KDA prologue (`short_conv1d_decode` + `kda_norm_qk` + `kda_gating`, `L115.A.3`).
    KdaPrologueFused,
    /// Fused KDA recurrent + gated `RMSNorm` (`L115.A.3`).
    KdaRecurrentRmsnormGated,
    /// Multi-head latent attention (`MLA`) single-token decode.
    MlaDecode,
    /// Multi-head latent attention (`MLA`) causal prefill.
    MlaPrefill,
    /// Grouped-query attention (`GQA`) single-token decode.
    GqaDecode,
    /// Grouped-query attention (`GQA`) causal prefill.
    GqaPrefill,
    /// Causal depthwise short conv1d decode.
    ShortConv1dDecode,
    /// Causal depthwise short conv1d prefill.
    ShortConv1dPrefill,
    /// Greedy argmax token selection.
    Argmax,
    /// Masked argmax token selection.
    ArgmaxMasked,
    /// Context repetition penalty scaling.
    RepetitionPenalty,
    /// Prerouter speculative routing prediction head.
    Prerouter,
    /// Fused image preprocessing and patchify with bicubic resampling.
    ImagePatchifyBicubic,
    /// Fused image preprocessing and patchify with bilinear resampling.
    ImagePatchifyBilinear,
    /// Fused video temporal patchify with bicubic resampling.
    ImagePatchifyVideoBicubic,
    /// Pixel unshuffle concatenation spatial token merger.
    PixelUnshuffle,
    /// Pixel unshuffle average pooling spatial token merger.
    PixelUnshuffleMean,
    /// Device-only row scattering into residual buffer h.
    ScatterRows,
    /// Short-Time Fourier Transform and Mel filterbank projection.
    StftMel,
    /// Head-cooperative Split-K absorbed MLA decode (`L75.H.4`).
    MlaDecodeSplitk,
    /// Split-K online-softmax reduction for MLA decode (`L75.H.4`).
    MlaDecodeReduce,
    /// Fused batched `LoRA` down-projection (`L75.H.5`).
    LoraDownBatch,
    /// 4-bit GEMV with fused `LoRA` epilogue (`L75.H.5`).
    QmvLoraEpilogue,
    /// Fused `RMSNorm` + 4-bit GEMV with `LoRA` epilogue (`L75.H.5`).
    RmsnormQmvLoraEpilogue,
    /// Single-workgroup top-K Gumbel-max reduction (`L75.H.5`).
    SampleReduce,
    /// 4-bit affine quantization kernel (`quantize_affine4`).
    QuantizeAffine4,
    /// 8-bit affine quantization kernel (`quantize_affine8`).
    QuantizeAffine8,
    /// 8-bit affine dequantization kernel (`dequant_affine8`).
    DequantAffine8,
    /// 8-bit affine GEMV kernel (`qmv_affine8`).
    QmvAffine8,
    /// 8-bit affine GEMV with bias kernel (`qmv_affine8_bias`).
    QmvAffine8Bias,
    /// MXFP4 dequantization kernel (`dequant_mxfp4`).
    DequantMxfp4,
    /// MXFP4 GEMV kernel (`qmv_mxfp4`).
    QmvMxfp4,
    /// FP8 E4M3 dequantization kernel (`dequant_fp8_e4m3`).
    DequantFp8E4m3,
    /// FP8 E4M3 GEMV kernel (`qmv_fp8_e4m3`).
    QmvFp8E4m3,
    /// Unquantized F32 GEMM kernel (`gemm_f32`).
    GemmF32,
    /// Fused residual add + `RMSNorm` kernel (`fused_add_rms_norm`).
    FusedAddRmsNorm,
    /// Pack `f32` KV row into packed `bf16` words (`pack_kv_bf16_kernel`).
    PackKvBf16,
    /// Pack `f32` KV row into packed `fp8_e4m3` words (`pack_kv_fp8_kernel`).
    PackKvFp8,
    /// Write `f32` KV row(s) into `f32` KV cache buffer (`kv_cache_write_f32`).
    KvCacheWriteF32,
    /// Fused single-token GQA Q/K `RMSNorm` + table `RoPE` + `F32`/`Bf16` KV cache write (`gqa_qkv_prep_f32`).
    GqaQkvPrepF32,
    /// In-place `RoPE` context shift delta rotation (`rope_shift_inplace`).
    RopeShiftInplace,
    /// Fused forward `FWHT` + `WHT-KV4` (+ optional `WHT-2bit` sketch) packing (`wht_kv_pack`, `L197.A`).
    WhtKvPack,
    /// Zero-per-token-`WHT` `GQA` decode over `WHT-KV4` caches (`gqa_decode_wht_kv4`, `L197.A`).
    GqaDecodeWhtKv4,
    /// Zero-per-token-`WHT` absorbed `MLA` decode over split `WHT-KV4` + `Bf16` RoPE caches (`mla_decode_wht_kv4`, `L197.A`).
    MlaDecodeWhtKv4,
    /// Training-free `WHT-2bit` far-page max-dot scorer (`wht_page_score`, `L197.A`).
    WhtPageScore,
    /// Deterministic ascending `Top-K` far-page selector (`wht_page_topk`, `L197.A`).
    WhtPageTopk,
    /// Fused low-rank gated `RMSNorm` (`norm_lowrank_gated`, `L201`).
    NormLowrankGated,
    /// Clamped `SwiGLU` activation (`clamped_swiglu`, `L201`).
    ClampedSwiglu,
    /// Pre-clamping `(gate, up)` pair ahead of fused `swiglu_down_proj` (`clamp_gate_up`, `L201`).
    ClampGateUp,
    /// Scaled sigmoid elementwise multiply (`mul_sigmoid`, `L201`).
    MulSigmoid,
    /// Multi-stream `mHC` stream mix (`mhc_stream_mix`, `L201`).
    MhcStreamMix,
    /// Dense sub-byte MLX affine GEMV (`qmv_affine_bits`, `L201`).
    QmvAffineBits,
    /// Routed `MoE` gather sub-byte MLX affine GEMV (`gather_qmv_affine_bits`, `L201`).
    GatherQmvAffineBits,
    /// Fused clamped-`SwiGLU` + `MoE` sub-byte MLX affine down-projection (`swiglu_down_affine_bits`, `L201`).
    SwigluDownAffineBits,
    /// `OpenAI` `gpt-oss` `SwiGLU` activation (`oai_swiglu`).
    OaiSwiglu,
    /// Routed per-expert bias add (`add_routed_expert_bias`).
    AddRoutedExpertBias,
    /// Native compact `4.25 bpw` `MXFP4` `MoE` gather GEMV (`gather_qmv_mxfp4`).
    GatherQmvMxfp4,
    /// Native compact `4.25 bpw` `MXFP4` `MoE` fused `SwiGLU` down-projection (`swiglu_down_proj_mxfp4`).
    SwigluDownMxfp4,
}

impl CanonicalKernel {
    fn from_core_or_gemm_name(name: &str) -> Option<Self> {
        if name == ID_ADD.as_str() {
            Some(Self::Add)
        } else if name == "fused_add_rms_norm" {
            Some(Self::FusedAddRmsNorm)
        } else if name == ID_SILU.as_str() {
            Some(Self::Silu)
        } else if name == ID_GELU_ERF.as_str() {
            Some(Self::GeluErf)
        } else if name == ID_GELU_TANH.as_str() {
            Some(Self::GeluTanh)
        } else if name == ID_CLIP_NAN_GUARD.as_str() {
            Some(Self::ClipNanGuard)
        } else if name == ID_CLIP_NAN_GUARD_INPLACE.as_str() {
            Some(Self::ClipNanGuardInplace)
        } else if name == ID_SWIGLU.as_str() {
            Some(Self::Swiglu)
        } else if name == ID_RMSNORM.as_str() {
            Some(Self::RmsNorm)
        } else if name == ID_RMSNORM_INPLACE.as_str() {
            Some(Self::RmsNormInplace)
        } else if name == ID_RMSNORM_GEMMA.as_str() {
            Some(Self::RmsNormGemma)
        } else if name == ID_RMSNORM_GATED.as_str() {
            Some(Self::RmsNormGated)
        } else if name == ID_LAYERNORM.as_str() {
            Some(Self::LayerNorm)
        } else if name == ID_QMV_4BIT.as_str() {
            Some(Self::Qmv4Bit)
        } else if name == ID_QMV_4BIT_BIAS.as_str() {
            Some(Self::Qmv4BitBias)
        } else if name == ID_GATHER_QMV_4BIT.as_str()
            || name == "gather_qmm_small_m"
            || name == "moe_build_expert_buckets"
            || name == "gather_qmm_swiglu"
        {
            Some(Self::GatherQmv4Bit)
        } else if name == ID_DEQUANT_4BIT.as_str() {
            Some(Self::Dequant4Bit)
        } else if name == ID_EMBED_LOOKUP_4BIT.as_str() {
            Some(Self::EmbedLookup4Bit)
        } else if name == ID_EMBED_GATHER_4BIT.as_str() {
            Some(Self::EmbedGather4Bit)
        } else if name == ID_RMSNORM_QMV.as_str() {
            Some(Self::RmsNormQmv)
        } else if name == ID_SWIGLU_DOWN_PROJ.as_str() {
            Some(Self::SwigluDownProj)
        } else if name == ID_GEMV_LORA_A.as_str() {
            Some(Self::GemvLoraA)
        } else if name == ID_GEMV_LORA_B_ADD.as_str() {
            Some(Self::GemvLoraBAdd)
        } else if name == ID_LORA_DOWN_BATCH.as_str() {
            Some(Self::LoraDownBatch)
        } else if name == ID_QMV_LORA_EPILOGUE.as_str() {
            Some(Self::QmvLoraEpilogue)
        } else if name == ID_RMSNORM_QMV_LORA_EPILOGUE.as_str() {
            Some(Self::RmsnormQmvLoraEpilogue)
        } else if name == ID_GEMM.as_str() || name == "qmm_small_m" {
            Some(Self::Gemm4Bit)
        } else if name == ID_GEMM_BIAS.as_str() {
            Some(Self::Gemm4BitBias)
        } else if name == ID_GEMM_F32.as_str() {
            Some(Self::GemmF32)
        } else if name == ID_QUANTIZE_AFFINE4.as_str() {
            Some(Self::QuantizeAffine4)
        } else if name == ID_QUANTIZE_AFFINE8.as_str() {
            Some(Self::QuantizeAffine8)
        } else if name == ID_DEQUANT_AFFINE8.as_str() {
            Some(Self::DequantAffine8)
        } else if name == ID_QMV_AFFINE8.as_str() || name == ID_QMV_AFFINE8_FAST.as_str() {
            Some(Self::QmvAffine8)
        } else if name == ID_QMV_AFFINE8_BIAS.as_str() {
            Some(Self::QmvAffine8Bias)
        } else if name == ID_QMV_AFFINE_BITS.as_str() {
            Some(Self::QmvAffineBits)
        } else if name == ID_GATHER_QMV_AFFINE_BITS.as_str() {
            Some(Self::GatherQmvAffineBits)
        } else if name == ID_SWIGLU_DOWN_AFFINE_BITS.as_str() {
            Some(Self::SwigluDownAffineBits)
        } else if name == ID_DEQUANT_MXFP4.as_str() {
            Some(Self::DequantMxfp4)
        } else if name == ID_QMV_MXFP4.as_str() {
            Some(Self::QmvMxfp4)
        } else if name == ID_DEQUANT_FP8_E4M3.as_str() {
            Some(Self::DequantFp8E4m3)
        } else if name == ID_QMV_FP8_E4M3.as_str() {
            Some(Self::QmvFp8E4m3)
        } else if name == ID_GATHER_QMV_MXFP4.as_str() || name == ID_GATHER_QMV_MXFP4_BIAS.as_str()
        {
            Some(Self::GatherQmvMxfp4)
        } else if name == ID_SWIGLU_DOWN_MXFP4.as_str()
            || name == ID_SWIGLU_DOWN_MXFP4_BIAS.as_str()
        {
            Some(Self::SwigluDownMxfp4)
        } else {
            None
        }
    }

    fn from_sequence_or_sampling_name(name: &str) -> Option<Self> {
        if name == ID_MOE_ROUTER.as_str() {
            Some(Self::MoeRouter)
        } else if name == ID_ROUTER_RESOLVE_SLOTS.as_str() {
            Some(Self::RouterResolveSlots)
        } else if name == ID_FUSED_MOE_ROUTER.as_str() {
            Some(Self::FusedMoeRouter)
        } else if name == ID_ROUTER_GEMV_LOGITS.as_str() {
            Some(Self::RouterGemvLogits)
        } else if name == ID_ROUTER_TOPK_GROUP_SELECT.as_str() {
            Some(Self::RouterTopkGroupSelect)
        } else if name == ID_SOFTMAX_TOPK.as_str() {
            Some(Self::SoftmaxTopk)
        } else if name == ID_MOE_TOPK_RADIX_SELECT.as_str() {
            Some(Self::MoeTopkRadixSelect)
        } else if name == ID_SORT_BY_EXPERT.as_str() {
            Some(Self::SortByExpert)
        } else if name == ID_UNSORT.as_str() {
            Some(Self::Unsort)
        } else if name == ID_MOE_COMBINE.as_str() {
            Some(Self::MoeCombine)
        } else if name == ID_ROPE_INTERLEAVED.as_str() {
            Some(Self::RopeInterleaved)
        } else if name == ID_ROPE_NEOX.as_str() {
            Some(Self::RopeNeox)
        } else if name == ID_ROPE_SHIFT_INPLACE.as_str() {
            Some(Self::RopeShiftInplace)
        } else if name == ID_MROPE_INTERLEAVED.as_str() {
            Some(Self::MropeInterleaved)
        } else if name == ID_MROPE_NEOX.as_str() {
            Some(Self::MropeNeox)
        } else if name == ID_MROPE_POSITIONS.as_str() {
            Some(Self::MropePositions)
        } else if name == ID_KDA_RECURRENT.as_str() || name == "kda_recurrent_step_kernel" {
            Some(Self::KdaRecurrent)
        } else if name == ID_KDA_CHUNK.as_str() || name == "kda_chunkwise_wy" {
            Some(Self::KdaChunk)
        } else if name == ID_KDA_NORM_QK.as_str() {
            Some(Self::KdaNormQk)
        } else if name == ID_KDA_GATING.as_str() {
            Some(Self::KdaGating)
        } else if name == crate::kernels::kda::ID_KDA_PROLOGUE_FUSED.as_str() {
            Some(Self::KdaPrologueFused)
        } else if name == crate::kernels::kda::ID_KDA_RECURRENT_RMSNORM_GATED.as_str() {
            Some(Self::KdaRecurrentRmsnormGated)
        } else if name == ID_GATE_HEAD.as_str() {
            Some(Self::GateHead)
        } else if name == ID_MLA_DECODE.as_str()
            || name == "mla_decode_absorbed_bf16"
            || name == "mla_decode_absorbed_fp8_e4m3"
            || name == ID_MLA_DECODE_DSA.as_str()
        {
            Some(Self::MlaDecode)
        } else if name == ID_MLA_DECODE_SPLITK.as_str() {
            Some(Self::MlaDecodeSplitk)
        } else if name == ID_MLA_DECODE_REDUCE.as_str() {
            Some(Self::MlaDecodeReduce)
        } else if name == ID_MLA_PREFILL.as_str()
            || name == "mla_prefill_absorbed"
            || name == "kv_b_proj"
            || name == "mla_prefill_expanded"
            || name == ID_MLA_ABSORB_Q.as_str()
        {
            Some(Self::MlaPrefill)
        } else if name == ID_GQA_DECODE.as_str()
            || name == "gqa_decode_bf16"
            || name == "gqa_decode_fp8_e4m3"
            || name == ID_GQA_DECODE_SINKS.as_str()
            || name == ID_GQA_DECODE_BF16_SINKS.as_str()
            || name == ID_GQA_DECODE_FP8_E4M3_SINKS.as_str()
            || name == crate::kernels::attention_gqa::ID_GQA_PREFILL_CHUNK.as_str()
            || name == crate::kernels::kv_precision::ID_GQA_PREFILL_CHUNK_BF16.as_str()
            || name == crate::kernels::kv_precision::ID_GQA_PREFILL_CHUNK_FP8_E4M3.as_str()
            || name == ID_GQA_PREFILL_CHUNK_SINKS.as_str()
            || name == ID_GQA_PREFILL_CHUNK_BF16_SINKS.as_str()
            || name == ID_GQA_PREFILL_CHUNK_FP8_E4M3_SINKS.as_str()
        {
            Some(Self::GqaDecode)
        } else if name == "pack_kv_bf16_kernel" {
            Some(Self::PackKvBf16)
        } else if name == "pack_kv_fp8_kernel" {
            Some(Self::PackKvFp8)
        } else if name == crate::kernels::kv_precision::ID_KV_CACHE_WRITE_F32.as_str() {
            Some(Self::KvCacheWriteF32)
        } else if name == ID_GQA_QKV_PREP_F32.as_str() {
            Some(Self::GqaQkvPrepF32)
        } else if name == ID_WHT_KV_PACK.as_str() {
            Some(Self::WhtKvPack)
        } else if name == ID_GQA_DECODE_WHT_KV4.as_str() {
            Some(Self::GqaDecodeWhtKv4)
        } else if name == ID_MLA_DECODE_WHT_KV4.as_str() {
            Some(Self::MlaDecodeWhtKv4)
        } else if name == ID_WHT_PAGE_SCORE.as_str() {
            Some(Self::WhtPageScore)
        } else if name == ID_WHT_PAGE_TOPK.as_str() {
            Some(Self::WhtPageTopk)
        } else if name == ID_NORM_LOWRANK_GATED.as_str() {
            Some(Self::NormLowrankGated)
        } else if name == ID_CLAMPED_SWIGLU.as_str() {
            Some(Self::ClampedSwiglu)
        } else if name == ID_CLAMP_GATE_UP.as_str() {
            Some(Self::ClampGateUp)
        } else if name == ID_MUL_SIGMOID.as_str() {
            Some(Self::MulSigmoid)
        } else if name == ID_MHC_STREAM_MIX.as_str() {
            Some(Self::MhcStreamMix)
        } else if name == ID_OAI_SWIGLU.as_str() {
            Some(Self::OaiSwiglu)
        } else if name == ID_ADD_ROUTED_EXPERT_BIAS.as_str() {
            Some(Self::AddRoutedExpertBias)
        } else if name == ID_GQA_PREFILL.as_str() || name == ID_GQA_PREFILL_SINKS.as_str() {
            Some(Self::GqaPrefill)
        } else if name == ID_SHORT_CONV1D_DECODE.as_str() {
            Some(Self::ShortConv1dDecode)
        } else if name == ID_SHORT_CONV1D_PREFILL.as_str() {
            Some(Self::ShortConv1dPrefill)
        } else if name == ID_ARGMAX.as_str() {
            Some(Self::Argmax)
        } else if name == ID_ARGMAX_MASKED.as_str() {
            Some(Self::ArgmaxMasked)
        } else if name == ID_SAMPLE_REDUCE.as_str() || name == "stochastic_sample" {
            Some(Self::SampleReduce)
        } else if name == ID_REPETITION_PENALTY.as_str() {
            Some(Self::RepetitionPenalty)
        } else if name == ID_PREROUTER.as_str() {
            Some(Self::Prerouter)
        } else {
            None
        }
    }

    fn from_image_name(name: &str) -> Option<Self> {
        if name == ID_IMAGE_PATCHIFY_BICUBIC.as_str() {
            Some(Self::ImagePatchifyBicubic)
        } else if name == ID_IMAGE_PATCHIFY_BILINEAR.as_str() {
            Some(Self::ImagePatchifyBilinear)
        } else if name == ID_IMAGE_PATCHIFY_VIDEO_BICUBIC.as_str() {
            Some(Self::ImagePatchifyVideoBicubic)
        } else if name == ID_PIXEL_UNSHUFFLE.as_str() {
            Some(Self::PixelUnshuffle)
        } else if name == ID_PIXEL_UNSHUFFLE_MEAN.as_str() {
            Some(Self::PixelUnshuffleMean)
        } else if name == ID_SCATTER_ROWS.as_str() {
            Some(Self::ScatterRows)
        } else {
            None
        }
    }

    fn from_audio_name(name: &str) -> Option<Self> {
        if name == ID_STFT_MEL.as_str() {
            Some(Self::StftMel)
        } else {
            None
        }
    }

    /// Returns the stable [`KernelId`] associated with this canonical kernel variant.
    #[must_use]
    pub const fn id(self) -> KernelId {
        match self {
            Self::Add => ID_ADD,
            Self::Silu => ID_SILU,
            Self::GeluErf => ID_GELU_ERF,
            Self::GeluTanh => ID_GELU_TANH,
            Self::ClipNanGuard => ID_CLIP_NAN_GUARD,
            Self::ClipNanGuardInplace => ID_CLIP_NAN_GUARD_INPLACE,
            Self::Swiglu => ID_SWIGLU,
            Self::RmsNorm => ID_RMSNORM,
            Self::RmsNormInplace => ID_RMSNORM_INPLACE,
            Self::RmsNormGemma => ID_RMSNORM_GEMMA,
            Self::RmsNormGated => ID_RMSNORM_GATED,
            Self::LayerNorm => ID_LAYERNORM,
            Self::Qmv4Bit => ID_QMV_4BIT,
            Self::Qmv4BitBias => ID_QMV_4BIT_BIAS,
            Self::GatherQmv4Bit => ID_GATHER_QMV_4BIT,
            Self::Dequant4Bit => ID_DEQUANT_4BIT,
            Self::EmbedLookup4Bit => ID_EMBED_LOOKUP_4BIT,
            Self::EmbedGather4Bit => ID_EMBED_GATHER_4BIT,
            Self::RmsNormQmv => ID_RMSNORM_QMV,
            Self::SwigluDownProj => ID_SWIGLU_DOWN_PROJ,
            Self::GemvLoraA => ID_GEMV_LORA_A,
            Self::GemvLoraBAdd => ID_GEMV_LORA_B_ADD,
            Self::LoraDownBatch => ID_LORA_DOWN_BATCH,
            Self::QmvLoraEpilogue => ID_QMV_LORA_EPILOGUE,
            Self::RmsnormQmvLoraEpilogue => ID_RMSNORM_QMV_LORA_EPILOGUE,
            Self::Gemm4Bit => ID_GEMM,
            Self::Gemm4BitBias => ID_GEMM_BIAS,
            Self::MoeRouter => ID_MOE_ROUTER,
            Self::RouterResolveSlots => ID_ROUTER_RESOLVE_SLOTS,
            Self::FusedMoeRouter => ID_FUSED_MOE_ROUTER,
            Self::RouterGemvLogits => ID_ROUTER_GEMV_LOGITS,
            Self::RouterTopkGroupSelect => ID_ROUTER_TOPK_GROUP_SELECT,
            Self::SoftmaxTopk => ID_SOFTMAX_TOPK,
            Self::MoeTopkRadixSelect => ID_MOE_TOPK_RADIX_SELECT,
            Self::SortByExpert => ID_SORT_BY_EXPERT,
            Self::Unsort => ID_UNSORT,
            Self::MoeCombine => ID_MOE_COMBINE,
            Self::RopeInterleaved => ID_ROPE_INTERLEAVED,
            Self::RopeNeox => ID_ROPE_NEOX,
            Self::MropeInterleaved => ID_MROPE_INTERLEAVED,
            Self::MropeNeox => ID_MROPE_NEOX,
            Self::MropePositions => ID_MROPE_POSITIONS,
            Self::KdaRecurrent => ID_KDA_RECURRENT,
            Self::KdaChunk => ID_KDA_CHUNK,
            Self::KdaNormQk => ID_KDA_NORM_QK,
            Self::KdaGating => ID_KDA_GATING,
            Self::GateHead => ID_GATE_HEAD,
            Self::MlaDecode => ID_MLA_DECODE,
            Self::MlaDecodeSplitk => ID_MLA_DECODE_SPLITK,
            Self::MlaDecodeReduce => ID_MLA_DECODE_REDUCE,
            Self::MlaPrefill => ID_MLA_PREFILL,
            Self::GqaDecode => ID_GQA_DECODE,
            Self::GqaPrefill => ID_GQA_PREFILL,
            Self::ShortConv1dDecode => ID_SHORT_CONV1D_DECODE,
            Self::ShortConv1dPrefill => ID_SHORT_CONV1D_PREFILL,
            Self::Argmax => ID_ARGMAX,
            Self::ArgmaxMasked => ID_ARGMAX_MASKED,
            Self::SampleReduce => ID_SAMPLE_REDUCE,
            Self::RepetitionPenalty => ID_REPETITION_PENALTY,
            Self::Prerouter => ID_PREROUTER,
            Self::ImagePatchifyBicubic => ID_IMAGE_PATCHIFY_BICUBIC,
            Self::ImagePatchifyBilinear => ID_IMAGE_PATCHIFY_BILINEAR,
            Self::ImagePatchifyVideoBicubic => ID_IMAGE_PATCHIFY_VIDEO_BICUBIC,
            Self::PixelUnshuffle => ID_PIXEL_UNSHUFFLE,
            Self::PixelUnshuffleMean => ID_PIXEL_UNSHUFFLE_MEAN,
            Self::ScatterRows => ID_SCATTER_ROWS,
            Self::StftMel => ID_STFT_MEL,
            Self::QuantizeAffine4 => ID_QUANTIZE_AFFINE4,
            Self::QuantizeAffine8 => ID_QUANTIZE_AFFINE8,
            Self::DequantAffine8 => ID_DEQUANT_AFFINE8,
            Self::QmvAffine8 => ID_QMV_AFFINE8,
            Self::QmvAffine8Bias => ID_QMV_AFFINE8_BIAS,
            Self::DequantMxfp4 => ID_DEQUANT_MXFP4,
            Self::QmvMxfp4 => ID_QMV_MXFP4,
            Self::DequantFp8E4m3 => ID_DEQUANT_FP8_E4M3,
            Self::QmvFp8E4m3 => ID_QMV_FP8_E4M3,
            Self::GemmF32 => ID_GEMM_F32,
            Self::KdaPrologueFused => crate::registry::ID_KDA_PROLOGUE_FUSED,
            Self::KdaRecurrentRmsnormGated => crate::registry::ID_KDA_RECURRENT_RMSNORM_GATED,
            Self::FusedAddRmsNorm => crate::kernels::elementwise::ID_FUSED_ADD_RMS_NORM,
            Self::PackKvBf16 => KernelId::new("pack_kv_bf16_kernel"),
            Self::PackKvFp8 => KernelId::new("pack_kv_fp8_kernel"),
            Self::KvCacheWriteF32 => crate::kernels::kv_precision::ID_KV_CACHE_WRITE_F32,
            Self::GqaQkvPrepF32 => ID_GQA_QKV_PREP_F32,
            Self::RopeShiftInplace => ID_ROPE_SHIFT_INPLACE,
            Self::WhtKvPack => ID_WHT_KV_PACK,
            Self::GqaDecodeWhtKv4 => ID_GQA_DECODE_WHT_KV4,
            Self::MlaDecodeWhtKv4 => ID_MLA_DECODE_WHT_KV4,
            Self::WhtPageScore => ID_WHT_PAGE_SCORE,
            Self::WhtPageTopk => ID_WHT_PAGE_TOPK,
            Self::NormLowrankGated => ID_NORM_LOWRANK_GATED,
            Self::ClampedSwiglu => ID_CLAMPED_SWIGLU,
            Self::ClampGateUp => ID_CLAMP_GATE_UP,
            Self::MulSigmoid => ID_MUL_SIGMOID,
            Self::MhcStreamMix => ID_MHC_STREAM_MIX,
            Self::QmvAffineBits => ID_QMV_AFFINE_BITS,
            Self::GatherQmvAffineBits => ID_GATHER_QMV_AFFINE_BITS,
            Self::SwigluDownAffineBits => ID_SWIGLU_DOWN_AFFINE_BITS,
            Self::OaiSwiglu => ID_OAI_SWIGLU,
            Self::AddRoutedExpertBias => ID_ADD_ROUTED_EXPERT_BIAS,
            Self::GatherQmvMxfp4 => ID_GATHER_QMV_MXFP4,
            Self::SwigluDownMxfp4 => ID_SWIGLU_DOWN_MXFP4,
        }
    }
}

impl TryFrom<KernelId> for CanonicalKernel {
    type Error = DeviceError;

    fn try_from(id: KernelId) -> Result<Self, Self::Error> {
        let name = id.as_str();
        if let Some(kernel) = Self::from_core_or_gemm_name(name) {
            return Ok(kernel);
        }
        if let Some(kernel) = Self::from_sequence_or_sampling_name(name) {
            return Ok(kernel);
        }
        if let Some(kernel) = Self::from_image_name(name) {
            return Ok(kernel);
        }
        if let Some(kernel) = Self::from_audio_name(name) {
            return Ok(kernel);
        }
        Err(DeviceError::Backend {
            message: format!("{ERR_UNKNOWN_KERNEL}: '{name}'"),
        })
    }
}

/// Dispatches a compiled [`CpuKernel`] retaining template specialization state (`AffineBits`,
/// `LowRankGateWeightLayout`).
///
/// # Errors
/// Returns [`DeviceError`] if parameter decoding, binding validation, or CPU computation fails.
pub fn dispatch_cpu_kernel(
    kernel: &CpuKernel,
    grid: Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    match kernel.canonical {
        CanonicalKernel::QmvAffineBits => {
            affine_bits::dispatch_qmv_affine_bits(kernel.affine_bits, grid, bindings, params)
        }
        CanonicalKernel::GatherQmvAffineBits => {
            affine_bits::dispatch_gather_qmv_affine_bits(kernel.affine_bits, grid, bindings, params)
        }
        CanonicalKernel::SwigluDownAffineBits => affine_bits::dispatch_swiglu_down_affine_bits(
            kernel.affine_bits,
            grid,
            bindings,
            params,
        ),
        CanonicalKernel::NormLowrankGated => elementwise_norm::dispatch_norm_lowrank_gated(
            kernel.lowrank_layout,
            grid,
            bindings,
            params,
        ),
        other => dispatch_kernel_id(kernel.id, other, grid, bindings, params),
    }
}

/// Dispatches a specific kernel identifier on CPU, distinguishing multi-entry MLA crossover stages.
///
/// # Errors
///
/// Returns [`DeviceError`] if parameter decoding, binding validation, or CPU computation fails.
pub fn dispatch_kernel_id(
    kernel_id: KernelId,
    canonical: CanonicalKernel,
    grid: Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    if canonical == CanonicalKernel::MlaPrefill {
        return sequence_attention::dispatch_mla_prefill_by_id(kernel_id, bindings, params);
    }
    if canonical == CanonicalKernel::GqaDecode {
        let has_sinks = kernel_id == ID_GQA_DECODE_SINKS
            || kernel_id == ID_GQA_DECODE_BF16_SINKS
            || kernel_id == ID_GQA_DECODE_FP8_E4M3_SINKS
            || kernel_id == ID_GQA_PREFILL_CHUNK_SINKS
            || kernel_id == ID_GQA_PREFILL_CHUNK_BF16_SINKS
            || kernel_id == ID_GQA_PREFILL_CHUNK_FP8_E4M3_SINKS;
        let is_chunk = kernel_id == crate::kernels::attention_gqa::ID_GQA_PREFILL_CHUNK
            || kernel_id == crate::kernels::kv_precision::ID_GQA_PREFILL_CHUNK_BF16
            || kernel_id == crate::kernels::kv_precision::ID_GQA_PREFILL_CHUNK_FP8_E4M3
            || kernel_id == ID_GQA_PREFILL_CHUNK_SINKS
            || kernel_id == ID_GQA_PREFILL_CHUNK_BF16_SINKS
            || kernel_id == ID_GQA_PREFILL_CHUNK_FP8_E4M3_SINKS;
        let chunk_rows = if is_chunk {
            (grid.y as usize).max(1)
        } else {
            1
        };
        return sequence_attention::dispatch_gqa_decode_rows_with_sinks(
            bindings, params, has_sinks, chunk_rows,
        );
    }
    if canonical == CanonicalKernel::GqaPrefill {
        return sequence_attention::dispatch_gqa_prefill_with_sinks(
            bindings,
            params,
            kernel_id == ID_GQA_PREFILL_SINKS,
        );
    }
    if canonical == CanonicalKernel::GatherQmvMxfp4 {
        return moe_mxfp4::dispatch_gather_qmv_mxfp4(
            kernel_id == ID_GATHER_QMV_MXFP4_BIAS,
            bindings,
            params,
        );
    }
    if canonical == CanonicalKernel::SwigluDownMxfp4 {
        return moe_mxfp4::dispatch_swiglu_down_mxfp4(
            kernel_id == ID_SWIGLU_DOWN_MXFP4_BIAS,
            grid,
            bindings,
            params,
        );
    }
    dispatch_canonical(canonical, grid, bindings, params)
}

/// Dispatches a canonical kernel by looking up its CPU reference implementation.
///
/// Notice: The match below is completely **exhaustive** without any wildcard `_ =>` arm.
///
/// # Errors
///
/// Returns [`DeviceError`] if parameter decoding, binding validation, or CPU computation fails.
pub fn dispatch_canonical(
    canonical: CanonicalKernel,
    grid: Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    match canonical {
        CanonicalKernel::Add => elementwise_norm::dispatch_add(bindings, params),
        CanonicalKernel::Silu => elementwise_norm::dispatch_silu(bindings, params),
        CanonicalKernel::GeluErf => elementwise_norm::dispatch_gelu_erf(bindings, params),
        CanonicalKernel::GeluTanh => elementwise_norm::dispatch_gelu_tanh(bindings, params),
        CanonicalKernel::ClipNanGuard => {
            elementwise_norm::dispatch_clip_nan_guard(bindings, params)
        }
        CanonicalKernel::ClipNanGuardInplace => {
            elementwise_norm::dispatch_clip_nan_guard_inplace(bindings, params)
        }
        CanonicalKernel::Swiglu => elementwise_norm::dispatch_swiglu(bindings, params),
        CanonicalKernel::RmsNorm => elementwise_norm::dispatch_rmsnorm(grid, bindings, params),
        CanonicalKernel::RmsNormInplace => {
            elementwise_norm::dispatch_rmsnorm_inplace(grid, bindings, params)
        }
        CanonicalKernel::FusedAddRmsNorm => {
            elementwise_norm::dispatch_fused_add_rmsnorm(bindings, params)
        }
        CanonicalKernel::RmsNormGemma => elementwise_norm::dispatch_rmsnorm_gemma(bindings, params),
        CanonicalKernel::RmsNormGated => elementwise_norm::dispatch_rmsnorm_gated(bindings, params),
        CanonicalKernel::LayerNorm => elementwise_norm::dispatch_layernorm(bindings, params),
        CanonicalKernel::GateHead => elementwise_norm::dispatch_gate_head(bindings, params),

        CanonicalKernel::Qmv4Bit | CanonicalKernel::QmvMxfp4 | CanonicalKernel::QmvFp8E4m3 => {
            qgemm::dispatch_qmv_4bit(bindings, params)
        }
        CanonicalKernel::QmvAffine8 => affine8_ext::dispatch_qmv_affine8(bindings, params, false),
        CanonicalKernel::QmvAffine8Bias => {
            affine8_ext::dispatch_qmv_affine8(bindings, params, true)
        }
        CanonicalKernel::QmvLoraEpilogue => qgemm::dispatch_qmv_lora_epilogue(bindings, params),
        CanonicalKernel::Qmv4BitBias => qgemm::dispatch_qmv_4bit_bias(bindings, params),
        CanonicalKernel::GatherQmv4Bit => qgemm::dispatch_gather_qmv_4bit(bindings, params),
        CanonicalKernel::Dequant4Bit
        | CanonicalKernel::DequantMxfp4
        | CanonicalKernel::DequantFp8E4m3 => qgemm::dispatch_dequant_4bit(bindings, params),
        CanonicalKernel::DequantAffine8 => affine8_ext::dispatch_dequant_affine8(bindings, params),
        CanonicalKernel::EmbedLookup4Bit => qgemm::dispatch_embed_lookup_4bit(bindings, params),
        CanonicalKernel::EmbedGather4Bit => qgemm::dispatch_embed_gather_4bit(bindings, params),
        CanonicalKernel::RmsNormQmv => qgemm::dispatch_rmsnorm_qmv(bindings, params),
        CanonicalKernel::RmsnormQmvLoraEpilogue => {
            affine8_ext::dispatch_rmsnorm_qmv_lora_epilogue(bindings, params)
        }
        CanonicalKernel::SwigluDownProj => qgemm::dispatch_swiglu_down_proj(bindings, params),
        CanonicalKernel::GemvLoraA => qgemm::dispatch_gemv_lora_a(bindings, params),
        CanonicalKernel::LoraDownBatch => qgemm::dispatch_lora_down_batch(bindings, params),
        CanonicalKernel::GemvLoraBAdd => qgemm::dispatch_gemv_lora_b_add(bindings, params),
        CanonicalKernel::Gemm4Bit => qgemm::dispatch_gemm_4bit(bindings, params),
        CanonicalKernel::GemmF32 => affine8_ext::dispatch_gemm_f32(bindings, params),
        CanonicalKernel::Gemm4BitBias => qgemm::dispatch_gemm_4bit_bias(bindings, params),
        CanonicalKernel::QuantizeAffine4 => qgemm::dispatch_quantize_affine4(bindings, params),
        CanonicalKernel::QuantizeAffine8 => {
            affine8_ext::dispatch_quantize_affine8(bindings, params)
        }

        CanonicalKernel::MoeRouter => moe_router::dispatch_moe_router(bindings, params),
        CanonicalKernel::RouterResolveSlots => {
            moe_router::dispatch_router_resolve_slots(bindings, params)
        }
        CanonicalKernel::FusedMoeRouter => moe_router::dispatch_fused_moe_router(bindings, params),
        CanonicalKernel::RouterGemvLogits => {
            moe_router::dispatch_router_gemv_logits(bindings, params)
        }
        CanonicalKernel::RouterTopkGroupSelect => {
            moe_router::dispatch_router_topk_group_select(bindings, params)
        }
        CanonicalKernel::SoftmaxTopk => moe_router::dispatch_softmax_topk(bindings, params),
        CanonicalKernel::MoeTopkRadixSelect => {
            moe_router::dispatch_moe_topk_radix_select(bindings, params)
        }
        CanonicalKernel::SortByExpert => moe_router::dispatch_sort_by_expert(bindings, params),
        CanonicalKernel::Unsort => moe_router::dispatch_unsort(bindings, params),
        CanonicalKernel::MoeCombine => moe_router::dispatch_moe_combine(bindings, params),
        CanonicalKernel::Prerouter => moe_router::dispatch_prerouter(bindings, params),

        CanonicalKernel::RopeInterleaved => {
            sequence_attention::dispatch_rope_interleaved(bindings, params)
        }
        CanonicalKernel::RopeNeox => sequence_attention::dispatch_rope_neox(bindings, params),
        CanonicalKernel::RopeShiftInplace => {
            sequence_attention::dispatch_rope_shift_inplace(bindings, params)
        }
        CanonicalKernel::MropeInterleaved => {
            sequence_attention::dispatch_mrope_interleaved(bindings, params)
        }
        CanonicalKernel::MropeNeox => sequence_attention::dispatch_mrope_neox(bindings, params),
        CanonicalKernel::MropePositions => {
            sequence_attention::dispatch_mrope_positions(bindings, params)
        }
        CanonicalKernel::KdaRecurrent => {
            sequence_attention::dispatch_kda_recurrent(bindings, params)
        }
        CanonicalKernel::KdaChunk => sequence_attention::dispatch_kda_chunk(bindings, params),
        CanonicalKernel::KdaNormQk => sequence_attention::dispatch_kda_norm_qk(bindings, params),
        CanonicalKernel::KdaGating => {
            sequence_attention::dispatch_kda_gating(grid, bindings, params)
        }
        CanonicalKernel::KdaPrologueFused => {
            sequence_attention::dispatch_kda_prologue_fused(bindings, params)
        }
        CanonicalKernel::KdaRecurrentRmsnormGated => {
            sequence_attention::dispatch_kda_recurrent_rmsnorm_gated(bindings, params)
        }
        CanonicalKernel::MlaDecode
        | CanonicalKernel::MlaDecodeSplitk
        | CanonicalKernel::MlaDecodeReduce => {
            sequence_attention::dispatch_mla_decode(bindings, params)
        }
        CanonicalKernel::MlaPrefill => sequence_attention::dispatch_mla_prefill(bindings, params),
        CanonicalKernel::GqaDecode => sequence_attention::dispatch_gqa_decode(bindings, params),
        CanonicalKernel::GqaPrefill => sequence_attention::dispatch_gqa_prefill(bindings, params),
        CanonicalKernel::PackKvBf16 => {
            sequence_attention::dispatch_pack_kv(bindings, params, false)
        }
        CanonicalKernel::PackKvFp8 => sequence_attention::dispatch_pack_kv(bindings, params, true),
        CanonicalKernel::KvCacheWriteF32 => {
            sequence_attention::dispatch_kv_cache_write_f32(bindings, params)
        }
        CanonicalKernel::GqaQkvPrepF32 => gqa_qkv_prep::dispatch_gqa_qkv_prep_f32(bindings, params),
        CanonicalKernel::WhtKvPack => wht_kv::dispatch_wht_kv_pack(grid, bindings, params),
        CanonicalKernel::GqaDecodeWhtKv4 => wht_kv::dispatch_gqa_decode_wht_kv4(bindings, params),
        CanonicalKernel::MlaDecodeWhtKv4 => wht_kv::dispatch_mla_decode_wht_kv4(bindings, params),
        CanonicalKernel::WhtPageScore => wht_kv::dispatch_wht_page_score(bindings, params),
        CanonicalKernel::WhtPageTopk => wht_kv::dispatch_wht_page_topk(bindings, params),
        CanonicalKernel::QmvAffineBits => {
            affine_bits::dispatch_qmv_affine_bits(None, grid, bindings, params)
        }
        CanonicalKernel::GatherQmvAffineBits => {
            affine_bits::dispatch_gather_qmv_affine_bits(None, grid, bindings, params)
        }
        CanonicalKernel::SwigluDownAffineBits => {
            affine_bits::dispatch_swiglu_down_affine_bits(None, grid, bindings, params)
        }
        CanonicalKernel::NormLowrankGated => elementwise_norm::dispatch_norm_lowrank_gated(
            LowRankGateWeightLayout::RowMajorF32,
            grid,
            bindings,
            params,
        ),
        CanonicalKernel::ClampedSwiglu => {
            elementwise_norm::dispatch_clamped_swiglu(bindings, params)
        }
        CanonicalKernel::ClampGateUp => elementwise_norm::dispatch_clamp_gate_up(bindings, params),
        CanonicalKernel::MulSigmoid => elementwise_norm::dispatch_mul_sigmoid(bindings, params),
        CanonicalKernel::MhcStreamMix => {
            elementwise_norm::dispatch_mhc_stream_mix(bindings, params)
        }
        CanonicalKernel::OaiSwiglu => elementwise_norm::dispatch_oai_swiglu(bindings, params),
        CanonicalKernel::AddRoutedExpertBias => {
            elementwise_norm::dispatch_add_routed_expert_bias(bindings, params)
        }
        CanonicalKernel::GatherQmvMxfp4 => {
            moe_mxfp4::dispatch_gather_qmv_mxfp4(false, bindings, params)
        }
        CanonicalKernel::SwigluDownMxfp4 => {
            moe_mxfp4::dispatch_swiglu_down_mxfp4(false, grid, bindings, params)
        }
        CanonicalKernel::ShortConv1dDecode => {
            sequence_attention::dispatch_short_conv1d_decode(bindings, params)
        }
        CanonicalKernel::ShortConv1dPrefill => {
            sequence_attention::dispatch_short_conv1d_prefill(bindings, params)
        }
        CanonicalKernel::Argmax | CanonicalKernel::ArgmaxMasked => {
            sequence_attention::dispatch_argmax(bindings, params)
        }
        CanonicalKernel::SampleReduce => {
            sequence_attention::dispatch_sample_reduce(bindings, params)
        }
        CanonicalKernel::RepetitionPenalty => {
            sequence_attention::dispatch_repetition_penalty(bindings, params)
        }
        CanonicalKernel::ImagePatchifyBicubic => {
            image::dispatch_image_patchify(ImageResampleFilter::Bicubic, 1, bindings, params)
        }
        CanonicalKernel::ImagePatchifyBilinear => {
            image::dispatch_image_patchify(ImageResampleFilter::Bilinear, 1, bindings, params)
        }
        CanonicalKernel::ImagePatchifyVideoBicubic => {
            image::dispatch_image_patchify(ImageResampleFilter::Bicubic, 2, bindings, params)
        }
        CanonicalKernel::PixelUnshuffle => {
            image::dispatch_pixel_unshuffle(PixelUnshuffleReduce::None, bindings, params)
        }
        CanonicalKernel::PixelUnshuffleMean => {
            image::dispatch_pixel_unshuffle(PixelUnshuffleReduce::Mean, bindings, params)
        }
        CanonicalKernel::ScatterRows => image::dispatch_scatter_rows(bindings, params),
        CanonicalKernel::StftMel => audio::dispatch_stft_mel(bindings, params),
    }
}

/// A CPU-side compiled compute kernel retaining any template specialization metadata.
#[derive(Debug)]
pub struct CpuKernel {
    id: KernelId,
    canonical: CanonicalKernel,
    affine_bits: Option<AffineBitsCpuSpec>,
    lowrank_layout: LowRankGateWeightLayout,
}

impl CpuKernel {
    /// Creates a new CPU kernel wrapping a canonical kernel identifier.
    #[must_use]
    pub const fn new(id: KernelId, canonical: CanonicalKernel) -> Self {
        Self {
            id,
            canonical,
            affine_bits: None,
            lowrank_layout: LowRankGateWeightLayout::RowMajorF32,
        }
    }

    /// Compiles a CPU kernel from `spec`, extracting template parameters for specialized families.
    ///
    /// # Errors
    /// Returns [`DeviceError::CompilationFailed`] if a required template constant is missing or invalid.
    pub(crate) fn from_spec(
        canonical: CanonicalKernel,
        spec: &KernelSpec<'_>,
    ) -> Result<Self, DeviceError> {
        let affine_bits = match canonical {
            CanonicalKernel::QmvAffineBits
            | CanonicalKernel::GatherQmvAffineBits
            | CanonicalKernel::SwigluDownAffineBits => {
                Some(affine_bits::parse_affine_bits_cpu_spec(spec)?)
            }
            _ => None,
        };
        let lowrank_layout = if canonical == CanonicalKernel::NormLowrankGated {
            affine_bits::parse_lowrank_norm_layout(spec)?
        } else {
            LowRankGateWeightLayout::RowMajorF32
        };
        Ok(Self {
            id: spec.id,
            canonical,
            affine_bits,
            lowrank_layout,
        })
    }

    /// Returns the canonical kernel variant.
    #[must_use]
    pub const fn canonical(&self) -> CanonicalKernel {
        self.canonical
    }

    /// Returns the retained `AffineBits` template specialization when compiled from `qmv_affine_bits`.
    #[must_use]
    pub const fn affine_bits_spec(&self) -> Option<AffineBitsCpuSpec> {
        self.affine_bits
    }
}

impl ComputeKernel for CpuKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn id(&self) -> KernelId {
        self.id
    }

    fn workgroup_size(&self) -> [u32; 3] {
        [1, 1, 1]
    }
}

/// Compile-time array of all canonical compute kernels supported by Flm.
pub const ALL_CANONICAL_KERNELS: &[CanonicalKernel] = &[
    CanonicalKernel::Add,
    CanonicalKernel::Silu,
    CanonicalKernel::GeluErf,
    CanonicalKernel::GeluTanh,
    CanonicalKernel::ClipNanGuard,
    CanonicalKernel::ClipNanGuardInplace,
    CanonicalKernel::Swiglu,
    CanonicalKernel::RmsNorm,
    CanonicalKernel::RmsNormInplace,
    CanonicalKernel::RmsNormGemma,
    CanonicalKernel::RmsNormGated,
    CanonicalKernel::LayerNorm,
    CanonicalKernel::Qmv4Bit,
    CanonicalKernel::Qmv4BitBias,
    CanonicalKernel::GatherQmv4Bit,
    CanonicalKernel::Dequant4Bit,
    CanonicalKernel::EmbedLookup4Bit,
    CanonicalKernel::EmbedGather4Bit,
    CanonicalKernel::RmsNormQmv,
    CanonicalKernel::SwigluDownProj,
    CanonicalKernel::GemvLoraA,
    CanonicalKernel::GemvLoraBAdd,
    CanonicalKernel::MoeRouter,
    CanonicalKernel::FusedMoeRouter,
    CanonicalKernel::RouterGemvLogits,
    CanonicalKernel::RouterTopkGroupSelect,
    CanonicalKernel::SoftmaxTopk,
    CanonicalKernel::MoeTopkRadixSelect,
    CanonicalKernel::SortByExpert,
    CanonicalKernel::Unsort,
    CanonicalKernel::MoeCombine,
    CanonicalKernel::RopeInterleaved,
    CanonicalKernel::RopeNeox,
    CanonicalKernel::MropeInterleaved,
    CanonicalKernel::MropeNeox,
    CanonicalKernel::MropePositions,
    CanonicalKernel::KdaRecurrent,
    CanonicalKernel::KdaChunk,
    CanonicalKernel::KdaNormQk,
    CanonicalKernel::KdaGating,
    CanonicalKernel::GateHead,
    CanonicalKernel::MlaDecode,
    CanonicalKernel::MlaPrefill,
    CanonicalKernel::GqaDecode,
    CanonicalKernel::GqaPrefill,
    CanonicalKernel::ShortConv1dDecode,
    CanonicalKernel::ShortConv1dPrefill,
    CanonicalKernel::Argmax,
    CanonicalKernel::RepetitionPenalty,
    CanonicalKernel::Prerouter,
    CanonicalKernel::ImagePatchifyBicubic,
    CanonicalKernel::ImagePatchifyBilinear,
    CanonicalKernel::ImagePatchifyVideoBicubic,
    CanonicalKernel::PixelUnshuffle,
    CanonicalKernel::PixelUnshuffleMean,
    CanonicalKernel::ScatterRows,
    CanonicalKernel::StftMel,
];

/// Compile-time array of all registered kernel IDs matching [`ALL_CANONICAL_KERNELS`].
pub const ALL_REGISTERED_KERNEL_IDS: &[KernelId] = &[
    ID_ADD,
    ID_SILU,
    ID_GELU_ERF,
    ID_GELU_TANH,
    ID_CLIP_NAN_GUARD,
    ID_CLIP_NAN_GUARD_INPLACE,
    ID_SWIGLU,
    ID_RMSNORM,
    ID_RMSNORM_INPLACE,
    ID_RMSNORM_GEMMA,
    ID_RMSNORM_GATED,
    ID_LAYERNORM,
    ID_QMV_4BIT,
    ID_QMV_4BIT_BIAS,
    ID_GATHER_QMV_4BIT,
    ID_DEQUANT_4BIT,
    ID_EMBED_LOOKUP_4BIT,
    ID_EMBED_GATHER_4BIT,
    ID_RMSNORM_QMV,
    ID_SWIGLU_DOWN_PROJ,
    ID_GEMV_LORA_A,
    ID_GEMV_LORA_B_ADD,
    ID_MOE_ROUTER,
    ID_FUSED_MOE_ROUTER,
    ID_ROUTER_GEMV_LOGITS,
    ID_ROUTER_TOPK_GROUP_SELECT,
    ID_SOFTMAX_TOPK,
    ID_MOE_TOPK_RADIX_SELECT,
    ID_SORT_BY_EXPERT,
    ID_UNSORT,
    ID_MOE_COMBINE,
    ID_ROPE_INTERLEAVED,
    ID_ROPE_NEOX,
    ID_MROPE_INTERLEAVED,
    ID_MROPE_NEOX,
    ID_MROPE_POSITIONS,
    ID_KDA_RECURRENT,
    ID_KDA_CHUNK,
    ID_KDA_NORM_QK,
    ID_KDA_GATING,
    ID_GATE_HEAD,
    ID_MLA_DECODE,
    ID_MLA_PREFILL,
    ID_GQA_DECODE,
    ID_GQA_PREFILL,
    ID_SHORT_CONV1D_DECODE,
    ID_SHORT_CONV1D_PREFILL,
    ID_ARGMAX,
    ID_REPETITION_PENALTY,
    ID_PREROUTER,
    ID_IMAGE_PATCHIFY_BICUBIC,
    ID_IMAGE_PATCHIFY_BILINEAR,
    ID_IMAGE_PATCHIFY_VIDEO_BICUBIC,
    ID_PIXEL_UNSHUFFLE,
    ID_PIXEL_UNSHUFFLE_MEAN,
    ID_SCATTER_ROWS,
    ID_STFT_MEL,
];

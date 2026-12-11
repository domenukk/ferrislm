#![doc = include_str!("../README.md")]
//!
//! Every kernel is written once in safe, portable [`wide`] SIMD and lowered by the compiler to
//! the instruction set enabled for the target (NEON on `AArch64`, SSE2/AVX2/FMA on x86, SIMD128
//! on wasm), so the same source runs on every OS. Higher-level crates (`flm-quant`, `flm-ops`,
//! `flm-engine`) consume the kernels through safe function pointer tables ([`CpuKernelTable`])
//! selected by hardware runtime feature detection ([`CpuFeatureSet`]).
//!
//! Every module is `#![forbid(unsafe_code)]` except `kernels::arm_dotprod` /
//! `kernels::arm_int_dot` and `kernels::x86_int_dot` / `kernels::x86_float`, which hold
//! runtime-feature-verified `#[target_feature]` / hardware dot-product proof tokens.

use std::sync::atomic::{AtomicU8, Ordering};

pub mod blocks;
pub mod features;
pub mod kernels;
pub mod table;
pub mod tier;

pub use blocks::{
    BLOCK_Q8_1_BYTES, BlockIQ4_NL, BlockQ4_K, BlockQ8_0, BlockQ8_1, BlockQ8_1F16, BlockQ8_K,
    K_SCALE_BYTES, K_SUBBLOCKS, KVALUES_IQ4NL, Q8_BLOCK_ELEMS, QK_K, get_scale_min_k4,
};
pub use features::{
    CpuFeatureSet, FEAT_AVX_VNNI, FEAT_AVX2, FEAT_AVX512BW, FEAT_AVX512F, FEAT_AVX512VL,
    FEAT_AVX512VNNI, FEAT_DOTPROD, FEAT_F16C, FEAT_FMA, FEAT_I8MM, FEAT_NEON,
};
pub use kernels::{
    gdn_simd::{
        GDN_FAST_STATE_DIM, GdnHeadStepParams, gdn_l2_norm_heads_for_tier,
        gdn_l2_norm_heads_portable, gdn_update_head_s128_for_tier, gdn_update_head_s128_scalar,
        hc_mix_accum_stream_for_tier, hc_mix_streams_for_tier,
    },
    strata_q3k::{
        qmv_tile_pair_q3_k_q8_k_direct, qmv_tile_q3_k_q8_k_direct, unpack_q3_k_scales_fast,
        vec_dot_q3_k_q8_k_for_tier,
    },
    tile_bf16::{
        BF16_ELEM_BYTES, BF16_TILE8_LANES, MAX_BF16_STACK_COLS, dot_bf16_bf16_for_tier,
        dot_bf16_bf16_scalar, dot_bf16_f32_for_tier, dot_bf16_f32_scalar, f32_to_bf16_rne,
        has_hw_bf16_dot_for_tier, qmm_tile_bf16_bf16_for_tier, qmm_tile_bf16_f32_for_tier,
        qmm_tile_bf16_f32_scalar, qmv_tile_bf16_bf16_for_tier, qmv_tile_bf16_f32_for_tier,
        qmv_tile_bf16_f32_scalar, qmv_tile8_bf16_bf16_for_tier, qmv_tile8_bf16_f32_for_tier,
        qmv_tile8_bf16_f32_scalar, quantize_f32_to_bf16_for_tier, quantize_f32_to_bf16_scalar,
        split_f32_to_bf16_pair, split_f32_to_bf16_pair_for_tier,
    },
    tile_gguf::{
        IQ4_GEMM_TOK_LANES, IQ4_TILE8_LANES, Q4_0_QS_BYTES, Q4_0Block, Q8_GEMM_TOK_LANES,
        Q8_TILE8_LANES, RAW_IQ4_NL_BLOCK_BYTES, RAW_Q4_0_BLOCK_BYTES, RAW_Q8_0_BLOCK_BYTES,
        dot_row_iq4_nl_q8_1_for_tier, dot_row_iq4_nl_q8_1_scalar, dot_row_q4_0_f32_for_tier,
        dot_row_q4_0_q8_1_for_tier, dot_row_q4_0_q8_1_scalar, dot_row_q8_0_f32_for_tier,
        dot_row_q8_0_q8_1_for_tier, dot_row_q8_0_q8_1_scalar,
        qmm_rows4_tok4_iq4_nl_q8_1_acc_for_tier, qmm_rows4_tok4_iq4_nl_q8_1_for_tier,
        qmm_rows4_tok4_iq4_nl_q8_1_scalar, qmm_rows4_tok4_q8_0_q8_1_acc_for_tier,
        qmm_rows4_tok4_q8_0_q8_1_for_tier, qmm_rows4_tok4_q8_0_q8_1_scalar,
        qmv_rows4_iq4_nl_q8_1_for_tier, qmv_rows4_q4_0_f32_for_tier, qmv_rows4_q4_0_q8_1_for_tier,
        qmv_rows4_q8_0_f32_for_tier, qmv_rows4_q8_0_q8_1_for_tier, qmv_rows8_iq4_nl_q8_1_for_tier,
        qmv_rows8_iq4_nl_q8_1_scalar, qmv_rows8_q4_0_q8_1_for_tier, qmv_rows8_q4_0_q8_1_scalar,
        qmv_rows8_q8_0_q8_1_for_tier, qmv_rows8_q8_0_q8_1_scalar, qmv_tile_pair_q4_0_q8_1_for_tier,
        qmv_tile_q4_0_q8_1_for_tier, qmv_tile_q4_0_q8_1_scalar,
    },
    tile_q4_0::{BlockQ4_0x8, Q4_0x8Kernel},
    vnni::{avx_vnni_dot_q8_0_q8_1_raw, avx512_vnni_dot_q8_0_q8_1_raw},
};
pub use table::{
    CpuKernelTable, DotAffine4Q8_1Fn, DotAffine4Q8_1X4Fn, DotIq4NlQ8_1Fn, DotQ4KQ8KSubblockFn,
    DotQ8_0Q8_1Fn, ExpShiftedFn, GeluFn, RmsNormFn, RopeFn, ScoreSpanFn, SiluFn, SiluMulFn,
    SiluMulInplaceFn, SoftmaxFn, VecDotF32Fn, VecDotI8Fn, VecDotIq4NlQ8_1Fn, VecDotQ4KQ8KFn,
    VecDotQ8_0Q8_1Fn, WeightedRowSumFn,
};
pub use tier::{CpuKernelTier, KernelTierError};

const CODE_AUTO: u8 = 0;
const CODE_SCALAR: u8 = 1;
const CODE_AVX2_FMA: u8 = 2;
const CODE_AVX_VNNI: u8 = 3;
const CODE_AVX512: u8 = 4;
const CODE_AVX512_VNNI: u8 = 5;
const CODE_NEON_DOTPROD: u8 = 6;
const CODE_NEON_I8MM: u8 = 7;

static ACTIVE_TIER_CODE: AtomicU8 = AtomicU8::new(CODE_AUTO);

const fn tier_to_code(tier: CpuKernelTier) -> u8 {
    match tier {
        CpuKernelTier::Scalar => CODE_SCALAR,
        CpuKernelTier::Avx2Fma => CODE_AVX2_FMA,
        CpuKernelTier::AvxVnni => CODE_AVX_VNNI,
        CpuKernelTier::Avx512 => CODE_AVX512,
        CpuKernelTier::Avx512Vnni => CODE_AVX512_VNNI,
        CpuKernelTier::NeonDotprod => CODE_NEON_DOTPROD,
        CpuKernelTier::NeonI8mm => CODE_NEON_I8MM,
    }
}

const fn code_to_tier(code: u8) -> Option<CpuKernelTier> {
    match code {
        CODE_SCALAR => Some(CpuKernelTier::Scalar),
        CODE_AVX2_FMA => Some(CpuKernelTier::Avx2Fma),
        CODE_AVX_VNNI => Some(CpuKernelTier::AvxVnni),
        CODE_AVX512 => Some(CpuKernelTier::Avx512),
        CODE_AVX512_VNNI => Some(CpuKernelTier::Avx512Vnni),
        CODE_NEON_DOTPROD => Some(CpuKernelTier::NeonDotprod),
        CODE_NEON_I8MM => Some(CpuKernelTier::NeonI8mm),
        _ => None,
    }
}

/// Return the currently active CPU kernel tier.
///
/// If an explicit tier was configured via [`set_active_tier`], that tier is returned.
/// Otherwise, `"auto"` resolution determines the highest supported tier for the current CPU.
#[must_use]
pub fn active_tier() -> CpuKernelTier {
    let code = ACTIVE_TIER_CODE.load(Ordering::Acquire);
    match code_to_tier(code) {
        Some(tier) => tier,
        None => CpuFeatureSet::detect().highest_tier(),
    }
}

/// Return the kernel dispatch table for the currently active CPU tier.
#[must_use]
pub fn active_table() -> &'static CpuKernelTable {
    CpuKernelTable::for_tier(active_tier())
}

/// Configure the active CPU kernel tier.
///
/// # Errors
/// Returns [`KernelTierError::UnsupportedTier`] if the requested tier is not supported
/// by the active CPU.
pub fn set_active_tier(tier: CpuKernelTier) -> Result<(), KernelTierError> {
    let features = CpuFeatureSet::detect();
    if !features.supports_tier(tier) {
        return Err(KernelTierError::UnsupportedTier {
            requested: tier,
            features: features.summary(),
        });
    }

    ACTIVE_TIER_CODE.store(tier_to_code(tier), Ordering::Release);
    Ok(())
}

/// Reset the active tier override back to `"auto"`.
pub fn reset_active_tier() {
    ACTIVE_TIER_CODE.store(CODE_AUTO, Ordering::Release);
}

/// Diagnostic report structure for `flm doctor` (`L141.B.1`, item 5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DoctorCpuDiagnostics {
    /// Detected hardware features on the host CPU.
    pub detected_features: CpuFeatureSet,
    /// All kernel tiers supported by the detected CPU features.
    pub supported_tiers: Vec<CpuKernelTier>,
    /// Highest capability tier available on the host CPU.
    pub highest_tier: CpuKernelTier,
    /// Currently active kernel tier.
    pub active_tier: CpuKernelTier,
    /// Comma-separated list of detected hardware features.
    pub features_summary: String,
    /// Formatted multi-line diagnostic summary.
    pub report: String,
}

/// Collect structured CPU diagnostics for `flm doctor` (`L141.B.1`, item 5).
#[must_use]
pub fn doctor_cpu_diagnostics() -> DoctorCpuDiagnostics {
    let detected_features = CpuFeatureSet::detect();
    let supported_tiers = detected_features.supported_tiers();
    let highest_tier = detected_features.highest_tier();
    let active = active_tier();
    let features_summary = detected_features.summary();
    let report = format_doctor_cpu_report();

    DoctorCpuDiagnostics {
        detected_features,
        supported_tiers,
        highest_tier,
        active_tier: active,
        features_summary,
        report,
    }
}

/// Format a multi-line CPU diagnostics report for `flm doctor` (`L141.B.1`, item 5).
#[must_use]
pub fn format_doctor_cpu_report() -> String {
    let detected = CpuFeatureSet::detect();
    let supported = detected.supported_tiers();
    let highest = detected.highest_tier();
    let active = active_tier();

    let mut supported_names = Vec::with_capacity(supported.len());
    for tier in &supported {
        supported_names.push(tier.as_str());
    }

    let supported_str = if supported_names.is_empty() {
        "none".to_owned()
    } else {
        supported_names.join(", ")
    };

    let target_arch = if cfg!(target_arch = "x86_64") {
        "x86_64"
    } else if cfg!(target_arch = "aarch64") {
        "aarch64"
    } else if cfg!(target_arch = "x86") {
        "x86"
    } else {
        "generic"
    };

    format!(
        "CPU Architecture: {target_arch}\n\
         Detected Features: {}\n\
         Supported Tiers: {supported_str}\n\
         Highest Tier: {}\n\
         Active Tier: {}",
        detected.summary(),
        highest.as_str(),
        active.as_str(),
    )
}

/// Return a summary string of detected features for `flm doctor` (`L141.B.1`, item 5).
#[must_use]
pub fn detected_features_summary() -> String {
    CpuFeatureSet::detect().summary()
}

/// Return all supported kernel tiers on the active host CPU.
#[must_use]
pub fn supported_tiers() -> Vec<CpuKernelTier> {
    CpuFeatureSet::detect().supported_tiers()
}

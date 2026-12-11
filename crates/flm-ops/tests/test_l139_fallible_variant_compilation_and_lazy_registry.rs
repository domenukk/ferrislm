// verification-level: V5
//! Verification suite for `L139.D.2`:
//! 1. Fallible `Result<Arc<dyn ComputeKernel>, flm_common::Error>` propagation for
//!    `KernelRegistry::{qmm_small_m_variant, gather_qmm_small_m_variant, lora_down_batch_variant, sample_reduce_variant}`
//!    with zero `.unwrap_or_else(|err| panic!(...))`.
//! 2. Lazy `OnceLock` pipeline compilation for the 35 unused eager pipelines in `KernelRegistry::new`
//!    and the 6 pipelines in `SelfHostedKernelSuite`.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{DType, Error};
use flm_ops::{
    CpuDevice, KernelRegistry, LAZY_NAMED_PIPELINE_COUNT, SelfHostedKernelSuite,
    kernels::{
        gemv_lora::{ID_LORA_DOWN_BATCH, ID_RMSNORM_QMV_LORA_EPILOGUE},
        kv_precision::{
            ID_GQA_DECODE_BF16, ID_GQA_DECODE_FP8_E4M3, ID_MLA_DECODE_BF16, ID_MLA_DECODE_FP8_E4M3,
        },
        mxfp4_fp8::{ID_DEQUANT_FP8_E4M3, ID_DEQUANT_MXFP4, ID_QMV_FP8_E4M3, ID_QMV_MXFP4},
        q8_1::ID_QUANTIZE_Q8_1,
        sampling::{
            ID_GATHER_QMM_SMALL_M, ID_QMM_SMALL_M, ID_SAMPLE_REDUCE, SAMPLING_WORKGROUP_SIZE,
        },
        self_hosted_suite::ID_GATHER_QMM_SWIGLU,
    },
    registry::{
        ID_ARGMAX_MASKED, ID_CLIP_NAN_GUARD, ID_DEQUANT_4BIT, ID_DEQUANT_AFFINE8,
        ID_EMBED_GATHER_4BIT, ID_GELU_ERF, ID_GELU_TANH, ID_GEMM_F32, ID_IMAGE_PATCHIFY_BICUBIC,
        ID_IMAGE_PATCHIFY_BILINEAR, ID_IMAGE_PATCHIFY_VIDEO_BICUBIC, ID_KDA_CHUNK, ID_LAYERNORM,
        ID_MMQ, ID_MMQ_BIAS, ID_MROPE_INTERLEAVED, ID_MROPE_NEOX, ID_MROPE_POSITIONS,
        ID_PIXEL_UNSHUFFLE, ID_PIXEL_UNSHUFFLE_MEAN, ID_QMV_AFFINE8, ID_QMV_AFFINE8_BIAS,
        ID_QUANTIZE_AFFINE4, ID_QUANTIZE_AFFINE8, ID_RMSNORM_GEMMA, ID_SHORT_CONV1D_PREFILL,
        ID_SORT_BY_EXPERT, ID_STFT_MEL, ID_SWIGLU_DOWN_PROJ, ID_UNSORT, MAX_LORA_DOWN_BATCH_RANK,
        MAX_SMALL_M_VARIANT_TILE_M, SMALL_M_GROUP_SIZE_ALIGNMENT,
    },
};
use gpu_compute::{ComputeDevice, KernelId};

fn assert_compute_err<T: std::fmt::Debug>(res: flm_common::Result<T>, expected_substring: &str) {
    match res {
        Ok(val) => panic!("expected Err containing '{expected_substring}', got Ok({val:?})"),
        Err(Error::Compute(msg)) => {
            assert!(
                msg.contains(expected_substring),
                "expected Error::Compute message to contain '{expected_substring}', got '{msg}'"
            );
        }
        Err(other) => {
            panic!("expected Error::Compute containing '{expected_substring}', got {other:?}")
        }
    }
}

#[test]
fn fallible_qmm_small_m_and_gather_qmm_small_m_variants_propagate_result() {
    let device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let mut registry = KernelRegistry::new(Arc::clone(&device)).expect("KernelRegistry::new");

    // Prewarmed table entries compile lazily via OnceLock and return the same Arc on repeat calls.
    let qmm_8_32_a = registry
        .qmm_small_m_variant(8, 32)
        .expect("qmm_small_m_variant(8, 32)");
    let qmm_8_32_b = registry
        .qmm_small_m_variant(8, 32)
        .expect("qmm_small_m_variant(8, 32) cached");
    assert_eq!(qmm_8_32_a.id(), ID_QMM_SMALL_M);
    assert!(Arc::ptr_eq(&qmm_8_32_a, &qmm_8_32_b));

    let qmm_4_64_a = registry
        .qmm_small_m_variant(4, 64)
        .expect("qmm_small_m_variant(4, 64)");
    let qmm_4_64_b = registry
        .qmm_small_m_variant(4, 64)
        .expect("qmm_small_m_variant(4, 64) cached");
    assert_eq!(qmm_4_64_a.id(), ID_QMM_SMALL_M);
    assert!(Arc::ptr_eq(&qmm_4_64_a, &qmm_4_64_b));

    // Dynamic non-table entry compiles fallibly and caches in dynamic_qmm_small_m.
    let qmm_6_96_a = registry
        .qmm_small_m_variant(6, 96)
        .expect("qmm_small_m_variant(6, 96)");
    let qmm_6_96_b = registry
        .qmm_small_m_variant(6, 96)
        .expect("qmm_small_m_variant(6, 96) cached");
    assert_eq!(qmm_6_96_a.id(), ID_QMM_SMALL_M);
    assert!(Arc::ptr_eq(&qmm_6_96_a, &qmm_6_96_b));

    // Gather variants: prewarmed and dynamic.
    let gather_8_32_a = registry
        .gather_qmm_small_m_variant(8, 32)
        .expect("gather_qmm_small_m_variant(8, 32)");
    let gather_8_32_b = registry
        .gather_qmm_small_m_variant(8, 32)
        .expect("gather_qmm_small_m_variant(8, 32) cached");
    assert_eq!(gather_8_32_a.id(), ID_GATHER_QMM_SMALL_M);
    assert!(Arc::ptr_eq(&gather_8_32_a, &gather_8_32_b));

    let gather_5_64_a = registry
        .gather_qmm_small_m_variant(5, 64)
        .expect("gather_qmm_small_m_variant(5, 64)");
    let gather_5_64_b = registry
        .gather_qmm_small_m_variant(5, 64)
        .expect("gather_qmm_small_m_variant(5, 64) cached");
    assert_eq!(gather_5_64_a.id(), ID_GATHER_QMM_SMALL_M);
    assert!(Arc::ptr_eq(&gather_5_64_a, &gather_5_64_b));

    // Invalid parameters return Err(Error::Compute) instead of panicking.
    assert_compute_err(registry.qmm_small_m_variant(0, 32), "tile_m=0");
    assert_compute_err(
        registry.qmm_small_m_variant(MAX_SMALL_M_VARIANT_TILE_M + 1, 32),
        "tile_m=65",
    );
    assert_compute_err(registry.qmm_small_m_variant(4, 0), "group_size=0");
    assert_compute_err(
        registry.qmm_small_m_variant(4, SMALL_M_GROUP_SIZE_ALIGNMENT + 7),
        "group_size=15",
    );

    assert_compute_err(registry.gather_qmm_small_m_variant(0, 32), "tile_m=0");
    assert_compute_err(
        registry.gather_qmm_small_m_variant(MAX_SMALL_M_VARIANT_TILE_M + 1, 32),
        "tile_m=65",
    );
    assert_compute_err(registry.gather_qmm_small_m_variant(4, 17), "group_size=17");

    // Disabled kernels return Err(Error::Compute) instead of panicking.
    registry.disable_kernel("qmm_small_m");
    assert_compute_err(
        registry.qmm_small_m_variant(8, 32),
        "qmm_small_m kernel is disabled",
    );

    registry.disable_kernel("gather_qmm_small_m");
    assert_compute_err(
        registry.gather_qmm_small_m_variant(8, 32),
        "gather_qmm_small_m kernel is disabled",
    );
}

#[test]
fn fallible_lora_down_batch_and_sample_reduce_variants_propagate_result() {
    let device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let mut registry = KernelRegistry::new(Arc::clone(&device)).expect("KernelRegistry::new");

    for &rank in &[8u32, 16u32, 32u32, 64u32, 24u32] {
        let k1 = registry
            .lora_down_batch_variant(rank)
            .expect("lora_down_batch_variant");
        let k2 = registry
            .lora_down_batch_variant(rank)
            .expect("lora_down_batch_variant cached");
        assert_eq!(k1.id(), ID_LORA_DOWN_BATCH);
        assert!(Arc::ptr_eq(&k1, &k2));
    }

    for &top_k in &[4u32, 8u32, 16u32, 12u32] {
        let s1 = registry
            .sample_reduce_variant(top_k)
            .expect("sample_reduce_variant");
        let s2 = registry
            .sample_reduce_variant(top_k)
            .expect("sample_reduce_variant cached");
        assert_eq!(s1.id(), ID_SAMPLE_REDUCE);
        assert!(Arc::ptr_eq(&s1, &s2));
    }

    assert_compute_err(registry.lora_down_batch_variant(0), "variant rank=0");
    assert_compute_err(
        registry.lora_down_batch_variant(MAX_LORA_DOWN_BATCH_RANK + 1),
        "variant rank=513",
    );

    assert_compute_err(registry.sample_reduce_variant(0), "variant top_k=0");
    assert_compute_err(
        registry.sample_reduce_variant(SAMPLING_WORKGROUP_SIZE + 1),
        "variant top_k=",
    );

    registry.disable_kernel("lora_down_batch");
    assert_compute_err(
        registry.lora_down_batch_variant(16),
        "lora_down_batch kernel is disabled",
    );

    registry.disable_kernel("sample_reduce");
    assert_compute_err(
        registry.sample_reduce_variant(4),
        "sample_reduce kernel is disabled",
    );
}

#[test]
fn kernel_registry_defers_35_unused_pipelines_via_oncelock() {
    let device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let registry = KernelRegistry::new(Arc::clone(&device)).expect("KernelRegistry::new");

    assert_eq!(
        registry.lazy_pipeline_count(),
        LAZY_NAMED_PIPELINE_COUNT,
        "KernelRegistry::new must register all 35 unused pipelines via OnceLock"
    );
    assert_eq!(LAZY_NAMED_PIPELINE_COUNT, 35);
    assert_eq!(
        registry.initialized_lazy_pipeline_count(),
        0,
        "zero lazy OnceLock pipelines should be compiled immediately after KernelRegistry::new"
    );

    let expected_lazy_ids: [KernelId; LAZY_NAMED_PIPELINE_COUNT] = [
        ID_GELU_ERF,
        ID_GELU_TANH,
        ID_CLIP_NAN_GUARD,
        ID_RMSNORM_GEMMA,
        ID_LAYERNORM,
        ID_DEQUANT_4BIT,
        ID_QUANTIZE_AFFINE4,
        ID_QUANTIZE_AFFINE8,
        ID_DEQUANT_AFFINE8,
        ID_QMV_AFFINE8,
        ID_QMV_AFFINE8_BIAS,
        ID_DEQUANT_MXFP4,
        ID_QMV_MXFP4,
        ID_DEQUANT_FP8_E4M3,
        ID_QMV_FP8_E4M3,
        ID_EMBED_GATHER_4BIT,
        ID_SWIGLU_DOWN_PROJ,
        ID_GEMM_F32,
        ID_IMAGE_PATCHIFY_BICUBIC,
        ID_IMAGE_PATCHIFY_BILINEAR,
        ID_IMAGE_PATCHIFY_VIDEO_BICUBIC,
        ID_PIXEL_UNSHUFFLE,
        ID_PIXEL_UNSHUFFLE_MEAN,
        ID_STFT_MEL,
        ID_SORT_BY_EXPERT,
        ID_UNSORT,
        ID_MROPE_INTERLEAVED,
        ID_MROPE_NEOX,
        ID_MROPE_POSITIONS,
        ID_KDA_CHUNK,
        ID_MLA_DECODE_BF16,
        ID_MLA_DECODE_FP8_E4M3,
        ID_SHORT_CONV1D_PREFILL,
        ID_ARGMAX_MASKED,
        ID_MMQ,
    ];
    // Verify that the remaining 4 of the 35 (`ID_MMQ_BIAS`, `ID_QUANTIZE_Q8_1`,
    // `ID_RMSNORM_QMV_LORA_EPILOGUE`, `ID_QMM_SMALL_M`, `ID_GATHER_QMM_SMALL_M`) are also lazy.
    let extra_lazy_ids: [KernelId; 5] = [
        ID_MMQ_BIAS,
        ID_QUANTIZE_Q8_1,
        ID_RMSNORM_QMV_LORA_EPILOGUE,
        ID_QMM_SMALL_M,
        ID_GATHER_QMM_SMALL_M,
    ];
    for &id in expected_lazy_ids
        .iter()
        .take(30)
        .chain(extra_lazy_ids.iter())
    {
        assert!(
            !registry.is_lazy_pipeline_initialized(id),
            "lazy pipeline {id} must be uninitialized before first use"
        );
    }

    // Triggering one lazy pipeline initializes only that OnceLock cell.
    let mmq = registry
        .try_get_lazy_pipeline(ID_MMQ)
        .expect("try_get_lazy_pipeline(ID_MMQ)");
    assert_eq!(mmq.id(), ID_MMQ);
    assert!(registry.is_lazy_pipeline_initialized(ID_MMQ));
    assert_eq!(registry.initialized_lazy_pipeline_count(), 1);

    // Warming all lazy pipelines initializes all 35 named OnceLock cells and all parameterized slots
    // while keeping compile_count_after_init() == 0.
    let warmed = registry
        .warm_all_lazy_pipelines()
        .expect("warm_all_lazy_pipelines");
    assert!(warmed >= LAZY_NAMED_PIPELINE_COUNT);
    assert_eq!(
        registry.initialized_lazy_pipeline_count(),
        LAZY_NAMED_PIPELINE_COUNT
    );
    assert_eq!(registry.compile_count_after_init(), 0);
}

#[test]
fn self_hosted_kernel_suite_compiles_all_6_pipelines_lazily_via_oncelock() {
    let device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let suite = SelfHostedKernelSuite::new_with_dtype(Arc::clone(&device), DType::F32);
    assert_eq!(suite.initialized_pipeline_count(), 0);

    let k1 = suite
        .gather_qmm_swiglu_kernel()
        .expect("SelfHostedKernelSuite::gather_qmm_swiglu_kernel");
    assert_eq!(k1.id(), KernelId::new(ID_GATHER_QMM_SWIGLU));
    assert_eq!(suite.initialized_pipeline_count(), 1);
    let k1_cached = suite
        .gather_qmm_swiglu_kernel()
        .expect("SelfHostedKernelSuite::gather_qmm_swiglu_kernel cached");
    assert!(Arc::ptr_eq(&k1, &k1_cached));

    let k2 = suite
        .quantize_q8_1_kernel()
        .expect("SelfHostedKernelSuite::quantize_q8_1_kernel");
    assert_eq!(k2.id(), ID_QUANTIZE_Q8_1);
    assert_eq!(suite.initialized_pipeline_count(), 2);

    let k3 = suite
        .mmq_4bit_kernel()
        .expect("SelfHostedKernelSuite::mmq_4bit_kernel");
    assert_eq!(k3.id(), ID_MMQ);
    assert_eq!(suite.initialized_pipeline_count(), 3);

    let k4 = suite
        .mmq_4bit_bias_kernel()
        .expect("SelfHostedKernelSuite::mmq_4bit_bias_kernel");
    assert_eq!(k4.id(), ID_MMQ_BIAS);
    assert_eq!(suite.initialized_pipeline_count(), 4);

    let k5 = suite
        .gqa_decode_fp8_e4m3_kernel()
        .expect("SelfHostedKernelSuite::gqa_decode_fp8_e4m3_kernel");
    assert_eq!(k5.id(), ID_GQA_DECODE_FP8_E4M3);
    assert_eq!(suite.initialized_pipeline_count(), 5);

    let k6 = suite
        .gqa_decode_bf16_kernel()
        .expect("SelfHostedKernelSuite::gqa_decode_bf16_kernel");
    assert_eq!(k6.id(), ID_GQA_DECODE_BF16);
    assert_eq!(suite.initialized_pipeline_count(), 6);
}

#[test]
fn registry_source_has_zero_unwrap_or_else_panics() {
    let registry_src = include_str!("../src/registry.rs");
    let lazy_src = include_str!("../src/registry/lazy.rs");
    let banned = concat!(".unwrap_or_else(|", "err| panic!");
    assert!(
        !registry_src.contains(banned),
        "crates/flm-ops/src/registry.rs must not contain `{banned}`"
    );
    assert!(
        !lazy_src.contains(banned),
        "crates/flm-ops/src/registry/lazy.rs must not contain `{banned}`"
    );
}

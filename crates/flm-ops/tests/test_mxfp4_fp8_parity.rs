// verification-level: V5
//! CPU vs GPU parity and load-time kernel validation tests for `WeightScheme::Mxfp4` and
//! `WeightScheme::Fp8E4m3` (`L74.B.4`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{QuantScheme, Shape, WeightScheme};
use flm_ops::{
    GpuTensor, KernelRegistry,
    kernels::mxfp4_fp8::{
        KERNEL_DEQUANT_FP8_E4M3, KERNEL_DEQUANT_MXFP4, KERNEL_QMV_FP8_E4M3, KERNEL_QMV_MXFP4,
        dequant_fp8_e4m3_gpu, dequant_mxfp4_gpu, qmv_fp8_e4m3_gpu, qmv_mxfp4_gpu,
        required_kernels_for_scheme,
    },
};
use flm_quant::mxfp4_fp8::{
    dequant_fp8_e4m3, dequant_mxfp4, qmv_fp8_e4m3, qmv_mxfp4, quantize_fp8_e4m3, quantize_mxfp4,
};
use gpu_compute::{device::ComputeDevice, vulkan::Context};

const TEST_OUT_DIM: usize = 16;
const TEST_IN_DIM: usize = 64;
const TEST_FP8_BLOCK_SIZE: usize = 32;
const DEQUANT_PARITY_ATOL: f32 = 1e-6;
const QMV_PARITY_ATOL: f32 = 1e-4;
const RECONSTRUCTION_COSINE_MIN: f32 = 0.96;

fn build_synthetic_weights(out_dim: usize, in_dim: usize) -> Vec<f32> {
    let total = out_dim * in_dim;
    let mut weights = Vec::with_capacity(total);
    for idx in 0..total {
        let phase = f32::from(match u16::try_from(idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) * 0.137;
        weights.push(phase.sin() * 1.75 + (phase * 0.5).cos() * 0.4);
    }
    weights
}

fn build_synthetic_input(in_dim: usize) -> Vec<f32> {
    let mut x = Vec::with_capacity(in_dim);
    for idx in 0..in_dim {
        let phase = f32::from(match u16::try_from(idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) * 0.213
            + 0.3;
        x.push(phase.cos() * 0.9 - (phase * 0.7).sin() * 0.35);
    }
    x
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        dot += va * vb;
        norm_a += va * va;
        norm_b += vb * vb;
    }
    dot / (norm_a.sqrt() * norm_b.sqrt()).max(1e-12)
}

#[test]
fn test_mxfp4_dequant_and_qmv_cpu_gpu_parity() {
    let _guard = flm_testkit::gpu::serial_guard();
    let weights = build_synthetic_weights(TEST_OUT_DIM, TEST_IN_DIM);
    let x = build_synthetic_input(TEST_IN_DIM);

    let qmat =
        quantize_mxfp4(&weights, TEST_OUT_DIM, TEST_IN_DIM).expect("quantize_mxfp4 must succeed");

    let mut cpu_dequant = vec![0.0f32; TEST_OUT_DIM * TEST_IN_DIM];
    dequant_mxfp4(
        &qmat.w_q,
        &qmat.scales_e8m0,
        TEST_OUT_DIM,
        TEST_IN_DIM,
        &mut cpu_dequant,
    )
    .expect("dequant_mxfp4 must succeed");

    let cos = cosine_similarity(&weights, &cpu_dequant);
    assert!(
        cos >= RECONSTRUCTION_COSINE_MIN,
        "MXFP4 reconstruction cosine {cos} below minimum {RECONSTRUCTION_COSINE_MIN}"
    );

    let mut cpu_qmv = vec![0.0f32; TEST_OUT_DIM];
    qmv_mxfp4(
        &qmat.w_q,
        &qmat.scales_e8m0,
        &x,
        TEST_OUT_DIM,
        TEST_IN_DIM,
        &mut cpu_qmv,
    )
    .expect("qmv_mxfp4 must succeed");

    let Ok(vk_ctx) = Context::new() else {
        flm_testkit::warn_no_gpu();
        return;
    };
    let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
    let registry = KernelRegistry::new(Arc::clone(&dev)).expect("KernelRegistry::new must succeed");

    let scales_words = qmat.scales_packed_u32();
    let d_wq = GpuTensor::from_u32(Arc::clone(&dev), Shape::from([qmat.w_q.len()]), &qmat.w_q)
        .expect("upload w_q");
    let d_scales = GpuTensor::from_u32(
        Arc::clone(&dev),
        Shape::from([scales_words.len()]),
        &scales_words,
    )
    .expect("upload scales_words");
    let d_dequant =
        GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([TEST_OUT_DIM, TEST_IN_DIM]))
            .expect("alloc d_dequant");

    dequant_mxfp4_gpu(
        registry.dequant_mxfp4.as_ref(),
        &d_wq,
        &d_scales,
        &d_dequant,
        TEST_OUT_DIM,
        TEST_IN_DIM,
    )
    .expect("dequant_mxfp4_gpu must succeed");
    let gpu_dequant = d_dequant.read_f32().expect("readback d_dequant");

    for (idx, (&cpu_v, &gpu_v)) in cpu_dequant.iter().zip(gpu_dequant.iter()).enumerate() {
        let diff = (cpu_v - gpu_v).abs();
        assert!(
            diff <= DEQUANT_PARITY_ATOL,
            "MXFP4 dequant mismatch at index {idx}: cpu={cpu_v}, gpu={gpu_v}, diff={diff}"
        );
    }

    let d_x =
        GpuTensor::from_f32(Arc::clone(&dev), Shape::from([TEST_IN_DIM]), &x).expect("upload x");
    let d_y =
        GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([TEST_OUT_DIM])).expect("alloc d_y");

    qmv_mxfp4_gpu(
        registry.qmv_mxfp4.as_ref(),
        &d_wq,
        &d_scales,
        &d_x,
        &d_y,
        TEST_OUT_DIM,
        TEST_IN_DIM,
    )
    .expect("qmv_mxfp4_gpu must succeed");
    let gpu_qmv = d_y.read_f32().expect("readback d_y");

    for (row, (&cpu_v, &gpu_v)) in cpu_qmv.iter().zip(gpu_qmv.iter()).enumerate() {
        let diff = (cpu_v - gpu_v).abs();
        assert!(
            diff <= QMV_PARITY_ATOL,
            "MXFP4 QMV mismatch at row {row}: cpu={cpu_v}, gpu={gpu_v}, diff={diff}"
        );
    }
}

#[test]
fn test_fp8_e4m3_dequant_and_qmv_cpu_gpu_parity() {
    let _guard = flm_testkit::gpu::serial_guard();
    let weights = build_synthetic_weights(TEST_OUT_DIM, TEST_IN_DIM);
    let x = build_synthetic_input(TEST_IN_DIM);

    let qmat = quantize_fp8_e4m3(&weights, TEST_OUT_DIM, TEST_IN_DIM, TEST_FP8_BLOCK_SIZE)
        .expect("quantize_fp8_e4m3 must succeed");

    let mut cpu_dequant = vec![0.0f32; TEST_OUT_DIM * TEST_IN_DIM];
    dequant_fp8_e4m3(
        &qmat.w_q,
        &qmat.scales,
        TEST_OUT_DIM,
        TEST_IN_DIM,
        TEST_FP8_BLOCK_SIZE,
        &mut cpu_dequant,
    )
    .expect("dequant_fp8_e4m3 must succeed");

    let cos = cosine_similarity(&weights, &cpu_dequant);
    assert!(
        cos >= RECONSTRUCTION_COSINE_MIN,
        "Fp8E4m3 reconstruction cosine {cos} below minimum {RECONSTRUCTION_COSINE_MIN}"
    );

    let mut cpu_qmv = vec![0.0f32; TEST_OUT_DIM];
    qmv_fp8_e4m3(
        &qmat.w_q,
        &qmat.scales,
        &x,
        TEST_OUT_DIM,
        TEST_IN_DIM,
        TEST_FP8_BLOCK_SIZE,
        &mut cpu_qmv,
    )
    .expect("qmv_fp8_e4m3 must succeed");

    let Ok(vk_ctx) = Context::new() else {
        flm_testkit::warn_no_gpu();
        return;
    };
    let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
    let registry = KernelRegistry::new(Arc::clone(&dev)).expect("KernelRegistry::new must succeed");

    let d_wq = GpuTensor::from_u32(Arc::clone(&dev), Shape::from([qmat.w_q.len()]), &qmat.w_q)
        .expect("upload w_q");
    let d_scales = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::from([qmat.scales.len()]),
        &qmat.scales,
    )
    .expect("upload scales");
    let d_dequant =
        GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([TEST_OUT_DIM, TEST_IN_DIM]))
            .expect("alloc d_dequant");

    dequant_fp8_e4m3_gpu(
        registry.dequant_fp8_e4m3.as_ref(),
        &d_wq,
        &d_scales,
        &d_dequant,
        TEST_OUT_DIM,
        TEST_IN_DIM,
        TEST_FP8_BLOCK_SIZE,
    )
    .expect("dequant_fp8_e4m3_gpu must succeed");
    let gpu_dequant = d_dequant.read_f32().expect("readback d_dequant");

    for (idx, (&cpu_v, &gpu_v)) in cpu_dequant.iter().zip(gpu_dequant.iter()).enumerate() {
        let diff = (cpu_v - gpu_v).abs();
        assert!(
            diff <= DEQUANT_PARITY_ATOL,
            "Fp8E4m3 dequant mismatch at index {idx}: cpu={cpu_v}, gpu={gpu_v}, diff={diff}"
        );
    }

    let d_x =
        GpuTensor::from_f32(Arc::clone(&dev), Shape::from([TEST_IN_DIM]), &x).expect("upload x");
    let d_y =
        GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([TEST_OUT_DIM])).expect("alloc d_y");

    qmv_fp8_e4m3_gpu(
        registry.qmv_fp8_e4m3.as_ref(),
        &d_wq,
        &d_scales,
        &d_x,
        &d_y,
        (TEST_OUT_DIM, TEST_IN_DIM, TEST_FP8_BLOCK_SIZE),
    )
    .expect("qmv_fp8_e4m3_gpu must succeed");
    let gpu_qmv = d_y.read_f32().expect("readback d_y");

    for (row, (&cpu_v, &gpu_v)) in cpu_qmv.iter().zip(gpu_qmv.iter()).enumerate() {
        let diff = (cpu_v - gpu_v).abs();
        assert!(
            diff <= QMV_PARITY_ATOL,
            "Fp8E4m3 QMV mismatch at row {row}: cpu={cpu_v}, gpu={gpu_v}, diff={diff}"
        );
    }
}

#[test]
fn test_weight_scheme_registry_load_time_validation() {
    let mxfp4 = WeightScheme::from(QuantScheme::Mxfp4);
    let fp8 = WeightScheme::from(QuantScheme::Fp8E4m3 {
        block_size: TEST_FP8_BLOCK_SIZE,
    });

    assert_eq!(
        required_kernels_for_scheme(mxfp4),
        &[KERNEL_QMV_MXFP4, KERNEL_DEQUANT_MXFP4]
    );
    assert_eq!(
        required_kernels_for_scheme(fp8),
        &[KERNEL_QMV_FP8_E4M3, KERNEL_DEQUANT_FP8_E4M3]
    );

    let _guard = flm_testkit::gpu::serial_guard();
    let Ok(vk_ctx) = Context::new() else {
        flm_testkit::warn_no_gpu();
        return;
    };
    let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
    let mut registry = KernelRegistry::new(dev).expect("KernelRegistry::new must succeed");

    assert!(registry.supports_weight_scheme(mxfp4).is_ok());
    assert!(registry.supports_weight_scheme(fp8).is_ok());

    registry.disable_kernel(KERNEL_QMV_MXFP4);
    let missing_mxfp4 = registry
        .supports_weight_scheme(mxfp4)
        .expect_err("disabled MXFP4 QMV kernel must fail load-time scheme check");
    assert_eq!(missing_mxfp4, KERNEL_QMV_MXFP4);

    registry.disable_kernel(KERNEL_QMV_FP8_E4M3);
    let missing_fp8 = registry
        .supports_weight_scheme(fp8)
        .expect_err("disabled FP8 E4M3 QMV kernel must fail load-time scheme check");
    assert_eq!(missing_fp8, KERNEL_QMV_FP8_E4M3);
}

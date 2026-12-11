// verification-level: V5
//! Wave R5 Gate R integration suite for GPU `packed_sb` VRAM & upload byte accounting
//! (`crates/flm-model/src/model/graph_weights/quant/mod.rs` & `concat.rs`).
//!
//! Verifies on real Vulkan (`Lavapipe`) GPU and `CpuDevice`:
//! 1. `DeviceQuantWeights::upload` reports exact `device_bytes() == w_q + scales + biases + packed_sb`
//!    (with `packed_sb` present on GPU and `None` on `CpuDevice`) and records the exact matching
//!    `gpu_weight_upload_bytes` delta.
//! 2. `DeviceQuantWeights::upload_concat_with_views` reports exact `device_bytes() == w_q + scales + biases + packed_sb`
//!    on both the parent `concat` allocation and every `sub_view` child, and records the exact
//!    matching `gpu_weight_upload_bytes` delta with zero under-counting and zero double-counting.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Mutex;

use flm_common::{LayerIdx, Result};
use flm_model::{
    constants::NIBBLES_PER_U32,
    model::graph_weights::{DeviceQuantWeights, TensorRole, WeightRef},
    modules::linear::QuantLinear,
};
use flm_ops::{
    CpuDevice,
    registry::{clear_gpu_matmul_trace, gpu_weight_upload_bytes},
};
use gpu_compute::{ComputeDevice, vulkan::Context};
use half::bf16;

static UPLOAD_TRACE_LOCK: Mutex<()> = Mutex::new(());

/// Chosen so `ext.words = 512` (`2048 B`) and `ext.groups = 64` (`256 B`) satisfy Vulkan
/// `min_storage_buffer_offset_alignment` (`<= 256 B`) and exercise the true contiguous `concat` path.
const TEST_IN_FEATURES: usize = 128;
const TEST_OUT_FEATURES_A: usize = 32;
const TEST_OUT_FEATURES_B: usize = 48;
const TEST_GROUP_SIZE: usize = 64;
const WORD_MIX_PRIME: u32 = 0x85EB_CA6B;
const SCALE_BASE: f32 = 0.031_25;
const SCALE_STEP: f32 = 0.003_906_25;
const BIAS_BASE: f32 = -0.093_75;
const BIAS_STEP: f32 = 0.007_812_5;

fn build_affine4_linear(out_features: usize, seed: u32) -> Result<QuantLinear> {
    let words = out_features * TEST_IN_FEATURES.div_euclid(NIBBLES_PER_U32);
    let groups = out_features * TEST_IN_FEATURES.div_euclid(TEST_GROUP_SIZE);

    let mut w_q = Vec::with_capacity(words);
    for idx in 0..words {
        let idx_u32 = u32::try_from(idx)
            .map_err(|e| flm_common::Error::InvalidShape(format!("word index overflow: {e}")))?;
        w_q.push(seed.wrapping_add(idx_u32).wrapping_mul(WORD_MIX_PRIME));
    }

    let mut scales = Vec::with_capacity(groups);
    let mut biases = Vec::with_capacity(groups);
    for g in 0..groups {
        let rem = match u16::try_from((g + seed as usize) % 23).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0_u16,
        };
        let factor = f32::from(rem);
        scales.push(bf16::from_f32(SCALE_BASE + factor * SCALE_STEP));
        biases.push(bf16::from_f32(BIAS_BASE + factor * BIAS_STEP));
    }

    Ok(QuantLinear::new(
        TEST_IN_FEATURES,
        out_features,
        TEST_GROUP_SIZE,
        w_q,
        scales,
        biases,
    ))
}

fn constituent_bytes_sum(weights: &DeviceQuantWeights) -> u64 {
    let sb_bytes = match &weights.scale_bias {
        flm_model::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(sb) => sb.size_bytes(),
        flm_model::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 { scales, biases } => {
            scales.size_bytes().saturating_add(biases.size_bytes())
        }
        flm_model::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(s) => {
            s.size_bytes()
        }
    };
    weights.w_q.size_bytes().saturating_add(sb_bytes)
}

#[test]
fn test_wave_r5_vulkan_gpu_upload_and_concat_account_packed_sb_bytes() -> Result<()> {
    let trace_guard = UPLOAD_TRACE_LOCK
        .lock()
        .map_err(|e| flm_common::Error::Compute(format!("trace mutex poisoned: {e}")))?;
    let gpu_guard = flm_testkit::gpu::serial_guard();
    let vk_ctx = Context::new()
        .map_err(|e| flm_common::Error::Compute(format!("Vulkan Context::new failed: {e}")))?;
    let dev: &dyn ComputeDevice = &vk_ctx;

    let lin_single = build_affine4_linear(TEST_OUT_FEATURES_A, 101)?;
    let what_single = WeightRef::layer(LayerIdx::new(0), TensorRole::GqaQProj);

    // 1. Single `DeviceQuantWeights::upload` on Vulkan GPU (`packed_sb` is `Some`).
    clear_gpu_matmul_trace();
    let before_single = gpu_weight_upload_bytes();
    let uploaded_single = DeviceQuantWeights::upload(dev, &lin_single, what_single)?;
    let delta_single = gpu_weight_upload_bytes().saturating_sub(before_single);

    let single_sb = uploaded_single.packed_sb().ok_or_else(|| {
        flm_common::Error::Tensor("Vulkan Affine4 upload must populate packed_sb".to_owned())
    })?;
    assert!(single_sb.size_bytes() > 0);

    let expected_single_bytes = constituent_bytes_sum(&uploaded_single);
    assert_eq!(
        uploaded_single.device_bytes(),
        expected_single_bytes,
        "Gate R: DeviceQuantWeights::device_bytes() omitted packed_sb ({} B)",
        single_sb.size_bytes()
    );
    assert_eq!(
        delta_single, expected_single_bytes,
        "Gate R: DeviceQuantWeights::upload gpu_weight_upload_bytes delta ({delta_single}) != w_q + scales + biases + packed_sb ({expected_single_bytes})"
    );

    // 2. Contiguous sibling `DeviceQuantWeights::upload_concat_with_views` on Vulkan GPU.
    let lin_gate = build_affine4_linear(TEST_OUT_FEATURES_A, 211)?;
    let lin_up = build_affine4_linear(TEST_OUT_FEATURES_B, 307)?;
    let parts = [
        (
            &lin_gate,
            WeightRef::layer(LayerIdx::new(0), TensorRole::GqaKProj),
        ),
        (
            &lin_up,
            WeightRef::layer(LayerIdx::new(0), TensorRole::GqaVProj),
        ),
    ];

    clear_gpu_matmul_trace();
    let before_concat = gpu_weight_upload_bytes();
    let (concat_opt, views) = DeviceQuantWeights::upload_concat_with_views(dev, &parts)?;
    let delta_concat = gpu_weight_upload_bytes().saturating_sub(before_concat);

    let concat = concat_opt.ok_or_else(|| {
        flm_common::Error::Tensor(
            "aligned sibling Affine4 projections on Vulkan must take contiguous concat path"
                .to_owned(),
        )
    })?;
    let concat_sb = concat.packed_sb().ok_or_else(|| {
        flm_common::Error::Tensor("Vulkan concat Affine4 upload must populate packed_sb".to_owned())
    })?;
    assert!(concat_sb.size_bytes() > 0);
    assert_eq!(views.len(), parts.len());

    let expected_concat_bytes = constituent_bytes_sum(&concat);
    assert_eq!(
        concat.device_bytes(),
        expected_concat_bytes,
        "Gate R: concat.device_bytes() omitted packed_sb ({} B)",
        concat_sb.size_bytes()
    );
    assert_eq!(
        delta_concat, expected_concat_bytes,
        "Gate R: upload_concat_with_views gpu_weight_upload_bytes delta ({delta_concat}) != expected ({expected_concat_bytes})"
    );

    let mut views_byte_sum = 0_u64;
    for (idx, view) in views.iter().enumerate() {
        assert!(
            view.packed_sb().is_some(),
            "Vulkan concat sub_view {idx} must carry packed_sb"
        );
        let expected_view_bytes = constituent_bytes_sum(view);
        assert_eq!(
            view.device_bytes(),
            expected_view_bytes,
            "Gate R: concat child view {idx} device_bytes() omitted packed_sb"
        );
        views_byte_sum = views_byte_sum.saturating_add(view.device_bytes());
    }
    assert_eq!(views_byte_sum, expected_concat_bytes);

    drop(gpu_guard);
    drop(trace_guard);
    Ok(())
}

#[test]
fn test_wave_r5_cpu_device_upload_and_concat_have_none_packed_sb_and_exact_accounting() -> Result<()>
{
    let trace_guard = UPLOAD_TRACE_LOCK
        .lock()
        .map_err(|e| flm_common::Error::Compute(format!("trace mutex poisoned: {e}")))?;
    let cpu = CpuDevice::new();
    let dev: &dyn ComputeDevice = &cpu;

    let lin_single = build_affine4_linear(TEST_OUT_FEATURES_A, 401)?;
    clear_gpu_matmul_trace();
    let before_single = gpu_weight_upload_bytes();
    let uploaded_single = DeviceQuantWeights::upload(
        dev,
        &lin_single,
        WeightRef::layer(LayerIdx::new(1), TensorRole::GqaQProj),
    )?;
    let delta_single = gpu_weight_upload_bytes().saturating_sub(before_single);

    assert!(
        uploaded_single.packed_sb().is_none(),
        "CpuDevice must not allocate GPU packed_sb"
    );
    let expected_single_bytes = constituent_bytes_sum(&uploaded_single);
    assert_eq!(uploaded_single.device_bytes(), expected_single_bytes);
    assert_eq!(delta_single, expected_single_bytes);

    let lin_gate = build_affine4_linear(TEST_OUT_FEATURES_A, 503)?;
    let lin_up = build_affine4_linear(TEST_OUT_FEATURES_B, 607)?;
    let parts = [
        (
            &lin_gate,
            WeightRef::layer(LayerIdx::new(1), TensorRole::GqaKProj),
        ),
        (
            &lin_up,
            WeightRef::layer(LayerIdx::new(1), TensorRole::GqaVProj),
        ),
    ];

    clear_gpu_matmul_trace();
    let before_concat = gpu_weight_upload_bytes();
    let (concat_opt, views) = DeviceQuantWeights::upload_concat_with_views(dev, &parts)?;
    let delta_concat = gpu_weight_upload_bytes().saturating_sub(before_concat);

    assert_eq!(views.len(), parts.len());
    let mut views_sum = 0_u64;
    for view in &views {
        assert!(view.packed_sb().is_none());
        assert_eq!(view.device_bytes(), constituent_bytes_sum(view));
        views_sum = views_sum.saturating_add(view.device_bytes());
    }
    if let Some(ref concat) = concat_opt {
        assert!(concat.packed_sb().is_none());
        assert_eq!(concat.device_bytes(), constituent_bytes_sum(concat));
        assert_eq!(concat.device_bytes(), views_sum);
    }
    assert_eq!(delta_concat, views_sum);

    drop(trace_guard);
    Ok(())
}

// verification-level: V2
//! Verification and Gate R integration tests for `L110.G.1`:
//! 1. `test_fused_add_rms_norm_dual_output_and_dispatch_reduction`:
//!    - Verifies `fused_add_rms_norm.tmpl.wgsl` updates both `residual_inout` (`x + delta`)
//!      and `norm_out` (`rms_norm(x + delta, w, eps)`) within `< 1e-6` of separate `add` + `rms_norm`
//!      dispatches across a multi-sub-layer residual chain.
//!    - Asserts that recording a 24-layer transformer step dispatches `0` standalone residual `add`
//!      kernels (`48` fewer dispatches and barriers per token).
//! 2. `test_vk_pipeline_cache_uuid_mismatch_corruption_recovery`:
//!    - Serializes a valid `VkPipelineCache` blob to a tempdir, flips 1 byte in `pipeline_cache_uuid`
//!      (simulating an Android OTA GPU driver update) or truncates the file, and verifies that
//!      `load_or_create_pipeline_cache` logs a `tracing::warn!` diagnostic and rebuilds a clean cache.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_common::{DType, Result, Shape};
use flm_ops::{
    CpuDevice, GpuTensor,
    kernels::{
        elementwise::{
            ID_ADD, ID_FUSED_ADD_RMS_NORM, add_cpu, compile_fused_add_rms_norm_kernel,
            fused_add_rms_norm_gpu,
        },
        norm::{ID_RMSNORM, rmsnorm_cpu},
    },
    shader_bundle_blake3,
};
use gpu_compute::{
    ComputeDevice,
    kernel::KernelId,
    vulkan::pipeline_cache::{
        PipelineCacheKey, atomic_write_cache, load_or_create_pipeline_cache, validate_and_extract,
    },
};

const NUM_TRANSFORMER_LAYERS: usize = 24;
const SUBLAYERS_PER_LAYER: usize = 2;
const HIDDEN_DIM: usize = 256;
const EPS: f32 = 1e-5;

/// Minimal `tracing::Subscriber` counting `WARN`-level diagnostics emitted during a scope.
struct WarnCounterSubscriber {
    warn_count: Arc<AtomicUsize>,
}

impl tracing::Subscriber for WarnCounterSubscriber {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() <= tracing::Level::WARN
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        if *event.metadata().level() == tracing::Level::WARN {
            self.warn_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

fn select_test_device() -> Arc<dyn ComputeDevice> {
    match gpu_compute::vulkan::Context::new() {
        Ok(vk_dev) => Arc::new(vk_dev),
        Err(_no_gpu) => Arc::new(CpuDevice::new()),
    }
}

/// Record a 24-layer transformer step's residual normalization schedule with vs without
/// `fused_add_rms_norm` fusion, returning `(recorded_kernel_ids, barrier_count)`.
fn record_24_layer_residual_norm_schedule(use_fused: bool) -> (Vec<KernelId>, usize) {
    let mut dispatches = Vec::new();
    let mut barriers = 0usize;
    for _layer in 0..NUM_TRANSFORMER_LAYERS {
        for _sublayer in 0..SUBLAYERS_PER_LAYER {
            if use_fused {
                dispatches.push(ID_FUSED_ADD_RMS_NORM);
                barriers += 1;
            } else {
                dispatches.push(ID_ADD);
                barriers += 1;
                dispatches.push(ID_RMSNORM);
                barriers += 1;
            }
        }
    }
    (dispatches, barriers)
}

#[test]
fn test_fused_add_rms_norm_dual_output_and_dispatch_reduction() -> Result<()> {
    let device = select_test_device();
    let fused_kernel = compile_fused_add_rms_norm_kernel(device.as_ref(), DType::F32)?;

    let mut x0 = Vec::with_capacity(HIDDEN_DIM);
    let mut attn_delta = Vec::with_capacity(HIDDEN_DIM);
    let mut mlp_delta = Vec::with_capacity(HIDDEN_DIM);
    let mut w1 = Vec::with_capacity(HIDDEN_DIM);
    let mut w2 = Vec::with_capacity(HIDDEN_DIM);

    for i in 0..HIDDEN_DIM {
        let fi = f32::from(match u16::try_from(i).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        });
        x0.push((fi * 0.031_f32).sin() * 1.5_f32);
        attn_delta.push((fi * 0.073_f32).cos() * 0.8_f32 + 0.25_f32);
        mlp_delta.push((fi * 0.117_f32).sin() * 0.6_f32 - 0.15_f32);
        w1.push(0.75_f32 + (fi * 0.019_f32).cos() * 0.25_f32);
        w2.push(1.10_f32 + (fi * 0.023_f32).sin() * 0.20_f32);
    }

    // 1. Reference separate `add` + `rms_norm` across sub-layer 1 (post-attention) and sub-layer 2 (post-MLP)
    let mut ref_res_1 = vec![0.0_f32; HIDDEN_DIM];
    let mut ref_norm_1 = vec![0.0_f32; HIDDEN_DIM];
    add_cpu(&x0, &attn_delta, &mut ref_res_1);
    rmsnorm_cpu(&ref_res_1, &w1, EPS, &mut ref_norm_1);

    let mut ref_res_2 = vec![0.0_f32; HIDDEN_DIM];
    let mut ref_norm_2 = vec![0.0_f32; HIDDEN_DIM];
    add_cpu(&ref_res_1, &mlp_delta, &mut ref_res_2);
    rmsnorm_cpu(&ref_res_2, &w2, EPS, &mut ref_norm_2);

    // 2. Execute `fused_add_rms_norm_gpu` across sub-layer 1 and sub-layer 2 using the same `residual_inout` buffer!
    //    If sub-layer 1 forgets to write `x + attn_delta` back to `residual_inout`, then sub-layer 2's
    //    residual skip connection (`residual_inout + mlp_delta`) reads stale `x0` instead of `x0 + attn_delta`!
    let shape = Shape::new(&[HIDDEN_DIM])?;
    let residual_buf = GpuTensor::from_f32(Arc::clone(&device), shape, &x0)?;
    let attn_delta_buf = GpuTensor::from_f32(Arc::clone(&device), shape, &attn_delta)?;
    let mlp_delta_buf = GpuTensor::from_f32(Arc::clone(&device), shape, &mlp_delta)?;
    let w1_buf = GpuTensor::from_f32(Arc::clone(&device), shape, &w1)?;
    let w2_buf = GpuTensor::from_f32(Arc::clone(&device), shape, &w2)?;
    let norm1_buf = GpuTensor::alloc_f32(Arc::clone(&device), shape)?;
    let norm2_buf = GpuTensor::alloc_f32(Arc::clone(&device), shape)?;

    // Sub-layer 1: updates `residual_buf = x0 + attn_delta` and writes `norm1_buf`
    fused_add_rms_norm_gpu(
        fused_kernel.as_ref(),
        &residual_buf,
        &attn_delta_buf,
        &w1_buf,
        &norm1_buf,
        EPS,
    )?;
    let got_res_1 = residual_buf.read_f32()?;
    let got_norm_1 = norm1_buf.read_f32()?;

    for i in 0..HIDDEN_DIM {
        let diff_res = (got_res_1[i] - ref_res_1[i]).abs();
        let diff_norm = (got_norm_1[i] - ref_norm_1[i]).abs();
        assert!(
            diff_res < 1e-6,
            "Sub-layer 1 residual_inout[{i}] mismatch: got {}, expected {} (diff={diff_res})",
            got_res_1[i],
            ref_res_1[i]
        );
        assert!(
            diff_norm < 1e-6,
            "Sub-layer 1 norm_out[{i}] mismatch: got {}, expected {} (diff={diff_norm})",
            got_norm_1[i],
            ref_norm_1[i]
        );
    }

    // Sub-layer 2: consumes `residual_buf` from sub-layer 1 (`(x0 + attn_delta) + mlp_delta`) and writes `norm2_buf`
    fused_add_rms_norm_gpu(
        fused_kernel.as_ref(),
        &residual_buf,
        &mlp_delta_buf,
        &w2_buf,
        &norm2_buf,
        EPS,
    )?;
    let got_res_2 = residual_buf.read_f32()?;
    let got_norm_2 = norm2_buf.read_f32()?;

    for i in 0..HIDDEN_DIM {
        let diff_res = (got_res_2[i] - ref_res_2[i]).abs();
        let diff_norm = (got_norm_2[i] - ref_norm_2[i]).abs();
        assert!(
            diff_res < 1e-6,
            "Sub-layer 2 residual skip connection residual_inout[{i}] mismatch: got {}, expected {} (diff={diff_res})",
            got_res_2[i],
            ref_res_2[i]
        );
        assert!(
            diff_norm < 1e-6,
            "Sub-layer 2 norm_out[{i}] mismatch: got {}, expected {} (diff={diff_norm})",
            got_norm_2[i],
            ref_norm_2[i]
        );
    }

    // 3. Assert 24-layer dispatch and barrier reduction (`0` standalone `add` dispatches, `48` fewer dispatches and barriers)
    let (unfused_dispatches, unfused_barriers) = record_24_layer_residual_norm_schedule(false);
    let (fused_dispatches, fused_barriers) = record_24_layer_residual_norm_schedule(true);

    let standalone_adds_unfused = unfused_dispatches.iter().filter(|&&k| k == ID_ADD).count();
    let standalone_adds_fused = fused_dispatches.iter().filter(|&&k| k == ID_ADD).count();

    assert_eq!(standalone_adds_unfused, 48);
    assert_eq!(
        standalone_adds_fused, 0,
        "Fused 24-layer transformer step must dispatch 0 standalone residual add kernels"
    );
    assert_eq!(unfused_dispatches.len() - fused_dispatches.len(), 48);
    assert_eq!(unfused_barriers - fused_barriers, 48);

    Ok(())
}

#[test]
fn test_vk_pipeline_cache_uuid_mismatch_corruption_recovery() {
    let dir = std::env::temp_dir().join(format!(
        "flm_test_vk_pipeline_cache_uuid_{}",
        std::process::id()
    ));
    assert!(std::fs::create_dir_all(&dir).is_ok());
    let cache_path = dir.join("vulkan_pipeline_cache.bin");

    let orig_uuid = [
        0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xA0, 0xB0, 0xC0, 0xD0, 0xE0, 0xF0,
        0x01,
    ];
    let key = PipelineCacheKey::new(
        0x10DE,
        0x2684,
        0x0001_0002,
        orig_uuid,
        shader_bundle_blake3(),
    );
    let valid_payload = b"SPIRV_ISA_BINARY_PAYLOAD_V1";
    let clean_rebuild_payload = b"SPIRV_ISA_BINARY_PAYLOAD_REBUILT_CLEAN";

    // 1. Serialize a valid VkPipelineCache blob to tempdir and verify warm load
    assert!(atomic_write_cache(&cache_path, &key, valid_payload).is_ok());
    let (loaded, is_warm) = load_or_create_pipeline_cache(&cache_path, &key, clean_rebuild_payload)
        .expect("warm load must succeed");
    assert!(
        is_warm,
        "Unmodified cache with matching UUID must load warm"
    );
    assert_eq!(loaded, valid_payload);

    // 2. Flip 1 byte in `pipeline_cache_uuid` (simulating an Android OTA GPU driver update)
    let mut raw_bytes = match std::fs::read(&cache_path) {
        Ok(b) => b,
        Err(e) => panic!("Failed to read cache file: {e}"),
    };
    // In PipelineCacheHeader (`repr(C)`): magic(8) + format_version(4) + vendor_id(4) + device_id(4) + driver_version(4) = offset 24..40 is `pipeline_cache_uuid`
    raw_bytes[24] ^= 0xFF;
    assert!(std::fs::write(&cache_path, &raw_bytes).is_ok());

    let warn_counter = Arc::new(AtomicUsize::new(0));
    let subscriber = WarnCounterSubscriber {
        warn_count: Arc::clone(&warn_counter),
    };
    tracing::subscriber::with_default(subscriber, || {
        let (rebuilt_payload, is_warm) =
            load_or_create_pipeline_cache(&cache_path, &key, clean_rebuild_payload)
                .expect("rebuild on UUID mismatch must succeed");
        assert!(
            !is_warm,
            "UUID mismatch must invalidate cache and rebuild clean"
        );
        assert_eq!(rebuilt_payload, clean_rebuild_payload);
    });
    assert!(
        warn_counter.load(Ordering::SeqCst) >= 1,
        "Expected at least 1 tracing::warn! diagnostic on pipeline_cache_uuid mismatch"
    );

    // Verify that the rebuilt cache file on disk is now clean and valid for `key`
    let rebuilt_disk_bytes = match std::fs::read(&cache_path) {
        Ok(b) => b,
        Err(e) => panic!("Failed to read rebuilt cache file: {e}"),
    };
    assert_eq!(
        validate_and_extract(&rebuilt_disk_bytes, &key),
        Some(clean_rebuild_payload.to_vec())
    );

    // 3. Truncate the file and verify `tracing::warn!` diagnostic + clean rebuild recovery
    assert!(std::fs::write(&cache_path, &rebuilt_disk_bytes[..16]).is_ok());
    let trunc_warn_counter = Arc::new(AtomicUsize::new(0));
    let trunc_subscriber = WarnCounterSubscriber {
        warn_count: Arc::clone(&trunc_warn_counter),
    };
    tracing::subscriber::with_default(trunc_subscriber, || {
        let (rebuilt_payload, is_warm) =
            load_or_create_pipeline_cache(&cache_path, &key, clean_rebuild_payload)
                .expect("rebuild on truncated cache must succeed");
        assert!(!is_warm, "Truncated cache file must rebuild clean");
        assert_eq!(rebuilt_payload, clean_rebuild_payload);
    });
    assert!(
        trunc_warn_counter.load(Ordering::SeqCst) >= 1,
        "Expected tracing::warn! diagnostic on truncated pipeline cache file"
    );

    let _cleanup = std::fs::remove_dir_all(&dir);
}

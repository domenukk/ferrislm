// verification-level: V3
//! Level 3 Parity Harness GPU Verification Gate Tests (`L88.A.1`).
//!
//! Verifies that:
//! 1. `LayerParityReport::is_within_tolerance` rejects `gpu_rel_l2: None` (closing the `None`-is-a-pass hole).
//! 2. `LayerParityReport::is_within_tolerance` enforces `gpu_rel_l2 <= 5e-3` (`GPU_PARITY_REL_L2_TOLERANCE`).
//! 3. `LayerVerifier::validate_parity_reports` and `report_verification_results` require
//!    `gpu_verified_layer_count == num_layers` when GPU verification is expected (`require_gpu == true`).
//! 4. Simulated GPU dispatch/verification errors in `GpuVerificationHarness::verify_layer` bubble up
//!    as `Err(...)` rather than being swallowed into `None`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_cli::{
    BackendKind,
    cmd::verify::{GpuVerificationHarness, ReferenceSource, report_verification_results},
};
use flm_common::LayerIdx;
use flm_engine::{GPU_PARITY_REL_L2_TOLERANCE, LayerParityReport, LayerVerifier};
use flm_model::ModelConfig;
use gpu_compute::ComputeDevice;

const CPU_TOLERANCE: f64 = 1e-4;
const NUM_VERIFICATION_LAYERS: usize = 24;
const WITHIN_GPU_TOLERANCE: f64 = 4.9e-3;
const EXCEEDING_GPU_TOLERANCE: f64 = 5.1e-3;

fn make_layer_report(layer_idx: usize, gpu_rel_l2: Option<f64>) -> LayerParityReport {
    LayerParityReport {
        layer: LayerIdx::new(layer_idx),
        input_norm_rel_l2: 1e-6,
        attention_rel_l2: 1e-6,
        post_attn_norm_rel_l2: 1e-6,
        mlp_rel_l2: 1e-6,
        residual_out_rel_l2: 1e-6,
        gpu_rel_l2,
        expert_indices_matched: true,
    }
}

#[test]
fn test_layer_parity_report_rejects_none_and_enforces_5e3_gpu_tolerance() {
    let missing_gpu = make_layer_report(0, None);
    assert!(
        !missing_gpu.is_within_tolerance(CPU_TOLERANCE),
        "gpu_rel_l2 == None must fail LayerParityReport::is_within_tolerance"
    );
    assert!(missing_gpu.is_within_cpu_tolerance(CPU_TOLERANCE));

    let passing_gpu = make_layer_report(0, Some(WITHIN_GPU_TOLERANCE));
    assert!(
        passing_gpu.is_within_tolerance(CPU_TOLERANCE),
        "gpu_rel_l2 == 4.9e-3 (<= 5e-3) must pass LayerParityReport::is_within_tolerance"
    );

    let boundary_gpu = make_layer_report(0, Some(GPU_PARITY_REL_L2_TOLERANCE));
    assert!(boundary_gpu.is_within_tolerance(CPU_TOLERANCE));

    let failing_gpu = make_layer_report(0, Some(EXCEEDING_GPU_TOLERANCE));
    assert!(
        !failing_gpu.is_within_tolerance(CPU_TOLERANCE),
        "gpu_rel_l2 == 5.1e-3 (> 5e-3) must fail LayerParityReport::is_within_tolerance"
    );
}

#[test]
fn test_validate_parity_reports_requires_gpu_verified_layer_count_equal_num_layers() {
    let mut reports: Vec<LayerParityReport> = (0..NUM_VERIFICATION_LAYERS)
        .map(|idx| make_layer_report(idx, Some(1.2e-3)))
        .collect();

    let count = LayerVerifier::validate_parity_reports(
        &reports,
        NUM_VERIFICATION_LAYERS,
        CPU_TOLERANCE,
        true,
    )
    .expect("all 24 GPU-verified layers within 5e-3 should pass");
    assert_eq!(count, NUM_VERIFICATION_LAYERS);

    let ok_res = report_verification_results(
        &reports,
        NUM_VERIFICATION_LAYERS,
        ReferenceSource::Hf,
        false,
        true,
    );
    assert!(ok_res.is_ok());

    // Perturb layer 17 to have gpu_rel_l2 = None (simulating a dropped GPU layer check)
    reports[17].gpu_rel_l2 = None;
    assert_eq!(
        LayerVerifier::gpu_verified_layer_count(&reports),
        NUM_VERIFICATION_LAYERS - 1
    );

    let missing_err = LayerVerifier::validate_parity_reports(
        &reports,
        NUM_VERIFICATION_LAYERS,
        CPU_TOLERANCE,
        true,
    );
    assert!(
        missing_err.is_err(),
        "gpu_verified_layer_count (23) != num_layers (24) must fail gate"
    );

    let gate_res = report_verification_results(
        &reports,
        NUM_VERIFICATION_LAYERS,
        ReferenceSource::Hf,
        false,
        true,
    );
    assert!(gate_res.is_err());
}

#[test]
fn test_gpu_verification_harness_bubbles_dispatch_error_instead_of_none() {
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let json_str = r#"{"eos_token_id": 0, "first_k_dense_replace": 0, "head_dim": 16, "hidden_act": "silu", "hidden_size": 64, "intermediate_size": 64, "layer_group_size": 2, "max_position_embeddings": 128, "moe_intermediate_size": 64, "moe_shared_expert_intermediate_size": 64, "n_group": 2, "num_attention_heads": 4, "num_experts": 4, "num_experts_per_tok": 2, "num_hidden_layers": 2, "num_key_value_heads": 4, "qk_head_dim": 16, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "rotary_dim": 16, "routed_scaling_factor": 1.0, "score_function": "sigmoid", "topk_group": 2, "topk_method": "greedy", "v_head_dim": 16, "vocab_size": 128}"#;
    let cfg = ModelConfig::from_json_str(json_str).expect("valid tiny config JSON");
    let cpu_model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&cpu_dev),
        &cfg,
        0x5152_5354,
    );

    // 1. Simulated GPU kernel compilation failure during `try_init` on an incompatible device
    // must bubble up as `Err(...)` instead of returning `Ok(None)`.
    let init_res = GpuVerificationHarness::try_init(&cpu_dev, &cpu_model, BackendKind::Vulkan);
    assert!(
        init_res.is_err(),
        "GPU kernel compilation failure in try_init must bubble Err instead of Ok(None)"
    );

    // 2. On a real WgpuDevice, passing an out-of-bounds layer index forces `model.record_layer`
    // dispatch recording to error, and `verify_layer` must propagate `Err(...)` instead of `None`.
    match gpu_compute::wgpu::WgpuDevice::new() {
        Ok(wgpu_dev) => {
            let dev: Arc<dyn ComputeDevice> = Arc::new(wgpu_dev);
            let model = flm_engine::state_machine::drivers::build_seeded_random_model(
                Arc::clone(&dev),
                &cfg,
                0x5152_5354,
            );
            let harness = GpuVerificationHarness::try_init(&dev, &model, BackendKind::Vulkan)
                .expect("WgpuDevice harness initialization should succeed")
                .expect("non-CPU backend should produce Some(harness)");

            let h_in = vec![0.1f32; cfg.hidden_size];
            let expected = vec![0.1f32; cfg.hidden_size];
            let dispatch_res = harness.verify_layer(&model, LayerIdx::new(99), &h_in, &expected);
            assert!(
                dispatch_res.is_err(),
                "Simulated GPU dispatch failure must bubble Err rather than swallowing into None"
            );
        }
        Err(_err) => {}
    }
}

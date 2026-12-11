// verification-level: V5
//! Integration tests for `L74.B.3`: Activation `TapPoint`s + GPTQ / AWQ Producers (`docs/design/training_and_quant.md` §3.5).
#![cfg(test)]

use flm_common::{BundleView, ExpertLayout, QuantScheme, policy::DeviceProfile};
use flm_quant::{
    AwqScaleAccumulator, CalibrationTapTable, DEFAULT_GPTQ_DAMPING, Estimator, GROUP_SIZE,
    GptqHessianAccumulator, META_CALIBRATION_DIGEST, PolicyWeightScheme, QuantizationPolicyTable,
    QuantizeJobRequest, TapKind, TapPoint, TinyCheckpointModel,
    calibrate_and_quantize_tiny_checkpoint, evaluate_checkpoint_kl_divergence, quantize_awq4,
    quantize_checkpoint, quantize_gptq4,
};
use flm_safetensors::SafeTensors;

#[test]
fn test_decode_path_without_taps_records_zero_extra_dispatches()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let src_path = dir.path().join("tiny_bf16.safetensors");
    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 64, 128, 0x74B3_0001)?;
    let model = TinyCheckpointModel::load_from_safetensors(&src_path)?;

    let mut logits_no_taps = vec![0.0_f32; model.vocab_size];
    let baseline_dispatches = model.forward_token_with_taps(3, None, &mut logits_no_taps)?;
    assert_eq!(
        baseline_dispatches, 12,
        "decode path with None taps must record exact baseline 12 dispatches"
    );

    // An empty CalibrationTapTable with no installed TapPoints must also record 0 extra dispatches
    let mut inert_table = CalibrationTapTable::new_for_corpus(&[3]);
    let mut logits_inert = vec![0.0_f32; model.vocab_size];
    let inert_dispatches =
        model.forward_token_with_taps(3, Some(&mut inert_table), &mut logits_inert)?;
    assert_eq!(
        inert_dispatches, baseline_dispatches,
        "inert tap table must record 0 extra dispatches"
    );
    assert_eq!(inert_table.tap_dispatch_count, 0);
    assert_eq!(logits_no_taps, logits_inert);

    // Installing 5 projection TapPoints adds exactly 4 stage tap dispatches (5 projection updates)
    let mut active_table = CalibrationTapTable::new_for_corpus(&[3]);
    active_table.install_tap(TapPoint::new(
        "model.layers.0.self_attn.q_proj.weight",
        "input_norm",
        model.hidden_size,
        TapKind::GptqHessian,
    ));
    active_table.install_tap(TapPoint::new(
        "model.layers.0.mlp.gate_proj.weight",
        "post_attn_norm",
        model.hidden_size,
        TapKind::GptqHessian,
    ));
    active_table.install_tap(TapPoint::new(
        "model.layers.0.mlp.up_proj.weight",
        "post_attn_norm",
        model.hidden_size,
        TapKind::AwqChannelAbsMean,
    ));
    let mut logits_active = vec![0.0_f32; model.vocab_size];
    let active_dispatches =
        model.forward_token_with_taps(3, Some(&mut active_table), &mut logits_active)?;
    assert_eq!(
        active_dispatches,
        baseline_dispatches + 3,
        "3 installed TapPoints must record exactly 3 tap accumulation dispatches"
    );
    assert_eq!(active_table.tap_dispatch_count, 3);
    assert_eq!(logits_no_taps, logits_active);
    Ok(())
}

#[test]
fn test_gptq4_and_awq4_load_through_bundle_view_and_dequant_row()
-> Result<(), Box<dyn std::error::Error>> {
    let out_features = 4;
    let in_features = 64;
    let group_size = 64;

    let mut weights = vec![0.0_f32; out_features * in_features];
    for (idx, w) in weights.iter_mut().enumerate() {
        let idx_f32 = f32::from(u16::try_from(idx).unwrap_or(1));
        *w = (idx_f32 * 0.137).sin() * 0.4;
    }

    let mut hessian = GptqHessianAccumulator::new(in_features);
    let mut awq_acc = AwqScaleAccumulator::new(in_features);
    for t in 0..8_usize {
        let mut x = vec![0.0_f32; in_features];
        for (j, val) in x.iter_mut().enumerate() {
            let salience = if j % 8 == 0 { 4.0 } else { 0.25 };
            let term = f32::from(u16::try_from(t * 31 + j * 17).unwrap_or(1));
            *val = (term * 0.09).cos() * salience;
        }
        hessian.accumulate_row(&x)?;
        awq_acc.accumulate_row(&x)?;
    }

    // 1. GPTQ4 with act_order = true
    let gptq = quantize_gptq4(
        &weights,
        out_features,
        in_features,
        group_size,
        true,
        &hessian,
        DEFAULT_GPTQ_DAMPING,
    )?;
    let (w_bytes, s_bytes, b_bytes, g_bytes) = gptq.to_bundle_parts_f16();
    let gptq_bundle = BundleView::new(
        vec![&w_bytes, &s_bytes, &b_bytes, &g_bytes],
        ExpertLayout::Stacked,
        QuantScheme::Gptq4 {
            group_size,
            act_order: true,
        },
    );
    let mut deq_gptq = vec![0.0_f32; in_features];
    for r in 0..out_features {
        flm_quant::dequant_row_with_scale_dtype(
            &gptq_bundle,
            flm_common::DType::F16,
            r,
            &mut deq_gptq,
        )?;
        assert!(deq_gptq.iter().all(|v| v.is_finite()));
    }

    // 2. AWQ4
    let awq = quantize_awq4(&weights, out_features, in_features, group_size, &awq_acc)?;
    let (awq_weights, awq_scales, awq_biases) = awq.to_bundle_parts_bf16();
    let awq_bundle = BundleView::new(
        vec![&awq_weights, &awq_scales, &awq_biases],
        ExpertLayout::Stacked,
        QuantScheme::Awq4 { group_size },
    );
    let mut deq_awq = vec![0.0_f32; in_features];
    for r in 0..out_features {
        flm_quant::dequant_row_with_scale_dtype(
            &awq_bundle,
            flm_common::DType::BF16,
            r,
            &mut deq_awq,
        )?;
        assert!(deq_awq.iter().all(|v| v.is_finite()));
    }
    Ok(())
}

#[test]
fn test_calibrated_gptq4_and_awq4_checkpoints_load_and_beat_rtn_kl()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let src_path = dir.path().join("tiny_src.safetensors");
    let rtn_path = dir.path().join("tiny_rtn.safetensors");
    let gptq_path = dir.path().join("tiny_gptq.safetensors");
    let awq_path = dir.path().join("tiny_awq.safetensors");

    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 64, 128, 0x74B3_2026)?;

    let calibration_corpus: Vec<u32> = (0..16).collect();

    // 1. Baseline RoundToNearest Affine4 quantization
    let mut policy = QuantizationPolicyTable::default_v1(
        PolicyWeightScheme::affine4_default(),
        GROUP_SIZE,
        Estimator::RoundToNearest,
    );
    for rule in &mut policy.rules {
        if rule.scheme != PolicyWeightScheme::Plain {
            rule.scheme = PolicyWeightScheme::affine4_default();
        }
    }
    let device_profile = DeviceProfile {
        memory: flm_common::policy::MemoryProfile {
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_budget_bytes: 16 * 1024 * 1024 * 1024,
            device_local_budget_bytes: 0,
            pressure: flm_common::policy::MemoryPressure::Normal,
            architecture: flm_common::policy::MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: flm_common::policy::StorageProfile::default(),
        compute: flm_common::policy::ComputeProfile::default(),
        limits: flm_common::policy::DeviceLimits::default(),
        thermal: flm_common::policy::ThermalProfile::default(),
    };
    let rtn_req = QuantizeJobRequest {
        src_path: src_path.clone(),
        dst_path: rtn_path.clone(),
        policy,
        tie_word_embeddings: false,
        row_block_rows: 64,
        plan_only: false,
        command_line: "flm quantize --scheme affine4 --estimator rtn".to_owned(),
        device_profile,
        available_scratch_disk_bytes: 2 * 1024 * 1024 * 1024,
    };
    quantize_checkpoint(&rtn_req)?;

    // 2. Calibrated GPTQ4 quantization (with act_order = true so .g_idx is emitted and loaded)
    let gptq_receipt = calibrate_and_quantize_tiny_checkpoint(
        &src_path,
        &gptq_path,
        PolicyWeightScheme::Gptq4 {
            group: GROUP_SIZE,
            act_order: true,
        },
        true,
        &calibration_corpus,
    )?;
    assert_eq!(gptq_receipt.calibration_tap_dispatches, 16 * 5);

    // Verify metadata contains calibration digest
    let gptq_st = SafeTensors::open(&gptq_path)?;
    assert_eq!(
        gptq_st
            .header()
            .metadata
            .get(META_CALIBRATION_DIGEST)
            .map(String::as_str),
        Some(gptq_receipt.calibration_digest.as_str())
    );

    // 3. Calibrated AWQ4 quantization
    let awq_receipt = calibrate_and_quantize_tiny_checkpoint(
        &src_path,
        &awq_path,
        PolicyWeightScheme::Awq4 { group: GROUP_SIZE },
        false,
        &calibration_corpus,
    )?;
    assert_eq!(awq_receipt.calibration_tap_dispatches, 16 * 5);

    // 4. Load all models through TinyCheckpointModel::load_from_safetensors
    let ref_model = TinyCheckpointModel::load_from_safetensors(&src_path)?;
    let rtn_model = TinyCheckpointModel::load_from_safetensors(&rtn_path)?;
    let gptq_model = TinyCheckpointModel::load_from_safetensors(&gptq_path)?;
    let awq_model = TinyCheckpointModel::load_from_safetensors(&awq_path)?;

    // 5. Evaluate KL divergence against reference on the calibration corpus
    let kl_rtn = evaluate_checkpoint_kl_divergence(&ref_model, &rtn_model, &calibration_corpus)?;
    let kl_gptq = evaluate_checkpoint_kl_divergence(&ref_model, &gptq_model, &calibration_corpus)?;
    let kl_awq = evaluate_checkpoint_kl_divergence(&ref_model, &awq_model, &calibration_corpus)?;

    assert!(
        kl_gptq <= kl_rtn,
        "expected GPTQ KL ({kl_gptq:.8}) <= RTN KL ({kl_rtn:.8})"
    );
    assert!(
        kl_awq <= kl_rtn,
        "expected AWQ KL ({kl_awq:.8}) <= RTN KL ({kl_rtn:.8})"
    );
    Ok(())
}

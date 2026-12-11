// verification-level: V5
//! Acceptance tests for `L74.D.3`: PEFT-Compatible Adapter I/O, Per-Adapter `alpha / r`,
//! `flm adapter convert`, and Merge (`docs/design/training_and_quant.md` §4.7).
#![cfg(test)]

use std::{collections::BTreeMap, path::Path};

use flm_common::{DType, Shape};
use flm_model::constants::LORA_SCALE;
use flm_quant::{
    Estimator, GROUP_SIZE, QuantizationPolicyTable, QuantizeJobRequest, TinyCheckpointModel,
    WeightScheme, quantize_checkpoint,
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_train::{
    AdapterLayoutKind, AdapterMergeRequest, AdapterScaleSource, DEFAULT_MERGE_MAX_KL,
    LoadedAdapterBundle, TinyAdapterModel, convert_legacy_adapter_to_peft,
    merge_adapter_into_quantized_checkpoint,
};
use tempfile::tempdir;

/// `(target, out_features, in_features, phase)`: `phase` is the per-target index used to
/// de-correlate the deterministic fixture values of the two adapters.
type LegacyLoraTarget<'a> = (&'a str, usize, usize, f32);

fn write_legacy_lora_fixture(path: &Path, rank: usize, hidden_size: usize, inter_size: usize) {
    let targets: [LegacyLoraTarget<'_>; 2] = [
        (
            "model.layers.0.self_attn.q_proj",
            hidden_size,
            hidden_size,
            0.0,
        ),
        ("model.layers.0.mlp.gate_proj", inter_size, hidden_size, 1.0),
    ];

    let mut declared = Vec::new();
    for (target, out_f, in_f, _phase) in &targets {
        declared.push(
            DeclaredTensor::new(
                format!("{target}.lora_A"),
                DType::F32,
                Shape::from([rank, *in_f]),
            )
            .expect("declare lora_A"),
        );
        declared.push(
            DeclaredTensor::new(
                format!("{target}.lora_B"),
                DType::F32,
                Shape::from([*out_f, rank]),
            )
            .expect("declare lora_B"),
        );
    }

    let mut writer = AtomicFileSafeTensorsWriter::create(path, declared, BTreeMap::new())
        .expect("create legacy lora writer");

    for (target, out_f, in_f, phase) in &targets {
        let a_vals: Vec<f32> = (0_u16..)
            .take(rank * *in_f)
            .map(|i| ((f32::from(i) + phase * 37.0) * 0.031).sin() * 0.08)
            .collect();
        let b_vals: Vec<f32> = (0_u16..)
            .take(*out_f * rank)
            .map(|i| ((f32::from(i) + phase * 53.0) * 0.029).cos() * 0.08)
            .collect();
        writer
            .write_tensor(&format!("{target}.lora_A"), bytemuck::cast_slice(&a_vals))
            .expect("write lora_A");
        writer
            .write_tensor(&format!("{target}.lora_B"), bytemuck::cast_slice(&b_vals))
            .expect("write lora_B");
    }
    writer.finish().expect("finish legacy lora safetensors");
}

#[test]
fn test_legacy_and_peft_layouts_load_and_produce_identical_outputs_via_adapter_convert() {
    let dir = tempdir().expect("create tempdir");
    let base_bf16_path = dir.path().join("base_bf16.safetensors");
    let legacy_lora_path = dir.path().join("lora_tiny.safetensors");
    let peft_dir = dir.path().join("peft_converted");

    let vocab_size = 32;
    let hidden_size = 64;
    let inter_size = 128;
    let rank = 8;

    TinyCheckpointModel::write_tiny_bf16_fixture(
        &base_bf16_path,
        vocab_size,
        hidden_size,
        inter_size,
        0x74D3_0001,
    )
    .expect("write tiny bf16 base");
    write_legacy_lora_fixture(&legacy_lora_path, rank, hidden_size, inter_size);

    // 1. Load legacy adapter (no adapter_config.json) -> reports LegacyCompileTimeDefault(LORA_SCALE = 2.0)
    let legacy_bundle =
        LoadedAdapterBundle::load(&legacy_lora_path).expect("load legacy adapter bundle");
    assert_eq!(legacy_bundle.layout, AdapterLayoutKind::LegacyFlm);
    assert!(legacy_bundle.scale_source.is_legacy_default());
    assert_eq!(
        legacy_bundle.scale_source,
        AdapterScaleSource::LegacyCompileTimeDefault {
            default_r: 16,
            default_alpha: 32.0,
            scale: LORA_SCALE,
        }
    );

    // 2. Convert legacy adapter to PEFT layout via `convert_legacy_adapter_to_peft` (`flm adapter convert`)
    let conv_receipt = convert_legacy_adapter_to_peft(
        &legacy_lora_path,
        &peft_dir,
        None,
        Some("base_digest_fixture_01".to_owned()),
    )
    .expect("convert legacy adapter to PEFT");
    assert_eq!(conv_receipt.converted_targets, 2);
    assert!(conv_receipt.weights_path.is_file());
    assert!(conv_receipt.config_path.is_file());

    // 3. Load converted PEFT adapter -> reports FromAdapterConfig { r: 8, lora_alpha: 16.0, scale: 2.0 }
    let peft_bundle = LoadedAdapterBundle::load(&peft_dir).expect("load PEFT adapter bundle");
    assert_eq!(peft_bundle.layout, AdapterLayoutKind::Peft);
    assert!(!peft_bundle.scale_source.is_legacy_default());
    assert_eq!(
        peft_bundle.scale_source,
        AdapterScaleSource::FromAdapterConfig {
            r: 8,
            lora_alpha: 16.0,
            scale: 2.0,
        }
    );

    // 4. Verify forward outputs are bitwise identical across legacy and PEFT layouts
    let base_model =
        TinyCheckpointModel::load_from_safetensors(&base_bf16_path).expect("load base model");
    let legacy_model = TinyAdapterModel {
        base: base_model.clone(),
        adapter: legacy_bundle,
    };
    let peft_model = TinyAdapterModel {
        base: base_model,
        adapter: peft_bundle,
    };

    let mut logits_legacy = vec![0.0_f32; vocab_size];
    let mut logits_peft = vec![0.0_f32; vocab_size];
    for token_id in [1_u32, 5, 11, 19, 27] {
        legacy_model
            .forward_token_logits(token_id, &mut logits_legacy)
            .expect("legacy forward");
        peft_model
            .forward_token_logits(token_id, &mut logits_peft)
            .expect("peft forward");
        for i in 0..vocab_size {
            assert_eq!(
                logits_legacy[i].to_bits(),
                logits_peft[i].to_bits(),
                "legacy and PEFT layouts must produce bitwise-identical logits at token={token_id}, vocab_idx={i}"
            );
        }
    }
}

#[test]
fn test_merge_parity_agrees_with_unmerged_adapter_within_eval_gate_tolerance_and_script_retired() {
    // Verify retired Python script scripts/convert_adapters_legacy.py is gone
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("resolve repo root");
    let legacy_script = repo_root.join("scripts/convert_adapters_legacy.py");
    assert!(
        !legacy_script.exists(),
        "scripts/convert_adapters_legacy.py must be retired and deleted"
    );

    let dir = tempdir().expect("create tempdir");
    let base_bf16_path = dir.path().join("base_bf16.safetensors");
    let base_q4_path = dir.path().join("base_q4.safetensors");
    let legacy_lora_path = dir.path().join("lora_tiny.safetensors");
    let peft_dir = dir.path().join("peft_custom_scale");
    let merged_q4_path = dir.path().join("merged_q4.safetensors");

    let vocab_size = 32;
    let hidden_size = 64;
    let inter_size = 128;
    let rank = 8;

    TinyCheckpointModel::write_tiny_bf16_fixture(
        &base_bf16_path,
        vocab_size,
        hidden_size,
        inter_size,
        0x74D3_0002,
    )
    .expect("write tiny bf16 base");

    let device_profile = flm_common::policy::DeviceProfile {
        memory: flm_common::policy::MemoryProfile {
            total_ram_bytes: 4 * 1024 * 1024 * 1024,
            available_budget_bytes: 4 * 1024 * 1024 * 1024,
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
    let policy = QuantizationPolicyTable::default_v1(
        WeightScheme::affine4_default(),
        GROUP_SIZE,
        Estimator::MseSearch,
    );
    quantize_checkpoint(&QuantizeJobRequest {
        src_path: base_bf16_path,
        dst_path: base_q4_path.clone(),
        policy: policy.clone(),
        tie_word_embeddings: true,
        row_block_rows: 64,
        plan_only: false,
        command_line: "quantize base_q4".to_owned(),
        device_profile,
        available_scratch_disk_bytes: 1024 * 1024 * 1024,
    })
    .expect("quantize base_q4");

    write_legacy_lora_fixture(&legacy_lora_path, rank, hidden_size, inter_size);

    // Convert with non-default alpha = 12.0 (r = 8 -> scale = 12.0 / 8.0 = 1.5 != LORA_SCALE 2.0)
    convert_legacy_adapter_to_peft(
        &legacy_lora_path,
        &peft_dir,
        Some(12.0),
        Some("base_q4_digest".to_owned()),
    )
    .expect("convert with custom alpha=12.0");

    let corpus: Vec<u32> = vec![1, 3, 5, 7, 2, 4, 6, 8, 9, 11, 13, 15, 10, 12, 14, 1];
    let merge_req = AdapterMergeRequest {
        base_checkpoint_path: base_q4_path,
        adapter_path: peft_dir,
        dst_checkpoint_path: merged_q4_path.clone(),
        policy,
        eval_corpus_tokens: corpus,
        max_allowed_kl: DEFAULT_MERGE_MAX_KL,
    };

    let merge_receipt = merge_adapter_into_quantized_checkpoint(&merge_req)
        .expect("merge adapter into quantized checkpoint");
    assert_eq!(merge_receipt.merged_projection_count, 2);
    assert!((merge_receipt.applied_scale - 1.5).abs() < 1e-6);

    let mean_kl = merge_receipt
        .eval_report
        .mean_kl
        .expect("mean_kl must be computed by merge gate");
    assert!(
        mean_kl <= DEFAULT_MERGE_MAX_KL,
        "merged quantized model mean_kl {mean_kl} must be <= DEFAULT_MERGE_MAX_KL {DEFAULT_MERGE_MAX_KL}"
    );
    assert!(merged_q4_path.is_file());
}

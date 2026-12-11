// verification-level: V5
//! Acceptance tests for Policy-Resolver Couplings in `flm quantize` (`L74.I.2`, `docs/design/training_and_quant.md` §3.4):
//! 1. **(a) Tied `lm_head`**: When `config.json` (`tie_word_embeddings: true`) ties `lm_head` to `embed_tokens`, mixed-scheme policies are refused at plan time with `QuantError::TiedEmbeddingSchemeMismatch` naming the tie (`model.embed_tokens.weight` and `lm_head.weight`).
//! 2. **(b) Prerouter staleness**: When a co-located `prerouter.safetensors` exists trained against an older base digest, `flm quantize` marks `flm.prerouter_stale = "true"` in the output metadata and the loader disables speculative prerouting.
//! 3. **(c) Destination capacity**: When destination free bytes are below the estimated 4096-aligned output file size (fourth plan term), `flm quantize` refuses at plan time with an exact `ByteShortfall` (`RefusalReason::ScratchDiskExceeded`) and leaves zero partial files behind.
#![cfg(test)]

use std::collections::BTreeMap;

use flm_cli::{QuantizeCliArgs, run_quantize_cmd};
use flm_common::{
    DType, Shape,
    policy::DeviceProfile,
    resource_plan::{Admission, DEFAULT_QUANTIZE_ROW_BLOCK, RefusalReason},
};
use flm_quant::{
    Estimator, GROUP_SIZE, META_PREROUTER_STALE, META_PREROUTER_STALE_REASON,
    META_PREROUTER_TRAINED_BASE_DIGEST, PolicyRule, PolicyWeightScheme, QuantError,
    QuantizationPolicyTable, QuantizeJobRequest, TensorClass, TinyCheckpointModel,
    inspect_prerouter_speculation_policy, plan_quantize_checkpoint, quantize_checkpoint,
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors};
use tempfile::tempdir;

#[test]
fn test_coupling_a_tied_lm_head_detected_from_config_json_and_refuses_mixed_scheme() {
    let dir = tempdir().expect("create tempdir");
    let src_path = dir.path().join("model.safetensors");
    let dst_path = dir.path().join("quantized.safetensors");

    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 64, 128, 0x7412_0001)
        .expect("write tiny bf16 fixture");

    // Write co-located config.json with tie_word_embeddings: true (even when CLI flag tie_word_embeddings is false!)
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["Qwen2ForCausalLM"],"tie_word_embeddings":true}"#,
    )
    .expect("write config.json");

    let mut mixed_policy = QuantizationPolicyTable::default_v1(
        PolicyWeightScheme::affine4_default(),
        GROUP_SIZE,
        Estimator::RoundToNearest,
    );
    mixed_policy.rules.insert(
        0,
        PolicyRule {
            name_pattern: "lm_head".to_owned(),
            tensor_class: TensorClass::LmHead,
            scheme: PolicyWeightScheme::affine4_default(),
            group_size: GROUP_SIZE,
            estimator: Estimator::RoundToNearest,
        },
    );
    let policy_path = dir.path().join("mixed_policy.json");
    std::fs::write(
        &policy_path,
        mixed_policy
            .to_json_pretty()
            .expect("serialize mixed policy"),
    )
    .expect("write mixed_policy.json");

    // Notice tie_word_embeddings is false on CLI args, proving the resolver detects tying from config.json!
    let args = QuantizeCliArgs {
        src: src_path,
        dst: Some(dst_path.clone()),
        scheme: Some("affine4".to_owned()),
        group: GROUP_SIZE,
        estimator: "rtn".to_owned(),
        policy: Some(policy_path),
        tie_word_embeddings: false,
        max_disk_bytes: None,
        plan_only: false,
        ..Default::default()
    };

    let err = run_quantize_cmd(&args).expect_err("mixed-scheme policy on tied lm_head must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("Tied lm_head")
            && msg.contains("lm_head.weight")
            && msg.contains("model.embed_tokens.weight"),
        "error must name both tied tensors ('lm_head.weight' and 'model.embed_tokens.weight'), got: {msg}"
    );
    assert!(
        !dst_path.exists(),
        "no output file may be written when tied lm_head policy check fails"
    );
}

#[test]
fn test_coupling_b_stale_prerouter_marks_output_metadata_and_disables_speculation() {
    let dir = tempdir().expect("create tempdir");
    let src_path = dir.path().join("model.safetensors");
    let dst_path = dir.path().join("model_quantized.safetensors");
    let prerouter_path = dir.path().join("prerouter_tiny.safetensors");

    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 64, 128, 0x7412_0002)
        .expect("write tiny bf16 fixture");

    // Write a co-located prerouter_tiny.safetensors trained against an older base digest
    let old_digest = "deadbeef00112233445566778899aabbccddeeff00112233445566778899aabb";
    let mut pre_meta = BTreeMap::new();
    pre_meta.insert("base_digest_sha256".to_owned(), old_digest.to_owned());
    pre_meta.insert("feature_topk".to_owned(), "executed".to_owned());
    let decl = DeclaredTensor::new(
        "layers.0.linear_init.weight".to_owned(),
        DType::F32,
        Shape::from([4, 64]),
    )
    .expect("declare dummy prerouter tensor");
    let mut pre_writer = AtomicFileSafeTensorsWriter::create(&prerouter_path, vec![decl], pre_meta)
        .expect("create prerouter writer");
    pre_writer
        .write_tensor("layers.0.linear_init.weight", &[0_u8; 4 * 64 * 4])
        .expect("write dummy prerouter payload");
    pre_writer.finish().expect("finish prerouter safetensors");

    let args = QuantizeCliArgs {
        src: src_path,
        dst: Some(dst_path.clone()),
        scheme: Some("affine4".to_owned()),
        group: GROUP_SIZE,
        estimator: "rtn".to_owned(),
        policy: None,
        tie_word_embeddings: true,
        max_disk_bytes: None,
        plan_only: false,
        ..Default::default()
    };

    let receipt = run_quantize_cmd(&args).expect("quantize checkpoint with co-located prerouter");
    assert!(receipt.verified_4096_aligned);

    // Inspect output safetensors metadata directly
    let out_st = SafeTensors::open(&dst_path).expect("open quantized output");
    let out_meta = out_st.metadata();
    assert_eq!(
        out_meta.get(META_PREROUTER_STALE).map(String::as_str),
        Some("true"),
        "output checkpoint metadata must mark flm.prerouter_stale = 'true'"
    );
    assert_eq!(
        out_meta
            .get(META_PREROUTER_TRAINED_BASE_DIGEST)
            .map(String::as_str),
        Some(old_digest),
        "output checkpoint metadata must record the old base digest the prerouter was trained against"
    );
    assert!(
        out_meta
            .get(META_PREROUTER_STALE_REASON)
            .is_some_and(|r| r.contains(old_digest) && r.contains("flm train-head")),
        "output checkpoint metadata must explain why prerouter is stale"
    );

    // Verify loader disables speculation when loading the quantized checkpoint
    let loaded_model =
        TinyCheckpointModel::load_from_safetensors(&dst_path).expect("load quantized model");
    assert!(
        !loaded_model.is_prerouter_speculation_enabled(),
        "loader must disable speculative prerouting when prerouter is marked stale"
    );
    assert!(loaded_model.prerouter_policy.is_stale);

    let policy_check =
        inspect_prerouter_speculation_policy(&dst_path).expect("inspect prerouter policy");
    assert!(!policy_check.speculation_enabled);
    assert!(policy_check.is_stale);
}

#[test]
fn test_coupling_c_insufficient_destination_capacity_refused_at_plan_time_with_zero_partial_files()
{
    let dir = tempdir().expect("create tempdir");
    let src_path = dir.path().join("model.safetensors");
    let dst_dir = dir.path().join("dst_subdir");
    std::fs::create_dir_all(&dst_dir).expect("create dst_subdir");
    let dst_path = dst_dir.join("quantized_out.safetensors");

    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 64, 128, 0x7412_0003)
        .expect("write tiny bf16 fixture");

    // Set destination free space cap to 8 KiB (well below the 21-tensor 4096-aligned output requirement >= 88 KiB)
    let tiny_disk_cap_bytes = 8 * 1024_u64;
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
    let req = QuantizeJobRequest {
        src_path,
        dst_path,
        policy: QuantizationPolicyTable::default(),
        tie_word_embeddings: true,
        row_block_rows: DEFAULT_QUANTIZE_ROW_BLOCK,
        plan_only: false,
        command_line: "flm quantize --max-disk-bytes 8192".to_owned(),
        device_profile,
        available_scratch_disk_bytes: tiny_disk_cap_bytes,
    };

    // 1. Verify plan_quantize_checkpoint returns Admission::Refused with exact ByteShortfall and 0 payload bytes touched
    let plan_outcome = plan_quantize_checkpoint(&req).expect("plan_quantize_checkpoint");
    assert_eq!(plan_outcome.tensor_payload_bytes_read, 0);
    match plan_outcome.admission {
        Admission::Refused {
            plan,
            shortfall,
            reason,
            ..
        } => {
            assert_eq!(reason, RefusalReason::ScratchDiskExceeded);
            assert!(
                shortfall.scratch_disk_shortfall_bytes > 0,
                "scratch_disk_shortfall_bytes must be positive"
            );
            assert_eq!(
                shortfall.scratch_disk_shortfall_bytes,
                plan.scratch_disk_bytes - tiny_disk_cap_bytes
            );
        }
        Admission::Admitted(p) => {
            panic!("expected Admission::Refused when disk cap is 8 KiB, got Admitted({p:?})");
        }
    }

    // 2. Verify quantize_checkpoint refuses with QuantError::AdmissionRefused carrying the exact ByteShortfall
    let err = quantize_checkpoint(&req)
        .expect_err("quantize_checkpoint must refuse when disk space is insufficient");
    match err {
        QuantError::AdmissionRefused {
            reason,
            shortfall,
            required_disk_bytes,
            available_disk_bytes,
            scratch_disk_shortfall_bytes,
        } => {
            assert_eq!(reason, RefusalReason::ScratchDiskExceeded);
            assert_eq!(available_disk_bytes, tiny_disk_cap_bytes);
            assert_eq!(
                scratch_disk_shortfall_bytes,
                required_disk_bytes - available_disk_bytes
            );
            assert_eq!(
                shortfall.scratch_disk_shortfall_bytes,
                scratch_disk_shortfall_bytes
            );
        }
        other => panic!("expected QuantError::AdmissionRefused, got {other:?}"),
    }

    // 3. Assert ZERO files (neither final output nor any .part staging file) exist in dst_dir
    let remaining_entries: Vec<_> = std::fs::read_dir(&dst_dir).expect("read dst_dir").collect();
    assert!(
        remaining_entries.is_empty(),
        "destination directory must have 0 partial files left behind, found: {remaining_entries:?}"
    );
}

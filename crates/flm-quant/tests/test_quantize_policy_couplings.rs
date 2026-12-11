// verification-level: V5
//! Acceptance tests for Policy-Resolver Couplings in `flm quantize` (`L74.I.2`, `docs/design/training_and_quant.md` §3.4).
//!
//! 1. **(a) Tied `lm_head`**: When `config.json` (`tie_word_embeddings: true`) ties `lm_head` to `embed_tokens`, mixed-scheme policies are refused at plan time with `QuantError::TiedEmbeddingSchemeMismatch` naming the tie (`model.embed_tokens.weight` and `lm_head.weight`).
//! 2. **(b) Prerouter staleness**: When a co-located `prerouter.safetensors` exists trained against an older base digest, `flm quantize` marks `flm.prerouter_stale = "true"` in the output metadata and the loader disables speculative prerouting.
//! 3. **(c) Destination capacity**: When destination free bytes are below the estimated 4096-aligned output file size (fourth plan term), `flm quantize` refuses at plan time with an exact `ByteShortfall` (`RefusalReason::ScratchDiskExceeded`) and leaves zero partial files behind.
#![cfg(test)]

use std::collections::BTreeMap;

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

fn test_device_profile() -> DeviceProfile {
    DeviceProfile {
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
    }
}

#[test]
fn test_coupling_a_tied_lm_head_detected_from_config_json_and_refuses_mixed_scheme()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempdir()?;
    let src_path = dir.path().join("model.safetensors");
    let dst_path = dir.path().join("quantized.safetensors");

    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 64, 128, 0x7412_0001)?;

    // Write co-located config.json with tie_word_embeddings: true (while tie_word_embeddings is false on request!)
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["Qwen2ForCausalLM"],"tie_word_embeddings":true}"#,
    )?;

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

    let req = QuantizeJobRequest {
        src_path,
        dst_path: dst_path.clone(),
        policy: mixed_policy,
        tie_word_embeddings: false,
        row_block_rows: DEFAULT_QUANTIZE_ROW_BLOCK,
        plan_only: false,
        command_line: "flm quantize".to_owned(),
        device_profile: test_device_profile(),
        available_scratch_disk_bytes: 64 * 1024 * 1024 * 1024,
    };

    let Err(err) = quantize_checkpoint(&req) else {
        panic!("mixed-scheme policy on tied lm_head must fail");
    };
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
    Ok(())
}

#[test]
fn test_coupling_b_stale_prerouter_marks_output_metadata_and_disables_speculation()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempdir()?;
    let src_path = dir.path().join("model.safetensors");
    let dst_path = dir.path().join("model_quantized.safetensors");
    let prerouter_path = dir.path().join("prerouter_tiny.safetensors");

    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 64, 128, 0x7412_0002)?;

    let old_digest = "deadbeef00112233445566778899aabbccddeeff00112233445566778899aabb";
    let mut pre_meta = BTreeMap::new();
    pre_meta.insert("base_digest_sha256".to_owned(), old_digest.to_owned());
    pre_meta.insert("feature_topk".to_owned(), "executed".to_owned());
    let decl = DeclaredTensor::new(
        "layers.0.linear_init.weight".to_owned(),
        DType::F32,
        Shape::from([4, 64]),
    )?;
    let mut pre_writer =
        AtomicFileSafeTensorsWriter::create(&prerouter_path, vec![decl], pre_meta)?;
    pre_writer.write_tensor("layers.0.linear_init.weight", &[0_u8; 4 * 64 * 4])?;
    pre_writer.finish()?;

    let req = QuantizeJobRequest {
        src_path,
        dst_path: dst_path.clone(),
        policy: QuantizationPolicyTable::default(),
        tie_word_embeddings: true,
        row_block_rows: DEFAULT_QUANTIZE_ROW_BLOCK,
        plan_only: false,
        command_line: "flm quantize".to_owned(),
        device_profile: test_device_profile(),
        available_scratch_disk_bytes: 64 * 1024 * 1024 * 1024,
    };

    let receipt = quantize_checkpoint(&req)?;
    assert!(receipt.verified_4096_aligned);

    let out_st = SafeTensors::open(&dst_path)?;
    let out_meta = out_st.metadata();
    assert_eq!(
        out_meta.get(META_PREROUTER_STALE).map(String::as_str),
        Some("true")
    );
    assert_eq!(
        out_meta
            .get(META_PREROUTER_TRAINED_BASE_DIGEST)
            .map(String::as_str),
        Some(old_digest)
    );
    assert!(
        out_meta
            .get(META_PREROUTER_STALE_REASON)
            .is_some_and(|r| r.contains(old_digest) && r.contains("flm train-head"))
    );

    let loaded_model = TinyCheckpointModel::load_from_safetensors(&dst_path)?;
    assert!(!loaded_model.is_prerouter_speculation_enabled());
    assert!(loaded_model.prerouter_policy.is_stale);

    let policy_check = inspect_prerouter_speculation_policy(&dst_path)?;
    assert!(!policy_check.speculation_enabled);
    assert!(policy_check.is_stale);
    Ok(())
}

#[test]
fn test_coupling_c_insufficient_destination_capacity_refused_at_plan_time_with_zero_partial_files()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempdir()?;
    let src_path = dir.path().join("model.safetensors");
    let dst_dir = dir.path().join("dst_subdir");
    std::fs::create_dir_all(&dst_dir)?;
    let dst_path = dst_dir.join("quantized_out.safetensors");

    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 64, 128, 0x7412_0003)?;

    let tiny_disk_cap_bytes = 8 * 1024_u64;
    let req = QuantizeJobRequest {
        src_path,
        dst_path,
        policy: QuantizationPolicyTable::default(),
        tie_word_embeddings: true,
        row_block_rows: DEFAULT_QUANTIZE_ROW_BLOCK,
        plan_only: false,
        command_line: "flm quantize --max-disk-bytes 8192".to_owned(),
        device_profile: test_device_profile(),
        available_scratch_disk_bytes: tiny_disk_cap_bytes,
    };

    let plan_outcome = plan_quantize_checkpoint(&req)?;
    assert_eq!(plan_outcome.tensor_payload_bytes_read, 0);
    match plan_outcome.admission {
        Admission::Refused {
            plan,
            shortfall,
            reason,
            ..
        } => {
            assert_eq!(reason, RefusalReason::ScratchDiskExceeded);
            assert!(shortfall.scratch_disk_shortfall_bytes > 0);
            assert_eq!(
                shortfall.scratch_disk_shortfall_bytes,
                plan.scratch_disk_bytes - tiny_disk_cap_bytes
            );
        }
        Admission::Admitted(p) => {
            panic!("expected Admission::Refused when disk cap is 8 KiB, got Admitted({p:?})");
        }
    }

    let Err(err) = quantize_checkpoint(&req) else {
        panic!("quantize_checkpoint must refuse when disk space is insufficient");
    };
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

    let remaining_entries: Vec<_> = std::fs::read_dir(&dst_dir)?.collect();
    assert!(
        remaining_entries.is_empty(),
        "destination directory must have 0 partial files left behind, found: {remaining_entries:?}"
    );
    Ok(())
}

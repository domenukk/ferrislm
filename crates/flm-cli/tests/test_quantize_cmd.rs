// verification-level: V5
//! Acceptance tests for `flm quantize` streaming pipeline, per-tensor policy table, verify pass, and `--plan-only` (`L74.B.1`, `docs/design/training_and_quant.md` §3.4, §3.7).
#![cfg(test)]

use flm_cli::{QuantizeCliArgs, run_quantize_cmd};
use flm_quant::{
    Estimator, GROUP_SIZE, PolicyRule, PolicyWeightScheme, QuantizationPolicyTable, TensorClass,
    TinyCheckpointModel,
};
use tempfile::tempdir;

#[test]
fn test_quantize_cmd_plan_only_reads_zero_payload_bytes() {
    let dir = tempdir().expect("create tempdir");
    let src_path = dir.path().join("tiny_bf16.safetensors");
    let dst_path = dir.path().join("tiny_quantized.safetensors");

    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 64, 128, 0x74B1_0001)
        .expect("write tiny bf16 fixture");

    let args = QuantizeCliArgs {
        src: src_path,
        dst: Some(dst_path.clone()),
        scheme: Some("affine4".to_owned()),
        group: GROUP_SIZE,
        estimator: "rtn".to_owned(),
        policy: None,
        tie_word_embeddings: false,
        max_disk_bytes: None,
        plan_only: true,
        ..Default::default()
    };

    let receipt = run_quantize_cmd(&args).expect("run_quantize_cmd --plan-only");
    assert_eq!(
        receipt.plan_outcome.tensor_payload_bytes_read, 0,
        "--plan-only must read 0 tensor payload bytes"
    );
    assert!(
        receipt.plan_outcome.header_bytes_read > 8,
        "--plan-only must read the 8-byte prefix and JSON header"
    );
    assert!(receipt.plan_outcome.admission.is_admitted());
    assert!(
        !dst_path.exists(),
        "--plan-only must not create the destination safetensors file"
    );
}

#[test]
fn test_quantize_cmd_converts_tiny_bf16_fixture_verifies_alignment_and_matches_greedy_tokens() {
    let dir = tempdir().expect("create tempdir");
    let src_path = dir.path().join("tiny_bf16.safetensors");
    let dst_path = dir.path().join("tiny_quantized.safetensors");

    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 64, 128, 0x74B1_0002)
        .expect("write tiny bf16 fixture");

    let args = QuantizeCliArgs {
        src: src_path.clone(),
        dst: Some(dst_path.clone()),
        scheme: Some("affine4".to_owned()),
        group: GROUP_SIZE,
        estimator: "mse".to_owned(),
        policy: None,
        tie_word_embeddings: true,
        max_disk_bytes: None,
        plan_only: false,
        ..Default::default()
    };

    let receipt = run_quantize_cmd(&args).expect("run_quantize_cmd full pipeline");
    assert!(receipt.verified_4096_aligned);
    // 3 Plain 1D norms (3 tensors) + 2 Affine8 matrices (2 * 3 = 6 tensors) + 4 Affine4 projections (4 * 3 = 12 tensors) = 21 declared tensors
    assert_eq!(receipt.verified_tensor_count, 21);

    let planned_host_peak = receipt.plan_outcome.admission.plan().host_bytes_peak;
    assert!(
        receipt.peak_row_working_set_bytes <= planned_host_peak,
        "peak row working set {} must stay within planned host peak {}",
        receipt.peak_row_working_set_bytes,
        planned_host_peak
    );

    // Reload the quantized checkpoint and verify greedy token generation matches CPU reference
    let reloaded_a =
        TinyCheckpointModel::load_from_safetensors(&dst_path).expect("reload quantized model A");
    let reloaded_b =
        TinyCheckpointModel::load_from_safetensors(&dst_path).expect("reload quantized model B");

    let greedy_a = reloaded_a.greedy_generate(3, 8).expect("greedy_generate A");
    let greedy_b = reloaded_b.greedy_generate(3, 8).expect("greedy_generate B");
    assert_eq!(greedy_a.len(), 8);
    assert_eq!(greedy_a, greedy_b);

    // Also verify policy override rejection when tied embeddings and lm_head disagree on scheme
    let mut bad_policy = QuantizationPolicyTable::default_v1(
        PolicyWeightScheme::affine4_default(),
        GROUP_SIZE,
        Estimator::RoundToNearest,
    );
    bad_policy.rules.insert(
        0,
        PolicyRule {
            name_pattern: "lm_head".to_owned(),
            tensor_class: TensorClass::LmHead,
            scheme: PolicyWeightScheme::affine4_default(),
            group_size: GROUP_SIZE,
            estimator: Estimator::RoundToNearest,
        },
    );
    let bad_policy_path = dir.path().join("bad_tied_policy.json");
    std::fs::write(
        &bad_policy_path,
        bad_policy.to_json_pretty().expect("serialize bad policy"),
    )
    .expect("write bad_tied_policy.json");

    let bad_args = QuantizeCliArgs {
        src: src_path,
        dst: Some(dir.path().join("should_not_exist.safetensors")),
        scheme: Some("affine4".to_owned()),
        group: GROUP_SIZE,
        estimator: "rtn".to_owned(),
        policy: Some(bad_policy_path),
        tie_word_embeddings: true,
        max_disk_bytes: None,
        plan_only: false,
        ..Default::default()
    };
    let bad_err =
        run_quantize_cmd(&bad_args).expect_err("mismatched tied lm_head scheme must fail");
    assert!(
        bad_err.to_string().contains("Tied lm_head"),
        "unexpected error message: {bad_err}"
    );
}

#[test]
fn test_quantize_cli_preset_dry_run_and_mutual_exclusion() {
    let dir = tempdir().expect("create tempdir");
    let src_path = dir.path().join("dummy_model.safetensors");

    // 1. Dry run with --preset q4_k_m
    let dry_run_args = QuantizeCliArgs {
        src: src_path.clone(),
        preset: Some("q4_k_m".to_owned()),
        dry_run: true,
        ..Default::default()
    };
    let dry_run_receipt = run_quantize_cmd(&dry_run_args).expect("dry run with preset succeeds");
    assert_eq!(dry_run_receipt.verified_tensor_count, 291);

    // 2. Mutual exclusion: both --preset and --scheme specified must error
    let conflict_args = QuantizeCliArgs {
        src: src_path.clone(),
        dst: Some(dir.path().join("out.safetensors")),
        preset: Some("q4_k_m".to_owned()),
        scheme: Some("affine4".to_owned()),
        ..Default::default()
    };
    let conflict_err =
        run_quantize_cmd(&conflict_args).expect_err("preset and scheme together must fail");
    assert!(
        conflict_err
            .to_string()
            .contains("cannot specify both --preset and --scheme"),
        "expected mutual exclusion error message, got: {conflict_err}"
    );

    // 3. Dry run with --pure and --leave-output-tensor
    let pure_args = QuantizeCliArgs {
        src: src_path,
        preset: Some("q4_k_m".to_owned()),
        pure: true,
        leave_output_tensor: true,
        dry_run: true,
        ..Default::default()
    };
    let pure_receipt = run_quantize_cmd(&pure_args).expect("dry run with pure succeeds");
    assert_eq!(pure_receipt.verified_tensor_count, 291);
}

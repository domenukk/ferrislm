// verification-level: V5
//! Integration tests for `L139.B.1`:
//! 1. `flm inspect` and `flm verify` on a model directory containing `config.json` without
//!    `.safetensors` weights fail loudly with [`flm_common::Error::Model`] by default, and succeed
//!    when synthetic zero weights are explicitly requested (`run_inspect_with_synthetic_zeros` /
//!    `run_verify_with_synthetic_zeros`).
//! 2. `run_pretrain_cmd` without `--corpus` (or with an empty corpus file) fails loudly with
//!    [`flm_common::Error::Config`], and with a real `--corpus` file runs and writes updated weights.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::error::Error;

use flm_cli::{
    backend::BackendKind,
    cmd::{
        InspectArgs, PretrainCliArgs, ReferenceSource, inspect::run_inspect_with_synthetic_zeros,
        run_inspect, run_pretrain_cmd, run_verify, verify::run_verify_with_synthetic_zeros,
    },
};
use flm_testkit::tiny::TinyBailingSpec;

type TestResult = Result<(), Box<dyn Error>>;

#[test]
fn test_inspect_and_verify_fail_with_error_model_when_weights_missing_and_succeed_when_opted_in()
-> TestResult {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_l139_weightless_dir_")
        .tempdir()?;
    let spec = TinyBailingSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: 256,
        ..Default::default()
    };
    let config_path = temp_dir.path().join("config.json");
    std::fs::write(&config_path, spec.config_json_string())?;
    assert!(
        !flm_safetensors::SafeTensors::has_weights_in_dir(temp_dir.path()),
        "weightless directory must not contain .safetensors files"
    );

    let inspect_args = InspectArgs {
        model_dir: temp_dir.path(),
        arch_override: None,
        explain_arch: false,
        plan: false,
        trace: false,
        backend: BackendKind::Cpu,
    };

    // Default `run_inspect` must fail with `flm_common::Error::Config` when weights are missing
    let inspect_err = match run_inspect(&inspect_args) {
        Ok(()) => return Err("expected run_inspect on weightless dir to fail".into()),
        Err(err) => err,
    };
    match &inspect_err {
        flm_common::Error::Config(msg) => {
            assert!(
                msg.contains("model weights"),
                "expected missing model weights message, got: {msg}"
            );
        }
        other => {
            return Err(format!(
                "expected Error::Config from run_inspect on weightless dir, got: {other:?}"
            )
            .into());
        }
    }

    // Explicit synthetic-zeros opt-in must succeed
    run_inspect_with_synthetic_zeros(&inspect_args, true)?;

    // Default `run_verify` must fail with `flm_common::Error::Config` when weights are missing
    let verify_err = match run_verify(
        temp_dir.path(),
        None,
        None,
        ReferenceSource::Mlx,
        BackendKind::Cpu,
    ) {
        Ok(()) => return Err("expected run_verify on weightless dir to fail".into()),
        Err(err) => err,
    };
    match &verify_err {
        flm_common::Error::Config(msg) => {
            assert!(
                msg.contains("model weights"),
                "expected missing model weights message, got: {msg}"
            );
        }
        other => {
            return Err(format!(
                "expected Error::Config from run_verify on weightless dir, got: {other:?}"
            )
            .into());
        }
    }

    // Explicit synthetic-zeros opt-in must succeed
    run_verify_with_synthetic_zeros(
        temp_dir.path(),
        None,
        None,
        ReferenceSource::Mlx,
        BackendKind::Cpu,
        true,
    )?;

    Ok(())
}

#[test]
fn test_pretrain_cmd_requires_non_empty_corpus_and_updates_weights() -> TestResult {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_l139_pretrain_corpus_")
        .tempdir()?;
    let out_missing_dir = temp_dir.path().join("out_missing");

    // 1. Missing `--corpus` (`None`) must fail with `flm_common::Error::Config`
    let args_missing = PretrainCliArgs {
        arch: "nano-15m".to_owned(),
        corpus: None,
        seq_len: 16,
        stride: Some(8),
        vocab_size: 128,
        hidden_size: 64,
        steps: 4,
        lr: 0.08,
        seed: 42,
        out: out_missing_dir,
        plan_only: false,
    };
    let missing_err = match run_pretrain_cmd(&args_missing) {
        Ok(receipt) => {
            return Err(format!(
                "expected run_pretrain_cmd without --corpus to fail, got receipt: {receipt:?}"
            )
            .into());
        }
        Err(err) => err,
    };
    assert!(
        matches!(missing_err, flm_common::Error::Config(_)),
        "expected Error::Config when --corpus is None, got: {missing_err:?}"
    );

    // 2. Empty `--corpus` file must also fail with `flm_common::Error::Config`
    let empty_corpus_path = temp_dir.path().join("empty_corpus.txt");
    std::fs::write(&empty_corpus_path, "")?;
    let mut args_empty = args_missing;
    args_empty.corpus = Some(empty_corpus_path);
    let empty_err = match run_pretrain_cmd(&args_empty) {
        Ok(receipt) => {
            return Err(format!(
                "expected run_pretrain_cmd with empty --corpus to fail, got receipt: {receipt:?}"
            )
            .into());
        }
        Err(err) => err,
    };
    assert!(
        matches!(empty_err, flm_common::Error::Config(_)),
        "expected Error::Config when --corpus file is empty, got: {empty_err:?}"
    );

    // 3. Real `--corpus` file runs pretraining, decreases loss, and writes updated weights
    let real_corpus_path = temp_dir.path().join("corpus.txt");
    let mut corpus_text = String::new();
    for _ in 0..8 {
        corpus_text.push_str(
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi ",
        );
    }
    std::fs::write(&real_corpus_path, &corpus_text)?;

    let out_trained_dir = temp_dir.path().join("out_trained");
    let args_real = PretrainCliArgs {
        arch: "nano-15m".to_owned(),
        corpus: Some(real_corpus_path),
        seq_len: 16,
        stride: Some(8),
        vocab_size: 128,
        hidden_size: 64,
        steps: 6,
        lr: 0.1,
        seed: 42,
        out: out_trained_dir,
        plan_only: false,
    };
    let receipt = run_pretrain_cmd(&args_real)?;
    assert!(
        receipt.final_loss < receipt.initial_loss,
        "expected pretraining on real corpus to reduce loss ({} -> {})",
        receipt.initial_loss,
        receipt.final_loss
    );
    let st_path = &receipt.model_safetensors_path;
    assert!(
        st_path.exists(),
        "expected trained safetensors checkpoint at {}",
        st_path.display()
    );
    let st_meta = std::fs::metadata(st_path)?;
    assert!(
        st_meta.len() > 0,
        "expected non-empty trained safetensors file"
    );

    Ok(())
}

#[test]
fn test_cli_json_inspect_plan_verify_and_repack() -> TestResult {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_cli_json_inspect_verify_repack_")
        .tempdir()?;
    let spec = TinyBailingSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: 256,
        ..Default::default()
    };
    std::fs::write(
        temp_dir.path().join("config.json"),
        spec.config_json_string(),
    )?;

    let flm_bin = env!("CARGO_BIN_EXE_flm");
    let model_dir_str = temp_dir.path().to_str().ok_or("non-utf8 temp dir path")?;

    // 1. `flm --json inspect --plan --allow-synthetic-zeros` emits `execution_policy`
    let inspect_out = std::process::Command::new(flm_bin)
        .args([
            "--json",
            "inspect",
            model_dir_str,
            "--plan",
            "--allow-synthetic-zeros",
        ])
        .output()?;
    assert!(
        inspect_out.status.success(),
        "inspect --json --plan failed: {}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );
    let inspect_json: serde_json::Value = serde_json::from_slice(&inspect_out.stdout)?;
    assert_eq!(inspect_json["plan"], serde_json::Value::Bool(true));
    assert!(
        inspect_json["execution_policy"]["usable_pool_bytes"]
            .as_u64()
            .is_some(),
        "expected execution_policy.usable_pool_bytes in inspect --json --plan output: {inspect_json}"
    );
    assert!(
        inspect_json["execution_policy"]["planned_io_threads"]
            .as_u64()
            .is_some(),
        "expected execution_policy.planned_io_threads in inspect --json --plan output: {inspect_json}"
    );

    // 2. `flm --json verify --allow-synthetic-zeros` emits structured JSON report
    let verify_out = std::process::Command::new(flm_bin)
        .args([
            "--json",
            "verify",
            model_dir_str,
            "--allow-synthetic-zeros",
            "--backend",
            "cpu",
        ])
        .output()?;
    assert!(
        verify_out.status.success(),
        "verify --json failed: {}",
        String::from_utf8_lossy(&verify_out.stderr)
    );
    let verify_json: serde_json::Value = serde_json::from_slice(&verify_out.stdout)?;
    assert_eq!(verify_json["passed"], serde_json::Value::Bool(true));
    assert_eq!(verify_json["num_layers"], serde_json::json!(2));
    assert_eq!(
        verify_json["layers"].as_array().map(Vec::len),
        Some(2),
        "expected 2 layer entries in verify --json output: {verify_json}"
    );

    // 3. `flm --json repack` emits structured JSON summary
    let repack_out = std::process::Command::new(flm_bin)
        .args(["--json", "repack", model_dir_str])
        .output()?;
    assert!(
        repack_out.status.success(),
        "repack --json failed: {}",
        String::from_utf8_lossy(&repack_out.stderr)
    );
    let repack_json: serde_json::Value = serde_json::from_slice(&repack_out.stdout)?;
    assert_eq!(repack_json["mode"], serde_json::json!("align_4096"));
    assert_eq!(repack_json["repacked_count"], serde_json::json!(0));

    Ok(())
}

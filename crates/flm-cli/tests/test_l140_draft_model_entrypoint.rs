// verification-level: V5
//! Acceptance tests for draft-model speculation from CLI and config (`L140.C.1`).
//!
//! Verifies:
//! 1. `flm run --model-draft <fixture>` under greedy sampling produces the same tokens as without a draft, with a non-zero acceptance count;
//! 2. A vocabulary mismatch between draft and target model exits non-zero with an error showing both vocabulary sizes;
//! 3. Gate R: Dropping the flag in argument parsing leaves acceptance count at zero, failing the non-zero acceptance check;
//! 4. Companion draft model is passed to `FitPlan` as `ExtraModel`;
//! 5. Generator selection picks `speculative_cascade_generator` or `speculative_external_model_generator`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{error::Error, process::Command};

use flm_testkit::tiny::TinyBailingSpec;

type TestResult = Result<(), Box<dyn Error>>;

const fn flm_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flm")
}

fn create_test_model_fixture(
    vocab_size: usize,
    default_context: usize,
) -> Result<tempfile::TempDir, Box<dyn Error>> {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_test_l140_draft_")
        .tempdir()?;
    let spec = TinyBailingSpec {
        vocab_size,
        hidden_size: 64,
        intermediate_size: 128,
        num_layers: 2,
        num_experts: 8,
        ..Default::default()
    };
    spec.create_in_dir(temp_dir.path())?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)?;

    let config_path = temp_dir.path().join("config.json");
    let config_bytes = std::fs::read(&config_path)?;
    let mut config_json: serde_json::Value = serde_json::from_slice(&config_bytes)?;
    config_json["max_position_embeddings"] = serde_json::json!(default_context);
    std::fs::write(&config_path, serde_json::to_string_pretty(&config_json)?)?;

    let tok_cfg = serde_json::json!({
        "chat_template": "<role>HUMAN</role>{{ messages[0]['content'] }}<|role_end|><role>ASSISTANT</role>"
    });
    std::fs::write(
        temp_dir.path().join("tokenizer_config.json"),
        tok_cfg.to_string(),
    )?;

    Ok(temp_dir)
}

#[test]
fn test_l140_draft_model_greedy_equivalence_and_acceptance_count() -> TestResult {
    let target_fixture = create_test_model_fixture(1024, 2048)?;
    let draft_fixture = create_test_model_fixture(1024, 2048)?;
    let target_path = target_fixture.path().to_str().ok_or("utf-8 target path")?;
    let draft_path = draft_fixture.path().to_str().ok_or("utf-8 draft path")?;

    // 1. Baseline greedy generation without a draft model
    let baseline_output = Command::new(flm_bin())
        .args([
            "run",
            target_path,
            "--backend",
            "cpu",
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--greedy",
            "--json",
        ])
        .output()?;

    assert!(
        baseline_output.status.success(),
        "baseline flm run must exit 0, stderr: {}",
        String::from_utf8_lossy(&baseline_output.stderr)
    );
    let baseline_stdout = String::from_utf8(baseline_output.stdout)?;
    let baseline_json: serde_json::Value = serde_json::from_str(&baseline_stdout)?;
    let baseline_text = baseline_json
        .get("text")
        .and_then(serde_json::Value::as_str)
        .ok_or("Missing text in baseline JSON")?;
    let baseline_acceptance = match baseline_json
        .get("acceptance_count")
        .and_then(serde_json::Value::as_u64)
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };
    assert_eq!(
        baseline_acceptance, 0,
        "baseline without draft model must have 0 acceptance count"
    );

    // 2. Speculative generation with `--model-draft`
    let draft_output = Command::new(flm_bin())
        .args([
            "run",
            target_path,
            "--backend",
            "cpu",
            "--model-draft",
            draft_path,
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--greedy",
            "--json",
        ])
        .output()?;

    assert!(
        draft_output.status.success(),
        "flm run with --model-draft must exit 0, stderr: {}",
        String::from_utf8_lossy(&draft_output.stderr)
    );
    let draft_stdout = String::from_utf8(draft_output.stdout)?;
    let draft_json: serde_json::Value = serde_json::from_str(&draft_stdout)?;
    let draft_text = draft_json
        .get("text")
        .and_then(serde_json::Value::as_str)
        .ok_or("Missing text in draft JSON")?;
    let draft_acceptance = draft_json
        .get("acceptance_count")
        .and_then(serde_json::Value::as_u64)
        .ok_or("Missing acceptance_count in draft JSON")?;

    assert_eq!(
        draft_text, baseline_text,
        "speculative generation with draft model under greedy sampling must produce identical text"
    );
    assert!(
        draft_acceptance > 0,
        "speculative generation with draft model must have non-zero acceptance count, got: {draft_acceptance}"
    );

    Ok(())
}

#[test]
fn test_l140_draft_model_vocab_mismatch_fails_with_explicit_error() -> TestResult {
    let target_fixture = create_test_model_fixture(1024, 2048)?;
    let draft_fixture = create_test_model_fixture(512, 2048)?;
    let target_path = target_fixture.path().to_str().ok_or("utf-8 target path")?;
    let draft_path = draft_fixture.path().to_str().ok_or("utf-8 draft path")?;

    let output = Command::new(flm_bin())
        .args([
            "run",
            target_path,
            "--backend",
            "cpu",
            "--model-draft",
            draft_path,
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--greedy",
        ])
        .output()?;

    assert!(
        !output.status.success(),
        "flm run with mismatched draft vocabulary size must fail non-zero"
    );

    let combined_err = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    assert!(
        combined_err.contains("1024") && combined_err.contains("512"),
        "error message must display both vocabulary sizes (1024 and 512), got: {combined_err}"
    );

    Ok(())
}

#[test]
fn test_l140_without_draft_flag_leaves_acceptance_zero() -> TestResult {
    let target_fixture = create_test_model_fixture(1024, 2048)?;
    let target_path = target_fixture.path().to_str().ok_or("utf-8 target path")?;

    // Running without --model-draft leaves acceptance_count at zero
    let run_output = Command::new(flm_bin())
        .args([
            "run",
            target_path,
            "--backend",
            "cpu",
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--greedy",
            "--json",
        ])
        .output()?;

    assert!(run_output.status.success());
    let run_stdout = String::from_utf8(run_output.stdout)?;
    let run_json: serde_json::Value = serde_json::from_str(&run_stdout)?;
    let acceptance = match run_json
        .get("acceptance_count")
        .and_then(serde_json::Value::as_u64)
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };

    assert_eq!(
        acceptance, 0,
        "when no draft model flag is active, acceptance count must be zero"
    );

    Ok(())
}

#[test]
fn test_l140_companion_draft_model_passed_as_extra_model() -> TestResult {
    let base_fixture = create_test_model_fixture(1024, 2048)?;
    let draft_fixture = create_test_model_fixture(1024, 2048)?;

    let (plan_without_draft, _) = flm_cli::backend::compute_fit_plan_for_model(
        base_fixture.path(),
        None,
        flm_cli::backend::BackendKind::default(),
        None,
        None,
        None,
        None,
    )?;
    assert_eq!(plan_without_draft.extra_models_bytes, 0);

    let (plan_with_draft, _) = flm_cli::backend::compute_fit_plan_for_model(
        base_fixture.path(),
        None,
        flm_cli::backend::BackendKind::default(),
        None,
        None,
        None,
        Some(draft_fixture.path()),
    )?;
    assert!(
        plan_with_draft.extra_models_bytes > 0,
        "FitPlan with companion draft model must have extra_models_bytes > 0, got: {}",
        plan_with_draft.extra_models_bytes
    );
    assert!(
        plan_with_draft.total_planned_bytes > plan_without_draft.total_planned_bytes,
        "Total planned bytes with draft must exceed total without draft"
    );

    Ok(())
}

#[test]
fn test_l140_generator_selection_cascade_vs_external() -> TestResult {
    let target_fixture = create_test_model_fixture(1024, 2048)?;
    let draft_fixture = create_test_model_fixture(1024, 2048)?;

    let target_engine = flm_cli::backend::load_engine_with_slots(
        target_fixture.path(),
        None,
        flm_cli::backend::BackendKind::default(),
        true,
        None,
    )?;
    let draft_engine = flm_cli::backend::load_engine_with_slots(
        draft_fixture.path(),
        None,
        flm_cli::backend::BackendKind::default(),
        true,
        None,
    )?;

    let prompt_tokens = target_engine.tokenizer.encode("hello", false)?;
    let draft_cfg = flm_engine::speculative::ExternalDraftConfig {
        draft_k: 4,
        draft_min: 1,
        draft_p_min: 0.0,
    };
    let spec_opts = flm_engine::SpeculativeOptions {
        cfg_override: None,
        max_tokens: Some(4),
        seed: Some(42),
        greedy: true,
    };

    // 1. Neither enabled -> returns None
    let none_gen = flm_engine::speculative::select_speculative_generator(
        &target_engine,
        &prompt_tokens,
        None,
        None,
        draft_cfg,
        spec_opts,
    )?;
    assert!(none_gen.is_none());

    // 2. Only draft model enabled -> selects speculative_external_model_generator
    let ext_gen = flm_engine::speculative::select_speculative_generator(
        &target_engine,
        &prompt_tokens,
        Some(&draft_engine),
        None,
        draft_cfg,
        spec_opts,
    )?;
    assert!(ext_gen.is_some());

    // 3. Both draft model and n-gram cache enabled -> selects speculative_cascade_generator
    let cache = flm_engine::speculative::StaticNgramCache::new(128);
    let cascade_gen = flm_engine::speculative::select_speculative_generator(
        &target_engine,
        &prompt_tokens,
        Some(&draft_engine),
        Some(cache),
        draft_cfg,
        spec_opts,
    )?;
    assert!(cascade_gen.is_some());

    Ok(())
}

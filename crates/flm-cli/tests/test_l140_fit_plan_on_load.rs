// verification-level: V5
//! Acceptance test for L140.A.3: Run `FitPlan` on every load.
//!
//! Test requirements:
//! 1. Under a memory ceiling below the default context's need, `flm run` loads with the context
//!    printed by `--fit-print`.
//! 2. An explicit oversized context fails with the fit report.
//! 3. Companion draft model is passed as `ExtraModel` and accounted for in the plan.
//! 4. Gate R: Skip the solve call in the loader path -> the loaded context equals the default;
//!    the test fails context matching against `--fit-print`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{error::Error, process::Command};

use flm_cli::backend::{BackendKind, compute_fit_plan_for_model};
use flm_testkit::tiny::TinyBailingSpec;

type TestResult = Result<(), Box<dyn Error>>;

const fn flm_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flm")
}

fn create_test_model_fixture(default_context: usize) -> Result<tempfile::TempDir, Box<dyn Error>> {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_test_l140_fit_")
        .tempdir()?;
    let spec = TinyBailingSpec {
        vocab_size: 1024,
        hidden_size: 64,
        intermediate_size: 128,
        num_layers: 2,
        num_experts: 8,
        ..Default::default()
    };
    spec.create_in_dir(temp_dir.path())?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)?;

    // Rewrite config.json with explicit default_context (e.g. 4096)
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

fn parse_ctx_from_fit_plan_text(output: &str) -> Option<usize> {
    for line in output.lines() {
        if line.contains("FitPlan:") && line.contains("ctx=") {
            let after_ctx = line.split("ctx=").nth(1)?;
            let digits: String = after_ctx.chars().take_while(char::is_ascii_digit).collect();
            return digits.parse::<usize>().ok();
        }
    }
    None
}

#[test]
fn test_l140_fit_print_and_run_under_memory_ceiling_match() -> TestResult {
    let fixture = create_test_model_fixture(4096)?;
    let model_path = fixture.path().to_str().ok_or("utf-8 path")?;

    // First solve unconstrained plan to know the unconstrained required bytes
    let (unconstrained_plan, _) = compute_fit_plan_for_model(
        fixture.path(),
        None,
        BackendKind::Cpu,
        None,
        None,
        None,
        None,
    )?;
    assert_eq!(unconstrained_plan.context_len, 4096);

    // Solve at the Class S prefill chunk floor (64 tokens) and 1024-token context so our ceiling
    // sits strictly below the minimum-chunk 4096-token footprint (even after MoE prefill_chunk
    // step-down) while cleanly admitting a stepped-down context (< 4096) on any core count.
    let (stepped_target_plan, _) = compute_fit_plan_for_model(
        fixture.path(),
        None,
        BackendKind::Cpu,
        Some(1024),
        Some(flm_common::memory_budget::PREFILL_CHUNK_CLASS_S_MAX),
        None,
        None,
    )?;
    let ceiling_bytes = stepped_target_plan.total_planned_bytes;

    let ceiling_str = format!("{ceiling_bytes}B");

    // 1. Run `flm run --fit-print` under the memory ceiling
    let fit_print_output = Command::new(flm_bin())
        .args([
            "run",
            model_path,
            "--backend",
            "cpu",
            "--fit-print",
            "--max-ram",
            &ceiling_str,
        ])
        .output()?;

    assert!(
        fit_print_output.status.success(),
        "flm run --fit-print must exit 0, stderr: {}",
        String::from_utf8_lossy(&fit_print_output.stderr)
    );

    let fit_print_stdout = String::from_utf8(fit_print_output.stdout)?;
    assert!(
        fit_print_stdout.contains("FitPlan:"),
        "stdout must contain FitPlan summary, got: {fit_print_stdout}"
    );

    let printed_ctx = parse_ctx_from_fit_plan_text(&fit_print_stdout)
        .ok_or("Failed to parse ctx from --fit-print output")?;

    assert!(
        printed_ctx < 4096,
        "Under ceiling {ceiling_str}, fitted context must be stepped down below 4096, got: {printed_ctx}"
    );

    // 2. Run `flm run` under the same memory ceiling and verify it loads with that fitted context
    let run_output = Command::new(flm_bin())
        .args([
            "run",
            model_path,
            "--backend",
            "cpu",
            "--prompt",
            "hello",
            "--max-tokens",
            "2",
            "--greedy",
            "--max-ram",
            &ceiling_str,
            "--json",
        ])
        .output()?;

    assert!(
        run_output.status.success(),
        "flm run must exit 0 under valid ceiling, stderr: {}",
        String::from_utf8_lossy(&run_output.stderr)
    );

    let run_stdout = String::from_utf8(run_output.stdout)?;
    let run_json: serde_json::Value = serde_json::from_str(&run_stdout)?;
    let loaded_ctx = usize::try_from(
        run_json
            .get("context_len")
            .and_then(serde_json::Value::as_u64)
            .ok_or("Missing or invalid context_len in flm run JSON output")?,
    )?;

    assert_eq!(
        loaded_ctx, printed_ctx,
        "flm run must load with the context ({printed_ctx}) printed by --fit-print, but got {loaded_ctx}"
    );

    Ok(())
}

#[test]
fn test_l140_explicit_oversized_context_fails_with_fit_report() -> TestResult {
    let fixture = create_test_model_fixture(4096)?;
    let model_path = fixture.path().to_str().ok_or("utf-8 path")?;

    // Solve unconstrained plan to know memory requirements
    let (unconstrained_plan, _) = compute_fit_plan_for_model(
        fixture.path(),
        None,
        BackendKind::Cpu,
        None,
        None,
        None,
        None,
    )?;

    // Bounded ceiling:
    let ceiling_bytes = unconstrained_plan.total_planned_bytes.div_euclid(2);
    let ceiling_str = format!("{ceiling_bytes}B");

    // Pass an explicit oversized context length (e.g. 65536) that exceeds what can fit
    let output = Command::new(flm_bin())
        .args([
            "run",
            model_path,
            "--backend",
            "cpu",
            "--prompt",
            "hello",
            "--max-tokens",
            "2",
            "--greedy",
            "--ctx-size",
            "65536",
            "--max-ram",
            &ceiling_str,
        ])
        .output()?;

    assert!(
        !output.status.success(),
        "flm run with explicit oversized context must fail closed"
    );

    let combined_err = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    assert!(
        combined_err.contains("FitPlan:")
            || combined_err.contains("DoesNotFit")
            || combined_err.contains("shortfall"),
        "Failure output must contain the fit report, got: {combined_err}"
    );

    Ok(())
}

#[test]
fn test_l140_configured_draft_model_passed_as_extra_model() -> TestResult {
    let base_fixture = create_test_model_fixture(2048)?;
    let draft_fixture = create_test_model_fixture(1024)?;

    // 1. Solve without draft model
    let (plan_without_draft, _) = compute_fit_plan_for_model(
        base_fixture.path(),
        None,
        BackendKind::Cpu,
        None,
        None,
        None,
        None,
    )?;
    assert_eq!(plan_without_draft.extra_models_bytes, 0);

    // 2. Solve with draft model passed
    let (plan_with_draft, _) = compute_fit_plan_for_model(
        base_fixture.path(),
        None,
        BackendKind::Cpu,
        None,
        None,
        None,
        Some(draft_fixture.path()),
    )?;

    assert!(
        plan_with_draft.extra_models_bytes > 0,
        "FitPlan with configured draft model must account for extra_models_bytes > 0, got: {}",
        plan_with_draft.extra_models_bytes
    );
    assert!(
        plan_with_draft.total_planned_bytes > plan_without_draft.total_planned_bytes,
        "Total planned bytes with draft ({}) must exceed without draft ({})",
        plan_with_draft.total_planned_bytes,
        plan_without_draft.total_planned_bytes
    );

    Ok(())
}

#[test]
fn test_l140_unconstrained_load_uses_default_context_distinct_from_stepped_down_fit() -> TestResult
{
    let fixture = create_test_model_fixture(4096)?;
    let model_path = fixture.path().to_str().ok_or("utf-8 path")?;

    let (unconstrained_plan, _) = compute_fit_plan_for_model(
        fixture.path(),
        None,
        BackendKind::Cpu,
        None,
        None,
        None,
        None,
    )?;

    let (stepped_target_plan, _) = compute_fit_plan_for_model(
        fixture.path(),
        None,
        BackendKind::Cpu,
        Some(1024),
        Some(flm_common::memory_budget::PREFILL_CHUNK_CLASS_S_MAX),
        None,
        None,
    )?;
    assert_eq!(unconstrained_plan.context_len, 4096);
    let ceiling_bytes = stepped_target_plan.total_planned_bytes;
    let ceiling_str = format!("{ceiling_bytes}B");

    // Solve the stepped-down fit plan to get what --fit-print prints under ceiling
    let fit_print_output = Command::new(flm_bin())
        .args([
            "run",
            model_path,
            "--backend",
            "cpu",
            "--fit-print",
            "--max-ram",
            &ceiling_str,
        ])
        .output()?;
    assert!(fit_print_output.status.success());
    let fit_print_stdout = String::from_utf8(fit_print_output.stdout)?;
    let printed_ctx = parse_ctx_from_fit_plan_text(&fit_print_stdout)
        .ok_or("Failed to parse ctx from --fit-print output")?;
    assert!(printed_ctx < 4096);

    // Run without --max-ram ceiling: loads with unconstrained default context (4096)
    let run_output = Command::new(flm_bin())
        .args([
            "run",
            model_path,
            "--backend",
            "cpu",
            "--prompt",
            "hello",
            "--max-tokens",
            "2",
            "--greedy",
            "--json",
        ])
        .output()?;
    assert!(run_output.status.success());

    let run_stdout = String::from_utf8(run_output.stdout)?;
    let run_json: serde_json::Value = serde_json::from_str(&run_stdout)?;
    let loaded_ctx = usize::try_from(
        run_json
            .get("context_len")
            .and_then(serde_json::Value::as_u64)
            .ok_or("Missing context_len in JSON")?,
    )?;

    assert_eq!(
        loaded_ctx, 4096,
        "Unconstrained load must equal default context 4096"
    );
    assert_ne!(
        loaded_ctx, printed_ctx,
        "Default context (4096) must differ from stepped-down printed_ctx ({printed_ctx})"
    );

    Ok(())
}

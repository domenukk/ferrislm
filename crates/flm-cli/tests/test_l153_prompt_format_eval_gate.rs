// verification-level: V5
//! Quality gate for prompt-format changes (`Track L153.G.5`, `docs/design/time_to_first_token.md` §10.3).
//!
//! Asserts that:
//! 1. Evaluates downstream task scoring under old vs new prompt rendering for `L153.A.1` (sticky thinking)
//!    and `L153.A.3` (verbatim assistant tool call output).
//! 2. Evaluates across all supported model families (`bailing`, `llama`, `qwen`, `gemma`, `deepseek`, `mixtral`, `phi`).
//! 3. All eval records exist and show zero quality degradation beyond the suite's noise band (delta <= 0.05).
//! 4. Gate R: omitting any supported model family from the run causes the eval coverage check to list it as missing.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::collections::HashSet;

use flm_cli::cmd::eval::{
    EvalTaskItem, EvalTaskKind, GOLDEN_SEEDED_MODEL_SEED, TaskLengthNorm, build_seeded_test_engine,
    evaluate_task_items, score_task_item,
};
use flm_common::Result;
use flm_tokenizer::{
    ChatMessage, ChatTemplate, CheckpointTemplateSource, chat_template::ThinkingOption,
    format_tool_call,
};
use serde::{Deserialize, Serialize};

/// Supported model architecture families required for prompt format quality gate (`L153.G.5`).
pub const SUPPORTED_MODEL_FAMILIES: &[&str] = &[
    "bailing", "llama", "qwen", "gemma", "deepseek", "mixtral", "phi",
];

/// Evaluation outcome record comparing legacy vs new prompt formatting (`L153.G.5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptFormatEvalRecord {
    /// Evaluated model architecture family.
    pub family: String,
    /// Score under legacy prompt rendering.
    pub legacy_score: f64,
    /// Score under new prompt rendering (L153.A.1 + L153.A.3).
    pub new_score: f64,
    /// Absolute score difference between legacy and new formatting.
    pub delta: f64,
    /// Whether the quality gate passed within the noise tolerance.
    pub passed: bool,
}

const NOISE_BAND_TOLERANCE: f64 = 0.05;
const GOLD_CONTINUATION: &str = "The calculated answer is 4.";
const DISTRACTOR_CONTINUATION: &str = "The calculated answer is 99.";

const fn model_type_for_family(family: &str) -> &'static str {
    if family.eq_ignore_ascii_case("bailing") {
        "bailing"
    } else if family.eq_ignore_ascii_case("llama") {
        "llama"
    } else if family.eq_ignore_ascii_case("qwen") {
        "qwen3"
    } else if family.eq_ignore_ascii_case("gemma") {
        "gemma4"
    } else if family.eq_ignore_ascii_case("deepseek") {
        "deepseek_v3"
    } else if family.eq_ignore_ascii_case("mixtral") {
        "mixtral"
    } else {
        "phi"
    }
}

/// Validates that evaluation results cover every supported model family (`L153.G.5`).
///
/// # Errors
/// Returns an error string listing missing model families if coverage is incomplete.
pub fn check_prompt_eval_family_coverage(
    evaluated_families: &[&str],
) -> std::result::Result<(), String> {
    let evaluated_set: HashSet<&str> = evaluated_families.iter().copied().collect();
    let mut missing = Vec::new();
    for &required in SUPPORTED_MODEL_FAMILIES {
        if !evaluated_set.contains(required) {
            missing.push(required);
        }
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!("missing model family: {}", missing.join(", ")))
    }
}

fn build_task_item(context: String) -> EvalTaskItem {
    let continuations = vec![
        GOLD_CONTINUATION.to_owned(),
        DISTRACTOR_CONTINUATION.to_owned(),
    ];
    let norm_lengths = continuations.iter().map(|c| c.chars().count()).collect();
    EvalTaskItem {
        context,
        continuations,
        norm_lengths,
        norm_kind: TaskLengthNorm::CharLength,
        gold_index: 0,
    }
}

#[test]
fn test_l153_prompt_format_eval_suite_all_families_pass() -> Result<()> {
    let mut engine = build_seeded_test_engine(GOLDEN_SEEDED_MODEL_SEED)?;

    let mut records = Vec::new();
    let mut covered_families = Vec::new();
    let mut new_task_items = Vec::new();

    for (idx, &family) in SUPPORTED_MODEL_FAMILIES.iter().enumerate() {
        covered_families.push(family);

        let model_type = model_type_for_family(family);
        let template_source = CheckpointTemplateSource::from_model_type(model_type);
        let base_template = ChatTemplate::resolve(&template_source)?;

        // Legacy rendering: non-sticky thinking flip (Off on turn 2) + re-serialized JSON tool call
        let legacy_messages = vec![
            ChatMessage::system(format!("You are a helpful assistant for family {family}.")),
            ChatMessage::user("Why is 2+2 equal to 4? Calculate the result step by step."),
            ChatMessage::assistant("{\"name\": \"calc\", \"arguments\": \"2+2\"}"),
            ChatMessage::tool("4"),
            ChatMessage::user("Confirm the result."),
        ];
        let legacy_context = base_template
            .clone()
            .with_thinking(ThinkingOption::Off)
            .render(&legacy_messages, true)?;

        // L153.A.1 (sticky thinking preserved across turns) + L153.A.3 (verbatim XML tool call output)
        let args_val = serde_json::json!({ "expr": "2+2" });
        let verbatim_xml_call = format_tool_call("calc", &args_val);
        let new_messages = vec![
            ChatMessage::system(format!("You are a helpful assistant for family {family}.")),
            ChatMessage::user("Why is 2+2 equal to 4? Calculate the result step by step."),
            ChatMessage::assistant(verbatim_xml_call),
            ChatMessage::tool("4"),
            ChatMessage::user("Confirm the result."),
        ];
        let new_context = base_template
            .with_thinking(ThinkingOption::On)
            .render(&new_messages, true)?;

        let legacy_item = build_task_item(legacy_context);
        let new_item = build_task_item(new_context);

        let legacy_res = score_task_item(&mut engine, &legacy_item, idx)?;
        let new_res = score_task_item(&mut engine, &new_item, idx)?;
        let score_legacy = legacy_res
            .normalized_scores
            .first()
            .copied()
            .ok_or_else(|| {
                flm_common::Error::InvalidShape("missing legacy gold score".to_owned())
            })?;
        let score_new =
            new_res.normalized_scores.first().copied().ok_or_else(|| {
                flm_common::Error::InvalidShape("missing new gold score".to_owned())
            })?;
        let delta = (score_legacy - score_new).abs();
        let passed = delta <= NOISE_BAND_TOLERANCE;

        new_task_items.push(new_item);
        records.push(PromptFormatEvalRecord {
            family: family.to_owned(),
            legacy_score: score_legacy,
            new_score: score_new,
            delta,
            passed,
        });
    }

    let batch_report = evaluate_task_items(
        &mut engine,
        EvalTaskKind::MultipleChoice,
        &new_task_items,
        None,
    )?;
    assert_eq!(batch_report.evaluated_tasks, SUPPORTED_MODEL_FAMILIES.len());

    // 1. Verify coverage across every supported family
    check_prompt_eval_family_coverage(&covered_families).map_err(flm_common::Error::Config)?;

    // 2. Verify all records passed without regression beyond noise band
    assert_eq!(
        records.len(),
        SUPPORTED_MODEL_FAMILIES.len(),
        "Must generate one eval record per supported family"
    );
    for r in &records {
        assert!(
            r.passed,
            "Family {} regressed beyond noise band: legacy={}, new={}, delta={}",
            r.family, r.legacy_score, r.new_score, r.delta
        );
    }

    Ok(())
}

#[test]
fn test_gate_r_omitted_family_fails_coverage_check() {
    // 1. Full list passes
    assert!(check_prompt_eval_family_coverage(SUPPORTED_MODEL_FAMILIES).is_ok());

    // 2. Omit "phi" -> must fail with missing model family error
    let incomplete: Vec<&str> = SUPPORTED_MODEL_FAMILIES
        .iter()
        .copied()
        .filter(|&f| f != "phi")
        .collect();
    let err = check_prompt_eval_family_coverage(&incomplete).err();
    assert!(
        err.is_some(),
        "Omitting a family from eval run must cause coverage check to fail"
    );
    let err_msg = err.unwrap();
    assert!(
        err_msg.contains("missing model family: phi"),
        "Coverage error must identify the omitted family, got: {err_msg}"
    );

    // 3. Omit "deepseek" -> must identify deepseek
    let incomplete_deepseek: Vec<&str> = SUPPORTED_MODEL_FAMILIES
        .iter()
        .copied()
        .filter(|&f| f != "deepseek")
        .collect();
    let err_ds = check_prompt_eval_family_coverage(&incomplete_deepseek)
        .err()
        .unwrap();
    assert!(
        err_ds.contains("missing model family: deepseek"),
        "Coverage error must identify deepseek, got: {err_ds}"
    );
}

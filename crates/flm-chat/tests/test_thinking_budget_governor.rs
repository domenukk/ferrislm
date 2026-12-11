// verification-level: V5
//! `L81.M` — Dynamic Thinking Token Budget Governor for Hybrid Reasoners
//! (`crates/flm-chat/src/turn_prompt.rs`, `crates/flm-chat/src/remote_providers.rs`).
//!
//! Verifies:
//! 1. `compute_clamped_thinking_budget(max_context, remaining_tokens)` enforces
//!    `min(max_context / 4, remaining_tokens.saturating_sub(1024))` across all regimes.
//! 2. When `remaining_tokens <= 1024`, `thinking_budget` is clamped to `0` and `enable_thinking`
//!    is disabled so runaway `<think>` loops cannot starve tool call emission.
//! 3. Both `build_gemini_native_body_with_context` and `build_openai_compatible_body_with_context`
//!    wire the governed thinking budget into outbound provider payloads.
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_agent::{GenerateRequest, Message, Role, TokenCount};
use flm_chat::{
    remote_providers::{
        build_gemini_native_body_with_context, build_openai_compatible_body_with_context,
    },
    turn_prompt::{THINKING_BUDGET_TOOL_HEADROOM_TOKENS, compute_clamped_thinking_budget},
};
use serde_json::Value;

#[test]
fn test_compute_clamped_thinking_budget_formula_and_headroom_reserve() {
    assert_eq!(THINKING_BUDGET_TOOL_HEADROOM_TOKENS, 1024);

    // Case 1: Context-limited (`max_context / 4` < `remaining_tokens - 1024`)
    // max_context = 8192 -> max_context / 4 = 2048; remaining = 4096 -> 4096 - 1024 = 3072
    assert_eq!(compute_clamped_thinking_budget(8_192, 4_096), 2_048);

    // Case 2: Output-budget-limited (`remaining_tokens - 1024` < `max_context / 4`)
    // max_context = 32768 -> max_context / 4 = 8192; remaining = 3000 -> 3000 - 1024 = 1976
    assert_eq!(compute_clamped_thinking_budget(32_768, 3_000), 1_976);

    // Case 3: Starvation boundary (`remaining_tokens <= 1024` reserves all tokens for tool call)
    assert_eq!(compute_clamped_thinking_budget(32_768, 1_024), 0);
    assert_eq!(compute_clamped_thinking_budget(32_768, 512), 0);
    assert_eq!(compute_clamped_thinking_budget(32_768, 0), 0);
}

#[test]
fn test_governor_wired_into_gemini_and_openai_provider_requests() {
    let mut req = GenerateRequest {
        messages: vec![Message::new(Role::User, "Design a lock-free ring buffer")],
        enable_thinking: Some(true),
        max_tokens: Some(TokenCount::new(3_024)),
        ..Default::default()
    };

    // With max_context = 16_384 (16384 / 4 = 4096) and remaining_tokens = 3024 (3024 - 1024 = 2000),
    // governed thinking budget must be min(4096, 2000) = 2000.
    let gemini_str = build_gemini_native_body_with_context(&req, 16_384)
        .expect("serialize Gemini body with governed budget");
    let gemini_json: Value = serde_json::from_str(&gemini_str).expect("parse Gemini JSON");
    assert_eq!(
        gemini_json["generationConfig"]["thinkingConfig"]["includeThoughts"],
        true
    );
    assert_eq!(
        gemini_json["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        2_000
    );

    let openai_str = build_openai_compatible_body_with_context("edge0-35b-qwen3", &req, 16_384)
        .expect("serialize OpenAI body with governed budget");
    let openai_json: Value = serde_json::from_str(&openai_str).expect("parse OpenAI JSON");
    assert_eq!(openai_json["enable_thinking"], true);
    assert_eq!(openai_json["thinking_budget"], 2_000);

    // When remaining output tokens <= 1024 (e.g., 1024), thinking is clamped to 0 (disabled)
    // to preserve headroom for tool call generation.
    req.max_tokens = Some(TokenCount::new(1_024));
    let gemini_starved_str = build_gemini_native_body_with_context(&req, 32_768)
        .expect("serialize Gemini body at headroom limit");
    let gemini_starved: Value =
        serde_json::from_str(&gemini_starved_str).expect("parse Gemini starved JSON");
    assert_eq!(
        gemini_starved["generationConfig"]["thinkingConfig"]["includeThoughts"],
        false
    );
    assert_eq!(
        gemini_starved["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        0
    );

    let openai_starved_str =
        build_openai_compatible_body_with_context("edge0-35b-qwen3", &req, 32_768)
            .expect("serialize OpenAI body at headroom limit");
    let openai_starved: Value =
        serde_json::from_str(&openai_starved_str).expect("parse OpenAI starved JSON");
    assert_eq!(openai_starved["enable_thinking"], false);
    assert_eq!(openai_starved["thinking_budget"], 0);
}

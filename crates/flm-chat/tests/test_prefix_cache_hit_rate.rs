// verification-level: V5
//! `L81.I` — Radix KV Prefix Alignment for Tool System Prompts (`crates/flm-chat/src/turn_prompt.rs`).
//!
//! Verifies:
//! 1. Invariant system prompts and tool definitions are canonicalized and padded to exact
//!    `RADIX_PAGE_TOKEN_ALIGNMENT` (`64`-token) boundaries via `align_system_prompt_to_radix_page`
//!    and `canonicalize_tool_specs_for_prefix_cache`.
//! 2. Multi-turn tool-calling sessions achieve `>= 90%` (`0.90`) Radix KV prefix cache reuse
//!    across sequential turns (`measure_radix_prefix_cache_hit_rate`).
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_agent::{ContentPart, GenerateRequest, Message, MessageMeta, Role, ToolName, ToolSpec};
use flm_chat::turn_prompt::{
    RADIX_PAGE_TOKEN_ALIGNMENT, align_system_prompt_to_radix_page,
    canonicalize_tool_specs_for_prefix_cache, estimate_prefix_tokens,
    measure_radix_prefix_cache_hit_rate, tokenize_turn_into_radix_pages,
};

fn build_sample_tools_reversed() -> Vec<ToolSpec> {
    let schema_a: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","required":["path"],"properties":{"path":{"type":"string","description":"File path to inspect"},"encoding":{"type":"string","description":"UTF-8 encoding"}}}"#,
    )
    .expect("parse schema_a");
    let schema_b: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","required":["query"],"properties":{"query":{"type":"string","description":"Ripgrep regex pattern to search across workspace crates"},"max_results":{"type":"integer","description":"Cap on returned matches"}}}"#,
    )
    .expect("parse schema_b");
    let schema_c: serde_json::Value = serde_json::from_str(
        r#"{"type":"object","required":["command"],"properties":{"command":{"type":"string","description":"Non-interactive cargo or system command to execute in workspace"},"timeout_secs":{"type":"integer"}}}"#,
    )
    .expect("parse schema_c");

    vec![
        ToolSpec::new(
            ToolName::new("z_shell_exec"),
            "Execute a workspace shell command with sandboxing and timeout guarantees.",
            schema_c,
        ),
        ToolSpec::new(
            ToolName::new("m_grep_search"),
            "Search files across the repository using regex patterns.",
            schema_b,
        ),
        ToolSpec::new(
            ToolName::new("a_view_file"),
            "Read line ranges of a source file in the workspace.",
            schema_a,
        ),
    ]
}

#[test]
fn test_system_prompt_and_tools_align_to_64_token_radix_page_boundary() {
    let mut tools = build_sample_tools_reversed();
    canonicalize_tool_specs_for_prefix_cache(&mut tools);

    // Verify canonical sorting by tool name
    assert_eq!(tools[0].name.as_str(), "a_view_file");
    assert_eq!(tools[1].name.as_str(), "m_grep_search");
    assert_eq!(tools[2].name.as_str(), "z_shell_exec");

    for raw_sys in [
        "You are ferrisLM, a deterministic systems engineering agent.",
        "Short prompt.",
        &"Detailed architectural instructions for Radix KV caching and tool use. ".repeat(19),
    ] {
        let aligned = align_system_prompt_to_radix_page(raw_sys, &tools);
        let prefix_tokens = estimate_prefix_tokens(&aligned, &tools);
        assert_eq!(
            prefix_tokens % RADIX_PAGE_TOKEN_ALIGNMENT,
            0,
            "Aligned system prompt + tool specs must land on an exact {RADIX_PAGE_TOKEN_ALIGNMENT}-token boundary, got {prefix_tokens}"
        );
        assert!(aligned.starts_with(raw_sys));
    }
}

#[test]
fn test_multi_turn_tool_calling_session_achieves_over_90_percent_prefix_cache_hit_rate() {
    let base_system = "You are ferrisLM, an autonomous Rust and Vulkan systems engineering agent. \
        Always inspect files before editing, verify invariants with tests, and preserve Radix KV prefix alignment across turns. "
        .repeat(8);

    let mut base_tools = build_sample_tools_reversed();
    canonicalize_tool_specs_for_prefix_cache(&mut base_tools);
    let aligned_sys = align_system_prompt_to_radix_page(&base_system, &base_tools);

    let mut history = vec![
        Message {
            id: flm_agent::types::MessageId::new("sys"),
            role: Role::System,
            content: vec![ContentPart::Text(aligned_sys)],
            meta: MessageMeta::default(),
        },
        Message::user("Inspect crates/flm-chat/src/turn_prompt.rs and verify Radix alignment."),
    ];

    let mut turns = Vec::new();
    for step in 0..8usize {
        let mut turn_tools = build_sample_tools_reversed();
        if step % 2 == 1 {
            turn_tools.reverse();
        }
        canonicalize_tool_specs_for_prefix_cache(&mut turn_tools);

        let req = GenerateRequest {
            messages: history.clone(),
            tools: turn_tools,
            ..Default::default()
        };
        turns.push(req);

        history.push(Message {
            id: flm_agent::types::MessageId::new(format!("asst_{step}")),
            role: Role::Assistant,
            content: vec![ContentPart::ToolCall {
                id: flm_agent::types::ToolCallId::new(format!("call_{step}")),
                name: "a_view_file".to_owned(),
                arguments: format!(r#"{{"path":"src/file_{step}.rs"}}"#),
            }],
            meta: MessageMeta::default(),
        });
        history.push(Message {
            id: flm_agent::types::MessageId::new(format!("tool_{step}")),
            role: Role::Tool,
            content: vec![ContentPart::ToolResult {
                id: flm_agent::types::ToolCallId::new(format!("call_{step}")),
                output: format!("fn step_{step}() -> usize {{ {step} }}"),
                is_error: false,
            }],
            meta: MessageMeta::default(),
        });
    }

    // Verify identical invariant system+tools prefix pages across all 8 turns
    let first_pages = tokenize_turn_into_radix_pages(&turns[0]);
    assert!(first_pages.len() >= 6);
    for (turn_idx, turn) in turns.iter().enumerate().skip(1) {
        let pages = tokenize_turn_into_radix_pages(turn);
        assert_eq!(
            &pages[..first_pages.len()],
            &first_pages[..],
            "Turn {turn_idx} must reuse 100% of initial system+tools Radix KV pages"
        );
    }

    let hit_rate = measure_radix_prefix_cache_hit_rate(&turns);
    assert!(
        hit_rate >= 0.90,
        "Expected >= 90% Radix KV prefix cache hit rate across multi-turn tool session, got {:.2}%",
        hit_rate * 100.0
    );
}

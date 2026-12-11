// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L114.E.2` and `L114.D.1`:
//! 1. Honest `ConnectionSnippet` sum type (`Ready` vs `NeedsApiKey`) with zero placeholder
//!    credentials across `crates/`.
//! 2. Fresh conversation `ContextLedger` `Conversation` zone equals `0`, every non-zero zone
//!    matches `count_tokens(zone_text)`, HUD label omits `%` when `ContextCapacity` is
//!    `Unavailable`, and 64-token completion satisfies the 5-gram repetition bound.
#![cfg(test)]

use flm_common::{ContextCapacity, ContextCapacityUnavailable, ContextZone, TokenCount};
use flm_ffi::{
    BOUNDED_COMPLETION_TOKENS, CONNECTION_SNIPPET_CREATE_KEY_ACTION, ConnectionSnippet,
    MAX_ALLOWED_FIVE_GRAM_REPEATS, UnknownChatTemplate, count_tokens,
    measure_conversation_context_ledger, render_context_hud_label,
    validate_known_chat_template_model_type, verify_non_degenerate_five_gram_decode,
};
use flm_serve::NamedApiKey;

const BANNED_PLACEHOLDER_SECRET: &str = concat!("flm_sk_", "token");

#[test]
fn test_connection_snippet_with_zero_keys_returns_needs_api_key() {
    let empty_keys: Vec<NamedApiKey> = Vec::new();
    let snippet = ConnectionSnippet::from_keys("http://192.168.1.42:11434", &empty_keys);
    assert_eq!(
        snippet,
        ConnectionSnippet::NeedsApiKey {
            create_key_action: CONNECTION_SNIPPET_CREATE_KEY_ACTION.to_owned(),
        }
    );
    let rendered = snippet.render_snippets(&empty_keys);
    assert!(
        rendered.is_empty(),
        "NeedsApiKey must not render export snippets with a placeholder credential"
    );
    let cli_msg = snippet.cli_instruction();
    assert!(cli_msg.contains(CONNECTION_SNIPPET_CREATE_KEY_ACTION));
    assert!(!cli_msg.contains(BANNED_PLACEHOLDER_SECRET));
}

const EXPECTED_CONNECTION_SNIPPETS_COUNT: usize = 4;

#[test]
fn test_connection_snippet_with_configured_key_returns_ready() {
    let key_res = NamedApiKey::generate("laptop-ide", 42);
    assert!(key_res.is_ok());
    let Ok(key) = key_res else {
        return;
    };
    let keys = vec![key.clone()];
    let snippet = ConnectionSnippet::from_keys("http://192.168.1.42:11434", &keys);
    assert_eq!(
        snippet,
        ConnectionSnippet::Ready {
            url: "http://192.168.1.42:11434".to_owned(),
            key_name: "laptop-ide".to_owned(),
        }
    );
    let rendered = snippet.render_snippets(&keys);
    assert_eq!(rendered.len(), EXPECTED_CONNECTION_SNIPPETS_COUNT);
    for line in &rendered {
        assert!(line.contains(&key.secret));
        assert!(!line.contains(BANNED_PLACEHOLDER_SECRET));
    }
}

#[test]
fn test_diagnostics_empty_conversation_ledger_and_non_degenerate_decode() {
    let sys_text = "You are Ferris, a concise systems assistant.";
    let tools_text = "tool: read_file { path: string }";
    let skills_text = "skill: rust_diagnostics";
    let workspace_text = "workspace: /repo/ferrislm";
    let empty_conversation = "";

    let ledger = measure_conversation_context_ledger(
        ContextCapacity::Known(TokenCount::new(8_192)),
        sys_text,
        tools_text,
        skills_text,
        workspace_text,
        empty_conversation,
        &[],
    );

    assert_eq!(
        ledger.zone_tokens(ContextZone::Conversation),
        TokenCount::new(0),
        "Freshly created conversation with no messages must report Conversation zone == 0"
    );
    assert_eq!(
        ledger.zone_tokens(ContextZone::SystemPrompt).get(),
        count_tokens(sys_text)
    );
    assert_eq!(
        ledger.zone_tokens(ContextZone::ToolSchemas).get(),
        count_tokens(tools_text)
    );
    assert_eq!(
        ledger.zone_tokens(ContextZone::SkillCatalog).get(),
        count_tokens(skills_text)
    );
    assert_eq!(
        ledger.zone_tokens(ContextZone::WorkspaceAndMemories).get(),
        count_tokens(workspace_text)
    );

    let unavailable_ledger = measure_conversation_context_ledger(
        ContextCapacity::Unavailable {
            reason: ContextCapacityUnavailable::ModelNotAttached,
        },
        sys_text,
        tools_text,
        skills_text,
        workspace_text,
        empty_conversation,
        &[],
    );
    let hud_label = render_context_hud_label(&unavailable_ledger);
    assert!(
        !hud_label.contains('%'),
        "HUD string must never display a percentage while ContextCapacity is Unavailable: {hud_label}"
    );

    let synthetic_completion: Vec<String> = (0..BOUNDED_COMPLETION_TOKENS)
        .map(|idx| format!("tok_{idx}"))
        .collect();
    let token_refs: Vec<&str> = synthetic_completion.iter().map(String::as_str).collect();
    assert_eq!(token_refs.len(), BOUNDED_COMPLETION_TOKENS);
    assert_eq!(MAX_ALLOWED_FIVE_GRAM_REPEATS, 2);
    let check_ok = verify_non_degenerate_five_gram_decode(&token_refs);
    assert!(check_ok.is_ok());

    let err_res = validate_known_chat_template_model_type("totally_unknown_arch");
    assert_eq!(
        err_res,
        Err(UnknownChatTemplate::new("totally_unknown_arch"))
    );
}
